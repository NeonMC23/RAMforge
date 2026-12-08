//! R10.2 controlled execution controller.
//!
//! The controller is deliberately small: it validates a shadow plan, enforces
//! autonomy/authorization, acquires a RAMforge reservation, executes the
//! supported legacy CPU action, observes the result, reconciles it and records
//! the outcome. It does not claim that a RAMforge reservation is a native
//! allocation guarantee.

use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use super::proposal::{ActionKind, AutonomyClass, AutonomyPolicy, ProposedAction};
use super::resource_model::{
    MemoryDomain, ObservationIdentity, ObservationPhase, Reservation, ReservationLedger,
    ResourceId, ResourceKind,
};
use super::shadow_planner::{
    CandidatePlan, ExecutionMode, ShadowPlan, WorkloadDescriptor, SHADOW_PLANNER_SCHEMA_VERSION,
};
use super::streaming::EvidenceClass;

pub const CONTROLLER_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ControllerState {
    Received,
    Validated,
    Authorized,
    Reserved,
    Prepared,
    Executing,
    Observed,
    Reconciled,
    Evaluated,
    Completed,
    Rejected,
    Failed,
    Cancelled,
    Unsupported,
    RecoveryRequired,
}

impl ControllerState {
    pub fn terminal(self) -> bool {
        matches!(
            self,
            Self::Completed
                | Self::Rejected
                | Self::Failed
                | Self::Cancelled
                | Self::Unsupported
                | Self::RecoveryRequired
        )
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Received => "received",
            Self::Validated => "validated",
            Self::Authorized => "authorized",
            Self::Reserved => "reserved",
            Self::Prepared => "prepared",
            Self::Executing => "executing",
            Self::Observed => "observed",
            Self::Reconciled => "reconciled",
            Self::Evaluated => "evaluated",
            Self::Completed => "completed",
            Self::Rejected => "rejected",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
            Self::Unsupported => "unsupported",
            Self::RecoveryRequired => "recovery-required",
        }
    }
}

impl ControllerState {
    pub fn can_transition_to(self, next: Self) -> bool {
        if self.terminal() {
            return next == Self::RecoveryRequired && self != Self::RecoveryRequired;
        }
        if next == Self::RecoveryRequired {
            return true;
        }
        matches!(
            (self, next),
            (Self::Received, Self::Validated)
                | (Self::Received, Self::Rejected)
                | (Self::Received, Self::Failed)
                | (Self::Validated, Self::Authorized)
                | (Self::Validated, Self::Rejected)
                | (Self::Validated, Self::Unsupported)
                | (Self::Validated, Self::Failed)
                | (Self::Authorized, Self::Reserved)
                | (Self::Authorized, Self::Failed)
                | (Self::Reserved, Self::Prepared)
                | (Self::Reserved, Self::Failed)
                | (Self::Prepared, Self::Executing)
                | (Self::Prepared, Self::Failed)
                | (Self::Prepared, Self::Cancelled)
                | (Self::Executing, Self::Observed)
                | (Self::Executing, Self::Failed)
                | (Self::Executing, Self::Cancelled)
                | (Self::Observed, Self::Reconciled)
                | (Self::Observed, Self::Failed)
                | (Self::Reconciled, Self::Evaluated)
                | (Self::Reconciled, Self::Failed)
                | (Self::Evaluated, Self::Completed)
                | (Self::Evaluated, Self::Failed)
                | (Self::Evaluated, Self::Rejected)
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ControllerTransition {
    pub from: ControllerState,
    pub to: ControllerState,
    pub at_unix_ms: Option<u64>,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ControllerObservation {
    pub identity: ObservationIdentity,
    pub at_unix_ms: Option<u64>,
    pub metric: String,
    pub numeric_value: Option<f64>,
    pub text_value: Option<String>,
    pub unit: String,
    pub source: String,
    pub evidence_class: EvidenceClass,
    pub confidence_bps: Option<u16>,
}

impl ControllerObservation {
    pub fn validate(&self) -> Result<(), String> {
        self.identity.validate()?;
        if self.metric.trim().is_empty() || self.source.trim().is_empty() {
            return Err("controller observation identity/source is empty".to_string());
        }
        if self.numeric_value.is_none() && self.text_value.is_none() {
            return Err("controller observation has no value".to_string());
        }
        if let Some(value) = self.numeric_value {
            if !value.is_finite() {
                return Err("controller observation value is not finite".to_string());
            }
        }
        if let Some(confidence) = self.confidence_bps {
            if confidence > 10_000 {
                return Err("controller observation confidence exceeds 10000 bps".to_string());
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReconciliationStatus {
    Reconciled,
    PartiallyReconciled,
    Mismatch,
    UnsupportedObservation,
    Unknown,
    Failed,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReconciliationCheck {
    pub name: String,
    pub status: ReconciliationStatus,
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ControllerReconciliation {
    pub status: ReconciliationStatus,
    pub checks: Vec<ReconciliationCheck>,
    pub requested_budget_bytes: u64,
    pub observed_peak_bytes: Option<u64>,
    pub native_accepted: Option<bool>,
    pub notes: Vec<String>,
}

impl ControllerReconciliation {
    pub fn validate(&self) -> Result<(), String> {
        if self.status == ReconciliationStatus::Reconciled
            && self
                .checks
                .iter()
                .any(|check| check.status != ReconciliationStatus::Reconciled)
        {
            return Err("reconciled controller run has a non-reconciled check".to_string());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ControllerQuality {
    NotEvaluated,
    NonEmptyOutput,
    EmptyOutput,
    Failed,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ControllerEvaluation {
    pub quality: ControllerQuality,
    pub promoted: bool,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ControllerRequest {
    pub schema_version: u32,
    pub request_id: String,
    pub model_path: String,
    pub prompt: String,
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_k: Option<usize>,
    pub top_p: Option<f32>,
    pub threads: usize,
    pub policy: AutonomyPolicy,
    pub confirmed: bool,
    pub reservation_ttl_ms: Option<u64>,
    pub shadow_plan: ShadowPlan,
    /// The workload is re-supplied at execution time. It is never recovered
    /// implicitly from a persisted shadow plan, so a reloaded plan alone cannot
    /// supply the budget or execution mode needed to run.
    pub workload: WorkloadDescriptor,
}

impl ControllerRequest {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != CONTROLLER_SCHEMA_VERSION {
            return Err(format!(
                "unsupported controller request schema {}",
                self.schema_version
            ));
        }
        if self.request_id.trim().is_empty() || self.model_path.trim().is_empty() {
            return Err("controller request identity/model path is empty".to_string());
        }
        if self.prompt.is_empty() || self.max_tokens == 0 {
            return Err("controller prompt/max_tokens must be non-empty".to_string());
        }
        if self.shadow_plan.schema_version != SHADOW_PLANNER_SCHEMA_VERSION {
            return Err("controller shadow plan schema mismatch".to_string());
        }
        self.shadow_plan.validate()?;
        self.workload.validate()?;
        if self.workload.workload_id != self.shadow_plan.workload_id {
            return Err("controller workload does not match the shadow plan workload".to_string());
        }
        if self.workload.mode != ExecutionMode::LegacyCpu {
            return Err("controller supports only legacy CPU workloads".to_string());
        }
        self.policy.validate()?;
        if !self.policy.is_stricter_or_equal_than(&self.shadow_plan.policy) {
            return Err("controller policy is more permissive than the plan policy".to_string());
        }
        if !self.policy.is_stricter_or_equal_than(&self.workload.policy) {
            return Err("controller policy is more permissive than the workload policy".to_string());
        }
        if !self.confirmed {
            return Err("controller execution requires explicit confirmation".to_string());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ControllerRun {
    pub schema_version: u32,
    pub request_id: String,
    pub execution_id: String,
    pub plan_id: String,
    pub candidate_id: String,
    pub workload_id: String,
    pub state: ControllerState,
    pub transitions: Vec<ControllerTransition>,
    pub policy: AutonomyPolicy,
    pub actions: Vec<ProposedAction>,
    pub reservations: Vec<Reservation>,
    pub observations: Vec<ControllerObservation>,
    pub reconciliation: Option<ControllerReconciliation>,
    pub evaluation: Option<ControllerEvaluation>,
    pub output_text: Option<String>,
    pub error: Option<String>,
    pub started_at_unix_ms: Option<u64>,
    pub finished_at_unix_ms: Option<u64>,
    pub limitations: Vec<String>,
}

impl ControllerRun {
    pub fn new(request: &ControllerRequest, candidate: &CandidatePlan) -> Self {
        let execution_id = format!(
            "exec-{}-{}",
            request.request_id,
            crate::profiling::now_unix_ms().unwrap_or(0)
        );
        Self {
            schema_version: CONTROLLER_SCHEMA_VERSION,
            request_id: request.request_id.clone(),
            execution_id,
            plan_id: request.shadow_plan.plan_id.clone(),
            candidate_id: candidate.candidate_id.clone(),
            workload_id: request.shadow_plan.workload_id.clone(),
            state: ControllerState::Received,
            transitions: Vec::new(),
            policy: request.policy.clone(),
            actions: candidate.actions.clone(),
            reservations: Vec::new(),
            observations: Vec::new(),
            reconciliation: None,
            evaluation: None,
            output_text: None,
            error: None,
            started_at_unix_ms: crate::profiling::now_unix_ms(),
            finished_at_unix_ms: None,
            limitations: vec![
                "controller reservation is a RAMforge logical reservation, not a native allocation guarantee"
                    .to_string(),
                "legacy CPU execution is the only supported controller action in this campaign"
                    .to_string(),
            ],
        }
    }

    pub fn transition(&mut self, to: ControllerState, reason: impl Into<String>) -> Result<(), String> {
        if !self.state.can_transition_to(to) {
            return Err(format!(
                "invalid controller transition {} -> {}",
                self.state.label(),
                to.label()
            ));
        }
        let from = self.state;
        self.state = to;
        self.transitions.push(ControllerTransition {
            from,
            to,
            at_unix_ms: crate::profiling::now_unix_ms(),
            reason: reason.into(),
        });
        if to.terminal() {
            self.finished_at_unix_ms = crate::profiling::now_unix_ms();
        }
        Ok(())
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != CONTROLLER_SCHEMA_VERSION {
            return Err(format!(
                "unsupported controller run schema {}",
                self.schema_version
            ));
        }
        if self.request_id.trim().is_empty()
            || self.execution_id.trim().is_empty()
            || self.plan_id.trim().is_empty()
        {
            return Err("controller run identity is empty".to_string());
        }
        if self.state.terminal() && self.finished_at_unix_ms.is_none() {
            return Err("terminal controller run has no finish time".to_string());
        }
        for observation in &self.observations {
            observation.validate()?;
        }
        for reservation in &self.reservations {
            reservation.validate()?;
        }
        if let Some(reconciliation) = &self.reconciliation {
            reconciliation.validate()?;
        }
        Ok(())
    }

    pub fn is_terminal(&self) -> bool {
        self.state.terminal()
    }

    /// Recovery never replays a native operation. An incomplete run becomes an
    /// explicit unresolved state until a human or a later controller can
    /// reconcile its reservations.
    pub fn mark_recovery_required(&mut self, reason: impl Into<String>) -> Result<(), String> {
        if self.is_terminal() {
            return Err("terminal controller run cannot be recovered in place".to_string());
        }
        self.transition(ControllerState::RecoveryRequired, reason)
    }
}

pub struct ExecutionController {
    ledger: ReservationLedger,
    reservation_ttl_ms: Option<u64>,
}

impl ExecutionController {
    pub fn new() -> Self {
        Self {
            ledger: ReservationLedger::default(),
            reservation_ttl_ms: None,
        }
    }

    pub fn with_ttl(mut self, ttl_ms: Option<u64>) -> Self {
        self.reservation_ttl_ms = ttl_ms;
        self
    }

    pub fn ledger(&self) -> &ReservationLedger {
        &self.ledger
    }

    pub fn ledger_mut(&mut self) -> &mut ReservationLedger {
        &mut self.ledger
    }

    /// Execute the selected legacy CPU action through the controlled lifecycle.
    ///
    /// Every failure after a reservation attempts to release it. If release
    /// itself fails, the run is marked failed and the reservation remains
    /// visible in the ledger.
    pub fn execute(
        &mut self,
        request: &ControllerRequest,
        cancel: Option<Arc<AtomicBool>>,
    ) -> Result<ControllerRun, String> {
        request.validate()?;
        let selected = request
            .shadow_plan
            .selected_candidate()
            .ok_or_else(|| "controller requires a selected feasible candidate".to_string())?;
        let mut run = ControllerRun::new(request, selected);
        run.transition(ControllerState::Validated, "request and plan validated")?;
        if selected.feasibility != super::shadow_planner::Feasibility::Feasible {
            run.transition(ControllerState::Rejected, "selected candidate is not feasible")?;
            run.error = Some("selected candidate is not feasible".to_string());
            return Ok(run);
        }
        if request.shadow_plan.executed {
            run.transition(ControllerState::Rejected, "shadow plan was already executed")?;
            run.error = Some("shadow plan was already executed".to_string());
            return Ok(run);
        }
        if request.shadow_plan.policy.policy_id != request.policy.policy_id
            && !request
                .policy
                .is_stricter_or_equal_than(&request.shadow_plan.policy)
        {
            run.transition(ControllerState::Rejected, "policy mismatch")?;
            run.error = Some("controller policy is not compatible with the plan policy".to_string());
            return Ok(run);
        }
        let inference_action = selected
            .actions
            .iter()
            .find(|action| action.kind == ActionKind::RunInference);
        let Some(inference_action) = inference_action else {
            run.transition(ControllerState::Unsupported, "no executable inference action")?;
            run.error = Some("selected plan has no RunInference action".to_string());
            return Ok(run);
        };
        if request.workload.mode != super::shadow_planner::ExecutionMode::LegacyCpu {
            run.transition(
                ControllerState::Unsupported,
                "controller only supports legacy CPU execution",
            )?;
            run.error = Some("controller only supports legacy CPU execution".to_string());
            return Ok(run);
        }
        if !request.policy.allows(ActionKind::RunInference, AutonomyClass::B)
            || !request.confirmed
        {
            run.transition(ControllerState::Rejected, "policy/authorization rejected execution")?;
            run.error = Some("execution requires policy permission and explicit confirmation".to_string());
            return Ok(run);
        }
        run.transition(ControllerState::Authorized, "policy and confirmation authorized execution")?;

        let budget = request.workload.host_budget_bytes;
        if budget == 0 {
            run.transition(ControllerState::Rejected, "missing host budget")?;
            run.error = Some("plan has no positive host budget".to_string());
            return Ok(run);
        }
        let reservation = match self.ledger.request(
            format!("controller:{}", run.execution_id),
            inference_action.action_id.clone(),
            ResourceId::new(
                request.workload.model_fingerprint.clone(),
                ResourceKind::HostMapping,
                "managed-host-budget",
            ),
            MemoryDomain::Host,
            budget,
            crate::profiling::now_unix_ms(),
            self.reservation_ttl_ms,
        ) {
            Ok(id) => id,
            Err(error) => {
                run.transition(ControllerState::Failed, "reservation request failed")?;
                run.error = Some(error);
                return Ok(run);
            }
        };
        run.reservations = self.ledger.reservations.clone();
        run.transition(ControllerState::Reserved, "RAMforge host reservation acquired")?;

        let threads = if request.threads == 0 {
            std::thread::available_parallelism()
                .map(|value| value.get())
                .unwrap_or(1)
        } else {
            request.threads
        };
        let runtime_config = match crate::runtime_config::RuntimeConfig::new(
            threads,
            budget,
            false,
            0,
            true,
            true,
        ) {
            Ok(config) => config,
            Err(error) => {
                let _ = self.ledger.release(&reservation);
                run.reservations = self.ledger.reservations.clone();
                run.transition(ControllerState::Failed, "runtime configuration rejected")?;
                run.error = Some(error.to_string());
                return Ok(run);
            }
        };
        let mut engine = match crate::inference::InferenceEngine::new_with_runtime_config(
            &request.model_path,
            runtime_config,
        ) {
            Ok(engine) => engine,
            Err(error) => {
                let _ = self.ledger.release(&reservation);
                run.reservations = self.ledger.reservations.clone();
                run.transition(ControllerState::Failed, "engine construction failed")?;
                run.error = Some(error);
                return Ok(run);
            }
        };
        engine.set_profiling(true);
        run.transition(ControllerState::Prepared, "legacy inference engine prepared")?;
        if cancel
            .as_ref()
            .map(|token| token.load(Ordering::Relaxed))
            .unwrap_or(false)
        {
            let _ = self.ledger.release(&reservation);
            run.reservations = self.ledger.reservations.clone();
            run.transition(ControllerState::Cancelled, "cancelled before execution")?;
            return Ok(run);
        }
        run.transition(ControllerState::Executing, "legacy inference started")?;
        let sampler = crate::sampling::Sampler::new(
            request.temperature,
            request.top_k,
            request.top_p,
        );
        let mut output = String::new();
        let generation = engine.generate_with_callback(
            &request.prompt,
            request.max_tokens,
            &sampler,
            |piece| {
                if cancel
                    .as_ref()
                    .map(|token| token.load(Ordering::Relaxed))
                    .unwrap_or(false)
                {
                    return Err("cancelled during generation".to_string());
                }
                output.push_str(piece);
                Ok(())
            },
        );
        let outcome = match generation {
            Ok(outcome) => outcome,
            Err(error) => {
                let cancelled = cancel
                    .as_ref()
                    .map(|token| token.load(Ordering::Relaxed))
                    .unwrap_or(false);
                let _ = self.ledger.release(&reservation);
                run.reservations = self.ledger.reservations.clone();
                if cancelled {
                    run.transition(ControllerState::Cancelled, "generation cancelled")?;
                } else {
                    run.transition(ControllerState::Failed, "generation failed")?;
                }
                run.error = Some(error);
                return Ok(run);
            }
        };
        run.output_text = Some(outcome.generated_text.clone());
        let memory = engine.memory_report();
        let generation_profile = engine.generation_profile();
        run.observations = controller_observations(
            &run,
            &memory,
            &generation_profile,
            &outcome,
            &output,
        );
        run.transition(ControllerState::Observed, "runtime observations captured")?;

        let reconciliation = reconcile(
            budget,
            memory.ramforge_peak_bytes,
            memory.process_rss_bytes,
            &outcome,
            &output,
            generation_profile.io.logical_tensor_bytes,
            generation_profile.io.bytes_read,
        );
        run.reconciliation = Some(reconciliation.clone());
        run.transition(ControllerState::Reconciled, "observed state reconciled")?;
        let quality = if outcome.generated_token_ids.is_empty() || output.is_empty() {
            ControllerQuality::EmptyOutput
        } else {
            ControllerQuality::NonEmptyOutput
        };
        let promoted = reconciliation.status == ReconciliationStatus::Reconciled
            && quality == ControllerQuality::NonEmptyOutput;
        run.evaluation = Some(ControllerEvaluation {
            quality,
            promoted,
            notes: vec![
                "quality is not a full semantic evaluation".to_string(),
                "promotion here means controller acceptance, not persistent strategy promotion"
                    .to_string(),
            ],
        });
        run.transition(ControllerState::Evaluated, "output and reconciliation evaluated")?;
        let _ = self.ledger.release(&reservation);
        run.reservations = self.ledger.reservations.clone();
        if reconciliation.status == ReconciliationStatus::Mismatch {
            run.transition(ControllerState::Rejected, "reconciliation mismatch")?;
            run.error = Some("reconciliation mismatch; output is not promoted".to_string());
        } else {
            run.transition(ControllerState::Completed, "controlled execution completed")?;
        }
        run.validate()?;
        Ok(run)
    }
}

impl ExecutionController {
    /// Run a continuous session through the controller audit boundary.
    ///
    /// The session owns its own per-request reservations and lifecycle; this
    /// method merges that audit ledger into the controller's ledger so the
    /// session is not a bypass path. It does not claim native execution
    /// authority beyond the engine supplied by the caller.
    pub fn execute_continuous<E: super::continuous::ContinuousEngine>(
        &mut self,
        input: super::continuous::ContinuousRunInput,
        engine: &mut E,
    ) -> Result<super::continuous::ContinuousSessionReport, String> {
        let report = super::continuous::run_continuous_session(engine, input)?;
        for reservation in &report.reservations.reservations {
            match self
                .ledger
                .reservations
                .iter_mut()
                .find(|existing| existing.id == reservation.id)
            {
                Some(existing) => *existing = reservation.clone(),
                None => self.ledger.reservations.push(reservation.clone()),
            }
        }
        Ok(report)
    }
}

impl Default for ExecutionController {
    fn default() -> Self {
        Self::new()
    }
}

fn controller_observations(
    run: &ControllerRun,
    memory: &crate::memory_report::MemoryReport,
    generation: &crate::inference::GenerationProfile,
    outcome: &crate::inference::GenerationOutcome,
    output: &str,
) -> Vec<ControllerObservation> {
    let mut identity = ObservationIdentity::shadow(run.workload_id.clone(), run.plan_id.clone());
    identity.phase = ObservationPhase::Observed;
    identity.measured = true;
    identity.execution_id = Some(run.execution_id.clone());
    identity.candidate_id = Some(run.candidate_id.clone());
    let mut observations = Vec::new();
    let mut push = |metric: &str, numeric: Option<f64>, text: Option<String>, unit: &str| {
        observations.push(ControllerObservation {
            identity: identity.clone(),
            at_unix_ms: crate::profiling::now_unix_ms(),
            metric: metric.to_string(),
            numeric_value: numeric,
            text_value: text,
            unit: unit.to_string(),
            source: "legacy-cpu controller observation".to_string(),
            evidence_class: EvidenceClass::DirectObserved,
            confidence_bps: Some(10_000),
        });
    };
    push(
        "managed_peak_bytes",
        Some(memory.ramforge_peak_bytes as f64),
        None,
        "bytes",
    );
    push(
        "managed_budget_bytes",
        Some(memory.ramforge_budget_bytes as f64),
        None,
        "bytes",
    );
    push(
        "process_rss_bytes",
        memory.process_rss_bytes.map(|value| value as f64),
        None,
        "bytes",
    );
    push(
        "generated_tokens",
        Some(outcome.generated_token_ids.len() as f64),
        None,
        "tokens",
    );
    push(
        "generation_total_ns",
        Some(generation.runtime.total.as_nanos() as f64),
        None,
        "ns",
    );
    push(
        "logical_tensor_bytes",
        Some(generation.io.logical_tensor_bytes as f64),
        None,
        "bytes",
    );
    push(
        "physical_bytes",
        Some(generation.io.bytes_read as f64),
        None,
        "bytes",
    );
    push(
        "output_text",
        None,
        Some(output.to_string()),
        "text",
    );
    push(
        "stop_reason",
        None,
        Some(outcome.stop_reason.label().to_string()),
        "label",
    );
    observations
}

#[allow(clippy::too_many_arguments)]
fn reconcile(
    requested_budget: u64,
    observed_peak: u64,
    process_rss: Option<u64>,
    outcome: &crate::inference::GenerationOutcome,
    output: &str,
    logical_bytes: u64,
    physical_bytes: u64,
) -> ControllerReconciliation {
    let mut checks = Vec::new();
    let budget_status = if observed_peak <= requested_budget {
        ReconciliationStatus::Reconciled
    } else {
        ReconciliationStatus::Mismatch
    };
    checks.push(ReconciliationCheck {
        name: "managed-host-budget".to_string(),
        status: budget_status,
        detail: format!(
            "requested {requested_budget} bytes; observed managed peak {observed_peak} bytes"
        ),
    });
    checks.push(ReconciliationCheck {
        name: "native-allocation".to_string(),
        status: ReconciliationStatus::UnsupportedObservation,
        detail: "legacy CPU does not expose a native allocation acceptance record".to_string(),
    });
    checks.push(ReconciliationCheck {
        name: "output".to_string(),
        status: if outcome.generated_token_ids.is_empty() || output.is_empty() {
            ReconciliationStatus::Mismatch
        } else {
            ReconciliationStatus::Reconciled
        },
        detail: format!(
            "generated {} token(s), output {} bytes",
            outcome.generated_token_ids.len(),
            output.len()
        ),
    });
    checks.push(ReconciliationCheck {
        name: "read-accounting".to_string(),
        status: if logical_bytes > 0 && physical_bytes > 0 {
            ReconciliationStatus::Reconciled
        } else {
            ReconciliationStatus::Unknown
        },
        detail: format!("logical {logical_bytes} bytes; physical {physical_bytes} bytes"),
    });
    let status = if checks
        .iter()
        .any(|check| check.status == ReconciliationStatus::Mismatch)
    {
        ReconciliationStatus::Mismatch
    } else if checks
        .iter()
        .any(|check| check.status == ReconciliationStatus::UnsupportedObservation)
    {
        ReconciliationStatus::PartiallyReconciled
    } else if checks
        .iter()
        .any(|check| check.status == ReconciliationStatus::Unknown)
    {
        ReconciliationStatus::Unknown
    } else {
        ReconciliationStatus::Reconciled
    };
    ControllerReconciliation {
        status,
        checks,
        requested_budget_bytes: requested_budget,
        observed_peak_bytes: Some(observed_peak),
        native_accepted: None,
        notes: vec![
            "RAMforge reservation is a logical budget reservation, not a native allocation"
                .to_string(),
            "process RSS is reported separately from managed peak".to_string(),
            process_rss
                .map(|value| format!("process RSS observed: {value} bytes"))
                .unwrap_or_else(|| "process RSS unavailable".to_string()),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime_intel::capability_model::CapabilityRegistry;
    use crate::runtime_intel::resource_model::{
        DomainCapacity, ObservationPhase, ResourceSnapshot, RESOURCE_MODEL_SCHEMA_VERSION,
    };
    use crate::runtime_intel::shadow_planner::{
        default_planners_for, PlannerOptions, PlanningObjective, PlanningSnapshot,
        ShadowPlanner, ShadowPlannerConfig,
    };
    use crate::runtime_intel::proposal::QualityRequirement;

    fn observation(metric: &str) -> ControllerObservation {
        let mut identity = ObservationIdentity::shadow("w", "p");
        identity.phase = ObservationPhase::Observed;
        identity.measured = true;
        ControllerObservation {
            identity,
            at_unix_ms: Some(1),
            metric: metric.to_string(),
            numeric_value: Some(1.0),
            text_value: None,
            unit: "bytes".to_string(),
            source: "test".to_string(),
            evidence_class: EvidenceClass::DirectObserved,
            confidence_bps: Some(10_000),
        }
    }

    fn workload(host_budget: u64) -> WorkloadDescriptor {
        WorkloadDescriptor {
            schema_version: SHADOW_PLANNER_SCHEMA_VERSION,
            workload_id: "test-workload".to_string(),
            model_fingerprint: Some("model".to_string()),
            architecture: Some("qwen2".to_string()),
            mode: ExecutionMode::LegacyCpu,
            device: None,
            model_bytes: 1_000,
            tensor_payload_bytes: 1_000,
            persistent_bytes: 100,
            average_layer_bytes: 100,
            largest_layer_bytes: 150,
            layer_count: 4,
            host_streaming: true,
            context_tokens: 512,
            prompt_tokens: 16,
            max_output_tokens: 8,
            max_sequences: 2,
            kv_bytes_per_sequence: 100,
            kv_domain: MemoryDomain::Host,
            scratch_bytes: 100,
            activation_bytes_per_sequence: 50,
            host_budget_bytes: host_budget,
            vram_budget_bytes: 0,
            storage_budget_bytes: 0,
            objective: PlanningObjective::Balanced,
            policy: AutonomyPolicy::default(),
        }
    }

    fn snapshot(host_budget: u64) -> PlanningSnapshot {
        PlanningSnapshot {
            schema_version: SHADOW_PLANNER_SCHEMA_VERSION,
            captured_at_unix_ms: Some(1),
            resources: ResourceSnapshot {
                schema_version: RESOURCE_MODEL_SCHEMA_VERSION,
                captured_at_unix_ms: Some(1),
                resources: Vec::new(),
                capacities: vec![DomainCapacity {
                    domain: MemoryDomain::Host,
                    physical_bytes: Some(host_budget),
                    budget_bytes: Some(host_budget),
                    used_bytes: Some(0),
                    peak_bytes: Some(0),
                    reserved_bytes: 0,
                    headroom_bytes: 0,
                    provenance: vec!["test".to_string()],
                }],
                provenance: vec!["test".to_string()],
            },
            capabilities: CapabilityRegistry::pinned(),
            quality: QualityRequirement::not_required(),
            prediction: None,
            provenance: vec!["test".to_string()],
        }
    }

    fn request_with_policy(policy: AutonomyPolicy) -> ControllerRequest {
        let budget = 64 * 1024 * 1024;
        let workload = workload(budget);
        let snapshot = snapshot(budget);
        let options = PlannerOptions::from_workload(&workload, &snapshot);
        let planner = ShadowPlanner::new(
            default_planners_for(&workload, &snapshot, options),
            ShadowPlannerConfig::default(),
        )
        .unwrap();
        let plan = planner.plan(&workload, &snapshot).unwrap();
        ControllerRequest {
            schema_version: CONTROLLER_SCHEMA_VERSION,
            request_id: "test".to_string(),
            model_path: "/nonexistent/model.gguf".to_string(),
            prompt: "hello".to_string(),
            max_tokens: 4,
            temperature: 0.0,
            top_k: None,
            top_p: None,
            threads: 1,
            policy,
            confirmed: true,
            reservation_ttl_ms: None,
            shadow_plan: plan,
            workload,
        }
    }

    #[test]
    fn observation_requires_value_and_identity() {
        assert!(observation("x").validate().is_ok());
        let mut invalid = observation("x");
        invalid.numeric_value = None;
        assert!(invalid.validate().is_err());
    }

    #[test]
    fn terminal_transitions_are_immutable() {
        assert!(!ControllerState::Completed.can_transition_to(ControllerState::Executing));
        assert!(ControllerState::Received.can_transition_to(ControllerState::Validated));
        assert!(!ControllerState::Validated.can_transition_to(ControllerState::Completed));
    }

    #[test]
    fn request_requires_confirmation() {
        let mut request = request_with_policy(AutonomyPolicy::default());
        request.confirmed = false;
        assert!(request.validate().is_err());
    }

    #[test]
    fn request_rejects_more_permissive_policy() {
        let mut policy = AutonomyPolicy::default();
        policy.allowed_classes.push(AutonomyClass::D);
        let request = request_with_policy(policy);
        assert!(request.validate().is_err());
    }

    #[test]
    fn request_rejects_workload_mismatch() {
        let mut request = request_with_policy(AutonomyPolicy::default());
        request.workload.workload_id = "other".to_string();
        assert!(request.validate().is_err());
    }

    #[test]
    fn request_rejects_non_legacy_workload() {
        let mut request = request_with_policy(AutonomyPolicy::default());
        request.workload.mode = ExecutionMode::ForgeCoreCpu;
        assert!(request.validate().is_err());
    }

    #[test]
    fn request_rejects_already_executed_shadow_plan() {
        let mut request = request_with_policy(AutonomyPolicy::default());
        request.shadow_plan.executed = true;
        assert!(request.validate().is_err());
    }

    #[test]
    fn policy_denying_execution_class_rejects_without_native_access() {
        let mut policy = AutonomyPolicy::default();
        policy.policy_id = "class-a-only".to_string();
        policy.allowed_classes = vec![AutonomyClass::A];
        let request = request_with_policy(policy);
        request.validate().expect("request is structurally valid");
        let mut controller = ExecutionController::new();
        let run = controller
            .execute(&request, None)
            .expect("controller returns a rejected run instead of failing");
        assert_eq!(run.state, ControllerState::Rejected);
        assert_eq!(
            run.transitions.last().map(|transition| transition.to),
            Some(ControllerState::Rejected)
        );
        assert!(run.error.is_some());
        assert!(run.reservations.is_empty());
        assert!(controller.ledger().reservations.is_empty());
    }

    #[test]
    fn engine_failure_after_reservation_releases_the_reservation() {
        let request = request_with_policy(AutonomyPolicy::default());
        let mut controller = ExecutionController::new();
        let run = controller
            .execute(&request, None)
            .expect("controller returns a failed run");
        assert_eq!(run.state, ControllerState::Failed);
        assert!(run.error.is_some());
        assert!(!run.reservations.is_empty());
        assert!(run
            .reservations
            .iter()
            .all(|reservation| reservation.status == crate::runtime_intel::resource_model::ReservationStatus::Released));
        assert_eq!(controller.ledger().active_bytes(&MemoryDomain::Host), 0);
    }

    #[test]
    fn non_terminal_run_can_request_recovery() {
        let request = request_with_policy(AutonomyPolicy::default());
        let candidate = request.shadow_plan.selected_candidate().unwrap();
        let mut run = ControllerRun::new(&request, candidate);
        run.transition(ControllerState::Validated, "validated").unwrap();
        run.mark_recovery_required("simulated crash leaves unresolved reservations")
            .unwrap();
        assert_eq!(run.state, ControllerState::RecoveryRequired);
        assert!(run.is_terminal());
        assert!(run.validate().is_ok());
    }

    #[test]
    fn reconciliation_mismatch_is_not_reconciled() {
        let outcome = crate::inference::GenerationOutcome {
            generated_token_ids: vec![1],
            generated_text: "x".to_string(),
            prompt_tokens: 1,
            configured_max_tokens: 1,
            context_length: 16,
            stop_reason: crate::inference::StopReason::MaxTokens,
            eos_token_id: None,
            eos_encountered: false,
            token_ids_sample: vec![1],
            kv_cache_reset: true,
            token_history_reset: true,
            sampler_is_stateless: true,
        };
        let report = reconcile(100, 101, None, &outcome, "x", 10, 10);
        assert_eq!(report.status, ReconciliationStatus::Mismatch);
        assert!(!report.validate().is_ok() || report.status != ReconciliationStatus::Reconciled);
    }
}
