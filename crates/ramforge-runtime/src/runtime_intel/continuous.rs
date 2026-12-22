//! R10.4 continuous iteration-level execution.
//!
//! The session owns request lifecycle, admission, per-request sampling and
//! observation. A [`ContinuousEngine`] owns the native batch/decode boundary.
//! New requests are admitted at iteration boundaries while other sequences are
//! already decoding; completed sequences are removed and their sequence slots
//! are returned. This module never claims that logical sequence removal frees
//! physical memory.

use std::collections::{BTreeMap, VecDeque};
use std::time::Instant;

use rand::rngs::StdRng;
use rand::SeedableRng;
use serde::{Deserialize, Serialize};

use super::controller::{ControllerState, ControllerTransition};
use super::events::{
    decide_replan, EventQueueStats, ReplanAction, ReplanRecord, RuntimeEvent, RuntimeEventKind,
    RuntimeEventQueue,
};
use super::proposal::{ActionKind, AutonomyClass, AutonomyPolicy};
use super::resource_model::{
    MemoryDomain, ReservationId, ReservationLedger, ResourceId, ResourceKind,
};
use super::scheduler::{
    BatchOutcome, DualAdmission, DualBudgetLimits, RequestSpec, SamplingSpec, Scheduler,
    SchedulerConfig, SchedulerPolicy,
};
use crate::sampling::Sampler;

pub const CONTINUOUS_SCHEMA_VERSION: u32 = 1;
/// Decode every iteration at weight 4; lower weights are served less often.
pub const DECODE_WEIGHT_SCALE: u32 = 4;
/// Budgeting consumes at most a 2:1 decode/prefill cost ratio. The raw measured
/// ratio is retained for service accounting; the clamp prevents a noisy early
/// estimate from starving prefill.
pub const MAX_BUDGET_DECODE_PREFILL_RATIO: u64 = 2;

fn default_weight() -> u32 {
    DECODE_WEIGHT_SCALE
}

pub const MAX_STAGE_COST_SAMPLES: usize = 64;

fn median_u64(values: &mut [u64]) -> u64 {
    if values.is_empty() {
        return 0;
    }
    values.sort_unstable();
    values[values.len() / 2]
}

/// Returns (median, MAD in bps, drift in bps). Drift compares the first and
/// second halves of the bounded sample window.
fn robust_stage_stats(samples: &std::collections::VecDeque<u64>) -> (u64, u64, u64) {
    if samples.is_empty() {
        return (0, 10_000, 0);
    }
    let mut values = samples.iter().copied().collect::<Vec<_>>();
    let median = median_u64(&mut values);
    let mut deviations = values
        .iter()
        .map(|value| value.abs_diff(median))
        .collect::<Vec<_>>();
    let mad = median_u64(&mut deviations);
    let mad_bps = mad
        .saturating_mul(10_000)
        .checked_div(median)
        .unwrap_or(10_000);
    let split = values.len() / 2;
    let drift_bps = if values.len() >= 4 {
        let mut first = values[..split].to_vec();
        let mut second = values[split..].to_vec();
        let first_med = median_u64(&mut first);
        let second_med = median_u64(&mut second);
        first_med
            .abs_diff(second_med)
            .saturating_mul(10_000)
            .checked_div(first_med)
            .unwrap_or(0)
    } else {
        0
    };
    (median, mad_bps, drift_bps)
}

/// Convert a token capacity into a remaining prefill token budget after decode
/// consumed its measured cost. Units are nanoseconds per token; a 1:1 fallback
/// is used when estimates are unavailable.
pub fn cost_normalized_prefill_budget(
    capacity_tokens: u32,
    prefill_unit_ns: u64,
    decode_unit_ns: u64,
    decode_tokens: u32,
) -> u32 {
    let budget_ns = u64::from(capacity_tokens).saturating_mul(prefill_unit_ns.max(1));
    let decode_cost_ns = u64::from(decode_tokens).saturating_mul(decode_unit_ns.max(1));
    (budget_ns.saturating_sub(decode_cost_ns) / prefill_unit_ns.max(1))
        .min(u64::from(capacity_tokens)) as u32
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContinuousRequestState {
    Pending,
    Queued,
    Admitted,
    Prefilling,
    Decoding,
    Completed,
    Cancelled,
    Expired,
    Failed,
    Rejected,
    RecoveryRequired,
}

impl ContinuousRequestState {
    pub fn terminal(self) -> bool {
        matches!(
            self,
            Self::Completed
                | Self::Cancelled
                | Self::Expired
                | Self::Failed
                | Self::Rejected
                | Self::RecoveryRequired
        )
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Queued => "queued",
            Self::Admitted => "admitted",
            Self::Prefilling => "prefilling",
            Self::Decoding => "decoding",
            Self::Completed => "completed",
            Self::Cancelled => "cancelled",
            Self::Expired => "expired",
            Self::Failed => "failed",
            Self::Rejected => "rejected",
            Self::RecoveryRequired => "recovery-required",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContinuousRequest {
    pub request_id: u64,
    pub prompt: String,
    pub prompt_tokens: Vec<u32>,
    pub max_tokens: u32,
    pub sampling: SamplingSpec,
    pub stop_tokens: Vec<u32>,
    pub priority: u8,
    /// Relative deadline in milliseconds from submission to the scheduler.
    pub deadline_ms: Option<u64>,
    /// Deterministic arrival boundary. `None` means immediately eligible.
    pub arrival_iteration: Option<u64>,
    /// Wall-clock arrival offset from session start. `None` means immediately.
    pub arrival_after_ms: Option<u64>,
    /// Cancel at this iteration boundary, if the request is still active.
    pub cancel_iteration: Option<u64>,
    #[serde(default = "default_weight")]
    pub weight: u32,
    pub estimated_host_bytes: u64,
    pub estimated_vram_bytes: u64,
}

impl ContinuousRequest {
    pub fn validate(&self) -> Result<(), String> {
        if self.request_id == 0 {
            return Err("continuous request id must be greater than zero".to_string());
        }
        if self.prompt.is_empty() || self.prompt_tokens.is_empty() {
            return Err(format!(
                "continuous request {} has an empty prompt",
                self.request_id
            ));
        }
        if self.max_tokens == 0 {
            return Err(format!(
                "continuous request {} max_tokens must be positive",
                self.request_id
            ));
        }
        if self.stop_tokens.len() > 256 {
            return Err(format!(
                "continuous request {} has too many stop tokens",
                self.request_id
            ));
        }
        self.sampling.validate()?;
        if self.weight == 0 || self.weight > 64 {
            return Err(format!(
                "continuous request {} weight must be in 1..=64",
                self.request_id
            ));
        }
        if self.estimated_host_bytes == 0 && self.estimated_vram_bytes == 0 {
            return Err(format!(
                "continuous request {} has no resource estimate",
                self.request_id
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContinuousConfig {
    pub policy: SchedulerPolicy,
    pub max_queue: usize,
    pub max_active: usize,
    pub max_batch_tokens: u32,
    pub max_prefill_tokens_per_iteration: u32,
    pub max_iterations: u64,
    pub aging_ms: u64,
    pub max_aging_bonus: u32,
}

impl Default for ContinuousConfig {
    fn default() -> Self {
        Self {
            policy: SchedulerPolicy::Balanced,
            max_queue: 64,
            max_active: 4,
            max_batch_tokens: 512,
            max_prefill_tokens_per_iteration: 256,
            max_iterations: 100_000,
            aging_ms: 500,
            max_aging_bonus: 32,
        }
    }
}

impl ContinuousConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.max_queue == 0 || self.max_active == 0 {
            return Err("continuous queue and active limits must be positive".to_string());
        }
        if self.max_active > 256 {
            return Err("continuous max_active must be at most 256".to_string());
        }
        if self.max_batch_tokens == 0 || self.max_prefill_tokens_per_iteration == 0 {
            return Err("continuous batch token limits must be positive".to_string());
        }
        if self.max_iterations == 0 {
            return Err("continuous iteration budget must be positive".to_string());
        }
        if self.aging_ms == 0 {
            return Err("continuous aging interval must be positive".to_string());
        }
        Ok(())
    }
}

/// One native-batch contribution. A prefill step carries a prompt chunk; a
/// decode step carries one token.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContinuousStep {
    pub sequence: u32,
    pub tokens: Vec<u32>,
    pub start_position: u32,
    pub want_logits: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ContinuousStepOutput {
    pub sequence: u32,
    pub logits: Option<Vec<f32>>,
}

/// Native execution boundary for the continuous session.
pub trait ContinuousEngine {
    fn step(
        &mut self,
        steps: &[ContinuousStep],
    ) -> Result<Vec<ContinuousStepOutput>, String>;
    fn release_sequence(&mut self, sequence: u32) -> Result<(), String>;
    fn eos_token(&self) -> Option<u32>;
    fn context_length_per_sequence(&self) -> u32;
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContinuousRequestOutcome {
    pub request_id: u64,
    #[serde(default = "default_weight")]
    pub weight: u32,
    pub sequence: Option<u32>,
    pub state: ContinuousRequestState,
    pub prompt_tokens: u64,
    #[serde(default)]
    pub prefill_tokens: u64,
    #[serde(default)]
    pub decode_tokens: u64,
    pub generated_tokens: Vec<u32>,
    pub text: Option<String>,
    pub stop_reason: Option<String>,
    pub error: Option<String>,
    pub admitted_iteration: Option<u64>,
    pub admitted_at_ms: Option<u64>,
    #[serde(default)]
    pub admitted_at_ns: Option<u64>,
    pub first_token_iteration: Option<u64>,
    pub first_token_at_ms: Option<u64>,
    #[serde(default)]
    pub first_token_at_ns: Option<u64>,
    pub completed_iteration: Option<u64>,
    pub completed_at_ms: Option<u64>,
    #[serde(default)]
    pub completed_at_ns: Option<u64>,
    pub queue_wait_ms: Option<u64>,
    #[serde(default)]
    pub service_cost_ns: u64,
    #[serde(default)]
    pub weighted_service_ns: u64,
    #[serde(default)]
    pub deadline_ms: Option<u64>,
    #[serde(default = "default_deadline_state")]
    pub deadline_state: String,
    #[serde(default)]
    pub configuration_version: u64,
    #[serde(default)]
    pub configuration_identity: String,
    #[serde(default)]
    pub request_configuration_version: u64,
    #[serde(default)]
    pub policy_version: String,
}

fn default_deadline_state() -> String {
    "unknown".to_string()
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdaptationRecord {
    pub iteration: u64,
    pub decision: String,
    pub trigger: String,
    pub before: u32,
    pub after: u32,
    pub prefill_wall_ewma_ns: u64,
    pub decode_wall_ewma_ns: u64,
    pub backlog: usize,
    pub rationale: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContinuousIteration {
    pub iteration: u64,
    pub elapsed_ms: u64,
    pub active_before: usize,
    pub admitted: Vec<u64>,
    pub queued: usize,
    pub prefilling: usize,
    pub decoding: usize,
    pub completed: Vec<u64>,
    pub cancelled: Vec<u64>,
    pub failed: Vec<u64>,
    pub batch_sequences: usize,
    pub batch_tokens: u64,
    pub prefill_tokens: u64,
    pub decode_tokens: u64,
    #[serde(default)]
    pub prefill_by_request: BTreeMap<u64, u64>,
    #[serde(default)]
    pub decode_by_request: BTreeMap<u64, u64>,
    pub effective_prefill_budget: u32,
    pub adaptation: Option<AdaptationRecord>,
    pub wall_ns: u64,
    pub host_reserved_bytes: u64,
    pub vram_reserved_bytes: u64,
    pub explanation: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StageCalibrationRecord {
    pub stage: String,
    pub predicted_ns: f64,
    pub observed_ns: f64,
    pub interval_low_ns: f64,
    pub interval_high_ns: f64,
    /// Explicit abstention: the predictor declines to issue an estimate for
    /// this record (for example because its interval is too wide or its scope
    /// does not match the current workload).
    #[serde(default)]
    pub abstained: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StageCalibrationReport {
    pub samples: usize,
    #[serde(default)]
    pub evaluated: usize,
    #[serde(default)]
    pub abstentions: usize,
    pub mae_ns: f64,
    pub mape_bps: u32,
    pub coverage_bps: u32,
    pub mean_width_bps: u32,
    pub underpredictions: usize,
    pub overpredictions: usize,
    #[serde(default)]
    pub signed_bias_bps: i64,
    #[serde(default)]
    pub drift_bps: i64,
    #[serde(default)]
    pub baseline_mae_ns: f64,
    #[serde(default)]
    pub improvement_vs_baseline_bps: i64,
    #[serde(default)]
    pub mean_baseline_mae_ns: f64,
    #[serde(default)]
    pub improvement_vs_mean_bps: i64,
    pub insufficient_evidence: bool,
}

fn bps_improvement(baseline: f64, candidate: f64) -> i64 {
    if baseline > 0.0 {
        (((baseline - candidate) / baseline) * 10_000.0) as i64
    } else {
        0
    }
}

pub fn evaluate_stage_calibration(records: &[StageCalibrationRecord]) -> StageCalibrationReport {
    let evaluated = records
        .iter()
        .filter(|record| !record.abstained)
        .collect::<Vec<_>>();
    let abstentions = records.len().saturating_sub(evaluated.len());
    if evaluated.is_empty() {
        return StageCalibrationReport {
            samples: records.len(),
            evaluated: 0,
            abstentions,
            mae_ns: 0.0,
            mape_bps: 0,
            coverage_bps: 0,
            mean_width_bps: 0,
            underpredictions: 0,
            overpredictions: 0,
            signed_bias_bps: 0,
            drift_bps: 0,
            baseline_mae_ns: 0.0,
            improvement_vs_baseline_bps: 0,
            mean_baseline_mae_ns: 0.0,
            improvement_vs_mean_bps: 0,
            insufficient_evidence: true,
        };
    }
    let n = evaluated.len() as f64;
    let mean_observed =
        evaluated.iter().map(|record| record.observed_ns).sum::<f64>() / n;
    let mut abs_error = 0.0;
    let mut baseline_error = 0.0;
    let mut mean_baseline_error = 0.0;
    let mut rel_error = 0.0;
    let mut signed_rel = Vec::with_capacity(evaluated.len());
    let mut covered = 0usize;
    let mut width = 0.0;
    let mut under = 0usize;
    let mut over = 0usize;
    for record in &evaluated {
        let error = (record.predicted_ns - record.observed_ns).abs();
        abs_error += error;
        baseline_error += record.observed_ns.abs();
        mean_baseline_error += (record.observed_ns - mean_observed).abs();
        if record.observed_ns > 0.0 {
            let relative = error / record.observed_ns;
            rel_error += relative;
            signed_rel.push((record.predicted_ns - record.observed_ns) / record.observed_ns);
        } else {
            signed_rel.push(0.0);
        }
        if record.observed_ns >= record.interval_low_ns
            && record.observed_ns <= record.interval_high_ns
        {
            covered += 1;
        }
        if record.observed_ns > record.predicted_ns {
            under += 1;
        } else if record.observed_ns < record.predicted_ns {
            over += 1;
        }
        if record.predicted_ns > 0.0 {
            width += (record.interval_high_ns - record.interval_low_ns) / record.predicted_ns;
        }
    }
    let mae_ns = abs_error / n;
    let baseline_mae_ns = baseline_error / n;
    let mean_baseline_mae_ns = mean_baseline_error / n;
    let signed_bias_bps = ((signed_rel.iter().sum::<f64>() / n) * 10_000.0) as i64;
    let drift_bps = if signed_rel.len() >= 4 {
        let midpoint = signed_rel.len() / 2;
        let first = signed_rel[..midpoint].iter().sum::<f64>() / midpoint as f64;
        let second =
            signed_rel[midpoint..].iter().sum::<f64>() / (signed_rel.len() - midpoint) as f64;
        ((second - first) * 10_000.0) as i64
    } else {
        0
    };
    StageCalibrationReport {
        samples: records.len(),
        evaluated: evaluated.len(),
        abstentions,
        mae_ns,
        baseline_mae_ns,
        improvement_vs_baseline_bps: bps_improvement(baseline_mae_ns, mae_ns),
        mean_baseline_mae_ns,
        improvement_vs_mean_bps: bps_improvement(mean_baseline_mae_ns, mae_ns),
        mape_bps: ((rel_error / n) * 10_000.0) as u32,
        coverage_bps: ((covered as f64 / n) * 10_000.0) as u32,
        mean_width_bps: ((width / n) * 10_000.0) as u32,
        underpredictions: under,
        overpredictions: over,
        signed_bias_bps,
        drift_bps,
        insufficient_evidence: evaluated.len() < 10,
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StageCostEstimate {
    pub prefill_ns_per_token: u64,
    pub decode_ns_per_token: u64,
    pub prefill_samples: u64,
    pub decode_samples: u64,
    pub decode_to_prefill_bps: u64,
    #[serde(default)]
    pub prefill_median_ns_per_token: u64,
    #[serde(default)]
    pub decode_median_ns_per_token: u64,
    #[serde(default)]
    pub prefill_mad_bps: u64,
    #[serde(default)]
    pub decode_mad_bps: u64,
    #[serde(default)]
    pub prefill_drift_bps: u64,
    #[serde(default)]
    pub decode_drift_bps: u64,
    #[serde(default)]
    pub prefill_interval_low_ns: u64,
    #[serde(default)]
    pub prefill_interval_high_ns: u64,
    #[serde(default)]
    pub decode_interval_low_ns: u64,
    #[serde(default)]
    pub decode_interval_high_ns: u64,
    pub prefill_uncertainty_bps: u16,
    pub decode_uncertainty_bps: u16,
    pub prefill_stale: bool,
    pub decode_stale: bool,
    pub fallback: bool,
    pub source: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContinuousObservation {
    pub measured: bool,
    #[serde(default)]
    pub configuration_version: u64,
    #[serde(default)]
    pub estimator_version: String,
    pub source: String,
    pub iterations: u64,
    pub max_active: usize,
    pub max_queued: usize,
    pub max_batch_tokens: u64,
    pub max_host_reserved_bytes: u64,
    pub max_vram_reserved_bytes: u64,
    pub sequence_slots: usize,
    pub session_wall_ns: u64,
    #[serde(default)]
    pub stage_cost: Option<StageCostEstimate>,
    pub event_stats: EventQueueStats,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContinuousReconciliation {
    pub status: String,
    pub submitted: usize,
    pub completed: usize,
    pub failed: usize,
    pub cancelled: usize,
    pub rejected: usize,
    pub ledger_active_bytes: u64,
    pub sequences_remaining: usize,
    pub checks: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContinuousTotals {
    pub submitted: u64,
    pub admitted: u64,
    pub completed: u64,
    pub failed: u64,
    pub cancelled: u64,
    pub rejected: u64,
    pub generated_tokens: u64,
    pub prompt_tokens: u64,
    #[serde(default)]
    pub prefill_tokens: u64,
    #[serde(default)]
    pub decode_tokens: u64,
    #[serde(default)]
    pub deadline_misses: u64,
    #[serde(default)]
    pub deadline_expired: u64,
    pub iterations: u64,
    pub wall_ns: u64,
    pub tokens_per_second: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContinuousSessionReport {
    pub schema_version: u32,
    #[serde(default)]
    pub configuration_version: u64,
    pub session_id: String,
    pub workload_id: String,
    pub plan_id: String,
    pub gep: ContinuousGepGate,
    pub state: ControllerState,
    pub transitions: Vec<ControllerTransition>,
    pub config: ContinuousConfig,
    pub policy: AutonomyPolicy,
    pub iterations: Vec<ContinuousIteration>,
    pub adaptations: Vec<AdaptationRecord>,
    pub events: Vec<RuntimeEvent>,
    pub replans: Vec<ReplanRecord>,
    pub outcomes: Vec<ContinuousRequestOutcome>,
    pub reservations: ReservationLedger,
    pub observation: ContinuousObservation,
    pub reconciliation: ContinuousReconciliation,
    pub totals: ContinuousTotals,
    #[serde(default)]
    pub drained: bool,
    #[serde(default)]
    pub target_duration_ms: Option<u64>,
    #[serde(default)]
    pub duration_reached: bool,
    #[serde(default)]
    pub replenished_requests: u64,
    pub session_error: Option<String>,
    pub limitations: Vec<String>,
}

impl ContinuousSessionReport {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != CONTINUOUS_SCHEMA_VERSION {
            return Err(format!(
                "unsupported continuous report schema {}",
                self.schema_version
            ));
        }
        if self.session_id.trim().is_empty() || self.plan_id.trim().is_empty() {
            return Err("continuous report identity is empty".to_string());
        }
        self.config.validate()?;
        self.policy.validate()?;
        self.reservations.validate()?;
        for outcome in &self.outcomes {
            if !outcome.state.terminal() && self.state.terminal() {
                // A terminal session may retain a non-terminal request only if
                // it was explicitly marked recovery-required, which is terminal.
                return Err(format!(
                    "terminal continuous session has non-terminal request {}",
                    outcome.request_id
                ));
            }
        }
        if self.observation.max_active > self.config.max_active {
            return Err("observed active peak exceeds configuration".to_string());
        }
        for adaptation in &self.adaptations {
            if adaptation.after == 0
                || adaptation.after > self.config.max_prefill_tokens_per_iteration
            {
                return Err("adaptation escaped the configured prefill bound".to_string());
            }
        }
        Ok(())
    }
}

/// Session-level result of the Global Execution Planner. The continuous loop
/// enforces this gate before admitting any request; per-iteration admission is
/// then delegated to the scheduler/admission planner.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContinuousGepGate {
    pub schema_version: u32,
    pub plan_id: String,
    pub workload_id: String,
    pub feasible: bool,
    pub abstained: bool,
    pub selected_candidate: Option<String>,
    pub explanation: String,
}

impl ContinuousGepGate {
    pub fn validate(&self, workload_id: &str) -> Result<(), String> {
        if self.schema_version != super::shadow_planner::SHADOW_PLANNER_SCHEMA_VERSION {
            return Err("continuous GEP gate schema mismatch".to_string());
        }
        if self.plan_id.trim().is_empty() {
            return Err("continuous GEP gate has no plan id".to_string());
        }
        if self.workload_id != workload_id {
            return Err("continuous GEP gate workload mismatch".to_string());
        }
        if self.abstained || !self.feasible || self.selected_candidate.is_none() {
            return Err(format!(
                "continuous GEP gate is not feasible: {}",
                self.explanation
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContinuousRunInput {
    #[serde(default)]
    pub configuration_version: u64,
    pub session_id: String,
    pub workload_id: String,
    pub plan_id: String,
    pub gep: ContinuousGepGate,
    pub requests: Vec<ContinuousRequest>,
    pub config: ContinuousConfig,
    pub policy: AutonomyPolicy,
    pub confirmed: bool,
    pub host_budget_bytes: u64,
    pub vram_budget_bytes: u64,
    pub headroom_bytes: u64,
    pub vram_domain: MemoryDomain,
    #[serde(default)]
    pub drain_at_iteration: Option<u64>,
    /// Optional wall-clock target for a duration-based session. When set, the
    /// session replenishes from the initial request templates to stay active
    /// until the target is reached, then stops replenishment, drains accepted
    /// work and exits.
    #[serde(default)]
    pub target_duration_ms: Option<u64>,
}

struct ActiveRequest {
    request: ContinuousRequest,
    sequence: u32,
    weight: u32,
    decode_deficit: u32,
    prefill_served: u64,
    decode_served: u64,
    virtual_service_ns: u64,
    state: ContinuousRequestState,
    prefill_offset: usize,
    generated: Vec<u32>,
    sampler: Sampler,
    rng: StdRng,
    effective_limit: u32,
    first_token_iteration: Option<u64>,
    first_token_at_ms: Option<u64>,
    reservations: Vec<ReservationId>,
    cancel_iteration: Option<u64>,
}

fn release_sequence_tracked(
    engine: &mut dyn ContinuousEngine,
    sequence: u32,
    unreleased_sequences: &mut Vec<u32>,
) -> Result<(), String> {
    match engine.release_sequence(sequence) {
        Ok(()) => Ok(()),
        Err(error) => {
            if !unreleased_sequences.contains(&sequence) {
                unreleased_sequences.push(sequence);
            }
            Err(error)
        }
    }
}

fn release_failure_message(release: &Result<(), String>, ledger_ok: bool) -> Option<String> {
    match (release, ledger_ok) {
        (Ok(()), true) => None,
        (Err(error), false) => Some(format!("{error}; reservation release failed")),
        (Err(error), true) => Some(error.clone()),
        (Ok(()), false) => Some("reservation release failed".to_string()),
    }
}

pub fn run_continuous_session<E: ContinuousEngine>(
    engine: &mut E,
    input: ContinuousRunInput,
) -> Result<ContinuousSessionReport, String> {
    input.config.validate()?;
    if input.target_duration_ms == Some(0) {
        return Err("continuous target duration must be positive".to_string());
    }
    input.policy.validate()?;
    if !input.confirmed {
        return Err("continuous execution requires explicit confirmation".to_string());
    }
    if !input.policy.allows(ActionKind::RunInference, AutonomyClass::B) {
        return Err("continuous execution is not authorized by the policy".to_string());
    }
    if input.host_budget_bytes == 0 {
        return Err("continuous execution requires a positive host budget".to_string());
    }
    input.gep.validate(&input.workload_id)?;
    if input.requests.is_empty() {
        return Err("continuous execution requires at least one request".to_string());
    }
    let mut seen = std::collections::BTreeSet::new();
    for request in &input.requests {
        request.validate()?;
        if !seen.insert(request.request_id) {
            return Err(format!(
                "duplicate continuous request id {}",
                request.request_id
            ));
        }
        if request.prompt_tokens.len() >= engine.context_length_per_sequence() as usize {
            return Err(format!(
                "request {} prompt {} tokens fills per-sequence context {}",
                request.request_id,
                request.prompt_tokens.len(),
                engine.context_length_per_sequence()
            ));
        }
    }

    let started = Instant::now();
    let started_ms = crate::profiling::now_unix_ms().unwrap_or(0);
    let mut scheduler = Scheduler::new(SchedulerConfig {
        policy: input.config.policy,
        max_queue: input.config.max_queue,
        max_batch_requests: input.config.max_active,
        // Admission is slot/budget bounded; prompt chunking is bounded per
        // iteration, so a long prompt must not be failed at admission.
        max_batch_tokens: u32::MAX,
        aging_ms: input.config.aging_ms,
        max_aging_bonus: input.config.max_aging_bonus,
    })?;
    let limits = DualBudgetLimits::new(
        Some(input.host_budget_bytes),
        Some(input.vram_budget_bytes),
    )
    .with_headroom(
        input.headroom_bytes,
        if input.vram_budget_bytes > 0 {
            input.headroom_bytes
        } else {
            0
        },
    );
    let mut admission = DualAdmission::new(limits);
    let mut ledger = ReservationLedger::default();
    let template_requests = input.requests.clone();
    let max_initial_request_id = template_requests
        .iter()
        .map(|request| request.request_id)
        .max()
        .unwrap_or(0);
    let mut next_replenished_id = max_initial_request_id.saturating_add(1);
    let mut replenish_cursor = 0usize;
    let mut replenished_requests = 0u64;
    let target_duration_ms = input.target_duration_ms;
    let mut duration_reached = false;
    let mut request_lookup: BTreeMap<u64, ContinuousRequest> = input
        .requests
        .iter()
        .cloned()
        .map(|request| (request.request_id, request))
        .collect();
    // Finite sessions start with their full request list. Duration sessions
    // treat the supplied workload as a bounded template pool and feed at most
    // max_active requests in flight so shutdown can drain cleanly near target.
    let mut pending: VecDeque<ContinuousRequest> = if target_duration_ms.is_some() {
        VecDeque::new()
    } else {
        input.requests.into_iter().collect()
    };
    let mut active: BTreeMap<u64, ActiveRequest> = BTreeMap::new();
    let mut outcomes: BTreeMap<u64, ContinuousRequestOutcome> = BTreeMap::new();
    let mut free_sequences: VecDeque<u32> = (0..input.config.max_active as u32).collect();
    let mut unreleased_sequences: Vec<u32> = Vec::new();
    let mut iterations = Vec::new();
    let mut adaptations = Vec::new();
    let mut events = RuntimeEventQueue::new(128, 50);
    let mut replans = Vec::new();
    let mut transitions = Vec::new();
    let mut effective_prefill_budget = input.config.max_prefill_tokens_per_iteration;
    let mut prefill_wall_ewma = 0u64;
    let mut decode_wall_ewma = 0u64;
    let mut prefill_samples = 0u64;
    let mut last_prefill_iteration = 0u64;
    let mut last_decode_iteration = 0u64;
    let mut prefill_cost_window: std::collections::VecDeque<u64> =
        std::collections::VecDeque::with_capacity(MAX_STAGE_COST_SAMPLES);
    let mut decode_cost_window: std::collections::VecDeque<u64> =
        std::collections::VecDeque::with_capacity(MAX_STAGE_COST_SAMPLES);
    let mut prefill_median = 0u64;
    let mut decode_median = 0u64;
    let mut prefill_mad_bps = 10_000u64;
    let mut decode_mad_bps = 10_000u64;
    let mut prefill_drift_bps = 0u64;
    let mut decode_drift_bps = 0u64;
    let mut prefill_interval_low_ns = 0u64;
    let mut prefill_interval_high_ns = 0u64;
    let mut decode_interval_low_ns = 0u64;
    let mut decode_interval_high_ns = 0u64;
    let mut decode_samples = 0u64;
    let mut session_state = ControllerState::Received;
    push_session_transition(
        &mut transitions,
        &mut session_state,
        ControllerState::Validated,
        "continuous workload validated",
    )?;
    push_session_transition(
        &mut transitions,
        &mut session_state,
        ControllerState::Authorized,
        "policy and confirmation authorized continuous execution",
    )?;
    push_session_transition(
        &mut transitions,
        &mut session_state,
        ControllerState::Reserved,
        "continuous admission budgets and reservation ledger established",
    )?;
    push_session_transition(
        &mut transitions,
        &mut session_state,
        ControllerState::Prepared,
        "continuous engine prepared",
    )?;

    let mut totals = ContinuousTotals {
        submitted: 0,
        admitted: 0,
        completed: 0,
        failed: 0,
        cancelled: 0,
        rejected: 0,
        generated_tokens: 0,
        prompt_tokens: 0,
        prefill_tokens: 0,
        decode_tokens: 0,
        deadline_misses: 0,
        deadline_expired: 0,
        iterations: 0,
        wall_ns: 0,
        tokens_per_second: 0.0,
    };
    let mut submitted_total = pending.len();
    let mut max_active = 0usize;
    let mut max_queued = 0usize;
    let mut max_batch_tokens = 0u64;
    let mut max_host_reserved = 0u64;
    let mut max_vram_reserved = 0u64;
    let mut executing_started = false;
    let mut engine_error: Option<String> = None;

    for iteration in 0..input.config.max_iterations {
        let iteration_started = Instant::now();
        let now_ms = crate::profiling::now_unix_ms().unwrap_or(started_ms);
        let elapsed_ms = duration_ms(started.elapsed());
        let active_before = active.len();
        let target_reached = target_duration_ms
            .is_some_and(|target| duration_ns(started.elapsed()) >= target.saturating_mul(1_000_000));
        if target_reached {
            duration_reached = true;
        }
        let admission_paused = input
            .drain_at_iteration
            .is_some_and(|drain| iteration >= drain)
            || target_reached;

        // Controlled replenishment for duration-based sessions: keep at most
        // max_active requests in flight, cycling the supplied templates with
        // fresh ids. Replenishment stops as soon as the target duration is
        // reached so accepted work can drain cleanly.
        if target_duration_ms.is_some()
            && !target_reached
            && !template_requests.is_empty()
        {
            let in_flight = active.len() + pending.len() + scheduler.queued_count();
            let mut needed = input.config.max_active.max(1).saturating_sub(in_flight);
            while needed > 0 {
                let mut template = template_requests[replenish_cursor % template_requests.len()].clone();
                let round = (replenish_cursor / template_requests.len()) as u64;
                replenish_cursor = replenish_cursor.saturating_add(1);
                if round == 0 {
                    // First pass preserves the original workload request ids.
                } else {
                    if next_replenished_id == 0 {
                        return Err("continuous replenishment request id overflow".to_string());
                    }
                    template.request_id = next_replenished_id;
                    next_replenished_id = next_replenished_id.saturating_add(1);
                    replenished_requests = replenished_requests.saturating_add(1);
                }
                template.arrival_iteration = None;
                template.arrival_after_ms = None;
                template.cancel_iteration = None;
                template.sampling.seed = template
                    .sampling
                    .seed
                    .wrapping_add(round.wrapping_mul(0x9E37_79B9_7F4A_7C15));
                template.validate()?;
                request_lookup.insert(template.request_id, template.clone());
                pending.push_back(template);
                submitted_total = submitted_total.saturating_add(1);
                needed = needed.saturating_sub(1);
            }
        }

        // Arrivals are accepted only at this safe iteration boundary.
        let mut due = Vec::new();
        let mut still_pending = VecDeque::new();
        while let Some(request) = pending.pop_front() {
            let iteration_due = request
                .arrival_iteration
                .is_none_or(|arrival| arrival <= iteration);
            let time_due = request
                .arrival_after_ms
                .is_none_or(|arrival| arrival <= elapsed_ms);
            if iteration_due && time_due && !admission_paused {
                due.push(request);
            } else {
                still_pending.push_back(request);
            }
        }
        pending = still_pending;
        let mut queued_now = 0usize;
        for request in due {
            totals.submitted += 1;
            totals.prompt_tokens += request.prompt_tokens.len() as u64;
            let scheduler_spec = RequestSpec {
                request_id: request.request_id,
                prompt: request.prompt.clone(),
                prompt_tokens: u32::try_from(request.prompt_tokens.len()).unwrap_or(u32::MAX),
                max_tokens: request.max_tokens,
                priority: request.priority,
                deadline_ms: request.deadline_ms,
                sampling: request.sampling.clone(),
                stop_tokens: request.stop_tokens.clone(),
                estimated_host_bytes: request.estimated_host_bytes,
                estimated_vram_bytes: request.estimated_vram_bytes,
            };
            match scheduler.submit(scheduler_spec, now_ms) {
                Ok(_) => {
                    queued_now += 1;
                    record_runtime_event(
                        &mut events,
                        &mut replans,
                        continuous_event(
                            RuntimeEventKind::RequestArrival,
                            &input.session_id,
                            Some(request.request_id),
                            Some(&input.plan_id),
                            format!("arrival:{}", request.request_id),
                            now_ms,
                            true,
                        ),
                        true,
                    );
                    outcomes.insert(
                        request.request_id,
                        ContinuousRequestOutcome {
                            request_id: request.request_id,
                            weight: request.weight,
                            sequence: None,
                            state: ContinuousRequestState::Queued,
                            prompt_tokens: request.prompt_tokens.len() as u64,
                            prefill_tokens: 0,
                            decode_tokens: 0,
                            generated_tokens: Vec::new(),
                            text: None,
                            stop_reason: None,
                            error: None,
                            admitted_iteration: None,
                            admitted_at_ms: None,
                            admitted_at_ns: None,
                            first_token_iteration: None,
                            first_token_at_ms: None,
                            first_token_at_ns: None,
                            completed_iteration: None,
                            completed_at_ms: None,
                            completed_at_ns: None,
                            queue_wait_ms: None,
                            service_cost_ns: 0,
                            weighted_service_ns: 0,
                            deadline_ms: request.deadline_ms,
                            deadline_state: "pending".to_string(),
                            configuration_version: input.configuration_version,
                            configuration_identity: format!(
                                "runtime-config-v{}",
                                input.configuration_version
                            ),
                            request_configuration_version: input.configuration_version,
                            policy_version: "autonomy-default-v1".to_string(),
                        },
                    );
                }
                Err(error) => {
                    totals.rejected += 1;
                    outcomes.insert(
                        request.request_id,
                        ContinuousRequestOutcome {
                            request_id: request.request_id,
                            weight: request.weight,
                            sequence: None,
                            state: ContinuousRequestState::Rejected,
                            prompt_tokens: request.prompt_tokens.len() as u64,
                            prefill_tokens: 0,
                            decode_tokens: 0,
                            generated_tokens: Vec::new(),
                            text: None,
                            stop_reason: None,
                            error: Some(error),
                            admitted_iteration: None,
                            admitted_at_ms: None,
                            admitted_at_ns: None,
                            first_token_iteration: None,
                            first_token_at_ms: None,
                            first_token_at_ns: None,
                            completed_iteration: None,
                            completed_at_ms: None,
                            completed_at_ns: None,
                            queue_wait_ms: None,
                            service_cost_ns: 0,
                            weighted_service_ns: 0,
                            deadline_ms: request.deadline_ms,
                            deadline_state: "pending".to_string(),
                            configuration_version: input.configuration_version,
                            configuration_identity: format!(
                                "runtime-config-v{}",
                                input.configuration_version
                            ),
                            request_configuration_version: input.configuration_version,
                            policy_version: "autonomy-default-v1".to_string(),
                        },
                    );
                }
            }
        }

        // Cancel active requests at a safe boundary.
        let cancel_ids = active
            .iter()
            .filter(|(_, active)| {
                active
                    .cancel_iteration
                    .is_some_and(|cancel| cancel <= iteration)
            })
            .map(|(id, _)| *id)
            .collect::<Vec<_>>();
        let mut cancelled_now = Vec::new();
        for id in cancel_ids {
            if let Some(mut active_request) = active.remove(&id) {
                let released =
                    release_sequence_tracked(engine, active_request.sequence, &mut unreleased_sequences);
                let ledger_ok = release_request_reservations(&mut ledger, &mut active_request);
                let failure = release_failure_message(&released, ledger_ok);
                let state = if failure.is_none() {
                    ContinuousRequestState::Cancelled
                } else {
                    ContinuousRequestState::RecoveryRequired
                };
                record_runtime_event(
                    &mut events,
                    &mut replans,
                    continuous_event(
                        RuntimeEventKind::RequestCancellation,
                        &input.session_id,
                        Some(id),
                        Some(&input.plan_id),
                        format!("cancellation:{id}"),
                        now_ms,
                        true,
                    ),
                    true,
                );
                scheduler.cancel_active(id, now_ms, "cancelled at iteration boundary", &mut admission);
                if let Some(outcome) = outcomes.get_mut(&id) {
                    outcome.state = state;
                    outcome.completed_iteration = Some(iteration);
                    outcome.completed_at_ms = Some(now_ms);
                    outcome.completed_at_ns = Some(duration_ns(started.elapsed()));
                    outcome.stop_reason = Some("cancelled".to_string());
                    outcome.generated_tokens = active_request.generated.clone();
                    outcome.error = failure;
                }
                totals.generated_tokens += active_request.generated.len() as u64;
                if state == ContinuousRequestState::Cancelled {
                    free_sequences.push_back(active_request.sequence);
                    totals.cancelled += 1;
                } else {
                    totals.failed += 1;
                }
                cancelled_now.push(id);
            }
        }

        // Admit only into free sequence slots.
        let free_slots = input.config.max_active.saturating_sub(active.len());
        let mut admitted_now = Vec::new();
        if free_slots > 0 {
            if let Some(plan) = scheduler.form_continuous_admission(
                now_ms,
                &mut admission,
                free_slots,
                u32::MAX,
            ) {
                scheduler.start_batch(&plan, now_ms)?;
                for spec in plan.requests {
                    let Some(sequence) = free_sequences.pop_front() else {
                        scheduler.fail_active(
                            spec.request_id,
                            now_ms,
                            "no free sequence slot after admission",
                            &mut admission,
                        );
                        continue;
                    };
                    let Some(request) = request_lookup.get(&spec.request_id).cloned() else {
                        free_sequences.push_back(sequence);
                        scheduler.fail_active(
                            spec.request_id,
                            now_ms,
                            "admitted request metadata disappeared",
                            &mut admission,
                        );
                        continue;
                    };
                    let reservations = match reserve_request(
                        &mut ledger,
                        &input.plan_id,
                        &input.session_id,
                        &request,
                        &input.vram_domain,
                        crate::profiling::now_unix_ms(),
                    ) {
                        Ok(reservations) => reservations,
                        Err(error) => {
                            free_sequences.push_back(sequence);
                            scheduler.fail_active(
                                spec.request_id,
                                now_ms,
                                &format!("reservation failed: {error}"),
                                &mut admission,
                            );
                            if let Some(outcome) = outcomes.get_mut(&spec.request_id) {
                                outcome.state = ContinuousRequestState::Failed;
                                outcome.error = Some(format!("reservation failed: {error}"));
                                outcome.completed_iteration = Some(iteration);
                                outcome.completed_at_ms = Some(now_ms);
                    outcome.completed_at_ns = Some(duration_ns(started.elapsed()));
                            }
                            totals.failed += 1;
                            continue;
                        }
                    };
                    let context_limit = engine.context_length_per_sequence() as usize;
                    let available = context_limit.saturating_sub(request.prompt_tokens.len());
                    let effective_limit = usize::try_from(request.max_tokens)
                        .unwrap_or(usize::MAX)
                        .min(available)
                        .max(1);
                    let sampler = Sampler::new(
                        request.sampling.temperature,
                        request.sampling.top_k.map(|value| value as usize),
                        request.sampling.top_p,
                    );
                    let rng = StdRng::seed_from_u64(request.sampling.seed);
                    let cancel_iteration = request.cancel_iteration;
                    let active_request = ActiveRequest {
                        weight: request.weight,
                        decode_deficit: DECODE_WEIGHT_SCALE,
                        prefill_served: 0,
                        decode_served: 0,
                        virtual_service_ns: 0,
                        request,
                        sequence,
                        state: ContinuousRequestState::Prefilling,
                        prefill_offset: 0,
                        generated: Vec::new(),
                        sampler,
                        rng,
                        effective_limit: u32::try_from(effective_limit).unwrap_or(u32::MAX),
                        first_token_iteration: None,
                        first_token_at_ms: None,
                        reservations,
                        cancel_iteration,
                    };
                    if let Some(outcome) = outcomes.get_mut(&spec.request_id) {
                        outcome.state = ContinuousRequestState::Prefilling;
                        outcome.sequence = Some(sequence);
                        outcome.admitted_iteration = Some(iteration);
                        outcome.admitted_at_ms = Some(now_ms);
                        outcome.admitted_at_ns = Some(duration_ns(started.elapsed()));
                    }
                    // Record the queue wait from the scheduler's own record.
                    if let Some(record) = scheduler.record(spec.request_id) {
                        if let Some(outcome) = outcomes.get_mut(&spec.request_id) {
                            outcome.queue_wait_ms = Some(record.queue_wait_ms(now_ms));
                        }
                    }
                    active.insert(spec.request_id, active_request);
                    admitted_now.push(spec.request_id);
                    record_runtime_event(
                        &mut events,
                        &mut replans,
                        continuous_event(
                            RuntimeEventKind::RequestAdmission,
                            &input.session_id,
                            Some(spec.request_id),
                            Some(&input.plan_id),
                            format!("admission:{}", spec.request_id),
                            now_ms,
                            true,
                        ),
                        free_slots > 1,
                    );
                    totals.admitted += 1;
                }
            }
        }

        // Mirror scheduler terminal transitions (expiry, cancellation, admission
        // failure) into the continuous outcome map exactly once.
        for outcome in outcomes.values_mut() {
            if outcome.state.terminal() {
                continue;
            }
            let Some(record) = scheduler.record(outcome.request_id) else {
                continue;
            };
            match record.state {
                super::scheduler::RequestState::Expired => {
                    outcome.state = ContinuousRequestState::Expired;
                    outcome.completed_iteration = Some(iteration);
                    outcome.completed_at_ms = Some(now_ms);
                    outcome.completed_at_ns = Some(duration_ns(started.elapsed()));
                    outcome.error = record.error.clone();
                    totals.failed += 1;
                }
                super::scheduler::RequestState::Cancelled => {
                    outcome.state = ContinuousRequestState::Cancelled;
                    outcome.completed_iteration = Some(iteration);
                    outcome.completed_at_ms = Some(now_ms);
                    outcome.completed_at_ns = Some(duration_ns(started.elapsed()));
                    outcome.error = record.error.clone();
                }
                super::scheduler::RequestState::Failed => {
                    outcome.state = ContinuousRequestState::Failed;
                    outcome.completed_iteration = Some(iteration);
                    outcome.completed_at_ms = Some(now_ms);
                    outcome.completed_at_ns = Some(duration_ns(started.elapsed()));
                    outcome.error = record.error.clone();
                    totals.failed += 1;
                }
                _ => {}
            }
        }

        if !executing_started && !active.is_empty() {
            push_session_transition(
                &mut transitions,
                &mut session_state,
                ControllerState::Executing,
                "first continuous native step started",
            )?;
            executing_started = true;
        }

        // Build one mixed native batch: new prompt chunks plus one decode
        // token per already-decoding request.
        let mut steps = Vec::new();
        let mut decode_tokens = 0u32;
        let mut decode_by_request: BTreeMap<u64, u64> = BTreeMap::new();
        (prefill_median, prefill_mad_bps, prefill_drift_bps) =
            robust_stage_stats(&prefill_cost_window);
        (decode_median, decode_mad_bps, decode_drift_bps) =
            robust_stage_stats(&decode_cost_window);
        let prefill_spread = prefill_median
            .saturating_mul(prefill_mad_bps)
            .saturating_div(10_000)
            .max(prefill_median / 10);
        let decode_spread = decode_median
            .saturating_mul(decode_mad_bps)
            .saturating_div(10_000)
            .max(decode_median / 10);
        prefill_interval_low_ns = prefill_median.saturating_sub(prefill_spread.saturating_mul(2));
        prefill_interval_high_ns = prefill_median.saturating_add(prefill_spread.saturating_mul(2));
        decode_interval_low_ns = decode_median.saturating_sub(decode_spread.saturating_mul(2));
        decode_interval_high_ns = decode_median.saturating_add(decode_spread.saturating_mul(2));
        let prefill_unit_ns = if prefill_median > 0 {
            prefill_median
        } else if prefill_wall_ewma > 0 {
            prefill_wall_ewma
        } else if decode_wall_ewma > 0 {
            decode_wall_ewma
        } else {
            1
        };
        let decode_unit_ns = if decode_median > 0 {
            decode_median
        } else if decode_wall_ewma > 0 {
            decode_wall_ewma
        } else {
            prefill_unit_ns
        };
        for active_request in active.values_mut() {
            if active_request.state == ContinuousRequestState::Decoding {
                active_request.decode_deficit = active_request
                    .decode_deficit
                    .saturating_add(active_request.weight);
                if active_request.decode_deficit < DECODE_WEIGHT_SCALE {
                    continue;
                }
                active_request.decode_deficit = active_request
                    .decode_deficit
                    .saturating_sub(DECODE_WEIGHT_SCALE);
                active_request.decode_served = active_request.decode_served.saturating_add(1);
                active_request.virtual_service_ns = active_request
                    .virtual_service_ns
                    .saturating_add(decode_unit_ns);
                totals.decode_tokens = totals.decode_tokens.saturating_add(1);
                if let Some(outcome) = outcomes.get_mut(&active_request.request.request_id) {
                    outcome.decode_tokens = outcome.decode_tokens.saturating_add(1);
                    outcome.service_cost_ns = outcome
                        .service_cost_ns
                        .saturating_add(decode_unit_ns);
                }
                let position = active_request
                    .request
                    .prompt_tokens
                    .len()
                    .saturating_add(active_request.generated.len().saturating_sub(1));
                let token = *active_request
                    .generated
                    .last()
                    .ok_or_else(|| "decoding request has no generated token".to_string())?;
                steps.push(ContinuousStep {
                    sequence: active_request.sequence,
                    tokens: vec![token],
                    start_position: u32::try_from(position)
                        .map_err(|_| "decode position exceeds u32".to_string())?,
                    want_logits: true,
                });
                decode_tokens = decode_tokens.saturating_add(1);
            }
        }
        let mut prefill_by_request: BTreeMap<u64, u64> = BTreeMap::new();
        // Cost-normalized stage budget: decode consumes measured decode cost
        // from the same iteration budget that admits prefill tokens. When
        // estimates are unavailable the ratio defaults to 1:1 (token fallback).
        let capacity_tokens = effective_prefill_budget.min(input.config.max_batch_tokens);
        let conservative_decode_ns = if decode_mad_bps > 2_000 {
            decode_interval_high_ns.max(decode_unit_ns)
        } else {
            decode_unit_ns
        };
        let budget_decode_unit_ns = conservative_decode_ns
            .min(prefill_unit_ns.saturating_mul(MAX_BUDGET_DECODE_PREFILL_RATIO));
        let mut prefill_budget = cost_normalized_prefill_budget(
            capacity_tokens,
            prefill_unit_ns,
            budget_decode_unit_ns,
            decode_tokens,
        );
        let mut prefill_tokens_this = 0u64;
        // Fair-share the prefill budget across all requests that still need
        // prompt tokens. Without this, the first request in map order can
        // monopolize every iteration and starve later arrivals.
        let prefilling_ids = active
            .iter()
            .filter(|(_, active_request)| {
                active_request.state == ContinuousRequestState::Prefilling
                    && active_request.prefill_offset
                        < active_request.request.prompt_tokens.len()
            })
            .map(|(id, _)| *id)
            .collect::<Vec<_>>();
        // Weighted prefill: allocate the bounded prefill budget by configured
        // weight, ordering ties by accumulated weighted prefill service so a
        // large prompt cannot monopolize every iteration.
        let mut prefilling_ids = prefilling_ids;
        prefilling_ids.sort_by_key(|id| {
            let active_request = &active[id];
            (
                active_request
                    .virtual_service_ns
                    .saturating_mul(1_000)
                    / u64::from(active_request.weight.max(1)),
                *id,
            )
        });
        let total_weight: u64 = prefilling_ids
            .iter()
            .filter_map(|id| active.get(id))
            .map(|active_request| u64::from(active_request.weight.max(1)))
            .sum();
        let mut remaining_weight = total_weight;
        for id in prefilling_ids {
            let Some(active_request) = active.get_mut(&id) else {
                continue;
            };
            let weight = u64::from(active_request.weight.max(1));
            let fair_share = u64::from(prefill_budget)
                .saturating_mul(weight)
                .saturating_add(remaining_weight.saturating_sub(1))
                .checked_div(remaining_weight)
                .unwrap_or(0)
                .max(1)
                .min(u64::from(prefill_budget)) as u32;
            let remaining = active_request
                .request
                .prompt_tokens
                .len()
                .saturating_sub(active_request.prefill_offset);
            let take = remaining.min(fair_share as usize);
            if take > 0 {
                let start = active_request.prefill_offset;
                let end = start.saturating_add(take);
                let tokens = active_request.request.prompt_tokens[start..end].to_vec();
                let completes_prompt = end == active_request.request.prompt_tokens.len();
                prefill_tokens_this = prefill_tokens_this.saturating_add(take as u64);
                totals.prefill_tokens = totals.prefill_tokens.saturating_add(take as u64);
                active_request.prefill_served = active_request
                    .prefill_served
                    .saturating_add(take as u64);
                let prefill_cost = (take as u64).saturating_mul(prefill_unit_ns);
                active_request.virtual_service_ns = active_request
                    .virtual_service_ns
                    .saturating_add(prefill_cost);
                steps.push(ContinuousStep {
                    sequence: active_request.sequence,
                    tokens,
                    start_position: u32::try_from(start)
                        .map_err(|_| "prefill position exceeds u32".to_string())?,
                    want_logits: completes_prompt,
                });
                active_request.prefill_offset = end;
                prefill_budget = prefill_budget.saturating_sub(take as u32);
                *prefill_by_request.entry(id).or_insert(0) += take as u64;
                if let Some(outcome) = outcomes.get_mut(&id) {
                    outcome.prefill_tokens = outcome
                        .prefill_tokens
                        .saturating_add(take as u64);
                    outcome.service_cost_ns = outcome
                        .service_cost_ns
                        .saturating_add(prefill_cost);
                }
            }
            remaining_weight = remaining_weight.saturating_sub(weight);
        }
        if steps.is_empty() {
            if active.is_empty()
                && pending.is_empty()
                && scheduler.queued_count() == 0
                && !(target_duration_ms.is_some() && !duration_reached)
            {
                break;
            }
            if active.is_empty() && !pending.is_empty() {
                if admission_paused {
                    break;
                }
                // Future arrivals still exist. Advance the iteration clock
                // without ending the session or failing work that has not
                // arrived yet. A short sleep avoids a hot idle loop for
                // wall-clock arrivals.
                std::thread::sleep(std::time::Duration::from_millis(1));
                continue;
            }
            // No active work could be formed. Fail queued work explicitly
            // rather than spin silently.
            if active.is_empty() {
                let now = crate::profiling::now_unix_ms().unwrap_or(started_ms);
                for id in scheduler.fail_pending(
                    now,
                    "no active work and queued requests could not be admitted",
                ) {
                    totals.failed += 1;
                    if let Some(outcome) = outcomes.get_mut(&id) {
                        outcome.state = ContinuousRequestState::Failed;
                        outcome.error = Some(
                            "no active work and queued requests could not be admitted".to_string(),
                        );
                        outcome.completed_iteration = Some(iteration);
                        outcome.completed_at_ms = Some(now);
                        outcome.completed_at_ns = Some(duration_ns(started.elapsed()));
                    }
                }
                break;
            }
            continue;
        }

        let batch_tokens = steps.iter().map(|step| step.tokens.len() as u64).sum();
        max_batch_tokens = max_batch_tokens.max(batch_tokens);
        let outputs = match engine.step(&steps) {
            Ok(outputs) => outputs,
            Err(error) => {
                // A native batch failure is context-level, not attributable to
                // one sequence. Release every active sequence and reservation
                // and report the session as failed rather than leaking state.
                let ids = active.keys().copied().collect::<Vec<_>>();
                for id in ids {
                    if let Some(mut active_request) = active.remove(&id) {
                        let released = release_sequence_tracked(
                            engine,
                            active_request.sequence,
                            &mut unreleased_sequences,
                        );
                        let ledger_ok =
                            release_request_reservations(&mut ledger, &mut active_request);
                        if released.is_ok() {
                            free_sequences.push_back(active_request.sequence);
                        }
                        let failure = release_failure_message(&released, ledger_ok);
                        let scheduler_error = format!("native continuous step failed: {error}");
                        scheduler.fail_active(
                            id,
                            now_ms,
                            &scheduler_error,
                            &mut admission,
                        );
                        if let Some(outcome) = outcomes.get_mut(&id) {
                            outcome.state = if failure.is_some() {
                                ContinuousRequestState::RecoveryRequired
                            } else {
                                ContinuousRequestState::Failed
                            };
                            outcome.generated_tokens = active_request.generated.clone();
                            outcome.error = Some(match failure {
                                Some(failure) => format!("{scheduler_error}; {failure}"),
                                None => scheduler_error,
                            });
                            outcome.completed_iteration = Some(iteration);
                            outcome.completed_at_ms = Some(now_ms);
                            outcome.completed_at_ns = Some(duration_ns(started.elapsed()));
                        }
                        totals.generated_tokens += active_request.generated.len() as u64;
                        totals.failed += 1;
                    }
                }
                engine_error = Some(error);
                break;
            }
        };
        if outputs.len() != steps.len() {
            engine_error = Some(format!(
                "continuous engine returned {} outputs for {} steps",
                outputs.len(),
                steps.len()
            ));
            for id in active.keys().copied().collect::<Vec<_>>() {
                if let Some(mut active_request) = active.remove(&id) {
                    let released = release_sequence_tracked(
                        engine,
                        active_request.sequence,
                        &mut unreleased_sequences,
                    );
                    let ledger_ok =
                        release_request_reservations(&mut ledger, &mut active_request);
                    if released.is_ok() {
                        free_sequences.push_back(active_request.sequence);
                    }
                    let failure = release_failure_message(&released, ledger_ok);
                    let scheduler_error = engine_error
                        .clone()
                        .unwrap_or_else(|| "engine output mismatch".to_string());
                    scheduler.fail_active(id, now_ms, &scheduler_error, &mut admission);
                    if let Some(outcome) = outcomes.get_mut(&id) {
                        outcome.state = if failure.is_some() {
                            ContinuousRequestState::RecoveryRequired
                        } else {
                            ContinuousRequestState::Failed
                        };
                        outcome.error = Some(match failure {
                            Some(failure) => format!("{scheduler_error}; {failure}"),
                            None => scheduler_error,
                        });
                        outcome.completed_iteration = Some(iteration);
                        outcome.completed_at_ms = Some(now_ms);
                        outcome.generated_tokens = active_request.generated.clone();
                        outcome.completed_at_ns = Some(duration_ns(started.elapsed()));
                    }
                    totals.generated_tokens += active_request.generated.len() as u64;
                    totals.failed += 1;
                }
            }
            break;
        }
        let mut logits_by_sequence: BTreeMap<u32, Vec<f32>> = BTreeMap::new();
        for (step, output) in steps.iter().zip(outputs.iter()) {
            if step.sequence != output.sequence {
                return Err("continuous engine output sequence mismatch".to_string());
            }
            if let Some(logits) = output.logits.clone() {
                logits_by_sequence.insert(output.sequence, logits);
            }
        }
        let mut completed_now = Vec::new();
        let mut failed_now = Vec::new();
        let active_ids = active.keys().copied().collect::<Vec<_>>();
        for id in active_ids {
            let sequence = match active.get(&id) {
                Some(active_request) => active_request.sequence,
                None => continue,
            };
            let Some(logits) = logits_by_sequence.get(&sequence) else {
                continue;
            };
            let sampled = {
                let active_request = active.get_mut(&id).expect("active request");
                active_request
                    .sampler
                    .sample_checked_with_rng(logits, &mut active_request.rng)
            };
            let token = match sampled {
                Ok(token) => token,
                Err(error) => {
                    let mut generated = Vec::new();
                    let mut release_failure = None;
                    let mut state = ContinuousRequestState::Failed;
                    if let Some(mut removed) = active.remove(&id) {
                        generated = removed.generated.clone();
                        let released = release_sequence_tracked(
                            engine,
                            removed.sequence,
                            &mut unreleased_sequences,
                        );
                        if released.is_ok() {
                            free_sequences.push_back(removed.sequence);
                        }
                        let ledger_ok =
                            release_request_reservations(&mut ledger, &mut removed);
                        release_failure = release_failure_message(&released, ledger_ok);
                        if release_failure.is_some() {
                            state = ContinuousRequestState::RecoveryRequired;
                        }
                    }
                    let scheduler_error = format!("sampling failed: {error}");
                    scheduler.fail_active(id, now_ms, &scheduler_error, &mut admission);
                    totals.generated_tokens += generated.len() as u64;
                    if let Some(outcome) = outcomes.get_mut(&id) {
                        outcome.state = state;
                        outcome.generated_tokens = generated;
                        outcome.error = Some(match release_failure {
                            Some(failure) => format!("{scheduler_error}; {failure}"),
                            None => scheduler_error,
                        });
                        outcome.completed_iteration = Some(iteration);
                        outcome.completed_at_ms = Some(now_ms);
                        outcome.completed_at_ns = Some(duration_ns(started.elapsed()));
                    }
                    totals.failed += 1;
                    failed_now.push(id);
                    continue;
                }
            };
            let stop_reason = {
                let active_request = active.get_mut(&id).expect("active request");
                active_request.generated.push(token);
                *decode_by_request.entry(id).or_insert(0) += 1;
                if active_request.first_token_iteration.is_none() {
                    active_request.first_token_iteration = Some(iteration);
                    active_request.first_token_at_ms = Some(now_ms);
                }
                if active_request.state == ContinuousRequestState::Prefilling {
                    active_request.state = ContinuousRequestState::Decoding;
                    scheduler.mark_decoding(id, now_ms);
                }
                let eos = engine.eos_token();
                if eos == Some(token) {
                    Some("eos".to_string())
                } else if active_request.request.stop_tokens.contains(&token) {
                    Some("stop".to_string())
                } else if active_request.generated.len() >= active_request.effective_limit as usize {
                    Some("length".to_string())
                } else {
                    None
                }
            };
            if let Some(outcome) = outcomes.get_mut(&id) {
                if outcome.first_token_iteration.is_none() {
                    outcome.first_token_iteration = Some(iteration);
                    outcome.first_token_at_ms = Some(now_ms);
                    outcome.first_token_at_ns = Some(duration_ns(started.elapsed()));
                }
                if outcome.state == ContinuousRequestState::Prefilling {
                    outcome.state = ContinuousRequestState::Decoding;
                }
            }
            if let Some(stop_reason) = stop_reason {
                completed_now.push((id, stop_reason));
            }
        }
        for (id, stop_reason) in completed_now {
            let Some(mut active_request) = active.remove(&id) else {
                continue;
            };
            let release =
                release_sequence_tracked(engine, active_request.sequence, &mut unreleased_sequences);
            let ledger_ok = release_request_reservations(&mut ledger, &mut active_request);
            let error = release_failure_message(&release, ledger_ok);
            let state = if error.is_none() {
                ContinuousRequestState::Completed
            } else {
                ContinuousRequestState::RecoveryRequired
            };
            let text = None;
            let outcome = BatchOutcome {
                request_id: id,
                tokens: active_request.generated.clone(),
                text,
                stop_reason: Some(stop_reason.clone()),
                error: error.clone(),
                first_token_ms: active_request
                    .first_token_at_ms
                    .map(|first| first.saturating_sub(started_ms)),
            };
            if state == ContinuousRequestState::Completed {
                record_runtime_event(
                    &mut events,
                    &mut replans,
                    continuous_event(
                        RuntimeEventKind::RequestCompletion,
                        &input.session_id,
                        Some(id),
                        Some(&input.plan_id),
                        format!("completion:{id}"),
                        now_ms,
                        true,
                    ),
                    true,
                );
                scheduler.complete_request(&outcome, now_ms, &mut admission);
                free_sequences.push_back(active_request.sequence);
                totals.completed += 1;
                totals.generated_tokens += active_request.generated.len() as u64;
            } else {
                scheduler.fail_active(
                    id,
                    now_ms,
                    error.as_deref().unwrap_or("completion failed"),
                    &mut admission,
                );
                totals.failed += 1;
            }
            if let Some(record) = outcomes.get_mut(&id) {
                record.state = state;
                record.generated_tokens = outcome.tokens;
                record.stop_reason = outcome.stop_reason;
                record.error = error;
                record.completed_iteration = Some(iteration);
                record.completed_at_ms = Some(now_ms);
                record.completed_at_ns = Some(duration_ns(started.elapsed()));
            }
        }

        max_active = max_active.max(active.len());
        max_queued = max_queued.max(
            outcomes
                .values()
                .filter(|outcome| outcome.state == ContinuousRequestState::Queued)
                .count(),
        );
        max_host_reserved = max_host_reserved.max(ledger.active_bytes(&MemoryDomain::Host));
        max_vram_reserved = max_vram_reserved.max(ledger.active_bytes(&input.vram_domain));
        let iteration_wall_ns = duration_ns(iteration_started.elapsed());
        let mut adaptation_record = None;
        if prefill_tokens_this > 0 && decode_tokens == 0 {
            let per_prefill = iteration_wall_ns / prefill_tokens_this.max(1);
            prefill_wall_ewma = ewma(prefill_wall_ewma, per_prefill);
            prefill_samples += 1;
            prefill_cost_window.push_back(per_prefill);
            if prefill_cost_window.len() > MAX_STAGE_COST_SAMPLES {
                prefill_cost_window.pop_front();
            }
            last_prefill_iteration = iteration;
        } else if decode_tokens > 0 && prefill_tokens_this == 0 {
            let per_decode = iteration_wall_ns / u64::from(decode_tokens.max(1));
            decode_wall_ewma = ewma(decode_wall_ewma, per_decode);
            decode_samples += 1;
            decode_cost_window.push_back(per_decode);
            if decode_cost_window.len() > MAX_STAGE_COST_SAMPLES {
                decode_cost_window.pop_front();
            }
            last_decode_iteration = iteration;
        }
        if iteration >= 1 && iteration % 2 == 1 {
            let backlog = outcomes
                .values()
                .filter(|outcome| outcome.state == ContinuousRequestState::Queued)
                .count()
                .saturating_add(pending.len());
            if let Some((after, decision, rationale)) = adapt_prefill_budget(
                effective_prefill_budget,
                input.config.max_prefill_tokens_per_iteration,
                backlog,
                prefill_wall_ewma,
                decode_wall_ewma,
                prefill_samples,
                decode_samples,
                prefill_tokens_this,
            ) {
                let record = AdaptationRecord {
                    iteration,
                    decision: decision.to_string(),
                    trigger: "measured per-decode-token cost and backlog at a safe boundary"
                        .to_string(),
                    before: effective_prefill_budget,
                    after,
                    prefill_wall_ewma_ns: prefill_wall_ewma,
                    decode_wall_ewma_ns: decode_wall_ewma,
                    backlog,
                    rationale: rationale.to_string(),
                };
                adaptations.push(record.clone());
                record_runtime_event(
                    &mut events,
                    &mut replans,
                    continuous_event(
                        RuntimeEventKind::Adaptation,
                        &input.session_id,
                        None,
                        Some(&input.plan_id),
                        format!("adaptation:{iteration}"),
                        now_ms,
                        true,
                    ),
                    true,
                );
                adaptation_record = Some(record);
                effective_prefill_budget = after;
            }
        }
        let iteration_record = ContinuousIteration {
            iteration,
            elapsed_ms,
            active_before,
            admitted: admitted_now,
            queued: queued_now,
            prefilling: active
                .values()
                .filter(|active| active.state == ContinuousRequestState::Prefilling)
                .count(),
            decoding: active
                .values()
                .filter(|active| active.state == ContinuousRequestState::Decoding)
                .count(),
            completed: completed_now_ids(&active, &outcomes, iteration),
            cancelled: cancelled_now,
            failed: failed_now,
            batch_sequences: steps.len(),
            batch_tokens,
            prefill_tokens: prefill_tokens_this,
            decode_tokens: u64::from(decode_tokens),
            prefill_by_request,
            decode_by_request,
            effective_prefill_budget,
            adaptation: adaptation_record,
            wall_ns: iteration_wall_ns,
            host_reserved_bytes: ledger.active_bytes(&MemoryDomain::Host),
            vram_reserved_bytes: ledger.active_bytes(&input.vram_domain),
            explanation: format!(
                "iteration {iteration}: {} step(s), {batch_tokens} token(s), {} active",
                steps.len(),
                active.len()
            ),
        };
        iterations.push(iteration_record);
        totals.iterations += 1;
        if active.is_empty()
            && pending.is_empty()
            && scheduler.active_request_ids().is_empty()
            && scheduler.queued_count() == 0
            && !(target_duration_ms.is_some() && !duration_reached)
        {
            break;
        }
    }

    // Any request still active after the iteration budget is a bounded failure,
    // not a successful completion. Sequences and reservations are released.
    let mut remaining_ids = active.keys().copied().collect::<Vec<_>>();
    remaining_ids.sort();
    for id in remaining_ids {
        if let Some(mut active_request) = active.remove(&id) {
            let release =
                release_sequence_tracked(engine, active_request.sequence, &mut unreleased_sequences);
            let ledger_ok = release_request_reservations(&mut ledger, &mut active_request);
            if release.is_ok() {
                free_sequences.push_back(active_request.sequence);
            }
            let failure = release_failure_message(&release, ledger_ok);
            let scheduler_error = "continuous iteration budget exhausted".to_string();
            scheduler.fail_active(
                id,
                crate::profiling::now_unix_ms().unwrap_or(started_ms),
                &scheduler_error,
                &mut admission,
            );
            if let Some(outcome) = outcomes.get_mut(&id) {
                outcome.state = if failure.is_some() {
                    ContinuousRequestState::RecoveryRequired
                } else {
                    ContinuousRequestState::Failed
                };
                outcome.generated_tokens = active_request.generated.clone();
                outcome.error = Some(match failure {
                    Some(failure) => format!("{scheduler_error}; {failure}"),
                    None => scheduler_error,
                });
                outcome.completed_iteration = Some(totals.iterations);
                outcome.completed_at_ms = crate::profiling::now_unix_ms();
            }
            totals.generated_tokens += active_request.generated.len() as u64;
            totals.failed += 1;
        }
    }
    // Pending requests that never arrived are rejected explicitly.
    let drained = (input.drain_at_iteration.is_some() || duration_reached)
        && active.is_empty()
        && scheduler.queued_count() == 0;
    for request in pending {
        totals.rejected += 1;
        outcomes.insert(
            request.request_id,
            ContinuousRequestOutcome {
                request_id: request.request_id,
                weight: request.weight,
                sequence: None,
                state: ContinuousRequestState::Rejected,
                prompt_tokens: request.prompt_tokens.len() as u64,
                prefill_tokens: 0,
                decode_tokens: 0,
                generated_tokens: Vec::new(),
                text: None,
                stop_reason: None,
                error: Some(if duration_reached {
                    "target duration reached before request arrival".to_string()
                } else if input.drain_at_iteration.is_some() {
                    "admission paused at the drain boundary".to_string()
                } else {
                    "arrival was not reached within the session boundary".to_string()
                }),
                admitted_iteration: None,
                admitted_at_ms: None,
                admitted_at_ns: None,
                first_token_iteration: None,
                first_token_at_ms: None,
                first_token_at_ns: None,
                completed_iteration: None,
                completed_at_ms: None,
                completed_at_ns: None,
                queue_wait_ms: None,
                service_cost_ns: 0,
                weighted_service_ns: 0,
                deadline_ms: request.deadline_ms,
                deadline_state: if request.deadline_ms.is_some() {
                    "expired".to_string()
                } else {
                    "none".to_string()
                },
                configuration_version: input.configuration_version,
                configuration_identity: format!(
                    "runtime-config-v{}",
                    input.configuration_version
                ),
                request_configuration_version: input.configuration_version,
                policy_version: "autonomy-default-v1".to_string(),
            },
        );
    }

    // Any request still queued after the session boundary never executed.
    // Make that explicit instead of leaving a non-terminal record behind.
    let now_ms = crate::profiling::now_unix_ms().unwrap_or(started_ms);
    scheduler.fail_pending(now_ms, "continuous session ended before admission");
    for outcome in outcomes.values_mut() {
        if outcome.state.terminal() {
            continue;
        }
        if matches!(
            outcome.state,
            ContinuousRequestState::Queued | ContinuousRequestState::Pending
        ) {
            outcome.state = ContinuousRequestState::Failed;
            outcome.error = Some("continuous session ended before admission".to_string());
            outcome.completed_iteration = Some(totals.iterations);
            outcome.completed_at_ms = Some(now_ms);
                    outcome.completed_at_ns = Some(duration_ns(started.elapsed()));
            totals.failed += 1;
        }
    }
    let target_incomplete = target_duration_ms.is_some() && !duration_reached;
    if target_incomplete && engine_error.is_none() {
        engine_error = Some(
            "target duration was not reached within the continuous iteration budget".to_string(),
        );
    }
    let wall_ns = duration_ns(started.elapsed());
    totals.submitted = submitted_total as u64;
    totals.wall_ns = wall_ns;
    totals.tokens_per_second = if wall_ns == 0 {
        0.0
    } else {
        totals.generated_tokens as f64 * 1_000_000_000.0 / wall_ns as f64
    };
    let mut outcomes_vec = outcomes.into_values().collect::<Vec<_>>();
    outcomes_vec.sort_by_key(|outcome| outcome.request_id);
    let ledger_active_bytes = ledger.active_bytes(&MemoryDomain::Host)
        + ledger.active_bytes(&input.vram_domain);
    let sequences_remaining = active.len().saturating_add(unreleased_sequences.len());
    let completed = outcomes_vec
        .iter()
        .filter(|outcome| outcome.state == ContinuousRequestState::Completed)
        .count();
    let failed = outcomes_vec
        .iter()
        .filter(|outcome| outcome.state == ContinuousRequestState::Failed)
        .count();
    let cancelled = outcomes_vec
        .iter()
        .filter(|outcome| outcome.state == ContinuousRequestState::Cancelled)
        .count();
    let rejected = outcomes_vec
        .iter()
        .filter(|outcome| outcome.state == ContinuousRequestState::Rejected)
        .count();
    let recovery = outcomes_vec
        .iter()
        .filter(|outcome| outcome.state == ContinuousRequestState::RecoveryRequired)
        .count();
    let reconciliation_status = if recovery > 0 || !unreleased_sequences.is_empty() {
        "recovery-required"
    } else if ledger_active_bytes > 0 || sequences_remaining > 0 {
        "mismatch"
    } else if failed > 0 {
        "partially-reconciled"
    } else {
        "reconciled"
    };
    let reconciliation = ContinuousReconciliation {
        status: reconciliation_status.to_string(),
        submitted: submitted_total,
        completed,
        failed,
        cancelled,
        rejected,
        ledger_active_bytes,
        sequences_remaining,
        checks: vec![
            format!("submitted={submitted_total}"),
            format!("completed={completed}"),
            format!("failed={failed}"),
            format!("cancelled={cancelled}"),
            format!("rejected={rejected}"),
            format!("ledger_active_bytes={ledger_active_bytes}"),
            format!("sequences_remaining={sequences_remaining}"),
            format!("unreleased_sequences={unreleased_sequences:?}"),
        ],
    };
    for outcome in outcomes_vec.iter_mut() {
        outcome.weighted_service_ns = outcome.service_cost_ns / u64::from(outcome.weight.max(1));
        outcome.deadline_state = match outcome.deadline_ms {
            None => "none".to_string(),
            Some(deadline) => match outcome.state {
                ContinuousRequestState::Completed => match (
                    outcome.admitted_at_ms,
                    outcome.completed_at_ms,
                ) {
                    (Some(admitted), Some(completed))
                        if completed.saturating_sub(admitted) <= deadline =>
                    {
                        "met".to_string()
                    }
                    (Some(_), Some(_)) => "missed".to_string(),
                    _ => "unknown".to_string(),
                },
                ContinuousRequestState::Rejected | ContinuousRequestState::Expired => {
                    "expired".to_string()
                }
                ContinuousRequestState::Failed
                | ContinuousRequestState::Cancelled
                | ContinuousRequestState::RecoveryRequired => "not_evaluated".to_string(),
                _ => "pending".to_string(),
            },
        };
        if outcome.deadline_state == "missed" {
            totals.deadline_misses = totals.deadline_misses.saturating_add(1);
        }
        if outcome.deadline_state == "expired" {
            totals.deadline_expired = totals.deadline_expired.saturating_add(1);
        }
    }
    let stage_cost = if prefill_samples > 0 || decode_samples > 0 {
        Some(StageCostEstimate {
            prefill_ns_per_token: prefill_wall_ewma,
            decode_ns_per_token: decode_wall_ewma,
            prefill_samples,
            decode_samples,
            decode_to_prefill_bps: decode_wall_ewma
                .saturating_mul(10_000)
                .checked_div(prefill_wall_ewma)
                .unwrap_or(0),
            prefill_median_ns_per_token: prefill_median,
            decode_median_ns_per_token: decode_median,
            prefill_mad_bps,
            decode_mad_bps,
            prefill_drift_bps,
            decode_drift_bps,
            prefill_interval_low_ns,
            prefill_interval_high_ns,
            decode_interval_low_ns,
            decode_interval_high_ns,
            prefill_uncertainty_bps: if prefill_samples == 0 {
                10_000
            } else {
                (10_000 / (prefill_samples + 1)).max(500) as u16
            },
            decode_uncertainty_bps: if decode_samples == 0 {
                10_000
            } else {
                (10_000 / (decode_samples + 1)).max(500) as u16
            },
            prefill_stale: prefill_samples > 0
                && totals.iterations.saturating_sub(last_prefill_iteration) > 64,
            decode_stale: decode_samples > 0
                && totals.iterations.saturating_sub(last_decode_iteration) > 64,
            fallback: prefill_samples == 0 && decode_samples == 0,
            source: "ewma of pure-stage iteration wall time per token at safe boundaries"
                .to_string(),
        })
    } else {
        None
    };
    let observation = ContinuousObservation {
        measured: true,
        source: "continuous session direct observation".to_string(),
        iterations: totals.iterations,
        max_active,
        max_queued,
        max_batch_tokens,
        max_host_reserved_bytes: max_host_reserved,
        max_vram_reserved_bytes: max_vram_reserved,
        sequence_slots: input.config.max_active,
        session_wall_ns: wall_ns,
        configuration_version: input.configuration_version,
        estimator_version: "robust-median-mad-v1".to_string(),
        stage_cost,
        event_stats: events.stats(),
        notes: vec![
            "sequence removal is logical KV removal; physical page reclamation is not claimed"
                .to_string(),
            "reservations are RAMforge logical reservations, not native allocations".to_string(),
            "per-request sampling uses an independent seeded RNG".to_string(),
        ],
    };
    let mut final_state = if recovery > 0
        || failed > 0
        || engine_error.is_some()
        || ledger_active_bytes > 0
        || sequences_remaining > 0
    {
        ControllerState::Failed
    } else if completed == 0 && !outcomes_vec.is_empty() {
        ControllerState::Rejected
    } else {
        ControllerState::Completed
    };
    if executing_started {
        push_session_transition(
            &mut transitions,
            &mut session_state,
            ControllerState::Observed,
            "continuous execution observations captured",
        )?;
        push_session_transition(
            &mut transitions,
            &mut session_state,
            ControllerState::Reconciled,
            "continuous session reconciled",
        )?;
        push_session_transition(
            &mut transitions,
            &mut session_state,
            ControllerState::Evaluated,
            "continuous session evaluated",
        )?;
        push_session_transition(
            &mut transitions,
            &mut session_state,
            final_state,
            if final_state == ControllerState::Completed {
                "continuous session completed"
            } else {
                "continuous session ended with failures"
            },
        )?;
    } else {
        // No native step ever ran. Prepared has no direct Rejected edge, so the
        // honest terminal state is Failed with an explicit reason.
        push_session_transition(
            &mut transitions,
            &mut session_state,
            ControllerState::Failed,
            "no request was admitted; no continuous step ran",
        )?;
        final_state = ControllerState::Failed;
    }
    let report = ContinuousSessionReport {
        schema_version: CONTINUOUS_SCHEMA_VERSION,
        configuration_version: input.configuration_version,
        session_id: input.session_id,
        workload_id: input.workload_id,
        plan_id: input.plan_id,
        gep: input.gep,
        state: final_state,
        transitions,
        config: input.config,
        policy: input.policy,
        iterations,
        adaptations,
        events: events.events().iter().cloned().collect(),
        replans,
        outcomes: outcomes_vec,
        reservations: ledger,
        observation,
        reconciliation,
        totals,
        drained,
        target_duration_ms,
        duration_reached,
        replenished_requests,
        session_error: engine_error,
        limitations: vec![
            "sequence removal releases native KV cells, not measured physical pages".to_string(),
            "reservations are logical admission accounting, not native allocations".to_string(),
            "arrival scenarios are supplied as iteration/time offsets; the loop accepts them at safe boundaries"
                .to_string(),
            "no arbitrary in-flight native interruption is claimed".to_string(),
        ],
    };
    report.validate()?;
    Ok(report)
}

fn ewma(previous: u64, sample: u64) -> u64 {
    if previous == 0 {
        sample
    } else {
        previous
            .saturating_mul(7)
            .saturating_add(sample)
            / 8
    }
}

#[allow(clippy::too_many_arguments)]
fn adapt_prefill_budget(
    current: u32,
    max: u32,
    backlog: usize,
    mixed_cost_ns: u64,
    decode_cost_ns: u64,
    mixed_samples: u64,
    decode_samples: u64,
    current_prefill_tokens: u64,
) -> Option<(u32, &'static str, &'static str)> {
    if max == 0 {
        return None;
    }
    let mixed_too_slow = mixed_samples >= 1
        && decode_samples >= 1
        && mixed_cost_ns > decode_cost_ns.saturating_mul(3) / 2;
    let mixed_acceptable = mixed_samples < 1
        || decode_samples < 1
        || mixed_cost_ns <= decode_cost_ns.saturating_mul(5) / 4;
    if mixed_too_slow && current > 1 && current_prefill_tokens > 0 {
        let after = (current.saturating_mul(3) / 4).max(1);
        return Some((
            after,
            "decrease",
            "mixed prefill/decode cost exceeds decode-only cost by more than 1.5x",
        ));
    }
    if backlog > 0 && current < max && mixed_acceptable {
        let after = current
            .saturating_mul(5)
            .saturating_div(4)
            .max(current.saturating_add(1))
            .min(max);
        return Some((
            after,
            "increase",
            "backlog present while mixed prefill/decode cost stays within 1.25x of decode-only",
        ));
    }
    None
}

fn continuous_event(
    kind: RuntimeEventKind,
    session_id: &str,
    request_id: Option<u64>,
    plan_id: Option<&str>,
    dedup_key: String,
    now_ms: u64,
    safe_boundary: bool,
) -> RuntimeEvent {
    RuntimeEvent {
        schema_version: super::events::EVENT_SCHEMA_VERSION,
        event_id: format!("{session_id}:{dedup_key}:{now_ms}"),
        kind,
        at_unix_ms: Some(now_ms),
        session_id: session_id.to_string(),
        request_id,
        plan_id: plan_id.map(|plan| plan.to_string()),
        source: "continuous-session".to_string(),
        dedup_key,
        safe_boundary,
        priority: match kind {
            RuntimeEventKind::RequestArrival | RuntimeEventKind::RequestAdmission => 100,
            RuntimeEventKind::RequestCompletion | RuntimeEventKind::RequestCancellation => 150,
            RuntimeEventKind::Adaptation => 80,
            _ => 120,
        },
        observed: std::collections::BTreeMap::new(),
        confidence_bps: Some(10_000),
        provenance: vec!["continuous session direct observation".to_string()],
        occurrences: 1,
        first_at_unix_ms: Some(now_ms),
        last_at_unix_ms: Some(now_ms),
    }
}

fn record_runtime_event(
    queue: &mut RuntimeEventQueue,
    replans: &mut Vec<ReplanRecord>,
    event: RuntimeEvent,
    admission_possible: bool,
) {
    let decision = decide_replan(&event, admission_possible);
    if matches!(
        queue.push(event),
        super::events::EventPushOutcome::Dropped
    ) {
        return;
    }
    if decision.action != ReplanAction::NoOp && replans.len() < 256 {
        replans.push(decision);
    }
}

fn push_session_transition(
    transitions: &mut Vec<ControllerTransition>,
    state: &mut ControllerState,
    next: ControllerState,
    reason: &str,
) -> Result<(), String> {
    if *state == next {
        return Ok(());
    }
    if !state.can_transition_to(next) {
        return Err(format!(
            "invalid continuous session transition {} -> {}",
            state.label(),
            next.label()
        ));
    }
    let from = *state;
    *state = next;
    transitions.push(ControllerTransition {
        from,
        to: next,
        at_unix_ms: crate::profiling::now_unix_ms(),
        reason: reason.to_string(),
    });
    Ok(())
}

fn reserve_request(
    ledger: &mut ReservationLedger,
    plan_id: &str,
    session_id: &str,
    request: &ContinuousRequest,
    vram_domain: &MemoryDomain,
    now_ms: Option<u64>,
) -> Result<Vec<ReservationId>, String> {
    let mut ids = Vec::new();
    if request.estimated_host_bytes > 0 {
        ids.push(ledger.request(
            plan_id,
            format!("continuous:{session_id}:{}", request.request_id),
            ResourceId::new(
                None,
                ResourceKind::KvSequence,
                format!("{session_id}:request:{}:host", request.request_id),
            ),
            MemoryDomain::Host,
            request.estimated_host_bytes,
            now_ms,
            None,
        )?);
    }
    if request.estimated_vram_bytes > 0 {
        match ledger.request(
            plan_id,
            format!("continuous:{session_id}:{}", request.request_id),
            ResourceId::new(
                None,
                ResourceKind::KvSequence,
                format!("{session_id}:request:{}:vram", request.request_id),
            ),
            vram_domain.clone(),
            request.estimated_vram_bytes,
            now_ms,
            None,
        ) {
            Ok(id) => ids.push(id),
            Err(error) => {
                for id in ids.drain(..) {
                    let _ = ledger.release(&id);
                }
                return Err(error);
            }
        }
    }
    Ok(ids)
}

fn release_request_reservations(
    ledger: &mut ReservationLedger,
    active: &mut ActiveRequest,
) -> bool {
    let mut ok = true;
    for id in active.reservations.drain(..) {
        if ledger.release(&id).is_err() {
            ok = false;
        }
    }
    ok
}

fn completed_now_ids(
    active: &BTreeMap<u64, ActiveRequest>,
    outcomes: &BTreeMap<u64, ContinuousRequestOutcome>,
    iteration: u64,
) -> Vec<u64> {
    let mut ids = outcomes
        .values()
        .filter(|outcome| {
            outcome.state == ContinuousRequestState::Completed
                && outcome.completed_iteration == Some(iteration)
                && !active.contains_key(&outcome.request_id)
        })
        .map(|outcome| outcome.request_id)
        .collect::<Vec<_>>();
    ids.sort();
    ids
}

fn duration_ns(duration: std::time::Duration) -> u64 {
    u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX)
}

fn duration_ms(duration: std::time::Duration) -> u64 {
    duration_ns(duration) / 1_000_000
}

#[cfg(test)]
mod tests {
    use super::*;

    struct FakeEngine {
        released: Vec<u32>,
        context_length: u32,
        step_delay: std::time::Duration,
        invalid_logit: Option<f32>,
    }

    impl FakeEngine {
        fn new() -> Self {
            Self {
                released: Vec::new(),
                context_length: 64,
                step_delay: std::time::Duration::ZERO,
                invalid_logit: None,
            }
        }

        fn with_delay(delay: std::time::Duration) -> Self {
            Self {
                released: Vec::new(),
                context_length: 64,
                step_delay: delay,
                invalid_logit: None,
            }
        }

        fn with_invalid_logit(value: f32) -> Self {
            Self {
                released: Vec::new(),
                context_length: 64,
                step_delay: std::time::Duration::ZERO,
                invalid_logit: Some(value),
            }
        }
    }

    impl ContinuousEngine for FakeEngine {
        fn step(
            &mut self,
            steps: &[ContinuousStep],
        ) -> Result<Vec<ContinuousStepOutput>, String> {
            if !self.step_delay.is_zero() {
                std::thread::sleep(self.step_delay);
            }
            let mut outputs = Vec::with_capacity(steps.len());
            for step in steps {
                let logits = if step.want_logits {
                    let position = step.start_position as usize;
                    let last = *step.tokens.last().unwrap_or(&0) as usize;
                    let mut values = vec![0.0f32; 16];
                    let token = (step.sequence as usize * 7 + position + last) % values.len();
                    values[token] = self.invalid_logit.unwrap_or(1.0);
                    Some(values)
                } else {
                    None
                };
                outputs.push(ContinuousStepOutput {
                    sequence: step.sequence,
                    logits,
                });
            }
            Ok(outputs)
        }

        fn release_sequence(&mut self, sequence: u32) -> Result<(), String> {
            self.released.push(sequence);
            Ok(())
        }

        fn eos_token(&self) -> Option<u32> {
            None
        }

        fn context_length_per_sequence(&self) -> u32 {
            self.context_length
        }
    }

    fn request(
        id: u64,
        max_tokens: u32,
        arrival_iteration: Option<u64>,
    ) -> ContinuousRequest {
        ContinuousRequest {
            request_id: id,
            prompt: format!("prompt-{id}"),
            prompt_tokens: vec![1, 2, 3],
            max_tokens,
            sampling: SamplingSpec::greedy(id),
            stop_tokens: Vec::new(),
            priority: 1,
            weight: 4,
            deadline_ms: None,
            arrival_iteration,
            arrival_after_ms: None,
            cancel_iteration: None,
            estimated_host_bytes: 100,
            estimated_vram_bytes: 0,
        }
    }

    fn input(requests: Vec<ContinuousRequest>, host_budget: u64) -> ContinuousRunInput {
        ContinuousRunInput {
            configuration_version: 0,
            session_id: "session".to_string(),
            workload_id: "workload".to_string(),
            plan_id: "plan".to_string(),
            gep: ContinuousGepGate {
                schema_version: super::super::shadow_planner::SHADOW_PLANNER_SCHEMA_VERSION,
                plan_id: "gep-plan".to_string(),
                workload_id: "workload".to_string(),
                feasible: true,
                abstained: false,
                selected_candidate: Some("candidate-0000".to_string()),
                explanation: "test gate".to_string(),
            },
            requests,
            config: ContinuousConfig {
                max_active: 2,
                max_queue: 8,
                max_batch_tokens: 64,
                max_prefill_tokens_per_iteration: 32,
                max_iterations: 64,
                ..ContinuousConfig::default()
            },
            policy: AutonomyPolicy::default(),
            confirmed: true,
            host_budget_bytes: host_budget,
            vram_budget_bytes: 0,
            headroom_bytes: 0,
            vram_domain: MemoryDomain::Device("gpu0".to_string()),
            drain_at_iteration: None,
            target_duration_ms: None,
        }
    }

    struct FailingReleaseEngine {
        inner: FakeEngine,
    }

    impl ContinuousEngine for FailingReleaseEngine {
        fn step(
            &mut self,
            steps: &[ContinuousStep],
        ) -> Result<Vec<ContinuousStepOutput>, String> {
            self.inner.step(steps)
        }

        fn release_sequence(&mut self, sequence: u32) -> Result<(), String> {
            Err(format!("injected release failure for sequence {sequence}"))
        }

        fn eos_token(&self) -> Option<u32> {
            self.inner.eos_token()
        }

        fn context_length_per_sequence(&self) -> u32 {
            self.inner.context_length_per_sequence()
        }
    }

    #[test]
    fn continuous_generation_rejects_non_finite_logits_before_sampling() {
        let cases = [
            (f32::NAN, "NaN"),
            (f32::INFINITY, "+Inf"),
            (f32::NEG_INFINITY, "-Inf"),
        ];
        for (invalid, label) in cases {
            let mut engine = FakeEngine::with_invalid_logit(invalid);
            let report = run_continuous_session(
                &mut engine,
                input(vec![request(1, 4, Some(0))], 1_000_000),
            )
            .expect("session report");
            let outcome = &report.outcomes[0];
            assert_eq!(outcome.state, ContinuousRequestState::Failed);
            assert!(outcome.generated_tokens.is_empty());
            let error = outcome.error.as_deref().unwrap_or_default();
            assert!(
                error.contains(&format!("sampling failed: logits contain {label} at index ")),
                "{error}"
            );
            assert_eq!(report.totals.failed, 1);
            assert_eq!(report.totals.generated_tokens, 0);
            assert_eq!(report.reconciliation.failed, 1);
            assert_eq!(report.reconciliation.ledger_active_bytes, 0);
            assert_eq!(report.reconciliation.sequences_remaining, 0);
            assert!(engine.released.contains(&0));
        }
    }

    #[test]
    fn release_sequence_failure_is_tracked_and_not_reported_reconciled() {
        let mut engine = FailingReleaseEngine {
            inner: FakeEngine::new(),
        };
        let report = run_continuous_session(&mut engine, input(vec![request(1, 1, None)], 1_000_000))
            .expect("session report");
        let outcome = &report.outcomes[0];
        assert_eq!(outcome.state, ContinuousRequestState::RecoveryRequired);
        assert!(outcome
            .error
            .as_deref()
            .unwrap_or_default()
            .contains("injected release failure"));
        assert_eq!(report.reconciliation.status, "recovery-required");
        assert_eq!(report.reconciliation.sequences_remaining, 1);
        assert!(report
            .reconciliation
            .checks
            .iter()
            .any(|check| check == "unreleased_sequences=[0]"));
        assert_eq!(report.reconciliation.completed, 0);
    }

    #[test]
    fn arrival_during_decode_is_admitted_at_a_boundary() {
        let mut engine = FakeEngine::new();
        let report = run_continuous_session(
            &mut engine,
            input(vec![request(1, 8, Some(0)), request(2, 4, Some(2))], 1_000_000),
        )
        .unwrap();
        assert_eq!(report.state, ControllerState::Completed);
        let first = report
            .outcomes
            .iter()
            .find(|outcome| outcome.request_id == 1)
            .unwrap();
        let second = report
            .outcomes
            .iter()
            .find(|outcome| outcome.request_id == 2)
            .unwrap();
        assert_eq!(first.state, ContinuousRequestState::Completed);
        assert_eq!(first.generated_tokens.len(), 8);
        assert_eq!(second.state, ContinuousRequestState::Completed);
        assert_eq!(second.generated_tokens.len(), 4);
        assert_eq!(second.admitted_iteration, Some(2));
        let boundary = report
            .iterations
            .iter()
            .find(|iteration| iteration.iteration == 2)
            .unwrap();
        assert!(boundary.admitted.contains(&2));
        assert!(boundary.decoding >= 1, "request 1 must already be decoding");
        assert_eq!(report.reconciliation.ledger_active_bytes, 0);
        assert_eq!(report.reconciliation.sequences_remaining, 0);
        assert!(engine.released.contains(&0));
        assert!(engine.released.contains(&1));
        assert!(report
            .transitions
            .iter()
            .any(|transition| transition.to == ControllerState::Executing));
        assert!(report
            .events
            .iter()
            .any(|event| event.kind == RuntimeEventKind::RequestArrival));
        assert!(report
            .events
            .iter()
            .any(|event| event.kind == RuntimeEventKind::RequestCompletion));
        assert!(report
            .replans
            .iter()
            .any(|replan| replan.action == ReplanAction::AdmitAtBoundary));
        assert!(report
            .replans
            .iter()
            .all(|replan| replan.committed_operations_unchanged));
    }

    #[test]
    fn mixed_completion_removes_only_finished_requests() {
        let mut engine = FakeEngine::new();
        let report = run_continuous_session(
            &mut engine,
            input(vec![request(1, 2, Some(0)), request(2, 6, Some(0))], 1_000_000),
        )
        .unwrap();
        let first = report
            .outcomes
            .iter()
            .find(|outcome| outcome.request_id == 1)
            .unwrap();
        let second = report
            .outcomes
            .iter()
            .find(|outcome| outcome.request_id == 2)
            .unwrap();
        assert_eq!(first.generated_tokens.len(), 2);
        assert_eq!(second.generated_tokens.len(), 6);
        assert!(first.completed_iteration.unwrap() < second.completed_iteration.unwrap());
        assert!(
            report
                .iterations
                .iter()
                .filter(|iteration| iteration.iteration >= first.completed_iteration.unwrap())
                .all(|iteration| !iteration.admitted.contains(&1))
        );
    }

    #[test]
    fn cancellation_releases_sequence_and_reservation() {
        let mut engine = FakeEngine::new();
        let mut cancelled = request(1, 10, Some(0));
        cancelled.cancel_iteration = Some(2);
        let report = run_continuous_session(
            &mut engine,
            input(vec![cancelled, request(2, 4, Some(0))], 1_000_000),
        )
        .unwrap();
        let first = report
            .outcomes
            .iter()
            .find(|outcome| outcome.request_id == 1)
            .unwrap();
        assert_eq!(first.state, ContinuousRequestState::Cancelled);
        assert!(first.generated_tokens.len() < 10);
        assert_eq!(report.reconciliation.ledger_active_bytes, 0);
        assert!(report.reconciliation.cancelled >= 1);
        assert!(!engine.released.is_empty());
    }

    #[test]
    fn admission_contention_never_exceeds_the_hard_budget() {
        let mut engine = FakeEngine::new();
        let mut low = request(1, 4, Some(0));
        low.estimated_host_bytes = 1_000;
        let mut high = request(2, 4, Some(0));
        high.estimated_host_bytes = 1_000;
        let report = run_continuous_session(&mut engine, input(vec![low, high], 1_500)).unwrap();
        assert!(report.observation.max_host_reserved_bytes <= 1_500);
        let completed = report
            .outcomes
            .iter()
            .filter(|outcome| outcome.state == ContinuousRequestState::Completed)
            .count();
        let failed = report
            .outcomes
            .iter()
            .filter(|outcome| outcome.state == ContinuousRequestState::Failed)
            .count();
        // Contention defers the second admission until the first reservation
        // is released; it must not be rejected or overcommit the budget.
        assert_eq!(completed, 2);
        assert_eq!(failed, 0);
        assert!(report.observation.max_active <= 1);
        assert_eq!(report.reconciliation.ledger_active_bytes, 0);
    }

    struct FailingEngine {
        calls: u64,
        released: Vec<u32>,
    }

    impl ContinuousEngine for FailingEngine {
        fn step(
            &mut self,
            _steps: &[ContinuousStep],
        ) -> Result<Vec<ContinuousStepOutput>, String> {
            self.calls += 1;
            if self.calls >= 2 {
                return Err("injected native decode failure".to_string());
            }
            Ok(_steps
                .iter()
                .map(|step| ContinuousStepOutput {
                    sequence: step.sequence,
                    logits: step.want_logits.then(|| {
                        let mut values = vec![0.0f32; 8];
                        values[1] = 1.0;
                        values
                    }),
                })
                .collect())
        }

        fn release_sequence(&mut self, sequence: u32) -> Result<(), String> {
            self.released.push(sequence);
            Ok(())
        }

        fn eos_token(&self) -> Option<u32> {
            None
        }

        fn context_length_per_sequence(&self) -> u32 {
            64
        }
    }

    #[test]
    fn fair_prefill_sharing_prevents_a_long_prompt_from_starving_a_short_one() {
        let mut long = request(1, 8, Some(0));
        long.prompt_tokens = (0..40).map(|index| (index % 16) as u32).collect();
        let short = request(2, 2, Some(0));
        let mut engine = FakeEngine::new();
        let report = run_continuous_session(&mut engine, input(vec![long, short], 1_000_000))
            .unwrap();
        let long = report
            .outcomes
            .iter()
            .find(|outcome| outcome.request_id == 1)
            .unwrap();
        let short = report
            .outcomes
            .iter()
            .find(|outcome| outcome.request_id == 2)
            .unwrap();
        assert!(short.first_token_iteration.unwrap() < long.first_token_iteration.unwrap());
        assert!(short.completed_iteration.unwrap() < long.completed_iteration.unwrap());
    }

    #[test]
    fn native_step_failure_releases_every_active_request() {
        let mut engine = FailingEngine {
            calls: 0,
            released: Vec::new(),
        };
        let report = run_continuous_session(
            &mut engine,
            input(vec![request(1, 8, Some(0)), request(2, 8, Some(0))], 1_000_000),
        )
        .unwrap();
        assert_eq!(report.state, ControllerState::Failed);
        assert!(report.session_error.is_some());
        assert_eq!(report.reconciliation.ledger_active_bytes, 0);
        assert_eq!(report.reconciliation.sequences_remaining, 0);
        assert!(report
            .outcomes
            .iter()
            .all(|outcome| outcome.state.terminal()));
    }

    #[test]
    fn adaptive_prefill_budget_stays_bounded_and_explainable() {
        let (after, decision, _) =
            adapt_prefill_budget(32, 64, 2, 100, 100, 2, 2, 0).unwrap();
        assert_eq!(decision, "increase");
        assert_eq!(after, 40);
        assert!(after <= 64);
        let (after, decision, _) =
            adapt_prefill_budget(32, 64, 0, 1_000, 100, 2, 2, 8).unwrap();
        assert_eq!(decision, "decrease");
        assert_eq!(after, 24);
        assert!(adapt_prefill_budget(32, 64, 0, 100, 100, 2, 2, 8).is_none());
        let (after, _, _) = adapt_prefill_budget(63, 64, 1, 100, 100, 1, 1, 0).unwrap();
        assert_eq!(after, 64);
        let (after, _, _) = adapt_prefill_budget(2, 64, 0, 1_000, 100, 1, 1, 8).unwrap();
        assert_eq!(after, 1);
    }

    #[test]
    fn duplicate_request_ids_are_rejected_before_execution() {
        let mut engine = FakeEngine::new();
        let error = run_continuous_session(
            &mut engine,
            input(
                vec![request(1, 2, Some(0)), request(1, 2, Some(0))],
                1_000_000,
            ),
        )
        .unwrap_err();
        assert!(error.contains("duplicate"));
    }

    #[test]
    fn weighted_decode_service_prefers_higher_weight_without_starvation() {
        let mut high = request(1, 8, Some(0));
        high.weight = 4;
        let mut low = request(2, 8, Some(0));
        low.weight = 1;
        let mut engine = FakeEngine::new();
        let report =
            run_continuous_session(&mut engine, input(vec![high, low], 1_000_000)).unwrap();
        let high = report
            .outcomes
            .iter()
            .find(|outcome| outcome.request_id == 1)
            .unwrap();
        let low = report
            .outcomes
            .iter()
            .find(|outcome| outcome.request_id == 2)
            .unwrap();
        assert_eq!(high.state, ContinuousRequestState::Completed);
        assert_eq!(low.state, ContinuousRequestState::Completed);
        assert_eq!(high.generated_tokens.len(), 8);
        assert_eq!(low.generated_tokens.len(), 8);
        assert!(
            high.completed_iteration.unwrap() < low.completed_iteration.unwrap(),
            "higher weight should complete earlier under equal output length"
        );
        assert_eq!(report.reconciliation.ledger_active_bytes, 0);
    }

    #[test]
    fn weighted_decode_share_is_proportional_and_starvation_free() {
        let mut high = request(1, 64, Some(0));
        high.weight = 4;
        high.cancel_iteration = Some(40);
        let mut low = request(2, 64, Some(0));
        low.weight = 1;
        low.cancel_iteration = Some(40);
        let mut engine = FakeEngine::new();
        let report =
            run_continuous_session(&mut engine, input(vec![high, low], 1_000_000)).unwrap();
        let high = report
            .outcomes
            .iter()
            .find(|outcome| outcome.request_id == 1)
            .unwrap();
        let low = report
            .outcomes
            .iter()
            .find(|outcome| outcome.request_id == 2)
            .unwrap();
        assert!(
            !low.generated_tokens.is_empty(),
            "low-weight request must make progress"
        );
        assert!(
            high.generated_tokens.len() >= low.generated_tokens.len() * 3,
            "weight 4 should receive materially more service: high={} low={}",
            high.generated_tokens.len(),
            low.generated_tokens.len()
        );
        assert_eq!(report.reconciliation.ledger_active_bytes, 0);
        assert_eq!(report.reconciliation.sequences_remaining, 0);
    }

    #[test]
    fn weighted_prefill_allocates_more_budget_to_higher_weight() {
        let mut high = request(1, 4, Some(0));
        high.weight = 4;
        high.prompt_tokens = (100..148).collect();
        let mut low = request(2, 4, Some(0));
        low.weight = 1;
        low.prompt_tokens = (200..248).collect();
        let mut engine = FakeEngine::new();
        let report = run_continuous_session(&mut engine, input(vec![high, low], 1_000_000))
            .unwrap();
        let first = &report.iterations[0];
        let high_prefill = first.prefill_by_request.get(&1).copied().unwrap_or(0);
        let low_prefill = first.prefill_by_request.get(&2).copied().unwrap_or(0);
        assert!(low_prefill > 0, "low-weight prefill must progress");
        assert!(
            high_prefill > low_prefill,
            "weight 4 should receive more prefill budget: high={high_prefill} low={low_prefill}"
        );
        for outcome in &report.outcomes {
            assert_eq!(outcome.prefill_tokens, 48);
            assert!(outcome.decode_tokens >= 3);
        }
        assert_eq!(report.totals.prefill_tokens, 96);
        assert!(report.totals.decode_tokens >= 6);
    }

    #[test]
    fn stage_cost_and_deadline_states_are_observable() {
        let met = request(1, 4, Some(0));
        let mut met = met;
        met.deadline_ms = Some(60_000);
        let mut expired = request(2, 4, Some(0));
        expired.deadline_ms = Some(0);
        let mut engine = FakeEngine::new();
        let report = run_continuous_session(&mut engine, input(vec![met, expired], 1_000_000))
            .unwrap();
        let cost = report.observation.stage_cost.expect("stage cost");
        assert!(cost.decode_ns_per_token > 0);
        assert!(cost.prefill_ns_per_token > 0);
        assert!(!cost.fallback);
        assert!(cost.decode_uncertainty_bps > 0);
        assert!(cost.prefill_uncertainty_bps > 0);
        let met = report
            .outcomes
            .iter()
            .find(|outcome| outcome.request_id == 1)
            .unwrap();
        let expired = report
            .outcomes
            .iter()
            .find(|outcome| outcome.request_id == 2)
            .unwrap();
        assert_eq!(met.deadline_state, "met");
        assert!(met.service_cost_ns > 0);
        assert_eq!(expired.state, ContinuousRequestState::Expired);
        assert_eq!(expired.deadline_state, "expired");
        assert_eq!(report.totals.deadline_expired, 1);
        assert_eq!(report.totals.deadline_misses, 0);
    }

    #[test]
    fn cost_normalized_prefill_budget_respects_stage_ratio() {
        assert_eq!(cost_normalized_prefill_budget(32, 1_000, 1_000, 0), 32);
        assert_eq!(cost_normalized_prefill_budget(32, 1_000, 4_000, 2), 24);
        assert_eq!(cost_normalized_prefill_budget(32, 1_000, 4_000, 8), 0);
        // Unknown estimates fall back to token-equivalent accounting.
        assert_eq!(cost_normalized_prefill_budget(32, 1, 1, 2), 30);
    }

    #[test]
    fn robust_stage_stats_ignore_single_outlier() {
        let samples = std::collections::VecDeque::from(vec![1_000, 1_000, 1_000, 1_000, 100_000]);
        let (median, mad_bps, _drift) = robust_stage_stats(&samples);
        assert_eq!(median, 1_000);
        assert_eq!(mad_bps, 0);
        let samples = std::collections::VecDeque::from(vec![1_000, 1_100, 900, 1_200, 1_000]);
        let (median, mad_bps, drift_bps) = robust_stage_stats(&samples);
        assert_eq!(median, 1_000);
        assert!(mad_bps > 0);
        assert!(drift_bps > 0);
    }

    #[test]
    fn stage_calibration_reports_coverage_and_error() {
        let records = vec![
            StageCalibrationRecord { stage: "decode".to_string(), predicted_ns: 100.0, observed_ns: 105.0, interval_low_ns: 90.0, interval_high_ns: 110.0, abstained: false },
            StageCalibrationRecord { stage: "decode".to_string(), predicted_ns: 100.0, observed_ns: 120.0, interval_low_ns: 90.0, interval_high_ns: 110.0, abstained: false },
            StageCalibrationRecord { stage: "decode".to_string(), predicted_ns: 100.0, observed_ns: 95.0, interval_low_ns: 90.0, interval_high_ns: 110.0, abstained: false },
        ];
        let report = evaluate_stage_calibration(&records);
        assert_eq!(report.samples, 3);
        assert_eq!(report.coverage_bps, 6_666);
        assert_eq!(report.underpredictions, 2);
        assert!(report.mae_ns > 0.0);
        assert_eq!(report.evaluated, 3);
        assert_eq!(report.abstentions, 0);
        assert!(report.signed_bias_bps.abs() < 5_000);
        assert!(report.mean_baseline_mae_ns > 0.0);
        assert!(report.insufficient_evidence);
    }

    #[test]
    fn stage_calibration_abstention_and_drift_are_explicit() {
        let mut records = Vec::new();
        for index in 0..8 {
            let observed = 100.0 + index as f64 * 10.0;
            let predicted = observed * if index < 3 { 0.9 } else { 1.1 };
            records.push(StageCalibrationRecord {
                stage: "prefill".to_string(),
                predicted_ns: predicted,
                observed_ns: observed,
                interval_low_ns: predicted * 0.8,
                interval_high_ns: predicted * 1.2,
                abstained: index == 7,
            });
        }
        let report = evaluate_stage_calibration(&records);
        assert_eq!(report.samples, 8);
        assert_eq!(report.evaluated, 7);
        assert_eq!(report.abstentions, 1);
        assert!(report.drift_bps > 0, "underprediction then overprediction drifts positive: {report:?}");
        assert!(report.signed_bias_bps > 0);
        assert!(report.improvement_vs_mean_bps != 0);
    }

    #[test]
    fn request_outcomes_record_configuration_identity() {
        let mut input = input(vec![request(1, 2, Some(0))], 1_000_000);
        input.configuration_version = 7;
        let mut engine = FakeEngine::new();
        let report = run_continuous_session(&mut engine, input).unwrap();
        assert_eq!(report.configuration_version, 7);
        assert_eq!(report.observation.configuration_version, 7);
        for outcome in &report.outcomes {
            assert_eq!(outcome.configuration_version, 7);
            assert_eq!(outcome.request_configuration_version, 7);
            assert_eq!(outcome.configuration_identity, "runtime-config-v7");
            assert_eq!(outcome.policy_version, "autonomy-default-v1");
        }
    }

    #[test]
    fn drain_boundary_pauses_admission_and_finishes_active_work() {
        let mut input = input(
            vec![
                request(1, 2, Some(0)),
                request(2, 2, Some(10)),
                request(3, 2, Some(20)),
            ],
            1_000_000,
        );
        input.drain_at_iteration = Some(2);
        let mut engine = FakeEngine::new();
        let report = run_continuous_session(&mut engine, input).unwrap();
        assert_eq!(report.outcomes.iter().find(|o| o.request_id == 1).unwrap().state, ContinuousRequestState::Completed);
        assert_eq!(report.outcomes.iter().find(|o| o.request_id == 2).unwrap().state, ContinuousRequestState::Rejected);
        assert_eq!(report.outcomes.iter().find(|o| o.request_id == 3).unwrap().state, ContinuousRequestState::Rejected);
        assert!(report.drained);
        assert_eq!(report.reconciliation.ledger_active_bytes, 0);
        assert_eq!(report.reconciliation.sequences_remaining, 0);
    }

    #[test]
    fn duration_target_replenishes_requests_and_drains_to_completion() {
        let mut run = input(vec![request(1, 2, None)], 1_000_000);
        run.config.max_active = 2;
        run.config.max_iterations = 10_000;
        run.target_duration_ms = Some(120);
        let mut engine = FakeEngine::with_delay(std::time::Duration::from_millis(4));
        let report = run_continuous_session(&mut engine, run).unwrap();
        assert_eq!(report.state, ControllerState::Completed, "session_error={:?} reconciliation={:?} outcomes={:?}", report.session_error, report.reconciliation, report.outcomes.iter().map(|o| (o.request_id, o.state, o.error.clone())).collect::<Vec<_>>());
        assert_eq!(report.target_duration_ms, Some(120));
        assert!(report.duration_reached);
        assert!(report.replenished_requests > 0);
        assert!(report.drained);
        assert!(
            report.totals.wall_ns >= 120_000_000,
            "session must stay active for the target duration: {} ns",
            report.totals.wall_ns
        );
        assert!(report.outcomes.len() > 1);
        assert!(report.outcomes.iter().all(|outcome| outcome.state == ContinuousRequestState::Completed));
        assert!(report.outcomes.iter().any(|outcome| outcome.request_id > 1));
        assert_eq!(report.reconciliation.failed, 0);
        assert_eq!(report.reconciliation.rejected, 0);
        assert_eq!(report.reconciliation.cancelled, 0);
        assert_eq!(report.reconciliation.ledger_active_bytes, 0);
        assert_eq!(report.reconciliation.sequences_remaining, 0);
        assert_eq!(report.reconciliation.submitted, report.outcomes.len());
        assert_eq!(report.totals.completed as usize, report.outcomes.len());
    }

    #[test]
    fn duration_target_not_reached_is_a_failed_session_not_false_completion() {
        let mut run = input(vec![request(1, 2, None)], 1_000_000);
        run.config.max_active = 1;
        run.config.max_iterations = 1;
        run.target_duration_ms = Some(5_000);
        let mut engine = FakeEngine::new();
        let report = run_continuous_session(&mut engine, run).unwrap();
        assert_eq!(report.state, ControllerState::Failed);
        assert!(!report.duration_reached);
        assert!(!report.drained);
        assert!(report.session_error.as_deref().unwrap_or("").contains("target duration"));
        assert_eq!(report.reconciliation.ledger_active_bytes, 0);
        assert_eq!(report.reconciliation.sequences_remaining, 0);
    }
}
