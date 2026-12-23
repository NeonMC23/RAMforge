//! Execution planning, authorization and application lifecycle.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::intelligence::predict::PredictionMetric;
use crate::memory_intel::{MemoryEstimate, MemoryPlan};
use crate::validation::QualityEvidenceStatus;

use super::config::ExecutableConfiguration;
use super::preflight::PreflightResult;

pub const EXECUTION_PLAN_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApplicationPolicy {
    InspectOnly,
    RequireConfirmation,
    Strict,
    BestEffort,
}

impl ApplicationPolicy {
    pub fn parse(value: &str) -> Option<Self> {
        match value.to_ascii_lowercase().replace('_', "-").as_str() {
            "inspect" | "inspect-only" => Some(Self::InspectOnly),
            "confirm" | "require-confirmation" => Some(Self::RequireConfirmation),
            "strict" => Some(Self::Strict),
            "best-effort" => Some(Self::BestEffort),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::InspectOnly => "inspect-only",
            Self::RequireConfirmation => "require-confirmation",
            Self::Strict => "strict",
            Self::BestEffort => "best-effort",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApplicationState {
    Draft,
    Compiled,
    PreflightPassed,
    PreflightFailed,
    AwaitingConfirmation,
    Applying,
    Applied,
    LoadStarted,
    LoadSucceeded,
    ExecutionStarted,
    ExecutionCompleted,
    ReconciliationRequired,
    Rejected,
    Unsupported,
    Failed,
    Cancelled,
}

impl ApplicationState {
    pub fn label(self) -> &'static str {
        match self {
            Self::Draft => "draft",
            Self::Compiled => "compiled",
            Self::PreflightPassed => "preflight-passed",
            Self::PreflightFailed => "preflight-failed",
            Self::AwaitingConfirmation => "awaiting-confirmation",
            Self::Applying => "applying",
            Self::Applied => "applied",
            Self::LoadStarted => "load-started",
            Self::LoadSucceeded => "load-succeeded",
            Self::ExecutionStarted => "execution-started",
            Self::ExecutionCompleted => "execution-completed",
            Self::ReconciliationRequired => "reconciliation-required",
            Self::Rejected => "rejected",
            Self::Unsupported => "unsupported",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StateTransition {
    pub from: ApplicationState,
    pub to: ApplicationState,
    pub at_unix_ms: Option<u64>,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Authorization {
    pub policy: ApplicationPolicy,
    pub confirmed: bool,
    pub approved: bool,
    pub reason: String,
    pub at_unix_ms: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompiledExecutionPlan {
    pub schema_version: u32,
    pub plan_id: String,
    pub model_path: String,
    pub model_fingerprint: Option<String>,
    pub hardware_fingerprint: String,
    pub config: ExecutableConfiguration,
    pub alternatives: Vec<ExecutableConfiguration>,
    pub estimate: MemoryEstimate,
    pub predictions: BTreeMap<PredictionMetric, crate::intelligence::predict::Prediction>,
    pub quality_status: QualityEvidenceStatus,
    pub memory_plan: Option<MemoryPlan>,
    pub preflight: Option<PreflightResult>,
    pub explanations: Vec<String>,
    pub unsupported_operations: Vec<String>,
    pub created_at_unix_ms: Option<u64>,
    pub limitations: Vec<String>,
}

impl CompiledExecutionPlan {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != EXECUTION_PLAN_SCHEMA_VERSION {
            return Err(format!(
                "unsupported execution plan schema {}",
                self.schema_version
            ));
        }
        if self.plan_id.is_empty() {
            return Err("execution plan id is empty".to_string());
        }
        self.config.validate()?;
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExecutionSession {
    pub schema_version: u32,
    pub session_id: String,
    pub plan_id: String,
    pub config_id: String,
    pub model_fingerprint: Option<String>,
    pub hardware_fingerprint: String,
    pub state: ApplicationState,
    pub transitions: Vec<StateTransition>,
    pub authorization: Option<Authorization>,
    pub preflight: Option<PreflightResult>,
    pub started_at_unix_ms: Option<u64>,
    pub finished_at_unix_ms: Option<u64>,
    pub error: Option<String>,
    pub observation: Option<super::observe::ExecutionObservation>,
    pub reconciliation: Option<super::reconcile::ReconciliationReport>,
    pub prediction_comparison: Option<super::observe::PredictionOutcome>,
    pub quality: QualityEvidenceStatus,
    pub promotion: Option<super::observe::PromotionResult>,
    pub fallback_reason: Option<String>,
    pub notes: Vec<String>,
}

impl ExecutionSession {
    pub fn new(plan: &CompiledExecutionPlan) -> Self {
        Self {
            schema_version: 1,
            session_id: format!(
                "exec-{}-{}",
                plan.plan_id,
                crate::profiling::now_unix_ms().unwrap_or(0)
            ),
            plan_id: plan.plan_id.clone(),
            config_id: plan.config.config_id.clone(),
            model_fingerprint: plan.model_fingerprint.clone(),
            hardware_fingerprint: plan.hardware_fingerprint.clone(),
            state: ApplicationState::Compiled,
            transitions: vec![StateTransition {
                from: ApplicationState::Draft,
                to: ApplicationState::Compiled,
                at_unix_ms: crate::profiling::now_unix_ms(),
                reason: "plan compiled".to_string(),
            }],
            authorization: None,
            preflight: plan.preflight.clone(),
            started_at_unix_ms: crate::profiling::now_unix_ms(),
            finished_at_unix_ms: None,
            error: None,
            observation: None,
            reconciliation: None,
            prediction_comparison: None,
            quality: plan.quality_status,
            promotion: None,
            fallback_reason: None,
            notes: Vec::new(),
        }
    }

    pub fn transition(&mut self, to: ApplicationState, reason: impl Into<String>) {
        let from = self.state;
        self.state = to;
        self.transitions.push(StateTransition {
            from,
            to,
            at_unix_ms: crate::profiling::now_unix_ms(),
            reason: reason.into(),
        });
        if matches!(
            to,
            ApplicationState::ExecutionCompleted
                | ApplicationState::Failed
                | ApplicationState::Rejected
                | ApplicationState::Cancelled
                | ApplicationState::Unsupported
        ) {
            self.finished_at_unix_ms = crate::profiling::now_unix_ms();
        }
    }

    pub fn authorize(
        &mut self,
        policy: ApplicationPolicy,
        confirmed: bool,
        preflight: &PreflightResult,
    ) -> bool {
        let approved = match policy {
            ApplicationPolicy::InspectOnly => false,
            ApplicationPolicy::RequireConfirmation => confirmed && preflight.permissive_ok,
            ApplicationPolicy::Strict => confirmed && preflight.strict_ok,
            ApplicationPolicy::BestEffort => confirmed && preflight.permissive_ok,
        };
        let reason = if !confirmed {
            "explicit confirmation was not provided".to_string()
        } else if !preflight.permissive_ok {
            "preflight has failed or unsupported conditions".to_string()
        } else if policy == ApplicationPolicy::Strict && !preflight.strict_ok {
            "strict policy rejected warnings/unknowns".to_string()
        } else {
            "authorized by policy and confirmation".to_string()
        };
        self.authorization = Some(Authorization {
            policy,
            confirmed,
            approved,
            reason: reason.clone(),
            at_unix_ms: crate::profiling::now_unix_ms(),
        });
        if !approved {
            self.transition(ApplicationState::Rejected, reason);
        }
        approved
    }
}

pub fn plan_id(
    model_fingerprint: Option<&str>,
    hardware_fingerprint: &str,
    config: &ExecutableConfiguration,
) -> String {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in format!(
        "{:?}|{}|{}",
        model_fingerprint, hardware_fingerprint, config.config_id
    )
    .as_bytes()
    {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("exec-plan-{hash:016x}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strict_policy_requires_no_unknowns() {
        let plan = CompiledExecutionPlan {
            schema_version: 1,
            plan_id: "p".to_string(),
            model_path: "/tmp/m.gguf".to_string(),
            model_fingerprint: Some("m".to_string()),
            hardware_fingerprint: "hw".to_string(),
            config: crate::execution_intel::config::ExecutableConfiguration {
                schema_version: 1,
                config_id: "c".to_string(),
                model_fingerprint: Some("m".to_string()),
                hardware_fingerprint: "hw".to_string(),
                runtime_schema: 3,
                backend: "cpu".to_string(),
                device_id: "cpu".to_string(),
                threads: 4,
                threads_batch: 4,
                gpu_layers: 0,
                context_tokens: 256,
                batch_tokens: 64,
                ubatch_tokens: 64,
                sequence_max: 1,
                kv_unified: false,
                kv_type_k: "f16".to_string(),
                kv_type_v: "f16".to_string(),
                load_mode: "mmap".to_string(),
                no_repack: false,
                offload_kqv: true,
                op_offload: true,
                flash_attn: "auto".to_string(),
                max_tokens: 16,
                fields: Vec::new(),
            },
            alternatives: Vec::new(),
            estimate: crate::memory_intel::estimate::estimate_memory(
                &crate::profiling::ModelProfile {
                    schema_version: 4,
                    fingerprint: Some("m".to_string()),
                    path: None,
                    architecture: Some("qwen2".to_string()),
                    kind: crate::model_architecture::ArchitectureKind::Dense,
                    parameters: Some(1),
                    file_bytes: 1,
                    tensor_payload_bytes: Some(1),
                    tensor_count: 1,
                    layer_count: Some(10),
                    embedding_length: Some(64),
                    head_count: Some(4),
                    head_count_kv: Some(2),
                    head_count_kv_per_layer: None,
                    head_count_per_layer: None,
                    key_length: None,
                    value_length: None,
                    sliding_window: None,
                    non_kv_state: Vec::new(),
                    context_max: Some(4096),
                    vocab_size: Some(100),
                    tokenizer_model: Some("gpt2".to_string()),
                    expert_count: None,
                    expert_used_count: None,
                    quantization: Some("Q4_0".to_string()),
                    quantization_mix: Vec::new(),
                    legacy_execution_supported: true,
                    forgecore_execution_supported: true,
                    unsupported_tensor_formats: Vec::new(),
                    routed_expert_bytes: None,
                    estimated_active_weight_bytes: None,
                    notes: Vec::new(),
                },
                &crate::model_requirements::ModelRequirements {
                    schema_version: 1,
                    model_fingerprint: Some("m".to_string()),
                    model_name: None,
                    architecture: Some("qwen2".to_string()),
                    architecture_info: None,
                    quantization: Some("Q4_0".to_string()),
                    tensor_count: 1,
                    file_bytes: crate::model_requirements::RequirementBytes::exact(1, "f"),
                    tensor_payload_bytes: crate::model_requirements::RequirementBytes::exact(
                        1, "p",
                    ),
                    fully_resident_weight_bytes: crate::model_requirements::RequirementBytes::exact(
                        1, "r",
                    ),
                    kv_cache_bytes: crate::model_requirements::RequirementBytes::estimated(1, "kv"),
                    state_breakdown: None,
                    context_tokens: 256,
                    batch_tokens: 64,
                    model_max_context_tokens: Some(4096),
                    resident_weights_plus_kv_bytes:
                        crate::model_requirements::RequirementBytes::exact(2, "s"),
                    mapped_weights_plus_kv_bytes:
                        crate::model_requirements::RequirementBytes::exact(2, "s"),
                    unknown_requirements: Vec::new(),
                    assumptions: Vec::new(),
                },
                0,
                false,
                1,
            ),
            predictions: BTreeMap::new(),
            quality_status: QualityEvidenceStatus::NotRequested,
            memory_plan: None,
            preflight: None,
            explanations: Vec::new(),
            unsupported_operations: Vec::new(),
            created_at_unix_ms: None,
            limitations: Vec::new(),
        };
        let mut session = ExecutionSession::new(&plan);
        let preflight = PreflightResult {
            schema_version: 1,
            overall: CheckStatus::Warning,
            checks: Vec::new(),
            strict_ok: false,
            permissive_ok: true,
            warnings: vec!["warning".to_string()],
            required_actions: Vec::new(),
        };
        assert!(!session.authorize(ApplicationPolicy::Strict, true, &preflight));
        assert_eq!(session.state, ApplicationState::Rejected);
    }

    use super::super::preflight::CheckStatus;
}
