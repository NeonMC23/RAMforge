//! Generic execution-strategy policy report.
//!
//! This module describes and validates the strategies RAMforge actually
//! supports (bounded CPU, partial GPU with host-resident native MoE cache,
//! partial GPU with external-device expert residency). It keeps hardware
//! observations, provider capability facts, model requirements and RAMforge
//! policy distinct, records requested vs admitted vs native-effective strategy,
//! and never performs automatic fallback or performance-driven selection.
//! Admission decisions remain owned by the existing bounded-CPU/GPU admission
//! implementations; a syntactically valid strategy is not treated as admitted.

use serde::{Deserialize, Serialize};

use crate::bounded_cpu::validate_bounded_cpu_inference_plan;
use crate::gpu_execution::{
    validate_gpu_execution_plan, GpuExecutionPolicy, GpuExpertResidencyStrategy,
};
use crate::inference_service::{InferenceService, ServiceState};
use crate::performance::ExecutionConfigurationSummary;

pub const EXECUTION_POLICY_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionStrategyKind {
    CpuBounded,
    GpuPartialHostResidentMoeCache,
    GpuPartialExternalExpertResidency,
}

impl ExecutionStrategyKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::CpuBounded => "cpu_bounded",
            Self::GpuPartialHostResidentMoeCache => "gpu_partial_host_resident_moe_cache",
            Self::GpuPartialExternalExpertResidency => "gpu_partial_external_expert_residency",
        }
    }

    pub fn from_gpu_strategy(strategy: GpuExpertResidencyStrategy) -> Self {
        match strategy {
            GpuExpertResidencyStrategy::HostResidentMoeCache => {
                Self::GpuPartialHostResidentMoeCache
            }
            GpuExpertResidencyStrategy::DeviceModelExternalResidency => {
                Self::GpuPartialExternalExpertResidency
            }
        }
    }

    pub fn gpu_strategy(self) -> Option<GpuExpertResidencyStrategy> {
        match self {
            Self::CpuBounded => None,
            Self::GpuPartialHostResidentMoeCache => {
                Some(GpuExpertResidencyStrategy::HostResidentMoeCache)
            }
            Self::GpuPartialExternalExpertResidency => {
                Some(GpuExpertResidencyStrategy::DeviceModelExternalResidency)
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionStrategyState {
    Selected,
    SupportedNotSelected,
    Unavailable,
    Unsupported,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FallbackPolicy {
    /// Strategy changes are explicit caller decisions only. RAMforge never
    /// silently switches CPU/GPU/residency strategy after admission, load,
    /// context creation, execution or an error.
    #[default]
    ExplicitSelectionOnlyNoSilentSwitch,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StrategyMemoryEnvelope {
    pub host_required_bytes: Option<u64>,
    pub host_available_bytes: Option<u64>,
    pub host_remaining_bytes: Option<u64>,
    pub device_projected_bytes: Option<u64>,
    pub device_free_bytes: Option<u64>,
    pub device_remaining_bytes: Option<u64>,
    pub host_resident_routed_expert_bytes: Option<u64>,
    pub moe_cache_bytes: Option<u64>,
    pub expert_host_staging_bytes: Option<u64>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StrategyAdmissionSummary {
    pub evaluated: bool,
    pub admitted: Option<bool>,
    pub outcome: String,
    pub rejection_code: Option<String>,
    pub rejection_detail: Option<String>,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecutionStrategyDescriptor {
    pub kind: ExecutionStrategyKind,
    pub label: String,
    pub state: ExecutionStrategyState,
    pub supported: bool,
    pub selected: bool,
    pub policy_attached: bool,
    pub placement_constraints: Vec<String>,
    pub required_provider_capabilities: Vec<String>,
    pub memory_envelope: StrategyMemoryEnvelope,
    pub admission: StrategyAdmissionSummary,
    pub notes: Vec<String>,
}

/// Model requirements derived from GGUF architecture metadata and, when
/// available, the GPU geometry/admission context. Kept separate from hardware
/// observations, provider capabilities and RAMforge execution policy.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelRequirementsSummary {
    pub architecture: Option<String>,
    pub architecture_kind: Option<String>,
    pub layer_count: Option<u64>,
    pub expert_count: Option<u64>,
    pub expert_used_count: Option<u64>,
    pub routed_expert_fraction_bps: Option<u32>,
    pub context_max: Option<u64>,
    pub embedding_length: Option<u64>,
    pub non_kv_state_components: Vec<String>,
    pub has_non_kv_state: bool,
    pub metadata_limitations: Vec<String>,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HardwareObservationSummary {
    pub device_id: Option<String>,
    pub device_total_bytes: Option<u64>,
    pub device_free_bytes: Option<u64>,
    pub host_available_bytes: Option<u64>,
    pub observed_at_unix_ms: Option<u64>,
    pub source: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProviderCapabilitySummary {
    pub architecture: Option<String>,
    pub architecture_registered: bool,
    pub metadata_validation: bool,
    pub general_inference_supported: bool,
    pub bounded_cpu_supported: bool,
    pub gpu_inference_supported: bool,
    pub tokenizer_contract: Option<String>,
    pub gpu_contract_capacity_stage: Option<String>,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PerformancePolicyFoundation {
    pub automatic_strategy_selection_enabled: bool,
    pub automatic_thread_selection_enabled: bool,
    pub evidence_requirements: Vec<String>,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExecutionPolicyReport {
    pub schema_version: u32,
    pub model_path: String,
    pub model_fingerprint: Option<String>,
    pub architecture: Option<String>,
    pub requested_strategy: Option<ExecutionStrategyKind>,
    pub admitted_strategy: Option<ExecutionStrategyKind>,
    pub effective_strategy: Option<ExecutionStrategyKind>,
    pub strategy_candidates: Vec<ExecutionStrategyDescriptor>,
    pub fallback_policy: FallbackPolicy,
    pub automatic_strategy_switching: bool,
    pub cpu_bounded_fallback_available: bool,
    pub cpu_bounded_fallback_note: String,
    pub requested_configuration: ExecutionConfigurationSummary,
    pub model_requirements: ModelRequirementsSummary,
    pub hardware_observations: HardwareObservationSummary,
    pub provider_capabilities: ProviderCapabilitySummary,
    pub performance_policy: PerformancePolicyFoundation,
    pub notes: Vec<String>,
}

fn admission_from_code(
    outcome: String,
    admitted: bool,
    rejection_code: Option<String>,
    rejection_detail: Option<String>,
) -> StrategyAdmissionSummary {
    StrategyAdmissionSummary {
        evaluated: true,
        admitted: Some(admitted),
        outcome,
        rejection_code,
        rejection_detail,
        notes: Vec::new(),
    }
}

/// Build a generic execution-strategy policy report for the current service.
/// Hardware observations are copied from real admission/residency records;
/// supported alternatives that were not configured/admitted are never shown as
/// admitted or selected.
pub fn build_execution_policy_report(service: &InferenceService) -> ExecutionPolicyReport {
    let plan = service.plan();
    let capabilities = service.capabilities();
    let requested_configuration = service.execution_configuration();
    let gpu_contract = service.gpu_execution_service_contract();
    let architecture = plan
        .architecture
        .as_ref()
        .and_then(|metadata| metadata.architecture.clone());
    let capability = architecture
        .as_deref()
        .and_then(crate::support::architecture_capability);
    let architecture_registered = capability.is_some();
    let metadata_validation = gpu_contract.metadata_validation;
    let architecture_metadata = plan.architecture.as_ref();
    let model_requirements = {
        let mut notes = vec![
            "model requirements are metadata facts; they do not assert native residency, capacity or admission".to_string(),
        ];
        let non_kv_state_components: Vec<String> = architecture_metadata
            .map(|metadata| {
                metadata
                    .non_kv_state
                    .iter()
                    .map(|state| state.kind.clone())
                    .collect()
            })
            .unwrap_or_default();
        let has_non_kv_state = !non_kv_state_components.is_empty();
        if has_non_kv_state {
            notes.push(
                "non-KV hybrid state is declared; full KV reset is the validated safe default and partial prefix reuse is not assumed".to_string(),
            );
        }
        if architecture_metadata.is_none() {
            notes.push(
                "plan architecture metadata is unavailable; model requirements are unestablished"
                    .to_string(),
            );
        }
        let expert_count = architecture_metadata.and_then(|metadata| metadata.expert_count);
        let expert_used_count =
            architecture_metadata.and_then(|metadata| metadata.expert_used_count);
        if expert_count.is_some() || expert_used_count.is_some() {
            notes.push("routed-expert metadata present; partial GPU MoE strategies are eligible for evaluation".to_string());
        } else if architecture_registered {
            notes.push("no routed-expert metadata declared; MoE expert-residency strategies are not applicable".to_string());
        }
        ModelRequirementsSummary {
            architecture: architecture.clone(),
            architecture_kind: architecture_metadata
                .map(|metadata| format!("{:?}", metadata.kind).to_ascii_lowercase()),
            layer_count: architecture_metadata.and_then(|metadata| metadata.layer_count),
            expert_count,
            expert_used_count,
            routed_expert_fraction_bps: architecture_metadata
                .and_then(|metadata| metadata.routed_expert_fraction_bps),
            context_max: architecture_metadata.and_then(|metadata| metadata.context_max),
            embedding_length: architecture_metadata.and_then(|metadata| metadata.embedding_length),
            non_kv_state_components,
            has_non_kv_state,
            metadata_limitations: architecture_metadata
                .map(|metadata| metadata.limitations.clone())
                .unwrap_or_default(),
            notes,
        }
    };
    let provider_general_supported =
        capability.is_some_and(|entry| entry.forgecore_run.is_supported());
    let provider_bounded_supported =
        capability.is_some_and(|entry| entry.forgecore_bounded_cpu_run.is_supported());
    let provider_gpu_supported =
        capability.is_some_and(|entry| entry.forgecore_gpu_run.is_supported());
    let model_has_routed_experts = model_requirements.expert_count.unwrap_or(0) > 0;

    let requested_strategy = if service.bounded_cpu_policy().is_some() {
        Some(ExecutionStrategyKind::CpuBounded)
    } else {
        service.gpu_execution_policy().map(|policy| {
            ExecutionStrategyKind::from_gpu_strategy(policy.expert_residency_strategy)
        })
    };

    let bounded_admission = service.bounded_cpu_admission();
    let gpu_admission = service.gpu_execution_admission();
    let gpu_residency = service.current_gpu_execution_residency();
    let gpu_policy = service.gpu_execution_policy();
    let bounded_policy = service.bounded_cpu_policy();

    let admitted_strategy = match requested_strategy {
        Some(ExecutionStrategyKind::CpuBounded) => bounded_admission
            .filter(|decision| decision.is_admitted())
            .map(|_| ExecutionStrategyKind::CpuBounded),
        Some(
            kind @ (ExecutionStrategyKind::GpuPartialHostResidentMoeCache
            | ExecutionStrategyKind::GpuPartialExternalExpertResidency),
        ) => gpu_admission
            .filter(|decision| decision.is_admitted())
            .map(|_| kind),
        None => None,
    };

    let effective_strategy = if admitted_strategy == Some(ExecutionStrategyKind::CpuBounded) {
        let effective_config = requested_configuration.effective_configuration_verified;
        let residency_ok = service
            .bounded_cpu_residency()
            .is_none_or(|residency| residency.is_verified());
        (effective_config
            && residency_ok
            && !matches!(
                service.state(),
                ServiceState::Empty | ServiceState::Terminated
            ))
        .then_some(ExecutionStrategyKind::CpuBounded)
    } else if let Some(kind) = admitted_strategy {
        let residency_ok = gpu_residency
            .as_ref()
            .and_then(|residency| residency.within_admission)
            .unwrap_or(false);
        (residency_ok
            && requested_configuration.effective_configuration_verified
            && !matches!(
                service.state(),
                ServiceState::Empty | ServiceState::Terminated
            ))
        .then_some(kind)
    } else {
        None
    };

    let cpu_structural = if bounded_policy.is_some() {
        validate_bounded_cpu_inference_plan(plan, bounded_policy).err()
    } else {
        None
    };
    let cpu_supported = provider_bounded_supported
        && architecture_registered
        && metadata_validation
        && cpu_structural.is_none();
    let cpu_selected = requested_strategy == Some(ExecutionStrategyKind::CpuBounded);
    let cpu_policy_attached = bounded_policy.is_some();
    let mut cpu_notes = vec![
        "CPU-only bounded contract: single sequence, batch=ubatch=1, mmap-no-prefetch, no repacking, greedy requests; resource guards remain authoritative".to_string(),
    ];
    if !cpu_policy_attached {
        cpu_notes.push(
            "BoundedCpuPolicy is not attached to this service; the provider/model capability is reported separately from the current service configuration, and CPU bounded execution requires an explicit separate CPU plan/policy configuration and admission".to_string(),
        );
    }
    if !provider_bounded_supported {
        cpu_notes.push(
            "architecture registry does not mark forgecore_bounded_cpu_run supported for this architecture".to_string(),
        );
    }
    if let Some(error) = cpu_structural.as_ref() {
        cpu_notes.push(format!("structural validation rejected: {error}"));
    }
    let cpu_admission = bounded_admission
        .map(|decision| {
            admission_from_code(
                format!("{:?}", decision.outcome),
                decision.is_admitted(),
                decision
                    .rejection
                    .as_ref()
                    .map(|rejection| format!("{:?}", rejection.code)),
                decision
                    .rejection
                    .as_ref()
                    .map(|rejection| rejection.detail.clone()),
            )
        })
        .unwrap_or_else(|| StrategyAdmissionSummary {
            evaluated: false,
            admitted: None,
            outcome: "not_evaluated".to_string(),
            rejection_code: None,
            rejection_detail: None,
            notes: vec!["no bounded-CPU admission record for this service".to_string()],
        });
    let cpu_memory = bounded_admission
        .map(|decision| StrategyMemoryEnvelope {
            host_required_bytes: decision.host_required_with_headroom_bytes,
            host_available_bytes: decision.host_available_bytes,
            host_remaining_bytes: decision.host_remaining_after_admission_bytes,
            ..StrategyMemoryEnvelope::default()
        })
        .unwrap_or_default();
    let cpu_state = if cpu_selected && cpu_supported {
        ExecutionStrategyState::Selected
    } else if cpu_supported && cpu_policy_attached {
        ExecutionStrategyState::SupportedNotSelected
    } else if cpu_supported && !cpu_policy_attached {
        ExecutionStrategyState::Unavailable
    } else {
        ExecutionStrategyState::Unsupported
    };

    let gpu_policy_for = |strategy: GpuExpertResidencyStrategy| -> Option<GpuExecutionPolicy> {
        if let Some(policy) = gpu_policy {
            let mut candidate = policy.clone();
            candidate.expert_residency_strategy = strategy;
            candidate.validate().ok()?;
            Some(candidate)
        } else {
            None
        }
    };
    let gpu_candidate = |kind: ExecutionStrategyKind| -> ExecutionStrategyDescriptor {
        let strategy = kind
            .gpu_strategy()
            .expect("GPU strategy kind has a provider residency strategy");
        let selected = requested_strategy == Some(kind);
        let policy_attached = gpu_policy.is_some();
        let candidate_policy = gpu_policy_for(strategy);
        let structural = candidate_policy
            .as_ref()
            .map(|policy| validate_gpu_execution_plan(plan, Some(policy)))
            .transpose()
            .err();
        let gpu_model_supported = provider_gpu_supported
            && architecture_registered
            && metadata_validation
            && model_has_routed_experts;
        let supported = gpu_model_supported
            && if policy_attached {
                candidate_policy.is_some() && structural.is_none()
            } else {
                true
            };
        let state = if selected && supported {
            ExecutionStrategyState::Selected
        } else if supported && policy_attached {
            ExecutionStrategyState::SupportedNotSelected
        } else if supported && !policy_attached {
            ExecutionStrategyState::Unavailable
        } else {
            ExecutionStrategyState::Unsupported
        };
        let (admission, envelope, notes) = if selected && policy_attached {
            let admission = gpu_admission
                .map(|decision| {
                    admission_from_code(
                        decision.outcome.clone(),
                        decision.is_admitted(),
                        decision
                            .rejection
                            .as_ref()
                            .map(|rejection| format!("{:?}", rejection.code)),
                        decision
                            .rejection
                            .as_ref()
                            .map(|rejection| rejection.detail.clone()),
                    )
                })
                .unwrap_or_else(|| StrategyAdmissionSummary {
                    evaluated: false,
                    admitted: None,
                    outcome: "not_evaluated".to_string(),
                    rejection_code: None,
                    rejection_detail: None,
                    notes: vec![
                        "GPU admission has not been evaluated (service not loaded)".to_string()
                    ],
                });
            let envelope = gpu_admission
                .map(|decision| StrategyMemoryEnvelope {
                    host_required_bytes: Some(decision.host_required_bytes),
                    host_available_bytes: decision.host_available_bytes,
                    host_remaining_bytes: decision.host_remaining_after_admission_bytes,
                    device_projected_bytes: Some(decision.projected_total_device_bytes),
                    device_free_bytes: decision.device_free_bytes,
                    device_remaining_bytes: decision.device_remaining_after_admission_bytes,
                    host_resident_routed_expert_bytes: Some(
                        decision.host_resident_routed_expert_bytes,
                    ),
                    moe_cache_bytes: Some(decision.projected_moe_cache_bytes),
                    expert_host_staging_bytes: Some(decision.host_expert_staging_bytes),
                })
                .unwrap_or_default();
            let notes = vec![
                "actual device/host admission and native placement readback are recorded for the selected strategy".to_string(),
            ];
            (admission, envelope, notes)
        } else {
            let notes = vec![
                "not selected by this service; structural validation does not constitute admission and no automatic switching is performed".to_string(),
                "requires a separate explicit plan/policy service and real device/host admission".to_string(),
            ];
            (
                StrategyAdmissionSummary {
                    evaluated: false,
                    admitted: None,
                    outcome: "not_evaluated_not_selected".to_string(),
                    rejection_code: None,
                    rejection_detail: None,
                    notes: vec![
                        "alternative strategy was not configured or admitted for this service"
                            .to_string(),
                    ],
                },
                StrategyMemoryEnvelope::default(),
                notes,
            )
        };
        let mut notes = notes;
        if !provider_gpu_supported {
            notes.push(
                "architecture registry does not mark forgecore_gpu_run supported for this architecture"
                    .to_string(),
            );
        }
        if !metadata_validation {
            notes.push(
                "architecture metadata validation is not established for this model/plan"
                    .to_string(),
            );
        }
        if !model_has_routed_experts {
            notes.push(
                "model declares no routed experts; MoE expert-residency strategies are not applicable"
                    .to_string(),
            );
        }
        if supported && !policy_attached {
            notes.push(
                "provider/model capability is reported separately from the current service configuration; this strategy is unavailable without an explicit GPU plan/policy and real device/host admission"
                    .to_string(),
            );
        }
        if let Some(error) = structural.as_ref() {
            notes.push(format!("structural validation rejected: {error}"));
        }
        ExecutionStrategyDescriptor {
            kind,
            label: kind.label().to_string(),
            state,
            supported,
            selected,
            policy_attached,
            placement_constraints: match kind {
                ExecutionStrategyKind::GpuPartialHostResidentMoeCache => vec![
                    "partial CUDA layer offload; no full-GPU placement assumed".to_string(),
                    "routed experts of GPU layers stay host file-backed; native bounded MoE cache on device".to_string(),
                    "single sequence, batch/ubatch bounded by host-resident MoE cache geometry, greedy or temperature/top-k/top-p sampled generation; explicit device/host admission required".to_string(),
                ],
                ExecutionStrategyKind::GpuPartialExternalExpertResidency => vec![
                    "partial CUDA layer offload; no full-GPU placement assumed".to_string(),
                    "callback-scoped external-device expert residency via provider async H2D jobs; no transfer/compute overlap".to_string(),
                    "single sequence, batch=ubatch=1, greedy or temperature/top-k/top-p sampled generation; explicit device/host admission required".to_string(),
                ],
                ExecutionStrategyKind::CpuBounded => Vec::new(),
            },
            required_provider_capabilities: vec![
                "forgecore_gpu_run".to_string(),
                "architecture metadata validation and geometry".to_string(),
                "actual GPU device-memory observation".to_string(),
                "provider-native tokenizer".to_string(),
            ],
            memory_envelope: envelope,
            admission,
            notes,
        }
    };

    let mut strategy_candidates = vec![
        ExecutionStrategyDescriptor {
            kind: ExecutionStrategyKind::CpuBounded,
            label: ExecutionStrategyKind::CpuBounded.label().to_string(),
            state: cpu_state,
            supported: cpu_supported,
            selected: cpu_selected,
            policy_attached: cpu_policy_attached,
            placement_constraints: vec![
                "CPU-only, zero GPU layers; CPU/kv cache state in host memory".to_string(),
                "mmap-no-prefetch, no repacking, single sequence, batch=ubatch=1, greedy"
                    .to_string(),
                "measured host anonymous-memory admission and runtime resource guards".to_string(),
            ],
            required_provider_capabilities: vec![
                "forgecore_bounded_cpu_run".to_string(),
                "architecture metadata validation".to_string(),
                "provider-native tokenizer".to_string(),
            ],
            memory_envelope: cpu_memory,
            admission: cpu_admission,
            notes: cpu_notes,
        },
        gpu_candidate(ExecutionStrategyKind::GpuPartialHostResidentMoeCache),
        gpu_candidate(ExecutionStrategyKind::GpuPartialExternalExpertResidency),
    ];
    strategy_candidates.sort_by(|left, right| left.label.cmp(&right.label));

    let hardware_observations = gpu_admission
        .map(|decision| HardwareObservationSummary {
            device_id: Some(decision.device_id.clone()),
            device_total_bytes: decision.device_total_bytes,
            device_free_bytes: decision.device_free_bytes,
            host_available_bytes: decision
                .host_available_bytes
                .or_else(|| bounded_admission.and_then(|isa| isa.host_available_bytes)),
            observed_at_unix_ms: gpu_residency.as_ref().and_then(|r| r.sampled_at_unix_ms),
            source: "gpu admission/residency observation".to_string(),
        })
        .or_else(|| {
            bounded_admission.map(|decision| HardwareObservationSummary {
                device_id: None,
                device_total_bytes: None,
                device_free_bytes: None,
                host_available_bytes: decision.host_available_bytes,
                observed_at_unix_ms: decision.observed_at_unix_ms,
                source: "bounded cpu admission observation".to_string(),
            })
        })
        .unwrap_or_else(|| HardwareObservationSummary {
            source: "no admission/hardware observation recorded".to_string(),
            ..HardwareObservationSummary::default()
        });

    let provider_capabilities = ProviderCapabilitySummary {
        architecture: architecture.clone(),
        architecture_registered,
        metadata_validation,
        general_inference_supported: provider_general_supported,
        bounded_cpu_supported: provider_bounded_supported,
        gpu_inference_supported: provider_gpu_supported,
        tokenizer_contract: capabilities.tokenizer_contract.clone(),
        gpu_contract_capacity_stage: Some(gpu_contract.capacity_stage.clone()),
        notes: vec![
            "provider capability facts come from the architecture registry and model metadata validation; current service/plan eligibility and admission are reported separately in requested_configuration and strategy_candidates".to_string(),
        ],
    };

    let cpu_bounded_fallback_available = provider_bounded_supported;
    let cpu_bounded_fallback_note = if cpu_bounded_fallback_available {
        "CPU bounded execution is a separately selectable strategy with an explicit CPU plan/policy and fresh admission; RAMforge never switches to it silently after admission, load, context creation, execution or an error".to_string()
    } else {
        "bounded CPU execution is not marked supported for this architecture; no fallback is assumed".to_string()
    };

    let performance_policy = PerformancePolicyFoundation {
        automatic_strategy_selection_enabled: false,
        automatic_thread_selection_enabled: false,
        evidence_requirements: vec![
            "controlled repeated trials under equivalent prompts, generation limits, session behavior, resource budgets and host/storage-cache conditions".to_string(),
            "separate cold and warm measurements with reported variability and storage/page-fault accounting".to_string(),
            "explicit provider/native timing contract for native compute vs result-copy attribution".to_string(),
            "hardware facts, provider capabilities, model requirements and RAMforge policy kept distinct".to_string(),
        ],
        notes: vec![
            "automatic strategy/thread selection remains disabled: N3.3/N3.4 evidence is not sufficient for a trustworthy automated optimizer".to_string(),
            "requested, admitted and native-effective configurations are reported separately for explicit policy decisions".to_string(),
        ],
    };

    let mut notes = vec![
        "strategy capabilities are evaluated from the current plan/attached policy; supported alternatives are not admitted or selectable without a separate explicit plan/policy and admission".to_string(),
        "fallback is explicit only; RAMforge does not silently switch strategy after admission/load/context/execution errors".to_string(),
    ];
    if requested_strategy.is_none() {
        notes.push(
            "no bounded/hybrid execution strategy policy is attached; this service uses the legacy/general service path and is not represented as a bounded or hybrid strategy".to_string(),
        );
    }

    ExecutionPolicyReport {
        schema_version: EXECUTION_POLICY_SCHEMA_VERSION,
        model_path: plan.model_path.clone(),
        model_fingerprint: plan.model_fingerprint.clone(),
        architecture,
        requested_strategy,
        admitted_strategy,
        effective_strategy,
        strategy_candidates,
        fallback_policy: FallbackPolicy::default(),
        automatic_strategy_switching: false,
        cpu_bounded_fallback_available,
        cpu_bounded_fallback_note,
        requested_configuration,
        model_requirements,
        hardware_observations,
        provider_capabilities,
        performance_policy,
        notes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::performance::PERFORMANCE_SCHEMA_VERSION;

    #[test]
    fn execution_policy_schema_constants_and_serde_are_stable() {
        assert_eq!(EXECUTION_POLICY_SCHEMA_VERSION, 1);
        assert_eq!(PERFORMANCE_SCHEMA_VERSION, 1);
        let report = ExecutionPolicyReport {
            schema_version: EXECUTION_POLICY_SCHEMA_VERSION,
            model_path: "/models/m.gguf".to_string(),
            model_fingerprint: None,
            architecture: Some("llama".to_string()),
            requested_strategy: Some(ExecutionStrategyKind::CpuBounded),
            admitted_strategy: None,
            effective_strategy: None,
            strategy_candidates: vec![ExecutionStrategyDescriptor {
                kind: ExecutionStrategyKind::CpuBounded,
                label: ExecutionStrategyKind::CpuBounded.label().to_string(),
                state: ExecutionStrategyState::Unavailable,
                supported: false,
                selected: true,
                policy_attached: false,
                placement_constraints: Vec::new(),
                required_provider_capabilities: Vec::new(),
                memory_envelope: StrategyMemoryEnvelope::default(),
                admission: StrategyAdmissionSummary::default(),
                notes: Vec::new(),
            }],
            fallback_policy: FallbackPolicy::default(),
            automatic_strategy_switching: false,
            cpu_bounded_fallback_available: true,
            cpu_bounded_fallback_note: "explicit only".to_string(),
            requested_configuration: serde_json::from_value(serde_json::json!({
                "schema_version": 1,
                "model_path": "/models/m.gguf",
                "model_fingerprint": null,
                "architecture": "llama",
                "execution_mode": "cpu",
                "backend": "cpu",
                "device_id": "cpu",
                "context_tokens_requested": 64,
                "context_tokens_effective": null,
                "batch_tokens_requested": 1,
                "batch_tokens_effective": null,
                "ubatch_tokens_requested": 1,
                "ubatch_tokens_effective": null,
                "sequence_max_requested": 1,
                "sequence_max_effective": null,
                "threads_requested": 2,
                "threads_effective": null,
                "threads_batch_requested": 2,
                "threads_batch_effective": null,
                "kv_type_k": "f16",
                "kv_type_v": "f16",
                "flash_attn": "auto",
                "kv_types_native_readback": null,
                "load_mode": "mmap-no-prefetch",
                "weight_repacking": false,
                "prefix_reuse_enabled": false,
                "bounded_cpu_policy_attached": false,
                "gpu_execution_policy_attached": false,
                "effective_threads_match_requested": null,
                "effective_threads_batch_match_requested": null,
                "effective_configuration_verified": false,
                "notes": []
            }))
            .expect("configuration"),
            model_requirements: ModelRequirementsSummary::default(),
            hardware_observations: HardwareObservationSummary::default(),
            provider_capabilities: ProviderCapabilitySummary::default(),
            performance_policy: PerformancePolicyFoundation::default(),
            notes: Vec::new(),
        };
        let json = serde_json::to_string(&report).expect("serialize");
        let back: ExecutionPolicyReport = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back, report);
        assert_eq!(
            FallbackPolicy::default(),
            FallbackPolicy::ExplicitSelectionOnlyNoSilentSwitch
        );
        assert!(!report.automatic_strategy_switching);
        assert!(
            !report
                .performance_policy
                .automatic_strategy_selection_enabled
        );
        assert!(!report.performance_policy.automatic_thread_selection_enabled);
    }
}
