//! Transport-independent operational inference service.
//!
//! The service owns one model/context at a time, executes through forgeCORE,
//! streams decoded text through a caller callback, and supports cooperative
//! cancellation between token decodes. It is not an inference implementation.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use rand::rngs::StdRng;
use rand::SeedableRng;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::bounded_cpu::{
    effective_bounded_cpu_requirements, evaluate_bounded_cpu_admission,
    validate_bounded_cpu_effective_configuration, verify_bounded_cpu_tensor_residency,
    BoundedCpuAdmissionDecision, BoundedCpuEffectiveConfiguration, BoundedCpuPolicy,
    BoundedCpuRejection, BoundedCpuRejectionCode, BoundedCpuResidencyReport,
};
use crate::bounded_generation::{
    analyze_logits, capture_generation_resource_snapshot, summarize_generation_emissions,
    validate_decode_observation, BoundedGenerationReport, BoundedGenerationRequest,
    CheckpointObservationPolicy, ContextReusePolicy, GenerationCheckpointAbort,
    GenerationContextDisposition, GenerationDecodeObservation, GenerationEmissionEvent,
    GenerationEmissionSource, GenerationExecutionMonitor, GenerationObservationErrorKind,
    GenerationOutcome, GenerationPeakMetrics, GenerationResourceObservation, GenerationStopReason,
};
use crate::budget_coordination::{
    BudgetCoordinationError, BudgetCoordinator, HostDeviceBudgetSnapshot,
};
use crate::context_config::{FlashAttentionMode, KvCacheType};
use crate::cuda_dynamic_expert::CudaDynamicExpertResidualState;
use crate::cuda_dynamic_expert::{
    verify_cuda_dynamic_bridge_model, CudaDynamicExpertBridge, CudaDynamicExpertError,
    CudaDynamicExpertEvidenceSnapshot, CudaDynamicExpertStats, ProviderExpertTransferPolicy,
    CUDA_DYNAMIC_EXPERT_SCHEMA_VERSION,
};
use crate::cuda_paged_kv::{
    layout_for_model, validate_model_metadata_binding, validate_model_preflight,
    CudaPagedKvAttachment, CudaPagedKvBlockObservationSnapshot, CudaPagedKvCleanupReport,
    CudaPagedKvRetirementSnapshot,
    CudaPagedKvConfig, CudaPagedKvConsistencyCheck, CudaPagedKvCopyReport,
    CudaPagedKvCowCapability, CudaPagedKvCowReport, CudaPagedKvError, CudaPagedKvEvictionReport,
    CudaPagedKvManager, CudaPagedKvMirrorIntegritySnapshot, CudaPagedKvMutationIntegritySnapshot,
    CudaPagedKvPendingReleaseReport, CudaPagedKvPoolCounters, CudaPagedKvPoolCounts,
    CudaPagedKvSequenceReleaseReport, CudaPagedKvSequenceSnapshot, CudaPagedKvSnapshot,
    LogitProbeReport, LogitProbeStep,
};
use crate::device_budget::DeviceMemoryBudget;
use crate::dynamic_expert::{
    verify_dynamic_bridge_model, DynamicExpertBridge, DynamicExpertEvidenceSnapshot,
    DynamicExpertStats, DYNAMIC_EXPERT_SCHEMA_VERSION,
};
use crate::expert_boundary::{
    verify_bridge_model, ExpertBoundaryBridge, ExpertBoundaryStats, StaticExpertPlacementReport,
};
use crate::expert_cache::{ExpertCacheConfig, PrefetchConfig};
use crate::forgecore::{
    provider_process_safety_observation, ForgeCoreContextOptions, ForgeCoreContinuousStep,
    ForgeCoreModel, ForgeCoreModelOptions, ForgeCoreSession, ProviderSafetyObservation,
};
use crate::gpu_admission::{
    evaluate_gpu_paged_kv_admission, reject_admission_without_runtime, GpuAdmissionContext,
    GpuAdmissionCowBlock, GpuAdmissionDecision, GpuAdmissionSequenceState, GpuAdmissionSnapshot,
    GpuAdmissionState, GpuPagedKvAdmissionRequest,
};
use crate::gpu_execution::{
    evaluate_gpu_execution_admission, host_moe_only_tensor_names, host_moe_only_tensor_patterns,
    host_resident_expert_patterns, host_resident_expert_tensor_names, open_gpu_runtime_for_device,
    validate_gpu_execution_plan, verify_host_resident_expert_residency, GpuDeviceMemoryObservation,
    GpuExecutionAdmissionDecision, GpuExecutionPolicy, GpuExecutionRejectionCode,
    GpuExecutionResidencyReport, GpuExpertResidencyStrategy,
};
use crate::gpu_observability::{
    collect_observability, GpuObservability, StagingCounters, StagingObservation, StagingState,
};
use crate::gpu_operational::{
    orchestrate_paged_kv_cleanup, GpuCapabilityAssessment, GpuOperationalError,
    GpuOperationalFault, GpuOperationalSnapshot, GpuOperationalState, GpuOperationalTracker,
    GpuRecoveryOutcome, GPU_OPERATIONAL_SCHEMA_VERSION,
};
use crate::gpu_runtime::{
    R12CapabilityState, R12GpuRuntime, R12GpuRuntimeReport, R12PagedKvProbeResult,
};
use crate::host_staging::{
    HostStagingMode, HostStagingReport, HostStagingStatus, PinnedPool, ReadBatching,
};
use crate::hybrid_pipeline::{
    safety_summary_flags, HybridPipelineCoordinator, HybridPipelineCoordinatorSnapshot,
    HybridPipelineReport, HybridPipelineRequestReport, HybridPipelineStage,
    PipelineBackpressureReason, PipelineCacheSummary, PipelineFailureKind, PipelineRequestOutcome,
    PipelineResidencyBackend, PipelineResidencyEntry, PipelineResidencyState,
    PipelineResidencySummary, PipelineResidencyVerification, PipelineSchedulingDecision,
    PipelineTransferSummary, StagedLayerTransferSummary, HYBRID_PIPELINE_RESIDENCY_REPORT_LIMIT,
    HYBRID_PIPELINE_SCHEMA_VERSION,
};
use crate::machine_profile::{collect_machine_profile, MachineProfileConfig};
use crate::memory_report::{process_io, process_memory_split, process_rss, ProcessIo};
use crate::model_requirements::{model_requirements, ModelRequirementConfig};
use crate::n3_experiment::{N3DecodeObservation, N3ExperimentAuthorization, N3ExperimentInputMode};
use crate::native_kv_state::{
    NativeKvContextKey, NativeKvStateCache, NativeKvStateConfig, NativeKvStateError,
    NativeKvStateId, NativeKvStateRestoreReport, NativeKvStateStoreReport,
};
use crate::performance::{
    ExecutionConfigurationSummary, ObservationProfile, PERFORMANCE_SCHEMA_VERSION,
};
use crate::profiling::model_profile;
use crate::request_scheduler::{SchedulerResourceContext, SchedulerResourceDeviceContext};
use crate::residency_engine::process_faults;
use crate::runtime_intel::continuous::{
    ContinuousConfig, ContinuousEngine, ContinuousRequest, ContinuousRunInput,
    ContinuousSessionReport, ContinuousStep, ContinuousStepOutput,
};
use crate::runtime_intel::proposal::AutonomyPolicy;
use crate::runtime_intel::resource_model::MemoryDomain;
use crate::runtime_plan::RuntimePlan;
use crate::sampling::Sampler;
use crate::shared_budget::SharedMemoryBudget;
use crate::staging::{Engine, StagingError};
use crate::staging_plan::{StagingLayerPlan, StagingPlan, StagingPlanState, StagingRequest};
use crate::tokenizer_contract::{
    ProviderStreamingDecoder, TokenizerContract, TokenizerContractError,
};
use crate::weight_streaming::WeightStreamingConfig;
use crate::ExpertRoutingOptions;
use forge_core::{ExpertBindingInfo, ExpertLifecycleState};
use ramforge_core::{discover_model_set, Tokenizer};

pub const INFERENCE_SERVICE_API_VERSION: u32 = 8;

/// Minimum native context granularity used by request-bounded adaptive GPU
/// host-resident MoE contexts. Native hybrid contexts are padded to 256 cells.
const ADAPTIVE_GPU_CONTEXT_MIN_TOKENS: u32 = 256;
const ADAPTIVE_GPU_CONTEXT_STEP_TOKENS: u32 = 256;

fn adaptive_context_tokens_for_request(configured: u32, required_tokens: usize) -> u32 {
    if configured <= ADAPTIVE_GPU_CONTEXT_MIN_TOKENS {
        return configured;
    }
    let required = u32::try_from(required_tokens).unwrap_or(u32::MAX).max(1);
    let rounded = required.saturating_add(ADAPTIVE_GPU_CONTEXT_STEP_TOKENS - 1)
        / ADAPTIVE_GPU_CONTEXT_STEP_TOKENS
        * ADAPTIVE_GPU_CONTEXT_STEP_TOKENS;
    rounded.clamp(ADAPTIVE_GPU_CONTEXT_MIN_TOKENS, configured)
}

fn adaptive_gpu_placement_compatible(
    loaded: &GpuExecutionAdmissionDecision,
    candidate: &GpuExecutionAdmissionDecision,
) -> bool {
    candidate.is_admitted()
        && candidate.expert_residency_strategy == loaded.expert_residency_strategy
        && candidate.architecture == loaded.architecture
        && candidate.device_id == loaded.device_id
        && candidate.requested_gpu_layers == loaded.requested_gpu_layers
        && candidate.offloaded_transformer_layers == loaded.offloaded_transformer_layers
        && candidate.offloaded_layers == loaded.offloaded_layers
        && candidate.output_layer_on_gpu == loaded.output_layer_on_gpu
        && candidate.projected_model_bytes == loaded.projected_model_bytes
        && candidate.projected_model_bytes_before_host_residency
            == loaded.projected_model_bytes_before_host_residency
        && candidate.host_resident_routed_expert_bytes == loaded.host_resident_routed_expert_bytes
        && candidate.host_resident_routed_layer_count == loaded.host_resident_routed_layer_count
        && candidate.moe_only_transformer_layers == loaded.moe_only_transformer_layers
        && candidate.routed_layer_count == loaded.routed_layer_count
        && candidate.max_layer_per_expert_bytes == loaded.max_layer_per_expert_bytes
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ServiceState {
    Empty,
    ModelLoaded,
    Ready,
    Generating,
    Failed,
    Terminated,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServiceCapabilities {
    pub api_version: u32,
    pub backend: String,
    pub device: String,
    pub streaming: bool,
    pub cooperative_cancellation: bool,
    pub multiple_sessions: bool,
    pub concurrent_generation: bool,
    pub max_context_tokens: Option<u32>,
    pub execution_modes: Vec<String>,
    pub gpu_execution: bool,
    /// R12 native artifact/procedure availability. A selectable CUDA device
    /// does not prove any R12 native proc is present; this stays
    /// `requires_probe` until an actual native probe/session reports a result.
    #[serde(default)]
    pub r12_native_artifact: R12CapabilityState,
    #[serde(default)]
    pub r12_cuda_dense_standalone: R12CapabilityState,
    #[serde(default)]
    pub r12_cuda_experts: R12CapabilityState,
    #[serde(default)]
    pub r12_cuda_paged_kv: R12CapabilityState,
    #[serde(default)]
    pub r12_support_reason: Option<String>,
    #[serde(default)]
    pub cuda_paged_kv_requested: bool,
    /// Whether the resolved architecture is validated for forgeCORE/libllama
    /// inference execution. Model load/context/tokenizer availability does not
    /// imply this stage.
    #[serde(default)]
    pub inference_execution_supported: bool,
    #[serde(default)]
    pub inference_execution_reason: Option<String>,
    #[serde(default)]
    pub tokenizer_contract: Option<String>,
    /// Bounded CPU inference execution is available for this plan under the
    /// attached BoundedCpuPolicy contract (CPU-only, file-backed, greedy).
    #[serde(default)]
    pub bounded_cpu_inference_supported: bool,
    #[serde(default)]
    pub bounded_cpu_inference_reason: Option<String>,
    /// GPU/MoE inference execution is available for this plan under the
    /// attached GpuExecutionPolicy contract.
    #[serde(default)]
    pub gpu_inference_supported: bool,
    #[serde(default)]
    pub gpu_inference_reason: Option<String>,
    /// Explicit target-scoped N3 experiment authorization active on this
    /// service; distinct from general inference capability.
    #[serde(default)]
    pub n3_experiment_authorization: Option<N3ExperimentAuthorization>,
    pub notes: Vec<String>,
}

impl ServiceCapabilities {
    pub fn for_plan(plan: &RuntimePlan) -> Self {
        Self::for_plan_with_policies(plan, None, None)
    }

    pub fn for_plan_with_bounded_policy(
        plan: &RuntimePlan,
        bounded_cpu_policy: Option<&BoundedCpuPolicy>,
    ) -> Self {
        Self::for_plan_with_policies(plan, bounded_cpu_policy, None)
    }

    pub fn for_plan_with_policies(
        plan: &RuntimePlan,
        bounded_cpu_policy: Option<&BoundedCpuPolicy>,
        gpu_execution_policy: Option<&GpuExecutionPolicy>,
    ) -> Self {
        let architecture = plan
            .architecture
            .as_ref()
            .and_then(|architecture| architecture.architecture.as_deref());
        let (general_supported, general_reason) = match architecture {
            Some(name) => match crate::support::ensure_forgecore_inference_supported(name) {
                Ok(()) => (true, None),
                Err(reason) => (false, Some(reason)),
            },
            None => (
                false,
                Some(
                    "plan architecture metadata is unavailable; inference execution eligibility is unestablished"
                        .to_string(),
                ),
            ),
        };
        let bounded_result =
            crate::bounded_cpu::validate_bounded_cpu_inference_plan(plan, bounded_cpu_policy);
        let bounded_cpu_inference_supported = bounded_result.is_ok();
        let bounded_cpu_inference_reason = bounded_result.err();
        let gpu_result = validate_gpu_execution_plan(plan, gpu_execution_policy);
        let gpu_inference_supported = gpu_result.is_ok();
        let gpu_inference_reason = gpu_result.err();
        let inference_execution_supported =
            general_supported || bounded_cpu_inference_supported || gpu_inference_supported;
        let inference_execution_reason = if inference_execution_supported {
            None
        } else {
            general_reason
        };
        let tokenizer_contract = architecture
            .and_then(crate::support::architecture_capability)
            .map(|capability| capability.tokenizer.to_string());
        Self {
            api_version: INFERENCE_SERVICE_API_VERSION,
            backend: plan.effective.backend.clone(),
            device: plan.effective.device_id.clone(),
            streaming: inference_execution_supported,
            cooperative_cancellation: inference_execution_supported,
            multiple_sessions: false,
            concurrent_generation: false,
            max_context_tokens: Some(plan.effective.context_tokens),
            execution_modes: {
                let registry = crate::DeviceRegistry::discover();
                if registry
                    .devices()
                    .iter()
                    .any(|device| !device.is_cpu() && device.selectable)
                {
                    vec!["cpu".to_string(), "gpu".to_string(), "hybrid".to_string()]
                } else {
                    vec!["cpu".to_string()]
                }
            },
            gpu_execution: crate::DeviceRegistry::discover()
                .devices()
                .iter()
                .any(|device| !device.is_cpu() && device.selectable),
            r12_native_artifact: if crate::DeviceRegistry::discover()
                .devices()
                .iter()
                .any(|device| !device.is_cpu() && device.selectable)
            {
                R12CapabilityState::RequiresProbe
            } else {
                R12CapabilityState::Unavailable
            },
            r12_cuda_dense_standalone: R12CapabilityState::RequiresProbe,
            r12_cuda_experts: R12CapabilityState::RequiresProbe,
            r12_cuda_paged_kv: R12CapabilityState::RequiresProbe,
            r12_support_reason: Some(
                "generic CUDA selection does not prove R12.2-R12.4 native procedures; use an explicit native probe or selected session"
                    .to_string(),
            ),
            cuda_paged_kv_requested: false,
            inference_execution_supported,
            inference_execution_reason,
            tokenizer_contract,
            bounded_cpu_inference_supported,
            bounded_cpu_inference_reason,
            gpu_inference_supported,
            gpu_inference_reason,
            n3_experiment_authorization: None,
            notes: {
                let mut notes = Vec::new();
                if inference_execution_supported {
                    notes.push(
                        "One session at a time; cancellation is checked between token decodes."
                            .to_string(),
                    );
                    if bounded_cpu_inference_supported && !general_supported {
                        notes.push(
                            "Inference execution is available only through the attached bounded CPU contract: CPU-only, mmap-no-prefetch, no repacking, single sequence, greedy requests and measured host-memory admission; general/GPU execution remains unavailable."
                                .to_string(),
                        );
                    }
                    if gpu_inference_supported && !general_supported {
                        notes.push(
                            "Inference execution is available through the attached GPU/MoE contract: partial CUDA layer offload, actual-device-memory admission, explicit expert residency strategy (host-resident native MoE cache or callback-scoped external device residency with provider async H2D transfers), single sequence; full-GPU/general execution remains unavailable."
                                .to_string(),
                        );
                    }
                } else {
                    notes.push(
                        "Inference/decode/generation entry points are unavailable for this architecture; model load, context construction, tokenizer and lifecycle stages remain available at their own scope."
                            .to_string(),
                    );
                }
                notes.push("No ownership or eviction authorization is exposed.".to_string());
                notes.push(
                    "max_context_tokens is the planned request; the native context rounds n_ctx up (GGML_PAD in llama-context.cpp) and status reports the effective value."
                        .to_string(),
                );
                notes
            },
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StagedLayerStatus {
    pub layer: u32,
    pub tensor_count: u32,
    pub device_bytes: u64,
    pub graph_substitutions: u64,
    pub promoted_from_standby: bool,
}

/// Native staged-residency lifecycle snapshot. Counters are native facts, not
/// RAMforge policy estimates. `reuse_count` stays zero while capacity reuse is
/// unsupported.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StagingLifecycleStatus {
    pub graph_phase: String,
    pub graph_invalidated: bool,
    pub resident_layers: Vec<u32>,
    pub resident_bytes: u64,
    pub pending_layers: u32,
    #[serde(default)]
    pub pending_layer_ids: Vec<u32>,
    pub pending_bytes: u64,
    pub pool_bytes: u64,
    pub pool_limit_bytes: u64,
    pub pool_buffers: u64,
    pub commit_count: u64,
    pub standby_bytes: u64,
    pub standby_limit_bytes: u64,
    pub standby_layers: u64,
    #[serde(default)]
    pub standby_layer_ids: Vec<u32>,
    pub standby_hits: u64,
    pub allocation_count: u64,
    pub release_count: u64,
    pub reuse_count: u64,
    pub staging_failures: u64,
    pub graph_invalidation_count: u64,
    pub graph_rebuild_count: u64,
    pub scheduler_reset_count: u64,
    pub graph_build_ns: u64,
    pub last_graph_build_ns: u64,
    pub invalidation_failures: u64,
    pub quiescence_wait_ns: u64,
    pub last_quiescence_wait_ns: u64,
    pub eviction_supported: bool,
    pub allocation_reuse_supported: bool,
    pub transfer_compute_overlap_supported: bool,
}

/// Result of committing a prepared pipeline replacement.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PipelineCommitReport {
    pub layers: Vec<u32>,
    pub transfer_bytes: u64,
    pub transfer_duration_ns: u64,
    pub transfer_wait_ns: u64,
    pub submit_ns: u64,
    pub invalidation_ns: u64,
    pub commit_ns: u64,
    pub transfer_in_flight_at_commit: bool,
    pub host_staging: HostStagingReport,
    pub host_read_wait_ns: Option<u64>,
    pub partial: bool,
    pub preserved_layers: Vec<u32>,
    pub new_layers: Vec<u32>,
    pub removed_layers: Vec<u32>,
    pub preserved_bytes: u64,
    pub new_bytes: u64,
    pub removed_bytes: u64,
    pub promoted_layers: Vec<u32>,
    pub promoted_bytes: u64,
}

struct PendingPipeline {
    plan: StagingPlan,
    layers: Vec<u32>,
    host: Option<crate::staging::StagingBuffer>,
    submit_ns: u64,
    host_staging: HostStagingReport,
    read_job: Option<crate::host_staging::HostReadJob>,
    device_ptrs: Vec<u64>,
    sizes: Vec<u64>,
    partial: bool,
    preserved_layers: Vec<u32>,
    new_layers: Vec<u32>,
    remove_layers: Vec<u32>,
    preserved_bytes: u64,
    new_bytes: u64,
    removed_bytes: u64,
    promoted_layers: Vec<u32>,
    promoted_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefetchStatus {
    pub prepared: u64,
    pub committed: u64,
    pub aborted: u64,
    pub bytes_prefetched: u64,
    pub bytes_committed: u64,
    pub bytes_wasted: u64,
    pub bytes_preserved: u64,
    pub bytes_from_standby: u64,
    pub hit_rate_permille: Option<u32>,
}

/// Structured observation of the service-level unload boundary. It separates
/// native mapping removal and service ownership clearing from process-level
/// allocator/heap retention; RSS/PSS are diagnostics, not release guarantees.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ServiceUnloadReport {
    pub schema_version: u32,
    pub previous_state: ServiceState,
    pub model_instance_id: Option<u64>,
    pub context_id: Option<u64>,
    pub model_lifetime: Option<ServiceModelLifetime>,
    pub context_lifetime: Option<ServiceContextLifetime>,
    pub mapping_paths: Vec<String>,
    pub mapping_before: Option<crate::page_residency::MappingResidency>,
    pub mapping_after: Option<crate::page_residency::MappingResidency>,
    pub process_rss_before_bytes: Option<u64>,
    pub process_rss_after_bytes: Option<u64>,
    pub process_pss_before_bytes: Option<u64>,
    pub process_pss_after_bytes: Option<u64>,
    pub process_anonymous_before_bytes: Option<u64>,
    pub process_anonymous_after_bytes: Option<u64>,
    pub model_present_after: bool,
    pub session_present_after: bool,
    pub tokenizer_present_after: bool,
    pub state_after: ServiceState,
    pub errors: Vec<String>,
    pub notes: Vec<String>,
    #[serde(default)]
    pub gpu_execution_residency_before_unload: Option<GpuExecutionResidencyReport>,
    #[serde(default)]
    pub provider_safety_before_unload: Option<ProviderSafetyObservation>,
    #[serde(default)]
    pub provider_safety_after_unload: Option<ProviderSafetyObservation>,
    #[serde(default)]
    pub cuda_dynamic_expert_residual_state: Option<CudaDynamicExpertResidualState>,
    #[serde(default)]
    pub hybrid_pipeline: Option<HybridPipelineCoordinatorSnapshot>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServiceModelLifetime {
    pub instance_id: u64,
    pub active_contexts: u64,
    pub inflight_contexts: u64,
    pub quiescent: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServiceContextLifetime {
    pub context_id: u64,
    pub execution_generation: u64,
    pub inflight: bool,
    pub synchronized: bool,
}

/// Current service-level bounded CPU execution contract and stage eligibility.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoundedCpuServiceContract {
    pub schema_version: u32,
    pub architecture: Option<String>,
    pub architecture_registered: bool,
    pub metadata_validation: bool,
    pub inference_execution_supported: bool,
    pub inference_execution_reason: Option<String>,
    pub capacity_stage: String,
    pub policy: Option<BoundedCpuPolicy>,
    pub execution_mode: String,
    pub backend: String,
    pub device_id: String,
    pub gpu_layers: u32,
    pub load_mode: String,
    pub weight_repacking: bool,
    pub context_tokens: u32,
    pub batch_tokens: u32,
    pub ubatch_tokens: u32,
    pub sequence_max: u32,
    pub threads: u32,
    pub threads_batch: u32,
    pub kv_type_k: String,
    pub kv_type_v: String,
    pub flash_attn: String,
    pub offload_kqv: bool,
    pub op_offload: bool,
    pub tokenizer_contract: Option<String>,
    pub tokenizer_available: bool,
    pub explicit_token_input_available: bool,
    pub text_prompt_input_requires_validated_inference: bool,
    pub cooperative_cancellation_available: bool,
    pub notes: Vec<String>,
}

/// Service-level GPU/MoE execution contract and stage eligibility.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GpuExecutionContract {
    pub schema_version: u32,
    pub architecture: Option<String>,
    pub architecture_registered: bool,
    pub metadata_validation: bool,
    pub inference_execution_supported: bool,
    pub inference_execution_reason: Option<String>,
    pub capacity_stage: String,
    pub policy: Option<GpuExecutionPolicy>,
    pub execution_mode: String,
    pub backend: String,
    pub device_id: String,
    pub gpu_layers: u32,
    pub load_mode: String,
    pub weight_repacking: bool,
    pub context_tokens: u32,
    pub batch_tokens: u32,
    pub ubatch_tokens: u32,
    pub sequence_max: u32,
    pub threads: u32,
    pub threads_batch: u32,
    pub kv_type_k: String,
    pub kv_type_v: String,
    pub flash_attn: String,
    pub offload_kqv: bool,
    pub op_offload: bool,
    pub tokenizer_contract: Option<String>,
    pub tokenizer_available: bool,
    pub explicit_token_input_available: bool,
    pub text_prompt_input_requires_validated_inference: bool,
    pub cooperative_cancellation_available: bool,
    pub admission: Option<GpuExecutionAdmissionDecision>,
    pub residency: Option<GpuExecutionResidencyReport>,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServiceStatus {
    pub api_version: u32,
    pub state: ServiceState,
    pub model_path: String,
    pub effective_context_tokens: Option<u32>,
    pub effective_batch_tokens: Option<u32>,
    pub effective_ubatch_tokens: Option<u32>,
    pub effective_threads: Option<u32>,
    pub effective_threads_batch: Option<u32>,
    pub effective_sequence_max: Option<u32>,
    /// Requested KV/flash values forwarded to the native context. Native KV
    /// dtype getters are unavailable at the pinned revision.
    pub requested_kv_type_k: Option<String>,
    pub requested_kv_type_v: Option<String>,
    pub requested_flash_attn: Option<String>,
    pub kv_types_native_readback: Option<bool>,
    pub architecture: Option<crate::model_architecture::ModelArchitecture>,
    pub execution_mode: crate::runtime_plan::ExecutionMode,
    pub device_id: String,
    pub requested_gpu_layers: Option<u32>,
    pub effective_gpu_layers: Option<u32>,
    pub gpu_transformer_layers: Option<u32>,
    pub cpu_transformer_layers: Option<u32>,
    pub output_device_type: Option<String>,
    /// Native per-layer device labels after load (lowercase).
    #[serde(default)]
    pub layer_devices: Vec<String>,
    #[serde(default)]
    pub multi_device_ids: Vec<String>,
    pub staged_layers: Vec<StagedLayerStatus>,
    pub draft_model: Option<String>,
    pub draft_tokens: Option<u32>,
    pub staging_plan: Option<StagingPlan>,
    pub staging_lifecycle: Option<StagingLifecycleStatus>,
    pub host_staging: HostStagingStatus,
    pub prefetch: PrefetchStatus,
    pub pipeline_pending: bool,
    #[serde(default)]
    pub cuda_paged_kv_requested: bool,
    #[serde(default)]
    pub cuda_paged_kv_attached: bool,
    #[serde(default)]
    pub cuda_paged_kv_device: Option<String>,
    #[serde(default)]
    pub cuda_paged_kv_budget: Option<crate::device_budget::DeviceBudgetSnapshot>,
    #[serde(default)]
    pub cuda_paged_kv_last_cleanup_complete: Option<bool>,
    #[serde(default)]
    pub cuda_paged_kv_pool_counts: Option<CudaPagedKvPoolCounts>,
    #[serde(default)]
    pub cuda_paged_kv_counters: Option<CudaPagedKvPoolCounters>,
    #[serde(default)]
    pub cuda_paged_kv_pending_release_bytes: u64,
    #[serde(default)]
    pub cuda_paged_kv_clean: Option<bool>,
    #[serde(default)]
    pub cuda_paged_kv_retirement: Option<CudaPagedKvRetirementSnapshot>,
    #[serde(default)]
    pub cuda_paged_kv_combined_budget: Option<HostDeviceBudgetSnapshot>,
    #[serde(default)]
    pub cuda_paged_kv_operational_state: Option<GpuOperationalState>,
    #[serde(default)]
    pub cuda_paged_kv_operational_generation: Option<u64>,
    #[serde(default)]
    pub cuda_paged_kv_operational: Option<GpuOperationalSnapshot>,
    #[serde(default)]
    pub cuda_paged_kv_capability: Option<GpuCapabilityAssessment>,
    #[serde(default)]
    pub cuda_paged_kv_admission_requests_total: u64,
    #[serde(default)]
    pub cuda_paged_kv_admission_accepted_total: u64,
    #[serde(default)]
    pub cuda_paged_kv_admission_rejected_total: u64,
    #[serde(default)]
    pub cuda_paged_kv_admission_boundary_rejections_total: u64,
    #[serde(default)]
    pub cuda_paged_kv_last_admission_rejection: Option<crate::gpu_admission::GpuAdmissionRejection>,
    #[serde(default)]
    pub cuda_paged_kv_operational_fault: Option<GpuOperationalFault>,
    #[serde(default)]
    pub cuda_paged_kv_last_operational_error: Option<String>,
    pub model_instance_id: Option<u64>,
    pub context_id: Option<u64>,
    pub rss_bytes: Option<u64>,
    #[serde(default)]
    pub n3_experiment_authorization: Option<N3ExperimentAuthorization>,
    /// Provider-owned safety/quarantine observation (context/model/process).
    /// Read-only provider facts; never inferred from plan configuration.
    #[serde(default)]
    pub provider_safety: ProviderSafetyObservation,
    #[serde(default)]
    pub hybrid_pipeline: HybridPipelineReport,
    pub errors: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CudaPagedKvSequenceReply {
    pub schema_version: u32,
    pub sequence: u32,
    pub committed_tokens: u32,
    pub capacity_tokens: u32,
    pub block_ids: Vec<u64>,
    #[serde(default)]
    pub shared_block_count: u32,
    #[serde(default)]
    pub private_block_count: u32,
    pub last_logits: Vec<f32>,
    pub argmax: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CudaPagedKvDiagnosticsSnapshot {
    pub schema_version: u32,
    pub service_state: ServiceState,
    pub paged_kv: Option<CudaPagedKvSnapshot>,
    pub combined_budget: Option<HostDeviceBudgetSnapshot>,
    pub runtime: Option<R12GpuRuntimeReport>,
    pub last_cleanup: Option<CudaPagedKvCleanupReport>,
    pub cow_capability: Option<CudaPagedKvCowCapability>,
    #[serde(default)]
    pub operational: Option<GpuOperationalSnapshot>,
    #[serde(default)]
    pub capability: Option<GpuCapabilityAssessment>,
    #[serde(default)]
    pub admission: Option<GpuAdmissionSnapshot>,
    #[serde(default)]
    pub last_cleanup_failure: Option<GpuOperationalFault>,
    #[serde(default)]
    pub last_recovery_outcome: Option<GpuRecoveryOutcome>,
    #[serde(default)]
    pub pending_release_report: Option<CudaPagedKvPendingReleaseReport>,
    #[serde(default)]
    pub shared_block_resources: Option<Vec<CudaPagedKvBlockObservationSnapshot>>,
    #[serde(default)]
    pub retirement: Option<CudaPagedKvRetirementSnapshot>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaPagedKvRecoveryReport {
    pub schema_version: u32,
    pub outcome: GpuRecoveryOutcome,
    pub cleanup_report: Option<CudaPagedKvCleanupReport>,
}

/// Optional request-level sampling reproducibility and explicit stop-token
/// controls for the single-request legacy service paths.
///
/// The default value is backwards-compatible: no explicit stop tokens and
/// thread-local RNG sampling (non-deterministic for `temperature > 0`). When
/// `seed` is set, non-greedy sampling uses a dedicated `StdRng` initialized
/// from that seed for the request; greedy sampling remains deterministic
/// argmax. Stop tokens are honored after EOS and are not emitted.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct GenerationControls {
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub stop_tokens: Vec<u32>,
}

fn validate_generation_controls(controls: &GenerationControls) -> Result<(), ServiceError> {
    if controls.stop_tokens.len() > 64 {
        return Err(ServiceError::Configuration(
            "at most 64 stop_tokens are supported".to_string(),
        ));
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GenerationOptions {
    pub prompt: String,
    pub max_tokens: u32,
    pub temperature: f32,
    pub top_k: Option<usize>,
    pub top_p: Option<f32>,
}

impl Default for GenerationOptions {
    fn default() -> Self {
        Self {
            prompt: String::new(),
            max_tokens: 32,
            temperature: 0.0,
            top_k: None,
            top_p: None,
        }
    }
}

/// Explicit token-ID generation options for runtimes that must not depend on
/// text tokenization (for example a model whose native tokenizer pre-type is
/// not yet validated). Token IDs are validated against the loaded model
/// vocabulary before decode; no tokenizer-parity claim is made.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TokenGenerationOptions {
    pub prompt_tokens: Vec<u32>,
    pub max_tokens: u32,
    pub temperature: f32,
    pub top_k: Option<usize>,
    pub top_p: Option<f32>,
}

impl Default for TokenGenerationOptions {
    fn default() -> Self {
        Self {
            prompt_tokens: Vec::new(),
            max_tokens: 32,
            temperature: 0.0,
            top_k: None,
            top_p: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TokenPhase {
    Prompt,
    Decode,
}

/// Incremental I/O and fault cost for one native decode call.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenIo {
    pub phase: TokenPhase,
    pub token_index: u32,
    pub elapsed_ns: u64,
    pub storage_read_bytes: Option<u64>,
    pub rchar_bytes: Option<u64>,
    pub read_syscalls: Option<u64>,
    pub major_faults: Option<u64>,
    pub minor_faults: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GenerationStats {
    pub prompt_tokens: u64,
    /// Prompt tokens served from the retained KV prefix instead of being
    /// prefilled again. Zero when prefix reuse is disabled or unavailable.
    #[serde(default)]
    pub prompt_reused_tokens: u64,
    pub generated_tokens: u64,
    pub prompt_processing_ns: u64,
    pub time_to_first_token_ns: Option<u64>,
    pub decode_ns: Option<u64>,
    pub total_generation_ns: u64,
    pub prompt_tokens_per_second: f64,
    pub decode_tokens_per_second: Option<f64>,
    pub generation_tokens_per_second: f64,
    pub stop_reason: String,
    /// Requested explicit sampling seed, when the caller supplied one.
    #[serde(default)]
    pub sampling_seed: Option<u64>,
    pub rss_before_bytes: Option<u64>,
    pub rss_after_bytes: Option<u64>,
    /// Storage bytes actually fetched during prompt processing and decode.
    /// This excludes page-cache hits; `rchar_bytes` includes them.
    pub storage_read_bytes: Option<u64>,
    pub rchar_bytes: Option<u64>,
    pub read_syscalls: Option<u64>,
    pub major_faults: Option<u64>,
    pub minor_faults: Option<u64>,
    pub pss_bytes: Option<u64>,
    pub pss_file_bytes: Option<u64>,
    pub pss_anon_bytes: Option<u64>,
    pub anonymous_bytes: Option<u64>,
    pub swap_bytes: Option<u64>,
    pub token_io: Vec<TokenIo>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SequenceProbeOutput {
    pub sequence: u32,
    pub prompt_index: usize,
    pub prompt_digest: String,
    pub prompt_tokens: u64,
    pub first_token_id: u32,
    pub logits_checksum_bps: i64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SequenceProbeReport {
    pub schema_version: u32,
    pub batched: bool,
    pub requested_sequences: u32,
    pub effective_sequence_max: u32,
    pub total_prompt_tokens: u64,
    pub effective_batch_tokens: u32,
    pub outputs: Vec<SequenceProbeOutput>,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SequenceGenerationOutput {
    pub sequence: u32,
    pub prompt_index: usize,
    pub prompt_digest: String,
    pub prompt_tokens: u64,
    pub tokens: Vec<u32>,
    pub text: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SequenceGenerationReport {
    pub schema_version: u32,
    pub batched: bool,
    pub max_tokens: u32,
    pub requested_sequences: u32,
    pub effective_sequence_max: u32,
    pub effective_batch_tokens: u32,
    pub prefill_ns: u64,
    pub generation_ns: u64,
    pub outputs: Vec<SequenceGenerationOutput>,
    pub notes: Vec<String>,
}

fn default_generation_weight() -> u32 {
    4
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContinuousGenerationRequest {
    pub prompt: String,
    pub max_tokens: u32,
    pub temperature: f32,
    pub top_k: Option<u32>,
    pub top_p: Option<f32>,
    pub seed: u64,
    pub stop_tokens: Vec<u32>,
    pub priority: u8,
    #[serde(default = "default_generation_weight")]
    pub weight: u32,
    pub deadline_ms: Option<u64>,
    pub arrival_iteration: Option<u64>,
    pub arrival_after_ms: Option<u64>,
    pub cancel_iteration: Option<u64>,
    pub estimated_host_bytes: u64,
    pub estimated_vram_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContinuousGenerationInput {
    pub session_id: String,
    pub workload_id: String,
    pub plan_id: String,
    pub gep: crate::runtime_intel::continuous::ContinuousGepGate,
    pub requests: Vec<ContinuousGenerationRequest>,
    pub config: ContinuousConfig,
    pub policy: AutonomyPolicy,
    pub confirmed: bool,
    pub host_budget_bytes: u64,
    pub vram_budget_bytes: u64,
    pub headroom_bytes: u64,
    pub vram_domain: MemoryDomain,
    #[serde(default)]
    pub configuration_version: u64,
    #[serde(default)]
    pub drain_at_iteration: Option<u64>,
    /// Optional wall-clock target; enables controlled request replenishment
    /// and graceful draining for duration-based soak sessions.
    #[serde(default)]
    pub target_duration_ms: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BatchedGenerationRequest {
    pub prompt: String,
    pub max_tokens: u32,
    pub temperature: f32,
    pub top_k: Option<u32>,
    pub top_p: Option<f32>,
    /// Independent seed for this request's sampling stream.
    pub seed: u64,
    /// Additional stop token ids. The EOS token is always honored.
    pub stop_tokens: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BatchedGenerationOutput {
    pub request_index: usize,
    pub prompt_tokens: u64,
    pub tokens: Vec<u32>,
    pub text: Option<String>,
    pub stop_reason: String,
    pub context_limited: bool,
    pub first_token_ns: Option<u64>,
    pub completion_ns: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BatchedGenerationReport {
    pub schema_version: u32,
    pub batched_prefill: bool,
    pub effective_sequence_max: u32,
    pub effective_batch_tokens: u32,
    pub context_length_per_sequence: u32,
    pub prefill_ns: u64,
    pub decode_ns: u64,
    pub outputs: Vec<BatchedGenerationOutput>,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GenerationReport {
    pub text: String,
    pub token_ids: Vec<u32>,
    pub stats: GenerationStats,
    pub effective_context_tokens: u32,
    pub effective_batch_tokens: u32,
    pub effective_ubatch_tokens: u32,
    pub effective_threads: u32,
    pub effective_sequence_max: u32,
    /// Present only for greedy speculative generation.
    pub speculative: Option<crate::SpeculativeStats>,
    /// Explicit N3 experiment authorization scope active for this run, when any.
    #[serde(default)]
    pub n3_experiment_authorization: Option<N3ExperimentAuthorization>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ServiceError {
    InvalidState {
        expected: String,
        actual: ServiceState,
    },
    Configuration(String),
    Model(String),
    Tokenizer(String),
    Context(String),
    Execution(String),
    UnsupportedExecution(String),
    Replacement {
        message: String,
        rolled_back: bool,
    },
    Cancelled,
    Sink(String),
    Operational(GpuOperationalError),
    AdmissionRejected(GpuAdmissionDecision),
    BoundedCpuAdmissionRejected(Box<BoundedCpuAdmissionDecision>),
    GpuExecutionAdmissionRejected(Box<GpuExecutionAdmissionDecision>),
}

impl std::fmt::Display for ServiceError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidState { expected, actual } => {
                write!(
                    formatter,
                    "invalid service state: expected {expected}, got {actual:?}"
                )
            }
            Self::Configuration(message) => write!(formatter, "configuration: {message}"),
            Self::Model(message) => write!(formatter, "model: {message}"),
            Self::Tokenizer(message) => write!(formatter, "tokenizer: {message}"),
            Self::Context(message) => write!(formatter, "context: {message}"),
            Self::Execution(message) => write!(formatter, "execution: {message}"),
            Self::UnsupportedExecution(message) => {
                write!(formatter, "unsupported execution: {message}")
            }
            Self::Replacement {
                message,
                rolled_back,
            } => {
                if *rolled_back {
                    write!(formatter, "replacement failed and rolled back: {message}")
                } else {
                    write!(
                        formatter,
                        "replacement failed and rollback failed: {message}"
                    )
                }
            }
            Self::Cancelled => formatter.write_str("generation cancelled"),
            Self::Sink(message) => write!(formatter, "stream sink: {message}"),
            Self::Operational(error) => write!(formatter, "GPU operational error: {error}"),
            Self::AdmissionRejected(decision) => {
                write!(formatter, "GPU paged-KV admission rejected: {decision}")
            }
            Self::BoundedCpuAdmissionRejected(decision) => {
                match decision.as_ref().rejection.as_ref() {
                    Some(rejection) => write!(
                        formatter,
                        "bounded CPU admission rejected ({}): {}",
                        rejection.code.label(),
                        rejection.detail
                    ),
                    None => formatter.write_str("bounded CPU admission rejected"),
                }
            }
            Self::GpuExecutionAdmissionRejected(decision) => {
                match decision.as_ref().rejection.as_ref() {
                    Some(rejection) => write!(
                        formatter,
                        "GPU execution admission rejected ({:?}): {}",
                        rejection.code, rejection.detail
                    ),
                    None => formatter.write_str("GPU execution admission rejected"),
                }
            }
        }
    }
}

impl std::error::Error for ServiceError {}

/// Sum observed buffer usage by placement class. GPU device-local buffers are
/// separated from CUDA host-pinned compute buffers and CPU/host buffers.
#[derive(Debug, Clone, Copy, Default)]
struct ObservedGpuBuffers {
    model: u64,
    context: u64,
    compute: u64,
    host_compute: u64,
    host_context: u64,
}

fn observe_gpu_buffer_usage(buffers: &[forge_core::BufferMemory]) -> ObservedGpuBuffers {
    let mut observed = ObservedGpuBuffers::default();
    for buffer in buffers {
        let buffer_type = buffer.buffer_type.to_ascii_lowercase();
        let device = buffer.device_name.to_ascii_lowercase();
        let is_cuda = buffer_type.contains("cuda") || device.contains("cuda");
        if !is_cuda {
            continue;
        }
        if buffer_type.contains("host") {
            // CUDA host/pinned buffers are host memory, not device-local:
            // count both compute workspace and any context-owned pinned
            // allocations (for example native MoE reader staging).
            observed.host_compute = observed.host_compute.saturating_add(buffer.compute_bytes);
            observed.host_context = observed.host_context.saturating_add(buffer.context_bytes);
            continue;
        }
        observed.model = observed.model.saturating_add(buffer.model_bytes);
        observed.context = observed.context.saturating_add(buffer.context_bytes);
        observed.compute = observed.compute.saturating_add(buffer.compute_bytes);
    }
    observed
}

fn cuda_paged_kv_service_error(error: CudaPagedKvError) -> ServiceError {
    match error {
        CudaPagedKvError::InvalidConfiguration(_) => {
            ServiceError::Configuration(format!("CUDA paged KV: {error}"))
        }
        CudaPagedKvError::Unsupported(_)
        | CudaPagedKvError::DeviceUnavailable(_)
        | CudaPagedKvError::UnsupportedCow(_) => {
            ServiceError::UnsupportedExecution(format!("CUDA paged KV: {error}"))
        }
        CudaPagedKvError::InvalidLayout(_)
        | CudaPagedKvError::InvalidSequence(_)
        | CudaPagedKvError::StaleGeneration(_)
        | CudaPagedKvError::BlockNotFound(_)
        | CudaPagedKvError::BlockInUse(_)
        | CudaPagedKvError::Busy(_)
        | CudaPagedKvError::OutOfMemory(_)
        | CudaPagedKvError::Budget(_)
        | CudaPagedKvError::PendingReleaseTimeout(_)
        | CudaPagedKvError::CopyFailed(_)
        | CudaPagedKvError::CopyPendingRetirement(_)
        | CudaPagedKvError::CleanupIncomplete(_)
        | CudaPagedKvError::Native(_)
        | CudaPagedKvError::Shutdown
        | CudaPagedKvError::Internal(_)
        | CudaPagedKvError::FailedRolledBack(_)
        | CudaPagedKvError::FailedRetained(_) => {
            ServiceError::Execution(format!("CUDA paged KV: {error}"))
        }
    }
}

/// Translate a paged-KV manager error while preserving forgeCORE operation
/// safety outcomes. `FailedRolledBack` (proven byte restoration, clean leases)
/// is operation-local and leaves the operational state reusable;
/// `FailedRetained` or any provider context/model/process safety observation
/// requiring recovery escalates fail-closed to `Failed` and blocks further
/// paged-KV work until cleanup/restart rather than treating resources as free.
fn map_cuda_paged_kv_operation_error(
    operational: &mut GpuOperationalTracker,
    service_state: &mut ServiceState,
    operation: &str,
    error: CudaPagedKvError,
    safety: &ProviderSafetyObservation,
) -> ServiceError {
    let provider_retained = matches!(&error, CudaPagedKvError::FailedRetained(_));
    let mapped = cuda_paged_kv_service_error(error);
    let requires_recovery =
        provider_retained || safety.requires_recovery() || safety.requires_process_restart();
    if requires_recovery {
        let detail = format!(
            "provider safety requires context recovery/process restart: {}",
            safety.summary()
        );
        let escalation = format!("{mapped}; {detail}");
        let _ = operational.mark_failed("provider_safety_retained", escalation.clone());
        *service_state = ServiceState::Failed;
        append_error_context(mapped, detail)
    } else {
        operational.record_operation_error(operation, &mapped.to_string());
        mapped
    }
}

fn budget_coordination_service_error(error: BudgetCoordinationError) -> ServiceError {
    ServiceError::Execution(format!("CUDA paged KV budget coordination: {error}"))
}

fn cuda_paged_kv_reply(
    manager: &CudaPagedKvManager,
    sequence: u32,
    logits: &[f32],
) -> Result<CudaPagedKvSequenceReply, ServiceError> {
    let snapshot = manager.sequence_snapshot(sequence).ok_or_else(|| {
        ServiceError::Execution(format!(
            "CUDA paged KV sequence {sequence} disappeared after decode"
        ))
    })?;
    Ok(CudaPagedKvSequenceReply {
        schema_version: 1,
        sequence,
        committed_tokens: snapshot.managed_committed_tokens,
        capacity_tokens: snapshot.capacity_tokens,
        block_ids: snapshot.managed_block_ids,
        shared_block_count: snapshot.shared_block_count,
        private_block_count: snapshot.private_block_count,
        last_logits: logits.to_vec(),
        argmax: argmax(logits),
    })
}

fn build_gpu_admission_context(
    operational: &GpuOperationalTracker,
    assessment: Option<&GpuCapabilityAssessment>,
    config: Option<&CudaPagedKvConfig>,
    session: &ForgeCoreSession,
    attachment: &CudaPagedKvAttachment,
    snapshot: &CudaPagedKvSnapshot,
) -> GpuAdmissionContext {
    let runtime_device = attachment.runtime.device_snapshot();
    let runtime_initialized = assessment.is_some_and(|value| value.readiness.runtime_initialized);
    let execution_usable = assessment.is_some_and(|value| value.readiness.execution_usable);
    let native_paged_kv_capability = assessment
        .map(|value| value.native_paged_kv_capability)
        .unwrap_or(R12CapabilityState::RequiresProbe);
    let native_paged_kv_reason = assessment.and_then(|value| value.native_paged_kv_reason.clone());
    let operational_reason = operational
        .last_fault()
        .map(|fault| format!("{}: {}", fault.code, fault.message))
        .or_else(|| operational.last_operation_error().map(str::to_string))
        .or_else(|| {
            (operational.state() != GpuOperationalState::Ready)
                .then(|| format!("operational state is {}", operational.state().label()))
        });
    let blocks_by_id = snapshot
        .blocks
        .iter()
        .map(|block| (block.block_id, block))
        .collect::<HashMap<_, _>>();
    let active_sequences = snapshot
        .sequences
        .iter()
        .map(|sequence| {
            let mut cow_blocks = sequence
                .logical_mapping
                .iter()
                .filter_map(|binding| {
                    let block = blocks_by_id.get(&binding.block_id)?;
                    let shared = block.owners.len() > 1;
                    let natively_immutable = block
                        .native_observation
                        .as_ref()
                        .is_some_and(|observation| observation.observation.immutable);
                    (shared || natively_immutable).then_some(GpuAdmissionCowBlock {
                        logical_index: binding.logical_index,
                        block_id: binding.block_id,
                    })
                })
                .collect::<Vec<_>>();
            cow_blocks.sort_by_key(|block| (block.logical_index, block.block_id));
            cow_blocks.dedup();
            GpuAdmissionSequenceState {
                sequence: sequence.sequence,
                capacity_tokens: sequence.capacity_tokens,
                committed_tokens: sequence.managed_committed_tokens,
                blocks: u32::try_from(sequence.managed_block_ids.len()).unwrap_or(u32::MAX),
                cow_blocks,
            }
        })
        .collect::<Vec<_>>();
    let next_free_sequence_slot = attachment.manager.allocate_sequence_slot(session).ok();
    let managed_state_consistent = snapshot.consistency.as_ref().is_none_or(|check| check.ok);
    GpuAdmissionContext {
        operational_state: operational.state(),
        operational_generation: operational.lifecycle_generation(),
        operational_reason,
        runtime_initialized,
        execution_usable,
        native_paged_kv_capability,
        native_paged_kv_reason,
        runtime_device: Some(runtime_device.clone()),
        configured_device_selector: config.and_then(|value| value.device_selector.clone()),
        manager_device_matches_runtime: attachment.manager.device_id()
            == attachment.runtime.device_id(),
        managed_state_consistent,
        block_tokens: snapshot.layout.block_tokens,
        block_bytes: snapshot.layout.total_block_bytes,
        context_per_sequence: session.context_length_per_sequence(),
        sequence_max: session.effective_sequence_max(),
        active_sequences,
        next_free_sequence_slot,
        reusable_free_blocks: snapshot.pool_counts.reusable_blocks,
        free_blocks: snapshot.pool_counts.free_blocks,
        blocked_free_blocks: snapshot.pool_counts.blocked_free_blocks,
        pending_release_blocks: snapshot.pool_counts.pending_release_blocks,
        budget: snapshot.budget.clone(),
        eviction_policy: attachment.manager.eviction_policy(),
    }
}

fn evaluate_gpu_admission_live(
    operational: &GpuOperationalTracker,
    assessment: Option<&GpuCapabilityAssessment>,
    config: Option<&CudaPagedKvConfig>,
    session: &ForgeCoreSession,
    attachment: &CudaPagedKvAttachment,
    request: &GpuPagedKvAdmissionRequest,
) -> GpuAdmissionDecision {
    let provider_safety = session.provider_safety_observation();
    if provider_safety.requires_recovery() || provider_safety.requires_process_restart() {
        return reject_admission_without_runtime(
            operational.state(),
            operational.lifecycle_generation(),
            format!(
                "provider safety requires context recovery/process restart: {}",
                provider_safety.summary()
            ),
            request,
        );
    }
    match attachment.manager.snapshot(Some(session)) {
        Ok(snapshot) => {
            let context = build_gpu_admission_context(
                operational,
                assessment,
                config,
                session,
                attachment,
                &snapshot,
            );
            evaluate_gpu_paged_kv_admission(&context, request)
        }
        Err(error) => reject_admission_without_runtime(
            operational.state(),
            operational.lifecycle_generation(),
            format!("unable to observe live paged-KV pool/budget/consistency state for admission: {error}"),
            request,
        ),
    }
}

fn admission_without_live_state(
    operational: &GpuOperationalTracker,
    reason: String,
    request: &GpuPagedKvAdmissionRequest,
) -> GpuAdmissionDecision {
    let state = operational.state();
    let effective_reason = if state == GpuOperationalState::Ready {
        format!(
            "{reason}; live attachment/session unavailable ({})",
            operational
                .last_operation_error()
                .unwrap_or("no further operational detail")
        )
    } else {
        operational
            .last_fault()
            .map(|fault| format!("{}: {}", fault.code, fault.message))
            .or_else(|| operational.last_operation_error().map(str::to_string))
            .unwrap_or(reason)
    };
    reject_admission_without_runtime(
        state,
        operational.lifecycle_generation(),
        effective_reason,
        request,
    )
}

fn escalate_operation_failure(
    operational: &mut GpuOperationalTracker,
    operation: &str,
    original: String,
    code: &str,
    escalation: String,
) -> ServiceError {
    let _ = operational.mark_degraded(code, escalation.clone());
    let state = operational.state();
    ServiceError::Operational(GpuOperationalError::OperationEscalated {
        operation: operation.to_string(),
        state,
        original,
        escalation,
    })
}

fn isolate_sequence_failure(
    operational: &mut GpuOperationalTracker,
    manager: &mut CudaPagedKvManager,
    session: &mut ForgeCoreSession,
    sequence: u32,
    operation: &str,
    original_message: String,
) -> ServiceError {
    let original = original_message.clone();
    let safety = session.provider_safety_observation();
    if safety.requires_recovery() || safety.requires_process_restart() {
        let detail = format!(
            "{original_message}; provider safety requires context recovery/process restart: {}; retained sequence {sequence} and skipped isolation cleanup",
            safety.summary()
        );
        let _ = operational.mark_failed("provider_safety_retained", detail.clone());
        return ServiceError::Execution(detail);
    }
    match manager.cancel_sequence(session, sequence) {
        Ok(report) if report.errors.is_empty() => match manager.verify_consistency(session) {
            Ok(check) if check.ok => {
                let detail = format!(
                    "{original_message}; isolated sequence {sequence}: cancelled, blocks_released={}, pending_releases={}, managed/native consistency=ok; sibling sequences preserved",
                    report.blocks_released, report.pending_releases
                );
                operational.record_operation_error(operation, &detail);
                ServiceError::Execution(detail)
            }
            Ok(check) => escalate_operation_failure(
                operational,
                operation,
                original,
                "sequence_isolation_inconsistent",
                format!(
                    "sequence {sequence} cancelled but managed/native consistency check failed: {:?}",
                    check.issues
                ),
            ),
            Err(error) => escalate_operation_failure(
                operational,
                operation,
                original,
                "sequence_isolation_inconsistent",
                format!(
                    "sequence {sequence} cancelled but consistency verification query failed: {error}"
                ),
            ),
        },
        Ok(report) => {
            let escalation = format!(
                "sequence {sequence} cancellation completed with errors: {:?}; pending_releases={}",
                report.errors, report.pending_releases
            );
            escalate_operation_failure(
                operational,
                operation,
                original,
                "sequence_cancel_failed",
                escalation,
            )
        }
        Err(error) => {
            let escalation = format!(
                "sequence {sequence} cancellation failed after {operation} error: {error}"
            );
            escalate_operation_failure(
                operational,
                operation,
                original,
                "sequence_cancel_failed",
                escalation,
            )
        }
    }
}

fn cleanup_pool_after_generate_error(
    operational: &mut GpuOperationalTracker,
    session: &mut ForgeCoreSession,
    attachment: &mut CudaPagedKvAttachment,
    operation: &str,
    original: ServiceError,
) -> (ServiceError, Option<CudaPagedKvCleanupReport>) {
    let safety = session.provider_safety_observation();
    if safety.requires_recovery() || safety.requires_process_restart() {
        let detail = format!(
            "provider safety requires context recovery/process restart: {}",
            safety.summary()
        );
        let _ = operational.mark_failed(
            "provider_safety_retained",
            format!("{original}; {detail}"),
        );
        return (append_error_context(original, detail), None);
    }
    match attachment.manager.cleanup(session) {
        Ok(report) if report.complete => {
            operational.record_operation_error(operation, &original.to_string());
            (original, Some(report))
        }
        Ok(report) => {
            let escalation = format!(
                "sequence/pool cleanup incomplete after {operation}: blocks_remaining={}, sequences_remaining={}, budget_used={}, errors={:?}",
                report.blocks_remaining,
                report.sequences_remaining,
                report.budget_after.used_bytes,
                report.errors
            );
            let error = escalate_operation_failure(
                operational,
                operation,
                original.to_string(),
                "generate_cleanup_incomplete",
                escalation,
            );
            (error, Some(report))
        }
        Err(cleanup_error) => {
            let escalation =
                format!("sequence/pool cleanup failed after {operation}: {cleanup_error}");
            let error = escalate_operation_failure(
                operational,
                operation,
                original.to_string(),
                "generate_cleanup_failed",
                escalation,
            );
            (error, None)
        }
    }
}

fn cleanup_cuda_paged_kv_probe_error(
    session: &mut ForgeCoreSession,
    attachment: &mut CudaPagedKvAttachment,
) -> String {
    match attachment.manager.cleanup(session) {
        Ok(report) => format!(
            "cleanup complete={} blocks_remaining={} sequences_remaining={} errors={:?}",
            report.complete, report.blocks_remaining, report.sequences_remaining, report.errors
        ),
        Err(error) => format!("cleanup failed: {error}"),
    }
}

pub struct InferenceService {
    plan: RuntimePlan,
    state: ServiceState,
    model: Option<ForgeCoreModel>,
    session: Option<ForgeCoreSession>,
    tokenizer: Option<Tokenizer>,
    provider_tokenizer_info: Option<crate::forgecore::ForgeCoreTokenizerInfo>,
    last_unload_report: Option<ServiceUnloadReport>,
    n3_experiment_authorization: Option<N3ExperimentAuthorization>,
    n3_decode_observations: Vec<N3DecodeObservation>,
    errors: Vec<String>,
    staged_layers: Vec<u32>,
    staging_request: StagingRequest,
    staging_plan: Option<StagingPlan>,
    staging_engine: Option<Engine>,
    staging_status: Vec<StagedLayerStatus>,
    staging_pool_limit_bytes: u64,
    staging_standby_limit_bytes: u64,
    selection_policy: crate::staging_plan::SelectionPolicy,
    host_staging_mode: HostStagingMode,
    read_batching: ReadBatching,
    host_read_async: bool,
    partial_residency: bool,
    storage_concurrency: usize,
    storage_max_outstanding_bytes: u64,
    pinned_pool: PinnedPool,
    last_host_staging: Option<HostStagingReport>,
    prefetch_prepared: u64,
    prefetch_committed: u64,
    prefetch_aborted: u64,
    prefetch_bytes: u64,
    prefetch_committed_bytes: u64,
    prefetch_wasted_bytes: u64,
    prefetch_preserved_bytes: u64,
    prefetch_standby_bytes: u64,
    tensor_mappings: Option<HashMap<String, forge_core::TensorMappingInfo>>,
    pending_pipeline: Option<PendingPipeline>,
    routing_options: Option<ExpertRoutingOptions>,
    draft_path: Option<PathBuf>,
    draft_model: Option<ForgeCoreModel>,
    draft_session: Option<ForgeCoreSession>,
    draft_tokens: u32,
    draft_threads: u32,
    adaptive_speculation: bool,
    min_draft_tokens: u32,
    prefix_reuse: bool,
    prefix_cache: Option<PrefixCache>,
    native_kv_cache: Option<Arc<NativeKvStateCache>>,
    cuda_paged_kv_config: Option<CudaPagedKvConfig>,
    cuda_paged_kv: Option<CudaPagedKvAttachment>,
    cuda_paged_kv_host_budget: Option<Arc<SharedMemoryBudget>>,
    cuda_paged_kv_operational: GpuOperationalTracker,
    cuda_paged_kv_capability: Option<GpuCapabilityAssessment>,
    cuda_paged_kv_admission: GpuAdmissionState,
    last_cuda_paged_kv_cleanup: Option<CudaPagedKvCleanupReport>,
    expert_boundary: Option<Arc<ExpertBoundaryBridge>>,
    dynamic_expert_boundary: Option<Arc<DynamicExpertBridge>>,
    cuda_dynamic_expert_boundary: Option<Arc<CudaDynamicExpertBridge>>,
    /// Target weights exceed the resident window; used to seed adaptive K.
    storage_bound: bool,
    /// Explicit multi-device offload, in native device-ID order.
    multi_device_ids: Vec<String>,
    multi_tensor_split: Option<Vec<f32>>,
    multi_split_mode: crate::multi_gpu::MultiGpuSplitMode,
    layer_devices: Vec<String>,
    bounded_cpu_policy: Option<BoundedCpuPolicy>,
    bounded_cpu_admission: Option<BoundedCpuAdmissionDecision>,
    bounded_cpu_residency: Option<BoundedCpuResidencyReport>,
    bounded_cpu_requirements: Option<crate::model_requirements::ModelRequirements>,
    bounded_cpu_model_profile: Option<crate::profiling::ModelProfile>,
    gpu_execution_policy: Option<GpuExecutionPolicy>,
    gpu_execution_admission: Option<GpuExecutionAdmissionDecision>,
    gpu_execution_residency: Option<GpuExecutionResidencyReport>,
    adaptive_gpu_context_enabled: bool,
    adaptive_context_tokens: Option<u32>,
    adaptive_loaded_decision: Option<GpuExecutionAdmissionDecision>,
    adaptive_initial_decision: Option<(u32, GpuExecutionAdmissionDecision)>,
    adaptive_device_memory: Option<GpuDeviceMemoryObservation>,
    adaptive_host_available: Option<u64>,
    hybrid_pipeline: Arc<HybridPipelineCoordinator>,
}

fn sequence_probe_output(
    prompt_index: usize,
    prompt_tokens: usize,
    prompt: &str,
    logits: &[f32],
) -> SequenceProbeOutput {
    let mut best = 0usize;
    let mut checksum = 0i64;
    for (index, value) in logits.iter().enumerate() {
        if *value > logits[best] {
            best = index;
        }
        checksum = checksum.wrapping_add((*value * 10_000.0) as i64);
    }
    SequenceProbeOutput {
        sequence: u32::try_from(prompt_index).unwrap_or(u32::MAX),
        prompt_index,
        prompt_digest: format!(
            "len={}:fnv={:016x}",
            prompt.len(),
            fnv1a64(prompt.as_bytes())
        ),
        prompt_tokens: prompt_tokens as u64,
        first_token_id: u32::try_from(best).unwrap_or(u32::MAX),
        logits_checksum_bps: checksum,
    }
}

fn tokens_len(prompt: &[u32], generated: &[u32]) -> usize {
    prompt
        .len()
        .saturating_add(generated.len())
        .saturating_sub(1)
}

fn argmax(values: &[f32]) -> u32 {
    let mut best = 0usize;
    for (index, value) in values.iter().enumerate() {
        if *value > values[best] {
            best = index;
        }
    }
    u32::try_from(best).unwrap_or(u32::MAX)
}

/// Sample the next generation token through the checked sampler path.
///
/// Non-finite native logits (NaN, +Inf, -Inf) are rejected by the sampler's
/// shared finite-logit validator before any sampling arithmetic runs; the
/// failure is surfaced as a typed execution error, never replaced with a
/// synthetic finite token.
fn sample_generation_token(sampler: &Sampler, logits: &[f32]) -> Result<u32, ServiceError> {
    sampler
        .sample_checked(logits)
        .map_err(|error| ServiceError::Execution(format!("sampling failed: {error}")))
}

fn sample_generation_token_with_seed(
    sampler: &Sampler,
    logits: &[f32],
    rng: Option<&mut StdRng>,
) -> Result<u32, ServiceError> {
    match rng {
        Some(rng) => sampler
            .sample_checked_with_rng(logits, rng)
            .map_err(|error| ServiceError::Execution(format!("sampling failed: {error}"))),
        None => sample_generation_token(sampler, logits),
    }
}

fn validate_prompt_token_ids(tokens: &[u32], vocab_size: usize) -> Result<(), ServiceError> {
    if vocab_size == 0 {
        return Err(ServiceError::Tokenizer(
            "loaded tokenizer reports vocabulary size 0".to_string(),
        ));
    }
    for (index, token) in tokens.iter().enumerate() {
        if *token as usize >= vocab_size {
            return Err(ServiceError::Configuration(format!(
                "prompt token id {token} at index {index} is outside vocabulary size {vocab_size}"
            )));
        }
    }
    Ok(())
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf29ce484222325u64;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

/// Longest common prefix that may be reused. At least one prompt token is
/// always decoded so the target can produce generation logits.
fn common_reusable_prefix(cached: &[u32], prompt: &[u32]) -> usize {
    if prompt.len() < 2 {
        return 0;
    }
    let common = cached
        .iter()
        .zip(prompt)
        .take_while(|(left, right)| left == right)
        .count();
    common.min(prompt.len().saturating_sub(1))
}

/// Tokens whose KV state is known to be resident for the current context.
#[derive(Debug, Clone, PartialEq, Eq)]
struct PrefixCache {
    key: String,
    tokens: Vec<u32>,
}

fn tokenizer_contract_error(error: TokenizerContractError) -> ServiceError {
    ServiceError::Tokenizer(error.to_string())
}

/// Decode token IDs with the loaded model's authoritative provider-native
/// tokenizer. Loaded generation paths never fall back to the pure-Rust
/// metadata tokenizer.
fn decode_token_text(
    model: Option<&ForgeCoreModel>,
    tokens: &[u32],
) -> Result<String, ServiceError> {
    let model = model.ok_or_else(|| ServiceError::InvalidState {
        expected: "model loaded".to_string(),
        actual: ServiceState::Empty,
    })?;
    let contract = TokenizerContract::new(model).map_err(tokenizer_contract_error)?;
    contract
        .decode(tokens, false, false)
        .map_err(tokenizer_contract_error)
}

fn build_generation_decode_observation(
    session: &ForgeCoreSession,
    phase: &str,
    tokens_decoded: u32,
    start_position: u32,
    elapsed_ns: u64,
    values: &[f32],
    step: u32,
    mapping_paths: &[PathBuf],
    observation_profile: ObservationProfile,
) -> (GenerationDecodeObservation, Option<String>, u64) {
    let analysis = analyze_logits(values);
    let full = observation_profile == ObservationProfile::Full;
    let mut observation_error = None;
    let mut resource_sampling_ns = 0u64;
    let (native_model_bytes, native_context_bytes, native_compute_bytes, snapshot, mapping, split) =
        if full {
            let resource_started = Instant::now();
            let (native_model_bytes, native_context_bytes, native_compute_bytes) =
                match session.memory_breakdown() {
                    Ok(entries) => {
                        let mut model = 0u64;
                        let mut context = 0u64;
                        let mut compute = 0u64;
                        for entry in entries {
                            model = model.saturating_add(entry.model_bytes);
                            context = context.saturating_add(entry.context_bytes);
                            compute = compute.saturating_add(entry.compute_bytes);
                        }
                        (Some(model), Some(context), Some(compute))
                    }
                    Err(error) => {
                        observation_error = Some(format!(
                            "native memory breakdown unavailable for decode observation: {error}"
                        ));
                        (None, None, None)
                    }
                };
            let snapshot = capture_generation_resource_snapshot();
            let mapping = if mapping_paths.is_empty() {
                None
            } else {
                crate::page_residency::model_mapping_residency_paths(
                    mapping_paths.iter().map(PathBuf::as_path),
                )
            };
            if !mapping_paths.is_empty() && mapping.is_none() {
                observation_error = Some(
                    "mapping residency observation unavailable for decode observation".to_string(),
                );
            }
            let split = process_memory_split();
            resource_sampling_ns = duration_ns(resource_started.elapsed());
            (
                native_model_bytes,
                native_context_bytes,
                native_compute_bytes,
                Some(snapshot),
                mapping,
                split,
            )
        } else {
            (None, None, None, None, None, None)
        };
    let observation = GenerationDecodeObservation {
        schema_version: crate::bounded_generation::BOUNDED_GENERATION_SCHEMA_VERSION,
        step,
        phase: phase.to_string(),
        tokens_decoded,
        start_position,
        elapsed_ns,
        logits_len: values.len(),
        logits_copy_bytes: (values.len() as u64).saturating_mul(4),
        finite_logits_ok: analysis.finite_ok,
        finite_logits_check: analysis.finite_check,
        argmax_token: analysis.argmax_token,
        logits_checksum_fnv1a64: analysis.checksum_fnv1a64,
        logits_min: analysis.logits_min,
        logits_max: analysis.logits_max,
        process_rss_bytes: if full {
            snapshot
                .as_ref()
                .and_then(|snapshot| {
                    snapshot
                        .process_vm_rss_bytes
                        .or_else(|| split.as_ref().map(|split| split.rss_bytes))
                })
                .or_else(process_rss)
        } else {
            None
        },
        process_pss_bytes: snapshot.as_ref().and_then(|snapshot| {
            snapshot
                .process_pss_bytes
                .or_else(|| split.as_ref().map(|split| split.pss_bytes))
        }),
        process_anonymous_bytes: snapshot.as_ref().and_then(|snapshot| {
            snapshot
                .process_anonymous_bytes
                .or_else(|| split.as_ref().map(|split| split.anonymous_bytes))
        }),
        native_model_bytes,
        native_context_bytes,
        native_compute_bytes,
        process_rss_file_bytes: snapshot
            .as_ref()
            .and_then(|snapshot| snapshot.process_rss_file_bytes),
        process_swap_bytes: snapshot
            .as_ref()
            .and_then(|snapshot| snapshot.process_swap_bytes),
        host_mem_available_bytes: snapshot
            .as_ref()
            .and_then(|snapshot| snapshot.host_mem_available_bytes),
        mapping_resident_bytes: mapping.as_ref().map(|mapping| mapping.rss_bytes),
        mapping_pss_bytes: mapping.as_ref().map(|mapping| mapping.pss_bytes),
        mapping_mapped_bytes: mapping.as_ref().map(|mapping| mapping.mapped_bytes),
    };
    (observation, observation_error, resource_sampling_ns)
}

fn capture_generation_resource_observation(
    stage: &str,
    mapping_paths: &[PathBuf],
    native_memory: Option<crate::memory_intel::RuntimeMemoryObservation>,
) -> GenerationResourceObservation {
    let mapping_residency = if mapping_paths.is_empty() {
        None
    } else {
        crate::page_residency::model_mapping_residency_paths(
            mapping_paths.iter().map(PathBuf::as_path),
        )
    };
    GenerationResourceObservation {
        stage: stage.to_string(),
        resource: capture_generation_resource_snapshot(),
        mapping_residency,
        native_memory,
        observation_kind: crate::bounded_generation::ResourceObservationKind::FullSample,
        guard_evaluated: false,
        mapping_reused: false,
        mapping_sample_age_ns: None,
    }
}

/// Cheap boundary observation for `Performance` requests without an active
/// file-backed limit. It keeps all guard-required process/host fields but
/// avoids diagnostic-only `/proc/self/smaps*` mapping scans and native memory
/// breakdown. `Full` and any active file-backed limit keep the complete
/// boundary sample (`capture_generation_resource_observation`).
fn capture_generation_guard_boundary_observation(stage: &str) -> GenerationResourceObservation {
    GenerationResourceObservation {
        stage: stage.to_string(),
        resource: crate::bounded_generation::capture_generation_guard_snapshot(),
        mapping_residency: None,
        native_memory: None,
        observation_kind: crate::bounded_generation::ResourceObservationKind::SafetyGuardSample,
        guard_evaluated: false,
        mapping_reused: false,
        mapping_sample_age_ns: None,
    }
}

fn bounded_checkpoint(
    monitor: &mut GenerationExecutionMonitor,
    report: &mut BoundedGenerationReport,
    stage: &str,
    cancel: &AtomicBool,
) -> Result<(), Box<GenerationCheckpointAbort>> {
    let started = Instant::now();
    let result = monitor.checkpoint(stage, cancel);
    report.timing_breakdown.checkpoint_observation_ns = report
        .timing_breakdown
        .checkpoint_observation_ns
        .saturating_add(duration_ns(started.elapsed()));
    report.checkpoint_observation_stats = monitor.stats();
    match result {
        Ok(observation) => {
            report.resource_observations.push(observation);
            Ok(())
        }
        Err(abort) => {
            report.resource_observations.push(abort.observation.clone());
            Err(abort)
        }
    }
}

fn update_bounded_peaks(report: &mut BoundedGenerationReport) {
    let baseline = report
        .resource_observations
        .first()
        .map(|observation| observation.resource.clone())
        .unwrap_or_default();
    let baseline_mapping_resident = report
        .resource_observations
        .first()
        .and_then(|observation| observation.mapping_residency.as_ref())
        .map(|mapping| mapping.rss_bytes);
    report.peaks = GenerationPeakMetrics::from_execution(
        &baseline,
        baseline_mapping_resident,
        &report.resource_observations,
        &report.observations,
    );
}

/// RAMforge-owned handling for a provider decode error on a legacy (non-
/// bounded) generation path. If the provider's R15 safety observation reports
/// quarantine/recovery requirements, the service transitions to `Failed` and
/// leaves the unsafe context for explicit recovery/unload; otherwise the KV
/// cache is cleared and the context remains reusable.
fn clear_kv_checked(
    session: &mut ForgeCoreSession,
    context: &str,
) -> Result<(), ServiceError> {
    session
        .try_clear_kv()
        .map_err(|error| ServiceError::Execution(format!("{context}: KV clear failed: {error}")))
}

fn legacy_provider_decode_failure(
    session: &mut ForgeCoreSession,
    error: String,
) -> (ServiceState, String) {
    let safety = session.provider_safety_observation();
    if safety.requires_recovery() {
        (
            ServiceState::Failed,
            format!(
                "{error}; provider safety requires context recovery/unload: {}",
                safety.summary()
            ),
        )
    } else if let Err(clear_error) = session.try_clear_kv() {
        (
            ServiceState::Failed,
            format!("{error}; KV clear after decode failure also failed: {clear_error}"),
        )
    } else {
        (ServiceState::Ready, error)
    }
}

fn bounded_stop_for_service_error(error: &ServiceError) -> GenerationStopReason {
    match error {
        ServiceError::UnsupportedExecution(_) => GenerationStopReason::Unsupported,
        ServiceError::Configuration(_) => GenerationStopReason::InvalidRequest,
        ServiceError::InvalidState { .. } => GenerationStopReason::IllegalState,
        ServiceError::Tokenizer(_) => GenerationStopReason::TokenizerError,
        _ => GenerationStopReason::NativeDecodeError,
    }
}

fn observe_n3_decode(
    observations: &mut Vec<N3DecodeObservation>,
    session: &ForgeCoreSession,
    phase: &str,
    tokens_decoded: u32,
    start_position: u32,
    elapsed_ns: u64,
    values: &[f32],
) -> Result<(), ServiceError> {
    let step = u32::try_from(observations.len() + 1).unwrap_or(u32::MAX);
    let (observation, _, _) = build_generation_decode_observation(
        session,
        phase,
        tokens_decoded,
        start_position,
        elapsed_ns,
        values,
        step,
        &[],
        ObservationProfile::Full,
    );
    let finite_ok = observation.finite_logits_ok;
    let finite_check = observation.finite_logits_check.clone();
    observations.push(observation);
    if finite_ok {
        Ok(())
    } else {
        Err(ServiceError::Execution(format!(
            "sampling failed: {finite_check}"
        )))
    }
}

impl InferenceService {
    pub fn new(plan: RuntimePlan) -> Result<Self, ServiceError> {
        plan.validate().map_err(ServiceError::Configuration)?;
        Ok(Self {
            plan,
            state: ServiceState::Empty,
            model: None,
            session: None,
            tokenizer: None,
            provider_tokenizer_info: None,
            last_unload_report: None,
            n3_experiment_authorization: None,
            n3_decode_observations: Vec::new(),
            errors: Vec::new(),
            staged_layers: Vec::new(),
            staging_request: StagingRequest::default(),
            staging_plan: None,
            staging_engine: None,
            staging_status: Vec::new(),
            staging_pool_limit_bytes: 0,
            staging_standby_limit_bytes: 0,
            selection_policy: crate::staging_plan::SelectionPolicy::Ascending,
            host_staging_mode: HostStagingMode::Copy,
            read_batching: ReadBatching::Coalesced,
            host_read_async: false,
            partial_residency: false,
            storage_concurrency: 1,
            storage_max_outstanding_bytes: 0,
            pinned_pool: PinnedPool::new(0),
            last_host_staging: None,
            prefetch_prepared: 0,
            prefetch_committed: 0,
            prefetch_aborted: 0,
            prefetch_bytes: 0,
            prefetch_committed_bytes: 0,
            prefetch_wasted_bytes: 0,
            prefetch_preserved_bytes: 0,
            prefetch_standby_bytes: 0,
            tensor_mappings: None,
            pending_pipeline: None,
            routing_options: None,
            draft_path: None,
            draft_model: None,
            draft_session: None,
            draft_tokens: 0,
            draft_threads: 0,
            adaptive_speculation: false,
            min_draft_tokens: 4,
            prefix_reuse: false,
            prefix_cache: None,
            native_kv_cache: None,
            cuda_paged_kv_config: None,
            cuda_paged_kv: None,
            cuda_paged_kv_host_budget: None,
            cuda_paged_kv_operational: GpuOperationalTracker::new(),
            cuda_paged_kv_capability: None,
            cuda_paged_kv_admission: GpuAdmissionState::new(),
            last_cuda_paged_kv_cleanup: None,
            expert_boundary: None,
            dynamic_expert_boundary: None,
            cuda_dynamic_expert_boundary: None,
            storage_bound: false,
            multi_device_ids: Vec::new(),
            multi_tensor_split: None,
            multi_split_mode: crate::multi_gpu::MultiGpuSplitMode::Layer,
            layer_devices: Vec::new(),
            bounded_cpu_policy: None,
            bounded_cpu_admission: None,
            bounded_cpu_residency: None,
            bounded_cpu_requirements: None,
            bounded_cpu_model_profile: None,
            gpu_execution_policy: None,
            gpu_execution_admission: None,
            gpu_execution_residency: None,
            adaptive_gpu_context_enabled: false,
            adaptive_context_tokens: None,
            adaptive_loaded_decision: None,
            adaptive_initial_decision: None,
            adaptive_device_memory: None,
            adaptive_host_available: None,
            hybrid_pipeline: Arc::new(HybridPipelineCoordinator::new()),
        })
    }

    pub fn plan(&self) -> &RuntimePlan {
        &self.plan
    }

    pub fn capabilities(&self) -> ServiceCapabilities {
        let mut capabilities = ServiceCapabilities::for_plan_with_policies(
            &self.plan,
            self.bounded_cpu_policy.as_ref(),
            self.gpu_execution_policy.as_ref(),
        );
        capabilities.n3_experiment_authorization = self.n3_experiment_authorization.clone();
        if let Some(authorization) = self.n3_experiment_authorization.as_ref() {
            capabilities.notes.insert(
                0,
                format!(
                    "Explicit N3 bounded experiment authorization active: id={} mode={} max_generated_tokens={} max_prompt_tokens={} target={}",
                    authorization.experiment_id,
                    authorization.input_mode.label(),
                    authorization.max_generated_tokens,
                    authorization.max_prompt_tokens,
                    authorization.target_model_fingerprint
                ),
            );
        }
        capabilities.cuda_paged_kv_requested = self.cuda_paged_kv_config.is_some();
        if self.adaptive_gpu_context_enabled
            && self
                .adaptive_context_tokens
                .is_some_and(|active| active < self.plan.effective.context_tokens)
        {
            capabilities.notes.push(
                "GPU host-resident automatic MoE cache serving uses request-bounded native context sizing up to max_context_tokens; effective_context_tokens reports the active context".to_string(),
            );
        }
        if let Some(assessment) = self.cuda_paged_kv_capability.as_ref() {
            capabilities.r12_cuda_paged_kv = assessment.native_paged_kv_capability;
            capabilities.r12_support_reason = assessment.native_paged_kv_reason.clone();
        } else if self.cuda_paged_kv.is_some() {
            capabilities.r12_cuda_paged_kv = R12CapabilityState::Supported;
            capabilities.r12_support_reason = Some(
                "model-level CUDA paged-KV session opened through forgeCORE R12.4".to_string(),
            );
        }
        capabilities
    }

    /// Explicitly authorize the narrowly scoped N3 bounded CPU experiment.
    /// This is the only way NemoChonk inference can be activated at this
    /// baseline; ordinary service/CLI requests remain fail-closed.
    pub fn authorize_n3_bounded_cpu_experiment(
        &mut self,
        authorization: N3ExperimentAuthorization,
    ) -> Result<(), ServiceError> {
        if self.state != ServiceState::Empty {
            return Err(ServiceError::InvalidState {
                expected: "empty".to_string(),
                actual: self.state,
            });
        }
        crate::n3_experiment::validate_n3_activation(
            &self.plan,
            self.bounded_cpu_policy.as_ref(),
            &authorization,
        )
        .map_err(ServiceError::UnsupportedExecution)?;
        self.n3_experiment_authorization = Some(authorization);
        self.n3_decode_observations.clear();
        Ok(())
    }

    pub fn n3_experiment_authorization(&self) -> Option<&N3ExperimentAuthorization> {
        self.n3_experiment_authorization.as_ref()
    }

    pub fn n3_decode_observations(&self) -> &[N3DecodeObservation] {
        &self.n3_decode_observations
    }

    pub fn provider_tokenizer_info(&self) -> Option<&crate::forgecore::ForgeCoreTokenizerInfo> {
        self.provider_tokenizer_info.as_ref()
    }

    /// Read-only provider-native prompt tokenization preview used by the N3
    /// experiment/diagnostics. Does not decode or mutate model state.
    pub fn encode_prompt_ids(&self, prompt: &str) -> Result<Vec<u32>, ServiceError> {
        self.encode_prompt_text(prompt)
    }

    /// Read-only provider-native token decode for experiment output checks.
    pub fn decode_token_ids_with_provider_tokenizer(
        &self,
        tokens: &[u32],
    ) -> Result<String, ServiceError> {
        let model = self
            .model
            .as_ref()
            .ok_or_else(|| ServiceError::InvalidState {
                expected: "model loaded".to_string(),
                actual: self.state,
            })?;
        let contract = TokenizerContract::new(model).map_err(tokenizer_contract_error)?;
        contract
            .decode(tokens, false, false)
            .map_err(tokenizer_contract_error)
    }

    /// Current resident/mapped bytes for all model shard mappings in this
    /// process. Observation only; no prefetch or reclaim is performed.
    pub fn mapping_residency_observation(&self) -> Option<crate::page_residency::MappingResidency> {
        let paths = self.unload_mapping_paths();
        if paths.is_empty() {
            return None;
        }
        crate::page_residency::model_mapping_residency_paths(paths.iter().map(PathBuf::as_path))
    }

    pub fn prefix_reuse_enabled(&self) -> bool {
        self.prefix_reuse
    }

    /// Requested versus provider-read-back execution configuration. This is a
    /// read-only summary for diagnostics, session reports and future scheduling
    /// policy; it does not change the plan or issue automatic scheduling actions.
    pub fn execution_configuration(&self) -> ExecutionConfigurationSummary {
        let plan = self.plan();
        let effective = &plan.effective;
        let status = self.status();
        let architecture = plan
            .architecture
            .as_ref()
            .and_then(|metadata| metadata.architecture.clone());
        let threads_match = status
            .effective_threads
            .map(|threads| threads == effective.threads);
        let threads_batch_match = status
            .effective_threads_batch
            .map(|threads| threads == effective.threads_batch);
        let effective_configuration_verified = status.effective_context_tokens.is_some()
            && status.effective_batch_tokens.is_some()
            && status.effective_ubatch_tokens.is_some()
            && status.effective_sequence_max.is_some()
            && status.effective_threads.is_some()
            && status.effective_threads_batch.is_some();
        let mut notes = vec![
            "requested values come from the validated runtime plan; effective values are read back from the native provider status when a context exists".to_string(),
        ];
        if threads_match == Some(false) {
            notes.push(format!(
                "native effective threads {} differ from requested {}; inspect plan/validation",
                status.effective_threads.unwrap_or_default(),
                effective.threads
            ));
        }
        if threads_batch_match == Some(false) {
            notes.push(format!(
                "native effective threads_batch {} differ from requested {}",
                status.effective_threads_batch.unwrap_or_default(),
                effective.threads_batch
            ));
        }
        let gpu_policy = self.gpu_execution_policy.as_ref();
        let gpu_admission = self.gpu_execution_admission();
        let gpu_residency = self.current_gpu_execution_residency();
        let mut summary = ExecutionConfigurationSummary {
            schema_version: PERFORMANCE_SCHEMA_VERSION,
            model_path: plan.model_path.clone(),
            model_fingerprint: plan.model_fingerprint.clone(),
            architecture,
            execution_mode: format!("{:?}", effective.execution_mode).to_lowercase(),
            backend: effective.backend.clone(),
            device_id: effective.device_id.clone(),
            context_tokens_requested: effective.context_tokens,
            context_tokens_effective: status.effective_context_tokens,
            batch_tokens_requested: effective.batch_tokens,
            batch_tokens_effective: status.effective_batch_tokens,
            ubatch_tokens_requested: effective.ubatch_tokens,
            ubatch_tokens_effective: status.effective_ubatch_tokens,
            sequence_max_requested: effective.sequence_max,
            sequence_max_effective: status.effective_sequence_max,
            threads_requested: effective.threads,
            threads_effective: status.effective_threads,
            threads_batch_requested: effective.threads_batch,
            threads_batch_effective: status.effective_threads_batch,
            kv_type_k: effective.kv_type_k.clone(),
            kv_type_v: effective.kv_type_v.clone(),
            flash_attn: effective.flash_attn.clone(),
            kv_types_native_readback: status.kv_types_native_readback,
            load_mode: effective.load_mode.clone(),
            weight_repacking: effective.weight_repacking,
            prefix_reuse_enabled: self.prefix_reuse,
            bounded_cpu_policy_attached: self.bounded_cpu_policy.is_some(),
            gpu_execution_policy_attached: self.gpu_execution_policy.is_some(),
            effective_threads_match_requested: threads_match,
            effective_threads_batch_match_requested: threads_batch_match,
            effective_configuration_verified,
            requested_gpu_layers: status.requested_gpu_layers.or(plan.requested_gpu_layers),
            effective_gpu_layers: status.effective_gpu_layers,
            gpu_transformer_layers: status.gpu_transformer_layers,
            cpu_transformer_layers: status.cpu_transformer_layers,
            output_device_type: status.output_device_type.clone(),
            expert_residency_strategy: gpu_policy
                .map(|policy| policy.expert_residency_strategy.label().to_string()),
            moe_cache_configured_bytes: gpu_policy.and_then(|policy| {
                (policy.expert_residency_strategy
                    == crate::gpu_execution::GpuExpertResidencyStrategy::HostResidentMoeCache)
                    .then_some(policy.moe_cache_bytes)
            }),
            gpu_admission_outcome: gpu_admission.map(|decision| decision.outcome.clone()),
            gpu_within_admission: gpu_residency
                .as_ref()
                .and_then(|residency| residency.within_admission),
            native_moe_cache_configured_bytes: gpu_residency
                .as_ref()
                .map(|residency| residency.native_moe_cache_configured_bytes),
            host_resident_routed_expert_bytes: gpu_residency
                .as_ref()
                .map(|residency| residency.host_resident_routed_expert_bytes),
            requested_layer_selection_mode: gpu_policy
                .map(|policy| policy.layer_selection_mode.label().to_string()),
            gpu_policy_safety_headroom_bytes: gpu_policy.map(|policy| policy.safety_headroom_bytes),
            gpu_policy_expert_device_budget_bytes: gpu_policy
                .map(|policy| policy.expert_device_budget_bytes),
            gpu_policy_expert_host_cache_bytes: gpu_policy
                .map(|policy| policy.expert_host_cache_bytes),
            gpu_policy_expert_host_staging_bytes: gpu_policy
                .map(|policy| policy.expert_host_staging_bytes),
            gpu_policy_host_runtime_allowance_bytes: gpu_policy
                .map(|policy| policy.host_runtime_allowance_bytes),
            gpu_policy_context_compute_allowance_bytes: gpu_policy
                .map(|policy| policy.context_compute_allowance_bytes),
            gpu_policy_max_pending_expert_transfers: gpu_policy
                .map(|policy| policy.max_pending_expert_transfers),
            gpu_policy_moe_cache_cpu_share: gpu_policy.map(|policy| policy.moe_cache_cpu_share),
            gpu_admitted_model_bytes: gpu_admission.map(|decision| decision.projected_model_bytes),
            gpu_admitted_model_bytes_before_host_residency: gpu_admission
                .map(|decision| decision.projected_model_bytes_before_host_residency),
            gpu_admitted_context_state_bytes: gpu_admission
                .map(|decision| decision.projected_context_state_bytes),
            gpu_admitted_device_context_state_bytes: gpu_admission
                .map(|decision| decision.projected_device_context_state_bytes),
            gpu_admitted_host_context_state_bytes: gpu_admission
                .map(|decision| decision.projected_host_context_state_bytes),
            gpu_admitted_compute_bytes: gpu_admission
                .map(|decision| decision.projected_compute_bytes),
            gpu_admitted_total_device_bytes: gpu_admission
                .map(|decision| decision.projected_total_device_bytes),
            gpu_admitted_moe_cache_bytes: gpu_admission
                .map(|decision| decision.projected_moe_cache_bytes),
            gpu_admitted_moe_cache_required_bytes: gpu_admission
                .map(|decision| decision.moe_cache_required_bytes),
            gpu_admitted_max_prefill_ubatch_tokens: gpu_admission
                .and_then(|decision| decision.max_prefill_ubatch_tokens),
            gpu_admitted_context_state_placement: gpu_admission
                .map(|decision| decision.context_state_placement.label().to_string()),
            gpu_admitted_device_free_bytes: gpu_admission
                .and_then(|decision| decision.device_free_bytes),
            gpu_admitted_device_remaining_bytes: gpu_admission
                .and_then(|decision| decision.device_remaining_after_admission_bytes),
            gpu_admitted_host_required_bytes: gpu_admission
                .map(|decision| decision.host_required_bytes),
            gpu_admitted_host_available_bytes: gpu_admission
                .and_then(|decision| decision.host_available_bytes),
            gpu_admitted_host_remaining_bytes: gpu_admission
                .and_then(|decision| decision.host_remaining_after_admission_bytes),
            gpu_admitted_safety_headroom_bytes: gpu_admission
                .map(|decision| decision.safety_headroom_bytes),
            gpu_admitted_expert_device_budget_bytes: gpu_admission
                .map(|decision| decision.expert_device_budget_bytes),
            gpu_admitted_expert_host_cache_bytes: gpu_admission
                .map(|decision| decision.host_expert_cache_bytes),
            gpu_admitted_expert_host_staging_bytes: gpu_admission
                .map(|decision| decision.host_expert_staging_bytes),
            gpu_admitted_host_runtime_allowance_bytes: gpu_admission
                .map(|decision| decision.host_runtime_allowance_bytes),
            gpu_admitted_host_cache_workspace_bytes: gpu_admission
                .map(|decision| decision.host_cache_workspace_bytes),
            observed_gpu_model_bytes: gpu_residency
                .as_ref()
                .map(|residency| residency.observed_gpu_model_bytes),
            observed_gpu_context_bytes: gpu_residency
                .as_ref()
                .map(|residency| residency.observed_gpu_context_bytes),
            observed_gpu_compute_bytes: gpu_residency
                .as_ref()
                .map(|residency| residency.observed_gpu_compute_bytes),
            observed_gpu_total_bytes: gpu_residency
                .as_ref()
                .map(|residency| residency.observed_gpu_total_bytes),
            observed_gpu_host_context_bytes: gpu_residency
                .as_ref()
                .map(|residency| residency.observed_gpu_host_context_bytes),
            observed_gpu_host_compute_bytes: gpu_residency
                .as_ref()
                .map(|residency| residency.observed_gpu_host_compute_bytes),
            host_resident_routed_layer_count: gpu_admission
                .map(|decision| decision.host_resident_routed_layer_count),
            host_resident_routed_layers: gpu_residency
                .as_ref()
                .and_then(|residency| residency.host_resident_experts.as_ref())
                .map(|report| report.offloaded_routed_layers.clone())
                .unwrap_or_default(),
            host_resident_experts_verified: gpu_residency
                .as_ref()
                .and_then(|residency| residency.host_resident_experts.as_ref())
                .map(|report| report.verified),
            dynamic_expert_stats_present: gpu_residency
                .as_ref()
                .map(|residency| residency.dynamic_expert_stats.is_some()),
            layer_devices: status.layer_devices.clone(),
            gpu_placement_verified: None,
            gpu_strategy_native_verified: None,
            gpu_residency_verified: None,
            verification_issues: Vec::new(),
            notes,
        };
        crate::execution_policy::apply_execution_configuration_verification(self, &mut summary);
        summary
    }

    /// Generic execution-strategy policy report: requested/admitted/effective
    /// strategy, candidates, hardware observations, provider capabilities and
    /// explicit no-silent-fallback/no-automatic-selection policy.
    pub fn execution_policy_report(&self) -> crate::execution_policy::ExecutionPolicyReport {
        crate::execution_policy::build_execution_policy_report(self)
    }

    /// Ask the provider to release resident clean file-backed mapping pages for
    /// the loaded model (for example between sustained-session requests). This
    /// is a safe provider operation that never unmaps memory or invalidates
    /// tensor pointers; later access refaults pages. Rejected while a native
    /// decode is in progress or when no model is loaded.
    pub fn release_resident_mapping_pages(&mut self) -> Result<(), ServiceError> {
        if self.state == ServiceState::Generating {
            return Err(ServiceError::InvalidState {
                expected: "ready or model loaded".to_string(),
                actual: self.state,
            });
        }
        let model = self
            .model
            .as_mut()
            .ok_or_else(|| ServiceError::InvalidState {
                expected: "model loaded".to_string(),
                actual: self.state,
            })?;
        model.release_mapping_pages().map_err(|error| {
            ServiceError::Execution(format!("release resident mapping pages failed: {error}"))
        })
    }

    /// Generic point-in-time resource observation combining process/host
    /// metrics, model-mapping residency and optional native memory breakdown.
    /// File-backed mapped pages remain a separate field from anonymous memory.
    pub fn generation_resource_observation(
        &self,
        stage: &str,
        include_native_memory: bool,
    ) -> GenerationResourceObservation {
        let paths = self.unload_mapping_paths();
        let native_memory = if include_native_memory {
            self.memory_observation().ok()
        } else {
            None
        };
        capture_generation_resource_observation(stage, &paths, native_memory)
    }

    fn generation_gate(
        &self,
        mode: N3ExperimentInputMode,
        prompt_token_count: Option<usize>,
        options: &GenerationOptions,
    ) -> Result<(), ServiceError> {
        self.generation_gate_impl(mode, prompt_token_count, options, true)
    }

    /// Re-validate request shape after the request's single live
    /// residual/provider-safety preflight. No provider operation can run
    /// between tokenization and decode admission on this exclusive service, so
    /// repeating the live native safety sample would add FFI bookkeeping but
    /// no safety information.
    fn generation_gate_static(
        &self,
        mode: N3ExperimentInputMode,
        prompt_token_count: Option<usize>,
        options: &GenerationOptions,
    ) -> Result<(), ServiceError> {
        self.generation_gate_impl(mode, prompt_token_count, options, false)
    }

    fn generation_gate_impl(
        &self,
        mode: N3ExperimentInputMode,
        prompt_token_count: Option<usize>,
        options: &GenerationOptions,
        live_provider_preflight: bool,
    ) -> Result<(), ServiceError> {
        if live_provider_preflight {
            if let Some(bridge) = self.cuda_dynamic_expert_boundary.as_ref() {
                let residual = bridge.residual_state();
                if !residual.is_clean() {
                    let detail = format!(
                        "hybrid pipeline request rejected: external expert bridge has residual state: {}",
                        residual.summary()
                    );
                    self.hybrid_pipeline.record_scheduling(
                        PipelineSchedulingDecision::Reject,
                        Some(PipelineBackpressureReason::ResidualOperation),
                        None,
                        None,
                        None,
                        Some(&detail),
                    );
                    return Err(ServiceError::Execution(detail));
                }
            }
            let safety = self.provider_safety_observation();
            if safety.requires_recovery() {
                let detail = format!(
                    "hybrid pipeline request rejected: provider safety requires recovery: {}",
                    safety.summary()
                );
                self.hybrid_pipeline.record_failure(
                    PipelineSchedulingDecision::Fail,
                    Some(PipelineBackpressureReason::ProviderQuarantine),
                    PipelineFailureKind::ProviderQuarantine,
                    &detail,
                );
                return Err(ServiceError::Execution(detail));
            }
        }
        let architecture = self
            .plan
            .architecture
            .as_ref()
            .and_then(|architecture| architecture.architecture.as_deref())
            .ok_or_else(|| {
                ServiceError::UnsupportedExecution(
                    "plan architecture metadata is unavailable; inference execution eligibility is unestablished"
                        .to_string(),
                )
            })?;
        match crate::support::ensure_forgecore_inference_supported(architecture) {
            Ok(()) => Ok(()),
            Err(general_error) => {
                if let Some(authorization) = self.n3_experiment_authorization.as_ref() {
                    crate::n3_experiment::validate_n3_activation(
                        &self.plan,
                        self.bounded_cpu_policy.as_ref(),
                        authorization,
                    )
                    .map_err(ServiceError::UnsupportedExecution)?;
                    if authorization.input_mode != mode {
                        return Err(ServiceError::UnsupportedExecution(format!(
                            "N3 bounded experiment authorization input mode is {}, requested {}",
                            authorization.input_mode.label(),
                            mode.label()
                        )));
                    }
                    if options.max_tokens == 0
                        || options.max_tokens > authorization.max_generated_tokens
                    {
                        return Err(ServiceError::Configuration(format!(
                            "N3 bounded experiment allows at most {} generated tokens per request; requested {}",
                            authorization.max_generated_tokens, options.max_tokens
                        )));
                    }
                    if options.temperature != 0.0
                        || !options.temperature.is_finite()
                        || options.top_k.is_some()
                        || options.top_p.is_some()
                    {
                        return Err(ServiceError::Configuration(
                            "N3 bounded experiment is greedy-only: temperature must be 0 and top-k/top-p unset"
                                .to_string(),
                        ));
                    }
                    if let Some(count) = prompt_token_count {
                        if count == 0 || count > authorization.max_prompt_tokens as usize {
                            return Err(ServiceError::Configuration(format!(
                                "N3 bounded experiment prompt has {} tokens; authorization limit is 1..={}",
                                count, authorization.max_prompt_tokens
                            )));
                        }
                    }
                    return Ok(());
                }
                match self.validate_bounded_cpu_generation(options, prompt_token_count) {
                    Ok(()) => Ok(()),
                    Err(bounded_error) => {
                        if self.gpu_execution_policy.is_some() {
                            return self
                                .validate_gpu_execution_generation(options, prompt_token_count)
                                .map_err(|error| match error {
                                    ServiceError::UnsupportedExecution(reason) => {
                                        ServiceError::UnsupportedExecution(format!(
                                            "{general_error}; GPU execution: {reason}"
                                        ))
                                    }
                                    other => other,
                                });
                        }
                        Err(match bounded_error {
                            ServiceError::UnsupportedExecution(reason) => {
                                ServiceError::UnsupportedExecution(format!(
                                    "{general_error}; bounded CPU inference: {reason}"
                                ))
                            }
                            other => other,
                        })
                    }
                }
            }
        }
    }

    fn validate_gpu_execution_generation(
        &self,
        options: &GenerationOptions,
        prompt_token_count: Option<usize>,
    ) -> Result<(), ServiceError> {
        crate::gpu_execution::validate_gpu_execution_plan(
            &self.plan,
            self.gpu_execution_policy.as_ref(),
        )
        .map_err(ServiceError::UnsupportedExecution)?;
        if options.max_tokens == 0 {
            return Err(ServiceError::Configuration(
                "GPU MoE inference requires max_tokens greater than zero".to_string(),
            ));
        }
        if !options.temperature.is_finite() || options.temperature < 0.0 {
            return Err(ServiceError::Configuration(format!(
                "GPU MoE inference temperature must be finite and non-negative; got {}",
                options.temperature
            )));
        }
        if options.top_k == Some(0) {
            return Err(ServiceError::Configuration(
                "GPU MoE inference top_k must be at least 1 when supplied".to_string(),
            ));
        }
        if let Some(top_p) = options.top_p {
            if !top_p.is_finite() || top_p <= 0.0 || top_p > 1.0 {
                return Err(ServiceError::Configuration(format!(
                    "GPU MoE inference top_p must be finite and in (0, 1]; got {top_p}"
                )));
            }
        }
        if let Some(count) = prompt_token_count {
            if count == 0 {
                return Err(ServiceError::Configuration(
                    "GPU MoE inference prompt must contain at least one token".to_string(),
                ));
            }
            if count >= self.plan.effective.context_tokens as usize {
                return Err(ServiceError::Configuration(format!(
                    "GPU MoE inference prompt has {} tokens but planned context is {}",
                    count, self.plan.effective.context_tokens
                )));
            }
        }
        Ok(())
    }

    fn validate_bounded_cpu_generation(
        &self,
        options: &GenerationOptions,
        prompt_token_count: Option<usize>,
    ) -> Result<(), ServiceError> {
        crate::bounded_cpu::validate_bounded_cpu_inference_plan(
            &self.plan,
            self.bounded_cpu_policy.as_ref(),
        )
        .map_err(ServiceError::UnsupportedExecution)?;
        if options.max_tokens == 0 {
            return Err(ServiceError::Configuration(
                "bounded CPU inference requires max_tokens greater than zero".to_string(),
            ));
        }
        if options.temperature != 0.0
            || !options.temperature.is_finite()
            || options.top_k.is_some()
            || options.top_p.is_some()
        {
            return Err(ServiceError::Configuration(
                "bounded CPU inference is greedy-only: temperature must be 0 and top-k/top-p unset"
                    .to_string(),
            ));
        }
        if let Some(count) = prompt_token_count {
            if count == 0 {
                return Err(ServiceError::Configuration(
                    "bounded CPU inference prompt must contain at least one token".to_string(),
                ));
            }
            if count >= self.plan.effective.context_tokens as usize {
                return Err(ServiceError::Configuration(format!(
                    "bounded CPU inference prompt has {} tokens but planned context is {}",
                    count, self.plan.effective.context_tokens
                )));
            }
        }
        Ok(())
    }

    /// Reject execution entry points when the resolved architecture is not
    /// validated for inference/decode. Model load, context construction and
    /// tokenizer availability remain usable at their own stages.
    fn ensure_inference_execution_supported(&self) -> Result<(), ServiceError> {
        let architecture = self
            .plan
            .architecture
            .as_ref()
            .and_then(|architecture| architecture.architecture.as_deref())
            .ok_or_else(|| {
                ServiceError::UnsupportedExecution(
                    "plan architecture metadata is unavailable; inference execution eligibility is unestablished"
                        .to_string(),
                )
            })?;
        crate::support::ensure_forgecore_inference_supported(architecture)
            .map_err(ServiceError::UnsupportedExecution)
    }

    fn eos_token_id(&self) -> Option<u32> {
        self.provider_tokenizer_info
            .as_ref()
            .and_then(|info| info.eos_id)
            .or_else(|| {
                self.tokenizer
                    .as_ref()
                    .and_then(|tokenizer| tokenizer.eos_id)
            })
    }

    /// Structured bounded CPU execution contract derived from the resolved
    /// plan and the staged architecture capability registry. It states what is
    /// validated and what remains unavailable; it does not authorize inference.
    pub fn bounded_cpu_service_contract(&self) -> BoundedCpuServiceContract {
        let architecture = self
            .plan
            .architecture
            .as_ref()
            .and_then(|architecture| architecture.architecture.clone());
        let capability = architecture
            .as_deref()
            .and_then(crate::support::architecture_capability);
        let metadata_validation = match architecture.as_deref() {
            Some("nemochonk") => self
                .plan
                .architecture
                .as_ref()
                .and_then(|metadata| {
                    crate::kv_intel::architecture::HybridStateLayout::from_architecture(metadata)
                        .ok()
                        .flatten()
                })
                .is_some(),
            Some(_) => capability.is_some_and(|entry| entry.metadata_validation.is_supported()),
            None => false,
        };
        let (general_supported, general_reason) = match architecture.as_deref() {
            Some(name) => match crate::support::ensure_forgecore_inference_supported(name) {
                Ok(()) => (true, None),
                Err(reason) => (false, Some(reason)),
            },
            None => (
                false,
                Some(
                    "plan architecture metadata is unavailable; inference execution eligibility is unestablished"
                        .to_string(),
                ),
            ),
        };
        let bounded_result = crate::bounded_cpu::validate_bounded_cpu_inference_plan(
            &self.plan,
            self.bounded_cpu_policy.as_ref(),
        );
        let bounded_cpu_inference_supported = bounded_result.is_ok();
        let gpu_result = crate::gpu_execution::validate_gpu_execution_plan(
            &self.plan,
            self.gpu_execution_policy.as_ref(),
        );
        let gpu_inference_supported = gpu_result.is_ok();
        let inference_execution_supported =
            general_supported || bounded_cpu_inference_supported || gpu_inference_supported;
        let inference_execution_reason = if inference_execution_supported {
            None
        } else {
            general_reason
        };
        let tokenizer_contract = capability.map(|entry| entry.tokenizer.to_string());
        let tokenizer_available =
            capability.is_some_and(|entry| entry.forgecore_tokenizer.is_supported());
        let capacity_stage = if general_supported {
            "inference-execution-validated".to_string()
        } else if gpu_inference_supported {
            "gpu-moe-execution-validated (partial-offload/expert-residency/single-sequence)"
                .to_string()
        } else if bounded_cpu_inference_supported {
            "bounded-cpu-inference-validated (greedy/single-sequence/file-backed)".to_string()
        } else if tokenizer_available {
            "metadata/load/context/tokenizer-validated; inference-execution-not-validated"
                .to_string()
        } else if metadata_validation {
            "metadata-validated; load/context/tokenizer/inference-not-validated".to_string()
        } else {
            "metadata-validation-unestablished; execution-not-validated".to_string()
        };
        let mut notes = vec![
            "CPU-only bounded contract: zero GPU layers, CPU device, mmap-no-prefetch, CPU repacking disabled, single sequence".to_string(),
            "model load/context/tokenizer availability does not imply inference/decode support".to_string(),
            "decode-time buffer delta, per-step logits copies and sampler workspace are unmeasured; admission compute/runtime allowances are static planning estimates, not decode measurements".to_string(),
            "safe stop: reject on admission/effective-config/residency failure; during bounded CPU/N3 execution, stop on resource guard breach, non-finite logits, decoder/error failure or incomplete cleanup".to_string(),
        ];
        if bounded_cpu_inference_supported && !general_supported {
            notes.push(
                "bounded CPU inference fallback is available only with an attached BoundedCpuPolicy: CPU-only, mmap-no-prefetch, no repack, single sequence, batch=1, greedy requests; general/GPU inference is not promoted".to_string(),
            );
        }
        if gpu_inference_supported && !general_supported {
            notes.push(
                "GPU/MoE execution is available only with an attached GpuExecutionPolicy: partial GPU layer offload, actual-device-memory admission, callback-scoped expert residency with bounded provider async H2D transfers, single sequence; full-GPU/general inference is not promoted"
                    .to_string(),
            );
        }
        if let Some(reason) = bounded_result.err() {
            if !general_supported && !bounded_cpu_inference_supported && !gpu_inference_supported {
                notes.push(format!("bounded CPU inference unavailable: {reason}"));
            }
        }
        if let Some(reason) = gpu_result.err() {
            if !general_supported && !gpu_inference_supported && !bounded_cpu_inference_supported {
                notes.push(format!("GPU execution unavailable: {reason}"));
            }
        }
        if let Some(policy) = self.bounded_cpu_policy.as_ref() {
            notes.push(format!(
                "bounded policy: max_context_tokens={} max_sequences={} max_host_utilization_bps={} safety_headroom_bytes={}",
                policy.max_context_tokens,
                policy.max_sequences,
                policy.max_host_utilization_bps,
                policy.safety_headroom_bytes
            ));
        }
        BoundedCpuServiceContract {
            schema_version: 1,
            architecture,
            architecture_registered: capability.is_some(),
            metadata_validation,
            inference_execution_supported,
            inference_execution_reason,
            capacity_stage,
            policy: self.bounded_cpu_policy.clone(),
            execution_mode: format!("{:?}", self.plan.effective.execution_mode),
            backend: self.plan.effective.backend.clone(),
            device_id: self.plan.effective.device_id.clone(),
            gpu_layers: self.plan.effective.gpu_layers,
            load_mode: self.plan.effective.load_mode.clone(),
            weight_repacking: self.plan.effective.weight_repacking,
            context_tokens: self.plan.effective.context_tokens,
            batch_tokens: self.plan.effective.batch_tokens,
            ubatch_tokens: self.plan.effective.ubatch_tokens,
            sequence_max: self.plan.effective.sequence_max,
            threads: self.plan.effective.threads,
            threads_batch: self.plan.effective.threads_batch,
            kv_type_k: self.plan.effective.kv_type_k.clone(),
            kv_type_v: self.plan.effective.kv_type_v.clone(),
            flash_attn: self.plan.effective.flash_attn.clone(),
            offload_kqv: self.plan.effective.offload_kqv,
            op_offload: self.plan.effective.op_offload,
            tokenizer_contract: tokenizer_contract.clone(),
            tokenizer_available,
            explicit_token_input_available: true,
            text_prompt_input_requires_validated_inference: !inference_execution_supported,
            cooperative_cancellation_available: inference_execution_supported,
            notes,
        }
    }

    pub fn gpu_execution_service_contract(&self) -> GpuExecutionContract {
        let architecture = self
            .plan
            .architecture
            .as_ref()
            .and_then(|architecture| architecture.architecture.clone());
        let capability = architecture
            .as_deref()
            .and_then(crate::support::architecture_capability);
        let metadata_validation = match architecture.as_deref() {
            Some("nemochonk") => self
                .plan
                .architecture
                .as_ref()
                .and_then(|metadata| {
                    crate::kv_intel::architecture::HybridStateLayout::from_architecture(metadata)
                        .ok()
                        .flatten()
                })
                .is_some(),
            Some(_) => capability.is_some_and(|entry| entry.metadata_validation.is_supported()),
            None => false,
        };
        let (general_supported, general_reason) = match architecture.as_deref() {
            Some(name) => match crate::support::ensure_forgecore_inference_supported(name) {
                Ok(()) => (true, None),
                Err(reason) => (false, Some(reason)),
            },
            None => (
                false,
                Some(
                    "plan architecture metadata is unavailable; inference execution eligibility is unestablished"
                        .to_string(),
                ),
            ),
        };
        let gpu_result = crate::gpu_execution::validate_gpu_execution_plan(
            &self.plan,
            self.gpu_execution_policy.as_ref(),
        );
        let gpu_supported = gpu_result.is_ok();
        let bounded_supported = crate::bounded_cpu::validate_bounded_cpu_inference_plan(
            &self.plan,
            self.bounded_cpu_policy.as_ref(),
        )
        .is_ok();
        let inference_execution_supported = general_supported || bounded_supported || gpu_supported;
        let tokenizer_contract = capability.map(|entry| entry.tokenizer.to_string());
        let tokenizer_available =
            capability.is_some_and(|entry| entry.forgecore_tokenizer.is_supported());
        let capacity_stage = if general_supported {
            "inference-execution-validated".to_string()
        } else if gpu_supported {
            "gpu-moe-execution-validated (partial-offload/expert-residency/single-sequence)"
                .to_string()
        } else if bounded_supported {
            "bounded-cpu-inference-validated (greedy/single-sequence/file-backed)".to_string()
        } else if tokenizer_available {
            "metadata/load/context/tokenizer-validated; inference-execution-not-validated"
                .to_string()
        } else {
            "metadata-validation-unestablished; execution-not-validated".to_string()
        };
        let mut notes = vec![
            "GPU contract: partial CUDA layer offload with explicit actual-device-memory admission; CPU-resident layers remain file-backed".to_string(),
            "single sequence with batch/ubatch bounded by host-resident MoE cache geometry, greedy or temperature/top-k/top-p sampled generation; measured host/device residency and native placement readback are recorded after load/context".to_string(),
            "safe stop: reject on admission, placement mismatch, exceeded observed native device/host memory, expert residency verification/setup failure, non-finite logits or incomplete cleanup".to_string(),
        ];
        match self
            .gpu_execution_policy
            .as_ref()
            .map(|policy| policy.expert_residency_strategy)
        {
            Some(GpuExpertResidencyStrategy::HostResidentMoeCache) => notes.insert(
                1,
                "routed expert tensors of GPU-offloaded layers are placed in host file-backed memory via generic tensor buffer overrides; the native context runs a bounded device MoE cache (moe_cache_size) and no full routed-expert copy is materialized in device model memory; no transfer/compute overlap is claimed".to_string(),
            ),
            Some(GpuExpertResidencyStrategy::DeviceModelExternalResidency) => notes.insert(
                1,
                "routed experts are demanded by native MoE execution through the callbacks at ffn_moe_topk/ffn_moe_out; provider-owned async H2D jobs complete before registration/binding; no transfer/compute overlap is claimed".to_string(),
            ),
            None => {}
        }
        if gpu_supported && !general_supported {
            notes.push(
                "GPU/MoE execution is available only through the attached GpuExecutionPolicy contract; general/full-GPU execution is not promoted".to_string(),
            );
        }
        if let Some(reason) = gpu_result.err() {
            if !general_supported && !gpu_supported {
                notes.push(format!("GPU execution unavailable: {reason}"));
            }
        }
        if let Some(policy) = self.gpu_execution_policy.as_ref() {
            notes.push(format!(
                "GPU policy: safety_headroom_bytes={} expert_device_budget_bytes={} expert_host_cache_bytes={} expert_host_staging_bytes={} host_runtime_allowance_bytes={} context_compute_allowance_bytes={} max_pending_expert_transfers={} require_expert_residency={} expert_residency_strategy={} moe_cache_bytes={} moe_cache_cpu_share={} layer_selection_mode={}",
                policy.safety_headroom_bytes,
                policy.expert_device_budget_bytes,
                policy.expert_host_cache_bytes,
                policy.expert_host_staging_bytes,
                policy.host_runtime_allowance_bytes,
                policy.context_compute_allowance_bytes,
                policy.max_pending_expert_transfers,
                policy.require_expert_residency,
                policy.expert_residency_strategy.label(),
                policy.moe_cache_bytes,
                policy.moe_cache_cpu_share,
                policy.layer_selection_mode.label()
            ));
        }
        GpuExecutionContract {
            schema_version: 1,
            architecture,
            architecture_registered: capability.is_some(),
            metadata_validation,
            inference_execution_supported,
            inference_execution_reason: if inference_execution_supported {
                None
            } else {
                general_reason
            },
            capacity_stage,
            policy: self.gpu_execution_policy.clone(),
            execution_mode: format!("{:?}", self.plan.effective.execution_mode),
            backend: self.plan.effective.backend.clone(),
            device_id: self.plan.effective.device_id.clone(),
            gpu_layers: self.plan.effective.gpu_layers,
            load_mode: self.plan.effective.load_mode.clone(),
            weight_repacking: self.plan.effective.weight_repacking,
            context_tokens: self.plan.effective.context_tokens,
            batch_tokens: self.plan.effective.batch_tokens,
            ubatch_tokens: self.plan.effective.ubatch_tokens,
            sequence_max: self.plan.effective.sequence_max,
            threads: self.plan.effective.threads,
            threads_batch: self.plan.effective.threads_batch,
            kv_type_k: self.plan.effective.kv_type_k.clone(),
            kv_type_v: self.plan.effective.kv_type_v.clone(),
            flash_attn: self.plan.effective.flash_attn.clone(),
            offload_kqv: self.plan.effective.offload_kqv,
            op_offload: self.plan.effective.op_offload,
            tokenizer_contract,
            tokenizer_available,
            explicit_token_input_available: true,
            text_prompt_input_requires_validated_inference: !inference_execution_supported,
            cooperative_cancellation_available: inference_execution_supported,
            admission: self.gpu_execution_admission.clone(),
            residency: self.current_gpu_execution_residency(),
            notes,
        }
    }

    pub fn current_gpu_execution_residency(&self) -> Option<GpuExecutionResidencyReport> {
        let mut report = self.gpu_execution_residency.clone()?;
        if let Some(bridge) = self.cuda_dynamic_expert_boundary.as_ref() {
            report.dynamic_expert_stats = serde_json::to_value(bridge.stats()).ok();
            report.dynamic_expert_callback_uploads = bridge
                .snapshot()
                .ok()
                .and_then(|snapshot| serde_json::to_value(snapshot.callback_uploads).ok());
        }
        Some(report)
    }

    /// Resource facts copied from existing RAMforge policies and observations
    /// for resource-aware request scheduling. This does not create a budget or
    /// allocate memory; it lets the scheduler observe host availability and
    /// derive request bounds without borrowing the service during execution.
    pub fn scheduler_resource_context(&self) -> SchedulerResourceContext {
        let bounded_cpu_min_host_available_bytes = self
            .bounded_cpu_policy
            .as_ref()
            .map(|_| crate::n3_experiment::N3_AVAILABLE_MEMORY_STOP_BYTES);
        let bounded_cpu_anonymous_cap_bytes = self
            .bounded_cpu_admission
            .as_ref()
            .and_then(|decision| decision.host_anonymous_required_bytes)
            .map(|bytes| bytes.saturating_mul(9) / 10);
        let host_floor_bytes = bounded_cpu_min_host_available_bytes.unwrap_or(0);
        let device = self.scheduler_device_resource_context();
        let mut source_notes = vec![
            "host availability is sampled from the existing generation resource snapshot".to_string(),
            "scheduler reservations are logical claims derived from request guards; they do not own native memory".to_string(),
        ];
        if device.is_none()
            && self.plan.effective.execution_mode != crate::runtime_plan::ExecutionMode::Cpu
        {
            source_notes.push(
                "no device admission/budget observation is available; requests declaring device bytes fail closed"
                    .to_string(),
            );
        }
        SchedulerResourceContext {
            host_floor_bytes,
            bounded_cpu_anonymous_cap_bytes,
            bounded_cpu_min_host_available_bytes,
            device,
            source_notes,
        }
    }

    fn scheduler_device_resource_context(&self) -> Option<SchedulerResourceDeviceContext> {
        if self.plan.effective.execution_mode == crate::runtime_plan::ExecutionMode::Cpu {
            return None;
        }
        let admission = self.gpu_execution_admission.as_ref()?;
        let capacity_bytes = admission.device_total_bytes;
        let observed_native_bytes = self
            .current_gpu_execution_residency()
            .map(|residency| residency.observed_gpu_total_bytes)
            .unwrap_or(0);
        let mut budget_bytes = 0u64;
        let mut budgets_known = true;
        if let Some(attachment) = self.cuda_paged_kv.as_ref() {
            match attachment.manager.budget().snapshot() {
                Ok(snapshot) => {
                    budget_bytes = budget_bytes.saturating_add(snapshot.used_bytes);
                }
                Err(_) => budgets_known = false,
            }
        }
        if let Some(bridge) = self.cuda_dynamic_expert_boundary.as_ref() {
            match bridge.device_budget().snapshot() {
                Ok(snapshot) => {
                    budget_bytes = budget_bytes.saturating_add(snapshot.used_bytes);
                }
                Err(_) => budgets_known = false,
            }
        }
        let available_bytes = if budgets_known {
            admission
                .device_free_bytes
                .map(|free| free.saturating_sub(observed_native_bytes.saturating_add(budget_bytes)))
        } else {
            None
        };
        Some(SchedulerResourceDeviceContext {
            domain: MemoryDomain::Device(admission.device_id.clone()),
            capacity_bytes,
            available_bytes,
            floor_bytes: 0,
            source: "GPU execution admission free bytes at load minus post-load observed native buffers and RAMforge DeviceMemoryBudget usage"
                .to_string(),
            notes: vec![
                "device availability is derived from existing admission/residency/budget state, not a live external-process probe"
                    .to_string(),
                "native model/context/compute allocation remains forgeCORE-owned and is reported separately"
                    .to_string(),
            ],
        })
    }

    pub fn last_unload_report(&self) -> Option<&ServiceUnloadReport> {
        self.last_unload_report.as_ref()
    }

    pub fn state(&self) -> ServiceState {
        self.state
    }

    /// Enable explicit graph-integrated staging for the listed layers.
    /// This is separate from normal CPU/GPU plan modes and never falls back.
    pub fn with_staged_layers(self, layers: Vec<u32>) -> Self {
        self.with_staging_request(StagingRequest {
            layers,
            ..StagingRequest::default()
        })
    }

    pub fn with_staging_pool_limit(mut self, bytes: u64) -> Self {
        self.staging_pool_limit_bytes = bytes;
        self
    }

    pub fn with_staging_standby_limit(mut self, bytes: u64) -> Self {
        self.staging_standby_limit_bytes = bytes;
        self
    }

    pub fn with_selection_policy(mut self, policy: crate::staging_plan::SelectionPolicy) -> Self {
        self.selection_policy = policy;
        self
    }

    pub fn with_host_staging(
        mut self,
        mode: HostStagingMode,
        batching: ReadBatching,
        pinned_pool_bytes: u64,
    ) -> Self {
        self.host_staging_mode = mode;
        self.read_batching = batching;
        self.pinned_pool = PinnedPool::new(pinned_pool_bytes);
        self
    }

    pub fn with_async_host_read(mut self, enabled: bool) -> Self {
        self.host_read_async = enabled;
        self
    }

    pub fn with_partial_residency(mut self, enabled: bool) -> Self {
        self.partial_residency = enabled;
        self
    }

    pub fn with_storage_pipeline(mut self, concurrency: usize, max_outstanding_bytes: u64) -> Self {
        self.storage_concurrency = concurrency.max(1);
        self.storage_max_outstanding_bytes = max_outstanding_bytes;
        self
    }

    /// Build a plan without mutating residency or touching CUDA state.
    pub fn preview_staging_plan(
        &self,
        request: StagingRequest,
    ) -> Result<StagingPlan, ServiceError> {
        let registry = crate::DeviceRegistry::discover();
        let session = self
            .session
            .as_ref()
            .ok_or_else(|| ServiceError::InvalidState {
                expected: "context ready".to_string(),
                actual: self.state,
            })?;
        self.build_staging_plan_for(session, &registry, &request)
    }

    pub fn with_staging_request(mut self, mut request: StagingRequest) -> Self {
        request.layers.sort_unstable();
        request.layers.dedup();
        self.staged_layers = request.layers.clone();
        self.staging_request = request;
        self
    }

    /// Enable greedy speculative decoding with a compatible local draft.
    pub fn with_speculative_draft(
        mut self,
        path: PathBuf,
        draft_tokens: u32,
        draft_threads: u32,
    ) -> Self {
        self.draft_path = Some(path);
        self.draft_tokens = draft_tokens;
        self.draft_threads = draft_threads;
        self
    }

    /// Adapt the draft length between verification rounds from measured
    /// acceptance. `min_draft_tokens` is clamped to the configured maximum.
    /// The target maximum remains the value passed to
    /// [`Self::with_speculative_draft`].
    pub fn with_adaptive_speculation(mut self, min_draft_tokens: u32) -> Self {
        self.adaptive_speculation = true;
        self.min_draft_tokens = min_draft_tokens.max(1);
        self
    }

    /// Reuse the resident KV prefix between requests with a common prompt
    /// prefix. This is opt-in because it changes how much prefill a request
    /// performs and therefore must be part of the benchmark identity.
    pub fn with_prefix_reuse(mut self, enabled: bool) -> Self {
        self.prefix_reuse = enabled;
        self
    }

    /// Attach an externally owned bounded native KV state cache. The cache can
    /// be shared across services/contexts over the same model geometry and is
    /// charged to its own `SharedMemoryBudget`.
    pub fn with_native_kv_state_cache(mut self, cache: Arc<NativeKvStateCache>) -> Self {
        self.native_kv_cache = Some(cache);
        self
    }

    /// Create and attach a bounded native KV state cache backed by a
    /// `SharedMemoryBudget` whose capacity is `config.max_bytes`.
    pub fn with_native_kv_cache(
        mut self,
        config: NativeKvStateConfig,
    ) -> Result<Self, ServiceError> {
        let budget = Arc::new(
            SharedMemoryBudget::new(config.max_bytes)
                .map_err(|error| ServiceError::Configuration(error.to_string()))?,
        );
        let cache = NativeKvStateCache::new(config, budget)
            .map_err(|error| ServiceError::Configuration(error.to_string()))?;
        self.native_kv_cache = Some(Arc::new(cache));
        Ok(self)
    }

    /// Attach the fail-closed bounded CPU contract to this service.
    ///
    /// The policy is evaluated before tokenizer/native model allocations and
    /// again before context creation. Incompatible features such as GPU
    /// placement, repacking, prefetching, callbacks, paged KV, staging,
    /// speculative drafts or native KV snapshot caches are rejected before
    /// native work.
    pub fn with_bounded_cpu(mut self, policy: BoundedCpuPolicy) -> Result<Self, ServiceError> {
        policy.validate().map_err(ServiceError::Configuration)?;
        self.bounded_cpu_policy = Some(policy);
        Ok(self)
    }

    pub fn bounded_cpu_policy(&self) -> Option<&BoundedCpuPolicy> {
        self.bounded_cpu_policy.as_ref()
    }

    /// Last bounded-CPU admission decision, including typed rejection details.
    pub fn bounded_cpu_admission(&self) -> Option<&BoundedCpuAdmissionDecision> {
        self.bounded_cpu_admission.as_ref()
    }

    /// Last post-load native tensor-residency verification for the bounded path.
    pub fn bounded_cpu_residency(&self) -> Option<&BoundedCpuResidencyReport> {
        self.bounded_cpu_residency.as_ref()
    }

    /// Attach the fail-closed GPU/MoE execution contract to this service.
    pub fn with_gpu_execution(mut self, policy: GpuExecutionPolicy) -> Result<Self, ServiceError> {
        policy.validate().map_err(ServiceError::Configuration)?;
        self.gpu_execution_policy = Some(policy);
        Ok(self)
    }

    /// Enable request-bounded adaptive native context sizing for GPU
    /// host-resident automatic MoE cache serving. When the planned context is
    /// larger than the minimum native hybrid granularity, the active context is
    /// sized to request needs (rounded up, bounded by the planned maximum) so
    /// unused KV/state memory can fund the same-placement MoE working-set
    /// cache; requests needing a larger context recreate it on demand.
    pub fn with_adaptive_gpu_context(mut self) -> Self {
        self.adaptive_gpu_context_enabled = true;
        self
    }

    pub fn gpu_execution_policy(&self) -> Option<&GpuExecutionPolicy> {
        self.gpu_execution_policy.as_ref()
    }

    pub fn gpu_execution_admission(&self) -> Option<&GpuExecutionAdmissionDecision> {
        self.gpu_execution_admission.as_ref()
    }

    pub fn gpu_execution_residency(&self) -> Option<&GpuExecutionResidencyReport> {
        self.gpu_execution_residency.as_ref()
    }

    /// Adapter-boundary native decode-batch call counters for the current
    /// session (successes, failures). `None` when no context/session exists.
    pub fn native_decode_statistics(&self) -> Option<(u64, u64)> {
        self.session
            .as_ref()
            .map(ForgeCoreSession::decode_statistics)
    }

    /// Provider context lifetime identifiers `(context_id, execution_generation)`
    /// for the current native context, when available.
    pub fn session_lifetime_observation(&self) -> Option<(u64, u64)> {
        self.session
            .as_ref()
            .and_then(|session| session.lifetime_state().ok())
            .map(|state| (state.context_id, state.execution_generation))
    }

    pub fn native_kv_state_cache(&self) -> Option<&Arc<NativeKvStateCache>> {
        self.native_kv_cache.as_ref()
    }

    /// Compatibility key for explicit native KV checkpoints on the live
    /// context. `None` when no context exists.
    pub(crate) fn native_kv_context_key(&self) -> Option<NativeKvContextKey> {
        self.session.as_ref().map(NativeKvContextKey::from_session)
    }

    /// Return a fail-closed reason when explicit native KV checkpoint
    /// operations are unavailable on this service configuration. Context
    /// readiness itself is checked by the session layer at operation time.
    pub(crate) fn native_kv_checkpoint_unsupported_reason(&self) -> Option<String> {
        if self.cuda_paged_kv_config.is_some()
            || self
                .session
                .as_ref()
                .is_some_and(ForgeCoreSession::provider_owned_paged_kv_active)
        {
            return Some(
                "native KV checkpoints are unsupported while provider-owned CUDA paged-KV is active: generic state snapshot/export/import is rejected by forgeCORE"
                    .to_string(),
            );
        }
        if !self.prefix_reuse {
            return Some(
                "native KV checkpoint restore requires service prefix reuse to be enabled"
                    .to_string(),
            );
        }
        None
    }

    /// Export one explicit native sequence-state checkpoint into a session-
    /// owned bounded cache. The caller supplies the exact resident token
    /// sequence validated by session lifecycle rules.
    pub(crate) fn store_native_kv_checkpoint(
        &mut self,
        cache: &NativeKvStateCache,
        tokens: &[u32],
    ) -> Result<NativeKvStateStoreReport, NativeKvStateError> {
        let Some(session) = self.session.as_mut() else {
            return Err(NativeKvStateError::InvalidConfig(
                "context is not ready for native KV checkpoint export".to_string(),
            ));
        };
        cache.store_from_session(session, 0, tokens)
    }

    /// Restore one explicit native sequence-state checkpoint into sequence 0,
    /// replacing current contiguous KV and installing the exact checkpoint
    /// token sequence as the active reusable prefix. Failures clear KV when
    /// possible; a failed post-import clear marks the service failed so the
    /// session must reset/replace the context before further work.
    pub(crate) fn restore_native_kv_checkpoint(
        &mut self,
        cache: &NativeKvStateCache,
        entry_id: NativeKvStateId,
        expected_tokens: &[u32],
    ) -> Result<NativeKvStateRestoreReport, NativeKvStateError> {
        let prefix_reuse = self.prefix_reuse;
        let prefix_key = self.prefix_key();
        let mut failed = false;
        let result = (|| -> Result<NativeKvStateRestoreReport, NativeKvStateError> {
            let Some(session) = self.session.as_mut() else {
                return Err(NativeKvStateError::InvalidConfig(
                    "context is not ready for native KV checkpoint restore".to_string(),
                ));
            };
            let lease = cache.lease_entry(entry_id)?;
            if lease.tokens() != expected_tokens {
                return Err(NativeKvStateError::UnknownEntry(entry_id));
            }
            let context_key = NativeKvContextKey::from_session(session);
            let restored_tokens = u32::try_from(lease.prefix_tokens()).unwrap_or(u32::MAX);
            let imported_bytes = lease.snapshot_bytes();
            if let Err(error) = session.try_clear_kv() {
                drop(lease);
                failed = true;
                return Err(NativeKvStateError::ForgeCore(error));
            }
            let import_result = session.import_seq_state(0, lease.snapshot());
            drop(lease);
            match import_result {
                Ok(()) => {
                    if let Err(error) = cache.record_restore(true, u64::from(restored_tokens)) {
                        if session.try_clear_kv().is_err() {
                            failed = true;
                        }
                        return Err(error);
                    }
                    Ok(NativeKvStateRestoreReport {
                        schema_version: crate::native_kv_state::NATIVE_KV_STATE_SCHEMA_VERSION,
                        entry_id,
                        context_key,
                        restored_tokens,
                        imported_bytes,
                    })
                }
                Err(error) => {
                    let clear_result = session.try_clear_kv();
                    let _ = cache.record_restore(false, 0);
                    failed = clear_result.is_err();
                    match clear_result {
                        Ok(()) => Err(error.into()),
                        Err(clear_error) => Err(NativeKvStateError::ForgeCore(
                            crate::forgecore::ForgeCoreAdapterError::State(format!(
                                "{error}; KV clear after failed native KV checkpoint restore also failed: {clear_error}"
                            )),
                        )),
                    }
                }
            }
        })();
        match &result {
            Ok(_) => {
                self.prefix_cache = if prefix_reuse {
                    Some(PrefixCache {
                        key: prefix_key,
                        tokens: expected_tokens.to_vec(),
                    })
                } else {
                    None
                };
                self.state = ServiceState::Ready;
            }
            Err(_) => {
                self.prefix_cache = None;
                self.state = if failed {
                    ServiceState::Failed
                } else {
                    ServiceState::Ready
                };
            }
        }
        result
    }

    /// Opt into forgeCORE R12.4 model-level CUDA paged-KV execution.
    ///
    /// This is an explicit, fail-closed execution choice: without this
    /// attachment the service keeps the existing contiguous-KV behavior
    /// unchanged. R11.6 contiguous native KV snapshots cannot be combined with
    /// this path; that conflict is rejected rather than silently resolved.
    pub fn with_cuda_paged_kv(mut self, config: CudaPagedKvConfig) -> Result<Self, ServiceError> {
        config.validate().map_err(cuda_paged_kv_service_error)?;
        if self.native_kv_cache.is_some() {
            return Err(ServiceError::Configuration(
                "cannot combine R11.6 contiguous native KV snapshot cache with R12.4 CUDA paged KV"
                    .to_string(),
            ));
        }
        self.cuda_paged_kv_config = Some(config);
        Ok(self)
    }

    pub fn cuda_paged_kv_config(&self) -> Option<&CudaPagedKvConfig> {
        self.cuda_paged_kv_config.as_ref()
    }

    pub fn cuda_paged_kv_enabled(&self) -> bool {
        self.cuda_paged_kv_config.is_some()
    }

    pub fn cuda_paged_kv_attached(&self) -> bool {
        self.cuda_paged_kv.is_some()
    }

    pub fn cuda_paged_kv_snapshot(&self) -> Result<Option<CudaPagedKvSnapshot>, ServiceError> {
        let Some(attachment) = self.cuda_paged_kv.as_ref() else {
            return Ok(None);
        };
        attachment
            .snapshot(self.session.as_ref())
            .map(Some)
            .map_err(cuda_paged_kv_service_error)
    }

    pub fn cuda_paged_kv_runtime_report(
        &self,
    ) -> Result<Option<R12GpuRuntimeReport>, ServiceError> {
        let Some(attachment) = self.cuda_paged_kv.as_ref() else {
            return Ok(None);
        };
        attachment
            .runtime_report()
            .map(Some)
            .map_err(cuda_paged_kv_service_error)
    }

    /// Return the R12.4 native procedure probe captured when the live R12.0
    /// runtime was initialized. Without a live attachment this stays absent;
    /// read-only diagnostics never trigger a new native probe.
    pub fn cuda_paged_kv_probe(&self) -> Option<R12PagedKvProbeResult> {
        self.cuda_paged_kv.as_ref()?;
        self.cuda_paged_kv_capability
            .as_ref()
            .and_then(|assessment| assessment.probe_result.clone())
    }

    /// Explicitly unbind/release all paged-KV sequences/blocks, verify zero
    /// native/budget residue and shut down the attached R12.0 runtime.
    pub fn cuda_paged_kv_cleanup(
        &mut self,
    ) -> Result<Option<CudaPagedKvCleanupReport>, ServiceError> {
        self.cleanup_cuda_paged_kv_attachment()
    }

    /// Attach an optional host SharedMemoryBudget so combined diagnostics can
    /// show the separate host and device ledgers together. Host capacity and
    /// device VRAM capacity remain independent; no bytes move between them.
    pub fn with_cuda_paged_kv_host_budget(mut self, budget: Arc<SharedMemoryBudget>) -> Self {
        self.cuda_paged_kv_host_budget = Some(budget);
        self
    }

    pub fn cuda_paged_kv_operational_snapshot(&self) -> GpuOperationalSnapshot {
        self.cuda_paged_kv_operational.snapshot()
    }

    pub fn cuda_paged_kv_capability_assessment(&self) -> Option<GpuCapabilityAssessment> {
        self.cuda_paged_kv_capability.clone()
    }

    pub fn cuda_paged_kv_admission_snapshot(&self) -> GpuAdmissionSnapshot {
        self.cuda_paged_kv_admission.snapshot()
    }

    fn require_cuda_paged_kv_ready(&self, operation: &str) -> Result<(), ServiceError> {
        let state = self.cuda_paged_kv_operational.state();
        if state != GpuOperationalState::Ready {
            let reason = self
                .cuda_paged_kv_operational
                .last_fault()
                .map(|fault| format!("{}: {}", fault.code, fault.message))
                .or_else(|| {
                    self.cuda_paged_kv_operational
                        .last_operation_error()
                        .map(str::to_string)
                })
                .unwrap_or_else(|| format!("operational state is {}", state.label()));
            return Err(ServiceError::Operational(GpuOperationalError::NotReady {
                operation: operation.to_string(),
                state,
                reason,
            }));
        }
        let provider_safety = self.provider_safety_observation();
        if provider_safety.requires_recovery() || provider_safety.requires_process_restart() {
            return Err(ServiceError::Operational(GpuOperationalError::NotReady {
                operation: operation.to_string(),
                state,
                reason: format!(
                    "provider safety requires context recovery/process restart: {}",
                    provider_safety.summary()
                ),
            }));
        }
        if self.cuda_paged_kv.is_none() || self.session.is_none() {
            return Err(ServiceError::Operational(GpuOperationalError::NotReady {
                operation: operation.to_string(),
                state,
                reason: "live CUDA paged-KV attachment/session is unavailable".to_string(),
            }));
        }
        Ok(())
    }

    /// Reject generic contiguous-KV mutation paths while a model-level CUDA
    /// paged-KV session owns sequence/block state. forgeCORE B2 fails closed on
    /// generic `Context::memory()`/state mutations in that mode; RAMforge must
    /// not invoke or silently rely on them.
    fn ensure_generic_kv_mutations_allowed(&self, operation: &str) -> Result<(), ServiceError> {
        let provider_owned = self.cuda_paged_kv_config.is_some()
            || self
                .session
                .as_ref()
                .is_some_and(ForgeCoreSession::provider_owned_paged_kv_active);
        if provider_owned {
            return Err(ServiceError::UnsupportedExecution(format!(
                "{operation} is not supported with provider-owned CUDA paged KV: generic Memory/state mutations are rejected by forgeCORE; use the provider-owned cuda_paged_kv_* sequence APIs"
            )));
        }
        Ok(())
    }

    /// Read-only admission evaluation against the live operational state,
    /// verified capability, device identity, pool and device budget snapshot.
    /// Does not allocate, mutate native state or increment admission counters.
    pub fn cuda_paged_kv_preflight(
        &self,
        request: &GpuPagedKvAdmissionRequest,
    ) -> GpuAdmissionDecision {
        match (self.session.as_ref(), self.cuda_paged_kv.as_ref()) {
            (Some(session), Some(attachment)) => evaluate_gpu_admission_live(
                &self.cuda_paged_kv_operational,
                self.cuda_paged_kv_capability.as_ref(),
                self.cuda_paged_kv_config.as_ref(),
                session,
                attachment,
                request,
            ),
            _ => admission_without_live_state(
                &self.cuda_paged_kv_operational,
                "no live CUDA paged-KV attachment/session".to_string(),
                request,
            ),
        }
    }

    fn admit_cuda_paged_kv_request(
        &mut self,
        request: &GpuPagedKvAdmissionRequest,
    ) -> Result<GpuAdmissionDecision, ServiceError> {
        let decision = self.cuda_paged_kv_preflight(request);
        if !decision.accepted {
            if let Some(rejection) = decision.rejection.as_ref() {
                self.cuda_paged_kv_operational
                    .record_operation_rejection(request.operation().label(), &rejection.message);
            }
        }
        self.cuda_paged_kv_admission
            .record_decision(decision.clone());
        if !decision.accepted {
            return Err(ServiceError::AdmissionRejected(decision));
        }
        Ok(decision)
    }

    /// Explicit recovery attempt for `Degraded`/`Failed` operational states.
    ///
    /// RAMforge recovery only retries verified RAMforge cleanup/shutdown (or
    /// clears a failed initialization with no live attachment) and records its
    /// outcome. forgeCORE exposes no device reset, context recovery or kernel
    /// cancellation API, so this method never claims to restore a healthy
    /// native runtime in place; reinitialization remains an explicit new
    /// initialization request after cleanup reaches `Shutdown`.
    pub fn cuda_paged_kv_recover(&mut self) -> Result<CudaPagedKvRecoveryReport, ServiceError> {
        let from_state = self.cuda_paged_kv_operational.state();
        match from_state {
            GpuOperationalState::Degraded | GpuOperationalState::Failed => {}
            GpuOperationalState::Ready
            | GpuOperationalState::Uninitialized
            | GpuOperationalState::Shutdown => {
                let detail = format!(
                    "recovery not required in operational state {}",
                    from_state.label()
                );
                return Ok(CudaPagedKvRecoveryReport {
                    schema_version: GPU_OPERATIONAL_SCHEMA_VERSION,
                    outcome: GpuRecoveryOutcome {
                        schema_version: GPU_OPERATIONAL_SCHEMA_VERSION,
                        attempt_id: 0,
                        from_state,
                        to_state: from_state,
                        success: true,
                        detail,
                    },
                    cleanup_report: None,
                });
            }
            GpuOperationalState::Initializing
            | GpuOperationalState::Draining
            | GpuOperationalState::CleaningUp => {
                return Err(ServiceError::Operational(
                    GpuOperationalError::RecoveryUnavailable {
                        state: from_state,
                        reason: "recovery cannot run while initialization/cleanup is active"
                            .to_string(),
                    },
                ));
            }
        }
        let attempt_id = self
            .cuda_paged_kv_operational
            .begin_recovery_attempt()
            .map_err(ServiceError::Operational)?;
        let result = orchestrate_paged_kv_cleanup(
            &mut self.cuda_paged_kv_operational,
            &mut self.cuda_paged_kv,
            self.session.as_mut(),
        );
        match result {
            Ok(report) => {
                if let Some(report) = report.as_ref() {
                    self.last_cuda_paged_kv_cleanup = Some(report.clone());
                }
                let detail = format!(
                    "explicit recovery completed verified cleanup/shutdown to state {}; no native device/context reset performed",
                    self.cuda_paged_kv_operational.state().label()
                );
                self.cuda_paged_kv_operational
                    .finish_recovery_attempt(attempt_id, from_state, true, detail);
                let outcome = self
                    .cuda_paged_kv_operational
                    .last_recovery_outcome()
                    .cloned()
                    .ok_or_else(|| {
                        ServiceError::Operational(GpuOperationalError::RecoveryUnavailable {
                            state: self.cuda_paged_kv_operational.state(),
                            reason: "recovery outcome was not recorded".to_string(),
                        })
                    })?;
                Ok(CudaPagedKvRecoveryReport {
                    schema_version: GPU_OPERATIONAL_SCHEMA_VERSION,
                    outcome,
                    cleanup_report: report,
                })
            }
            Err(failure) => {
                if let Some(report) = failure.report.as_ref() {
                    self.last_cuda_paged_kv_cleanup = Some(report.clone());
                }
                let detail = format!(
                    "explicit recovery cleanup failed at stage {}: {}",
                    failure.stage.label(),
                    failure.error
                );
                self.cuda_paged_kv_operational
                    .finish_recovery_attempt(attempt_id, from_state, false, detail);
                Err(ServiceError::Operational(failure.error))
            }
        }
    }

    /// Begin an independent CUDA paged-KV sequence and prefill `prompt_tokens`
    /// through the real native model decode path after RAMforge admission.
    /// Each active sequence owns unique mutable blocks; no prefix sharing or
    /// COW is performed.
    pub fn cuda_paged_kv_begin_sequence(
        &mut self,
        prompt_tokens: &[u32],
        sequence: Option<u32>,
        expected_total_tokens: Option<u32>,
    ) -> Result<CudaPagedKvSequenceReply, ServiceError> {
        if self.state != ServiceState::Ready {
            return Err(ServiceError::InvalidState {
                expected: "ready".to_string(),
                actual: self.state,
            });
        }
        self.ensure_inference_execution_supported()?;
        if prompt_tokens.is_empty() {
            return Err(ServiceError::Configuration(
                "CUDA paged-KV prompt tokens are empty".to_string(),
            ));
        }
        let prompt_len = u32::try_from(prompt_tokens.len())
            .map_err(|_| ServiceError::Configuration("prompt length exceeds u32".to_string()))?;
        let per_sequence_context = self
            .session
            .as_ref()
            .map(ForgeCoreSession::context_length_per_sequence)
            .ok_or_else(|| ServiceError::InvalidState {
                expected: "session ready".to_string(),
                actual: self.state,
            })?;
        let required_tokens = match expected_total_tokens {
            Some(expected) if expected < prompt_len => {
                return Err(ServiceError::Configuration(format!(
                    "expected_total_tokens {expected} is below prompt length {prompt_len}"
                )))
            }
            Some(expected) => expected,
            None => prompt_len,
        };
        if required_tokens > per_sequence_context {
            return Err(ServiceError::Configuration(format!(
                "sequence capacity {required_tokens} exceeds per-sequence context {per_sequence_context}"
            )));
        }
        let request = GpuPagedKvAdmissionRequest::BeginSequence {
            sequence,
            required_tokens,
            device_selector: None,
        };
        self.admit_cuda_paged_kv_request(&request)?;

        let session = self
            .session
            .as_mut()
            .ok_or_else(|| ServiceError::InvalidState {
                expected: "session ready".to_string(),
                actual: self.state,
            })?;
        let attachment = self
            .cuda_paged_kv
            .as_mut()
            .ok_or_else(|| ServiceError::InvalidState {
                expected: "CUDA paged-KV attachment".to_string(),
                actual: self.state,
            })?;
        let sequence = match sequence {
            Some(sequence) => sequence,
            None => match attachment.manager.allocate_sequence_slot(session) {
                Ok(sequence) => sequence,
                Err(error) => {
                    let mapped = cuda_paged_kv_service_error(error);
                    self.cuda_paged_kv_admission
                        .record_boundary_rejection("begin_sequence", &mapped.to_string());
                    self.cuda_paged_kv_operational
                        .record_operation_error("begin_sequence", &mapped.to_string());
                    return Err(mapped);
                }
            },
        };
        let create_result =
            attachment
                .manager
                .create_sequence(session, sequence, required_tokens, 0);
        if let Err(error) = create_result {
            let safety = session.provider_safety_observation();
            let mapped = map_cuda_paged_kv_operation_error(
                &mut self.cuda_paged_kv_operational,
                &mut self.state,
                "begin_sequence",
                error,
                &safety,
            );
            self.cuda_paged_kv_admission
                .record_boundary_rejection("begin_sequence", &mapped.to_string());
            return Err(mapped);
        }
        let logits = match session.decode_sequence_tokens(prompt_tokens, 0, sequence) {
            Ok(logits) => logits,
            Err(error) => {
                let original =
                    format!("CUDA paged KV prompt decode failed on sequence {sequence}: {error}");
                let result = isolate_sequence_failure(
                    &mut self.cuda_paged_kv_operational,
                    &mut attachment.manager,
                    session,
                    sequence,
                    "begin_sequence.prompt_decode",
                    original,
                );
                let safety = session.provider_safety_observation();
                if safety.requires_recovery() || safety.requires_process_restart() {
                    self.state = ServiceState::Failed;
                }
                return Err(result);
            }
        };
        session.synchronize();
        if let Err(error) = attachment
            .manager
            .note_committed_tokens(sequence, prompt_len)
        {
            let original =
                format!("CUDA paged KV prompt bookkeeping failed on sequence {sequence}: {error}");
            let result = isolate_sequence_failure(
                &mut self.cuda_paged_kv_operational,
                &mut attachment.manager,
                session,
                sequence,
                "begin_sequence.bookkeeping",
                original,
            );
            let safety = session.provider_safety_observation();
            if safety.requires_recovery() || safety.requires_process_restart() {
                self.state = ServiceState::Failed;
            }
            return Err(result);
        }
        cuda_paged_kv_reply(&attachment.manager, sequence, logits.values())
    }

    /// Prompt-string convenience wrapper around
    /// [`InferenceService::cuda_paged_kv_begin_sequence`].
    pub fn cuda_paged_kv_begin_sequence_prompt(
        &mut self,
        prompt: &str,
        sequence: Option<u32>,
        expected_total_tokens: Option<u32>,
    ) -> Result<CudaPagedKvSequenceReply, ServiceError> {
        if prompt.is_empty() {
            return Err(ServiceError::Configuration("prompt is empty".to_string()));
        }
        self.ensure_inference_execution_supported()?;
        let tokens = self.encode_prompt_text(prompt)?;
        if tokens.is_empty() {
            return Err(ServiceError::Tokenizer(
                "prompt tokenization produced no tokens".to_string(),
            ));
        }
        self.cuda_paged_kv_begin_sequence(&tokens, sequence, expected_total_tokens)
    }

    /// Decode continuation tokens for one active independent sequence after
    /// admission/preflight. Capacity/budget rejection leaves the sequence valid
    /// at its previous committed length. A native decode failure cancels only
    /// the failing sequence when isolation/consistency verification succeeds;
    /// otherwise the runtime is explicitly degraded and blocks new admissions.
    pub fn cuda_paged_kv_decode_sequence(
        &mut self,
        sequence: u32,
        tokens: &[u32],
    ) -> Result<CudaPagedKvSequenceReply, ServiceError> {
        if self.state != ServiceState::Ready {
            return Err(ServiceError::InvalidState {
                expected: "ready".to_string(),
                actual: self.state,
            });
        }
        if tokens.is_empty() {
            return Err(ServiceError::Configuration(
                "CUDA paged-KV decode tokens are empty".to_string(),
            ));
        }
        self.ensure_inference_execution_supported()?;
        let token_count = u32::try_from(tokens.len())
            .map_err(|_| ServiceError::Configuration("token count exceeds u32".to_string()))?;
        let request = GpuPagedKvAdmissionRequest::DecodeSequence {
            sequence,
            continuation_tokens: token_count,
            device_selector: None,
        };
        self.admit_cuda_paged_kv_request(&request)?;

        let session = self
            .session
            .as_mut()
            .ok_or_else(|| ServiceError::InvalidState {
                expected: "session ready".to_string(),
                actual: self.state,
            })?;
        let attachment = self
            .cuda_paged_kv
            .as_mut()
            .ok_or_else(|| ServiceError::InvalidState {
                expected: "CUDA paged-KV attachment".to_string(),
                actual: self.state,
            })?;
        let committed = match attachment.manager.sequence_committed_tokens(sequence) {
            Ok(committed) => committed,
            Err(error) => {
                let mapped = cuda_paged_kv_service_error(error);
                self.cuda_paged_kv_admission
                    .record_boundary_rejection("decode_sequence", &mapped.to_string());
                self.cuda_paged_kv_operational
                    .record_operation_error("decode_sequence", &mapped.to_string());
                return Err(mapped);
            }
        };
        let total_tokens = committed
            .checked_add(token_count)
            .ok_or_else(|| ServiceError::Configuration("sequence length overflow".to_string()))?;
        let per_sequence_context = session.context_length_per_sequence();
        if total_tokens > per_sequence_context {
            let error = ServiceError::Configuration(format!(
                "sequence {sequence} would reach {total_tokens} tokens, above per-sequence context {per_sequence_context}"
            ));
            self.cuda_paged_kv_admission
                .record_boundary_rejection("decode_sequence", &error.to_string());
            return Err(error);
        }
        let capacity_result =
            attachment
                .manager
                .ensure_sequence_capacity(session, sequence, total_tokens, committed);
        if let Err(error) = capacity_result {
            // Boundary revalidation failed despite accepted preflight. The
            // manager rolled back before native decode and the sequence remains
            // valid at its previous committed length unless provider safety
            // reports retained resources.
            let safety = session.provider_safety_observation();
            let mapped = map_cuda_paged_kv_operation_error(
                &mut self.cuda_paged_kv_operational,
                &mut self.state,
                "decode_sequence",
                error,
                &safety,
            );
            self.cuda_paged_kv_admission
                .record_boundary_rejection("decode_sequence", &mapped.to_string());
            return Err(mapped);
        }
        let decode_positions = (committed..total_tokens).collect::<Vec<_>>();
        let cow_result =
            attachment
                .manager
                .prepare_cow_write(session, sequence, &decode_positions);
        if let Err(error) = cow_result {
            let safety = session.provider_safety_observation();
            let mapped = map_cuda_paged_kv_operation_error(
                &mut self.cuda_paged_kv_operational,
                &mut self.state,
                "decode_sequence.cow",
                error,
                &safety,
            );
            self.cuda_paged_kv_admission
                .record_boundary_rejection("decode_sequence.cow", &mapped.to_string());
            return Err(mapped);
        }
        let logits = match session.decode_sequence_tokens(tokens, committed, sequence) {
            Ok(logits) => logits,
            Err(error) => {
                let original =
                    format!("CUDA paged KV decode failed on sequence {sequence}: {error}");
                let result = isolate_sequence_failure(
                    &mut self.cuda_paged_kv_operational,
                    &mut attachment.manager,
                    session,
                    sequence,
                    "decode_sequence",
                    original,
                );
                let safety = session.provider_safety_observation();
                if safety.requires_recovery() || safety.requires_process_restart() {
                    self.state = ServiceState::Failed;
                }
                return Err(result);
            }
        };
        session.synchronize();
        if let Err(error) = attachment
            .manager
            .note_committed_tokens(sequence, total_tokens)
        {
            let original =
                format!("CUDA paged KV decode bookkeeping failed on sequence {sequence}: {error}");
            let result = isolate_sequence_failure(
                &mut self.cuda_paged_kv_operational,
                &mut attachment.manager,
                session,
                sequence,
                "decode_sequence.bookkeeping",
                original,
            );
            let safety = session.provider_safety_observation();
            if safety.requires_recovery() || safety.requires_process_restart() {
                self.state = ServiceState::Failed;
            }
            return Err(result);
        }
        cuda_paged_kv_reply(&attachment.manager, sequence, logits.values())
    }

    /// Fork one CUDA paged-KV sequence into a new destination sequence,
    /// sharing its block table and committed prefix via forgeCORE R14
    /// `gpu_paged_kv_fork_sequence`. Destination sequence metadata/generation
    /// are independent; write paths prepare copy-on-write before mutating a
    /// shared block.
    pub fn cuda_paged_kv_fork_sequence(
        &mut self,
        source_sequence: u32,
        destination_sequence: Option<u32>,
    ) -> Result<CudaPagedKvSequenceSnapshot, ServiceError> {
        if self.state != ServiceState::Ready {
            return Err(ServiceError::InvalidState {
                expected: "ready".to_string(),
                actual: self.state,
            });
        }
        self.require_cuda_paged_kv_ready("fork_sequence")?;
        let session = self
            .session
            .as_mut()
            .ok_or_else(|| ServiceError::InvalidState {
                expected: "session ready".to_string(),
                actual: self.state,
            })?;
        let attachment = self
            .cuda_paged_kv
            .as_mut()
            .ok_or_else(|| ServiceError::InvalidState {
                expected: "CUDA paged-KV attachment".to_string(),
                actual: self.state,
            })?;
        let destination = match destination_sequence {
            Some(sequence) => sequence,
            None => attachment
                .manager
                .allocate_sequence_slot(session)
                .map_err(cuda_paged_kv_service_error)?,
        };
        let fork_result =
            attachment
                .manager
                .fork_sequence(session, source_sequence, destination);
        match fork_result {
            Ok(snapshot) => Ok(snapshot),
            Err(error) => {
                let safety = session.provider_safety_observation();
                Err(map_cuda_paged_kv_operation_error(
                    &mut self.cuda_paged_kv_operational,
                    &mut self.state,
                    "fork_sequence",
                    error,
                    &safety,
                ))
            }
        }
    }

    /// Prepare transactional COW for positions that will be written on a
    /// (possibly forked) sequence. Shared/immutable blocks are copied natively
    /// D2D through forgeCORE; RAMforge reserves destination blocks under its
    /// VRAM budget and mirrors the committed mapping only on success.
    pub fn cuda_paged_kv_prepare_cow_write(
        &mut self,
        sequence: u32,
        positions: &[u32],
    ) -> Result<CudaPagedKvCowReport, ServiceError> {
        if self.state != ServiceState::Ready {
            return Err(ServiceError::InvalidState {
                expected: "ready".to_string(),
                actual: self.state,
            });
        }
        self.require_cuda_paged_kv_ready("prepare_cow_write")?;
        let session = self
            .session
            .as_mut()
            .ok_or_else(|| ServiceError::InvalidState {
                expected: "session ready".to_string(),
                actual: self.state,
            })?;
        let attachment = self
            .cuda_paged_kv
            .as_mut()
            .ok_or_else(|| ServiceError::InvalidState {
                expected: "CUDA paged-KV attachment".to_string(),
                actual: self.state,
            })?;
        let cow_result =
            attachment
                .manager
                .prepare_cow_write(session, sequence, positions);
        match cow_result {
            Ok(report) => Ok(report),
            Err(error) => {
                let safety = session.provider_safety_observation();
                Err(map_cuda_paged_kv_operation_error(
                    &mut self.cuda_paged_kv_operational,
                    &mut self.state,
                    "prepare_cow_write",
                    error,
                    &safety,
                ))
            }
        }
    }

    /// Complete one sequence normally, returning its blocks to the bounded
    /// free reuse pool (which may physically release excess blocks in
    /// deterministic LRU order according to `max_free_blocks`).
    pub fn cuda_paged_kv_finish_sequence(
        &mut self,
        sequence: u32,
    ) -> Result<CudaPagedKvSequenceReleaseReport, ServiceError> {
        if self.state != ServiceState::Ready {
            return Err(ServiceError::InvalidState {
                expected: "ready".to_string(),
                actual: self.state,
            });
        }
        self.require_cuda_paged_kv_ready("finish_sequence")?;
        let session = self
            .session
            .as_mut()
            .ok_or_else(|| ServiceError::InvalidState {
                expected: "session ready".to_string(),
                actual: self.state,
            })?;
        let attachment = self
            .cuda_paged_kv
            .as_mut()
            .ok_or_else(|| ServiceError::InvalidState {
                expected: "CUDA paged-KV attachment".to_string(),
                actual: self.state,
            })?;
        let finish_result = attachment
            .manager
            .unbind_sequence_to_pool(session, sequence);
        let report = match finish_result {
            Ok(report) => report,
            Err(error) => {
                let safety = session.provider_safety_observation();
                return Err(map_cuda_paged_kv_operation_error(
                    &mut self.cuda_paged_kv_operational,
                    &mut self.state,
                    "finish_sequence",
                    error,
                    &safety,
                ));
            }
        };
        if let Err(error) = attachment.manager.drain_pending_releases(session) {
            let original = error.to_string();
            return Err(escalate_operation_failure(
                &mut self.cuda_paged_kv_operational,
                "finish_sequence.drain_pending",
                original.clone(),
                "pending_release_drain_failed",
                format!(
                    "finish_sequence unbound sequence {sequence} but pending-release drain failed; accounting may be incomplete: {original}"
                ),
            ));
        }
        Ok(report)
    }

    /// Cancel/fail one sequence: unbind it and physically release its blocks
    /// instead of returning a failed path to the reusable pool.
    pub fn cuda_paged_kv_cancel_sequence(
        &mut self,
        sequence: u32,
    ) -> Result<CudaPagedKvSequenceReleaseReport, ServiceError> {
        if self.state != ServiceState::Ready {
            return Err(ServiceError::InvalidState {
                expected: "ready".to_string(),
                actual: self.state,
            });
        }
        self.require_cuda_paged_kv_ready("cancel_sequence")?;
        let session = self
            .session
            .as_mut()
            .ok_or_else(|| ServiceError::InvalidState {
                expected: "session ready".to_string(),
                actual: self.state,
            })?;
        let attachment = self
            .cuda_paged_kv
            .as_mut()
            .ok_or_else(|| ServiceError::InvalidState {
                expected: "CUDA paged-KV attachment".to_string(),
                actual: self.state,
            })?;
        let cancel_result = attachment.manager.cancel_sequence(session, sequence);
        match cancel_result {
            Ok(report) => Ok(report),
            Err(error) => {
                let safety = session.provider_safety_observation();
                let provider_retained = matches!(&error, CudaPagedKvError::FailedRetained(_))
                    || safety.requires_recovery()
                    || safety.requires_process_restart();
                if provider_retained {
                    return Err(map_cuda_paged_kv_operation_error(
                        &mut self.cuda_paged_kv_operational,
                        &mut self.state,
                        "cancel_sequence",
                        error,
                        &safety,
                    ));
                }
                let local = matches!(
                    &error,
                    CudaPagedKvError::InvalidSequence(_)
                        | CudaPagedKvError::BlockNotFound(_)
                        | CudaPagedKvError::InvalidConfiguration(_)
                        | CudaPagedKvError::Unsupported(_)
                );
                let original = error.to_string();
                let mapped = cuda_paged_kv_service_error(error);
                if local {
                    self.cuda_paged_kv_operational
                        .record_operation_error("cancel_sequence", &original);
                    Err(mapped)
                } else {
                    Err(escalate_operation_failure(
                        &mut self.cuda_paged_kv_operational,
                        "cancel_sequence",
                        original.clone(),
                        "sequence_cancel_failed",
                        format!("cancel_sequence failed with runtime-level error: {original}"),
                    ))
                }
            }
        }
    }

    /// Explicitly unload one sequence: unbind it and physically release its
    /// unique blocks while blocks shared with sibling forks stay mapped and
    /// charged. Pending deferred releases are drained before success; an
    /// unresolved completion escalates rather than reporting clean unload.
    #[allow(clippy::result_large_err)]
    pub fn cuda_paged_kv_unload_sequence(
        &mut self,
        sequence: u32,
    ) -> Result<CudaPagedKvSequenceReleaseReport, ServiceError> {
        if self.state != ServiceState::Ready {
            return Err(ServiceError::InvalidState {
                expected: "ready".to_string(),
                actual: self.state,
            });
        }
        self.require_cuda_paged_kv_ready("unload_sequence")?;
        let session = self
            .session
            .as_mut()
            .ok_or_else(|| ServiceError::InvalidState {
                expected: "session ready".to_string(),
                actual: self.state,
            })?;
        let attachment = self
            .cuda_paged_kv
            .as_mut()
            .ok_or_else(|| ServiceError::InvalidState {
                expected: "CUDA paged-KV attachment".to_string(),
                actual: self.state,
            })?;
        let unload_result = attachment.manager.unload_sequence(session, sequence);
        match unload_result {
            Ok(report) => Ok(report),
            Err(error) => {
                let safety = session.provider_safety_observation();
                let provider_retained = matches!(&error, CudaPagedKvError::FailedRetained(_))
                    || safety.requires_recovery()
                    || safety.requires_process_restart();
                if provider_retained {
                    return Err(map_cuda_paged_kv_operation_error(
                        &mut self.cuda_paged_kv_operational,
                        &mut self.state,
                        "unload_sequence",
                        error,
                        &safety,
                    ));
                }
                let local = matches!(
                    &error,
                    CudaPagedKvError::InvalidSequence(_)
                        | CudaPagedKvError::BlockNotFound(_)
                        | CudaPagedKvError::InvalidConfiguration(_)
                        | CudaPagedKvError::Unsupported(_)
                );
                let original = error.to_string();
                let mapped = cuda_paged_kv_service_error(error);
                if local {
                    self.cuda_paged_kv_operational
                        .record_operation_error("unload_sequence", &original);
                    Err(mapped)
                } else {
                    Err(escalate_operation_failure(
                        &mut self.cuda_paged_kv_operational,
                        "unload_sequence",
                        original.clone(),
                        "sequence_unload_failed",
                        format!("unload_sequence failed with runtime-level error: {original}"),
                    ))
                }
            }
        }
    }

    /// Deterministically evict free quiescent blocks according to the
    /// configured eviction policy.
    pub fn cuda_paged_kv_evict_free_blocks(
        &mut self,
        max_blocks: Option<u32>,
    ) -> Result<CudaPagedKvEvictionReport, ServiceError> {
        if self.state != ServiceState::Ready {
            return Err(ServiceError::InvalidState {
                expected: "ready".to_string(),
                actual: self.state,
            });
        }
        self.require_cuda_paged_kv_ready("evict_free_blocks")?;
        let session = self
            .session
            .as_mut()
            .ok_or_else(|| ServiceError::InvalidState {
                expected: "session ready".to_string(),
                actual: self.state,
            })?;
        let attachment = self
            .cuda_paged_kv
            .as_mut()
            .ok_or_else(|| ServiceError::InvalidState {
                expected: "CUDA paged-KV attachment".to_string(),
                actual: self.state,
            })?;
        let eviction_result = attachment.manager.evict_free_blocks(session, max_blocks);
        match eviction_result {
            Ok(report) => {
                if !report.errors.is_empty() {
                    let safety = session.provider_safety_observation();
                    if safety.requires_recovery() || safety.requires_process_restart() {
                        self.state = ServiceState::Failed;
                        let _ = self.cuda_paged_kv_operational.mark_failed(
                            "provider_safety_retained",
                            format!(
                                "eviction report errors with provider recovery required: {:?}; {}",
                                report.errors,
                                safety.summary()
                            ),
                        );
                    } else {
                        self.cuda_paged_kv_operational.record_operation_error(
                            "evict_free_blocks",
                            &format!("eviction report errors: {:?}", report.errors),
                        );
                    }
                }
                Ok(report)
            }
            Err(error) => {
                let safety = session.provider_safety_observation();
                Err(map_cuda_paged_kv_operation_error(
                    &mut self.cuda_paged_kv_operational,
                    &mut self.state,
                    "evict_free_blocks",
                    error,
                    &safety,
                ))
            }
        }
    }

    /// Drain deferred releases whose native views/leases have completed.
    /// Blocks whose native owner views remain alive stay charged.
    pub fn cuda_paged_kv_drain_pending_releases(&mut self) -> Result<u32, ServiceError> {
        if self.state != ServiceState::Ready {
            return Err(ServiceError::InvalidState {
                expected: "ready".to_string(),
                actual: self.state,
            });
        }
        self.require_cuda_paged_kv_ready("drain_pending_releases")?;
        let session = self
            .session
            .as_mut()
            .ok_or_else(|| ServiceError::InvalidState {
                expected: "session ready".to_string(),
                actual: self.state,
            })?;
        let attachment = self
            .cuda_paged_kv
            .as_mut()
            .ok_or_else(|| ServiceError::InvalidState {
                expected: "CUDA paged-KV attachment".to_string(),
                actual: self.state,
            })?;
        let drain_result = attachment.manager.drain_pending_releases(session);
        match drain_result {
            Ok(finalized) => Ok(finalized),
            Err(error) => {
                let safety = session.provider_safety_observation();
                if safety.requires_recovery()
                    || safety.requires_process_restart()
                    || matches!(&error, CudaPagedKvError::FailedRetained(_))
                {
                    return Err(map_cuda_paged_kv_operation_error(
                        &mut self.cuda_paged_kv_operational,
                        &mut self.state,
                        "drain_pending_releases",
                        error,
                        &safety,
                    ));
                }
                let original = error.to_string();
                Err(escalate_operation_failure(
                    &mut self.cuda_paged_kv_operational,
                    "drain_pending_releases",
                    original.clone(),
                    "pending_release_drain_failed",
                    format!(
                        "pending-release drain failed; accounting may be incomplete: {original}"
                    ),
                ))
            }
        }
    }

    /// Wait with bounded timeout for pending deferred releases to complete.
    pub fn cuda_paged_kv_wait_pending_releases(
        &mut self,
        timeout: Duration,
    ) -> Result<CudaPagedKvPendingReleaseReport, ServiceError> {
        if self.state != ServiceState::Ready {
            return Err(ServiceError::InvalidState {
                expected: "ready".to_string(),
                actual: self.state,
            });
        }
        self.require_cuda_paged_kv_ready("wait_pending_releases")?;
        let session = self
            .session
            .as_mut()
            .ok_or_else(|| ServiceError::InvalidState {
                expected: "session ready".to_string(),
                actual: self.state,
            })?;
        let attachment = self
            .cuda_paged_kv
            .as_mut()
            .ok_or_else(|| ServiceError::InvalidState {
                expected: "CUDA paged-KV attachment".to_string(),
                actual: self.state,
            })?;
        let wait_result = attachment.manager.wait_pending_releases(session, timeout);
        match wait_result {
            Ok(report) => Ok(report),
            Err(error) => {
                let safety = session.provider_safety_observation();
                Err(map_cuda_paged_kv_operation_error(
                    &mut self.cuda_paged_kv_operational,
                    &mut self.state,
                    "wait_pending_releases",
                    error,
                    &safety,
                ))
            }
        }
    }

    /// Native forgeCORE shared-block ownership observations.
    pub fn cuda_paged_kv_shared_blocks(
        &self,
    ) -> Result<Vec<CudaPagedKvBlockObservationSnapshot>, ServiceError> {
        let attachment = self
            .cuda_paged_kv
            .as_ref()
            .ok_or_else(|| ServiceError::InvalidState {
                expected: "CUDA paged-KV attachment".to_string(),
                actual: self.state,
            })?;
        let session = self
            .session
            .as_ref()
            .ok_or_else(|| ServiceError::InvalidState {
                expected: "session ready".to_string(),
                actual: self.state,
            })?;
        attachment
            .manager
            .native_shared_blocks(session)
            .map_err(cuda_paged_kv_service_error)
            .map(|blocks| {
                blocks
                    .into_iter()
                    .map(CudaPagedKvBlockObservationSnapshot::from)
                    .collect()
            })
    }

    /// Provider native/Rust-mirror coherence observation for the active
    /// paged-KV session (read-only). `coherence="inconsistent"` reports a
    /// structural mismatch; provider mutations fail closed until coherent.
    pub fn cuda_paged_kv_mirror_integrity(
        &self,
    ) -> Result<Option<CudaPagedKvMirrorIntegritySnapshot>, ServiceError> {
        let Some(attachment) = self.cuda_paged_kv.as_ref() else {
            return Ok(None);
        };
        let session = self
            .session
            .as_ref()
            .ok_or_else(|| ServiceError::InvalidState {
                expected: "session ready".to_string(),
                actual: self.state,
            })?;
        attachment
            .manager
            .mirror_integrity(session)
            .map(|observation| Some(observation.into()))
            .map_err(cuda_paged_kv_service_error)
    }

    /// Explicit provider mirror committed-token synchronization. Fork/COW
    /// reconcile decode-owned lag internally; this entry point is for callers
    /// requiring an explicit post-sync observation.
    pub fn cuda_paged_kv_sync_mirror(
        &mut self,
    ) -> Result<Option<CudaPagedKvMirrorIntegritySnapshot>, ServiceError> {
        if self.state != ServiceState::Ready {
            return Err(ServiceError::InvalidState {
                expected: "ready".to_string(),
                actual: self.state,
            });
        }
        self.require_cuda_paged_kv_ready("sync_mirror")?;
        let session = self
            .session
            .as_mut()
            .ok_or_else(|| ServiceError::InvalidState {
                expected: "session ready".to_string(),
                actual: self.state,
            })?;
        let attachment = self
            .cuda_paged_kv
            .as_mut()
            .ok_or_else(|| ServiceError::InvalidState {
                expected: "CUDA paged-KV attachment".to_string(),
                actual: self.state,
            })?;
        let result = attachment.manager.sync_provider_mirror(session);
        match result {
            Ok(observation) => Ok(Some(observation.into())),
            Err(error) => {
                let safety = session.provider_safety_observation();
                Err(map_cuda_paged_kv_operation_error(
                    &mut self.cuda_paged_kv_operational,
                    &mut self.state,
                    "sync_mirror",
                    error,
                    &safety,
                ))
            }
        }
    }

    /// Read-only provider mutation-integrity policy for the live session,
    /// including rejected generic-mutation attempts. Normal paged-KV flows keep
    /// rejected attempts at zero by using provider APIs only.
    pub fn cuda_paged_kv_mutation_integrity(
        &self,
    ) -> Option<CudaPagedKvMutationIntegritySnapshot> {
        self.session
            .as_ref()
            .map(|session| session.memory_mutation_integrity().into())
    }

    pub fn cuda_paged_kv_pending_release_report(
        &self,
    ) -> Result<Option<CudaPagedKvPendingReleaseReport>, ServiceError> {
        let Some(attachment) = self.cuda_paged_kv.as_ref() else {
            return Ok(None);
        };
        Ok(Some(attachment.manager.pending_release_report(0)))
    }

    pub fn cuda_paged_kv_verify_consistency(
        &self,
    ) -> Result<Option<CudaPagedKvConsistencyCheck>, ServiceError> {
        let Some(attachment) = self.cuda_paged_kv.as_ref() else {
            return Ok(None);
        };
        let session = self
            .session
            .as_ref()
            .ok_or_else(|| ServiceError::InvalidState {
                expected: "session ready".to_string(),
                actual: self.state,
            })?;
        attachment
            .manager
            .verify_consistency(session)
            .map(Some)
            .map_err(cuda_paged_kv_service_error)
    }

    pub fn cuda_paged_kv_cow_capability(&self) -> Option<CudaPagedKvCowCapability> {
        self.cuda_paged_kv
            .as_ref()
            .map(|attachment| attachment.manager.cow_capability())
    }

    /// Reserve one unowned paged-KV block under RAMforge's device budget for
    /// explicit operations such as native D2D copy or COW preparation.
    pub fn cuda_paged_kv_reserve_block(&mut self) -> Result<u64, ServiceError> {
        if self.state != ServiceState::Ready {
            return Err(ServiceError::InvalidState {
                expected: "ready".to_string(),
                actual: self.state,
            });
        }
        self.require_cuda_paged_kv_ready("reserve_block")?;
        let session = self
            .session
            .as_mut()
            .ok_or_else(|| ServiceError::InvalidState {
                expected: "session ready".to_string(),
                actual: self.state,
            })?;
        let attachment = self
            .cuda_paged_kv
            .as_mut()
            .ok_or_else(|| ServiceError::InvalidState {
                expected: "CUDA paged-KV attachment".to_string(),
                actual: self.state,
            })?;
        attachment
            .manager
            .allocate_block(session)
            .map_err(cuda_paged_kv_service_error)
    }

    /// Release one unowned paged-KV block using forgeCORE's exact deferred
    /// release-completion handle. The caller can wait via
    /// [`Self::cuda_paged_kv_wait_pending_releases`].
    pub fn cuda_paged_kv_release_block(
        &mut self,
        block_id: u64,
    ) -> Result<forge_core::NativeStreamingReleaseOutcome, ServiceError> {
        if self.state != ServiceState::Ready {
            return Err(ServiceError::InvalidState {
                expected: "ready".to_string(),
                actual: self.state,
            });
        }
        self.require_cuda_paged_kv_ready("release_block")?;
        let session = self
            .session
            .as_mut()
            .ok_or_else(|| ServiceError::InvalidState {
                expected: "session ready".to_string(),
                actual: self.state,
            })?;
        let attachment = self
            .cuda_paged_kv
            .as_mut()
            .ok_or_else(|| ServiceError::InvalidState {
                expected: "CUDA paged-KV attachment".to_string(),
                actual: self.state,
            })?;
        let release_result = attachment.manager.release_block(session, block_id);
        match release_result {
            Ok(outcome) => Ok(outcome),
            Err(error) => {
                let safety = session.provider_safety_observation();
                Err(map_cuda_paged_kv_operation_error(
                    &mut self.cuda_paged_kv_operational,
                    &mut self.state,
                    "release_block",
                    error,
                    &safety,
                ))
            }
        }
    }

    /// Execute a native CUDA D2D paged-KV block copy through forgeCORE R14
    /// with zero host staging, and return its observation report.
    pub fn cuda_paged_kv_copy_block(
        &mut self,
        source_block_id: u64,
        destination_block_id: u64,
    ) -> Result<CudaPagedKvCopyReport, ServiceError> {
        if self.state != ServiceState::Ready {
            return Err(ServiceError::InvalidState {
                expected: "ready".to_string(),
                actual: self.state,
            });
        }
        self.require_cuda_paged_kv_ready("copy_block")?;
        let session = self
            .session
            .as_mut()
            .ok_or_else(|| ServiceError::InvalidState {
                expected: "session ready".to_string(),
                actual: self.state,
            })?;
        let attachment = self
            .cuda_paged_kv
            .as_mut()
            .ok_or_else(|| ServiceError::InvalidState {
                expected: "CUDA paged-KV attachment".to_string(),
                actual: self.state,
            })?;
        let result =
            attachment
                .manager
                .copy_block(session, source_block_id, destination_block_id);
        match result {
            Ok(report) => Ok(report),
            Err(error) => {
                let safety = session.provider_safety_observation();
                Err(map_cuda_paged_kv_operation_error(
                    &mut self.cuda_paged_kv_operational,
                    &mut self.state,
                    "copy_block",
                    error,
                    &safety,
                ))
            }
        }
    }

    /// Combined host + per-device diagnostic budget snapshot. Host and device
    /// sections stay separate; an absent host ledger is explicit.
    pub fn cuda_paged_kv_combined_budget(
        &self,
    ) -> Result<Option<HostDeviceBudgetSnapshot>, ServiceError> {
        let Some(attachment) = self.cuda_paged_kv.as_ref() else {
            return Ok(None);
        };
        let coordinator = BudgetCoordinator::new();
        if let Some(host) = self.cuda_paged_kv_host_budget.as_ref() {
            coordinator
                .attach_host_budget(host.clone())
                .map_err(budget_coordination_service_error)?;
        }
        let device_snapshot = attachment
            .manager
            .budget()
            .snapshot()
            .map_err(|error| cuda_paged_kv_service_error(error.into()))?;
        coordinator
            .attach_device_budget(device_snapshot.device, attachment.manager.budget().clone())
            .map_err(budget_coordination_service_error)?;
        coordinator
            .snapshot()
            .map(Some)
            .map_err(budget_coordination_service_error)
    }

    /// Full service diagnostics: paged-KV pool/ownership/native snapshot,
    /// combined budget view, runtime state, last cleanup and COW capability.
    pub fn cuda_paged_kv_diagnostics(
        &self,
    ) -> Result<Option<CudaPagedKvDiagnosticsSnapshot>, ServiceError> {
        let operational = self.cuda_paged_kv_operational.snapshot();
        if self.cuda_paged_kv.is_none()
            && self.cuda_paged_kv_config.is_none()
            && operational.state == GpuOperationalState::Uninitialized
        {
            return Ok(None);
        }
        let (
            paged_kv,
            combined_budget,
            runtime,
            cow_capability,
            pending_release_report,
            shared_block_resources,
            retirement,
        ) = if let Some(attachment) = self.cuda_paged_kv.as_ref() {
            let paged_kv = attachment
                .snapshot(self.session.as_ref())
                .map_err(cuda_paged_kv_service_error)?;
            let combined_budget = self.cuda_paged_kv_combined_budget()?;
            let runtime = attachment
                .runtime_report()
                .map_err(cuda_paged_kv_service_error)?;
            let pending_release_report = Some(attachment.manager.pending_release_report(0));
            let shared_block_resources = match self.session.as_ref() {
                Some(session) => Some(
                    attachment
                        .manager
                        .native_shared_blocks(session)
                        .map_err(cuda_paged_kv_service_error)?
                        .into_iter()
                        .map(CudaPagedKvBlockObservationSnapshot::from)
                        .collect(),
                ),
                None => None,
            };
            (
                Some(paged_kv),
                combined_budget,
                Some(runtime),
                Some(attachment.manager.cow_capability()),
                pending_release_report,
                shared_block_resources,
                attachment.manager.retirement_snapshot().ok(),
            )
        } else {
            (None, None, None, None, None, None, None)
        };
        Ok(Some(CudaPagedKvDiagnosticsSnapshot {
            schema_version: 1,
            service_state: self.state,
            paged_kv,
            combined_budget,
            runtime,
            last_cleanup: self.last_cuda_paged_kv_cleanup.clone(),
            cow_capability,
            operational: Some(operational.clone()),
            capability: self.cuda_paged_kv_capability.clone(),
            admission: Some(self.cuda_paged_kv_admission.snapshot()),
            last_cleanup_failure: operational.last_cleanup_failure,
            last_recovery_outcome: operational.last_recovery_outcome,
            pending_release_report,
            shared_block_resources,
            retirement,
        }))
    }

    fn cleanup_cuda_paged_kv_attachment(
        &mut self,
    ) -> Result<Option<CudaPagedKvCleanupReport>, ServiceError> {
        let result = orchestrate_paged_kv_cleanup(
            &mut self.cuda_paged_kv_operational,
            &mut self.cuda_paged_kv,
            self.session.as_mut(),
        );
        match result {
            Ok(report) => {
                if let Some(report) = report.as_ref() {
                    self.last_cuda_paged_kv_cleanup = Some(report.clone());
                }
                Ok(report)
            }
            Err(failure) => {
                if let Some(report) = failure.report.as_ref() {
                    self.last_cuda_paged_kv_cleanup = Some(report.clone());
                }
                Err(ServiceError::Operational(failure.error))
            }
        }
    }

    fn open_cuda_paged_kv_attachment(&mut self) -> Result<(), ServiceError> {
        let Some(config) = self.cuda_paged_kv_config.clone() else {
            return Ok(());
        };
        if self.cuda_paged_kv.is_some() {
            return Err(ServiceError::Operational(
                GpuOperationalError::LifecycleConflict {
                    state: self.cuda_paged_kv_operational.state(),
                    detail: "CUDA paged-KV attachment already exists; cleanup is required before reinitialization"
                        .to_string(),
                },
            ));
        }
        let layout = {
            let model = self
                .model
                .as_ref()
                .ok_or_else(|| ServiceError::InvalidState {
                    expected: "model loaded".to_string(),
                    actual: self.state,
                })?;
            layout_for_model(model.metadata(), &config).map_err(cuda_paged_kv_service_error)?
        };
        self.cuda_paged_kv_operational
            .request_initialization(false)
            .map_err(ServiceError::Operational)?;
        self.cuda_paged_kv_capability = None;

        let runtime = match R12GpuRuntime::open(config.device_selector.as_deref()) {
            Ok(runtime) => runtime,
            Err(error) => {
                let mapped = cuda_paged_kv_service_error(error.into());
                let _ = self
                    .cuda_paged_kv_operational
                    .initialization_failed(mapped.to_string());
                return Err(mapped);
            }
        };
        let mut provisional_assessment: Option<GpuCapabilityAssessment> = None;
        let init_result: Result<(CudaPagedKvManager, GpuCapabilityAssessment), ServiceError> =
            (|| {
                let device_snapshot = runtime.device_snapshot();
                let probe = runtime.probe_cuda_paged_kv();
                let runtime_report = runtime
                    .report()
                    .map_err(|error| cuda_paged_kv_service_error(error.into()))?;
                let provisional = GpuCapabilityAssessment::from_probe(
                    config.device_selector.as_deref(),
                    &device_snapshot,
                    runtime_report.runtime_contract_version,
                    &probe,
                    false,
                );
                provisional_assessment = Some(provisional.clone());
                if !provisional.device_identity_valid {
                    return Err(ServiceError::Operational(
                        GpuOperationalError::CapabilityUnavailable {
                            capability: "r12_cuda_paged_kv".to_string(),
                            state: provisional.native_paged_kv_capability,
                            reason: provisional.native_paged_kv_reason.clone().unwrap_or_else(
                                || "configured device selector mismatch".to_string(),
                            ),
                        },
                    ));
                }
                if !provisional.readiness.execution_usable {
                    return Err(ServiceError::Operational(
                        GpuOperationalError::CapabilityUnavailable {
                            capability: "r12_gpu_execution".to_string(),
                            state: provisional.native_paged_kv_capability,
                            reason: format!(
                                "initialized device is not execution-usable: {}",
                                provisional.readiness.reasons.join("; ")
                            ),
                        },
                    ));
                }
                if probe.state != R12CapabilityState::Supported {
                    return Err(ServiceError::Operational(
                        GpuOperationalError::CapabilityUnavailable {
                            capability: "r12_cuda_paged_kv".to_string(),
                            state: probe.state,
                            reason: probe.error.clone().unwrap_or_else(|| {
                                "native R12.4 paged-KV procedure probe did not report supported"
                                    .to_string()
                            }),
                        },
                    ));
                }
                let observed = runtime
                    .device_memory()
                    .map_err(|error| cuda_paged_kv_service_error(error.into()))?;
                let capacity = match config.vram_budget_bytes {
                    Some(capacity) => capacity,
                    None => observed.free_bytes,
                };
                if let Some(capacity) = config.vram_budget_bytes {
                    if capacity > runtime.device().total_bytes {
                        return Err(ServiceError::Configuration(format!(
                        "configured CUDA paged-KV VRAM budget {capacity} exceeds device total {}",
                        runtime.device().total_bytes
                    )));
                    }
                }
                if capacity == 0 {
                    return Err(ServiceError::Configuration(
                    "CUDA paged-KV effective VRAM capacity is zero (no free device memory or zero configured budget)"
                        .to_string(),
                ));
                }
                if config.vram_headroom_bytes > capacity {
                    return Err(ServiceError::Configuration(format!(
                    "CUDA paged-KV VRAM headroom {} exceeds effective capacity {} ({}); reduce --vram-headroom or provide a larger budget",
                    config.vram_headroom_bytes,
                    capacity,
                    if config.vram_budget_bytes.is_some() {
                        "configured vram_budget_bytes"
                    } else {
                        "observed device free bytes"
                    }
                )));
                }
                let budget = Arc::new(
                    DeviceMemoryBudget::new(
                        format!(
                            "cuda:{} {}",
                            runtime.device().ordinal,
                            runtime.device().name
                        ),
                        capacity,
                        config.vram_headroom_bytes,
                    )
                    .map_err(|error| cuda_paged_kv_service_error(error.into()))?,
                );
                let session = self
                    .session
                    .as_mut()
                    .ok_or_else(|| ServiceError::InvalidState {
                        expected: "session ready".to_string(),
                        actual: self.state,
                    })?;
                session
                    .gpu_paged_kv_open(runtime.runtime(), runtime.device_id(), layout)
                    .map_err(|error| {
                        ServiceError::Execution(format!("open CUDA paged KV: {error}"))
                    })?;
                let manager = CudaPagedKvManager::new(
                    runtime.runtime_arc(),
                    runtime.device_id(),
                    device_snapshot.clone(),
                    layout,
                    budget,
                )
                .map_err(cuda_paged_kv_service_error)?
                .with_policy(config.max_free_blocks, config.eviction_policy);
                let final_assessment = GpuCapabilityAssessment::from_probe(
                    config.device_selector.as_deref(),
                    &device_snapshot,
                    runtime_report.runtime_contract_version,
                    &probe,
                    true,
                );
                Ok((manager, final_assessment))
            })();
        match init_result {
            Ok((manager, assessment)) => {
                self.cuda_paged_kv_capability = Some(assessment);
                self.cuda_paged_kv = Some(CudaPagedKvAttachment { runtime, manager });
                if let Err(error) = self.cuda_paged_kv_operational.initialization_succeeded(
                    "R12.0 runtime device initialized, R12.4 paged-KV probe/context verified, RAMforge manager ready"
                        .to_string(),
                ) {
                    return Err(ServiceError::Operational(error));
                }
                Ok(())
            }
            Err(error) => {
                self.cuda_paged_kv_capability = provisional_assessment;
                let original = error.to_string();
                let shutdown_error = runtime.shutdown().err();
                let message = match shutdown_error.as_ref() {
                    Some(shutdown) => format!(
                        "{original}; initialization rollback R12 runtime shutdown failed: {shutdown}"
                    ),
                    None => original.clone(),
                };
                let _ = self
                    .cuda_paged_kv_operational
                    .initialization_failed(message.clone());
                if shutdown_error.is_some() {
                    Err(ServiceError::Operational(
                        GpuOperationalError::CleanupFailed {
                            state: self.cuda_paged_kv_operational.state(),
                            stage: "initialization_rollback".to_string(),
                            detail: message,
                        },
                    ))
                } else {
                    Err(error)
                }
            }
        }
    }

    /// Attach a real native expert-boundary bridge. On session creation the
    /// bridge's demand handler is installed on the native context and receives
    /// actual routed-expert demand during decode. The bridge owns its cache
    /// and shared budget; callers may construct it with the same
    /// `SharedMemoryBudget` as the native KV state cache.
    pub fn with_expert_boundary(mut self, bridge: Arc<ExpertBoundaryBridge>) -> Self {
        self.expert_boundary = Some(bridge);
        self
    }

    pub fn expert_boundary(&self) -> Option<&Arc<ExpertBoundaryBridge>> {
        self.expert_boundary.as_ref()
    }

    pub fn expert_boundary_stats(&self) -> Option<ExpertBoundaryStats> {
        self.expert_boundary.as_ref().map(|bridge| bridge.stats())
    }

    /// Attach the forgeCORE R11.8 callback-scoped CPU external-expert
    /// streaming bridge. On session creation the bridge installs a streaming
    /// expert demand handler; it is mutually exclusive with the classic R11.4
    /// static host-slab expert boundary on the same service.
    pub fn with_dynamic_expert_boundary(mut self, bridge: Arc<DynamicExpertBridge>) -> Self {
        self.dynamic_expert_boundary = Some(bridge);
        self
    }

    pub fn dynamic_expert_boundary(&self) -> Option<&Arc<DynamicExpertBridge>> {
        self.dynamic_expert_boundary.as_ref()
    }

    pub fn dynamic_expert_stats(&self) -> Option<DynamicExpertStats> {
        self.dynamic_expert_boundary
            .as_ref()
            .map(|bridge| bridge.stats())
    }

    /// Bounded dynamic-expert diagnostics combining RAMforge bridge counters/
    /// recent windows with live forgeCORE context streaming state/resources.
    pub fn dynamic_expert_evidence(
        &self,
    ) -> Result<Option<DynamicExpertEvidenceSnapshot>, ServiceError> {
        let Some(bridge) = self.dynamic_expert_boundary.as_ref() else {
            return Ok(None);
        };
        let bridge_snapshot = bridge
            .snapshot()
            .map_err(|error| ServiceError::Execution(error.to_string()))?;
        let (context_state, active_resources) = match self.session.as_ref() {
            Some(session) => {
                let state = session
                    .streaming_state()
                    .map_err(|error| ServiceError::Execution(error.to_string()))?;
                let resources = session
                    .streaming_resources(Some(forge_core::StreamingResourceKind::Expert))
                    .map_err(|error| ServiceError::Execution(error.to_string()))?
                    .into_iter()
                    .map(Into::into)
                    .collect();
                (Some(state.into()), resources)
            }
            None => (None, Vec::new()),
        };
        Ok(Some(DynamicExpertEvidenceSnapshot {
            schema_version: DYNAMIC_EXPERT_SCHEMA_VERSION,
            bridge: bridge_snapshot,
            context_state,
            active_resources,
        }))
    }

    /// Attach the forgeCORE callback-scoped CUDA dynamic-expert bridge. On
    /// session creation the service opens model-level CUDA expert streaming
    /// and installs the bridge's real post-top-k demand handler. Mutually
    /// exclusive with classic/R11.8 CPU expert observation paths.
    pub fn with_cuda_dynamic_expert_boundary(
        mut self,
        bridge: Arc<CudaDynamicExpertBridge>,
    ) -> Self {
        bridge.set_pipeline_coordinator(Some(Arc::clone(&self.hybrid_pipeline)));
        self.cuda_dynamic_expert_boundary = Some(bridge);
        self
    }

    pub fn cuda_dynamic_expert_boundary(&self) -> Option<&Arc<CudaDynamicExpertBridge>> {
        self.cuda_dynamic_expert_boundary.as_ref()
    }

    pub fn cuda_dynamic_expert_stats(&self) -> Option<CudaDynamicExpertStats> {
        self.cuda_dynamic_expert_boundary
            .as_ref()
            .map(|bridge| bridge.stats())
    }

    pub fn cuda_dynamic_expert_evidence(
        &self,
    ) -> Result<Option<CudaDynamicExpertEvidenceSnapshot>, ServiceError> {
        let Some(bridge) = self.cuda_dynamic_expert_boundary.as_ref() else {
            return Ok(None);
        };
        match self.session.as_ref() {
            Some(session) => bridge
                .evidence(session)
                .map(Some)
                .map_err(|error| ServiceError::Execution(error.to_string())),
            None => {
                let bridge_snapshot = bridge
                    .snapshot()
                    .map_err(|error| ServiceError::Execution(error.to_string()))?;
                Ok(Some(CudaDynamicExpertEvidenceSnapshot {
                    schema_version: CUDA_DYNAMIC_EXPERT_SCHEMA_VERSION,
                    bridge: bridge_snapshot,
                    native_streaming_state: None,
                    native_live_resources: None,
                    native_bound_resources: None,
                    context_fallback: None,
                    provider_safety: None,
                }))
            }
        }
    }

    /// Statically bind selected routed experts for the live native model
    /// instance. The caller supplies explicit `(layer, experts)` selection;
    /// no routing prediction is invented. Native consumption is observable via
    /// `expert_bindings().consume_count`.
    pub fn bind_static_experts(
        &mut self,
        layer: u32,
        experts: &[u32],
    ) -> Result<StaticExpertPlacementReport, ServiceError> {
        if self.state != ServiceState::Ready {
            return Err(ServiceError::InvalidState {
                expected: "ready".to_string(),
                actual: self.state,
            });
        }
        let bridge = self.expert_boundary.as_ref().ok_or_else(|| {
            ServiceError::Configuration(
                "expert boundary is not attached; use with_expert_boundary".to_string(),
            )
        })?;
        let session = self
            .session
            .as_ref()
            .ok_or_else(|| ServiceError::InvalidState {
                expected: "session ready".to_string(),
                actual: self.state,
            })?;
        bridge
            .bind_static_experts(session, layer, experts)
            .map_err(|error| ServiceError::Execution(error.to_string()))
    }

    pub fn expert_bindings(&self) -> Result<Vec<ExpertBindingInfo>, ServiceError> {
        let session = self
            .session
            .as_ref()
            .ok_or_else(|| ServiceError::InvalidState {
                expected: "session ready".to_string(),
                actual: self.state,
            })?;
        session
            .expert_bindings()
            .map_err(|error| ServiceError::Execution(error.to_string()))
    }

    pub fn expert_lifecycle_state(&self) -> Result<ExpertLifecycleState, ServiceError> {
        let session = self
            .session
            .as_ref()
            .ok_or_else(|| ServiceError::InvalidState {
                expected: "session ready".to_string(),
                actual: self.state,
            })?;
        session
            .expert_lifecycle_state()
            .map_err(|error| ServiceError::Execution(error.to_string()))
    }

    /// Offload across an explicit ordered device list. The first ID must match
    /// the plan's primary device. Multi-device placement is verified after load
    /// through native per-layer device readback.
    pub fn with_multi_device(
        mut self,
        device_ids: Vec<String>,
        tensor_split: Option<Vec<f32>>,
        split_mode: crate::multi_gpu::MultiGpuSplitMode,
    ) -> Self {
        self.multi_device_ids = device_ids;
        self.multi_tensor_split = tensor_split;
        self.multi_split_mode = split_mode;
        self
    }

    fn prefix_key(&self) -> String {
        format!(
            "{}|{}|{}|{}|{}|{}",
            self.plan.model_path,
            self.plan.effective.context_tokens,
            self.plan.effective.batch_tokens,
            self.plan.effective.kv_type_k,
            self.plan.effective.kv_type_v,
            self.plan.effective.flash_attn,
        )
    }

    /// Longest safe prompt prefix that can be kept. The final prompt token is
    /// always decoded so the adapter can obtain logits for generation.
    fn reusable_prefix(&self, prompt_tokens: &[u32]) -> usize {
        if !self.prefix_reuse || prompt_tokens.len() < 2 {
            return 0;
        }
        let Some(cache) = self.prefix_cache.as_ref() else {
            return 0;
        };
        if cache.key != self.prefix_key() {
            return 0;
        }
        common_reusable_prefix(&cache.tokens, prompt_tokens)
    }

    /// Enable read-only expert-routing observation for subsequent sessions.
    /// Requires a CPU plan; the native context rejects GPU execution.
    pub fn with_routing_observation(mut self, options: ExpertRoutingOptions) -> Self {
        self.routing_options = Some(options);
        self
    }

    pub fn routing_observations(&self) -> Vec<crate::ExpertRoutingObservation> {
        self.session
            .as_ref()
            .map(|session| session.routing_observations())
            .unwrap_or_default()
    }

    pub fn routing_summary(&self) -> Option<crate::ExpertRoutingSummary> {
        self.session
            .as_ref()
            .and_then(|session| session.routing_summary())
    }

    pub fn staged_layers(&self) -> &[u32] {
        &self.staged_layers
    }

    /// Real multi-sequence prefill probe using the current session. The caller
    /// supplies prompt text; each prompt occupies its own sequence id.
    /// `batched` performs one concurrent native decode, while sequential mode
    /// reuses the same context one sequence at a time.
    pub fn sequence_probe(
        &mut self,
        prompts: &[&str],
        batched: bool,
    ) -> Result<SequenceProbeReport, ServiceError> {
        if prompts.is_empty() {
            return Err(ServiceError::Configuration(
                "sequence probe requires at least one prompt".to_string(),
            ));
        }
        self.ensure_generic_kv_mutations_allowed("sequence probe")?;
        self.ensure_inference_execution_supported()?;
        self.ensure_session()?;
        if self.model.is_none() {
            return Err(ServiceError::Configuration(
                "sequence probe requires a loaded model".to_string(),
            ));
        }
        let tokenized = prompts
            .iter()
            .map(|prompt| self.encode_prompt_text(prompt))
            .collect::<Result<Vec<_>, _>>()?;
        if tokenized.iter().any(|tokens| tokens.is_empty()) {
            return Err(ServiceError::Configuration(
                "sequence probe prompt tokenized to zero tokens".to_string(),
            ));
        }
        if tokenized.len() > 256 {
            return Err(ServiceError::Configuration(
                "sequence probe supports at most 256 sequences".to_string(),
            ));
        }
        let max_prompt_tokens = tokenized.iter().map(Vec::len).max().unwrap_or(0);
        self.ensure_adaptive_gpu_context_capacity(max_prompt_tokens)?;
        let session = self.session.as_mut().ok_or_else(|| {
            ServiceError::Configuration("sequence probe requires a created session".to_string())
        })?;
        let requested = u32::try_from(tokenized.len()).unwrap_or(u32::MAX);
        if requested > session.effective_sequence_max() {
            return Err(ServiceError::Configuration(format!(
                "sequence probe has {requested} prompts but context n_seq_max is {}",
                session.effective_sequence_max()
            )));
        }
        let total_prompt_tokens = tokenized.iter().map(|tokens| tokens.len() as u64).sum();
        if batched && total_prompt_tokens > u64::from(session.effective_batch_tokens()) {
            return Err(ServiceError::Configuration(format!(
                "batched sequence probe has {total_prompt_tokens} tokens, above n_batch {}",
                session.effective_batch_tokens()
            )));
        }
        self.prefix_cache = None;
        session
            .try_clear_kv()
            .map_err(|error| ServiceError::Execution(format!("sequence probe KV reset failed: {error}")))?;
        let mut outputs = Vec::with_capacity(tokenized.len());
        if batched {
            let sequences = tokenized
                .iter()
                .enumerate()
                .map(|(index, tokens)| {
                    (
                        u32::try_from(index).unwrap_or(u32::MAX),
                        tokens.as_slice(),
                        0u32,
                    )
                })
                .collect::<Vec<_>>();
            let logits = session
                .decode_multi_sequence(&sequences)
                .map_err(|error| ServiceError::Execution(error.to_string()))?;
            for (index, logits) in logits.into_iter().enumerate() {
                outputs.push(sequence_probe_output(
                    index,
                    tokenized[index].len(),
                    prompts[index],
                    logits.values(),
                ));
            }
        } else {
            for (index, tokens) in tokenized.iter().enumerate() {
                let sequence = u32::try_from(index).unwrap_or(u32::MAX);
                let logits = session
                    .decode_sequence_tokens(tokens, 0, sequence)
                    .map_err(|error| ServiceError::Execution(error.to_string()))?;
                outputs.push(sequence_probe_output(
                    index,
                    tokens.len(),
                    prompts[index],
                    logits.values(),
                ));
            }
        }
        Ok(SequenceProbeReport {
            schema_version: 1,
            batched,
            requested_sequences: requested,
            effective_sequence_max: session.effective_sequence_max(),
            total_prompt_tokens,
            effective_batch_tokens: session.effective_batch_tokens(),
            outputs,
            notes: vec![
                "probe measures first-token logits only; it is not a generation benchmark"
                    .to_string(),
                "batched mode is one native decode of independent sequences".to_string(),
                "sequential mode reuses one context but does not run concurrently".to_string(),
            ],
        })
    }

    /// Generate a bounded number of greedy tokens per sequence. In batched
    /// mode every step is one native decode containing one token from each
    /// independent sequence; sequential mode runs each sequence to completion
    /// inside the same context. Outputs can be compared across modes and order.
    pub fn sequence_generation_probe(
        &mut self,
        prompts: &[&str],
        max_tokens: u32,
        batched: bool,
    ) -> Result<SequenceGenerationReport, ServiceError> {
        if prompts.is_empty() {
            return Err(ServiceError::Configuration(
                "sequence generation probe requires at least one prompt".to_string(),
            ));
        }
        if max_tokens == 0 || max_tokens > 128 {
            return Err(ServiceError::Configuration(
                "sequence generation max_tokens must be in 1..=128".to_string(),
            ));
        }
        self.ensure_generic_kv_mutations_allowed("sequence generation probe")?;
        self.ensure_inference_execution_supported()?;
        self.ensure_session()?;
        let tokenized = prompts
            .iter()
            .map(|prompt| self.encode_prompt_text(prompt))
            .collect::<Result<Vec<_>, _>>()?;
        if tokenized.iter().any(|tokens| tokens.is_empty()) {
            return Err(ServiceError::Configuration(
                "sequence generation prompt tokenized to zero tokens".to_string(),
            ));
        }
        let max_prompt_tokens = tokenized.iter().map(Vec::len).max().unwrap_or(0);
        self.ensure_adaptive_gpu_context_capacity(
            max_prompt_tokens.saturating_add(max_tokens as usize),
        )?;
        let native_model = self.model.as_ref().ok_or_else(|| {
            ServiceError::Configuration(
                "sequence generation probe requires a loaded model".to_string(),
            )
        })?;
        let session = self.session.as_mut().ok_or_else(|| {
            ServiceError::Configuration(
                "sequence generation probe requires a created session".to_string(),
            )
        })?;
        let requested = u32::try_from(tokenized.len()).unwrap_or(u32::MAX);
        if requested > session.effective_sequence_max() {
            return Err(ServiceError::Configuration(format!(
                "sequence generation has {requested} prompts but context n_seq_max is {}",
                session.effective_sequence_max()
            )));
        }
        self.prefix_cache = None;
        session
            .try_clear_kv()
            .map_err(|error| ServiceError::Execution(format!("sequence generation KV reset failed: {error}")))?;
        let mut generated = vec![Vec::<u32>::new(); tokenized.len()];
        let mut prefill_ns = 0u64;
        let mut generation_ns = 0u64;
        if batched {
            let total = tokenized.iter().map(Vec::len).sum::<usize>();
            if total > usize::try_from(session.effective_batch_tokens()).unwrap_or(0) {
                return Err(ServiceError::Configuration(format!(
                    "batched prefill has {total} tokens, above n_batch {}",
                    session.effective_batch_tokens()
                )));
            }
            let sequences = tokenized
                .iter()
                .enumerate()
                .map(|(index, tokens)| {
                    (
                        u32::try_from(index).unwrap_or(u32::MAX),
                        tokens.as_slice(),
                        0u32,
                    )
                })
                .collect::<Vec<_>>();
            let prefill_started = Instant::now();
            let mut logits = session
                .decode_multi_sequence(&sequences)
                .map_err(|error| ServiceError::Execution(error.to_string()))?;
            prefill_ns = duration_ns(prefill_started.elapsed());
            let generation_started = Instant::now();
            for _ in 0..max_tokens {
                let mut step = Vec::with_capacity(logits.len());
                for (index, values) in logits.iter().enumerate() {
                    let token = argmax(values.values());
                    generated[index].push(token);
                    let position =
                        u32::try_from(tokenized[index].len() + generated[index].len() - 1)
                            .map_err(|_| {
                                ServiceError::Configuration(
                                    "generated position exceeds u32".to_string(),
                                )
                            })?;
                    step.push((u32::try_from(index).unwrap_or(u32::MAX), token, position));
                }
                if generated[0].len() >= max_tokens as usize {
                    break;
                }
                let sequences = step
                    .iter()
                    .map(|(sequence, token, position)| {
                        (*sequence, std::slice::from_ref(token), *position)
                    })
                    .collect::<Vec<_>>();
                logits = session
                    .decode_multi_sequence(&sequences)
                    .map_err(|error| ServiceError::Execution(error.to_string()))?;
            }
            generation_ns = duration_ns(generation_started.elapsed());
        } else {
            for (index, tokens) in tokenized.iter().enumerate() {
                let sequence = u32::try_from(index).unwrap_or(u32::MAX);
                let prefill_started = Instant::now();
                let mut logits = session
                    .decode_sequence_tokens(tokens, 0, sequence)
                    .map_err(|error| ServiceError::Execution(error.to_string()))?;
                prefill_ns = prefill_ns.saturating_add(duration_ns(prefill_started.elapsed()));
                let generation_started = Instant::now();
                for step in 0..max_tokens {
                    let token = argmax(logits.values());
                    generated[index].push(token);
                    if step + 1 == max_tokens {
                        break;
                    }
                    let position = u32::try_from(tokens.len() + generated[index].len() - 1)
                        .map_err(|_| {
                            ServiceError::Configuration(
                                "generated position exceeds u32".to_string(),
                            )
                        })?;
                    logits = session
                        .decode_sequence_tokens(&[token], position, sequence)
                        .map_err(|error| ServiceError::Execution(error.to_string()))?;
                }
                generation_ns =
                    generation_ns.saturating_add(duration_ns(generation_started.elapsed()));
            }
        }
        let outputs = generated
            .into_iter()
            .enumerate()
            .map(|(index, tokens)| {
                let text = decode_token_text(Some(native_model), &tokens)?;
                Ok(SequenceGenerationOutput {
                    sequence: u32::try_from(index).unwrap_or(u32::MAX),
                    prompt_index: index,
                    prompt_digest: format!(
                        "len={}:fnv={:016x}",
                        prompts[index].len(),
                        fnv1a64(prompts[index].as_bytes())
                    ),
                    prompt_tokens: tokenized[index].len() as u64,
                    tokens,
                    text: Some(text),
                })
            })
            .collect::<Result<Vec<_>, ServiceError>>()?;
        Ok(SequenceGenerationReport {
            schema_version: 1,
            batched,
            max_tokens,
            requested_sequences: requested,
            effective_sequence_max: session.effective_sequence_max(),
            effective_batch_tokens: session.effective_batch_tokens(),
            prefill_ns,
            generation_ns,
            outputs,
            notes: vec![
                "greedy generation only; temperature and sampling are not varied".to_string(),
                "batched mode decodes one token per sequence in a single native batch".to_string(),
                "sequential mode keeps all sequences in one context but runs them one at a time"
                    .to_string(),
            ],
        })
    }

    /// Generate several independent requests in one context. Prefill is
    /// batched when the tokenized prompts fit `n_batch`; otherwise each
    /// sequence is prefetched sequentially through the same context and decode
    /// remains batched. Sampling state and stop conditions are per request.
    pub fn batched_generate(
        &mut self,
        requests: &[BatchedGenerationRequest],
    ) -> Result<BatchedGenerationReport, ServiceError> {
        if requests.is_empty() {
            return Err(ServiceError::Configuration(
                "batched generation requires at least one request".to_string(),
            ));
        }
        if requests.len() > 256 {
            return Err(ServiceError::Configuration(
                "batched generation supports at most 256 requests".to_string(),
            ));
        }
        for request in requests {
            if request.max_tokens == 0 {
                return Err(ServiceError::Configuration(
                    "batched generation max_tokens must be greater than zero".to_string(),
                ));
            }
            if !request.temperature.is_finite() || request.temperature < 0.0 {
                return Err(ServiceError::Configuration(
                    "batched generation temperature must be finite and non-negative".to_string(),
                ));
            }
            if let Some(top_p) = request.top_p {
                if !top_p.is_finite() || !(0.0..=1.0).contains(&top_p) {
                    return Err(ServiceError::Configuration(
                        "batched generation top_p must be in 0..=1".to_string(),
                    ));
                }
            }
        }
        self.ensure_generic_kv_mutations_allowed("batched generation")?;
        self.ensure_inference_execution_supported()?;
        self.ensure_session()?;
        let eos = self.eos_token_id();
        let tokenized = requests
            .iter()
            .map(|request| self.encode_prompt_text(&request.prompt))
            .collect::<Result<Vec<_>, _>>()?;
        if tokenized.iter().any(|tokens| tokens.is_empty()) {
            return Err(ServiceError::Configuration(
                "batched generation prompt tokenized to zero tokens".to_string(),
            ));
        }
        let max_required_tokens = tokenized
            .iter()
            .zip(requests.iter())
            .map(|(tokens, request)| tokens.len().saturating_add(request.max_tokens as usize))
            .max()
            .unwrap_or(0);
        self.ensure_adaptive_gpu_context_capacity(max_required_tokens)?;
        let native_model = self.model.as_ref().ok_or_else(|| {
            ServiceError::Configuration("batched generation requires a loaded model".to_string())
        })?;
        let session = self.session.as_mut().ok_or_else(|| {
            ServiceError::Configuration("batched generation requires a created session".to_string())
        })?;
        // Batched generation clears the KV cache; invalidate any prompt-prefix
        // cache from an earlier epoch before writing new sequences.
        self.prefix_cache = None;
        let context_per_sequence = session.context_length_per_sequence();
        let requested = u32::try_from(requests.len()).unwrap_or(u32::MAX);
        if requested > session.effective_sequence_max() {
            return Err(ServiceError::Configuration(format!(
                "batched generation has {requested} requests but context n_seq_max is {}",
                session.effective_sequence_max()
            )));
        }
        let effective_batch = session.effective_batch_tokens();
        let batch_limit = usize::try_from(effective_batch).unwrap_or(1).max(1);
        let start = Instant::now();
        session
            .try_clear_kv()
            .map_err(|error| ServiceError::Execution(format!("batched generation KV reset failed: {error}")))?;
        let total_prompt_tokens = tokenized.iter().map(Vec::len).sum::<usize>();
        let mut logits = Vec::with_capacity(tokenized.len());
        let mut prefill_ns = 0u64;
        let batched_prefill = total_prompt_tokens <= batch_limit;
        if batched_prefill {
            let sequences = tokenized
                .iter()
                .enumerate()
                .map(|(index, tokens)| {
                    (
                        u32::try_from(index).unwrap_or(u32::MAX),
                        tokens.as_slice(),
                        0u32,
                    )
                })
                .collect::<Vec<_>>();
            let prefill_started = Instant::now();
            let outputs = session
                .decode_multi_sequence(&sequences)
                .map_err(|error| ServiceError::Execution(error.to_string()))?;
            prefill_ns = duration_ns(prefill_started.elapsed());
            logits.extend(outputs);
        } else {
            for (index, tokens) in tokenized.iter().enumerate() {
                let prefill_started = Instant::now();
                let output = session
                    .decode_sequence_tokens(tokens, 0, u32::try_from(index).unwrap_or(u32::MAX))
                    .map_err(|error| ServiceError::Execution(error.to_string()))?;
                prefill_ns = prefill_ns.saturating_add(duration_ns(prefill_started.elapsed()));
                logits.push(output);
            }
        }
        let mut generated = vec![Vec::<u32>::new(); tokenized.len()];
        let mut active = vec![true; tokenized.len()];
        let mut stop_reasons = vec!["length".to_string(); tokenized.len()];
        let mut first_token_ns = vec![None::<u64>; tokenized.len()];
        let mut completion_ns = vec![0u64; tokenized.len()];
        let mut context_limited = vec![false; tokenized.len()];
        let mut effective_limits = Vec::with_capacity(tokenized.len());
        for (index, tokens) in tokenized.iter().enumerate() {
            if tokens.len() >= context_per_sequence as usize {
                return Err(ServiceError::Configuration(format!(
                    "request {index} prompt {} tokens fills per-sequence context {}",
                    tokens.len(),
                    context_per_sequence
                )));
            }
            let available = context_per_sequence as usize - tokens.len();
            let limit = usize::try_from(requests[index].max_tokens)
                .unwrap_or(usize::MAX)
                .min(available);
            if limit < requests[index].max_tokens as usize {
                context_limited[index] = true;
            }
            effective_limits.push(limit);
        }
        let samplers = requests
            .iter()
            .map(|request| {
                Sampler::new(
                    request.temperature,
                    request.top_k.map(|value| value as usize),
                    request.top_p,
                )
            })
            .collect::<Vec<_>>();
        let mut rngs = requests
            .iter()
            .map(|request| StdRng::seed_from_u64(request.seed))
            .collect::<Vec<_>>();
        let decode_started = Instant::now();
        let max_steps = effective_limits.iter().copied().max().unwrap_or(0);
        for step in 0..max_steps {
            let mut step_tokens = Vec::new();
            let mut step_sequences = Vec::new();
            for index in 0..requests.len() {
                if !active[index] || step >= effective_limits[index] {
                    continue;
                }
                let token = samplers[index]
                    .sample_checked_with_rng(logits[index].values(), &mut rngs[index])
                    .map_err(|error| {
                        ServiceError::Execution(format!("sampling failed: {error}"))
                    })?;
                generated[index].push(token);
                if first_token_ns[index].is_none() {
                    first_token_ns[index] = Some(duration_ns(start.elapsed()));
                }
                let stop = eos == Some(token)
                    || requests[index].stop_tokens.contains(&token)
                    || generated[index].len() >= effective_limits[index];
                if stop {
                    active[index] = false;
                    stop_reasons[index] = if eos == Some(token) {
                        "eos".to_string()
                    } else if requests[index].stop_tokens.contains(&token) {
                        "stop".to_string()
                    } else {
                        "length".to_string()
                    };
                    completion_ns[index] = duration_ns(start.elapsed());
                    continue;
                }
                let position = u32::try_from(tokens_len(&tokenized[index], &generated[index]))
                    .map_err(|_| {
                        ServiceError::Configuration(
                            "batched generation position exceeds u32".to_string(),
                        )
                    })?;
                step_tokens.push(token);
                step_sequences.push((u32::try_from(index).unwrap_or(u32::MAX), position));
            }
            if step_sequences.is_empty() {
                break;
            }
            if !active.iter().any(|value| *value) {
                break;
            }
            let sequences = step_sequences
                .iter()
                .enumerate()
                .map(|(index, (sequence, position))| {
                    (
                        *sequence,
                        std::slice::from_ref(&step_tokens[index]),
                        *position,
                    )
                })
                .collect::<Vec<_>>();
            let outputs = session
                .decode_multi_sequence(&sequences)
                .map_err(|error| ServiceError::Execution(error.to_string()))?;
            for (index, (sequence, _)) in step_sequences.iter().enumerate() {
                logits[usize::try_from(*sequence).unwrap_or(0)] =
                    outputs.get(index).cloned().ok_or_else(|| {
                        ServiceError::Execution(
                            "batched decode returned too few logits".to_string(),
                        )
                    })?;
            }
        }
        let decode_ns = duration_ns(decode_started.elapsed());
        for index in 0..requests.len() {
            if completion_ns[index] == 0 {
                completion_ns[index] = duration_ns(start.elapsed());
            }
            if stop_reasons[index] == "length" && context_limited[index] {
                stop_reasons[index] = "context".to_string();
            }
        }
        let outputs = generated
            .into_iter()
            .enumerate()
            .map(|(index, tokens)| {
                let text = decode_token_text(Some(native_model), &tokens)?;
                Ok(BatchedGenerationOutput {
                    request_index: index,
                    prompt_tokens: tokenized[index].len() as u64,
                    tokens,
                    text: Some(text),
                    stop_reason: stop_reasons[index].clone(),
                    context_limited: context_limited[index],
                    first_token_ns: first_token_ns[index],
                    completion_ns: completion_ns[index],
                })
            })
            .collect::<Result<Vec<_>, ServiceError>>()?;
        Ok(BatchedGenerationReport {
            schema_version: 1,
            batched_prefill,
            effective_sequence_max: session.effective_sequence_max(),
            effective_batch_tokens: effective_batch,
            context_length_per_sequence: context_per_sequence,
            prefill_ns,
            decode_ns,
            outputs,
            notes: vec![
                "each request samples with an independent seeded RNG".to_string(),
                "EOS and per-request stop tokens are honored independently".to_string(),
                if batched_prefill {
                    "prefill was one native multi-sequence batch".to_string()
                } else {
                    "prompt tokens exceeded n_batch; prefill was sequential and decode remained batched"
                        .to_string()
                },
            ],
        })
    }

    /// Run a genuine iteration-level continuous session.
    ///
    /// New requests are admitted at iteration boundaries while existing
    /// sequences are decoding, and completed sequences are removed through
    /// ForgeCore's owned KV memory handle. The session owns the scheduler,
    /// admission, per-request sampling and reservation ledger; this method
    /// only adapts the live ForgeCore context to the continuous engine trait.
    pub fn continuous_generate(
        &mut self,
        input: ContinuousGenerationInput,
    ) -> Result<ContinuousSessionReport, ServiceError> {
        if input.requests.is_empty() {
            return Err(ServiceError::Configuration(
                "continuous generation requires at least one request".to_string(),
            ));
        }
        self.ensure_generic_kv_mutations_allowed("continuous generation")?;
        self.ensure_inference_execution_supported()?;
        self.ensure_session()?;
        let prompt_tokens_list = input
            .requests
            .iter()
            .map(|request| self.encode_prompt_text(&request.prompt))
            .collect::<Result<Vec<_>, _>>()?;
        let eos = self.eos_token_id();
        let required_tokens = input
            .requests
            .iter()
            .zip(prompt_tokens_list.iter())
            .map(|(request, tokens)| tokens.len().saturating_add(request.max_tokens as usize))
            .sum::<usize>();
        self.ensure_adaptive_gpu_context_capacity(required_tokens)?;
        let native_model = self.model.as_ref().ok_or_else(|| {
            ServiceError::Configuration("continuous generation requires a loaded model".to_string())
        })?;
        let session = self.session.as_mut().ok_or_else(|| {
            ServiceError::Configuration(
                "continuous generation requires a created session".to_string(),
            )
        })?;
        // Continuous execution owns per-sequence KV state; any cached prefix
        // belongs to a previous single-sequence epoch.
        self.prefix_cache = None;
        if input.config.max_active as u32 > session.effective_sequence_max() {
            return Err(ServiceError::Configuration(format!(
                "continuous max_active {} exceeds native n_seq_max {}",
                input.config.max_active,
                session.effective_sequence_max()
            )));
        }
        let context_length = session.context_length_per_sequence();
        let mut config = input.config;
        config.max_batch_tokens = config
            .max_batch_tokens
            .min(session.effective_batch_tokens())
            .max(1);
        config.max_prefill_tokens_per_iteration = config
            .max_prefill_tokens_per_iteration
            .min(config.max_batch_tokens)
            .max(1);
        let mut requests = Vec::with_capacity(input.requests.len());
        for (index, (request, prompt_tokens)) in input
            .requests
            .iter()
            .zip(prompt_tokens_list.into_iter())
            .enumerate()
        {
            if prompt_tokens.is_empty() {
                return Err(ServiceError::Configuration(format!(
                    "continuous request {index} tokenized to zero tokens"
                )));
            }
            requests.push(ContinuousRequest {
                request_id: u64::try_from(index)
                    .ok()
                    .and_then(|index| index.checked_add(1))
                    .ok_or_else(|| {
                        ServiceError::Configuration(
                            "continuous request index exceeds u64".to_string(),
                        )
                    })?,
                prompt: request.prompt.clone(),
                prompt_tokens,
                max_tokens: request.max_tokens,
                sampling: crate::runtime_intel::scheduler::SamplingSpec {
                    temperature: request.temperature,
                    top_k: request.top_k,
                    top_p: request.top_p,
                    seed: request.seed,
                },
                stop_tokens: request.stop_tokens.clone(),
                priority: request.priority,
                weight: request.weight,
                deadline_ms: request.deadline_ms,
                arrival_iteration: request.arrival_iteration,
                arrival_after_ms: request.arrival_after_ms,
                cancel_iteration: request.cancel_iteration,
                estimated_host_bytes: request.estimated_host_bytes,
                estimated_vram_bytes: request.estimated_vram_bytes,
            });
        }
        let run_input = ContinuousRunInput {
            session_id: input.session_id,
            workload_id: input.workload_id,
            plan_id: input.plan_id,
            gep: input.gep,
            requests,
            config,
            policy: input.policy,
            confirmed: input.confirmed,
            host_budget_bytes: input.host_budget_bytes,
            vram_budget_bytes: input.vram_budget_bytes,
            headroom_bytes: input.headroom_bytes,
            vram_domain: input.vram_domain,
            configuration_version: input.configuration_version,
            drain_at_iteration: input.drain_at_iteration,
            target_duration_ms: input.target_duration_ms,
        };
        let mut engine = ForgeCoreContinuousEngine {
            session,
            eos,
            context_length,
        };
        let mut controller = crate::runtime_intel::controller::ExecutionController::new();
        let mut report = controller
            .execute_continuous(run_input, &mut engine)
            .map_err(ServiceError::Execution)?;
        for outcome in &mut report.outcomes {
            if !outcome.generated_tokens.is_empty() {
                outcome.text = Some(decode_token_text(
                    Some(native_model),
                    &outcome.generated_tokens,
                )?);
            }
        }
        Ok(report)
    }

    fn pipeline_backend(&self) -> PipelineResidencyBackend {
        if self.bounded_cpu_policy.is_some() {
            PipelineResidencyBackend::CpuBounded
        } else if let Some(policy) = self.gpu_execution_policy.as_ref() {
            match policy.expert_residency_strategy {
                GpuExpertResidencyStrategy::DeviceModelExternalResidency => {
                    PipelineResidencyBackend::RamforgeManagedExternalBridge
                }
                GpuExpertResidencyStrategy::HostResidentMoeCache => {
                    PipelineResidencyBackend::ProviderNativeMoeCache
                }
            }
        } else {
            PipelineResidencyBackend::Unmanaged
        }
    }

    fn pipeline_strategy_label(&self) -> Option<String> {
        if self.bounded_cpu_policy.is_some() {
            Some("cpu_bounded".to_string())
        } else {
            self.gpu_execution_policy.as_ref().map(|policy| {
                match policy.expert_residency_strategy {
                    GpuExpertResidencyStrategy::DeviceModelExternalResidency => {
                        "gpu_partial_external_expert_residency".to_string()
                    }
                    GpuExpertResidencyStrategy::HostResidentMoeCache => {
                        "gpu_partial_host_resident_moe_cache".to_string()
                    }
                }
            })
        }
    }

    fn pipeline_live_stage(&self) -> HybridPipelineStage {
        match self.state {
            ServiceState::Empty => HybridPipelineStage::Unloaded,
            ServiceState::ModelLoaded => HybridPipelineStage::Admitted,
            ServiceState::Generating => HybridPipelineStage::Executing,
            ServiceState::Failed => HybridPipelineStage::Failed,
            ServiceState::Terminated => HybridPipelineStage::Released,
            ServiceState::Ready => {
                if self.pending_pipeline.is_some() {
                    match self.hybrid_pipeline.current_stage() {
                        HybridPipelineStage::Staging => HybridPipelineStage::Staging,
                        _ => HybridPipelineStage::Transferring,
                    }
                } else {
                    HybridPipelineStage::Ready
                }
            }
        }
    }

    fn build_pipeline_residency_summary(
        &self,
        backend: PipelineResidencyBackend,
        strategy: Option<&str>,
    ) -> PipelineResidencySummary {
        let mut entries: Vec<PipelineResidencyEntry> = Vec::new();
        let mut notes: Vec<String> = Vec::new();
        let session_live = self.session.is_some();
        match backend {
            PipelineResidencyBackend::CpuBounded => {
                if let Some(residency) = self.bounded_cpu_residency.as_ref() {
                    let verified = residency.is_verified();
                    let layers: Vec<u32> = (0..self.layer_devices.len() as u32).collect();
                    entries.push(PipelineResidencyEntry {
                        unit_id: "cpu_bounded_model_tensors".to_string(),
                        scope: "model_tensors".to_string(),
                        layers,
                        layer: None,
                        expert: None,
                        state: if verified {
                            PipelineResidencyState::ResidentHost
                        } else {
                            PipelineResidencyState::Unavailable
                        },
                        verification: if verified {
                            PipelineResidencyVerification::VerifiedNativeReadback
                        } else {
                            PipelineResidencyVerification::LogicalIntentOnly
                        },
                        bytes: Some(residency.model_tensor_bytes),
                        active_refs: None,
                        source: "bounded_cpu_tensor_residency_readback".to_string(),
                        detail: Some(format!(
                            "tensor_count={} host_tensors={} file_backed_tensors={} file_backed_verified={} host_only_verified={}",
                            residency.tensor_count,
                            residency.host_tensor_count,
                            residency.file_backed_tensor_count,
                            residency.file_backed_verified,
                            residency.host_only_verified
                        )),
                    });
                    if let Some(context_bytes) = residency.observed_host_context_bytes {
                        let compute_bytes = residency.observed_host_compute_bytes.unwrap_or(0);
                        let verified_context =
                            residency.observed_context_within_admission != Some(false);
                        entries.push(PipelineResidencyEntry {
                            unit_id: "cpu_bounded_context_state".to_string(),
                            scope: "native_context_and_compute".to_string(),
                            layers: Vec::new(),
                            layer: None,
                            expert: None,
                            state: if verified_context {
                                PipelineResidencyState::ResidentHost
                            } else {
                                PipelineResidencyState::Unavailable
                            },
                            verification: if residency.observed_context_within_admission.is_some() {
                                PipelineResidencyVerification::VerifiedNativeReadback
                            } else {
                                PipelineResidencyVerification::LogicalIntentOnly
                            },
                            bytes: Some(context_bytes.saturating_add(compute_bytes)),
                            active_refs: None,
                            source: "native_memory_breakdown_host_context".to_string(),
                            detail: Some(format!(
                                "context_bytes={context_bytes} compute_bytes={compute_bytes} within_admission={:?}",
                                residency.observed_context_within_admission
                            )),
                        });
                    }
                } else if self.model.is_some() {
                    entries.push(PipelineResidencyEntry {
                        unit_id: "cpu_bounded_model_tensors".to_string(),
                        scope: "model_tensors".to_string(),
                        layers: Vec::new(),
                        layer: None,
                        expert: None,
                        state: PipelineResidencyState::Requested,
                        verification: PipelineResidencyVerification::LogicalIntentOnly,
                        bytes: None,
                        active_refs: None,
                        source: "bounded_cpu_policy".to_string(),
                        detail: Some("bounded CPU policy configured but tensor residency readback is unavailable".to_string()),
                    });
                }
                notes.push("CPU bounded residency is verified from native tensor storage readback (host/file-backed); no device expert cache exists.".to_string());
            }
            PipelineResidencyBackend::ProviderNativeMoeCache => {
                let layer_devices = &self.layer_devices;
                let gpu_layers: Vec<u32> = layer_devices
                    .iter()
                    .enumerate()
                    .filter(|(_, label)| label.to_ascii_lowercase().starts_with("gpu"))
                    .map(|(index, _)| index as u32)
                    .collect();
                let cpu_layers: Vec<u32> = layer_devices
                    .iter()
                    .enumerate()
                    .filter(|(_, label)| {
                        let lower = label.to_ascii_lowercase();
                        lower.starts_with("cpu") || lower.is_empty() || lower == "unknown"
                    })
                    .map(|(index, _)| index as u32)
                    .collect();
                if !layer_devices.is_empty() {
                    if !gpu_layers.is_empty() {
                        entries.push(PipelineResidencyEntry {
                            unit_id: "device_transformer_layers".to_string(),
                            scope: "model_layer_placement".to_string(),
                            layers: gpu_layers,
                            layer: None,
                            expert: None,
                            state: if session_live {
                                PipelineResidencyState::ResidentDevice
                            } else {
                                PipelineResidencyState::Unavailable
                            },
                            verification: if session_live {
                                PipelineResidencyVerification::VerifiedNativePlacement
                            } else {
                                PipelineResidencyVerification::LogicalIntentOnly
                            },
                            bytes: None,
                            active_refs: None,
                            source: "native_layer_device_readback".to_string(),
                            detail: Some("layer labels from native model readback; per-layer bytes not exposed".to_string()),
                        });
                    }
                    if !cpu_layers.is_empty() {
                        entries.push(PipelineResidencyEntry {
                            unit_id: "host_transformer_layers".to_string(),
                            scope: "model_layer_placement".to_string(),
                            layers: cpu_layers,
                            layer: None,
                            expert: None,
                            state: if session_live {
                                PipelineResidencyState::ResidentHost
                            } else {
                                PipelineResidencyState::Unavailable
                            },
                            verification: if session_live {
                                PipelineResidencyVerification::VerifiedNativePlacement
                            } else {
                                PipelineResidencyVerification::LogicalIntentOnly
                            },
                            bytes: None,
                            active_refs: None,
                            source: "native_layer_device_readback".to_string(),
                            detail: Some(
                                "CPU-resident model layers remain provider/native managed"
                                    .to_string(),
                            ),
                        });
                    }
                } else if let Some(admission) = self.gpu_execution_admission() {
                    entries.push(PipelineResidencyEntry {
                        unit_id: "planned_device_transformer_layers".to_string(),
                        scope: "model_layer_placement".to_string(),
                        layers: admission.offloaded_transformer_layers.clone(),
                        layer: None,
                        expert: None,
                        state: PipelineResidencyState::Requested,
                        verification: PipelineResidencyVerification::LogicalIntentOnly,
                        bytes: None,
                        active_refs: None,
                        source: "gpu_admission_plan".to_string(),
                        detail: Some(
                            "admission plan only; live native layer-device readback unavailable"
                                .to_string(),
                        ),
                    });
                }
                if let Some(residency) = self.gpu_execution_residency.as_ref() {
                    if let Some(host) = residency.host_resident_experts.as_ref() {
                        entries.push(PipelineResidencyEntry {
                            unit_id: "host_resident_routed_experts".to_string(),
                            scope: "routed_expert_layers".to_string(),
                            layers: host.offloaded_routed_layers.clone(),
                            layer: None,
                            expert: None,
                            state: if host.verified {
                                PipelineResidencyState::ResidentHost
                            } else {
                                PipelineResidencyState::Unavailable
                            },
                            verification: if host.verified {
                                PipelineResidencyVerification::VerifiedNativeReadback
                            } else {
                                PipelineResidencyVerification::LogicalIntentOnly
                            },
                            bytes: Some(host.tensor_bytes),
                            active_refs: None,
                            source: "provider_native_host_resident_expert_readback".to_string(),
                            detail: Some(format!(
                                "tensor_count={} all_host_resident={} all_file_backed={} all_not_cuda_device={}",
                                host.tensor_count,
                                host.all_host_resident,
                                host.all_file_backed,
                                host.all_not_cuda_device
                            )),
                        });
                    } else if let Some(admission) = self.gpu_execution_admission() {
                        if admission.host_resident_routed_expert_bytes > 0 {
                            entries.push(PipelineResidencyEntry {
                                unit_id: "host_resident_routed_experts".to_string(),
                                scope: "routed_expert_layers".to_string(),
                                layers: Vec::new(),
                                layer: None,
                                expert: None,
                                state: PipelineResidencyState::Unavailable,
                                verification: PipelineResidencyVerification::Unavailable,
                                bytes: Some(admission.host_resident_routed_expert_bytes),
                                active_refs: None,
                                source: "gpu_admission_plan".to_string(),
                                detail: Some("native host-resident expert verification report unavailable; admitted bytes are intent only".to_string()),
                            });
                        }
                    }
                    let configured_cache = residency.native_moe_cache_configured_bytes.max(
                        self.gpu_execution_admission()
                            .map(|decision| decision.projected_moe_cache_bytes)
                            .unwrap_or(0),
                    );
                    if configured_cache > 0 {
                        entries.push(PipelineResidencyEntry {
                            unit_id: "native_moe_cache_configuration".to_string(),
                            scope: "device_moe_cache".to_string(),
                            layers: Vec::new(),
                            layer: None,
                            expert: None,
                            state: PipelineResidencyState::Unknown,
                            verification: PipelineResidencyVerification::LogicalIntentOnly,
                            bytes: Some(configured_cache),
                            active_refs: None,
                            source: "gpu_admission_cache_projection".to_string(),
                            detail: Some("configured/projected cache bytes only; provider exposes no runtime cache occupancy/readback API".to_string()),
                        });
                    }
                } else if let Some(admission) = self.gpu_execution_admission() {
                    if admission.projected_moe_cache_bytes > 0 {
                        entries.push(PipelineResidencyEntry {
                            unit_id: "native_moe_cache_configuration".to_string(),
                            scope: "device_moe_cache".to_string(),
                            layers: Vec::new(),
                            layer: None,
                            expert: None,
                            state: PipelineResidencyState::Requested,
                            verification: PipelineResidencyVerification::LogicalIntentOnly,
                            bytes: Some(admission.projected_moe_cache_bytes),
                            active_refs: None,
                            source: "gpu_admission_cache_projection".to_string(),
                            detail: Some("configured/projected cache bytes only; no live native residency readback".to_string()),
                        });
                    }
                }
                notes.push("Provider-native MoE cache content residency, occupancy, hits, misses and evictions are provider-owned and not exposed by the pinned provider API; they are reported as unavailable (null), never zero, and cache bytes are admission/configuration intent unless a native readback exists.".to_string());
                notes.push("Native layer-device readback and host-resident tensor storage readback are provider facts; they do not claim continuous device residency of per-expert callback-scoped windows.".to_string());
            }
            PipelineResidencyBackend::RamforgeManagedExternalBridge => {
                if let Some(bridge) = self.cuda_dynamic_expert_boundary.as_ref() {
                    match bridge.manager().snapshot(bridge.host_budget()) {
                        Ok(snapshot) => {
                            for entry in snapshot.entries.iter() {
                                let state = match entry.state {
                                    crate::expert_cache::ExpertResidencyState::HostResident => {
                                        PipelineResidencyState::ResidentHost
                                    }
                                    crate::expert_cache::ExpertResidencyState::InUseHost => {
                                        PipelineResidencyState::InUseHost
                                    }
                                    crate::expert_cache::ExpertResidencyState::LoadingHost => {
                                        PipelineResidencyState::Transferring
                                    }
                                    crate::expert_cache::ExpertResidencyState::StorageBacked => {
                                        PipelineResidencyState::Unknown
                                    }
                                };
                                entries.push(PipelineResidencyEntry {
                                    unit_id: format!(
                                        "expert:{}:{}",
                                        entry.expert.layer, entry.expert.expert
                                    ),
                                    scope: "cached_expert_host_weights".to_string(),
                                    layers: vec![entry.expert.layer],
                                    layer: Some(entry.expert.layer),
                                    expert: Some(entry.expert.expert),
                                    state,
                                    verification: PipelineResidencyVerification::RamforgeManagedCache,
                                    bytes: Some(entry.bytes),
                                    active_refs: Some(entry.active_refs),
                                    source: "ramforge_expert_cache_manager".to_string(),
                                    detail: Some(format!(
                                        "active_refs={} demand_count={} access_count={} prefetch_pending={} last_demand_window={:?} last_reuse_distance_windows={:?}",
                                        entry.active_refs,
                                        entry.demand_count,
                                        entry.access_count,
                                        entry.prefetch_pending,
                                        entry.last_demand_window,
                                        entry.last_reuse_distance_windows
                                    )),
                                });
                            }
                        }
                        Err(error) => notes.push(format!(
                            "RAMforge expert cache snapshot unavailable: {error}"
                        )),
                    }
                    let stats = bridge.stats();
                    let pending = stats.provider_async_submitted_jobs.saturating_sub(
                        stats
                            .provider_async_completed_jobs
                            .saturating_add(stats.provider_async_failed_jobs),
                    );
                    let active_state = if stats.active_windows > 0 {
                        PipelineResidencyState::InUseDevice
                    } else if stats.provider_async_staging_bytes_outstanding > 0 || pending > 0 {
                        PipelineResidencyState::Transferring
                    } else {
                        PipelineResidencyState::Available
                    };
                    entries.push(PipelineResidencyEntry {
                        unit_id: "external_bridge_callback_residency".to_string(),
                        scope: "callback_scoped_device_and_staging".to_string(),
                        layers: Vec::new(),
                        layer: None,
                        expert: None,
                        state: active_state,
                        verification: PipelineResidencyVerification::ProviderReported,
                        bytes: Some(
                            stats
                                .device_bytes_outstanding
                                .max(stats.provider_async_staging_bytes_outstanding),
                        ),
                        active_refs: Some(stats.active_windows.min(u32::MAX as u64) as u32),
                        source: "ramforge_bridge_stats_over_provider_jobs".to_string(),
                        detail: Some(format!(
                            "active_windows={} pending_releases={} device_bytes_outstanding={} host_staging_bytes_outstanding={} provider_staging_bytes_outstanding={} provider_pending_jobs={} provider_failed_jobs={} publication_failures={} last_error={:?}",
                            stats.active_windows,
                            stats.pending_releases,
                            stats.device_bytes_outstanding,
                            stats.host_staging_bytes_outstanding,
                            stats.provider_async_staging_bytes_outstanding,
                            pending,
                            stats.provider_async_failed_jobs,
                            stats.provider_async_publication_failures,
                            stats.last_error
                        )),
                    });
                    notes.push("RAMforge-managed cache entries reflect the RAMforge host expert cache manager (logical managed-cache state), not provider-native resident-device verification; device residency is callback-scoped and provider jobs/release are tracked separately.".to_string());
                    notes.push("Bridge active windows/outstanding bytes/provider job counts are RAMforge bridge observations; provider completion/lifetime facts remain authoritative and post-close residual checks remain in unload/recovery.".to_string());
                } else if self.gpu_execution_admission().is_some() {
                    entries.push(PipelineResidencyEntry {
                        unit_id: "planned_external_expert_residency".to_string(),
                        scope: "external_bridge".to_string(),
                        layers: Vec::new(),
                        layer: None,
                        expert: None,
                        state: PipelineResidencyState::Requested,
                        verification: PipelineResidencyVerification::LogicalIntentOnly,
                        bytes: None,
                        active_refs: None,
                        source: "gpu_admission_plan".to_string(),
                        detail: Some("external residency admitted in plan, but no live CUDA dynamic expert bridge is attached for this context".to_string()),
                    });
                }
            }
            PipelineResidencyBackend::Unmanaged => {
                if let Some(admission) = self.gpu_execution_admission() {
                    entries.push(PipelineResidencyEntry {
                        unit_id: "gpu_admission_plan".to_string(),
                        scope: "model_layer_placement".to_string(),
                        layers: admission.offloaded_transformer_layers.clone(),
                        layer: None,
                        expert: None,
                        state: PipelineResidencyState::Requested,
                        verification: PipelineResidencyVerification::LogicalIntentOnly,
                        bytes: None,
                        active_refs: None,
                        source: "gpu_admission_plan".to_string(),
                        detail: Some("GPU admission is attached but no hybrid expert-residency strategy is active; logical placement intent only".to_string()),
                    });
                }
                notes.push("No bounded CPU or GPU/MoE hybrid strategy policy is attached; pipeline residency is unmanaged/logical intent only.".to_string());
            }
        }
        if let Some(lifecycle) = self.staging_lifecycle() {
            for staged in self.current_staged_status() {
                entries.push(PipelineResidencyEntry {
                    unit_id: format!("staged_layer:{}", staged.layer),
                    scope: "staged_device_layer".to_string(),
                    layers: vec![staged.layer],
                    layer: Some(staged.layer),
                    expert: None,
                    state: PipelineResidencyState::ResidentDevice,
                    verification: PipelineResidencyVerification::VerifiedNativeReadback,
                    bytes: Some(staged.device_bytes),
                    active_refs: None,
                    source: "native_staged_layer_readback".to_string(),
                    detail: Some(format!(
                        "tensor_count={} graph_substitutions={} promoted_from_standby={}",
                        staged.tensor_count,
                        staged.graph_substitutions,
                        staged.promoted_from_standby
                    )),
                });
            }
            if self.pending_pipeline.is_some()
                || lifecycle.pending_layers > 0
                || lifecycle.pending_bytes > 0
            {
                let (state, state_detail) = match self.pending_pipeline.as_ref() {
                    Some(pending) if pending.host.is_some() => (
                        PipelineResidencyState::Transferring,
                        "host read complete; H2D batch submitted on staging engine; completion not yet proven",
                    ),
                    Some(pending) if pending.read_job.is_some() => (
                        PipelineResidencyState::StagingHost,
                        "host read job in progress; device transfer not yet submitted",
                    ),
                    _ => (
                        PipelineResidencyState::PendingCommit,
                        "native pending slot prepared; awaiting graph invalidation/commit",
                    ),
                };
                entries.push(PipelineResidencyEntry {
                    unit_id: "staged_layer_pending".to_string(),
                    scope: "staged_layer_pending".to_string(),
                    layers: lifecycle.pending_layer_ids.clone(),
                    layer: None,
                    expert: None,
                    state,
                    verification: PipelineResidencyVerification::VerifiedNativeReadback,
                    bytes: Some(lifecycle.pending_bytes),
                    active_refs: None,
                    source: "native_staging_state".to_string(),
                    detail: Some(format!(
                        "pending_layers={} pending_bytes={} state={state_detail}; pending slot is not active graph residency and in-flight transfer is not proof of transfer/compute overlap",
                        lifecycle.pending_layers, lifecycle.pending_bytes
                    )),
                });
            }
            if lifecycle.standby_layers > 0 || lifecycle.standby_bytes > 0 {
                entries.push(PipelineResidencyEntry {
                    unit_id: "staged_layer_standby".to_string(),
                    scope: "staged_layer_standby".to_string(),
                    layers: lifecycle.standby_layer_ids.clone(),
                    layer: None,
                    expert: None,
                    state: PipelineResidencyState::Available,
                    verification: PipelineResidencyVerification::VerifiedNativeReadback,
                    bytes: Some(lifecycle.standby_bytes),
                    active_refs: None,
                    source: "native_staging_state".to_string(),
                    detail: Some(format!(
                        "standby_layers={} standby_bytes={} standby_limit_bytes={} standby_hits={}",
                        lifecycle.standby_layers,
                        lifecycle.standby_bytes,
                        lifecycle.standby_limit_bytes,
                        lifecycle.standby_hits
                    )),
                });
            }
            if lifecycle.pool_buffers > 0 || lifecycle.pool_bytes > 0 {
                entries.push(PipelineResidencyEntry {
                    unit_id: "staging_pool_buffers".to_string(),
                    scope: "staged_layer_pool".to_string(),
                    layers: Vec::new(),
                    layer: None,
                    expert: None,
                    state: PipelineResidencyState::Available,
                    verification: PipelineResidencyVerification::VerifiedNativeReadback,
                    bytes: Some(lifecycle.pool_bytes),
                    active_refs: None,
                    source: "native_staging_state".to_string(),
                    detail: Some(format!(
                        "pool_buffers={} pool_bytes={} pool_limit_bytes={}",
                        lifecycle.pool_buffers, lifecycle.pool_bytes, lifecycle.pool_limit_bytes
                    )),
                });
            }
            notes.push(
                "Staged-layer residency entries come from native staging_state/staged_layer_info/staged_layer_at/standby_layer_at; pending slots are not active graph residency and an in-flight staging transfer is not proof of transfer/compute overlap."
                    .to_string(),
            );
        }
        let entries_total = entries.len();
        let entries_reported = entries_total.min(HYBRID_PIPELINE_RESIDENCY_REPORT_LIMIT);
        let entries_truncated = entries_total > entries_reported;
        let verified_native_entries = entries
            .iter()
            .filter(|entry| {
                matches!(
                    entry.verification,
                    PipelineResidencyVerification::VerifiedNativeReadback
                        | PipelineResidencyVerification::VerifiedNativePlacement
                )
            })
            .count();
        let ramforge_managed_entries = entries
            .iter()
            .filter(|entry| {
                entry.verification == PipelineResidencyVerification::RamforgeManagedCache
            })
            .count();
        let logical_intent_entries = entries
            .iter()
            .filter(|entry| entry.verification == PipelineResidencyVerification::LogicalIntentOnly)
            .count();
        let unavailable_entries = entries
            .iter()
            .filter(|entry| entry.verification == PipelineResidencyVerification::Unavailable)
            .count();
        let mut state_counts = std::collections::BTreeMap::new();
        for entry in &entries {
            *state_counts
                .entry(entry.state.label().to_string())
                .or_insert(0) += 1;
        }
        entries.truncate(entries_reported);
        PipelineResidencySummary {
            backend,
            strategy: strategy.map(ToString::to_string),
            entries_total,
            entries_reported,
            entries_truncated,
            verified_native_entries,
            ramforge_managed_entries,
            logical_intent_entries,
            unavailable_entries,
            state_counts,
            entries,
            notes,
        }
    }

    fn build_pipeline_cache_summary(
        &self,
        backend: PipelineResidencyBackend,
    ) -> PipelineCacheSummary {
        match backend {
            PipelineResidencyBackend::RamforgeManagedExternalBridge => {
                if let Some(bridge) = self.cuda_dynamic_expert_boundary.as_ref() {
                    match bridge.manager().snapshot(bridge.host_budget()) {
                        Ok(snapshot) => {
                            let active_refs: u64 = snapshot
                                .entries
                                .iter()
                                .map(|entry| entry.active_refs as u64)
                                .sum();
                            let capacity = snapshot.config.weight.resident_capacity_bytes;
                            let observed = snapshot.weights.stats.current_bytes;
                            let observed_capacity_utilization_bps = (capacity > 0).then(|| {
                                ((u128::from(observed) * 10_000 / u128::from(capacity)).min(10_000))
                                    as u32
                            });
                            let observed_working_set_capacity_bps = (capacity > 0).then(|| {
                                let ratio = u128::from(snapshot.stats.observed_unique_demand_bytes)
                                    .saturating_mul(10_000)
                                    / u128::from(capacity);
                                u32::try_from(ratio).unwrap_or(u32::MAX)
                            });
                            PipelineCacheSummary {
                                source: "ramforge_managed_expert_cache_manager".to_string(),
                                telemetry_available: true,
                                unavailable_reason: None,
                                capacity_bytes: Some(capacity),
                                configured_bytes: Some(capacity),
                                observed_entries: Some(snapshot.entries.len() as u64),
                                observed_bytes: Some(observed),
                                active_refs: Some(active_refs),
                                hits: Some(snapshot.stats.demand_hits),
                                misses: Some(snapshot.stats.demand_misses),
                                evictions: Some(snapshot.stats.demand_evictions),
                                evicted_bytes: Some(snapshot.stats.demand_evicted_bytes),
                                hit_rate_bps: snapshot.stats.demand_hit_rate_bps(),
                                staging_capacity_bytes: Some(snapshot.config.weight.staging_bytes),
                                staging_charge_bytes: Some(
                                    snapshot.weights.stats.staging_charge_bytes,
                                ),
                                active_windows: Some(snapshot.stats.active_windows),
                                demand_windows: Some(snapshot.stats.demand_windows),
                                demand_requests: Some(snapshot.stats.demand_requests),
                                demand_load_ns: Some(snapshot.stats.demand_load_ns),
                                mean_demand_load_ns: snapshot.stats.mean_demand_load_ns(),
                                demand_bytes_requested: Some(snapshot.stats.demand_bytes_requested),
                                demand_bytes_loaded: Some(snapshot.stats.demand_bytes_loaded),
                                demand_physical_bytes_read: Some(
                                    snapshot.stats.demand_physical_bytes_read,
                                ),
                                window_rollbacks: Some(snapshot.stats.window_rollbacks),
                                prefetch_runs: Some(snapshot.stats.prefetch.runs),
                                prefetch_attempted: Some(snapshot.stats.prefetch.attempted),
                                prefetch_loaded_units: Some(snapshot.stats.prefetch.loaded_units),
                                prefetch_loaded_bytes: Some(snapshot.stats.prefetch.loaded_bytes),
                                prefetch_useful_bytes: Some(snapshot.stats.prefetch.useful_bytes),
                                prefetch_wasted_bytes: Some(snapshot.stats.prefetch.wasted_bytes),
                                prefetch_pending_units: Some(
                                    snapshot.stats.prefetch.pending_unused_units,
                                ),
                                prefetch_pending_bytes: Some(
                                    snapshot.stats.prefetch.pending_unused_bytes,
                                ),
                                prefetch_skipped_backpressure: Some(
                                    snapshot.stats.prefetch.skipped_backpressure,
                                ),
                                observed_capacity_utilization_bps,
                                observed_unique_demand_experts: Some(
                                    snapshot.stats.observed_unique_demand_experts,
                                ),
                                observed_unique_demand_bytes: Some(
                                    snapshot.stats.observed_unique_demand_bytes,
                                ),
                                observed_peak_resident_bytes: Some(
                                    snapshot.stats.peak_resident_bytes,
                                ),
                                observed_working_set_capacity_bps,
                                observed_reuse_events: Some(snapshot.stats.observed_reuse_events),
                                observed_reused_experts: Some(
                                    snapshot.stats.observed_reused_experts,
                                ),
                                observed_reuse_distance_windows_sum: Some(
                                    snapshot.stats.observed_reuse_distance_windows_sum,
                                ),
                                observed_reuse_distance_windows_max: Some(
                                    snapshot.stats.observed_reuse_distance_windows_max,
                                ),
                                observed_mean_reuse_distance_windows: snapshot
                                    .stats
                                    .mean_reuse_distance_windows(),
                                observed_reuse_distance_1_window: Some(
                                    snapshot.stats.observed_reuse_distance_1_window,
                                ),
                                observed_reuse_distance_2_4_windows: Some(
                                    snapshot.stats.observed_reuse_distance_2_4_windows,
                                ),
                                observed_reuse_distance_5_16_windows: Some(
                                    snapshot.stats.observed_reuse_distance_5_16_windows,
                                ),
                                observed_reuse_distance_over_16_windows: Some(
                                    snapshot.stats.observed_reuse_distance_over_16_windows,
                                ),
                            }
                        }
                        Err(error) => PipelineCacheSummary {
                            source: "ramforge_managed_expert_cache_manager".to_string(),
                            telemetry_available: false,
                            unavailable_reason: Some(format!(
                                "RAMforge expert cache snapshot unavailable: {error}"
                            )),
                            ..PipelineCacheSummary::default()
                        },
                    }
                } else {
                    PipelineCacheSummary {
                        source: "ramforge_managed_expert_cache_manager".to_string(),
                        telemetry_available: false,
                        unavailable_reason: Some(
                            "external residency bridge is not attached to this service".to_string(),
                        ),
                        ..PipelineCacheSummary::default()
                    }
                }
            }
            PipelineResidencyBackend::ProviderNativeMoeCache => {
                let configured = self
                    .gpu_execution_residency
                    .as_ref()
                    .map(|residency| residency.native_moe_cache_configured_bytes)
                    .or_else(|| {
                        self.gpu_execution_admission()
                            .map(|decision| decision.projected_moe_cache_bytes)
                    })
                    .filter(|bytes| *bytes > 0);
                PipelineCacheSummary {
                    source: "provider_native_moe_cache".to_string(),
                    telemetry_available: false,
                    unavailable_reason: Some(
                        "pinned provider exposes no runtime native MoE cache occupancy/hit/miss/eviction telemetry API; configured bytes are RAMforge admission/configuration evidence only"
                            .to_string(),
                    ),
                    capacity_bytes: None,
                    configured_bytes: configured,
                    observed_entries: None,
                    observed_bytes: None,
                    active_refs: None,
                    hits: None,
                    misses: None,
                    evictions: None,
                    evicted_bytes: None,
                    hit_rate_bps: None,
                    staging_capacity_bytes: self
                        .gpu_execution_admission()
                        .map(|decision| decision.host_expert_staging_bytes),
                    staging_charge_bytes: None,
                    ..PipelineCacheSummary::default()
                }
            }
            PipelineResidencyBackend::CpuBounded => PipelineCacheSummary {
                source: "not_applicable_cpu_bounded".to_string(),
                telemetry_available: false,
                unavailable_reason: Some(
                    "CPU bounded execution has no device expert cache".to_string(),
                ),
                ..PipelineCacheSummary::default()
            },
            PipelineResidencyBackend::Unmanaged => PipelineCacheSummary {
                source: "not_applicable_unmanaged".to_string(),
                telemetry_available: false,
                unavailable_reason: Some("no hybrid expert-cache backend attached".to_string()),
                ..PipelineCacheSummary::default()
            },
        }
    }

    fn build_pipeline_transfer_summary(
        &self,
        backend: PipelineResidencyBackend,
        coordinator: &HybridPipelineCoordinatorSnapshot,
    ) -> PipelineTransferSummary {
        let provider_async = if backend == PipelineResidencyBackend::RamforgeManagedExternalBridge {
            crate::execution_policy::build_provider_async_expert_summary(self)
        } else {
            None
        };
        let provider_async_available = provider_async.is_some();
        let provider_async_unavailable_reason = if provider_async_available {
            None
        } else {
            Some(match backend {
                PipelineResidencyBackend::RamforgeManagedExternalBridge => {
                    "external residency bridge or provider transfer stats are unavailable".to_string()
                }
                PipelineResidencyBackend::ProviderNativeMoeCache => {
                    "provider-native MoE cache transfer accounting is provider-owned and not exposed by the pinned API".to_string()
                }
                PipelineResidencyBackend::CpuBounded => {
                    "CPU bounded execution has no device expert transfer path".to_string()
                }
                PipelineResidencyBackend::Unmanaged => {
                    "no hybrid expert transfer backend attached".to_string()
                }
            })
        };
        let lifecycle = self.staging_lifecycle();
        let pending_transfer_progress = self.pending_pipeline.as_ref().map(|pending| {
            if pending.read_job.is_some() {
                "host_read_job_pending".to_string()
            } else if pending.host.is_some() {
                match self.staging_engine.as_ref().map(|engine| engine.query()) {
                    Some(Ok(Some(_))) => "device_transfer_completed_awaiting_commit".to_string(),
                    Some(Ok(None)) => "device_transfer_in_flight_unproven_overlap".to_string(),
                    Some(Err(_)) => "device_transfer_query_unavailable".to_string(),
                    None => "device_transfer_submitted_no_engine".to_string(),
                }
            } else {
                "prepared_without_submitted_transfer".to_string()
            }
        });
        let provider_transfer_overlap_supported = lifecycle
            .as_ref()
            .map(|lifecycle| lifecycle.transfer_compute_overlap_supported);
        let staged_layers = StagedLayerTransferSummary {
            active_pending_pipeline: self.pending_pipeline.is_some(),
            lifecycle,
            prepare_operations: coordinator.scheduling.stage_prepare_operations,
            prepare_failures: coordinator.scheduling.stage_prepare_failures,
            commit_operations: coordinator.scheduling.stage_commit_operations,
            commit_failures: coordinator.scheduling.stage_commit_failures,
            abort_operations: coordinator.scheduling.stage_abort_operations,
            transfer_bytes_total: coordinator.scheduling.transfer_bytes_total,
            transfer_wait_ns_total: coordinator.scheduling.transfer_wait_ns_total,
            transfer_in_flight_at_commit_count: coordinator
                .scheduling
                .transfer_in_flight_at_commit_count,
            pending_transfer_progress,
            provider_transfer_overlap_supported,
            last_error: coordinator.last_error.clone(),
            notes: vec![
                "staged-layer pipeline is host/device layer staging, distinct from per-expert external bridge transfers; both are reported separately".to_string(),
                "provider native completion/lifetime remains authoritative; RAMforge counters are observations and do not infer completion from submission or elapsed time".to_string(),
                "pending_transfer_progress is a non-blocking staging-engine query snapshot; an in-flight query result is not evidence of transfer/compute overlap and provider reports transfer_compute_overlap_supported separately".to_string(),
            ],
        };
        let mut notes = vec![
            "provider_async_experts is produced by the same single-source summary used by execution_policy.placement: bridge counters are RAMforge observations, provider runtime stats are lifetime counters and provider transfer history sums cover only the bounded retained history".to_string(),
            "staged-layer transfer counters are RAMforge staging observations; provider native completion and lifetime remain authoritative".to_string(),
        ];
        if let Some(summary) = provider_async.as_ref() {
            notes.extend(summary.notes.iter().cloned());
        }
        PipelineTransferSummary {
            backend,
            backend_owner: backend.owner_label().to_string(),
            provider_async_available,
            provider_async_unavailable_reason,
            provider_async_experts: provider_async,
            staged_layers,
            notes,
        }
    }

    /// Coherent end-to-end hybrid pipeline report: live service/residency/
    /// transfer/staging facts plus bounded coordinator decisions/events.
    /// Never claims provider facts not exposed by the pinned API.
    pub fn hybrid_pipeline_report(&self) -> HybridPipelineReport {
        let backend = self.pipeline_backend();
        let strategy = self.pipeline_strategy_label();
        let context_id = self
            .session
            .as_ref()
            .and_then(|session| session.lifetime_state().ok())
            .map(|state| state.context_id);
        let model_instance_id = self
            .model
            .as_ref()
            .and_then(|model| model.lifetime_state().ok())
            .map(|state| state.instance_id)
            .or_else(|| {
                self.session
                    .as_ref()
                    .and_then(|session| session.model_lifetime_state().ok())
                    .map(|state| state.instance_id)
            });
        let mut coordinator = self.hybrid_pipeline.snapshot();
        let live_stage = self.pipeline_live_stage();
        coordinator.stage = live_stage;
        coordinator.backend = backend;
        coordinator.strategy = strategy.clone();
        coordinator.context_id = context_id;
        coordinator.model_instance_id = model_instance_id;
        let (successful_batches, failed_batches) =
            self.native_decode_statistics().unwrap_or((0, 0));
        let safety = self.provider_safety_observation();
        let (provider_safety_ok, provider_safety_requires_recovery) = safety_summary_flags(&safety);
        let residency = self.build_pipeline_residency_summary(backend, strategy.as_deref());
        let cache = self.build_pipeline_cache_summary(backend);
        let transfers = self.build_pipeline_transfer_summary(backend, &coordinator);
        let mut notes = vec![
            "Logical scheduling intent, admission, submitted native operations, completed operations, verified native residency, effective execution and released/quarantined resources are deliberately distinct; see stage/residency/transfers and ExecutionPolicyReport.effective_strategy.".to_string(),
            "Requested/admitted/effective strategy authority remains ExecutionPolicyReport; this report does not duplicate or override it. Native adapter decode counters are shared with ExecutionPolicyReport.native_execution.".to_string(),
            "Pipeline event history is bounded (128 events); events_evicted/events_total are explicit. Provider internal timing remains unavailable where the pinned provider exposes no phase API.".to_string(),
        ];
        if backend == PipelineResidencyBackend::ProviderNativeMoeCache {
            notes.push(
                "Provider-native MoE cache runtime occupancy/hits/misses/evictions are unavailable (null), not zero; configured bytes are admission/configuration evidence, not provider cache telemetry.".to_string(),
            );
        }
        if backend == PipelineResidencyBackend::RamforgeManagedExternalBridge {
            notes.push(
                "RAMforge-managed cache hits/misses/evictions/bytes are host expert-cache manager observations, not provider-native device MoE cache telemetry; device residency is callback-scoped and provider job completion/release remains provider-owned.".to_string(),
            );
            notes.push(
                "observed_unique_demand_experts/bytes and observed_peak_resident_bytes are observed RAMforge-managed demand working-set facts since cache creation, not native occupancy or predictions; observed_working_set_capacity_bps above 10,000 means the observed working set exceeds configured capacity.".to_string(),
            );
        }
        if let Some(last_error) = coordinator.last_error.as_ref() {
            notes.push(format!("last pipeline error: {last_error}"));
        }
        HybridPipelineReport {
            schema_version: HYBRID_PIPELINE_SCHEMA_VERSION,
            stage: live_stage,
            backend,
            backend_owner: backend.owner_label().to_string(),
            strategy,
            model_path: self.plan.model_path.clone(),
            service_state: Some(format!("{:?}", self.state).to_ascii_lowercase()),
            context_id,
            model_instance_id,
            context_generation: coordinator.lifecycle.context_generation,
            native_execution_observed: successful_batches > 0,
            native_execution_successful_batches: successful_batches,
            native_execution_failed_batches: failed_batches,
            provider_safety_ok,
            provider_safety_requires_recovery,
            residency,
            cache,
            transfers,
            scheduling: coordinator.scheduling.clone(),
            lifecycle: coordinator.lifecycle.clone(),
            coordinator,
            notes,
        }
    }

    fn record_legacy_pipeline_result(
        &self,
        kind: &str,
        result: &Result<GenerationReport, ServiceError>,
    ) {
        let pending = self.pending_pipeline.is_some();
        match result {
            Ok(_) => {
                let _ = self.hybrid_pipeline.record_request_finish(
                    kind,
                    PipelineRequestOutcome::Completed,
                    PipelineSchedulingDecision::Admit,
                    None,
                    None,
                    None,
                    false,
                    pending,
                );
            }
            Err(error) => {
                let detail = error.to_string();
                let service_failed = self.state == ServiceState::Failed;
                let recovery = (service_failed || matches!(error, ServiceError::Execution(_)))
                    && self.provider_safety_observation().requires_recovery();
                let (outcome, decision, reason, failure) = match error {
                    ServiceError::Cancelled => (
                        PipelineRequestOutcome::Cancelled,
                        PipelineSchedulingDecision::Cancel,
                        None,
                        None,
                    ),
                    ServiceError::Execution(_) if recovery || service_failed => (
                        PipelineRequestOutcome::Failed,
                        PipelineSchedulingDecision::Fail,
                        if recovery {
                            Some(PipelineBackpressureReason::ProviderQuarantine)
                        } else {
                            None
                        },
                        Some(if recovery {
                            PipelineFailureKind::ProviderQuarantine
                        } else {
                            PipelineFailureKind::DecodeFailed
                        }),
                    ),
                    ServiceError::Execution(_) => (
                        PipelineRequestOutcome::Failed,
                        PipelineSchedulingDecision::Fail,
                        None,
                        Some(PipelineFailureKind::DecodeFailed),
                    ),
                    _ => (
                        PipelineRequestOutcome::Rejected,
                        PipelineSchedulingDecision::Reject,
                        None,
                        Some(PipelineFailureKind::PredecodeRejected),
                    ),
                };
                let _ = self.hybrid_pipeline.record_request_finish(
                    kind,
                    outcome,
                    decision,
                    reason,
                    failure,
                    Some(&detail),
                    service_failed,
                    pending,
                );
            }
        }
    }

    fn record_bounded_pipeline_outcome(
        &self,
        report: &BoundedGenerationReport,
    ) -> HybridPipelineRequestReport {
        let pending = self.pending_pipeline.is_some();
        let service_failed = report.state_after == ServiceState::Failed;
        let needs_safety_sample = !report.successful
            && (service_failed
                || report.context_disposition == GenerationContextDisposition::ServiceFailed);
        let recovery =
            needs_safety_sample && self.provider_safety_observation().requires_recovery();
        let predecode_rejection = !report.successful
            && report.context_disposition == GenerationContextDisposition::Unchanged;
        let (outcome, decision, reason, failure) = if report.successful {
            (
                PipelineRequestOutcome::Completed,
                PipelineSchedulingDecision::Admit,
                None,
                None,
            )
        } else if recovery && service_failed {
            (
                PipelineRequestOutcome::Failed,
                PipelineSchedulingDecision::Fail,
                Some(PipelineBackpressureReason::ProviderQuarantine),
                Some(PipelineFailureKind::ProviderQuarantine),
            )
        } else {
            match report.stop_reason {
                GenerationStopReason::Cancelled => (
                    PipelineRequestOutcome::Cancelled,
                    PipelineSchedulingDecision::Cancel,
                    None,
                    None,
                ),
                GenerationStopReason::Timeout => (
                    PipelineRequestOutcome::Timeout,
                    PipelineSchedulingDecision::Stop,
                    None,
                    None,
                ),
                GenerationStopReason::ResourceLimit if !predecode_rejection => (
                    PipelineRequestOutcome::ResourceLimit,
                    PipelineSchedulingDecision::Stop,
                    None,
                    None,
                ),
                GenerationStopReason::ResourceLimit => (
                    PipelineRequestOutcome::Rejected,
                    PipelineSchedulingDecision::Reject,
                    Some(PipelineBackpressureReason::HostStagingBudget),
                    Some(PipelineFailureKind::PredecodeRejected),
                ),
                _ if predecode_rejection => (
                    PipelineRequestOutcome::Rejected,
                    PipelineSchedulingDecision::Reject,
                    None,
                    Some(PipelineFailureKind::PredecodeRejected),
                ),
                _ if service_failed
                    || report.context_disposition
                        == GenerationContextDisposition::ServiceFailed =>
                {
                    (
                        PipelineRequestOutcome::Failed,
                        PipelineSchedulingDecision::Fail,
                        None,
                        Some(PipelineFailureKind::DecodeFailed),
                    )
                }
                _ => (
                    PipelineRequestOutcome::Failed,
                    PipelineSchedulingDecision::Fail,
                    None,
                    Some(PipelineFailureKind::DecodeFailed),
                ),
            }
        };
        self.hybrid_pipeline.record_request_finish(
            "bounded",
            outcome,
            decision,
            reason,
            failure,
            report.error.as_deref(),
            service_failed,
            pending,
        )
    }

    pub fn status(&self) -> ServiceStatus {
        let (paged_pool_counts, paged_counters, paged_pending_bytes, paged_clean) =
            match self.cuda_paged_kv.as_ref() {
                Some(attachment) => match attachment.manager.snapshot(self.session.as_ref()) {
                    Ok(snapshot) => (
                        Some(snapshot.pool_counts),
                        Some(snapshot.counters),
                        snapshot.pending_release_bytes,
                        Some(snapshot.clean),
                    ),
                    Err(_) => (None, None, 0, None),
                },
                None => (None, None, 0, None),
            };
        let paged_combined_budget = self.cuda_paged_kv_combined_budget().ok().flatten();
        let paged_operational_snapshot = self.cuda_paged_kv_operational.snapshot();
        let paged_operational_exposed = self.cuda_paged_kv_config.is_some()
            || self.cuda_paged_kv.is_some()
            || self.cuda_paged_kv_capability.is_some()
            || paged_operational_snapshot.state != GpuOperationalState::Uninitialized;
        let paged_admission_snapshot = self.cuda_paged_kv_admission.snapshot();
        let model_id = self
            .model
            .as_ref()
            .and_then(|model| model.lifetime_state().ok())
            .map(|state| state.instance_id);
        let context_id = self
            .session
            .as_ref()
            .and_then(|session| session.lifetime_state().ok())
            .map(|state| state.context_id);
        ServiceStatus {
            api_version: INFERENCE_SERVICE_API_VERSION,
            state: self.state,
            model_path: self.plan.model_path.clone(),
            effective_context_tokens: self.session.as_ref().map(ForgeCoreSession::context_length),
            effective_batch_tokens: self
                .session
                .as_ref()
                .map(ForgeCoreSession::effective_batch_tokens),
            effective_ubatch_tokens: self
                .session
                .as_ref()
                .map(ForgeCoreSession::effective_ubatch_tokens),
            effective_threads: self
                .session
                .as_ref()
                .map(ForgeCoreSession::effective_threads),
            effective_threads_batch: self
                .session
                .as_ref()
                .map(ForgeCoreSession::effective_threads_batch),
            effective_sequence_max: self
                .session
                .as_ref()
                .map(ForgeCoreSession::effective_sequence_max),
            requested_kv_type_k: self
                .session
                .as_ref()
                .map(|session| session.context_options().kv_type_k.label().to_string()),
            requested_kv_type_v: self
                .session
                .as_ref()
                .map(|session| session.context_options().kv_type_v.label().to_string()),
            requested_flash_attn: self
                .session
                .as_ref()
                .map(|session| session.context_options().flash_attn.label().to_string()),
            kv_types_native_readback: self.session.as_ref().map(|session| {
                session
                    .effective_context_configuration()
                    .kv_types_native_readback
            }),
            architecture: self.plan.architecture.clone(),
            execution_mode: self.plan.effective.execution_mode,
            device_id: self.plan.effective.device_id.clone(),
            requested_gpu_layers: self.plan.requested_gpu_layers,
            effective_gpu_layers: self
                .model
                .as_ref()
                .map(|model| model.metadata().effective_gpu_layers),
            gpu_transformer_layers: self
                .model
                .as_ref()
                .map(|model| model.metadata().gpu_transformer_layers),
            cpu_transformer_layers: self
                .model
                .as_ref()
                .map(|model| model.metadata().cpu_transformer_layers),
            output_device_type: self
                .model
                .as_ref()
                .map(|model| model.metadata().output_device_type.clone()),
            staged_layers: self.current_staged_status(),
            draft_model: self
                .draft_model
                .as_ref()
                .map(|model| model.path().display().to_string()),
            draft_tokens: self.draft_model.as_ref().map(|_| self.draft_tokens),
            staging_plan: self.staging_plan.clone(),
            staging_lifecycle: self.staging_lifecycle(),
            host_staging: HostStagingStatus {
                mode: self.host_staging_mode,
                batching: self.read_batching,
                last: self.last_host_staging.clone(),
                pool: self.pinned_pool.stats(),
            },
            prefetch: PrefetchStatus {
                prepared: self.prefetch_prepared,
                committed: self.prefetch_committed,
                aborted: self.prefetch_aborted,
                bytes_prefetched: self.prefetch_bytes,
                bytes_committed: self.prefetch_committed_bytes,
                bytes_wasted: self.prefetch_wasted_bytes,
                bytes_preserved: self.prefetch_preserved_bytes,
                bytes_from_standby: self.prefetch_standby_bytes,
                hit_rate_permille: (self.prefetch_prepared > 0).then(|| {
                    ((self.prefetch_committed.saturating_mul(1000)) / self.prefetch_prepared) as u32
                }),
            },
            layer_devices: self.layer_devices.clone(),
            multi_device_ids: self.multi_device_ids.clone(),
            pipeline_pending: self.pending_pipeline.is_some(),
            cuda_paged_kv_requested: self.cuda_paged_kv_config.is_some(),
            cuda_paged_kv_attached: self.cuda_paged_kv.is_some(),
            cuda_paged_kv_device: self.cuda_paged_kv.as_ref().map(|attachment| {
                format!(
                    "cuda:{} {}",
                    attachment.runtime.device().ordinal,
                    attachment.runtime.device().name
                )
            }),
            cuda_paged_kv_budget: self
                .cuda_paged_kv
                .as_ref()
                .and_then(|attachment| attachment.manager.budget().snapshot().ok()),
            cuda_paged_kv_last_cleanup_complete: self
                .last_cuda_paged_kv_cleanup
                .as_ref()
                .map(|report| report.complete),
            cuda_paged_kv_pool_counts: paged_pool_counts,
            cuda_paged_kv_counters: paged_counters,
            cuda_paged_kv_pending_release_bytes: paged_pending_bytes,
            cuda_paged_kv_clean: paged_clean,
            cuda_paged_kv_retirement: self
                .cuda_paged_kv
                .as_ref()
                .and_then(|attachment| attachment.manager.retirement_snapshot().ok()),
            cuda_paged_kv_combined_budget: paged_combined_budget,
            cuda_paged_kv_operational_state: paged_operational_exposed
                .then_some(paged_operational_snapshot.state),
            cuda_paged_kv_operational_generation: paged_operational_exposed
                .then_some(paged_operational_snapshot.lifecycle_generation),
            cuda_paged_kv_operational: paged_operational_exposed
                .then(|| paged_operational_snapshot.clone()),
            cuda_paged_kv_capability: if paged_operational_exposed {
                self.cuda_paged_kv_capability.clone()
            } else {
                None
            },
            cuda_paged_kv_admission_requests_total: paged_admission_snapshot.requests_total,
            cuda_paged_kv_admission_accepted_total: paged_admission_snapshot.accepted_total,
            cuda_paged_kv_admission_rejected_total: paged_admission_snapshot.rejected_total,
            cuda_paged_kv_admission_boundary_rejections_total: paged_admission_snapshot
                .boundary_rejections_total,
            cuda_paged_kv_last_admission_rejection: paged_admission_snapshot.last_rejection,
            cuda_paged_kv_operational_fault: paged_operational_snapshot.last_fault.clone(),
            cuda_paged_kv_last_operational_error: paged_operational_snapshot.last_operation_error,
            model_instance_id: model_id,
            context_id,
            rss_bytes: process_rss(),
            n3_experiment_authorization: self.n3_experiment_authorization.clone(),
            provider_safety: self.provider_safety_observation(),
            hybrid_pipeline: self.hybrid_pipeline_report(),
            errors: self.errors.clone(),
        }
    }

    /// Provider-owned safety observation for the current session/model plus
    /// process-wide latch. Falls back to the process latch when no model is
    /// loaded, so diagnostics always distinguish unavailable scope from healthy
    /// scope via the optional fields.
    pub fn provider_safety_observation(&self) -> ProviderSafetyObservation {
        if let Some(session) = self.session.as_ref() {
            return session.provider_safety_observation();
        }
        if let Some(model) = self.model.as_ref() {
            return model.provider_safety_observation();
        }
        provider_process_safety_observation()
    }

    pub fn cuda_dynamic_expert_residual_state(&self) -> Option<CudaDynamicExpertResidualState> {
        self.cuda_dynamic_expert_boundary
            .as_ref()
            .map(|bridge| bridge.residual_state())
    }

    /// Point-in-time device and native buffer observability. Device values are
    /// available without a session; model/context/compute buffers require one.
    /// Point-in-time native model/context memory breakdown plus tensor storage
    /// ownership. This does not include a full process or device snapshot; the
    /// caller combines it with hardware identity.
    pub fn memory_observation(
        &self,
    ) -> Result<crate::memory_intel::RuntimeMemoryObservation, ServiceError> {
        let model = self
            .model
            .as_ref()
            .ok_or_else(|| ServiceError::InvalidState {
                expected: "model loaded".to_string(),
                actual: self.state,
            })?;
        let convert = |entries: Vec<forge_core::context::BufferMemory>| {
            entries
                .into_iter()
                .map(|entry| crate::memory_intel::BufferUsage {
                    buffer_type: entry.buffer_type,
                    device_name: entry.device_name,
                    model_bytes: entry.model_bytes,
                    context_bytes: entry.context_bytes,
                    compute_bytes: entry.compute_bytes,
                })
                .collect::<Vec<_>>()
        };
        let model_breakdown = convert(
            model
                .memory_breakdown()
                .map_err(|error| ServiceError::Execution(error.to_string()))?,
        );
        let context_breakdown = match self.session.as_ref() {
            Some(session) => convert(
                session
                    .memory_breakdown()
                    .map_err(|error| ServiceError::Execution(error.to_string()))?,
            ),
            None => Vec::new(),
        };
        let tensors = model
            .tensor_storage()
            .map_err(|error| ServiceError::Execution(error.to_string()))?
            .into_iter()
            .map(|tensor| crate::memory_intel::TensorStorageRecord {
                name: tensor.name,
                layer: tensor.layer,
                buffer_type: tensor.buffer_type,
                device_name: tensor.device_name,
                type_name: tensor.type_name,
                is_host: tensor.is_host,
                file_backed: tensor.file_backed,
                tensor_bytes: tensor.tensor_bytes,
                buffer_bytes: tensor.buffer_bytes,
            })
            .collect::<Vec<_>>();
        let mapping_paths: Vec<PathBuf> = model
            .tensor_mappings()
            .map_err(|error| ServiceError::Execution(error.to_string()))?
            .into_iter()
            .filter_map(|mapping| mapping.file_path.map(PathBuf::from))
            .collect();
        let mut mapping_paths = mapping_paths;
        mapping_paths.sort();
        mapping_paths.dedup();
        let mapping = if mapping_paths.is_empty() {
            crate::page_residency::model_mapping_residency(std::path::Path::new(
                &self.plan.model_path,
            ))
        } else {
            crate::page_residency::model_mapping_residency_paths(
                mapping_paths.iter().map(PathBuf::as_path),
            )
        };
        let process = crate::memory_report::process_memory_split();
        Ok(crate::memory_intel::RuntimeMemoryObservation {
            model_breakdown,
            context_breakdown,
            tensors,
            mapping_mapped_bytes: mapping.as_ref().map(|mapping| mapping.mapped_bytes),
            mapping_resident_bytes: mapping.as_ref().map(|mapping| mapping.rss_bytes),
            mapping_pss_bytes: mapping.as_ref().map(|mapping| mapping.pss_bytes),
            process_rss_bytes: process.as_ref().map(|process| process.rss_bytes),
            process_pss_bytes: process.as_ref().map(|process| process.pss_bytes),
            sampled_at_unix_ms: crate::profiling::now_unix_ms(),
        })
    }

    pub fn memory_observability(&self) -> Result<GpuObservability, ServiceError> {
        let registry = crate::DeviceRegistry::discover();
        let mut observability =
            collect_observability(&registry, self.session.as_ref(), self.model.as_ref())
                .map_err(ServiceError::Execution)?;
        if let Some(engine) = self.staging_engine.as_ref() {
            let stats = engine
                .stats()
                .map_err(|error| ServiceError::Execution(error.to_string()))?;
            observability.staging = StagingObservation {
                schema_version: 1,
                state: if stats.in_flight_operations > 0 {
                    StagingState::InFlight
                } else {
                    StagingState::Idle
                },
                reason: "staging engine attached; graph-integrated layer mode".to_string(),
                counters: Some(StagingCounters {
                    allocation_requests: stats.allocation_requests,
                    allocation_successes: stats.allocation_successes,
                    allocation_failures: stats.allocation_failures,
                    released: stats.released,
                    current_bytes: stats.current_bytes,
                    high_water_bytes: stats.high_water_bytes,
                    transfer_requests: stats.transfer_requests,
                    transfer_completed: stats.transfer_completed,
                    transfer_failed: stats.transfer_failed,
                    transfer_bytes: stats.transfer_bytes,
                    submit_ns: stats.submit_ns,
                    wait_ns: stats.wait_ns,
                    last_duration_ns: stats.last_duration_ns,
                    total_duration_ns: stats.total_duration_ns,
                    in_flight_operations: stats.in_flight_operations,
                    cancellation_requests: stats.cancellation_requests,
                }),
                sampled_at_unix_ms: observability.sampled_at_unix_ms,
                collection_sequence: observability.collection_sequence,
            };
        }
        Ok(observability)
    }

    /// Load the model and build the tokenizer. The context is created separately.
    pub fn load(&mut self) -> Result<(), ServiceError> {
        let reload = self.state == ServiceState::Terminated;
        self.hybrid_pipeline.record_load_begin();
        let result = self.load_inner();
        match &result {
            Ok(()) => self.hybrid_pipeline.record_load_result(true, reload, None),
            Err(error) => {
                self.hybrid_pipeline
                    .record_load_result(false, reload, Some(&error.to_string()))
            }
        }
        result
    }

    fn load_inner(&mut self) -> Result<(), ServiceError> {
        match self.state {
            ServiceState::Empty | ServiceState::Terminated => {}
            _ => {
                return Err(ServiceError::InvalidState {
                    expected: "empty or terminated".to_string(),
                    actual: self.state,
                })
            }
        }
        self.prefix_cache = None;
        self.bounded_cpu_admission = None;
        self.bounded_cpu_residency = None;
        self.bounded_cpu_requirements = None;
        self.bounded_cpu_model_profile = None;
        self.gpu_execution_admission = None;
        self.gpu_execution_residency = None;
        self.adaptive_context_tokens = None;
        self.adaptive_loaded_decision = None;
        self.adaptive_initial_decision = None;
        self.adaptive_device_memory = None;
        self.adaptive_host_available = None;
        let path = PathBuf::from(&self.plan.model_path);
        if self.bounded_cpu_policy.is_some() {
            let mut conflicts = Vec::new();
            if self.draft_path.is_some() {
                conflicts.push("speculative draft");
            }
            if self.cuda_paged_kv_config.is_some() {
                conflicts.push("CUDA paged KV");
            }
            if self.native_kv_cache.is_some() {
                conflicts.push("native KV snapshot cache");
            }
            if self.expert_boundary.is_some() {
                conflicts.push("static expert boundary");
            }
            if self.dynamic_expert_boundary.is_some() {
                conflicts.push("CPU dynamic expert streaming");
            }
            if self.cuda_dynamic_expert_boundary.is_some() {
                conflicts.push("CUDA dynamic expert streaming");
            }
            if self.routing_options.is_some() {
                conflicts.push("routing observation");
            }
            if !self.staging_request.layers.is_empty() || self.staging_request.auto {
                conflicts.push("staged layers");
            }
            if !self.multi_device_ids.is_empty() {
                conflicts.push("multi-device offload");
            }
            if !conflicts.is_empty() {
                return Err(ServiceError::Configuration(format!(
                    "bounded CPU contract cannot be combined with: {}",
                    conflicts.join(", ")
                )));
            }
        }
        if self.gpu_execution_policy.is_some() {
            if self.bounded_cpu_policy.is_some() {
                return Err(ServiceError::Configuration(
                    "cannot combine bounded CPU and GPU/MoE execution contracts on one service"
                        .to_string(),
                ));
            }
            let mut conflicts = Vec::new();
            if self.draft_path.is_some() {
                conflicts.push("speculative draft");
            }
            if self.cuda_paged_kv_config.is_some() {
                conflicts.push("CUDA paged KV");
            }
            if self.native_kv_cache.is_some() {
                conflicts.push("native KV snapshot cache");
            }
            if self.expert_boundary.is_some() {
                conflicts.push("static expert boundary");
            }
            if self.dynamic_expert_boundary.is_some() {
                conflicts.push("CPU dynamic expert streaming");
            }
            if self.cuda_dynamic_expert_boundary.is_some() {
                conflicts.push("externally attached CUDA dynamic expert boundary");
            }
            if self.routing_options.is_some() {
                conflicts.push("routing observation");
            }
            if !self.staging_request.layers.is_empty() || self.staging_request.auto {
                conflicts.push("staged layers");
            }
            if !self.multi_device_ids.is_empty() {
                conflicts.push("multi-device offload");
            }
            if !conflicts.is_empty() {
                return Err(ServiceError::Configuration(format!(
                    "GPU/MoE execution contract cannot be combined with: {}",
                    conflicts.join(", ")
                )));
            }
        }
        if self.expert_boundary.is_some() && self.dynamic_expert_boundary.is_some() {
            return Err(ServiceError::Configuration(
                "cannot combine classic R11.4 static expert boundary with R11.8 callback-scoped dynamic expert streaming on one service"
                    .to_string(),
            ));
        }
        if self.cuda_dynamic_expert_boundary.is_some()
            && (self.expert_boundary.is_some() || self.dynamic_expert_boundary.is_some())
        {
            return Err(ServiceError::Configuration(
                "cannot combine callback-scoped CUDA dynamic experts with classic or CPU dynamic expert boundaries on one service"
                    .to_string(),
            ));
        }
        if self.cuda_dynamic_expert_boundary.is_some() && self.routing_options.is_some() {
            return Err(ServiceError::Configuration(
                "cannot combine callback-scoped CUDA dynamic experts with CPU-only routing observation on one service"
                    .to_string(),
            ));
        }
        let model_set =
            discover_model_set(&path).map_err(|error| ServiceError::Model(error.to_string()))?;
        let gguf = model_set.merged_model();
        if let Some(policy) = self.bounded_cpu_policy.clone() {
            let profile = model_profile(&gguf);
            let mut requirements = model_requirements(
                &gguf,
                ModelRequirementConfig {
                    context_tokens: self.plan.effective.context_tokens,
                    batch_tokens: self.plan.effective.batch_tokens,
                    kv_bytes_per_element: 2,
                },
            );
            let kv_type_k = KvCacheType::parse(&self.plan.effective.kv_type_k)
                .map_err(ServiceError::Configuration)?;
            let kv_type_v = KvCacheType::parse(&self.plan.effective.kv_type_v)
                .map_err(ServiceError::Configuration)?;
            requirements
                .apply_kv_cache_types(kv_type_k, kv_type_v)
                .map_err(ServiceError::Configuration)?;
            let machine = collect_machine_profile(&MachineProfileConfig::default());
            let decision = evaluate_bounded_cpu_admission(
                &machine,
                &profile,
                &requirements,
                &self.plan,
                &policy,
            );
            if !decision.is_admitted() {
                self.bounded_cpu_admission = Some(decision.clone());
                return Err(ServiceError::BoundedCpuAdmissionRejected(Box::new(
                    decision,
                )));
            }
            self.bounded_cpu_admission = Some(decision);
            self.bounded_cpu_requirements = Some(requirements);
            self.bounded_cpu_model_profile = Some(profile);
        }
        let mut gpu_runtime_for_bridge: Option<R12GpuRuntime> = None;
        let mut gpu_host_resident_patterns: Vec<String> = Vec::new();
        let mut gpu_host_resident_tensor_names: Vec<String> = Vec::new();
        let mut gpu_moe_only_tensor_names: Vec<String> = Vec::new();
        if let Some(policy) = self.gpu_execution_policy.clone() {
            let plan_result = validate_gpu_execution_plan(&self.plan, Some(&policy));
            let mut device_memory = None;
            match open_gpu_runtime_for_device(&self.plan.effective.device_id) {
                Ok((runtime, selector)) => {
                    match runtime.device_memory() {
                        Ok(memory) => {
                            device_memory = Some(GpuDeviceMemoryObservation {
                                device_id: self.plan.effective.device_id.clone(),
                                total_bytes: memory.total_bytes,
                                free_bytes: memory.free_bytes,
                                source: format!(
                                    "forgeCORE R12 GPU runtime device_memory via selector '{selector}' (actual free at load admission)"
                                ),
                            });
                        }
                        Err(error) => {
                            self.errors
                                .push(format!("GPU device memory observation failed: {error}"));
                        }
                    }
                    if plan_result.is_ok() {
                        gpu_runtime_for_bridge = Some(runtime);
                    }
                }
                Err(error) => {
                    self.errors
                        .push(format!("GPU runtime open failed during admission: {error}"));
                }
            }
            let host_available = collect_machine_profile(&MachineProfileConfig::default())
                .memory
                .os_available_bytes
                .as_ref()
                .copied();
            let decision = if let Err(error) = plan_result {
                // Build a typed rejected decision through the same evaluator;
                // structural failures reject before any native model work.
                let mut decision = evaluate_gpu_execution_admission(
                    &gguf,
                    &self.plan,
                    &policy,
                    device_memory.as_ref(),
                    host_available,
                );
                if decision.is_admitted() {
                    decision =
                        decision.with_rejection(GpuExecutionRejectionCode::InvalidPlan, error);
                }
                decision
            } else {
                evaluate_gpu_execution_admission(
                    &gguf,
                    &self.plan,
                    &policy,
                    device_memory.as_ref(),
                    host_available,
                )
            };
            self.gpu_execution_admission = Some(decision.clone());
            if !decision.is_admitted() {
                return Err(ServiceError::GpuExecutionAdmissionRejected(Box::new(
                    decision,
                )));
            }
            if self.adaptive_gpu_context_enabled
                && decision.expert_residency_strategy
                    == GpuExpertResidencyStrategy::HostResidentMoeCache
                && decision.moe_cache_bytes_auto
                && decision.host_resident_routed_layer_count > 0
            {
                self.adaptive_loaded_decision = Some(decision.clone());
                self.adaptive_initial_decision = None;
                let configured = self.plan.effective.context_tokens;
                if configured > ADAPTIVE_GPU_CONTEXT_MIN_TOKENS {
                    let mut initial_plan = self.plan.clone();
                    initial_plan.effective.context_tokens = ADAPTIVE_GPU_CONTEXT_MIN_TOKENS;
                    let initial = evaluate_gpu_execution_admission(
                        &gguf,
                        &initial_plan,
                        &policy,
                        device_memory.as_ref(),
                        host_available,
                    );
                    if adaptive_gpu_placement_compatible(&decision, &initial) {
                        self.adaptive_initial_decision =
                            Some((ADAPTIVE_GPU_CONTEXT_MIN_TOKENS, initial));
                    }
                }
                self.adaptive_device_memory = device_memory.clone();
                self.adaptive_host_available = host_available;
            }
            if decision.expert_residency_strategy
                == GpuExpertResidencyStrategy::HostResidentMoeCache
                && decision.host_resident_routed_layer_count > 0
            {
                let build = (|| -> Result<(Vec<String>, Vec<String>, Vec<String>), String> {
                    let names = host_resident_expert_tensor_names(
                        &gguf,
                        &decision.offloaded_transformer_layers,
                    )?;
                    if names.is_empty() {
                        return Err(
                            "host-resident MoE cache strategy requires routed expert tensors but name discovery returned none"
                                .to_string(),
                        );
                    }
                    let mut patterns = host_resident_expert_patterns(
                        &gguf,
                        &decision.offloaded_transformer_layers,
                    )?;
                    if patterns.is_empty() {
                        return Err(
                            "host-resident MoE cache strategy produced no tensor placement patterns"
                                .to_string(),
                        );
                    }
                    let moe_only_names =
                        host_moe_only_tensor_names(&gguf, &decision.moe_only_transformer_layers)?;
                    if !decision.moe_only_transformer_layers.is_empty() {
                        let expected_moe_only_tensors: u32 = decision
                            .offloaded_layers
                            .iter()
                            .filter(|account| account.moe_only)
                            .map(|account| {
                                account
                                    .tensor_count
                                    .saturating_sub(account.routed_expert_tensor_count)
                            })
                            .sum();
                        if moe_only_names.len() as u32 != expected_moe_only_tensors {
                            return Err(format!(
                                "MoE-only device layers expect {} non-expert host tensors but name discovery found {}",
                                expected_moe_only_tensors,
                                moe_only_names.len()
                            ));
                        }
                        if moe_only_names.is_empty() {
                            return Err(
                                "MoE-only device layers require non-expert host tensors but name discovery returned none"
                                    .to_string(),
                            );
                        }
                        let extra_patterns = host_moe_only_tensor_patterns(
                            &gguf,
                            &decision.moe_only_transformer_layers,
                        )?;
                        if extra_patterns.is_empty() {
                            return Err(
                                "MoE-only host tensor placement produced no patterns".to_string()
                            );
                        }
                        patterns.extend(extra_patterns);
                    }
                    Ok((patterns, names, moe_only_names))
                })();
                match build {
                    Ok((patterns, names, moe_only_names)) => {
                        gpu_host_resident_patterns = patterns;
                        gpu_host_resident_tensor_names = names;
                        gpu_moe_only_tensor_names = moe_only_names;
                    }
                    Err(detail) => {
                        let rejected = decision.with_rejection(
                            GpuExecutionRejectionCode::HostResidentExpertMismatch,
                            detail.clone(),
                        );
                        self.gpu_execution_admission = Some(rejected.clone());
                        return Err(ServiceError::GpuExecutionAdmissionRejected(Box::new(
                            rejected,
                        )));
                    }
                }
            }
        }
        let tokenizer = Tokenizer::from_gguf(&gguf).map_err(ServiceError::Tokenizer)?;
        if let Some(config) = self.cuda_paged_kv_config.as_ref() {
            config.validate().map_err(cuda_paged_kv_service_error)?;
            if self.native_kv_cache.is_some() {
                return Err(ServiceError::Configuration(
                    "cannot combine R11.6 contiguous native KV snapshot cache with R12.4 CUDA paged KV"
                        .to_string(),
                ));
            }
            if self.draft_path.is_some() {
                return Err(ServiceError::UnsupportedExecution(
                    "CUDA paged KV cannot be combined with speculative draft-model decoding"
                        .to_string(),
                ));
            }
            if !self.multi_device_ids.is_empty() {
                return Err(ServiceError::UnsupportedExecution(
                    "CUDA paged KV requires a single CUDA device; multi-device split is unsupported"
                        .to_string(),
                ));
            }
            if !self.staging_request.layers.is_empty() || self.staging_request.auto {
                return Err(ServiceError::UnsupportedExecution(
                    "CUDA paged KV cannot be combined with static staged-layer requests"
                        .to_string(),
                ));
            }
            if self.expert_boundary.is_some()
                || self.dynamic_expert_boundary.is_some()
                || self.cuda_dynamic_expert_boundary.is_some()
                || self.routing_options.is_some()
            {
                return Err(ServiceError::UnsupportedExecution(
                    "CUDA paged KV cannot be combined with expert-boundary/streaming/routing observation paths"
                        .to_string(),
                ));
            }
            if self.plan.effective.execution_mode != crate::runtime_plan::ExecutionMode::Gpu {
                return Err(ServiceError::UnsupportedExecution(
                    "CUDA paged KV requires a full GPU plan (all transformer layers and output on CUDA); CPU/hybrid placement is unsupported"
                        .to_string(),
                ));
            }
            if !self.plan.effective.offload_kqv {
                return Err(ServiceError::UnsupportedExecution(
                    "CUDA paged KV requires offload_kqv=true".to_string(),
                ));
            }
            let plan_k = KvCacheType::parse(&self.plan.effective.kv_type_k)
                .map_err(ServiceError::Configuration)?;
            let plan_v = KvCacheType::parse(&self.plan.effective.kv_type_v)
                .map_err(ServiceError::Configuration)?;
            if plan_k != config.kv_type_k || plan_v != config.kv_type_v {
                return Err(ServiceError::Configuration(format!(
                    "CUDA paged-KV config dtype {}/{} does not match plan effective KV dtype {}/{}",
                    config.kv_type_k.label(),
                    config.kv_type_v.label(),
                    plan_k.label(),
                    plan_v.label()
                )));
            }
            validate_model_preflight(&gguf, self.plan.architecture.as_ref(), config).map_err(
                |error| match error {
                    CudaPagedKvError::Unsupported(_)
                    | CudaPagedKvError::DeviceUnavailable(_)
                    | CudaPagedKvError::UnsupportedCow(_) => {
                        ServiceError::UnsupportedExecution(error.to_string())
                    }
                    other => ServiceError::Configuration(other.to_string()),
                },
            )?;
        }
        let registry = crate::DeviceRegistry::discover();
        let requested_device =
            if self.plan.effective.execution_mode == crate::runtime_plan::ExecutionMode::Cpu {
                crate::DeviceSelection::Cpu
            } else {
                crate::DeviceSelection::by_id(self.plan.effective.device_id.clone())
            };
        let selected = registry.select(&requested_device).map_err(|error| {
            ServiceError::UnsupportedExecution(format!(
                "requested device {} is not selectable: {error}",
                self.plan.effective.device_id
            ))
        })?;
        if !self.multi_device_ids.is_empty() {
            if self.plan.effective.gpu_layers == 0 {
                return Err(ServiceError::Configuration(
                    "multi-device offload requires at least one offloaded layer".to_string(),
                ));
            }
            if self.multi_device_ids.len() < 2 {
                return Err(ServiceError::Configuration(
                    "multi-device offload requires at least two device IDs".to_string(),
                ));
            }
            let primary = self.multi_device_ids.first().cloned().unwrap_or_default();
            if primary != self.plan.effective.device_id {
                return Err(ServiceError::Configuration(format!(
                    "multi-device primary '{primary}' does not match plan device '{}'",
                    self.plan.effective.device_id
                )));
            }
            for id in &self.multi_device_ids {
                let Some(candidate) =
                    registry.find_by_id(&ramforge_core::DeviceId::new(id.clone()))
                else {
                    return Err(ServiceError::UnsupportedExecution(format!(
                        "multi-device ID '{id}' is not in the native registry"
                    )));
                };
                if candidate.is_cpu() || !candidate.selectable {
                    return Err(ServiceError::UnsupportedExecution(format!(
                        "multi-device ID '{id}' is not a selectable offload device"
                    )));
                }
            }
            if let Some(split) = self.multi_tensor_split.as_ref() {
                if split.len() < self.multi_device_ids.len()
                    || split.iter().any(|value| !value.is_finite() || *value < 0.0)
                    || split.iter().all(|value| *value == 0.0)
                {
                    return Err(ServiceError::Configuration(
                        "tensor split must cover every device with finite, non-negative values"
                            .to_string(),
                    ));
                }
            }
        }
        let execution = crate::ExecutionConfig {
            device: requested_device,
            cpu_thread_count: self.plan.effective.threads as usize,
            context_length: Some(self.plan.effective.context_tokens),
            check_tensors: false,
        };
        let mut staging_engine = None;
        let mut extra_device_index = None;
        if !self.staging_request.layers.is_empty() || self.staging_request.auto {
            let gpu = registry
                .devices()
                .iter()
                .find(|device| !device.is_cpu() && device.selectable)
                .ok_or_else(|| {
                    ServiceError::UnsupportedExecution(
                        "staged layers require a selectable CUDA device".to_string(),
                    )
                })?;
            let engine = Engine::new(0).map_err(|error| match error {
                StagingError::Unsupported(reason) => ServiceError::UnsupportedExecution(format!(
                    "CUDA staging unavailable: {reason}"
                )),
                other => ServiceError::Execution(other.to_string()),
            })?;
            extra_device_index = gpu.registry_index;
            staging_engine = Some(engine);
        }
        let mut options = ForgeCoreModelOptions {
            use_extra_bufts: self.plan.effective.weight_repacking,
            gpu_layers: self.plan.effective.gpu_layers,
            gpu_device_index: if self.plan.effective.gpu_layers > 0 {
                selected.info().registry_index
            } else {
                None
            },
            extra_device_index,
            host_resident_tensor_patterns: if self.plan.effective.gpu_layers > 0 {
                gpu_host_resident_patterns.clone()
            } else {
                Vec::new()
            },
            ..ForgeCoreModelOptions::default()
        };
        options = match self.plan.effective.load_mode.as_str() {
            "mmap" => options,
            "mmap-no-prefetch" => options.with_no_prefetch(),
            other => {
                return Err(ServiceError::Configuration(format!(
                    "unsupported runtime load_mode '{other}'; expected 'mmap' or 'mmap-no-prefetch'"
                )))
            }
        };
        if !self.multi_device_ids.is_empty() {
            let mut indices = Vec::with_capacity(self.multi_device_ids.len());
            for id in &self.multi_device_ids {
                let device = registry
                    .find_by_id(&ramforge_core::DeviceId::new(id.clone()))
                    .ok_or_else(|| {
                        ServiceError::UnsupportedExecution(format!(
                            "multi-device ID '{id}' disappeared from the registry"
                        ))
                    })?;
                indices.push(device.registry_index.ok_or_else(|| {
                    ServiceError::UnsupportedExecution(format!(
                        "multi-device ID '{id}' has no native registry index"
                    ))
                })?);
            }
            let split_mode = match self.multi_split_mode {
                crate::multi_gpu::MultiGpuSplitMode::Layer => forge_core::SplitMode::Layer,
                crate::multi_gpu::MultiGpuSplitMode::Row => forge_core::SplitMode::Row,
                crate::multi_gpu::MultiGpuSplitMode::Tensor => forge_core::SplitMode::Tensor,
            };
            options = options.with_devices(indices, split_mode, self.multi_tensor_split.clone());
        }
        let model = ForgeCoreModel::load_for_execution_with_options(
            model_set.primary_path(),
            execution,
            &registry,
            options,
        )
        .map_err(|error| ServiceError::Model(error.to_string()))?;
        let effective_gpu_layers = model.metadata().effective_gpu_layers;
        if self.plan.effective.gpu_layers > 0 && effective_gpu_layers == 0 {
            return Err(ServiceError::UnsupportedExecution(format!(
                "GPU layers were requested but native placement readback reports zero offloaded layers; refusing to claim GPU execution (requested={}, effective={effective_gpu_layers})",
                self.plan.effective.gpu_layers
            )));
        }
        if self.plan.effective.gpu_layers == 0 && effective_gpu_layers != 0 {
            return Err(ServiceError::UnsupportedExecution(format!(
                "CPU plan unexpectedly reports {effective_gpu_layers} offloaded layers"
            )));
        }
        if self.plan.effective.gpu_layers > 0
            && effective_gpu_layers < self.plan.effective.gpu_layers
        {
            self.errors.push(format!(
                "requested {} GPU layers but native placement reports {effective_gpu_layers}",
                self.plan.effective.gpu_layers
            ));
        }
        if self.bounded_cpu_policy.is_some() {
            let storage = model
                .tensor_storage()
                .map_err(|error| ServiceError::Execution(error.to_string()))?;
            let report = verify_bounded_cpu_tensor_residency(&storage);
            let verified = report.is_verified();
            self.bounded_cpu_residency = Some(report.clone());
            if !verified {
                let code = if !report.host_only_verified {
                    BoundedCpuRejectionCode::ResidencyNotHostOnly
                } else {
                    BoundedCpuRejectionCode::ResidencyNotFileBacked
                };
                let detail = report.detail.join("; ");
                self.bounded_cpu_requirements = None;
                self.bounded_cpu_model_profile = None;
                if let Some(decision) = self.bounded_cpu_admission.take() {
                    let rejected = decision.with_rejection(code, detail);
                    self.bounded_cpu_admission = Some(rejected.clone());
                    return Err(ServiceError::BoundedCpuAdmissionRejected(Box::new(
                        rejected,
                    )));
                }
                return Err(ServiceError::UnsupportedExecution(format!(
                    "bounded CPU residency could not be verified: {detail}"
                )));
            }
        }
        let mut gpu_dynamic_bridge: Option<Arc<CudaDynamicExpertBridge>> = None;
        if let Some(decision) = self.gpu_execution_admission.clone() {
            if decision.is_admitted() {
                let metadata = model.metadata().clone();
                let mut layer_devices = Vec::new();
                for layer in 0..metadata.layer_count {
                    layer_devices.push(
                        model
                            .layer_device_label(layer)
                            .unwrap_or_else(|_| "unknown".to_string()),
                    );
                }
                let expected_transformer = decision.offloaded_transformer_layers.len() as u32;
                let mut mismatches = Vec::new();
                if effective_gpu_layers != decision.requested_gpu_layers {
                    mismatches.push(format!(
                        "native effective_gpu_layers {} differs from admitted requested {}",
                        effective_gpu_layers, decision.requested_gpu_layers
                    ));
                }
                if metadata.gpu_transformer_layers != expected_transformer {
                    mismatches.push(format!(
                        "native gpu_transformer_layers {} differs from admitted offloaded transformer count {}",
                        metadata.gpu_transformer_layers, expected_transformer
                    ));
                }
                if metadata.cpu_transformer_layers
                    != metadata.layer_count.saturating_sub(expected_transformer)
                {
                    mismatches.push(format!(
                        "native cpu_transformer_layers {} differs from expected {}",
                        metadata.cpu_transformer_layers,
                        metadata.layer_count.saturating_sub(expected_transformer)
                    ));
                }
                if metadata.output_device_type.eq_ignore_ascii_case("cpu") {
                    mismatches.push(
                        "native output layer is on CPU despite admitted GPU offload".to_string(),
                    );
                }
                for layer in 0..metadata.layer_count {
                    let label = layer_devices
                        .get(layer as usize)
                        .cloned()
                        .unwrap_or_else(|| "unknown".to_string());
                    let expected_gpu = decision.offloaded_transformer_layers.contains(&layer);
                    let actual_gpu = label.to_ascii_lowercase().starts_with("gpu");
                    if expected_gpu != actual_gpu {
                        mismatches.push(format!(
                            "layer {layer} device '{}' disagrees with admitted placement (expected {})",
                            label,
                            if expected_gpu { "gpu" } else { "cpu" }
                        ));
                    }
                }
                let mut host_resident_failed = false;
                let verify_host_tensors = decision.expert_residency_strategy
                    == GpuExpertResidencyStrategy::HostResidentMoeCache
                    && (decision.host_resident_routed_layer_count > 0
                        || !decision.moe_only_transformer_layers.is_empty());
                let storage = if verify_host_tensors {
                    Some(
                        model
                            .tensor_storage()
                            .map_err(|error| ServiceError::Execution(error.to_string()))?,
                    )
                } else {
                    None
                };
                let host_resident_experts = if decision.host_resident_routed_layer_count > 0 {
                    let routed_layers: Vec<u32> = decision
                        .offloaded_layers
                        .iter()
                        .filter(|layer| {
                            !layer.is_output_layer && layer.routed_expert_tensor_count > 0
                        })
                        .map(|layer| layer.layer)
                        .collect();
                    let report = verify_host_resident_expert_residency(
                        storage.as_ref().expect("host tensor storage"),
                        &gpu_host_resident_tensor_names,
                        &routed_layers,
                    );
                    if !report.verified {
                        host_resident_failed = true;
                        mismatches.push(format!(
                            "host-resident routed expert verification failed: {}",
                            report.detail.join("; ")
                        ));
                    }
                    Some(report)
                } else {
                    None
                };
                let mut moe_only_host_tensor_count = 0u32;
                let mut moe_only_host_tensor_bytes = 0u64;
                let moe_only_host_tensors_verified =
                    if decision.moe_only_transformer_layers.is_empty() {
                        None
                    } else {
                        let report = verify_host_resident_expert_residency(
                            storage.as_ref().expect("host tensor storage"),
                            &gpu_moe_only_tensor_names,
                            &decision.moe_only_transformer_layers,
                        );
                        moe_only_host_tensor_count = report.tensor_count;
                        moe_only_host_tensor_bytes = report.tensor_bytes;
                        if !report.verified {
                            host_resident_failed = true;
                            mismatches.push(format!(
                                "host-resident MoE-only tensor verification failed: {}",
                                report.detail.join("; ")
                            ));
                        }
                        Some(report.verified)
                    };
                let model_breakdown = model
                    .memory_breakdown()
                    .map_err(|error| ServiceError::Execution(error.to_string()))?;
                let observed = observe_gpu_buffer_usage(&model_breakdown);
                let observed_model = observed.model;
                let observed_context = observed.context;
                let observed_compute = observed.compute;
                let observed_host_compute = observed.host_compute;
                let observed_host_context = observed.host_context;
                let observed_total = observed_model
                    .saturating_add(observed_context)
                    .saturating_add(observed_compute);
                let admitted_operational = decision
                    .projected_model_bytes
                    .saturating_add(decision.projected_context_state_bytes)
                    .saturating_add(decision.projected_compute_bytes)
                    .saturating_add(decision.projected_moe_cache_bytes);
                if observed_total > admitted_operational {
                    mismatches.push(format!(
                        "post-load native GPU buffers {} bytes exceed admitted operational allowance {} bytes (model={} context={} compute={} moe_cache={})",
                        observed_total,
                        admitted_operational,
                        observed_model,
                        observed_context,
                        observed_compute,
                        decision.projected_moe_cache_bytes
                    ));
                }
                if observed_host_context > decision.host_expert_staging_bytes {
                    mismatches.push(format!(
                        "observed native pinned host context {} bytes exceed admitted host staging allowance {} bytes",
                        observed_host_context, decision.host_expert_staging_bytes
                    ));
                }
                if observed_host_compute > decision.host_runtime_allowance_bytes {
                    mismatches.push(format!(
                        "observed native host compute {} bytes exceed admitted host runtime allowance {} bytes",
                        observed_host_compute, decision.host_runtime_allowance_bytes
                    ));
                }
                let mut residency = GpuExecutionResidencyReport {
                    schema_version: crate::gpu_execution::GPU_EXECUTION_SCHEMA_VERSION,
                    device_id: decision.device_id.clone(),
                    requested_gpu_layers: decision.requested_gpu_layers,
                    effective_gpu_layers,
                    gpu_transformer_layers: Some(metadata.gpu_transformer_layers),
                    cpu_transformer_layers: Some(metadata.cpu_transformer_layers),
                    output_device_type: Some(metadata.output_device_type.clone()),
                    layer_devices: layer_devices.clone(),
                    observed_gpu_model_bytes: observed_model,
                    observed_gpu_context_bytes: observed_context,
                    observed_gpu_compute_bytes: observed_compute,
                    observed_gpu_total_bytes: observed_total,
                    observed_gpu_host_compute_bytes: observed_host_compute,
                    observed_gpu_host_context_bytes: observed_host_context,
                    admitted_projected_device_bytes: decision.projected_total_device_bytes,
                    within_admission: Some(observed_total <= admitted_operational),
                    expert_residency_strategy: Some(decision.expert_residency_strategy),
                    native_moe_cache_configured_bytes: decision.projected_moe_cache_bytes,
                    host_resident_routed_expert_bytes: decision.host_resident_routed_expert_bytes,
                    host_resident_experts: host_resident_experts.clone(),
                    moe_only_transformer_layers: decision.moe_only_transformer_layers.clone(),
                    moe_only_host_tensor_count,
                    moe_only_host_tensor_bytes,
                    moe_only_host_tensors_verified,
                    dynamic_expert_stats: None,
                    dynamic_expert_callback_uploads: None,
                    detail: vec![
                        "post-load native buffer observation; context/compute buffers and host-pinned allowances are verified again after context creation"
                            .to_string(),
                        format!(
                            "admitted operational allowance {} bytes (model={} context_state={} compute={} moe_cache={}) plus expert_device_budget={} and safety_headroom={}; strategy={}",
                            admitted_operational,
                            decision.projected_model_bytes,
                            decision.projected_context_state_bytes,
                            decision.projected_compute_bytes,
                            decision.projected_moe_cache_bytes,
                            decision.expert_device_budget_bytes,
                            decision.safety_headroom_bytes,
                            decision.expert_residency_strategy.label()
                        ),
                    ],
                    sampled_at_unix_ms: crate::profiling::now_unix_ms(),
                };
                if let Some(report) = host_resident_experts.as_ref() {
                    residency.detail.extend(report.detail.iter().cloned());
                }
                if !decision.moe_only_transformer_layers.is_empty() {
                    residency.detail.push(format!(
                        "MoE-only device layers {:?}: host-resident non-expert tensor verification count={} bytes={} verified={:?}",
                        decision.moe_only_transformer_layers,
                        moe_only_host_tensor_count,
                        moe_only_host_tensor_bytes,
                        moe_only_host_tensors_verified
                    ));
                }
                if !mismatches.is_empty() {
                    let detail = mismatches.join("; ");
                    let code = if host_resident_failed {
                        GpuExecutionRejectionCode::HostResidentExpertMismatch
                    } else {
                        GpuExecutionRejectionCode::NativePlacementMismatch
                    };
                    let rejected = decision.with_rejection(code, detail.clone());
                    self.gpu_execution_admission = Some(rejected.clone());
                    residency.detail.push(detail);
                    self.gpu_execution_residency = Some(residency);
                    return Err(ServiceError::GpuExecutionAdmissionRejected(Box::new(
                        rejected,
                    )));
                }
                if decision.require_expert_residency
                    && decision.routed_layer_count > 0
                    && decision.expert_residency_strategy
                        == GpuExpertResidencyStrategy::DeviceModelExternalResidency
                {
                    let policy = self.gpu_execution_policy.clone().ok_or_else(|| {
                        ServiceError::Configuration("GPU policy missing".to_string())
                    })?;
                    let runtime = gpu_runtime_for_bridge.as_ref().ok_or_else(|| {
                        ServiceError::Execution(
                            "GPU runtime unavailable for dynamic expert residency bridge"
                                .to_string(),
                        )
                    })?;
                    let build = (|| -> Result<CudaDynamicExpertBridge, String> {
                        let cache_config = ExpertCacheConfig {
                            weight: WeightStreamingConfig {
                                resident_capacity_bytes: policy.expert_host_cache_bytes,
                                staging_bytes: policy
                                    .expert_host_staging_bytes
                                    .min(64 * 1024 * 1024)
                                    .max(1),
                            },
                            prefetch: PrefetchConfig::demand_only(),
                        };
                        let host_budget = Arc::new(
                            SharedMemoryBudget::new(policy.expert_host_cache_bytes.saturating_add(
                                policy.expert_host_staging_bytes.saturating_mul(2),
                            ))
                            .map_err(|error| format!("host expert budget: {error}"))?,
                        );
                        let device_budget = Arc::new(
                            DeviceMemoryBudget::new(
                                format!(
                                    "ramforge:gpu_moe:{}:{}",
                                    self.plan.effective.device_id,
                                    self.plan
                                        .model_fingerprint
                                        .clone()
                                        .unwrap_or_else(|| "model".to_string())
                                ),
                                policy.expert_device_budget_bytes,
                                0,
                            )
                            .map_err(|error| format!("device expert budget: {error}"))?,
                        );
                        let bridge = CudaDynamicExpertBridge::new_with_budgets(
                            model_set.primary_path(),
                            cache_config,
                            host_budget,
                            device_budget,
                            runtime,
                        )
                        .map_err(|error| format!("construct dynamic expert bridge: {error}"))?;
                        let bridge = bridge
                            .with_provider_async_transfers(ProviderExpertTransferPolicy {
                                max_pending_jobs: policy.max_pending_expert_transfers as usize,
                                max_staging_bytes: policy.expert_host_staging_bytes,
                            })
                            .map_err(|error| {
                                format!("configure provider async expert transfers: {error}")
                            })?;
                        if policy.adaptive_residency.enabled {
                            bridge
                                .with_adaptive_residency(policy.adaptive_residency)
                                .map_err(|error| {
                                    format!("configure adaptive residency policy: {error}")
                                })
                        } else {
                            Ok(bridge)
                        }
                    })();
                    match build {
                        Ok(bridge) => {
                            bridge
                                .set_pipeline_coordinator(Some(Arc::clone(&self.hybrid_pipeline)));
                            residency.dynamic_expert_stats =
                                serde_json::to_value(bridge.stats()).ok();
                            gpu_dynamic_bridge = Some(Arc::new(bridge));
                        }
                        Err(detail) => {
                            let rejected = decision.with_rejection(
                                GpuExecutionRejectionCode::DynamicExpertSetupFailed,
                                detail.clone(),
                            );
                            self.gpu_execution_admission = Some(rejected.clone());
                            residency.detail.push(detail);
                            self.gpu_execution_residency = Some(residency);
                            return Err(ServiceError::GpuExecutionAdmissionRejected(Box::new(
                                rejected,
                            )));
                        }
                    }
                }
                self.gpu_execution_residency = Some(residency);
            }
        }
        if let Some(config) = self.cuda_paged_kv_config.as_ref() {
            let metadata = model.metadata();
            if metadata.cpu_transformer_layers != 0
                || metadata.output_device_type.eq_ignore_ascii_case("cpu")
            {
                return Err(ServiceError::UnsupportedExecution(format!(
                    "CUDA paged KV requires all transformer layers and output on CUDA; native readback reports {}/{} transformer layers on GPU, output device '{}'",
                    metadata.gpu_transformer_layers,
                    metadata.layer_count,
                    metadata.output_device_type
                )));
            }
            validate_model_metadata_binding(metadata, self.plan.architecture.as_ref()).map_err(
                |error| match error {
                    CudaPagedKvError::Unsupported(_) => {
                        ServiceError::UnsupportedExecution(error.to_string())
                    }
                    other => ServiceError::Configuration(other.to_string()),
                },
            )?;
            layout_for_model(metadata, config).map_err(|error| match error {
                CudaPagedKvError::Unsupported(_)
                | CudaPagedKvError::DeviceUnavailable(_)
                | CudaPagedKvError::UnsupportedCow(_) => {
                    ServiceError::UnsupportedExecution(error.to_string())
                }
                other => ServiceError::Configuration(other.to_string()),
            })?;
        }
        let draft_model = if let Some(draft_path) = self.draft_path.as_ref() {
            let draft_set = discover_model_set(draft_path)
                .map_err(|error| ServiceError::Model(error.to_string()))?;
            let draft_gguf = draft_set.merged_model();
            crate::speculative::draft_vocabulary_compatible(&draft_gguf, &gguf)
                .map_err(ServiceError::Model)?;
            let mut draft_options = ForgeCoreModelOptions {
                use_extra_bufts: self.plan.effective.weight_repacking,
                ..ForgeCoreModelOptions::default()
            };
            draft_options = match self.plan.effective.load_mode.as_str() {
                "mmap" => draft_options,
                "mmap-no-prefetch" => draft_options.with_no_prefetch(),
                other => {
                    return Err(ServiceError::Configuration(format!(
                        "unsupported runtime load_mode '{other}'; expected 'mmap' or 'mmap-no-prefetch'"
                    )))
                }
            };
            Some(
                ForgeCoreModel::load_with_options(draft_path, draft_options)
                    .map_err(|error| ServiceError::Model(error.to_string()))?,
            )
        } else {
            None
        };
        if self.draft_tokens == 0 {
            self.draft_tokens = 4;
        }
        if self.draft_threads == 0 {
            self.draft_threads = self.plan.effective.threads;
        }
        if let Some(bridge) = self.expert_boundary.as_ref() {
            verify_bridge_model(bridge, &model).map_err(|error| {
                ServiceError::Configuration(format!(
                    "expert boundary model does not match loaded model: {error}"
                ))
            })?;
        }
        if let Some(bridge) = self.dynamic_expert_boundary.as_ref() {
            verify_dynamic_bridge_model(bridge, &model).map_err(|error| {
                ServiceError::Configuration(format!(
                    "dynamic expert bridge model does not match loaded model: {error}"
                ))
            })?;
        }
        if let Some(bridge) = self.cuda_dynamic_expert_boundary.as_ref() {
            verify_cuda_dynamic_bridge_model(bridge, &model).map_err(|error| {
                ServiceError::Configuration(format!(
                    "CUDA dynamic expert bridge model does not match loaded model: {error}"
                ))
            })?;
        }
        let architecture_name = gguf
            .info()
            .architecture
            .unwrap_or_else(|| "unknown".to_string());
        let provider_tokenizer_info = match TokenizerContract::new(&model) {
            Ok(contract) => Some(contract.info().clone()),
            Err(error) => {
                let tokenizer_required =
                    crate::support::architecture_capability(&architecture_name)
                        .is_some_and(|capability| capability.forgecore_tokenizer.is_supported());
                if tokenizer_required {
                    return Err(ServiceError::Tokenizer(error.to_string()));
                }
                self.errors.push(format!(
                    "provider-native tokenizer unavailable during load: {error}"
                ));
                None
            }
        };
        self.tokenizer = Some(tokenizer);
        self.provider_tokenizer_info = provider_tokenizer_info;
        if let Some(bridge) = gpu_dynamic_bridge {
            self.cuda_dynamic_expert_boundary = Some(bridge);
        }
        self.model = Some(model);
        let model_bytes = self
            .model
            .as_ref()
            .map(|model| model.metadata().size_bytes)
            .unwrap_or(0);
        if let Some(model) = self.model.as_ref() {
            let count = model.metadata().layer_count;
            self.layer_devices = (0..count)
                .map(|layer| {
                    model
                        .layer_device_label(layer)
                        .unwrap_or_else(|_| "unknown".to_string())
                })
                .collect();
        }
        self.storage_bound = crate::machine_profile::collect_memory_profile(None, 0)
            .os_available_bytes
            .as_ref()
            .copied()
            .is_some_and(|available| {
                available > 0 && model_bytes > available.saturating_mul(9) / 10
            });
        self.draft_model = draft_model;
        self.staging_engine = staging_engine;
        self.staging_status.clear();
        self.state = ServiceState::ModelLoaded;
        Ok(())
    }

    /// Encode a text prompt using the loaded model's provider-native tokenizer
    /// when available. The pure-Rust metadata tokenizer remains a pre-load
    /// fallback and vocabulary/decoder source; provider-native tokenization is
    /// required for model-specific pre-tokenizers such as `tekken-num3`.
    fn encode_prompt_text(&self, prompt: &str) -> Result<Vec<u32>, ServiceError> {
        if let Some(model) = self.model.as_ref() {
            let contract = TokenizerContract::new(model).map_err(tokenizer_contract_error)?;
            return contract
                .encode_prompt(prompt)
                .map_err(tokenizer_contract_error);
        }
        let tokenizer = self
            .tokenizer
            .as_ref()
            .ok_or_else(|| ServiceError::InvalidState {
                expected: "tokenizer loaded".to_string(),
                actual: self.state,
            })?;
        Ok(tokenizer.encode(prompt, true))
    }

    /// Reuse the current context when it is already ready. Context creation
    /// allocates KV/compute buffers and re-stages configured layers; repeated
    /// generation requests must not pay that cost when the plan is unchanged.
    pub fn ensure_session(&mut self) -> Result<(), ServiceError> {
        if self.session.is_some() {
            if self.state == ServiceState::Ready {
                return Ok(());
            }
            return Err(ServiceError::InvalidState {
                expected: "ready".to_string(),
                actual: self.state,
            });
        }
        self.create_session()
    }

    fn evaluate_bounded_cpu_now(&self) -> Option<BoundedCpuAdmissionDecision> {
        let policy = self.bounded_cpu_policy.as_ref()?;
        let requirements = self.bounded_cpu_requirements.as_ref()?;
        let profile = self.bounded_cpu_model_profile.as_ref()?;
        let machine = collect_machine_profile(&MachineProfileConfig::default());
        Some(evaluate_bounded_cpu_admission(
            &machine,
            profile,
            requirements,
            &self.plan,
            policy,
        ))
    }

    /// Drop all model/context ownership and retain only the rejected bounded
    /// decision plus the attached policy for diagnostics and a later retry.
    fn reject_bounded_cpu_decision(
        &mut self,
        decision: BoundedCpuAdmissionDecision,
    ) -> ServiceError {
        self.unload();
        self.bounded_cpu_admission = Some(decision.clone());
        ServiceError::BoundedCpuAdmissionRejected(Box::new(decision))
    }

    fn reject_bounded_cpu_with_rejection(
        &mut self,
        rejection: BoundedCpuRejection,
    ) -> ServiceError {
        match self.bounded_cpu_admission.take() {
            Some(decision) => {
                let rejected = decision.with_rejection(rejection.code, rejection.detail);
                self.reject_bounded_cpu_decision(rejected)
            }
            None => {
                self.unload();
                ServiceError::UnsupportedExecution(rejection.detail)
            }
        }
    }

    fn verify_bounded_cpu_context(
        &mut self,
        effective: BoundedCpuEffectiveConfiguration,
    ) -> Result<(), ServiceError> {
        let context_breakdown = {
            let session = self
                .session
                .as_ref()
                .ok_or_else(|| ServiceError::InvalidState {
                    expected: "session ready".to_string(),
                    actual: self.state,
                })?;
            session
                .memory_breakdown()
                .map_err(|error| ServiceError::Execution(error.to_string()))?
        };
        if let Some(report) = self.bounded_cpu_residency.as_mut() {
            report.detail.push(format!(
                "effective context configuration: {}",
                effective.summary()
            ));
        }
        let is_host = |buffer_type: &str, device_name: &str| {
            buffer_type.to_ascii_lowercase().contains("host")
                || buffer_type.eq_ignore_ascii_case("cpu")
                || device_name.is_empty()
                || device_name.eq_ignore_ascii_case("cpu")
        };
        let mut observed_context = 0u64;
        let mut observed_compute = 0u64;
        for buffer in &context_breakdown {
            if is_host(&buffer.buffer_type, &buffer.device_name) {
                observed_context = observed_context.saturating_add(buffer.context_bytes);
                observed_compute = observed_compute.saturating_add(buffer.compute_bytes);
            }
        }
        let admitted_anonymous = self
            .bounded_cpu_admission
            .as_ref()
            .and_then(|decision| decision.host_anonymous_required_bytes);
        let observed_total = observed_context.saturating_add(observed_compute);
        let within = admitted_anonymous.map(|limit| observed_total <= limit);
        if let Some(report) = self.bounded_cpu_residency.as_mut() {
            report.observed_host_context_bytes = Some(observed_context);
            report.observed_host_compute_bytes = Some(observed_compute);
            report.observed_context_within_admission = within;
            report.post_context_sampled_at_unix_ms = crate::profiling::now_unix_ms();
            report.detail.push(format!(
                "post-context observed host context={} compute={} total={} admitted_anonymous={:?} within={:?}",
                observed_context, observed_compute, observed_total, admitted_anonymous, within
            ));
        }
        if within == Some(false) {
            let detail = format!(
                "observed host context+compute bytes {} exceed admitted anonymous requirement {:?}; {}",
                observed_total,
                admitted_anonymous,
                effective.summary()
            );
            return Err(self.reject_bounded_cpu_with_rejection(BoundedCpuRejection {
                code: BoundedCpuRejectionCode::MeasuredContextExceedsAdmission,
                detail,
            }));
        }
        Ok(())
    }

    /// Create the single reusable context for this service.
    pub fn create_session(&mut self) -> Result<(), ServiceError> {
        let result = self.create_session_inner();
        match &result {
            Ok(()) => {
                let context_id = self
                    .session
                    .as_ref()
                    .and_then(|session| session.lifetime_state().ok())
                    .map(|state| state.context_id);
                let model_instance_id = self
                    .model
                    .as_ref()
                    .and_then(|model| model.lifetime_state().ok())
                    .map(|state| state.instance_id);
                let strategy = self.pipeline_strategy_label();
                let backend = self.pipeline_backend();
                self.hybrid_pipeline.record_context_ready(
                    context_id,
                    model_instance_id,
                    strategy.as_deref(),
                    backend,
                );
            }
            Err(error) if self.state == ServiceState::Failed => {
                self.hybrid_pipeline
                    .record_context_failure(&error.to_string());
            }
            Err(_) => {}
        }
        result
    }

    fn evaluate_adaptive_gpu_context_decision(
        &self,
        context_tokens: u32,
        loaded: &GpuExecutionAdmissionDecision,
    ) -> Option<GpuExecutionAdmissionDecision> {
        if let Some((initial_tokens, decision)) = self.adaptive_initial_decision.as_ref() {
            if *initial_tokens == context_tokens {
                return Some(decision.clone());
            }
        }
        let policy = self.gpu_execution_policy.as_ref()?;
        let device_memory = self.adaptive_device_memory.as_ref()?;
        // Growth beyond the cached initial decision is rare: re-read model
        // metadata transiently instead of retaining a full cloned GGUF model
        // (whose tokenizer metadata adds tens of MiB of anonymous RSS).
        let path = PathBuf::from(&self.plan.model_path);
        let model_set = discover_model_set(&path).ok()?;
        let gguf = model_set.merged_model();
        let mut plan = self.plan.clone();
        plan.effective.context_tokens = context_tokens;
        let candidate = evaluate_gpu_execution_admission(
            &gguf,
            &plan,
            policy,
            Some(device_memory),
            self.adaptive_host_available,
        );
        adaptive_gpu_placement_compatible(loaded, &candidate).then_some(candidate)
    }

    #[allow(clippy::result_large_err)]
    fn ensure_adaptive_gpu_context_capacity(
        &mut self,
        required_tokens: usize,
    ) -> Result<(), ServiceError> {
        if self.adaptive_loaded_decision.is_none() {
            return Ok(());
        }
        let configured = self.plan.effective.context_tokens;
        if configured <= ADAPTIVE_GPU_CONTEXT_MIN_TOKENS {
            return Ok(());
        }
        let target = adaptive_context_tokens_for_request(configured, required_tokens);
        let current = self.adaptive_context_tokens.unwrap_or(configured);
        if target <= current {
            return Ok(());
        }
        let previous = self.adaptive_context_tokens;
        self.adaptive_context_tokens = Some(target);
        let Err(error) = self.create_session() else {
            return Ok(());
        };
        // Context growth is fail-safe: if the replacement context cannot be
        // opened or admitted, restore the previous context size when the
        // provider/model still permits a fresh context, and surface the
        // original growth error to the request.
        self.adaptive_context_tokens = previous;
        if self.session.is_none() && self.state != ServiceState::Failed {
            if let Err(restore_error) = self.create_session() {
                self.state = ServiceState::Failed;
                return Err(append_error_context(
                    error,
                    format!(
                        "failed to restore previous adaptive context after growth failure: {restore_error}"
                    ),
                ));
            }
        }
        Err(error)
    }

    fn create_session_inner(&mut self) -> Result<(), ServiceError> {
        if self.state != ServiceState::ModelLoaded && self.state != ServiceState::Ready {
            return Err(ServiceError::InvalidState {
                expected: "model_loaded or ready".to_string(),
                actual: self.state,
            });
        }
        // New session/context means a new KV epoch.
        self.prefix_cache = None;
        // Provider safety is a live observation: refuse a replacement context
        // fail-closed before any previous context is dropped or native work is
        // started. A previous context that cannot be destroyed cleanly or a
        // quarantined model/process latch requires explicit unload/restart.
        let safety_before = self.provider_safety_observation();
        let previous_context_present = self.session.is_some();
        if safety_before.requires_process_restart()
            || safety_before.blocks_new_context()
            || (previous_context_present
                && (safety_before.context_can_destroy_cleanly != Some(true)
                    || (safety_before.context_id.is_some()
                        && !safety_before.context_observation_available())))
        {
            self.state = ServiceState::Failed;
            return Err(ServiceError::Execution(format!(
                "provider safety blocks new context: {}",
                safety_before.summary()
            )));
        }
        // A pending double buffer owns device allocations and an in-flight
        // transfer; complete and discard it before dropping the context.
        let _ = self.abort_staged_pipeline();
        // Never drop a context while RAMforge paged-KV owner records or
        // mappings are still active.
        let _ = self.cleanup_cuda_paged_kv_attachment()?;
        // Drop the previous context before opening the replacement so two
        // contexts are not held simultaneously during a benchmark reset.
        self.session = None;
        self.draft_session = None;
        let bridge_residual = self
            .cuda_dynamic_expert_boundary
            .as_ref()
            .and_then(|bridge| bridge.is_clean_for_new_context().err());
        if let Some(residual) = bridge_residual {
            let detail = format!(
                "CUDA dynamic expert bridge retained residual state after previous context: {}",
                residual.summary()
            );
            self.state = ServiceState::Failed;
            if let Some(decision) = self.gpu_execution_admission.clone() {
                let rejected = decision
                    .with_rejection(GpuExecutionRejectionCode::DynamicExpertSetupFailed, detail);
                self.gpu_execution_admission = Some(rejected.clone());
                return Err(ServiceError::GpuExecutionAdmissionRejected(Box::new(
                    rejected,
                )));
            }
            return Err(ServiceError::Execution(detail));
        }
        if self.bounded_cpu_policy.is_some() {
            let Some(decision) = self.evaluate_bounded_cpu_now() else {
                return Err(ServiceError::InvalidState {
                    expected: "bounded CPU planning context loaded".to_string(),
                    actual: self.state,
                });
            };
            if !decision.is_admitted() {
                return Err(self.reject_bounded_cpu_decision(decision));
            }
            self.bounded_cpu_admission = Some(decision);
        }
        let speculative_outputs = self
            .draft_model
            .as_ref()
            .map(|_| self.draft_tokens.saturating_add(1));
        let mut active_context_tokens = self.plan.effective.context_tokens;
        if let Some(loaded) = self.adaptive_loaded_decision.clone() {
            let configured = self.plan.effective.context_tokens;
            let desired = self
                .adaptive_context_tokens
                .unwrap_or(ADAPTIVE_GPU_CONTEXT_MIN_TOKENS.min(configured));
            if desired < configured {
                if let Some(active) = self.evaluate_adaptive_gpu_context_decision(desired, &loaded)
                {
                    active_context_tokens = desired;
                    self.gpu_execution_admission = Some(active);
                } else {
                    active_context_tokens = configured;
                    self.gpu_execution_admission = Some(loaded);
                }
            } else {
                active_context_tokens = configured;
                self.gpu_execution_admission = Some(loaded);
            }
        }
        let model = self
            .model
            .as_ref()
            .ok_or_else(|| ServiceError::InvalidState {
                expected: "model loaded".to_string(),
                actual: self.state,
            })?;
        let (gpu_moe_cache_size, gpu_moe_cache_cpu_share) =
            match self.gpu_execution_admission.as_ref() {
                Some(decision)
                    if decision.is_admitted()
                        && decision.expert_residency_strategy
                            == GpuExpertResidencyStrategy::HostResidentMoeCache
                        && decision.projected_moe_cache_bytes > 0 =>
                {
                    let size =
                        usize::try_from(decision.projected_moe_cache_bytes).map_err(|_| {
                            ServiceError::Configuration(format!(
                                "moe cache size {} exceeds platform usize",
                                decision.projected_moe_cache_bytes
                            ))
                        })?;
                    (size, decision.moe_cache_cpu_share)
                }
                _ => (0, 0.0),
            };
        let mut session = model
            .open_context(ForgeCoreContextOptions {
                n_ctx: Some(active_context_tokens),
                n_threads: self.plan.effective.threads as usize,
                n_threads_batch: Some(self.plan.effective.threads_batch as usize),
                n_batch: Some(self.plan.effective.batch_tokens),
                n_ubatch: Some(self.plan.effective.ubatch_tokens),
                n_seq_max: Some(self.plan.effective.sequence_max),
                kv_unified: Some(self.plan.effective.kv_unified),
                n_outputs_max: speculative_outputs,
                n_outputs_max_per_seq: speculative_outputs,
                kv_type_k: KvCacheType::parse(&self.plan.effective.kv_type_k)
                    .map_err(ServiceError::Configuration)?,
                kv_type_v: KvCacheType::parse(&self.plan.effective.kv_type_v)
                    .map_err(ServiceError::Configuration)?,
                flash_attn: FlashAttentionMode::parse(&self.plan.effective.flash_attn)
                    .map_err(ServiceError::Configuration)?,
                offload_kqv: Some(self.plan.effective.offload_kqv),
                op_offload: Some(self.plan.effective.op_offload),
                trace_max_events: None,
                routing: self.routing_options,
                paged_kv: self.cuda_paged_kv_config.is_some(),
                moe_cache_size: gpu_moe_cache_size,
                moe_cache_cpu_share: gpu_moe_cache_cpu_share,
            })
            .map_err(|error| ServiceError::Context(error.to_string()))?;
        if let Some(bridge) = self.expert_boundary.as_ref() {
            session
                .set_expert_demand_handler(bridge.handler())
                .map_err(|error| {
                    ServiceError::Context(format!("install native expert demand handler: {error}"))
                })?;
        }
        if let Some(bridge) = self.dynamic_expert_boundary.as_ref() {
            session
                .set_streaming_expert_demand_handler(bridge.handler())
                .map_err(|error| {
                    ServiceError::Context(format!(
                        "install native streaming expert demand handler: {error}"
                    ))
                })?;
        }
        if let Some(bridge) = self.cuda_dynamic_expert_boundary.as_ref() {
            bridge.install_on_session(&mut session).map_err(|error| {
                ServiceError::Context(format!(
                    "install callback-scoped CUDA dynamic expert demand handler: {error}"
                ))
            })?;
        }
        if let Some(decision) = self.gpu_execution_admission.clone() {
            if decision.is_admitted() {
                if decision.expert_residency_strategy
                    == GpuExpertResidencyStrategy::HostResidentMoeCache
                    && self.cuda_dynamic_expert_boundary.is_some()
                {
                    drop(session);
                    let rejected = decision.with_rejection(
                        GpuExecutionRejectionCode::PolicyConflict,
                        "host-resident-moe-cache strategy cannot be combined with an attached callback-scoped CUDA dynamic expert bridge"
                            .to_string(),
                    );
                    self.gpu_execution_admission = Some(rejected.clone());
                    return Err(ServiceError::GpuExecutionAdmissionRejected(Box::new(
                        rejected,
                    )));
                }
                if decision.require_expert_residency
                    && decision.routed_layer_count > 0
                    && decision.expert_residency_strategy
                        == GpuExpertResidencyStrategy::DeviceModelExternalResidency
                {
                    let Some(bridge) = self.cuda_dynamic_expert_boundary.as_ref() else {
                        drop(session);
                        let rejected = decision.with_rejection(
                            GpuExecutionRejectionCode::DynamicExpertSetupFailed,
                            "GPU MoE policy requires dynamic expert residency but no bridge is attached"
                                .to_string(),
                        );
                        self.gpu_execution_admission = Some(rejected.clone());
                        return Err(ServiceError::GpuExecutionAdmissionRejected(Box::new(
                            rejected,
                        )));
                    };
                    if !bridge.provider_async_transfers_enabled() {
                        drop(session);
                        let rejected = decision.with_rejection(
                            GpuExecutionRejectionCode::DynamicExpertSetupFailed,
                            "GPU MoE policy requires provider async expert transfers but the bridge is not configured for them"
                                .to_string(),
                        );
                        self.gpu_execution_admission = Some(rejected.clone());
                        return Err(ServiceError::GpuExecutionAdmissionRejected(Box::new(
                            rejected,
                        )));
                    }
                }
                let breakdown = session
                    .memory_breakdown()
                    .map_err(|error| ServiceError::Execution(error.to_string()))?;
                let observed = observe_gpu_buffer_usage(&breakdown);
                let observed_model = observed.model;
                let observed_context = observed.context;
                let observed_compute = observed.compute;
                let observed_host_compute = observed.host_compute;
                let observed_host_context = observed.host_context;
                let observed_total = observed_model
                    .saturating_add(observed_context)
                    .saturating_add(observed_compute);
                let admitted_operational = decision
                    .projected_model_bytes
                    .saturating_add(decision.projected_context_state_bytes)
                    .saturating_add(decision.projected_compute_bytes)
                    .saturating_add(decision.projected_moe_cache_bytes);
                let host_context_within =
                    observed_host_context <= decision.host_expert_staging_bytes;
                let host_compute_within =
                    observed_host_compute <= decision.host_runtime_allowance_bytes;
                let within = observed_total <= admitted_operational
                    && host_context_within
                    && host_compute_within;
                let metadata = model.metadata().clone();
                let mut layer_devices = Vec::new();
                for layer in 0..metadata.layer_count {
                    layer_devices.push(
                        model
                            .layer_device_label(layer)
                            .unwrap_or_else(|_| "unknown".to_string()),
                    );
                }
                let mut report = self.gpu_execution_residency.clone().unwrap_or_else(|| {
                    GpuExecutionResidencyReport {
                        schema_version: crate::gpu_execution::GPU_EXECUTION_SCHEMA_VERSION,
                        device_id: decision.device_id.clone(),
                        requested_gpu_layers: decision.requested_gpu_layers,
                        effective_gpu_layers: metadata.effective_gpu_layers,
                        gpu_transformer_layers: Some(metadata.gpu_transformer_layers),
                        cpu_transformer_layers: Some(metadata.cpu_transformer_layers),
                        output_device_type: Some(metadata.output_device_type.clone()),
                        layer_devices: layer_devices.clone(),
                        observed_gpu_model_bytes: 0,
                        observed_gpu_context_bytes: 0,
                        observed_gpu_compute_bytes: 0,
                        observed_gpu_total_bytes: 0,
                        observed_gpu_host_compute_bytes: 0,
                        observed_gpu_host_context_bytes: 0,
                        admitted_projected_device_bytes: decision.projected_total_device_bytes,
                        within_admission: None,
                        expert_residency_strategy: Some(decision.expert_residency_strategy),
                        native_moe_cache_configured_bytes: decision.projected_moe_cache_bytes,
                        host_resident_routed_expert_bytes: decision
                            .host_resident_routed_expert_bytes,
                        host_resident_experts: None,
                        moe_only_transformer_layers: decision.moe_only_transformer_layers.clone(),
                        moe_only_host_tensor_count: 0,
                        moe_only_host_tensor_bytes: 0,
                        moe_only_host_tensors_verified: None,
                        dynamic_expert_stats: None,
                        dynamic_expert_callback_uploads: None,
                        detail: Vec::new(),
                        sampled_at_unix_ms: None,
                    }
                });
                report.effective_gpu_layers = metadata.effective_gpu_layers;
                report.gpu_transformer_layers = Some(metadata.gpu_transformer_layers);
                report.cpu_transformer_layers = Some(metadata.cpu_transformer_layers);
                report.output_device_type = Some(metadata.output_device_type.clone());
                report.layer_devices = layer_devices;
                report.observed_gpu_model_bytes = observed_model;
                report.observed_gpu_context_bytes = observed_context;
                report.observed_gpu_compute_bytes = observed_compute;
                report.observed_gpu_total_bytes = observed_total;
                report.observed_gpu_host_compute_bytes = observed_host_compute;
                report.observed_gpu_host_context_bytes = observed_host_context;
                report.admitted_projected_device_bytes = decision.projected_total_device_bytes;
                report.within_admission = Some(within);
                report.expert_residency_strategy = Some(decision.expert_residency_strategy);
                report.native_moe_cache_configured_bytes = decision.projected_moe_cache_bytes;
                report.host_resident_routed_expert_bytes =
                    decision.host_resident_routed_expert_bytes;
                report.sampled_at_unix_ms = crate::profiling::now_unix_ms();
                report.detail.push(format!(
                    "post-context native GPU buffers: model={} context={} compute={} total={} admitted_operational={} within={} host_context={} host_context_limit={} host_compute={} host_compute_limit={} strategy={} moe_cache_configured={}",
                    observed_model,
                    observed_context,
                    observed_compute,
                    observed_total,
                    admitted_operational,
                    within,
                    observed_host_context,
                    decision.host_expert_staging_bytes,
                    observed_host_compute,
                    decision.host_runtime_allowance_bytes,
                    decision.expert_residency_strategy.label(),
                    decision.projected_moe_cache_bytes
                ));
                if let Some(bridge) = self.cuda_dynamic_expert_boundary.as_ref() {
                    report.dynamic_expert_stats = serde_json::to_value(bridge.stats()).ok();
                    if let Ok(evidence) = bridge.snapshot() {
                        report.detail.push(format!(
                            "dynamic expert bridge: provider_async={} device_budget_used={} device_budget_pending_release={} host_budget_used={} host_budget_available={}",
                            bridge.provider_async_transfers_enabled(),
                            evidence.device_budget.used_bytes,
                            evidence.device_budget.pending_release_bytes,
                            evidence.host_budget.used_bytes,
                            evidence.host_budget.available_bytes,
                        ));
                    }
                }
                self.gpu_execution_residency = Some(report);
                if !within {
                    drop(session);
                    let rejected = decision.with_rejection(
                        GpuExecutionRejectionCode::NativeMemoryExceedsAdmission,
                        format!(
                            "observed native memory exceeds admission: gpu_total={} admitted_operational={} within_gpu={} host_context={} host_context_limit={} within_host_context={} host_compute={} host_compute_limit={} within_host_compute={}",
                            observed_total,
                            admitted_operational,
                            observed_total <= admitted_operational,
                            observed_host_context,
                            decision.host_expert_staging_bytes,
                            host_context_within,
                            observed_host_compute,
                            decision.host_runtime_allowance_bytes,
                            host_compute_within
                        ),
                    );
                    self.gpu_execution_admission = Some(rejected.clone());
                    return Err(ServiceError::GpuExecutionAdmissionRejected(Box::new(
                        rejected,
                    )));
                }
            }
        }
        let effective_configuration = BoundedCpuEffectiveConfiguration {
            requested_context_tokens: self.plan.effective.context_tokens,
            requested_sequence_max: self.plan.effective.sequence_max,
            effective_context_tokens: session.context_length(),
            effective_context_tokens_per_sequence: session.context_length_per_sequence(),
            effective_sequence_max: session.effective_sequence_max(),
            effective_batch_tokens: session.effective_batch_tokens(),
            effective_ubatch_tokens: session.effective_ubatch_tokens(),
        };
        let bounded_effective = if let Some(policy) = self.bounded_cpu_policy.clone() {
            if let Err(rejection) =
                validate_bounded_cpu_effective_configuration(&policy, &effective_configuration)
            {
                drop(session);
                return Err(self.reject_bounded_cpu_with_rejection(rejection));
            }
            let requirements = match self.bounded_cpu_requirements.as_ref().cloned() {
                Some(requirements) => requirements,
                None => {
                    drop(session);
                    return Err(self.reject_bounded_cpu_with_rejection(BoundedCpuRejection {
                        code: BoundedCpuRejectionCode::InvalidPlan,
                        detail: "bounded CPU planning requirements are unavailable at effective-context validation".to_string(),
                    }));
                }
            };
            let mut effective_requirements = match effective_bounded_cpu_requirements(
                &requirements,
                effective_configuration.effective_context_tokens,
                effective_configuration.effective_batch_tokens,
            ) {
                Ok(requirements) => requirements,
                Err(rejection) => {
                    drop(session);
                    return Err(self.reject_bounded_cpu_with_rejection(rejection));
                }
            };
            let kv_type_k = KvCacheType::parse(&self.plan.effective.kv_type_k)
                .map_err(ServiceError::Configuration)?;
            let kv_type_v = KvCacheType::parse(&self.plan.effective.kv_type_v)
                .map_err(ServiceError::Configuration)?;
            if let Err(error) = effective_requirements.apply_kv_cache_types(kv_type_k, kv_type_v) {
                drop(session);
                return Err(self.reject_bounded_cpu_with_rejection(BoundedCpuRejection {
                    code: BoundedCpuRejectionCode::InvalidKvConfiguration,
                    detail: format!(
                        "effective bounded CPU KV accounting failed ({} / {}): {error}",
                        kv_type_k.label(),
                        kv_type_v.label()
                    ),
                }));
            }
            let profile = match self.bounded_cpu_model_profile.as_ref().cloned() {
                Some(profile) => profile,
                None => {
                    drop(session);
                    return Err(self.reject_bounded_cpu_with_rejection(BoundedCpuRejection {
                        code: BoundedCpuRejectionCode::InvalidPlan,
                        detail: "bounded CPU model profile is unavailable at effective-context validation".to_string(),
                    }));
                }
            };
            let machine = collect_machine_profile(&MachineProfileConfig::default());
            let decision = evaluate_bounded_cpu_admission(
                &machine,
                &profile,
                &effective_requirements,
                &self.plan,
                &policy,
            );
            if !decision.is_admitted() {
                let decision = match decision.rejection.as_ref() {
                    Some(rejection) => {
                        let code = rejection.code;
                        let detail = format!(
                            "{}; effective configuration: {}",
                            rejection.detail,
                            effective_configuration.summary()
                        );
                        decision.with_rejection(code, detail)
                    }
                    None => decision,
                };
                drop(session);
                return Err(self.reject_bounded_cpu_decision(decision));
            }
            self.bounded_cpu_requirements = Some(effective_requirements);
            self.bounded_cpu_admission = Some(decision);
            Some(effective_configuration)
        } else {
            None
        };
        let effective_context = session.context_length();
        if effective_context == 0 {
            return Err(ServiceError::Context(
                "native context reported zero length".to_string(),
            ));
        }
        self.session = Some(session);
        if self.staging_pool_limit_bytes > 0 {
            let limit = self
                .staging_pool_limit_bytes
                .min(self.staging_request.budget_bytes.unwrap_or(u64::MAX));
            self.session
                .as_ref()
                .expect("session assigned")
                .set_staging_pool_limit(limit)
                .map_err(|error| ServiceError::Execution(error.to_string()))?;
        }
        if self.staging_standby_limit_bytes > 0 {
            let limit = self
                .staging_standby_limit_bytes
                .min(self.staging_request.budget_bytes.unwrap_or(u64::MAX));
            self.session
                .as_ref()
                .expect("session assigned")
                .set_staging_standby_limit(limit)
                .map_err(|error| ServiceError::Execution(error.to_string()))?;
        }
        if self.adaptive_loaded_decision.is_some() {
            self.adaptive_context_tokens = Some(active_context_tokens);
        }
        self.state = ServiceState::Ready;
        if let Err(error) = self.open_cuda_paged_kv_attachment() {
            self.session = None;
            self.state = ServiceState::ModelLoaded;
            return Err(error);
        }
        if let Err(error) = self.stage_configured_layers() {
            let _ = self.cleanup_cuda_paged_kv_attachment();
            self.session = None;
            self.state = ServiceState::ModelLoaded;
            return Err(error);
        }
        if let Some(draft_model) = self.draft_model.as_ref() {
            let draft_session = draft_model.open_context(ForgeCoreContextOptions {
                moe_cache_size: 0,
                moe_cache_cpu_share: 0.0,
                n_ctx: Some(self.plan.effective.context_tokens),
                n_threads: self.draft_threads as usize,
                n_threads_batch: Some(self.draft_threads as usize),
                n_batch: Some(self.draft_tokens.saturating_add(1)),
                n_ubatch: Some(self.draft_tokens.saturating_add(1)),
                n_seq_max: Some(1),
                kv_unified: None,
                n_outputs_max: Some(self.draft_tokens.saturating_add(1)),
                n_outputs_max_per_seq: Some(self.draft_tokens.saturating_add(1)),
                kv_type_k: KvCacheType::F16,
                kv_type_v: KvCacheType::F16,
                flash_attn: FlashAttentionMode::Auto,
                offload_kqv: Some(true),
                op_offload: Some(true),
                trace_max_events: None,
                routing: None,
                paged_kv: false,
            });
            match draft_session {
                Ok(session) => self.draft_session = Some(session),
                Err(error) => {
                    self.session = None;
                    self.state = ServiceState::ModelLoaded;
                    return Err(ServiceError::Context(error.to_string()));
                }
            }
        }
        if let Some(effective) = bounded_effective {
            self.verify_bounded_cpu_context(effective)?;
        }
        Ok(())
    }

    fn stage_configured_layers(&mut self) -> Result<(), ServiceError> {
        if self.staging_request.layers.is_empty() && !self.staging_request.auto {
            return Ok(());
        }
        self.ensure_tensor_mappings()?;
        let registry = crate::DeviceRegistry::discover();
        let session = self
            .session
            .as_ref()
            .ok_or_else(|| ServiceError::InvalidState {
                expected: "context ready".to_string(),
                actual: self.state,
            })?;
        let plan = self.build_staging_plan(session, &registry)?;
        self.staging_plan = Some(plan.clone());
        if plan.state == StagingPlanState::Rejected
            || plan.state == StagingPlanState::Unknown
            || plan.accepted_layers.is_empty()
        {
            return Err(ServiceError::Configuration(format!(
                "staged layer plan rejected: {}",
                serde_json::to_string(&plan)
                    .unwrap_or_else(|_| "plan serialization failed".to_string())
            )));
        }
        self.staged_layers = plan.accepted_layers.clone();
        let model = self
            .model
            .as_ref()
            .ok_or_else(|| ServiceError::InvalidState {
                expected: "model loaded".to_string(),
                actual: self.state,
            })?;
        let engine = self.staging_engine.as_ref().ok_or_else(|| {
            ServiceError::Execution("staging engine is not initialized".to_string())
        })?;
        let mode = self.host_staging_mode;
        let batching = self.read_batching;
        let mappings = self.tensor_mappings.as_ref().expect("mappings cached");
        let mut statuses = Vec::with_capacity(self.staged_layers.len());
        let mut aggregate: Option<HostStagingReport> = None;
        for layer in &self.staged_layers {
            let (status, report) = stage_layer_data(
                model,
                session,
                engine,
                &mut self.pinned_pool,
                mappings,
                mode,
                batching,
                self.storage_concurrency,
                self.storage_max_outstanding_bytes,
                *layer,
            )?;
            if let Some(total) = aggregate.as_mut() {
                total.accumulate(&report);
            } else {
                aggregate = Some(report);
            }
            statuses.push(status);
        }
        self.last_host_staging = aggregate.clone();
        if let (Some(plan), Some(report)) = (self.staging_plan.as_mut(), aggregate) {
            plan.host_staging = Some(report);
        }
        self.staging_status = statuses;
        Ok(())
    }

    /// Reconstruct the model context after a generation path marked the
    /// service `Failed` because a provider decode/observation invariant was
    /// violated. RAMforge does not assume a failed native context is reusable;
    /// it drops that context and opens a fresh one from the still-loaded model
    /// through `create_session` (which re-runs bounded admission). Model unload
    /// is not required while the model itself remains valid. If context
    /// reconstruction fails, the service follows the normal admission failure
    /// cleanup path.
    pub fn recover_failed_context(&mut self) -> Result<(), ServiceError> {
        self.hybrid_pipeline.record_recovery_attempt();
        let result = self.recover_failed_context_inner();
        match &result {
            Ok(()) => self.hybrid_pipeline.record_recovery_result(true, None),
            Err(error) => self
                .hybrid_pipeline
                .record_recovery_result(false, Some(&error.to_string())),
        }
        result
    }

    fn recover_failed_context_inner(&mut self) -> Result<(), ServiceError> {
        if self.state != ServiceState::Failed {
            return Err(ServiceError::InvalidState {
                expected: "failed".to_string(),
                actual: self.state,
            });
        }
        if self.model.is_none() {
            return Err(ServiceError::InvalidState {
                expected: "model loaded".to_string(),
                actual: self.state,
            });
        }
        let safety = self.provider_safety_observation();
        let context_present = safety.context_id.is_some();
        let context_observation_ok = !context_present
            || (safety.context_observation_available()
                && safety.context_can_destroy_cleanly == Some(true));
        if safety.requires_process_restart()
            || safety.blocks_new_context()
            || !context_observation_ok
        {
            self.state = ServiceState::Failed;
            return Err(ServiceError::Execution(format!(
                "provider safety refuses in-place context recovery: {}; unload/reload or restart the process as required",
                safety.summary()
            )));
        }
        self.prefix_cache = None;
        let _ = self.abort_staged_pipeline();
        let _ = self.cleanup_cuda_paged_kv_attachment()?;
        self.session = None;
        self.draft_session = None;
        let bridge_residual = self
            .cuda_dynamic_expert_boundary
            .as_ref()
            .and_then(|bridge| bridge.is_clean_for_new_context().err());
        if let Some(residual) = bridge_residual {
            self.state = ServiceState::Failed;
            return Err(ServiceError::Execution(format!(
                "CUDA dynamic expert bridge retained residual state; context recovery refused: {}",
                residual.summary()
            )));
        }
        self.state = ServiceState::ModelLoaded;
        match self.create_session() {
            Ok(()) => Ok(()),
            Err(error) => {
                self.state = ServiceState::Failed;
                Err(error)
            }
        }
    }

    /// Prepare a double-buffered pipeline replacement. Allocates the complete
    /// next selection in the native pending slot and submits one asynchronous
    /// H2D batch on the staging stream. Returns before any transfer completes;
    /// the caller may execute inference on the active selection while the batch
    /// runs. Commit after execution completion.
    pub fn prepare_staged_pipeline(
        &mut self,
        request: StagingRequest,
    ) -> Result<StagingPlan, ServiceError> {
        self.hybrid_pipeline.record_stage_prepare_begin();
        let result = self.prepare_staged_pipeline_inner(request);
        match &result {
            Ok(plan) => self.hybrid_pipeline.record_stage_prepare_result(
                true,
                plan.planned_bytes,
                self.pending_pipeline.is_some(),
                None,
            ),
            Err(error) => self.hybrid_pipeline.record_stage_prepare_result(
                false,
                0,
                self.pending_pipeline.is_some(),
                Some(&error.to_string()),
            ),
        }
        result
    }

    fn prepare_staged_pipeline_inner(
        &mut self,
        request: StagingRequest,
    ) -> Result<StagingPlan, ServiceError> {
        if self.state != ServiceState::Ready {
            return Err(ServiceError::InvalidState {
                expected: "ready".to_string(),
                actual: self.state,
            });
        }
        if self.pending_pipeline.is_some() {
            return Err(ServiceError::Configuration(
                "a pipeline replacement is already pending".to_string(),
            ));
        }
        self.ensure_tensor_mappings()?;
        let registry = crate::DeviceRegistry::discover();
        let session = self
            .session
            .as_ref()
            .ok_or_else(|| ServiceError::InvalidState {
                expected: "context ready".to_string(),
                actual: self.state,
            })?;
        let mut plan = self.build_staging_plan_for(session, &registry, &request)?;
        let state = session.staging_state().map_err(|error| {
            ServiceError::Execution(format!("native staging state failed: {error}"))
        })?;
        let partial = self.partial_residency;
        let stage_layers = if partial {
            plan.newly_staged_layers.clone()
        } else {
            plan.accepted_layers.clone()
        };
        let preserved_layers = if partial {
            plan.kept_layers.clone()
        } else {
            Vec::new()
        };
        let remove_layers = if partial {
            plan.evicted_layers.clone()
        } else {
            Vec::new()
        };
        let bytes_for = |layer: u32| {
            plan.layers
                .iter()
                .find(|entry| entry.layer == layer)
                .and_then(|entry| entry.bytes)
                .unwrap_or(0)
        };
        let preserved_bytes: u64 = preserved_layers.iter().map(|layer| bytes_for(*layer)).sum();
        let standby_count = session
            .standby_layer_count()
            .map_err(|error| ServiceError::Execution(error.to_string()))?;
        let mut standby_layers = Vec::with_capacity(standby_count as usize);
        for index in 0..standby_count {
            standby_layers.push(
                session
                    .standby_layer_at(index)
                    .map_err(|error| ServiceError::Execution(error.to_string()))?
                    .layer,
            );
        }
        let standby_candidates: Vec<u32> = stage_layers
            .iter()
            .copied()
            .filter(|layer| standby_layers.contains(layer))
            .collect();
        let standby_candidate_bytes: u64 = standby_candidates
            .iter()
            .map(|layer| bytes_for(*layer))
            .sum();
        plan.standby_candidates = standby_candidates.clone();
        plan.standby_candidate_bytes = standby_candidate_bytes;
        let pending_bytes = if partial {
            plan.required_new_bytes
                .saturating_sub(standby_candidate_bytes)
        } else {
            plan.planned_bytes
        };
        let removed_bytes: u64 = remove_layers.iter().map(|layer| bytes_for(*layer)).sum();
        let required = state
            .resident_bytes
            .saturating_add(state.standby_bytes)
            .saturating_add(pending_bytes)
            .saturating_add(state.pool_bytes);
        let fits = plan
            .effective_budget_bytes
            .map(|budget| required <= budget)
            .unwrap_or(false);
        plan.pipeline = true;
        plan.pipeline_partial = partial;
        plan.pipeline_active_bytes = state.resident_bytes;
        plan.pipeline_pending_bytes = pending_bytes;
        plan.pipeline_preserved_bytes = preserved_bytes;
        plan.pipeline_new_bytes = pending_bytes;
        plan.pipeline_removed_bytes = removed_bytes;
        plan.pipeline_pool_bytes = state.pool_bytes;
        plan.pipeline_required_bytes = required;
        plan.pipeline_fits = fits;
        if !fits
            || plan.state == StagingPlanState::Rejected
            || plan.state == StagingPlanState::Unknown
            || plan.accepted_layers.is_empty()
        {
            plan.state = StagingPlanState::Rejected;
            plan.notes.push(
                "pipeline requires active + pending + pool bytes within the effective budget"
                    .to_string(),
            );
            self.staging_plan = Some(plan.clone());
            return Err(ServiceError::Configuration(format!(
                "staged pipeline plan rejected: {}",
                serde_json::to_string(&plan)
                    .unwrap_or_else(|_| "plan serialization failed".to_string())
            )));
        }

        // Bound retained evicted buffers before any commit. The limit cannot
        // exceed the effective budget.
        let pool_limit = self
            .staging_pool_limit_bytes
            .min(plan.effective_budget_bytes.unwrap_or(0));
        session
            .set_staging_pool_limit(pool_limit)
            .map_err(|error| ServiceError::Execution(format!("pool limit failed: {error}")))?;

        let model = self
            .model
            .as_ref()
            .ok_or_else(|| ServiceError::InvalidState {
                expected: "model loaded".to_string(),
                actual: self.state,
            })?;
        let engine = self.staging_engine.as_ref().ok_or_else(|| {
            ServiceError::Execution("staging engine is not initialized".to_string())
        })?;
        let mappings = self.tensor_mappings.as_ref().expect("mappings cached");

        let mut stage_error = None;
        let mut promoted_layers = Vec::new();
        let mut promoted_bytes = 0u64;
        for layer in &stage_layers {
            #[cfg(debug_assertions)]
            {
                if std::env::var("RAMFORGE_TEST_FAIL_PENDING_LAYER")
                    .ok()
                    .and_then(|value| value.parse::<u32>().ok())
                    == Some(*layer)
                {
                    stage_error = Some(format!("injected pending stage failure (layer {layer})"));
                    break;
                }
            }
            if let Err(error) = session.stage_layer_pending_cuda(*layer) {
                stage_error = Some(format!("pending stage layer {layer}: {error}"));
                break;
            }
            if let Ok(info) = session.pending_layer_info(*layer) {
                if info.promoted_from_standby {
                    promoted_layers.push(*layer);
                    promoted_bytes = promoted_bytes.saturating_add(info.device_bytes);
                }
            }
        }
        if let Some(message) = stage_error {
            return Err(discard_pending_after_failure(
                session,
                ServiceError::Execution(message),
            ));
        }
        #[cfg(debug_assertions)]
        if std::env::var("RAMFORGE_TEST_FAIL_PREPARE_AFTER_STAGING").as_deref() == Ok("1") {
            return Err(discard_pending_after_failure(
                session,
                ServiceError::Execution(
                    "injected pipeline prepare failure after pending staging".to_string(),
                ),
            ));
        }

        let mut tensors = Vec::new();
        for layer in &stage_layers {
            if promoted_layers.contains(layer) {
                continue;
            }
            let count = match session.pending_tensor_count(*layer) {
                Ok(count) => count,
                Err(error) => {
                    return Err(discard_pending_after_failure(
                        session,
                        ServiceError::Execution(error.to_string()),
                    ));
                }
            };
            for index in 0..count {
                match session.pending_tensor_info(*layer, index) {
                    Ok(info) => tensors.push(info),
                    Err(error) => {
                        return Err(discard_pending_after_failure(
                            session,
                            ServiceError::Execution(error.to_string()),
                        ));
                    }
                }
            }
        }
        if tensors.is_empty() {
            let report = HostStagingReport {
                mode: self.host_staging_mode,
                batching: self.read_batching,
                tensors: 0,
                bytes_read: 0,
                read_groups: 0,
                coalesced_groups: 0,
                read_requests: 0,
                read_concurrency: self.storage_concurrency as u32,
                max_outstanding_bytes: 0,
                read_ns: 0,
                prepare_ns: 0,
                pinned_capacity: 0,
                pinned_reused: false,
                fallback_tensors: 0,
            };
            plan.host_staging = Some(report.clone());
            plan.standby_reused_layers = promoted_layers.clone();
            plan.standby_reused_bytes = promoted_bytes;
            self.last_host_staging = Some(report.clone());
            self.prefetch_prepared += 1;
            self.prefetch_bytes = self.prefetch_bytes.saturating_add(promoted_bytes);
            self.pending_pipeline = Some(PendingPipeline {
                plan: plan.clone(),
                layers: plan.accepted_layers.clone(),
                host: None,
                submit_ns: 0,
                host_staging: report,
                read_job: None,
                device_ptrs: Vec::new(),
                sizes: Vec::new(),
                partial,
                preserved_layers: preserved_layers.clone(),
                new_layers: promoted_layers.clone(),
                remove_layers: remove_layers.clone(),
                preserved_bytes,
                new_bytes: promoted_bytes,
                removed_bytes,
                promoted_layers,
                promoted_bytes,
            });
            self.staging_plan = Some(plan.clone());
            return Ok(plan);
        }

        let total: u64 = tensors.iter().map(|tensor| tensor.bytes).sum();
        let device_ptrs: Vec<u64> = tensors.iter().map(|tensor| tensor.device_ptr).collect();
        let sizes: Vec<u64> = tensors.iter().map(|tensor| tensor.bytes).collect();
        if self.host_read_async {
            let prepare_started = Instant::now();
            let (host, pinned_reused) = match self.pinned_pool.acquire(engine, total) {
                Ok(acquired) => acquired,
                Err(error) => {
                    return Err(discard_pending_after_failure(session, error));
                }
            };
            let capacity = match host.info() {
                Ok(info) => info.capacity,
                Err(error) => {
                    self.pinned_pool.release(host);
                    return Err(discard_pending_after_failure(
                        session,
                        ServiceError::Execution(error.to_string()),
                    ));
                }
            };
            let job = match crate::host_staging::HostReadJob::prepare(
                model,
                &tensors,
                mappings,
                host,
                self.storage_concurrency,
                self.storage_max_outstanding_bytes,
            ) {
                Ok(job) => job,
                Err((error, host)) => {
                    self.pinned_pool.release(host);
                    return Err(discard_pending_after_failure(session, error));
                }
            };
            let report = HostStagingReport {
                mode: HostStagingMode::Direct,
                batching: ReadBatching::Coalesced,
                tensors: tensors.len() as u64,
                bytes_read: total,
                read_groups: 0,
                coalesced_groups: 0,
                read_requests: 0,
                read_concurrency: self.storage_concurrency as u32,
                max_outstanding_bytes: 0,
                read_ns: 0,
                prepare_ns: duration_ns(prepare_started.elapsed()),
                pinned_capacity: capacity,
                pinned_reused,
                fallback_tensors: 0,
            };
            plan.host_staging = Some(report.clone());
            self.last_host_staging = Some(report.clone());
            self.prefetch_prepared += 1;
            self.prefetch_bytes = self.prefetch_bytes.saturating_add(total);
            self.pending_pipeline = Some(PendingPipeline {
                plan: plan.clone(),
                layers: plan.accepted_layers.clone(),
                host: None,
                submit_ns: 0,
                host_staging: report,
                read_job: Some(job),
                device_ptrs,
                sizes,
                partial,
                preserved_layers: preserved_layers.clone(),
                new_layers: stage_layers.clone(),
                remove_layers: remove_layers.clone(),
                preserved_bytes,
                new_bytes: total,
                removed_bytes,
                promoted_layers: promoted_layers.clone(),
                promoted_bytes,
            });
            self.staging_plan = Some(plan.clone());
            return Ok(plan);
        }
        let prepare_started = Instant::now();
        let (host, pinned_reused) = match self.pinned_pool.acquire(engine, total) {
            Ok(acquired) => acquired,
            Err(error) => {
                return Err(discard_pending_after_failure(session, error));
            }
        };
        let (offsets, mut host_report) = match crate::host_staging::read_tensors_into_host(
            model,
            &tensors,
            &host,
            self.host_staging_mode,
            self.read_batching,
            mappings,
            self.storage_concurrency,
            self.storage_max_outstanding_bytes,
        ) {
            Ok(result) => result,
            Err(error) => {
                self.pinned_pool.release(host);
                return Err(discard_pending_after_failure(session, error));
            }
        };
        host_report.prepare_ns = duration_ns(prepare_started.elapsed());
        host_report.pinned_reused = pinned_reused;
        let submit_started = Instant::now();
        let submit_result =
            engine.submit_batch_to_device_ptrs(&host, &offsets, &device_ptrs, &sizes);
        let submit_ns = duration_ns(submit_started.elapsed());
        if let Err(error) = submit_result {
            self.pinned_pool.release(host);
            let primary =
                ServiceError::Execution(format!("pipeline transfer submission failed: {error}"));
            return Err(discard_pending_after_failure(session, primary));
        }
        // Ensure the DMA has started before the caller begins compute. This is
        // the anchor for overlap accounting; it does not wait for completion.
        if let Err(error) = engine.wait_started() {
            self.pinned_pool.release(host);
            let primary =
                ServiceError::Execution(format!("pipeline transfer start failed: {error}"));
            return Err(discard_pending_after_failure(session, primary));
        }

        let host_staging = host_report;
        plan.host_staging = Some(host_staging.clone());
        plan.standby_reused_layers = promoted_layers.clone();
        plan.standby_reused_bytes = promoted_bytes;
        self.last_host_staging = Some(host_staging.clone());
        self.prefetch_prepared += 1;
        self.prefetch_bytes = self.prefetch_bytes.saturating_add(total);
        self.pending_pipeline = Some(PendingPipeline {
            plan: plan.clone(),
            layers: plan.accepted_layers.clone(),
            host: Some(host),
            submit_ns,
            host_staging,
            read_job: None,
            device_ptrs,
            sizes,
            partial,
            preserved_layers,
            new_layers: stage_layers,
            remove_layers,
            preserved_bytes,
            new_bytes: total,
            removed_bytes,
            promoted_layers,
            promoted_bytes,
        });
        self.staging_plan = Some(plan.clone());
        Ok(plan)
    }

    /// Wait for the pending pipeline transfer, invalidate the active graph and
    /// activate the pending selection. The old active buffers are recycled into
    /// the bounded pool. On failure before commit the active selection is kept.
    pub fn commit_staged_pipeline(&mut self) -> Result<PipelineCommitReport, ServiceError> {
        self.hybrid_pipeline.record_stage_commit_begin();
        let result = self.commit_staged_pipeline_inner();
        match &result {
            Ok(report) => self.hybrid_pipeline.record_stage_commit_result(
                true,
                report.transfer_bytes,
                report.transfer_wait_ns,
                report.transfer_in_flight_at_commit,
                None,
            ),
            Err(error) => self.hybrid_pipeline.record_stage_commit_result(
                false,
                0,
                0,
                false,
                Some(&error.to_string()),
            ),
        }
        result
    }

    fn commit_staged_pipeline_inner(&mut self) -> Result<PipelineCommitReport, ServiceError> {
        if self.pending_pipeline.is_none() {
            return Err(ServiceError::InvalidState {
                expected: "pending pipeline".to_string(),
                actual: self.state,
            });
        }
        if self.session.is_none() {
            return Err(ServiceError::InvalidState {
                expected: "context ready".to_string(),
                actual: self.state,
            });
        }
        if self.staging_engine.is_none() {
            return Err(ServiceError::Execution(
                "staging engine is not initialized".to_string(),
            ));
        }
        let mut pending = self
            .pending_pipeline
            .take()
            .expect("pending pipeline checked above");
        let session = self.session.as_ref().expect("session checked above");
        let engine = self.staging_engine.as_ref().expect("engine checked above");
        let mut async_host: Option<crate::staging::StagingBuffer> = None;
        let mut host_staging = pending.host_staging.clone();
        let mut host_read_wait_ns = None;
        let has_pending_transfer = pending.host.is_some() || pending.read_job.is_some();
        let transfer_result: Result<
            (crate::staging::TransferReport, bool, u64),
            (ServiceError, bool),
        > = if !has_pending_transfer {
            Ok((crate::staging::TransferReport::default(), false, 0))
        } else if let Some(job) = pending.read_job.take() {
            let read_started = Instant::now();
            match job.finish() {
                Ok((host, offsets, report, _)) => {
                    host_read_wait_ns = Some(duration_ns(read_started.elapsed()));
                    host_staging = report;
                    if let Err(error) = engine.submit_batch_to_device_ptrs(
                        &host,
                        &offsets,
                        &pending.device_ptrs,
                        &pending.sizes,
                    ) {
                        self.pinned_pool.release(host);
                        Err((
                            ServiceError::Execution(format!(
                                "pipeline transfer submission failed: {error}"
                            )),
                            false,
                        ))
                    } else {
                        let wait_started = Instant::now();
                        match engine.wait() {
                            Ok(transfer) => {
                                async_host = Some(host);
                                Ok((transfer, false, duration_ns(wait_started.elapsed())))
                            }
                            Err(error) => {
                                self.pinned_pool.release(host);
                                Err((
                                    ServiceError::Execution(format!(
                                        "pipeline transfer wait failed: {error}"
                                    )),
                                    false,
                                ))
                            }
                        }
                    }
                }
                Err((error, host)) => {
                    let mark_failed = host.is_none();
                    if let Some(host) = host {
                        self.pinned_pool.release(host);
                    }
                    Err((
                        ServiceError::Execution(format!("pipeline host read failed: {error}")),
                        mark_failed,
                    ))
                }
            }
        } else {
            match engine.query() {
                Ok(Some(report)) => Ok((report, false, 0)),
                Ok(None) => {
                    let wait_started = Instant::now();
                    match engine.wait() {
                        Ok(report) => Ok((report, true, duration_ns(wait_started.elapsed()))),
                        Err(error) => Err((
                            ServiceError::Execution(format!(
                                "pipeline transfer wait failed: {error}"
                            )),
                            false,
                        )),
                    }
                }
                Err(error) => Err((
                    ServiceError::Execution(format!("pipeline transfer query failed: {error}")),
                    false,
                )),
            }
        };
        let (transfer, transfer_in_flight_at_commit, transfer_wait_ns) = match transfer_result {
            Ok(value) => value,
            Err((error, mark_failed)) => {
                let (error, failed) = fail_pipeline_commit(
                    &mut self.pinned_pool,
                    session,
                    &mut pending,
                    &mut async_host,
                    error,
                    mark_failed,
                );
                if failed {
                    self.state = ServiceState::Failed;
                }
                return Err(error);
            }
        };
        let invalidation_started = Instant::now();
        if let Err(error) = session.invalidate_graph() {
            let primary = ServiceError::Execution(format!("pipeline invalidation failed: {error}"));
            let (error, failed) = fail_pipeline_commit(
                &mut self.pinned_pool,
                session,
                &mut pending,
                &mut async_host,
                primary,
                false,
            );
            if failed {
                self.state = ServiceState::Failed;
            }
            return Err(error);
        }
        let invalidation_ns = duration_ns(invalidation_started.elapsed());
        let commit_started = Instant::now();
        let commit_result = if pending.partial {
            session
                .commit_pending_delta_cuda(&pending.remove_layers)
                .map_err(|error| {
                    ServiceError::Execution(format!("pipeline delta commit failed: {error}"))
                })
        } else {
            session.commit_pending_cuda().map_err(|error| {
                ServiceError::Execution(format!("pipeline commit failed: {error}"))
            })
        };
        if let Err(primary) = commit_result {
            // A failed commit leaves the staged/active selection uncertain;
            // release pooled hosts, attempt pending discard, and fail closed.
            let (error, failed) = fail_pipeline_commit(
                &mut self.pinned_pool,
                session,
                &mut pending,
                &mut async_host,
                primary,
                true,
            );
            if failed {
                self.state = ServiceState::Failed;
            }
            return Err(error);
        }
        let commit_ns = duration_ns(commit_started.elapsed());
        let layers = pending.layers.clone();
        if let Some(host) = pending.host.take() {
            self.pinned_pool.release(host);
        }
        if let Some(host) = async_host {
            self.pinned_pool.release(host);
        }
        let statuses = statuses_for_layers(session, &layers);
        self.staged_layers = layers.clone();
        self.staging_status = statuses;
        self.staging_plan = Some(pending.plan.clone());
        self.prefetch_committed += 1;
        self.prefetch_committed_bytes = self
            .prefetch_committed_bytes
            .saturating_add(host_staging.bytes_read);
        self.prefetch_preserved_bytes = self
            .prefetch_preserved_bytes
            .saturating_add(pending.preserved_bytes);
        self.prefetch_standby_bytes = self
            .prefetch_standby_bytes
            .saturating_add(pending.promoted_bytes);
        Ok(PipelineCommitReport {
            layers,
            transfer_bytes: transfer.bytes,
            transfer_duration_ns: transfer.duration_ns,
            transfer_wait_ns,
            submit_ns: pending.submit_ns,
            invalidation_ns,
            commit_ns,
            transfer_in_flight_at_commit,
            host_staging,
            host_read_wait_ns,
            partial: pending.partial,
            preserved_layers: pending.preserved_layers.clone(),
            new_layers: pending.new_layers.clone(),
            removed_layers: pending.remove_layers.clone(),
            preserved_bytes: pending.preserved_bytes,
            new_bytes: pending.new_bytes,
            removed_bytes: pending.removed_bytes,
            promoted_layers: pending.promoted_layers.clone(),
            promoted_bytes: pending.promoted_bytes,
        })
    }

    /// Wait for and discard a prepared pipeline selection without changing the
    /// active selection. Safe to call when no pipeline is pending.
    pub fn abort_staged_pipeline(&mut self) -> Result<(), ServiceError> {
        let result = self.abort_staged_pipeline_inner();
        match &result {
            Ok(()) => self.hybrid_pipeline.record_stage_abort(None),
            Err(error) => self.hybrid_pipeline.record_failure(
                PipelineSchedulingDecision::Fail,
                Some(PipelineBackpressureReason::ResidualOperation),
                PipelineFailureKind::CleanupResidual,
                &error.to_string(),
            ),
        }
        result
    }

    fn abort_staged_pipeline_inner(&mut self) -> Result<(), ServiceError> {
        if self.pending_pipeline.is_none() {
            return Ok(());
        }
        if self.session.is_none() {
            return Err(ServiceError::InvalidState {
                expected: "context ready".to_string(),
                actual: self.state,
            });
        }
        let mut pending = self
            .pending_pipeline
            .take()
            .expect("pending pipeline checked above");
        let session = self.session.as_ref().expect("session checked above");
        let mut errors = Vec::new();
        // Only the synchronous-host-read path has submitted a device transfer
        // at prepare time. The async-host-read path has only a host read job;
        // standby-reuse/empty selections have no transfer at all. Never wait on
        // a transfer that was never submitted (and never infer completion from
        // a missing transfer).
        if pending.host.is_some() {
            if let Some(engine) = self.staging_engine.as_ref() {
                if let Err(error) = engine.wait() {
                    errors.push(format!("wait pending transfer: {error}"));
                }
            }
        }
        self.prefetch_aborted += 1;
        self.prefetch_wasted_bytes = self
            .prefetch_wasted_bytes
            .saturating_add(pending.host_staging.bytes_read);
        if let Some(job) = pending.read_job.take() {
            match job.finish() {
                Ok((host, _, _, _)) => self.pinned_pool.release(host),
                Err((error, Some(host))) => {
                    self.pinned_pool.release(host);
                    errors.push(format!("finish pending host read: {error}"));
                }
                Err((error, None)) => {
                    self.state = ServiceState::Failed;
                    errors.push(format!("finish pending host read without buffer: {error}"));
                }
            }
        }
        if let Some(host) = pending.host.take() {
            self.pinned_pool.release(host);
        }
        if let Err(error) = session.discard_pending_cuda() {
            errors.push(format!("discard pending staged layers: {error}"));
            self.state = ServiceState::Failed;
        }
        if errors.is_empty() {
            Ok(())
        } else {
            Err(ServiceError::Execution(errors.join("; ")))
        }
    }

    pub fn has_pending_pipeline(&self) -> bool {
        self.pending_pipeline.is_some()
    }

    /// Transactional same-context replacement of the staged layer selection.
    ///
    /// The sequence is: plan against current residency, invalidate the graph
    /// and scheduler (quiescing outstanding work), evict removed layers, stage
    /// added layers, then leave the context invalidated so the next decode
    /// rebuilds against the new selection. The old selection is restored if a
    /// stage fails. If restoration also fails the service fails closed.
    pub fn replace_staged_layers(
        &mut self,
        request: StagingRequest,
    ) -> Result<StagingPlan, ServiceError> {
        if self.state != ServiceState::Ready {
            return Err(ServiceError::InvalidState {
                expected: "ready".to_string(),
                actual: self.state,
            });
        }
        self.ensure_tensor_mappings()?;
        let registry = crate::DeviceRegistry::discover();
        let mut plan = {
            let session = self
                .session
                .as_ref()
                .ok_or_else(|| ServiceError::InvalidState {
                    expected: "context ready".to_string(),
                    actual: self.state,
                })?;
            self.build_staging_plan_for(session, &registry, &request)?
        };
        self.staging_plan = Some(plan.clone());
        if plan.state == StagingPlanState::Rejected || plan.state == StagingPlanState::Unknown {
            return Err(ServiceError::Configuration(format!(
                "staged replacement rejected: {}",
                serde_json::to_string(&plan)
                    .unwrap_or_else(|_| "plan serialization failed".to_string())
            )));
        }
        let old_layers = plan.current_resident_layers.clone();
        if plan.evicted_layers.is_empty() && plan.newly_staged_layers.is_empty() {
            self.staged_layers = plan.accepted_layers.clone();
            self.staging_request = request;
            self.staging_status = self.current_staged_status();
            return Ok(plan);
        }

        type ReplacementOutcome = (
            Vec<StagedLayerStatus>,
            u64,
            u64,
            u64,
            u64,
            Option<HostStagingReport>,
        );
        let outcome: Result<ReplacementOutcome, (String, bool, Vec<StagedLayerStatus>)> = {
            let model = self
                .model
                .as_ref()
                .ok_or_else(|| ServiceError::InvalidState {
                    expected: "model loaded".to_string(),
                    actual: self.state,
                })?;
            let session = self
                .session
                .as_ref()
                .ok_or_else(|| ServiceError::InvalidState {
                    expected: "context ready".to_string(),
                    actual: self.state,
                })?;
            let engine = self.staging_engine.as_ref().ok_or_else(|| {
                ServiceError::Execution("staging engine is not initialized".to_string())
            })?;
            let mode = self.host_staging_mode;
            let batching = self.read_batching;
            let mappings = self.tensor_mappings.as_ref().expect("mappings cached");
            let pool = &mut self.pinned_pool;

            let total_started = Instant::now();
            let mut failure: Option<String> = None;

            let invalidation_started = Instant::now();
            if let Err(error) = session.invalidate_graph() {
                failure = Some(format!("graph invalidation failed: {error}"));
            }
            let invalidation_ns = duration_ns(invalidation_started.elapsed());

            let mut staged_now: Vec<u32> = Vec::new();
            let eviction_started = Instant::now();
            if failure.is_none() {
                for layer in &plan.evicted_layers {
                    if let Err(error) = session.evict_layer_cuda(*layer) {
                        failure = Some(format!("evict layer {layer}: {error}"));
                        break;
                    }
                }
            }
            let eviction_ns = duration_ns(eviction_started.elapsed());

            let staging_started = Instant::now();
            let mut host_aggregate: Option<HostStagingReport> = None;
            if failure.is_none() {
                for layer in &plan.newly_staged_layers {
                    match stage_layer_data(
                        model,
                        session,
                        engine,
                        pool,
                        mappings,
                        mode,
                        batching,
                        self.storage_concurrency,
                        self.storage_max_outstanding_bytes,
                        *layer,
                    ) {
                        Ok((_, report)) => {
                            if let Some(total) = host_aggregate.as_mut() {
                                total.accumulate(&report);
                            } else {
                                host_aggregate = Some(report);
                            }
                            staged_now.push(*layer);
                        }
                        Err(error) => {
                            failure = Some(format!("stage layer {layer}: {error}"));
                            break;
                        }
                    }
                }
            }
            let staging_ns = duration_ns(staging_started.elapsed());
            let total_ns = duration_ns(total_started.elapsed());

            match failure {
                None => Ok((
                    statuses_for_layers(session, &plan.accepted_layers),
                    invalidation_ns,
                    eviction_ns,
                    staging_ns,
                    total_ns,
                    host_aggregate,
                )),
                Some(message) => {
                    // Roll back to the previous selection: release partial new
                    // layers first, then re-stage every missing old layer and
                    // verify the native staged set matches the old selection
                    // exactly before claiming rolled_back.
                    let mut rollback_errors = Vec::new();
                    for layer in &staged_now {
                        if let Err(error) = session.evict_layer_cuda(*layer) {
                            rollback_errors
                                .push(format!("rollback evict staged layer {layer}: {error}"));
                        }
                    }
                    let mut staged_after_evict = match current_staged_layers(session) {
                        Ok(layers) => layers,
                        Err(error) => {
                            rollback_errors
                                .push(format!("read staged layers during rollback: {error}"));
                            Vec::new()
                        }
                    };
                    for layer in &old_layers {
                        if staged_after_evict.contains(layer) {
                            continue;
                        }
                        match stage_layer_data(
                            model,
                            session,
                            engine,
                            pool,
                            mappings,
                            mode,
                            batching,
                            self.storage_concurrency,
                            self.storage_max_outstanding_bytes,
                            *layer,
                        ) {
                            Ok(_) => staged_after_evict.push(*layer),
                            Err(error) => {
                                rollback_errors.push(format!("restage layer {layer}: {error}"));
                            }
                        }
                    }
                    let mut expected_old = old_layers.clone();
                    expected_old.sort_unstable();
                    expected_old.dedup();
                    if rollback_errors.is_empty() {
                        match current_staged_layers(session) {
                            Ok(actual) if actual == expected_old => {}
                            Ok(actual) => rollback_errors.push(format!(
                                "rollback selection mismatch: expected {expected_old:?}, actual {actual:?}"
                            )),
                            Err(error) => rollback_errors.push(format!(
                                "verify rollback staged selection: {error}"
                            )),
                        }
                    }
                    let restored = statuses_for_layers(session, &old_layers);
                    if rollback_errors.is_empty() {
                        Err((message, true, restored))
                    } else {
                        Err((
                            format!("{message}; rollback failed: {}", rollback_errors.join("; ")),
                            false,
                            restored,
                        ))
                    }
                }
            }
        };

        match outcome {
            Ok((statuses, invalidation_ns, eviction_ns, staging_ns, total_ns, host_aggregate)) => {
                plan.host_staging = host_aggregate.clone();
                self.last_host_staging = host_aggregate;
                plan.replacement_invalidation_ns = Some(invalidation_ns);
                plan.replacement_eviction_ns = Some(eviction_ns);
                plan.replacement_staging_ns = Some(staging_ns);
                plan.replacement_total_ns = Some(total_ns);
                self.staged_layers = plan.accepted_layers.clone();
                self.staging_request = request;
                self.staging_status = statuses;
                self.staging_plan = Some(plan.clone());
                Ok(plan)
            }
            Err((message, true, restored)) => {
                self.staged_layers = old_layers;
                self.staging_status = restored;
                Err(ServiceError::Replacement {
                    message,
                    rolled_back: true,
                })
            }
            Err((message, false, _)) => {
                self.staged_layers.clear();
                self.staging_status.clear();
                self.state = ServiceState::Failed;
                self.errors.push(message.clone());
                Err(ServiceError::Replacement {
                    message,
                    rolled_back: false,
                })
            }
        }
    }

    fn ensure_tensor_mappings(&mut self) -> Result<(), ServiceError> {
        if self.tensor_mappings.is_some() {
            return Ok(());
        }
        let model = self
            .model
            .as_ref()
            .ok_or_else(|| ServiceError::InvalidState {
                expected: "model loaded".to_string(),
                actual: self.state,
            })?;
        let mappings = model
            .tensor_mappings()
            .map_err(|error| ServiceError::Execution(error.to_string()))?;
        self.tensor_mappings = Some(
            mappings
                .into_iter()
                .map(|mapping| (mapping.name.clone(), mapping))
                .collect(),
        );
        Ok(())
    }

    fn build_staging_plan(
        &self,
        session: &crate::ForgeCoreSession,
        registry: &crate::DeviceRegistry,
    ) -> Result<StagingPlan, ServiceError> {
        self.build_staging_plan_for(session, registry, &self.staging_request)
    }

    fn build_staging_plan_for(
        &self,
        session: &crate::ForgeCoreSession,
        registry: &crate::DeviceRegistry,
        request: &StagingRequest,
    ) -> Result<StagingPlan, ServiceError> {
        let layer_count = session.model().metadata().layer_count;
        let observed_free = registry
            .devices()
            .iter()
            .find(|device| !device.is_cpu() && device.selectable)
            .and_then(|device| device.memory_free.bytes());
        let margin = request.safety_margin_bytes;
        let device_limit = observed_free.map(|free| free.saturating_sub(margin));
        let effective_budget = match (request.budget_bytes, device_limit) {
            (Some(configured), Some(device)) => Some(configured.min(device)),
            (Some(configured), None) => Some(configured),
            (None, Some(device)) => Some(device),
            (None, None) => None,
        };

        let current: Vec<(u32, u64)> = (0..session.staged_layer_count().unwrap_or(0))
            .filter_map(|index| {
                session
                    .staged_layer_at(index)
                    .ok()
                    .map(|info| (info.layer, info.device_bytes))
            })
            .collect();
        let current_layers: Vec<u32> = current.iter().map(|(layer, _)| *layer).collect();
        let current_bytes: u64 = current.iter().map(|(_, bytes)| *bytes).sum();

        let Some(effective_budget) = effective_budget else {
            return Ok(StagingPlan {
                schema_version: crate::staging_plan::STAGING_PLAN_SCHEMA_VERSION,
                requested_layers: request.layers.clone(),
                auto_selected: request.auto,
                selection_policy: self.selection_policy,
                configured_budget_bytes: request.budget_bytes,
                effective_budget_bytes: None,
                observed_free_device_bytes: observed_free,
                safety_margin_bytes: margin,
                existing_staged_bytes: current_bytes,
                planned_bytes: 0,
                available_bytes_after_plan: None,
                current_resident_layers: current_layers,
                current_resident_bytes: current_bytes,
                kept_layers: Vec::new(),
                evicted_layers: Vec::new(),
                newly_staged_layers: Vec::new(),
                reclaimable_bytes: 0,
                required_new_bytes: 0,
                temporary_headroom_bytes: 0,
                pipeline: false,
                pipeline_active_bytes: 0,
                pipeline_pending_bytes: 0,
                pipeline_preserved_bytes: 0,
                pipeline_new_bytes: 0,
                pipeline_removed_bytes: 0,
                pipeline_partial: false,
                standby_candidates: Vec::new(),
                standby_candidate_bytes: 0,
                standby_reused_layers: Vec::new(),
                standby_reused_bytes: 0,
                pipeline_pool_bytes: 0,
                pipeline_required_bytes: 0,
                pipeline_fits: false,
                host_staging: None,
                replacement_invalidation_ns: None,
                replacement_eviction_ns: None,
                replacement_staging_ns: None,
                replacement_total_ns: None,
                layers: Vec::new(),
                accepted_layers: Vec::new(),
                rejected_layers: Vec::new(),
                eviction_supported: true,
                allocation_reuse_supported: true,
                transfer_compute_overlap_supported: false,
                state: StagingPlanState::Unknown,
                notes: vec![
                    "configured budget and free device observation are unavailable".to_string(),
                ],
            });
        };

        let candidates: Vec<u32> = if request.auto {
            let ordered: Vec<u32> = (0..layer_count)
                // Static GPU placement already owns these layers; staging them
                // would allocate a duplicate device copy and waste VRAM.
                .filter(|layer| session.model().layer_is_cpu(*layer).unwrap_or(true))
                .collect();
            crate::staging_plan::order_candidate_layers(
                self.selection_policy,
                ordered,
                |layer| session.staged_layer_bytes(layer).ok(),
                |layer| current_layers.contains(&layer),
            )
        } else {
            for layer in &request.layers {
                if !session.model().layer_is_cpu(*layer).unwrap_or(true) {
                    return Err(ServiceError::Configuration(format!(
                        "layer {layer} is already offloaded by static GPU placement; staging it would duplicate device residency"
                    )));
                }
            }
            request.layers.clone()
        };
        let mut layers = Vec::new();
        let mut accepted_layers = Vec::new();
        let mut rejected_layers = Vec::new();
        let mut planned_bytes = 0u64;
        let mut any_unknown = false;
        for layer in candidates {
            let Ok(bytes) = session.staged_layer_bytes(layer) else {
                any_unknown = true;
                rejected_layers.push(layer);
                layers.push(StagingLayerPlan {
                    layer,
                    bytes: None,
                    accepted: false,
                    reason: Some("native staging preflight unavailable".to_string()),
                });
                continue;
            };
            let fits = planned_bytes.saturating_add(bytes) <= effective_budget;
            if fits {
                planned_bytes = planned_bytes.saturating_add(bytes);
                accepted_layers.push(layer);
                layers.push(StagingLayerPlan {
                    layer,
                    bytes: Some(bytes),
                    accepted: true,
                    reason: None,
                });
            } else {
                rejected_layers.push(layer);
                layers.push(StagingLayerPlan {
                    layer,
                    bytes: Some(bytes),
                    accepted: false,
                    reason: Some("exceeds effective staged-VRAM budget".to_string()),
                });
            }
        }
        if request.auto {
            layers.sort_by_key(|entry| entry.layer);
            accepted_layers.sort_unstable();
        }
        if !request.auto && !rejected_layers.is_empty() {
            planned_bytes = 0;
            for layer_plan in &mut layers {
                if layer_plan.accepted {
                    layer_plan.accepted = false;
                    layer_plan.reason =
                        Some("explicit staging request rejected as a set".to_string());
                    rejected_layers.push(layer_plan.layer);
                }
            }
            accepted_layers.clear();
        }
        let state = if any_unknown {
            StagingPlanState::Unknown
        } else if accepted_layers.is_empty() {
            StagingPlanState::Rejected
        } else if rejected_layers.is_empty() {
            StagingPlanState::Exact
        } else {
            StagingPlanState::Partial
        };

        let bytes_for = |layer: u32| {
            layers
                .iter()
                .find(|entry| entry.layer == layer)
                .and_then(|entry| entry.bytes)
        };
        let kept_layers: Vec<u32> = accepted_layers
            .iter()
            .copied()
            .filter(|layer| current_layers.contains(layer))
            .collect();
        let evicted_layers: Vec<u32> = current_layers
            .iter()
            .copied()
            .filter(|layer| !accepted_layers.contains(layer))
            .collect();
        let newly_staged_layers: Vec<u32> = accepted_layers
            .iter()
            .copied()
            .filter(|layer| !current_layers.contains(layer))
            .collect();
        let reclaimable_bytes: u64 = current
            .iter()
            .filter(|(layer, _)| evicted_layers.contains(layer))
            .map(|(_, bytes)| *bytes)
            .sum();
        let required_new_bytes: u64 = newly_staged_layers
            .iter()
            .filter_map(|layer| bytes_for(*layer))
            .sum();

        let mut notes = vec![
            "budget applies only to RAMforge-owned staged CUDA allocations".to_string(),
            "observed free device memory is not a reservation against other processes"
                .to_string(),
            "replacement uses invalidate -> evict -> allocate; old allocations are released before new ones are created"
                .to_string(),
            "evicted buffers may be retained in a bounded pool and reused; reuse requires invalidation"
                .to_string(),
            "graph substitutions for the new selection are reported after the next execution"
                .to_string(),
        ];
        if !evicted_layers.is_empty() {
            notes.push(
                "temporary headroom is zero for this sequence because new allocations occur after eviction"
                    .to_string(),
            );
        }

        Ok(StagingPlan {
            schema_version: crate::staging_plan::STAGING_PLAN_SCHEMA_VERSION,
            requested_layers: request.layers.clone(),
            auto_selected: request.auto,
            selection_policy: self.selection_policy,
            configured_budget_bytes: request.budget_bytes,
            effective_budget_bytes: Some(effective_budget),
            observed_free_device_bytes: observed_free,
            safety_margin_bytes: margin,
            existing_staged_bytes: current_bytes,
            planned_bytes,
            available_bytes_after_plan: Some(effective_budget.saturating_sub(planned_bytes)),
            current_resident_layers: current_layers,
            current_resident_bytes: current_bytes,
            kept_layers,
            evicted_layers,
            newly_staged_layers,
            reclaimable_bytes,
            required_new_bytes,
            temporary_headroom_bytes: 0,
            pipeline: false,
            pipeline_active_bytes: 0,
            pipeline_pending_bytes: 0,
            pipeline_preserved_bytes: 0,
            pipeline_new_bytes: 0,
            pipeline_removed_bytes: 0,
            pipeline_partial: false,
            standby_candidates: Vec::new(),
            standby_candidate_bytes: 0,
            standby_reused_layers: Vec::new(),
            standby_reused_bytes: 0,
            pipeline_pool_bytes: 0,
            pipeline_required_bytes: 0,
            pipeline_fits: false,
            host_staging: None,
            replacement_invalidation_ns: None,
            replacement_eviction_ns: None,
            replacement_staging_ns: None,
            replacement_total_ns: None,
            layers,
            accepted_layers,
            rejected_layers,
            eviction_supported: true,
            allocation_reuse_supported: true,
            transfer_compute_overlap_supported: false,
            state,
            notes,
        })
    }

    fn current_staged_status(&self) -> Vec<StagedLayerStatus> {
        if self.staged_layers.is_empty() {
            return Vec::new();
        }
        if let Some(session) = self.session.as_ref() {
            return self
                .staged_layers
                .iter()
                .filter_map(|layer| {
                    session
                        .staged_layer_info(*layer)
                        .ok()
                        .map(|info| StagedLayerStatus {
                            layer: *layer,
                            tensor_count: info.tensor_count,
                            device_bytes: info.device_bytes,
                            graph_substitutions: info.graph_substitutions,
                            promoted_from_standby: info.promoted_from_standby,
                        })
                })
                .collect();
        }
        self.staging_status.clone()
    }

    /// Native lifecycle/counter snapshot for the live context, if any.
    pub fn staging_lifecycle(&self) -> Option<StagingLifecycleStatus> {
        let session = self.session.as_ref()?;
        let state = session.staging_state().ok()?;
        let resident_layers = (0..state.resident_layers)
            .filter_map(|index| session.staged_layer_at(index).ok().map(|info| info.layer))
            .collect();
        let pending_layer_ids = if state.pending_layers > 0 {
            self.pending_pipeline
                .as_ref()
                .map(|pending| pending.layers.clone())
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let mut standby_layer_ids = Vec::new();
        if let Ok(count) = session.standby_layer_count() {
            for index in 0..count {
                if let Ok(info) = session.standby_layer_at(index) {
                    standby_layer_ids.push(info.layer);
                }
            }
        }
        Some(StagingLifecycleStatus {
            graph_phase: state.graph_phase.name().to_string(),
            graph_invalidated: state.graph_invalidated,
            resident_layers,
            resident_bytes: state.resident_bytes,
            pending_layers: state.pending_layers,
            pending_layer_ids,
            pending_bytes: state.pending_bytes,
            pool_bytes: state.pool_bytes,
            pool_limit_bytes: state.pool_limit_bytes,
            pool_buffers: state.pool_buffers,
            commit_count: state.commit_count,
            standby_bytes: state.standby_bytes,
            standby_limit_bytes: state.standby_limit_bytes,
            standby_layers: state.standby_layers,
            standby_layer_ids,
            standby_hits: state.standby_hits,
            allocation_count: state.allocation_count,
            release_count: state.release_count,
            reuse_count: state.reuse_count,
            staging_failures: state.staging_failures,
            graph_invalidation_count: state.graph_invalidation_count,
            graph_rebuild_count: state.graph_rebuild_count,
            scheduler_reset_count: state.scheduler_reset_count,
            graph_build_ns: state.graph_build_ns,
            last_graph_build_ns: state.last_graph_build_ns,
            invalidation_failures: state.invalidation_failures,
            quiescence_wait_ns: state.quiescence_wait_ns,
            last_quiescence_wait_ns: state.last_quiescence_wait_ns,
            eviction_supported: state.eviction_supported,
            allocation_reuse_supported: state.allocation_reuse_supported,
            transfer_compute_overlap_supported: state.transfer_compute_overlap_supported,
        })
    }

    /// Read the file-backed tensors of the given layers once so later staging
    /// comparisons are not biased by cold page-cache reads. Returns bytes read.
    pub fn warm_model_layers(&self, layers: &[u32]) -> Result<u64, ServiceError> {
        let model = self
            .model
            .as_ref()
            .ok_or_else(|| ServiceError::InvalidState {
                expected: "model loaded".to_string(),
                actual: self.state,
            })?;
        let storage = model
            .tensor_storage()
            .map_err(|error| ServiceError::Execution(error.to_string()))?;
        let mut total = 0u64;
        for tensor in storage {
            let Some(layer) = tensor.layer else {
                continue;
            };
            if !layers.contains(&layer) || !tensor.file_backed {
                continue;
            }
            let length = usize::try_from(tensor.tensor_bytes)
                .map_err(|_| ServiceError::Execution("tensor is too large".to_string()))?;
            let mut bytes = vec![0u8; length];
            model
                .read_tensor_bytes(&tensor.name, 0, &mut bytes)
                .map_err(|error| ServiceError::Execution(error.to_string()))?;
            total = total.saturating_add(tensor.tensor_bytes);
        }
        Ok(total)
    }

    /// Generic bounded-generation entry point.
    ///
    /// Unlike the legacy `generate`/`generate_from_tokens` helpers, this method
    /// returns a structured report for every outcome (completion, cancellation,
    /// timeout, resource-limit stop or failure), records per-decode and
    /// per-checkpoint observations, enforces explicit resource limits without
    /// conflating anonymous and file-backed memory, and performs explicit
    /// context cleanup/disposition. The native model/context, sampler,
    /// provider-native tokenizer and streaming contract are shared with the
    /// existing service path.
    pub fn generate_bounded<F>(
        &mut self,
        request: &BoundedGenerationRequest,
        cancel: &AtomicBool,
        mut sink: F,
    ) -> BoundedGenerationReport
    where
        F: FnMut(&str) -> Result<(), String>,
    {
        let started = Instant::now();
        let pending_overlap = self.pending_pipeline.is_some();
        let pipeline_begin_started = Instant::now();
        self.hybrid_pipeline
            .record_request_begin("bounded", pending_overlap);
        let pipeline_begin_ns = duration_ns(pipeline_begin_started.elapsed());
        let mut report = self.generate_bounded_inner(request, cancel, &mut sink);
        let pipeline_finish_started = Instant::now();
        let pipeline_outcome = self.record_bounded_pipeline_outcome(&report);
        let pipeline_finish_ns = duration_ns(pipeline_finish_started.elapsed());
        report.hybrid_pipeline = Some(pipeline_outcome);
        report.timing_breakdown.hybrid_pipeline_ns =
            pipeline_begin_ns.saturating_add(pipeline_finish_ns);
        report.timing_breakdown.total_request_ns = duration_ns(started.elapsed());
        report.refresh_performance_summary();
        report
    }

    fn generate_bounded_inner<F>(
        &mut self,
        request: &BoundedGenerationRequest,
        cancel: &AtomicBool,
        mut sink: F,
    ) -> BoundedGenerationReport
    where
        F: FnMut(&str) -> Result<(), String>,
    {
        let preflight_started = Instant::now();
        let mut effective_limits = request.resource_limits.clone();
        if self.bounded_cpu_policy.is_some() {
            if let Some(admitted) = self
                .bounded_cpu_admission
                .as_ref()
                .and_then(|decision| decision.host_anonymous_required_bytes)
            {
                let automatic_anonymous = admitted.saturating_mul(9) / 10;
                effective_limits.max_anonymous_bytes =
                    Some(match effective_limits.max_anonymous_bytes {
                        Some(value) => value.min(automatic_anonymous),
                        None => automatic_anonymous,
                    });
            }
            effective_limits.min_host_available_bytes =
                Some(match effective_limits.min_host_available_bytes {
                    Some(value) => value.max(crate::n3_experiment::N3_AVAILABLE_MEMORY_STOP_BYTES),
                    None => crate::n3_experiment::N3_AVAILABLE_MEMORY_STOP_BYTES,
                });
        }
        let state_before = self.state;
        let mut report =
            BoundedGenerationReport::new(request, state_before, effective_limits.clone());
        let full_mapping_boundary = request.observation_profile == ObservationProfile::Full
            || effective_limits.max_file_backed_resident_bytes.is_some()
            || effective_limits.max_file_backed_growth_bytes.is_some();
        let mapping_paths = if full_mapping_boundary {
            self.unload_mapping_paths()
        } else {
            Vec::new()
        };
        let baseline_observation = if full_mapping_boundary {
            capture_generation_resource_observation(
                "before_generation",
                &mapping_paths,
                self.memory_observation().ok(),
            )
        } else {
            capture_generation_guard_boundary_observation("before_generation")
        };
        report.resource_observations.push(baseline_observation);

        macro_rules! fail_predecode {
            ($stop:expr, $error:expr) => {{
                let message: String = $error;
                report.outcome = GenerationOutcome::Failed;
                report.stop_reason = $stop;
                report.error = Some(message.clone());
                report.stop_detail = Some(message);
                report.successful = false;
                report.state_after = self.state;
                report.context_disposition = GenerationContextDisposition::Unchanged;
                report.resource_observations.push(if full_mapping_boundary {
                    capture_generation_resource_observation("after_rejection", &mapping_paths, None)
                } else {
                    capture_generation_guard_boundary_observation("after_rejection")
                });
                update_bounded_peaks(&mut report);
                report.timing_breakdown.preflight_ns = duration_ns(preflight_started.elapsed());
                return report;
            }};
        }

        macro_rules! clear_kv_or_fail {
            ($context:expr, $session:expr) => {{
                if let Err(error) = $session.try_clear_kv() {
                    self.prefix_cache = None;
                    self.state = ServiceState::Failed;
                    let message = format!("{}: KV clear failed: {error}", $context);
                    report.stop_reason = GenerationStopReason::NativeDecodeError;
                    report.outcome = GenerationOutcome::Failed;
                    report.error = Some(message.clone());
                    report.stop_detail = Some(message);
                    report.successful = false;
                    report.state_after = self.state;
                    report.context_disposition = GenerationContextDisposition::ServiceFailed;
                    report.resource_observations.push(if full_mapping_boundary {
                        capture_generation_resource_observation("after_stop", &mapping_paths, None)
                    } else {
                        capture_generation_guard_boundary_observation("after_stop")
                    });
                    update_bounded_peaks(&mut report);
                    return report;
                }
            }};
        }

        if let Err(error) = request.validate() {
            fail_predecode!(GenerationStopReason::InvalidRequest, error);
        }
        if self.cuda_paged_kv_config.is_some() {
            fail_predecode!(
                GenerationStopReason::Unsupported,
                "bounded generation is not supported with CUDA paged KV".to_string()
            );
        }
        if let Err(error) = self.ensure_generic_kv_mutations_allowed("bounded generation") {
            fail_predecode!(GenerationStopReason::Unsupported, error.to_string());
        }
        if self.state != ServiceState::Ready {
            fail_predecode!(
                GenerationStopReason::IllegalState,
                format!(
                    "invalid service state: expected ready, got {:?}",
                    self.state
                )
            );
        }
        if request.context_reuse == ContextReusePolicy::PrefixReuse && !self.prefix_reuse {
            fail_predecode!(
                GenerationStopReason::InvalidRequest,
                "prefix KV reuse was requested but service prefix reuse is disabled; use full KV reset or enable prefix reuse".to_string()
            );
        }
        let sampling = GenerationOptions {
            prompt: request.prompt.clone().unwrap_or_default(),
            max_tokens: request.max_generated_tokens,
            temperature: request.temperature,
            top_k: request.top_k,
            top_p: request.top_p,
        };
        let mode = if request.is_text_prompt() {
            N3ExperimentInputMode::TextPromptStreaming
        } else {
            N3ExperimentInputMode::ExplicitTokens
        };
        if let Err(error) = self.generation_gate(mode, None, &sampling) {
            fail_predecode!(bounded_stop_for_service_error(&error), error.to_string());
        }
        report.timing_breakdown.preflight_ns = duration_ns(preflight_started.elapsed());
        let tokenization_started = Instant::now();
        let prompt_tokens = if let Some(text) = request.prompt.as_ref() {
            let tokens = match self.encode_prompt_text(text) {
                Ok(tokens) => tokens,
                Err(error) => {
                    fail_predecode!(GenerationStopReason::TokenizerError, error.to_string())
                }
            };
            if tokens.is_empty() {
                fail_predecode!(
                    GenerationStopReason::TokenizerError,
                    "prompt tokenization produced no tokens".to_string()
                );
            }
            if let Err(error) = self.generation_gate_static(mode, Some(tokens.len()), &sampling) {
                fail_predecode!(bounded_stop_for_service_error(&error), error.to_string());
            }
            if let Some(limit) = request.max_prompt_tokens {
                if tokens.len() > limit as usize {
                    fail_predecode!(
                        GenerationStopReason::InvalidRequest,
                        format!(
                            "tokenized prompt has {} tokens, exceeding max_prompt_tokens {limit}",
                            tokens.len()
                        )
                    );
                }
            }
            tokens
        } else {
            let tokens = request.prompt_tokens.clone().unwrap_or_default();
            if let Some(limit) = request.max_prompt_tokens {
                if tokens.len() > limit as usize {
                    fail_predecode!(
                        GenerationStopReason::InvalidRequest,
                        format!(
                            "prompt has {} tokens, exceeding max_prompt_tokens {limit}",
                            tokens.len()
                        )
                    );
                }
            }
            if let Err(error) = self.generation_gate_static(mode, Some(tokens.len()), &sampling) {
                fail_predecode!(bounded_stop_for_service_error(&error), error.to_string());
            }
            let vocab_size = self
                .model
                .as_ref()
                .map(|model| model.metadata().vocab_size as usize)
                .or_else(|| self.tokenizer.as_ref().map(Tokenizer::vocab_size))
                .filter(|size| *size > 0);
            let Some(vocab_size) = vocab_size else {
                fail_predecode!(
                    GenerationStopReason::IllegalState,
                    "loaded model vocabulary size is unavailable".to_string()
                );
            };
            if let Err(error) = validate_prompt_token_ids(&tokens, vocab_size) {
                fail_predecode!(GenerationStopReason::InvalidRequest, error.to_string());
            }
            tokens
        };
        report.timing_breakdown.prompt_tokenization_ns =
            duration_ns(tokenization_started.elapsed());
        report.prompt_tokens = Some(prompt_tokens.clone());
        if let Err(error) = self.ensure_adaptive_gpu_context_capacity(
            prompt_tokens
                .len()
                .saturating_add(request.max_generated_tokens as usize),
        ) {
            fail_predecode!(bounded_stop_for_service_error(&error), error.to_string());
        }
        let expected_vocab_len = self
            .model
            .as_ref()
            .map(|model| model.metadata().vocab_size as usize)
            .filter(|size| *size > 0)
            .or_else(|| {
                self.tokenizer
                    .as_ref()
                    .map(Tokenizer::vocab_size)
                    .filter(|size| *size > 0)
            });
        let baseline_resource = report
            .resource_observations
            .first()
            .map(|observation| observation.resource.clone())
            .unwrap_or_default();
        let baseline_mapping_resident = report
            .resource_observations
            .first()
            .and_then(|observation| observation.mapping_residency.as_ref())
            .map(|mapping| mapping.rss_bytes);
        let checkpoint_policy =
            CheckpointObservationPolicy::for_profile(request.observation_profile);
        report.checkpoint_observation_policy = checkpoint_policy.clone();
        let mut monitor = GenerationExecutionMonitor::new_with_policy(
            effective_limits.clone(),
            baseline_resource,
            baseline_mapping_resident,
            mapping_paths.clone(),
            request.timeout_ms,
            checkpoint_policy,
        );
        if let Err(abort) = bounded_checkpoint(&mut monitor, &mut report, "before_prompt", cancel) {
            let detail = abort.detail();
            report.stop_reason = abort.stop_reason();
            report.outcome = abort.outcome();
            report.error = Some(detail.clone());
            report.stop_detail = Some(detail);
            report.successful = false;
            report.state_after = self.state;
            report.context_disposition = GenerationContextDisposition::Unchanged;
            update_bounded_peaks(&mut report);
            return report;
        }

        let native_model = match self.model.as_ref() {
            Some(model) => model,
            None => fail_predecode!(
                GenerationStopReason::IllegalState,
                "model is not loaded".to_string()
            ),
        };
        let eos = self.eos_token_id();
        let full_kv_reset = request.context_reuse == ContextReusePolicy::FullKvReset;
        let mut reused = if full_kv_reset {
            0
        } else {
            self.reusable_prefix(&prompt_tokens)
        };
        self.prefix_cache = None;
        let native_cache = if full_kv_reset {
            None
        } else {
            self.native_kv_cache.clone()
        };
        let session = match self.session.as_mut() {
            Some(session) => session,
            None => fail_predecode!(
                GenerationStopReason::IllegalState,
                "context is not ready".to_string()
            ),
        };
        let effective_context_tokens = session.context_length();
        let effective_batch_tokens = session.effective_batch_tokens();
        let effective_ubatch_tokens = session.effective_ubatch_tokens();
        let effective_threads = session.effective_threads();
        let effective_sequence_max = session.effective_sequence_max();
        if prompt_tokens.len() >= effective_context_tokens as usize {
            fail_predecode!(
                GenerationStopReason::InvalidRequest,
                format!(
                    "prompt has {} tokens but context length is {effective_context_tokens}",
                    prompt_tokens.len()
                )
            );
        }

        let mut restored_from_cache = false;
        if let Some(cache) = native_cache.as_ref() {
            let context_key = NativeKvContextKey::from_session(session);
            let max_prefix_tokens = prompt_tokens.len().saturating_sub(1);
            let lease = match cache.lookup_prefix(&context_key, &prompt_tokens, max_prefix_tokens) {
                Ok(lease) => lease,
                Err(error) => {
                    clear_kv_or_fail!("native KV lookup reset", session);
                    self.prefix_cache = None;
                    self.state = ServiceState::Ready;
                    report.stop_reason = GenerationStopReason::NativeDecodeError;
                    report.outcome = GenerationOutcome::Failed;
                    let message = format!("native KV lookup failed: {error}");
                    report.error = Some(message.clone());
                    report.stop_detail = Some(message);
                    report.state_after = self.state;
                    report.context_disposition = GenerationContextDisposition::ReusableAfterKvClear;
                    report.resource_observations.push(if full_mapping_boundary {
                        capture_generation_resource_observation("after_stop", &mapping_paths, None)
                    } else {
                        capture_generation_guard_boundary_observation("after_stop")
                    });
                    update_bounded_peaks(&mut report);
                    return report;
                }
            };
            let cache_prefix_len = lease
                .as_ref()
                .map(|lease| lease.prefix_tokens())
                .unwrap_or(0);
            if cache_prefix_len > reused {
                clear_kv_or_fail!("native KV restore reset", session);
                let lease = lease.expect("cache prefix length implies a lease");
                let import_result = session.import_seq_state(0, lease.snapshot());
                drop(lease);
                match import_result {
                    Ok(()) => {
                        if let Err(error) = cache.record_restore(true, cache_prefix_len as u64) {
                            clear_kv_or_fail!("native KV restore accounting reset", session);
                            self.prefix_cache = None;
                            self.state = ServiceState::Ready;
                            report.stop_reason = GenerationStopReason::NativeDecodeError;
                            report.outcome = GenerationOutcome::Failed;
                            let message = format!("native KV restore accounting failed: {error}");
                            report.error = Some(message.clone());
                            report.stop_detail = Some(message);
                            report.state_after = self.state;
                            report.context_disposition =
                                GenerationContextDisposition::ReusableAfterKvClear;
                            report.resource_observations.push(if full_mapping_boundary {
                                capture_generation_resource_observation(
                                    "after_stop",
                                    &mapping_paths,
                                    None,
                                )
                            } else {
                                capture_generation_guard_boundary_observation("after_stop")
                            });
                            update_bounded_peaks(&mut report);
                            return report;
                        }
                        reused = cache_prefix_len;
                        self.prefix_cache = None;
                        restored_from_cache = true;
                    }
                    Err(_) => {
                        clear_kv_or_fail!("native KV failed-restore reset", session);
                        let _ = cache.record_restore(false, 0);
                        reused = 0;
                        self.prefix_cache = None;
                    }
                }
            } else {
                drop(lease);
                if reused == 0 {
                    clear_kv_or_fail!("prefix reset before generation", session);
                } else if let Err(error) = session.remove_kv_range(0, reused as u32, None) {
                    clear_kv_or_fail!("prefix trim fallback reset", session);
                    reused = 0;
                    self.prefix_cache = None;
                    report.prefix_trim_fallback = true;
                    report.warnings.push(format!(
                        "prefix KV trim at {cache_prefix_len} reused token(s) was refused by native memory; cleared KV and fell back to full prompt prefill: {error}"
                    ));
                }
            }
        } else if reused == 0 {
            clear_kv_or_fail!("prefix reset before generation", session);
        } else if let Err(error) = session.remove_kv_range(0, reused as u32, None) {
            let attempted_reused = reused;
            clear_kv_or_fail!("prefix trim fallback reset", session);
            reused = 0;
            self.prefix_cache = None;
            report.prefix_trim_fallback = true;
            report.warnings.push(format!(
                "prefix KV trim at {attempted_reused} reused token(s) was refused by native memory without a native cache fallback; cleared KV and fell back to full prompt prefill: {error}"
            ));
        }

        self.state = ServiceState::Generating;
        let rss_before = process_rss();
        let io_before = process_io();
        let (minor_faults_before, major_faults_before) = process_faults();
        let mut token_io = Vec::new();
        let mut token_ids: Vec<u32> = Vec::new();
        let mut text = String::new();
        let mut emissions: Vec<GenerationEmissionEvent> = Vec::new();
        let mut sink_accepted_text = String::new();
        let mut prompt_decoded_count: u32 = 0;
        let mut continuation_decodes: u32 = 0;
        let prompt_started = Instant::now();

        macro_rules! fail_after_decode {
            ($stop:expr, $error:expr, $state:expr) => {{
                let message: String = $error;
                let requested_state: ServiceState = $state;
                let provider_safety = session.provider_safety_observation();
                let provider_requires_recovery = provider_safety.requires_recovery();
                let clear_failure = if provider_requires_recovery {
                    None
                } else {
                    session.try_clear_kv().err()
                };
                self.prefix_cache = None;
                self.state = if provider_requires_recovery || clear_failure.is_some() {
                    ServiceState::Failed
                } else {
                    requested_state
                };
                let reported_message = match clear_failure.as_ref() {
                    Some(clear_error) => format!(
                        "{message}; KV clear after decode failure also failed: {clear_error}"
                    ),
                    None => message.clone(),
                };
                report.stop_reason = $stop;
                report.outcome = GenerationOutcome::Failed;
                report.error = Some(reported_message.clone());
                report.stop_detail = Some(reported_message);
                report.successful = false;
                report.prompt_tokens_decoded = prompt_decoded_count;
                report.continuation_tokens_decoded = continuation_decodes;
                report.prefix_reused_tokens = reused as u64;
                report.partial_token_ids = token_ids.clone();
                report.partial_text = Some(text.clone());
                report.state_after = self.state;
                report.context_disposition = if self.state == ServiceState::Failed {
                    GenerationContextDisposition::ServiceFailed
                } else {
                    GenerationContextDisposition::ReusableAfterKvClear
                };
                if provider_requires_recovery {
                    report.warnings.push(format!(
                        "provider safety requires context replacement/process restart: {}",
                        provider_safety.summary()
                    ));
                } else if let Some(clear_error) = clear_failure {
                    report.warnings.push(format!(
                        "KV clear after decode failure failed; service marked failed: {clear_error}"
                    ));
                }
                report.resource_observations.push(if full_mapping_boundary {
                    capture_generation_resource_observation("after_stop", &mapping_paths, None)
                } else {
                    capture_generation_guard_boundary_observation("after_stop")
                });
                report.emissions = emissions.clone();
                report.emission_summary = summarize_generation_emissions(
                    &emissions,
                    &sink_accepted_text,
                    token_ids.len() as u32,
                );
                update_bounded_peaks(&mut report);
                return report;
            }};
        }

        macro_rules! abort_after_decode {
            ($abort:expr) => {{
                let abort = $abort;
                let detail = abort.detail();
                let clear_failure = session.try_clear_kv().err();
                let detail = match clear_failure.as_ref() {
                    Some(clear_error) => format!(
                        "{detail}; KV clear after abort also failed: {clear_error}"
                    ),
                    None => detail,
                };
                self.prefix_cache = None;
                self.state = if clear_failure.is_some() {
                    ServiceState::Failed
                } else {
                    ServiceState::Ready
                };
                report.stop_reason = abort.stop_reason();
                report.outcome = abort.outcome();
                report.stop_detail = Some(detail.clone());
                report.error = Some(detail);
                report.successful = false;
                report.prompt_tokens_decoded = prompt_decoded_count;
                report.continuation_tokens_decoded = continuation_decodes;
                report.prefix_reused_tokens = reused as u64;
                report.partial_token_ids = token_ids.clone();
                report.partial_text = Some(text.clone());
                report.state_after = self.state;
                report.context_disposition = if self.state == ServiceState::Failed {
                    GenerationContextDisposition::ServiceFailed
                } else {
                    GenerationContextDisposition::ReusableAfterKvClear
                };
                report.resource_observations.push(if full_mapping_boundary {
                    capture_generation_resource_observation("after_stop", &mapping_paths, None)
                } else {
                    capture_generation_guard_boundary_observation("after_stop")
                });
                report.emissions = emissions.clone();
                report.emission_summary = summarize_generation_emissions(
                    &emissions,
                    &sink_accepted_text,
                    token_ids.len() as u32,
                );
                update_bounded_peaks(&mut report);
                return report;
            }};
        }

        monitor.invalidate_mapping_cache();
        let mut prompt_logits = None;
        let prompt_total_tokens = prompt_tokens.len();
        let last_prompt_index = prompt_total_tokens.saturating_sub(1);
        let cache_store_split =
            (native_cache.is_some() && prompt_total_tokens >= 2).then_some(last_prompt_index);
        let mut next_prompt_position = reused;
        let mut validated_greedy_argmax: Option<u32> = None;
        while next_prompt_position < prompt_total_tokens {
            if let Some(split) = cache_store_split {
                if next_prompt_position == split
                    && !(restored_from_cache && reused == last_prompt_index)
                {
                    if let Some(cache) = native_cache.as_ref() {
                        let _ = cache.store_from_session(session, 0, &prompt_tokens[..split]);
                    }
                }
            }
            if request.observation_profile == ObservationProfile::Full {
                if let Err(abort) = bounded_checkpoint(
                    &mut monitor,
                    &mut report,
                    &format!("before_prompt_token_{next_prompt_position}"),
                    cancel,
                ) {
                    abort_after_decode!(abort);
                }
            }
            let token_io_before = process_io();
            let token_faults_before = process_faults();
            let decode_started = Instant::now();
            let token = prompt_tokens[next_prompt_position];
            let decoded = match session.decode_tokens(&[token], next_prompt_position as u32) {
                Ok(decoded) => decoded,
                Err(error) => fail_after_decode!(
                    GenerationStopReason::NativeDecodeError,
                    format!(
                        "prompt token decode at position {next_prompt_position} failed: {error}"
                    ),
                    ServiceState::Failed
                ),
            };
            let provider_call_ns = duration_ns(decode_started.elapsed());
            monitor.invalidate_mapping_cache();
            let sync_started = Instant::now();
            session.synchronize();
            let provider_sync_ns = duration_ns(sync_started.elapsed());
            let elapsed_ns = provider_call_ns.saturating_add(provider_sync_ns);
            report.timing_breakdown.prompt_decode_ns = report
                .timing_breakdown
                .prompt_decode_ns
                .saturating_add(elapsed_ns);
            report.timing_breakdown.prompt_provider_decode_call_ns = report
                .timing_breakdown
                .prompt_provider_decode_call_ns
                .saturating_add(provider_call_ns);
            report.timing_breakdown.prompt_provider_synchronize_ns = report
                .timing_breakdown
                .prompt_provider_synchronize_ns
                .saturating_add(provider_sync_ns);
            prompt_decoded_count = prompt_decoded_count.saturating_add(1);
            let step = u32::try_from(report.observations.len() + 1).unwrap_or(u32::MAX);
            let observation_started = Instant::now();
            let (observation, observation_error, resource_sampling_ns) =
                build_generation_decode_observation(
                    session,
                    "prompt",
                    1,
                    next_prompt_position as u32,
                    elapsed_ns,
                    decoded.values(),
                    step,
                    &mapping_paths,
                    request.observation_profile,
                );
            report.observations.push(observation);
            if let Some(message) = observation_error {
                report.observation_errors.push(message);
            }
            report.timing_breakdown.decode_observation_ns = report
                .timing_breakdown
                .decode_observation_ns
                .saturating_add(duration_ns(observation_started.elapsed()));
            report.timing_breakdown.decode_resource_observation_ns = report
                .timing_breakdown
                .decode_resource_observation_ns
                .saturating_add(resource_sampling_ns);
            let io_started = Instant::now();
            token_io.push(token_io_sample(
                TokenPhase::Prompt,
                next_prompt_position as u32,
                decode_started.elapsed(),
                token_io_before,
                process_io(),
                token_faults_before,
                process_faults(),
            ));
            report.timing_breakdown.token_io_observation_ns = report
                .timing_breakdown
                .token_io_observation_ns
                .saturating_add(duration_ns(io_started.elapsed()));
            let validation_started = Instant::now();
            let validation_result = validate_decode_observation(
                report
                    .observations
                    .last()
                    .expect("decode observation was just pushed"),
                expected_vocab_len,
                Some(step),
            );
            report.timing_breakdown.decode_observation_ns = report
                .timing_breakdown
                .decode_observation_ns
                .saturating_add(duration_ns(validation_started.elapsed()));
            if let Err(error) = validation_result {
                match error.kind {
                    GenerationObservationErrorKind::NonFiniteLogits => fail_after_decode!(
                        GenerationStopReason::ObservationError,
                        error.detail,
                        ServiceState::Ready
                    ),
                    _ => fail_after_decode!(
                        GenerationStopReason::ObservationError,
                        error.detail,
                        ServiceState::Failed
                    ),
                }
            }
            validated_greedy_argmax = report
                .observations
                .last()
                .and_then(|observation| observation.argmax_token);
            if next_prompt_position == last_prompt_index {
                prompt_logits = Some(decoded);
            }
            if let Err(abort) = bounded_checkpoint(
                &mut monitor,
                &mut report,
                &format!("after_prompt_token_{next_prompt_position}"),
                cancel,
            ) {
                abort_after_decode!(abort);
            }
            next_prompt_position += 1;
        }
        let prompt_ns = duration_ns(prompt_started.elapsed());
        if request.observation_profile == ObservationProfile::Full {
            if let Err(abort) =
                bounded_checkpoint(&mut monitor, &mut report, "after_prompt", cancel)
            {
                abort_after_decode!(abort);
            }
        }
        let mut logits = match prompt_logits {
            Some(logits) => logits,
            None => fail_after_decode!(
                GenerationStopReason::NativeDecodeError,
                "prompt decode produced no logits".to_string(),
                ServiceState::Failed
            ),
        };
        let sampler = Sampler::new(request.temperature, request.top_k, request.top_p);
        let mut sampling_rng = request.seed.map(StdRng::seed_from_u64);
        let mut decoder = match ProviderStreamingDecoder::new(native_model) {
            Ok(decoder) => decoder,
            Err(error) => fail_after_decode!(
                GenerationStopReason::TokenizerError,
                tokenizer_contract_error(error).to_string(),
                ServiceState::Ready
            ),
        };
        let mut first_token: Option<Duration> = None;
        let mut decode_started: Option<Instant> = None;
        let mut stop_reason = GenerationStopReason::ContextLength;
        let mut stop_detail: Option<String> = None;
        let max_tokens = request.max_generated_tokens as usize;
        for generated_index in 0..max_tokens {
            let current_length = prompt_tokens.len().saturating_add(token_ids.len());
            if current_length >= effective_context_tokens as usize {
                stop_reason = GenerationStopReason::ContextLength;
                break;
            }
            let sampling_started = Instant::now();
            // The validated per-decode observation already computed the exact
            // greedy argmax and finite-logit check in the same pass. Reuse it
            // once for greedy sampling instead of rescanning the vocabulary in
            // the sampler; non-greedy sampling still performs its full path.
            let next = if sampler.is_greedy() {
                match validated_greedy_argmax.take() {
                    Some(token) => token,
                    None => match sample_generation_token(&sampler, logits.values()) {
                        Ok(token) => token,
                        Err(error) => fail_after_decode!(
                            GenerationStopReason::ObservationError,
                            error.to_string(),
                            ServiceState::Ready
                        ),
                    },
                }
            } else {
                match sample_generation_token_with_seed(
                    &sampler,
                    logits.values(),
                    sampling_rng.as_mut(),
                ) {
                    Ok(token) => token,
                    Err(error) => fail_after_decode!(
                        GenerationStopReason::ObservationError,
                        error.to_string(),
                        ServiceState::Ready
                    ),
                }
            };
            report.timing_breakdown.sampling_ns = report
                .timing_breakdown
                .sampling_ns
                .saturating_add(duration_ns(sampling_started.elapsed()));
            if Some(next) == eos {
                stop_reason = GenerationStopReason::Eos;
                break;
            }
            if request.stop_tokens.contains(&next) {
                stop_reason = GenerationStopReason::StopToken;
                stop_detail = Some(format!(
                    "sampled stop token {next} after {} generated token(s)",
                    token_ids.len()
                ));
                break;
            }
            token_ids.push(next);
            if first_token.is_none() {
                first_token = Some(prompt_started.elapsed());
                decode_started = Some(Instant::now());
            }
            let tokenizer_started = Instant::now();
            let piece = match decoder.push(next) {
                Ok(piece) => piece,
                Err(error) => fail_after_decode!(
                    GenerationStopReason::TokenizerError,
                    tokenizer_contract_error(error).to_string(),
                    ServiceState::Ready
                ),
            };
            report.timing_breakdown.tokenizer_decode_ns = report
                .timing_breakdown
                .tokenizer_decode_ns
                .saturating_add(duration_ns(tokenizer_started.elapsed()));
            let emission_sequence = emissions.len() as u32 + 1;
            if !piece.is_empty() {
                text.push_str(&piece);
                let sink_started = Instant::now();
                let sink_result = sink(&piece);
                report.timing_breakdown.sink_ns = report
                    .timing_breakdown
                    .sink_ns
                    .saturating_add(duration_ns(sink_started.elapsed()));
                let accepted = sink_result.is_ok();
                emissions.push(GenerationEmissionEvent {
                    sequence: emission_sequence,
                    source: GenerationEmissionSource::Token,
                    token_index: Some(generated_index as u32),
                    token_id: Some(next),
                    elapsed_ns: duration_ns(prompt_started.elapsed()),
                    piece: piece.clone(),
                    piece_bytes: piece.len(),
                    piece_chars: piece.chars().count(),
                    empty_piece: false,
                    sink_called: true,
                    sink_accepted: accepted,
                    cumulative_text_bytes: text.len(),
                    cumulative_text_chars: text.chars().count(),
                });
                if accepted {
                    sink_accepted_text.push_str(&piece);
                } else {
                    let error = sink_result.expect_err("sink failure checked");
                    fail_after_decode!(
                        GenerationStopReason::SinkError,
                        format!("stream sink failed: {error}"),
                        ServiceState::Ready
                    );
                }
            } else {
                emissions.push(GenerationEmissionEvent {
                    sequence: emission_sequence,
                    source: GenerationEmissionSource::Token,
                    token_index: Some(generated_index as u32),
                    token_id: Some(next),
                    elapsed_ns: duration_ns(prompt_started.elapsed()),
                    piece: String::new(),
                    piece_bytes: 0,
                    piece_chars: 0,
                    empty_piece: true,
                    sink_called: false,
                    sink_accepted: true,
                    cumulative_text_bytes: text.len(),
                    cumulative_text_chars: text.chars().count(),
                });
            }
            if token_ids.len() >= max_tokens {
                stop_reason = GenerationStopReason::MaxTokens;
                break;
            }
            let next_position = match prompt_tokens
                .len()
                .checked_add(token_ids.len())
                .and_then(|length| length.checked_sub(1))
                .and_then(|position| u32::try_from(position).ok())
            {
                Some(position) => position,
                None => fail_after_decode!(
                    GenerationStopReason::OtherError,
                    "token position overflow".to_string(),
                    ServiceState::Ready
                ),
            };
            if let Err(abort) = bounded_checkpoint(
                &mut monitor,
                &mut report,
                &format!("before_continue_{generated_index}"),
                cancel,
            ) {
                abort_after_decode!(abort);
            }
            let decode_io_before = process_io();
            let decode_faults_before = process_faults();
            let decode_token_started = Instant::now();
            let next_logits = match session.decode_tokens(&[next], next_position) {
                Ok(logits) => logits,
                Err(error) => fail_after_decode!(
                    GenerationStopReason::NativeDecodeError,
                    format!("continuation decode at position {next_position} failed: {error}"),
                    ServiceState::Failed
                ),
            };
            let provider_call_ns = duration_ns(decode_token_started.elapsed());
            monitor.invalidate_mapping_cache();
            let sync_started = Instant::now();
            session.synchronize();
            let provider_sync_ns = duration_ns(sync_started.elapsed());
            let elapsed_ns = provider_call_ns.saturating_add(provider_sync_ns);
            report.timing_breakdown.continuation_decode_ns = report
                .timing_breakdown
                .continuation_decode_ns
                .saturating_add(elapsed_ns);
            report.timing_breakdown.continuation_provider_decode_call_ns = report
                .timing_breakdown
                .continuation_provider_decode_call_ns
                .saturating_add(provider_call_ns);
            report.timing_breakdown.continuation_provider_synchronize_ns = report
                .timing_breakdown
                .continuation_provider_synchronize_ns
                .saturating_add(provider_sync_ns);
            continuation_decodes = continuation_decodes.saturating_add(1);
            let step = u32::try_from(report.observations.len() + 1).unwrap_or(u32::MAX);
            let observation_started = Instant::now();
            let (observation, observation_error, resource_sampling_ns) =
                build_generation_decode_observation(
                    session,
                    "continuation",
                    1,
                    next_position,
                    elapsed_ns,
                    next_logits.values(),
                    step,
                    &mapping_paths,
                    request.observation_profile,
                );
            report.observations.push(observation);
            if let Some(message) = observation_error {
                report.observation_errors.push(message);
            }
            report.timing_breakdown.decode_observation_ns = report
                .timing_breakdown
                .decode_observation_ns
                .saturating_add(duration_ns(observation_started.elapsed()));
            report.timing_breakdown.decode_resource_observation_ns = report
                .timing_breakdown
                .decode_resource_observation_ns
                .saturating_add(resource_sampling_ns);
            let io_started = Instant::now();
            token_io.push(token_io_sample(
                TokenPhase::Decode,
                token_ids.len() as u32,
                decode_token_started.elapsed(),
                decode_io_before,
                process_io(),
                decode_faults_before,
                process_faults(),
            ));
            report.timing_breakdown.token_io_observation_ns = report
                .timing_breakdown
                .token_io_observation_ns
                .saturating_add(duration_ns(io_started.elapsed()));
            let validation_started = Instant::now();
            let validation_result = validate_decode_observation(
                report
                    .observations
                    .last()
                    .expect("decode observation was just pushed"),
                expected_vocab_len,
                Some(step),
            );
            report.timing_breakdown.decode_observation_ns = report
                .timing_breakdown
                .decode_observation_ns
                .saturating_add(duration_ns(validation_started.elapsed()));
            if let Err(error) = validation_result {
                match error.kind {
                    GenerationObservationErrorKind::NonFiniteLogits => fail_after_decode!(
                        GenerationStopReason::ObservationError,
                        error.detail,
                        ServiceState::Ready
                    ),
                    _ => fail_after_decode!(
                        GenerationStopReason::ObservationError,
                        error.detail,
                        ServiceState::Failed
                    ),
                }
            }
            validated_greedy_argmax = report
                .observations
                .last()
                .and_then(|observation| observation.argmax_token);
            logits = next_logits;
            if let Err(abort) = bounded_checkpoint(
                &mut monitor,
                &mut report,
                &format!("after_continue_{generated_index}"),
                cancel,
            ) {
                abort_after_decode!(abort);
            }
        }
        let finish_started = Instant::now();
        let trailing = match decoder.finish() {
            Ok(trailing) => trailing,
            Err(error) => fail_after_decode!(
                GenerationStopReason::TokenizerError,
                tokenizer_contract_error(error).to_string(),
                ServiceState::Ready
            ),
        };
        report.timing_breakdown.tokenizer_decode_ns = report
            .timing_breakdown
            .tokenizer_decode_ns
            .saturating_add(duration_ns(finish_started.elapsed()));
        let finish_sequence = emissions.len() as u32 + 1;
        if !trailing.is_empty() {
            text.push_str(&trailing);
            let sink_started = Instant::now();
            let sink_result = sink(&trailing);
            report.timing_breakdown.sink_ns = report
                .timing_breakdown
                .sink_ns
                .saturating_add(duration_ns(sink_started.elapsed()));
            let accepted = sink_result.is_ok();
            emissions.push(GenerationEmissionEvent {
                sequence: finish_sequence,
                source: GenerationEmissionSource::Finish,
                token_index: None,
                token_id: None,
                elapsed_ns: duration_ns(prompt_started.elapsed()),
                piece: trailing.clone(),
                piece_bytes: trailing.len(),
                piece_chars: trailing.chars().count(),
                empty_piece: false,
                sink_called: true,
                sink_accepted: accepted,
                cumulative_text_bytes: text.len(),
                cumulative_text_chars: text.chars().count(),
            });
            if accepted {
                sink_accepted_text.push_str(&trailing);
            } else {
                let error = sink_result.expect_err("sink failure checked");
                fail_after_decode!(
                    GenerationStopReason::SinkError,
                    format!("stream sink failed: {error}"),
                    ServiceState::Ready
                );
            }
        } else {
            emissions.push(GenerationEmissionEvent {
                sequence: finish_sequence,
                source: GenerationEmissionSource::Finish,
                token_index: None,
                token_id: None,
                elapsed_ns: duration_ns(prompt_started.elapsed()),
                piece: String::new(),
                piece_bytes: 0,
                piece_chars: 0,
                empty_piece: true,
                sink_called: false,
                sink_accepted: true,
                cumulative_text_bytes: text.len(),
                cumulative_text_chars: text.chars().count(),
            });
        }
        let total_ns = duration_ns(prompt_started.elapsed());
        let decode_ns = decode_started.map(|started| duration_ns(started.elapsed()));
        let generated = token_ids.len() as u64;
        let decode_tokens = generated.saturating_sub(1);
        let io_after = process_io();
        let (minor_faults_after, major_faults_after) = process_faults();
        let memory_split = process_memory_split();
        let counter_delta =
            |before: Option<u64>, after: Option<u64>| Some(after?.saturating_sub(before?));
        let stats = GenerationStats {
            prompt_tokens: prompt_tokens.len() as u64,
            prompt_reused_tokens: reused as u64,
            generated_tokens: generated,
            prompt_processing_ns: prompt_ns,
            time_to_first_token_ns: first_token.map(duration_ns),
            decode_ns,
            total_generation_ns: total_ns,
            prompt_tokens_per_second: rate(
                prompt_tokens.len().saturating_sub(reused) as u64,
                prompt_ns,
            ),
            decode_tokens_per_second: decode_ns.map(|ns| rate(decode_tokens, ns)),
            generation_tokens_per_second: rate(generated, total_ns),
            stop_reason: stop_reason.label().to_string(),
            sampling_seed: request.seed,
            rss_before_bytes: rss_before,
            rss_after_bytes: process_rss(),
            storage_read_bytes: counter_delta(
                io_before.as_ref().map(|io| io.read_bytes),
                io_after.as_ref().map(|io| io.read_bytes),
            ),
            rchar_bytes: counter_delta(
                io_before.as_ref().map(|io| io.rchar_bytes),
                io_after.as_ref().map(|io| io.rchar_bytes),
            ),
            read_syscalls: counter_delta(
                io_before.as_ref().map(|io| io.read_syscalls),
                io_after.as_ref().map(|io| io.read_syscalls),
            ),
            major_faults: counter_delta(major_faults_before, major_faults_after),
            minor_faults: counter_delta(minor_faults_before, minor_faults_after),
            pss_bytes: memory_split.map(|split| split.pss_bytes),
            pss_file_bytes: memory_split.and_then(|split| split.pss_file_bytes),
            pss_anon_bytes: memory_split.and_then(|split| split.pss_anon_bytes),
            anonymous_bytes: memory_split.map(|split| split.anonymous_bytes),
            swap_bytes: memory_split.map(|split| split.swap_bytes),
            token_io,
        };
        let generation = GenerationReport {
            text: text.clone(),
            token_ids: token_ids.clone(),
            stats,
            effective_context_tokens,
            effective_batch_tokens,
            effective_ubatch_tokens,
            effective_threads,
            effective_sequence_max,
            speculative: None,
            n3_experiment_authorization: self.n3_experiment_authorization.clone(),
        };
        self.state = ServiceState::Ready;
        if self.prefix_reuse && !full_kv_reset {
            self.prefix_cache = Some(PrefixCache {
                key: self.prefix_key(),
                tokens: prompt_tokens.clone(),
            });
        }
        report.outcome = GenerationOutcome::Completed;
        report.stop_reason = stop_reason;
        report.stop_detail = stop_detail;
        report.error = None;
        report.successful = true;
        report.generation = Some(generation);
        report.prompt_tokens_decoded = prompt_decoded_count;
        report.continuation_tokens_decoded = continuation_decodes;
        report.prefix_reused_tokens = reused as u64;
        report.state_after = self.state;
        report.context_disposition = GenerationContextDisposition::Reusable;
        report.emissions = emissions;
        report.emission_summary = summarize_generation_emissions(
            &report.emissions,
            &sink_accepted_text,
            token_ids.len() as u32,
        );
        report.resource_observations.push(if full_mapping_boundary {
            capture_generation_resource_observation("after_completion", &mapping_paths, None)
        } else {
            capture_generation_guard_boundary_observation("after_completion")
        });
        update_bounded_peaks(&mut report);
        report
    }

    /// Generate tokens, streaming decoded text into `sink`.
    ///
    /// Cancellation is cooperative and checked between decodes. The service
    /// never switches model, backend, context, or plan during generation.
    pub fn generate<F>(
        &mut self,
        options: &GenerationOptions,
        cancel: &AtomicBool,
        sink: F,
    ) -> Result<GenerationReport, ServiceError>
    where
        F: FnMut(&str) -> Result<(), String>,
    {
        self.generate_with_controls(options, &GenerationControls::default(), cancel, sink)
    }

    /// Generate with optional explicit seeded sampling and stop-token controls.
    /// The default `generate` path delegates here with empty controls, so
    /// existing behavior is unchanged.
    pub fn generate_with_controls<F>(
        &mut self,
        options: &GenerationOptions,
        controls: &GenerationControls,
        cancel: &AtomicBool,
        sink: F,
    ) -> Result<GenerationReport, ServiceError>
    where
        F: FnMut(&str) -> Result<(), String>,
    {
        let pending_overlap = self.pending_pipeline.is_some();
        self.hybrid_pipeline
            .record_request_begin("legacy_text", pending_overlap);
        let result = self.generate_inner(options, controls, cancel, sink);
        self.record_legacy_pipeline_result("legacy_text", &result);
        result
    }

    fn generate_inner<F>(
        &mut self,
        options: &GenerationOptions,
        controls: &GenerationControls,
        cancel: &AtomicBool,
        sink: F,
    ) -> Result<GenerationReport, ServiceError>
    where
        F: FnMut(&str) -> Result<(), String>,
    {
        validate_generation_controls(controls)?;
        if self.cuda_paged_kv_config.is_some() {
            return self.generate_cuda_paged_kv(options, controls, cancel, sink);
        }
        self.ensure_generic_kv_mutations_allowed("contiguous text generation")?;
        if self.state != ServiceState::Ready {
            return Err(ServiceError::InvalidState {
                expected: "ready".to_string(),
                actual: self.state,
            });
        }
        if options.prompt.is_empty() {
            return Err(ServiceError::Configuration("prompt is empty".to_string()));
        }
        self.generation_gate(N3ExperimentInputMode::TextPromptStreaming, None, options)?;
        let prompt_tokens = self.encode_prompt_text(&options.prompt)?;
        if prompt_tokens.is_empty() {
            return Err(ServiceError::Tokenizer(
                "prompt tokenization produced no tokens".to_string(),
            ));
        }
        self.generate_with_prompt_tokens(
            prompt_tokens,
            options,
            controls,
            cancel,
            sink,
            N3ExperimentInputMode::TextPromptStreaming,
        )
    }

    /// Generate tokens from explicit token IDs without text prompt
    /// tokenization. No tokenizer-parity claim is made; the loaded model's
    /// vocabulary bound is enforced before decode. Decoding output text still
    /// uses the loaded tokenizer's decoder.
    pub fn generate_from_tokens<F>(
        &mut self,
        options: &TokenGenerationOptions,
        cancel: &AtomicBool,
        sink: F,
    ) -> Result<GenerationReport, ServiceError>
    where
        F: FnMut(&str) -> Result<(), String>,
    {
        self.generate_from_tokens_with_controls(
            options,
            &GenerationControls::default(),
            cancel,
            sink,
        )
    }

    /// Explicit-token generation with optional seeded sampling and stop-token
    /// controls. The default `generate_from_tokens` path remains unchanged.
    pub fn generate_from_tokens_with_controls<F>(
        &mut self,
        options: &TokenGenerationOptions,
        controls: &GenerationControls,
        cancel: &AtomicBool,
        sink: F,
    ) -> Result<GenerationReport, ServiceError>
    where
        F: FnMut(&str) -> Result<(), String>,
    {
        let pending_overlap = self.pending_pipeline.is_some();
        self.hybrid_pipeline
            .record_request_begin("legacy_tokens", pending_overlap);
        let result = self.generate_from_tokens_inner(options, controls, cancel, sink);
        self.record_legacy_pipeline_result("legacy_tokens", &result);
        result
    }

    fn generate_from_tokens_inner<F>(
        &mut self,
        options: &TokenGenerationOptions,
        controls: &GenerationControls,
        cancel: &AtomicBool,
        sink: F,
    ) -> Result<GenerationReport, ServiceError>
    where
        F: FnMut(&str) -> Result<(), String>,
    {
        validate_generation_controls(controls)?;
        if self.cuda_paged_kv_config.is_some() {
            return Err(ServiceError::UnsupportedExecution(
                "explicit token-ID generation is not supported with CUDA paged KV".to_string(),
            ));
        }
        self.ensure_generic_kv_mutations_allowed("explicit token-ID generation")?;
        if self.state != ServiceState::Ready {
            return Err(ServiceError::InvalidState {
                expected: "ready".to_string(),
                actual: self.state,
            });
        }
        if options.prompt_tokens.is_empty() {
            return Err(ServiceError::Configuration(
                "prompt token IDs are empty".to_string(),
            ));
        }
        let gate_options = GenerationOptions {
            prompt: String::new(),
            max_tokens: options.max_tokens,
            temperature: options.temperature,
            top_k: options.top_k,
            top_p: options.top_p,
        };
        self.generation_gate(
            N3ExperimentInputMode::ExplicitTokens,
            Some(options.prompt_tokens.len()),
            &gate_options,
        )?;
        let vocab_size = self
            .model
            .as_ref()
            .map(|model| model.metadata().vocab_size as usize)
            .or_else(|| self.tokenizer.as_ref().map(Tokenizer::vocab_size))
            .filter(|size| *size > 0)
            .ok_or_else(|| ServiceError::InvalidState {
                expected: "loaded model vocabulary".to_string(),
                actual: self.state,
            })?;
        validate_prompt_token_ids(&options.prompt_tokens, vocab_size)?;
        let generation = GenerationOptions {
            prompt: String::new(),
            max_tokens: options.max_tokens,
            temperature: options.temperature,
            top_k: options.top_k,
            top_p: options.top_p,
        };
        self.generate_with_prompt_tokens(
            options.prompt_tokens.clone(),
            &generation,
            controls,
            cancel,
            sink,
            N3ExperimentInputMode::ExplicitTokens,
        )
    }

    fn generate_with_prompt_tokens<F>(
        &mut self,
        prompt_tokens: Vec<u32>,
        options: &GenerationOptions,
        controls: &GenerationControls,
        cancel: &AtomicBool,
        mut sink: F,
        n3_mode: N3ExperimentInputMode,
    ) -> Result<GenerationReport, ServiceError>
    where
        F: FnMut(&str) -> Result<(), String>,
    {
        self.ensure_generic_kv_mutations_allowed("contiguous token generation")?;
        if self.state != ServiceState::Ready {
            return Err(ServiceError::InvalidState {
                expected: "ready".to_string(),
                actual: self.state,
            });
        }
        self.generation_gate_static(n3_mode, Some(prompt_tokens.len()), options)?;
        if cancel.load(Ordering::Relaxed) {
            return Err(ServiceError::Cancelled);
        }
        self.ensure_adaptive_gpu_context_capacity(
            prompt_tokens
                .len()
                .saturating_add(options.max_tokens as usize),
        )?;
        if cancel.load(Ordering::Relaxed) {
            return Err(ServiceError::Cancelled);
        }
        let n3_active = self.n3_experiment_authorization.is_some();
        let native_model = self
            .model
            .as_ref()
            .ok_or_else(|| ServiceError::InvalidState {
                expected: "model loaded".to_string(),
                actual: self.state,
            })?;
        let eos = self.eos_token_id();
        // Decide prefix reuse before borrowing the session mutably.
        let mut reused = self.reusable_prefix(&prompt_tokens);
        // No cached prefix can remain valid once this generation mutates KV.
        self.prefix_cache = None;
        let native_cache = self.native_kv_cache.clone();
        let session = self
            .session
            .as_mut()
            .ok_or_else(|| ServiceError::InvalidState {
                expected: "session ready".to_string(),
                actual: self.state,
            })?;
        if prompt_tokens.len() >= session.context_length() as usize {
            return Err(ServiceError::Configuration(format!(
                "prompt has {} tokens but context length is {}",
                prompt_tokens.len(),
                session.context_length()
            )));
        }
        let mut restored_from_cache = false;
        if let Some(cache) = native_cache.as_ref() {
            let context_key = NativeKvContextKey::from_session(session);
            let max_prefix_tokens = prompt_tokens.len().saturating_sub(1);
            let lease = cache
                .lookup_prefix(&context_key, &prompt_tokens, max_prefix_tokens)
                .map_err(|error| {
                    ServiceError::Execution(format!("native KV lookup failed: {error}"))
                })?;
            let cache_prefix_len = lease
                .as_ref()
                .map(|lease| lease.prefix_tokens())
                .unwrap_or(0);
            if cache_prefix_len > reused {
                if let Err(error) = clear_kv_checked(session, "native KV restore reset") {
                    self.state = ServiceState::Failed;
                    return Err(error);
                }
                let lease = lease.expect("cache prefix length implies a lease");
                let import_result = session.import_seq_state(0, lease.snapshot());
                drop(lease);
                match import_result {
                    Ok(()) => {
                        cache
                            .record_restore(true, cache_prefix_len as u64)
                            .map_err(|error| {
                                ServiceError::Execution(format!(
                                    "native KV restore accounting failed: {error}"
                                ))
                            })?;
                        reused = cache_prefix_len;
                        self.prefix_cache = None;
                        restored_from_cache = true;
                    }
                    Err(_) => {
                        // Fail open: clear the failed restore and re-prefill
                        // the prompt from position 0. The cache records the
                        // failure; generation stays correct.
                        let clear_result =
                            clear_kv_checked(session, "native KV failed-restore reset");
                        let _ = cache.record_restore(false, 0);
                        reused = 0;
                        self.prefix_cache = None;
                        if let Err(error) = clear_result {
                            self.state = ServiceState::Failed;
                            return Err(error);
                        }
                    }
                }
            } else {
                drop(lease);
                if reused == 0 {
                    if let Err(error) = clear_kv_checked(session, "prefix reset before generation")
                    {
                        self.state = ServiceState::Failed;
                        return Err(error);
                    }
                } else if let Err(error) = session.remove_kv_range(0, reused as u32, None) {
                    self.prefix_cache = None;
                    return Err(ServiceError::Execution(format!(
                        "prefix reuse could not trim KV: {error}"
                    )));
                }
            }
        } else if reused == 0 {
            if let Err(error) = clear_kv_checked(session, "prefix reset before generation") {
                self.state = ServiceState::Failed;
                return Err(error);
            }
        } else if let Err(error) = session.remove_kv_range(0, reused as u32, None) {
            // Fail closed: a partial trim would leave a prefix claim that is not
            // backed by resident KV state.
            self.prefix_cache = None;
            return Err(ServiceError::Execution(format!(
                "prefix reuse could not trim KV: {error}"
            )));
        }
        self.state = ServiceState::Generating;
        let rss_before = process_rss();
        let io_before = process_io();
        let (minor_faults_before, major_faults_before) = process_faults();
        let mut token_io = Vec::new();
        let prompt_started = Instant::now();
        let prompt_io_before = process_io();
        let prompt_faults_before = process_faults();
        let n3_prompt_decode_started = Instant::now();
        let mut logits = if let Some(cache) = native_cache.as_ref() {
            let prompt_len = prompt_tokens.len();
            let last_index = prompt_len.saturating_sub(1);
            if prompt_len >= 2 {
                if reused < last_index {
                    if let Err(error) =
                        session.decode_tokens(&prompt_tokens[reused..last_index], reused as u32)
                    {
                        let (state, message) =
                            legacy_provider_decode_failure(session, error.to_string());
                        self.state = state;
                        self.prefix_cache = None;
                        return Err(ServiceError::Execution(message));
                    }
                    session.synchronize();
                }
                // Store the native prefix state after positions 0..last_index
                // are resident, before decoding the final prompt token. Cache
                // pressure/failure is best-effort and never fails generation.
                if !(restored_from_cache && reused == last_index) {
                    let _ = cache.store_from_session(session, 0, &prompt_tokens[..last_index]);
                }
                match session.decode_tokens(&prompt_tokens[last_index..], last_index as u32) {
                    Ok(logits) => logits,
                    Err(error) => {
                        let (state, message) =
                            legacy_provider_decode_failure(session, error.to_string());

                        self.state = state;

                        self.prefix_cache = None;

                        return Err(ServiceError::Execution(message));
                    }
                }
            } else {
                match session.decode_tokens(&prompt_tokens[reused..], reused as u32) {
                    Ok(logits) => logits,
                    Err(error) => {
                        let (state, message) =
                            legacy_provider_decode_failure(session, error.to_string());

                        self.state = state;

                        self.prefix_cache = None;

                        return Err(ServiceError::Execution(message));
                    }
                }
            }
        } else {
            match session.decode_tokens(&prompt_tokens[reused..], reused as u32) {
                Ok(logits) => logits,
                Err(error) => {
                    let (state, message) =
                        legacy_provider_decode_failure(session, error.to_string());

                    self.state = state;

                    self.prefix_cache = None;

                    return Err(ServiceError::Execution(message));
                }
            }
        };
        session.synchronize();
        if n3_active {
            if let Err(error) = observe_n3_decode(
                &mut self.n3_decode_observations,
                session,
                "prompt",
                u32::try_from(prompt_tokens.len()).unwrap_or(u32::MAX),
                u32::try_from(reused).unwrap_or(u32::MAX),
                duration_ns(n3_prompt_decode_started.elapsed()),
                logits.values(),
            ) {
                self.state = ServiceState::Ready;
                self.prefix_cache = None;
                return Err(error);
            }
        }
        let prompt_ns = duration_ns(prompt_started.elapsed());
        token_io.push(token_io_sample(
            TokenPhase::Prompt,
            0,
            prompt_started.elapsed(),
            prompt_io_before,
            process_io(),
            prompt_faults_before,
            process_faults(),
        ));
        let sampler = Sampler::new(options.temperature, options.top_k, options.top_p);
        let mut sampling_rng = controls.seed.map(StdRng::seed_from_u64);
        let mut decoder =
            ProviderStreamingDecoder::new(native_model).map_err(tokenizer_contract_error)?;
        let mut token_ids = Vec::new();
        let mut text = String::new();
        let mut first_token: Option<Duration> = None;
        let mut decode_started: Option<Instant> = None;
        let mut stop_reason = if options.max_tokens == 0 {
            "max_tokens"
        } else {
            "context_length"
        };
        let max_tokens = usize::try_from(options.max_tokens).unwrap_or(usize::MAX);
        for _ in 0..max_tokens {
            if cancel.load(Ordering::Relaxed) {
                stop_reason = "cancelled";
                break;
            }
            let current_length = prompt_tokens.len().saturating_add(token_ids.len());
            if current_length >= session.context_length() as usize {
                stop_reason = "context_length";
                break;
            }
            let next = match sample_generation_token_with_seed(
                &sampler,
                logits.values(),
                sampling_rng.as_mut(),
            ) {
                Ok(token) => token,
                Err(error) => {
                    self.state = ServiceState::Ready;
                    return Err(error);
                }
            };
            if Some(next) == eos {
                stop_reason = "eos";
                break;
            }
            if controls.stop_tokens.contains(&next) {
                stop_reason = "stop_token";
                break;
            }
            token_ids.push(next);
            if first_token.is_none() {
                first_token = Some(prompt_started.elapsed());
                decode_started = Some(Instant::now());
            }
            let piece = match decoder.push(next) {
                Ok(piece) => piece,
                Err(error) => {
                    self.state = ServiceState::Ready;
                    return Err(tokenizer_contract_error(error));
                }
            };
            if !piece.is_empty() {
                text.push_str(&piece);
                if let Err(error) = sink(&piece) {
                    self.state = ServiceState::Ready;
                    return Err(ServiceError::Sink(error));
                }
            }
            if token_ids.len() >= max_tokens {
                stop_reason = "max_tokens";
                break;
            }
            let next_position = prompt_tokens
                .len()
                .checked_add(token_ids.len())
                .and_then(|length| length.checked_sub(1))
                .ok_or_else(|| ServiceError::Execution("token position overflow".to_string()))?;
            let next_position = u32::try_from(next_position)
                .map_err(|_| ServiceError::Execution("token position exceeds u32".to_string()))?;
            if cancel.load(Ordering::Relaxed) {
                stop_reason = "cancelled";
                break;
            }
            let decode_io_before = process_io();
            let decode_faults_before = process_faults();
            let decode_token_started = Instant::now();
            logits = match session.decode_tokens(&[next], next_position) {
                Ok(logits) => logits,
                Err(error) => {
                    let (state, message) =
                        legacy_provider_decode_failure(session, error.to_string());
                    self.state = state;
                    self.prefix_cache = None;
                    return Err(ServiceError::Execution(message));
                }
            };
            session.synchronize();
            if n3_active {
                if let Err(error) = observe_n3_decode(
                    &mut self.n3_decode_observations,
                    session,
                    "continuation",
                    1,
                    next_position,
                    duration_ns(decode_token_started.elapsed()),
                    logits.values(),
                ) {
                    self.state = ServiceState::Ready;
                    self.prefix_cache = None;
                    return Err(error);
                }
            }
            token_io.push(token_io_sample(
                TokenPhase::Decode,
                token_ids.len() as u32,
                decode_token_started.elapsed(),
                decode_io_before,
                process_io(),
                decode_faults_before,
                process_faults(),
            ));
        }
        let trailing = match decoder.finish() {
            Ok(trailing) => trailing,
            Err(error) => {
                self.state = ServiceState::Ready;
                return Err(tokenizer_contract_error(error));
            }
        };
        if !trailing.is_empty() {
            text.push_str(&trailing);
            if let Err(error) = sink(&trailing) {
                self.state = ServiceState::Ready;
                return Err(ServiceError::Sink(error));
            }
        }
        let total_ns = duration_ns(prompt_started.elapsed());
        let decode_ns = decode_started.map(|started| duration_ns(started.elapsed()));
        let generated = token_ids.len() as u64;
        let decode_tokens = generated.saturating_sub(1);
        let io_after = process_io();
        let (minor_faults_after, major_faults_after) = process_faults();
        let memory_split = process_memory_split();
        let counter_delta =
            |before: Option<u64>, after: Option<u64>| Some(after?.saturating_sub(before?));
        let stats = GenerationStats {
            prompt_tokens: prompt_tokens.len() as u64,
            prompt_reused_tokens: reused as u64,
            generated_tokens: generated,
            prompt_processing_ns: prompt_ns,
            time_to_first_token_ns: first_token.map(duration_ns),
            decode_ns,
            total_generation_ns: total_ns,
            prompt_tokens_per_second: rate(
                prompt_tokens.len().saturating_sub(reused) as u64,
                prompt_ns,
            ),
            decode_tokens_per_second: decode_ns.map(|ns| rate(decode_tokens, ns)),
            generation_tokens_per_second: rate(generated, total_ns),
            stop_reason: stop_reason.to_string(),
            sampling_seed: controls.seed,
            rss_before_bytes: rss_before,
            rss_after_bytes: process_rss(),
            storage_read_bytes: counter_delta(
                io_before.as_ref().map(|io| io.read_bytes),
                io_after.as_ref().map(|io| io.read_bytes),
            ),
            rchar_bytes: counter_delta(
                io_before.as_ref().map(|io| io.rchar_bytes),
                io_after.as_ref().map(|io| io.rchar_bytes),
            ),
            read_syscalls: counter_delta(
                io_before.as_ref().map(|io| io.read_syscalls),
                io_after.as_ref().map(|io| io.read_syscalls),
            ),
            major_faults: counter_delta(major_faults_before, major_faults_after),
            minor_faults: counter_delta(minor_faults_before, minor_faults_after),
            pss_bytes: memory_split.map(|split| split.pss_bytes),
            pss_file_bytes: memory_split.and_then(|split| split.pss_file_bytes),
            pss_anon_bytes: memory_split.and_then(|split| split.pss_anon_bytes),
            anonymous_bytes: memory_split.map(|split| split.anonymous_bytes),
            swap_bytes: memory_split.map(|split| split.swap_bytes),
            token_io,
        };
        let report = GenerationReport {
            text,
            token_ids,
            stats,
            effective_context_tokens: session.context_length(),
            effective_batch_tokens: session.effective_batch_tokens(),
            effective_ubatch_tokens: session.effective_ubatch_tokens(),
            effective_threads: session.effective_threads(),
            effective_sequence_max: session.effective_sequence_max(),
            speculative: None,
            n3_experiment_authorization: self.n3_experiment_authorization.clone(),
        };
        self.state = ServiceState::Ready;
        if self.prefix_reuse {
            self.prefix_cache = Some(PrefixCache {
                key: self.prefix_key(),
                tokens: prompt_tokens.clone(),
            });
        }
        if stop_reason == "cancelled" {
            return Err(ServiceError::Cancelled);
        }
        Ok(report)
    }

    /// Decode a contiguous-KV probe and return owned logits for the prompt and
    /// each explicitly supplied continuation token. Used for evidence only;
    /// it never enables paged KV or falls back across modes.
    pub fn contiguous_logit_probe(
        &mut self,
        prompt: &str,
        continuation_tokens: &[u32],
    ) -> Result<LogitProbeReport, ServiceError> {
        if self.cuda_paged_kv_config.is_some() {
            return Err(ServiceError::Configuration(
                "contiguous logit probe cannot run on a CUDA paged-KV service".to_string(),
            ));
        }
        self.ensure_generic_kv_mutations_allowed("contiguous logit probe")?;
        if self.state != ServiceState::Ready {
            return Err(ServiceError::InvalidState {
                expected: "ready".to_string(),
                actual: self.state,
            });
        }
        self.ensure_inference_execution_supported()?;
        if prompt.is_empty() {
            return Err(ServiceError::Configuration("prompt is empty".to_string()));
        }
        let prompt_tokens = self.encode_prompt_text(prompt)?;
        if prompt_tokens.is_empty() {
            return Err(ServiceError::Tokenizer(
                "prompt tokenization produced no tokens".to_string(),
            ));
        }
        let prompt_len = prompt_tokens.len();
        let last_position = prompt_len
            .checked_add(continuation_tokens.len())
            .and_then(|value| value.checked_sub(1))
            .ok_or_else(|| ServiceError::Configuration("probe token range overflow".to_string()))?;
        let session = self
            .session
            .as_mut()
            .ok_or_else(|| ServiceError::InvalidState {
                expected: "session ready".to_string(),
                actual: self.state,
            })?;
        if last_position >= session.context_length() as usize {
            return Err(ServiceError::Configuration(format!(
                "contiguous probe requires {} positions but context length is {}",
                last_position + 1,
                session.context_length()
            )));
        }
        self.prefix_cache = None;
        if let Err(error) = session.try_clear_kv() {
            self.state = ServiceState::Failed;
            return Err(ServiceError::Execution(format!(
                "contiguous probe reset failed: {error}"
            )));
        }
        let mut steps = Vec::with_capacity(continuation_tokens.len() + 1);
        let logits = match session.decode_tokens(&prompt_tokens, 0) {
            Ok(logits) => logits,
            Err(error) => {
                let safety = session.provider_safety_observation();
                let requires_recovery = safety.requires_recovery();
                if requires_recovery {
                    self.state = ServiceState::Failed;
                    return Err(ServiceError::Execution(format!(
                        "contiguous probe prompt decode failed: {error}; provider safety requires context recovery/unload: {}",
                        safety.summary()
                    )));
                }
                if let Err(clear_error) = session.try_clear_kv() {
                    self.state = ServiceState::Failed;
                    return Err(ServiceError::Execution(format!(
                        "contiguous probe prompt decode failed: {error}; KV clear also failed: {clear_error}"
                    )));
                }
                self.state = ServiceState::Ready;
                return Err(ServiceError::Execution(error.to_string()));
            }
        };
        session.synchronize();
        steps.push(LogitProbeStep {
            label: "prompt".to_string(),
            position: (prompt_len - 1) as u32,
            token_id: None,
            logits: logits.values().to_vec(),
        });
        for (index, token) in continuation_tokens.iter().enumerate() {
            let position = (prompt_len + index) as u32;
            let logits = match session.decode_tokens(&[*token], position) {
                Ok(logits) => logits,
                Err(error) => {
                    let safety = session.provider_safety_observation();
                    let requires_recovery = safety.requires_recovery();
                    if requires_recovery {
                        self.state = ServiceState::Failed;
                        return Err(ServiceError::Execution(format!(
                            "contiguous probe continuation decode at position {position} failed: {error}; provider safety requires context recovery/unload: {}",
                            safety.summary()
                        )));
                    }
                    if let Err(clear_error) = session.try_clear_kv() {
                        self.state = ServiceState::Failed;
                        return Err(ServiceError::Execution(format!(
                            "contiguous probe continuation decode at position {position} failed: {error}; KV clear also failed: {clear_error}"
                        )));
                    }
                    self.state = ServiceState::Ready;
                    return Err(ServiceError::Execution(format!(
                        "contiguous probe continuation decode at position {position} failed: {error}"
                    )));
                }
            };
            session.synchronize();
            steps.push(LogitProbeStep {
                label: format!("next{}", index + 1),
                position,
                token_id: Some(*token),
                logits: logits.values().to_vec(),
            });
        }
        Ok(LogitProbeReport {
            schema_version: 1,
            mode: "contiguous".to_string(),
            prompt: prompt.to_string(),
            prompt_tokens,
            continuation_tokens: continuation_tokens.to_vec(),
            steps,
            reversed_physical_order: false,
            corrupted_block_id: None,
            paged_kv_snapshot_before_cleanup: None,
            paged_kv_cleanup: None,
            notes: vec!["contiguous-KV probe; explicit sync after each decode".to_string()],
        })
    }

    /// CUDA paged-KV logit probe for real-model evidence. Supports a normal
    /// lazy page-boundary run, reversed logical-to-physical block binding, and
    /// an explicit external block-zero corruption step before the last
    /// continuation token. Every path cleans up the sequence blocks afterward.
    pub fn cuda_paged_kv_logit_probe(
        &mut self,
        prompt: &str,
        continuation_tokens: &[u32],
        reverse_physical_order: bool,
        corrupt_before_last: bool,
    ) -> Result<LogitProbeReport, ServiceError> {
        if self.state != ServiceState::Ready {
            return Err(ServiceError::InvalidState {
                expected: "ready".to_string(),
                actual: self.state,
            });
        }
        self.require_cuda_paged_kv_ready("logit_probe")?;
        self.ensure_inference_execution_supported()?;
        if prompt.is_empty() {
            return Err(ServiceError::Configuration("prompt is empty".to_string()));
        }
        if corrupt_before_last && continuation_tokens.is_empty() {
            return Err(ServiceError::Configuration(
                "corrupt_before_last requires at least one continuation token".to_string(),
            ));
        }
        let prompt_tokens = self.encode_prompt_text(prompt)?;
        if prompt_tokens.is_empty() {
            return Err(ServiceError::Tokenizer(
                "prompt tokenization produced no tokens".to_string(),
            ));
        }
        let prompt_len = prompt_tokens.len();
        let total_tokens = prompt_len.saturating_add(continuation_tokens.len());
        let request = GpuPagedKvAdmissionRequest::BeginSequence {
            sequence: Some(0),
            required_tokens: u32::try_from(total_tokens).unwrap_or(u32::MAX),
            device_selector: None,
        };
        self.admit_cuda_paged_kv_request(&request)?;
        let session = self
            .session
            .as_mut()
            .ok_or_else(|| ServiceError::InvalidState {
                expected: "session ready".to_string(),
                actual: self.state,
            })?;
        if total_tokens >= session.context_length() as usize {
            return Err(ServiceError::Configuration(format!(
                "paged probe requires {total_tokens} positions but context length is {}",
                session.context_length()
            )));
        }
        let attachment = self
            .cuda_paged_kv
            .as_mut()
            .ok_or_else(|| ServiceError::InvalidState {
                expected: "CUDA paged-KV attachment".to_string(),
                actual: self.state,
            })?;
        if attachment.manager.sequence_count() > 0 {
            return Err(ServiceError::Execution(
                "active CUDA paged-KV sequence(s) exist; finish or cancel them before probe"
                    .to_string(),
            ));
        }
        if attachment.manager.block_count() > 0 {
            match attachment.manager.cleanup(session) {
                Ok(report) if report.complete => {
                    self.last_cuda_paged_kv_cleanup = Some(report);
                }
                Ok(report) => {
                    return Err(ServiceError::Execution(format!(
                        "residual CUDA paged-KV state before probe: {}",
                        report.errors.join("; ")
                    )));
                }
                Err(error) => return Err(cuda_paged_kv_service_error(error)),
            }
        }
        if reverse_physical_order {
            let blocks_needed =
                total_tokens.div_ceil(attachment.manager.layout().block_tokens as usize) as u32;
            let mut blocks = match attachment.manager.allocate_blocks(session, blocks_needed) {
                Ok(blocks) => blocks,
                Err(error) => {
                    let suffix = cleanup_cuda_paged_kv_probe_error(session, attachment);
                    return Err(ServiceError::Execution(format!("{error}; {suffix}")));
                }
            };
            blocks.reverse();
            if let Err(error) = attachment.manager.bind_new_sequence(session, 0, &blocks, 0) {
                let suffix = cleanup_cuda_paged_kv_probe_error(session, attachment);
                return Err(ServiceError::Execution(format!("{error}; {suffix}")));
            }
        } else if let Err(error) =
            attachment
                .manager
                .create_sequence(session, 0, prompt_len as u32, 0)
        {
            let suffix = cleanup_cuda_paged_kv_probe_error(session, attachment);
            return Err(ServiceError::Execution(format!("{error}; {suffix}")));
        }
        let sequence_blocks = attachment
            .manager
            .sequence_snapshot(0)
            .map(|sequence| sequence.managed_block_ids)
            .unwrap_or_default();
        let mut steps = Vec::with_capacity(continuation_tokens.len() + 1);
        let mut logits = match session.decode_tokens(&prompt_tokens, 0) {
            Ok(logits) => logits,
            Err(error) => {
                let suffix = cleanup_cuda_paged_kv_probe_error(session, attachment);
                let safety = session.provider_safety_observation();
                let requires_recovery = safety.requires_recovery();
                if requires_recovery {
                    self.state = ServiceState::Failed;
                }
                return Err(ServiceError::Execution(if requires_recovery {
                    format!(
                        "paged prompt decode failed: {error}; {suffix}; provider safety requires context recovery/unload: {}",
                        safety.summary()
                    )
                } else {
                    format!("paged prompt decode failed: {error}; {suffix}")
                }));
            }
        };
        session.synchronize();
        if let Err(error) = attachment
            .manager
            .note_committed_tokens(0, prompt_len as u32)
        {
            let suffix = cleanup_cuda_paged_kv_probe_error(session, attachment);
            return Err(ServiceError::Execution(format!("{error}; {suffix}")));
        }
        steps.push(LogitProbeStep {
            label: "prompt".to_string(),
            position: (prompt_len - 1) as u32,
            token_id: None,
            logits: logits.values().to_vec(),
        });
        let mut committed = prompt_len as u32;
        let last_index = continuation_tokens.len().saturating_sub(1);
        let mut corrupted_block_id = None;
        for (index, token) in continuation_tokens.iter().enumerate() {
            if corrupt_before_last && index == last_index {
                session.synchronize();
                let block_id = match sequence_blocks.first().copied() {
                    Some(block_id) => block_id,
                    None => {
                        let suffix = cleanup_cuda_paged_kv_probe_error(session, attachment);
                        return Err(ServiceError::Execution(format!(
                            "no block available for corruption step; {suffix}"
                        )));
                    }
                };
                if let Err(error) = attachment
                    .manager
                    .overwrite_block_with_zeros_for_evidence(block_id)
                {
                    let suffix = cleanup_cuda_paged_kv_probe_error(session, attachment);
                    return Err(ServiceError::Execution(format!(
                        "external block corruption failed: {error}; {suffix}"
                    )));
                }
                corrupted_block_id = Some(block_id);
            }
            let required_tokens = committed.saturating_add(1);
            if let Err(error) =
                attachment
                    .manager
                    .ensure_sequence_capacity(session, 0, required_tokens, committed)
            {
                let suffix = cleanup_cuda_paged_kv_probe_error(session, attachment);
                return Err(ServiceError::Execution(format!("{error}; {suffix}")));
            }
            logits = match session.decode_tokens(&[*token], committed) {
                Ok(logits) => logits,
                Err(error) => {
                    let suffix = cleanup_cuda_paged_kv_probe_error(session, attachment);
                    let safety = session.provider_safety_observation();
                    let requires_recovery = safety.requires_recovery();
                    if requires_recovery {
                        self.state = ServiceState::Failed;
                    }
                    return Err(ServiceError::Execution(if requires_recovery {
                        format!(
                            "paged decode failed at position {committed}: {error}; {suffix}; provider safety requires context recovery/unload: {}",
                            safety.summary()
                        )
                    } else {
                        format!("paged decode failed at position {committed}: {error}; {suffix}")
                    }));
                }
            };
            session.synchronize();
            if let Err(error) = attachment.manager.note_committed_tokens(0, required_tokens) {
                let suffix = cleanup_cuda_paged_kv_probe_error(session, attachment);
                return Err(ServiceError::Execution(format!("{error}; {suffix}")));
            }
            steps.push(LogitProbeStep {
                label: format!("next{}", index + 1),
                position: committed,
                token_id: Some(*token),
                logits: logits.values().to_vec(),
            });
            committed = required_tokens;
        }
        let snapshot = match attachment.manager.snapshot(Some(session)) {
            Ok(snapshot) => snapshot,
            Err(error) => {
                let suffix = cleanup_cuda_paged_kv_probe_error(session, attachment);
                return Err(ServiceError::Execution(format!(
                    "paged-KV snapshot failed: {error}; {suffix}"
                )));
            }
        };
        let cleanup = match attachment.manager.cleanup(session) {
            Ok(report) if report.complete => report,
            Ok(report) => {
                self.last_cuda_paged_kv_cleanup = Some(report.clone());
                return Err(ServiceError::Execution(format!(
                    "CUDA paged-KV cleanup incomplete after probe: blocks_remaining={} sequences_remaining={} errors={:?}",
                    report.blocks_remaining, report.sequences_remaining, report.errors
                )));
            }
            Err(error) => return Err(cuda_paged_kv_service_error(error)),
        };
        self.last_cuda_paged_kv_cleanup = Some(cleanup.clone());
        Ok(LogitProbeReport {
            schema_version: 1,
            mode: "cuda_paged_kv".to_string(),
            prompt: prompt.to_string(),
            prompt_tokens,
            continuation_tokens: continuation_tokens.to_vec(),
            steps,
            reversed_physical_order: reverse_physical_order,
            corrupted_block_id,
            paged_kv_snapshot_before_cleanup: Some(snapshot),
            paged_kv_cleanup: Some(cleanup),
            notes: vec![
                "paged probe uses explicit forgeCORE R12.4 model-level CUDA paged KV".to_string(),
                if reverse_physical_order {
                    "physical block binding order was reversed before decode".to_string()
                } else {
                    "logical-physical block binding used lazy page-boundary extension".to_string()
                },
                if corrupt_before_last {
                    "external block zero overwrite was applied through an explicit R12.0 transfer before the final decode"
                        .to_string()
                } else {
                    "no external block corruption was applied".to_string()
                },
            ],
        })
    }

    /// CUDA paged-KV generation path. It starts a fresh native paged sequence
    /// for this request, extends the table only at page boundaries, decodes
    /// through the normal forgeCORE context path, and always releases the
    /// sequence/blocks before returning (including cancellation/error paths).
    fn generate_cuda_paged_kv<F>(
        &mut self,
        options: &GenerationOptions,
        controls: &GenerationControls,
        cancel: &AtomicBool,
        mut sink: F,
    ) -> Result<GenerationReport, ServiceError>
    where
        F: FnMut(&str) -> Result<(), String>,
    {
        if self.state != ServiceState::Ready {
            return Err(ServiceError::InvalidState {
                expected: "ready".to_string(),
                actual: self.state,
            });
        }
        self.require_cuda_paged_kv_ready("generate")?;
        self.ensure_inference_execution_supported()?;
        self.prefix_cache = None;
        if options.prompt.is_empty() {
            return Err(ServiceError::Configuration("prompt is empty".to_string()));
        }
        let prompt_tokens = self.encode_prompt_text(&options.prompt)?;
        if prompt_tokens.is_empty() {
            return Err(ServiceError::Tokenizer(
                "prompt tokenization produced no tokens".to_string(),
            ));
        }
        let context_length = self
            .session
            .as_ref()
            .map(ForgeCoreSession::context_length)
            .ok_or_else(|| ServiceError::InvalidState {
                expected: "session ready".to_string(),
                actual: self.state,
            })?;
        if prompt_tokens.len() >= context_length as usize {
            return Err(ServiceError::Configuration(format!(
                "prompt has {} tokens but context length is {}",
                prompt_tokens.len(),
                context_length
            )));
        }
        let prompt_len = prompt_tokens.len();
        let begin_request = GpuPagedKvAdmissionRequest::BeginSequence {
            sequence: Some(0),
            required_tokens: u32::try_from(prompt_len).unwrap_or(u32::MAX),
            device_selector: None,
        };
        self.admit_cuda_paged_kv_request(&begin_request)?;
        let native_model = self
            .model
            .as_ref()
            .ok_or_else(|| ServiceError::InvalidState {
                expected: "model loaded".to_string(),
                actual: self.state,
            })?;
        let eos = self.eos_token_id();
        let mut decoder =
            ProviderStreamingDecoder::new(native_model).map_err(tokenizer_contract_error)?;
        let session = self
            .session
            .as_mut()
            .ok_or_else(|| ServiceError::InvalidState {
                expected: "session ready".to_string(),
                actual: self.state,
            })?;
        let attachment = self
            .cuda_paged_kv
            .as_mut()
            .ok_or_else(|| ServiceError::InvalidState {
                expected: "CUDA paged-KV attachment".to_string(),
                actual: self.state,
            })?;
        // Never implicitly wipe active multi-sequence ownership. Normally
        // completed retained free blocks may be reused; pending deferred
        // releases are drained when their native views are gone.
        if attachment.manager.sequence_count() > 0 {
            return Err(ServiceError::Execution(
                "active CUDA paged-KV sequence(s) exist; finish or cancel them before generate"
                    .to_string(),
            ));
        }
        let _ = attachment.manager.drain_pending_releases(session);
        if let Err(error) = attachment
            .manager
            .create_sequence(session, 0, prompt_len as u32, 0)
        {
            let mapped = cuda_paged_kv_service_error(error);
            self.cuda_paged_kv_admission
                .record_boundary_rejection("generate.begin_sequence", &mapped.to_string());
            let (error, report) = cleanup_pool_after_generate_error(
                &mut self.cuda_paged_kv_operational,
                session,
                attachment,
                "generate.begin_sequence",
                mapped,
            );
            if let Some(report) = report {
                self.last_cuda_paged_kv_cleanup = Some(report);
            }
            let provider_safety = session.provider_safety_observation();
            self.state = if provider_safety.requires_recovery()
                || provider_safety.requires_process_restart()
            {
                ServiceState::Failed
            } else {
                ServiceState::Ready
            };
            return Err(error);
        }
        self.state = ServiceState::Generating;
        let rss_before = process_rss();
        let io_before = process_io();
        let (minor_faults_before, major_faults_before) = process_faults();
        let mut token_io = Vec::new();
        let prompt_started = Instant::now();
        let prompt_io_before = process_io();
        let prompt_faults_before = process_faults();
        let mut logits = match session.decode_tokens(&prompt_tokens, 0) {
            Ok(logits) => logits,
            Err(error) => {
                let original = ServiceError::Execution(error.to_string());
                let (error, report) = cleanup_pool_after_generate_error(
                    &mut self.cuda_paged_kv_operational,
                    session,
                    attachment,
                    "generate.prompt_decode",
                    original,
                );
                if let Some(report) = report {
                    self.last_cuda_paged_kv_cleanup = Some(report);
                }
                let safety = session.provider_safety_observation();
                if safety.requires_recovery() {
                    self.state = ServiceState::Failed;
                    self.prefix_cache = None;
                    return Err(append_error_context(
                        error,
                        format!(
                            "provider safety requires context recovery/unload: {}",
                            safety.summary()
                        ),
                    ));
                }
                let provider_safety = session.provider_safety_observation();
                self.state = if provider_safety.requires_recovery()
                    || provider_safety.requires_process_restart()
                {
                    ServiceState::Failed
                } else {
                    ServiceState::Ready
                };
                return Err(error);
            }
        };
        session.synchronize();
        if let Err(error) = attachment
            .manager
            .note_committed_tokens(0, prompt_len as u32)
        {
            let mapped = cuda_paged_kv_service_error(error);
            let (error, report) = cleanup_pool_after_generate_error(
                &mut self.cuda_paged_kv_operational,
                session,
                attachment,
                "generate.prompt_bookkeeping",
                mapped,
            );
            if let Some(report) = report {
                self.last_cuda_paged_kv_cleanup = Some(report);
            }
            let provider_safety = session.provider_safety_observation();
            self.state = if provider_safety.requires_recovery()
                || provider_safety.requires_process_restart()
            {
                ServiceState::Failed
            } else {
                ServiceState::Ready
            };
            return Err(error);
        }
        let prompt_ns = duration_ns(prompt_started.elapsed());
        token_io.push(token_io_sample(
            TokenPhase::Prompt,
            0,
            prompt_started.elapsed(),
            prompt_io_before,
            process_io(),
            prompt_faults_before,
            process_faults(),
        ));
        let sampler = Sampler::new(options.temperature, options.top_k, options.top_p);
        let mut sampling_rng = controls.seed.map(StdRng::seed_from_u64);
        let mut token_ids = Vec::new();
        let mut text = String::new();
        let mut first_token: Option<Duration> = None;
        let mut decode_started: Option<Instant> = None;
        let mut stop_reason = if options.max_tokens == 0 {
            "max_tokens"
        } else {
            "context_length"
        };
        let max_tokens = usize::try_from(options.max_tokens).unwrap_or(usize::MAX);
        for _ in 0..max_tokens {
            if cancel.load(Ordering::Relaxed) {
                stop_reason = "cancelled";
                break;
            }
            let current_length = prompt_len.saturating_add(token_ids.len());
            if current_length >= context_length as usize {
                stop_reason = "context_length";
                break;
            }
            let next = match sample_generation_token_with_seed(
                &sampler,
                logits.values(),
                sampling_rng.as_mut(),
            ) {
                Ok(token) => token,
                Err(original) => {
                    let (error, report) = cleanup_pool_after_generate_error(
                        &mut self.cuda_paged_kv_operational,
                        session,
                        attachment,
                        "generate.sampling",
                        original,
                    );
                    if let Some(report) = report {
                        self.last_cuda_paged_kv_cleanup = Some(report);
                    }
                    let provider_safety = session.provider_safety_observation();
                    self.state = if provider_safety.requires_recovery()
                        || provider_safety.requires_process_restart()
                    {
                        ServiceState::Failed
                    } else {
                        ServiceState::Ready
                    };
                    return Err(error);
                }
            };
            if Some(next) == eos {
                stop_reason = "eos";
                break;
            }
            if controls.stop_tokens.contains(&next) {
                stop_reason = "stop_token";
                break;
            }
            token_ids.push(next);
            if first_token.is_none() {
                first_token = Some(prompt_started.elapsed());
                decode_started = Some(Instant::now());
            }
            let piece = match decoder.push(next) {
                Ok(piece) => piece,
                Err(error) => {
                    let original = tokenizer_contract_error(error);
                    let (error, report) = cleanup_pool_after_generate_error(
                        &mut self.cuda_paged_kv_operational,
                        session,
                        attachment,
                        "generate.decode_text",
                        original,
                    );
                    if let Some(report) = report {
                        self.last_cuda_paged_kv_cleanup = Some(report);
                    }
                    let provider_safety = session.provider_safety_observation();
                    self.state = if provider_safety.requires_recovery()
                        || provider_safety.requires_process_restart()
                    {
                        ServiceState::Failed
                    } else {
                        ServiceState::Ready
                    };
                    return Err(error);
                }
            };
            if !piece.is_empty() {
                text.push_str(&piece);
                if let Err(error) = sink(&piece) {
                    let original = ServiceError::Sink(error);
                    let (error, report) = cleanup_pool_after_generate_error(
                        &mut self.cuda_paged_kv_operational,
                        session,
                        attachment,
                        "generate.stream_sink",
                        original,
                    );
                    if let Some(report) = report {
                        self.last_cuda_paged_kv_cleanup = Some(report);
                    }
                    let provider_safety = session.provider_safety_observation();
                    self.state = if provider_safety.requires_recovery()
                        || provider_safety.requires_process_restart()
                    {
                        ServiceState::Failed
                    } else {
                        ServiceState::Ready
                    };
                    return Err(error);
                }
            }
            if token_ids.len() >= max_tokens {
                stop_reason = "max_tokens";
                break;
            }
            let next_position = prompt_len
                .checked_add(token_ids.len())
                .and_then(|length| length.checked_sub(1))
                .ok_or_else(|| ServiceError::Execution("token position overflow".to_string()))?;
            let next_position = u32::try_from(next_position)
                .map_err(|_| ServiceError::Execution("token position exceeds u32".to_string()))?;
            if cancel.load(Ordering::Relaxed) {
                stop_reason = "cancelled";
                break;
            }
            let required_tokens = next_position.saturating_add(1);
            let decode_request = GpuPagedKvAdmissionRequest::DecodeSequence {
                sequence: 0,
                continuation_tokens: 1,
                device_selector: None,
            };
            let decision = evaluate_gpu_admission_live(
                &self.cuda_paged_kv_operational,
                self.cuda_paged_kv_capability.as_ref(),
                self.cuda_paged_kv_config.as_ref(),
                session,
                attachment,
                &decode_request,
            );
            self.cuda_paged_kv_admission
                .record_decision(decision.clone());
            if !decision.accepted {
                if let Some(rejection) = decision.rejection.as_ref() {
                    self.cuda_paged_kv_operational
                        .record_operation_rejection("generate.decode_sequence", &rejection.message);
                }
                let original = ServiceError::AdmissionRejected(decision);
                let (error, report) = cleanup_pool_after_generate_error(
                    &mut self.cuda_paged_kv_operational,
                    session,
                    attachment,
                    "generate.decode_sequence",
                    original,
                );
                if let Some(report) = report {
                    self.last_cuda_paged_kv_cleanup = Some(report);
                }
                let provider_safety = session.provider_safety_observation();
                self.state = if provider_safety.requires_recovery()
                    || provider_safety.requires_process_restart()
                {
                    ServiceState::Failed
                } else {
                    ServiceState::Ready
                };
                return Err(error);
            }
            if let Err(error) = attachment.manager.ensure_sequence_capacity(
                session,
                0,
                required_tokens,
                next_position,
            ) {
                let mapped = cuda_paged_kv_service_error(error);
                self.cuda_paged_kv_admission
                    .record_boundary_rejection("generate.decode_sequence", &mapped.to_string());
                let (error, report) = cleanup_pool_after_generate_error(
                    &mut self.cuda_paged_kv_operational,
                    session,
                    attachment,
                    "generate.decode_sequence",
                    mapped,
                );
                if let Some(report) = report {
                    self.last_cuda_paged_kv_cleanup = Some(report);
                }
                let provider_safety = session.provider_safety_observation();
                self.state = if provider_safety.requires_recovery()
                    || provider_safety.requires_process_restart()
                {
                    ServiceState::Failed
                } else {
                    ServiceState::Ready
                };
                return Err(error);
            }
            let decode_io_before = process_io();
            let decode_faults_before = process_faults();
            let decode_token_started = Instant::now();
            logits = match session.decode_tokens(&[next], next_position) {
                Ok(logits) => logits,
                Err(error) => {
                    let original = ServiceError::Execution(error.to_string());
                    let (error, report) = cleanup_pool_after_generate_error(
                        &mut self.cuda_paged_kv_operational,
                        session,
                        attachment,
                        "generate.decode",
                        original,
                    );
                    if let Some(report) = report {
                        self.last_cuda_paged_kv_cleanup = Some(report);
                    }
                    let safety = session.provider_safety_observation();
                    if safety.requires_recovery() {
                        self.state = ServiceState::Failed;
                        self.prefix_cache = None;
                        return Err(append_error_context(
                            error,
                            format!(
                                "provider safety requires context recovery/unload: {}",
                                safety.summary()
                            ),
                        ));
                    }
                    let provider_safety = session.provider_safety_observation();
                    self.state = if provider_safety.requires_recovery()
                        || provider_safety.requires_process_restart()
                    {
                        ServiceState::Failed
                    } else {
                        ServiceState::Ready
                    };
                    return Err(error);
                }
            };
            session.synchronize();
            if let Err(error) = attachment.manager.note_committed_tokens(0, required_tokens) {
                let mapped = cuda_paged_kv_service_error(error);
                let (error, report) = cleanup_pool_after_generate_error(
                    &mut self.cuda_paged_kv_operational,
                    session,
                    attachment,
                    "generate.decode_bookkeeping",
                    mapped,
                );
                if let Some(report) = report {
                    self.last_cuda_paged_kv_cleanup = Some(report);
                }
                let provider_safety = session.provider_safety_observation();
                self.state = if provider_safety.requires_recovery()
                    || provider_safety.requires_process_restart()
                {
                    ServiceState::Failed
                } else {
                    ServiceState::Ready
                };
                return Err(error);
            }
            token_io.push(token_io_sample(
                TokenPhase::Decode,
                token_ids.len() as u32,
                decode_token_started.elapsed(),
                decode_io_before,
                process_io(),
                decode_faults_before,
                process_faults(),
            ));
        }
        if attachment.manager.max_free_blocks() == 0 {
            // M1 default: physically release everything and record a complete
            // cleanup report.
            let cleanup = match attachment.manager.cleanup(session) {
                Ok(report) if report.complete => report,
                Ok(report) => {
                    let original = format!(
                        "CUDA paged-KV cleanup incomplete after generation: blocks_remaining={} sequences_remaining={} budget_used={} errors={:?}",
                        report.blocks_remaining,
                        report.sequences_remaining,
                        report.budget_after.used_bytes,
                        report.errors
                    );
                    let error = escalate_operation_failure(
                        &mut self.cuda_paged_kv_operational,
                        "generate.cleanup",
                        original.clone(),
                        "generate_cleanup_incomplete",
                        format!("normal generation cleanup incomplete: {original}"),
                    );
                    self.last_cuda_paged_kv_cleanup = Some(report);
                    let provider_safety = session.provider_safety_observation();
                    self.state = if provider_safety.requires_recovery()
                        || provider_safety.requires_process_restart()
                    {
                        ServiceState::Failed
                    } else {
                        ServiceState::Ready
                    };
                    return Err(error);
                }
                Err(error) => {
                    let original = error.to_string();
                    let error = escalate_operation_failure(
                        &mut self.cuda_paged_kv_operational,
                        "generate.cleanup",
                        original.clone(),
                        "generate_cleanup_failed",
                        format!("normal generation cleanup failed: {original}"),
                    );
                    let provider_safety = session.provider_safety_observation();
                    self.state = if provider_safety.requires_recovery()
                        || provider_safety.requires_process_restart()
                    {
                        ServiceState::Failed
                    } else {
                        ServiceState::Ready
                    };
                    return Err(error);
                }
            };
            self.last_cuda_paged_kv_cleanup = Some(cleanup);
        } else if stop_reason == "cancelled" {
            // Cancellation uses physical release rather than returning a
            // cancelled path to the reusable pool.
            if let Err(error) = attachment.manager.cancel_sequence(session, 0) {
                let original = error.to_string();
                let error = escalate_operation_failure(
                    &mut self.cuda_paged_kv_operational,
                    "generate.cancel_sequence",
                    original.clone(),
                    "sequence_cancel_failed",
                    format!("cancelled generate sequence cleanup failed: {original}"),
                );
                let provider_safety = session.provider_safety_observation();
                self.state = if provider_safety.requires_recovery()
                    || provider_safety.requires_process_restart()
                {
                    ServiceState::Failed
                } else {
                    ServiceState::Ready
                };
                return Err(error);
            }
            let _ = attachment.manager.drain_pending_releases(session);
            self.last_cuda_paged_kv_cleanup = None;
        } else {
            match attachment.manager.unbind_sequence_to_pool(session, 0) {
                Ok(report) if report.errors.is_empty() => {
                    let _ = attachment.manager.drain_pending_releases(session);
                    self.last_cuda_paged_kv_cleanup = None;
                }
                Ok(report) => {
                    let original = format!(
                        "CUDA paged-KV sequence release after generation had errors: {:?}",
                        report.errors
                    );
                    let error = escalate_operation_failure(
                        &mut self.cuda_paged_kv_operational,
                        "generate.release_sequence",
                        original.clone(),
                        "generate_release_failed",
                        format!("normal generation sequence release incomplete: {original}"),
                    );
                    let provider_safety = session.provider_safety_observation();
                    self.state = if provider_safety.requires_recovery()
                        || provider_safety.requires_process_restart()
                    {
                        ServiceState::Failed
                    } else {
                        ServiceState::Ready
                    };
                    return Err(error);
                }
                Err(error) => {
                    let original = error.to_string();
                    let error = escalate_operation_failure(
                        &mut self.cuda_paged_kv_operational,
                        "generate.release_sequence",
                        original.clone(),
                        "generate_release_failed",
                        format!("normal generation sequence release failed: {original}"),
                    );
                    let provider_safety = session.provider_safety_observation();
                    self.state = if provider_safety.requires_recovery()
                        || provider_safety.requires_process_restart()
                    {
                        ServiceState::Failed
                    } else {
                        ServiceState::Ready
                    };
                    return Err(error);
                }
            }
        }
        let trailing = match decoder.finish() {
            Ok(trailing) => trailing,
            Err(error) => {
                let original = tokenizer_contract_error(error);
                let (error, report) = cleanup_pool_after_generate_error(
                    &mut self.cuda_paged_kv_operational,
                    session,
                    attachment,
                    "generate.decode_text_finish",
                    original,
                );
                if let Some(report) = report {
                    self.last_cuda_paged_kv_cleanup = Some(report);
                }
                let provider_safety = session.provider_safety_observation();
                self.state = if provider_safety.requires_recovery()
                    || provider_safety.requires_process_restart()
                {
                    ServiceState::Failed
                } else {
                    ServiceState::Ready
                };
                return Err(error);
            }
        };
        text.push_str(&trailing);
        let total_ns = duration_ns(prompt_started.elapsed());
        let decode_ns = decode_started.map(|started| duration_ns(started.elapsed()));
        let generated = token_ids.len() as u64;
        let decode_tokens = generated.saturating_sub(1);
        let io_after = process_io();
        let (minor_faults_after, major_faults_after) = process_faults();
        let memory_split = process_memory_split();
        let counter_delta =
            |before: Option<u64>, after: Option<u64>| Some(after?.saturating_sub(before?));
        let stats = GenerationStats {
            prompt_tokens: prompt_len as u64,
            prompt_reused_tokens: 0,
            generated_tokens: generated,
            prompt_processing_ns: prompt_ns,
            time_to_first_token_ns: first_token.map(duration_ns),
            decode_ns,
            total_generation_ns: total_ns,
            prompt_tokens_per_second: rate(prompt_len as u64, prompt_ns),
            decode_tokens_per_second: decode_ns.map(|ns| rate(decode_tokens, ns)),
            generation_tokens_per_second: rate(generated, total_ns),
            stop_reason: stop_reason.to_string(),
            sampling_seed: controls.seed,
            rss_before_bytes: rss_before,
            rss_after_bytes: process_rss(),
            storage_read_bytes: counter_delta(
                io_before.as_ref().map(|io| io.read_bytes),
                io_after.as_ref().map(|io| io.read_bytes),
            ),
            rchar_bytes: counter_delta(
                io_before.as_ref().map(|io| io.rchar_bytes),
                io_after.as_ref().map(|io| io.rchar_bytes),
            ),
            read_syscalls: counter_delta(
                io_before.as_ref().map(|io| io.read_syscalls),
                io_after.as_ref().map(|io| io.read_syscalls),
            ),
            major_faults: counter_delta(major_faults_before, major_faults_after),
            minor_faults: counter_delta(minor_faults_before, minor_faults_after),
            pss_bytes: memory_split.map(|split| split.pss_bytes),
            pss_file_bytes: memory_split.and_then(|split| split.pss_file_bytes),
            pss_anon_bytes: memory_split.and_then(|split| split.pss_anon_bytes),
            anonymous_bytes: memory_split.map(|split| split.anonymous_bytes),
            swap_bytes: memory_split.map(|split| split.swap_bytes),
            token_io,
        };
        let report = GenerationReport {
            text,
            token_ids,
            stats,
            effective_context_tokens: session.context_length(),
            effective_batch_tokens: session.effective_batch_tokens(),
            effective_ubatch_tokens: session.effective_ubatch_tokens(),
            effective_threads: session.effective_threads(),
            effective_sequence_max: session.effective_sequence_max(),
            speculative: None,
            n3_experiment_authorization: self.n3_experiment_authorization.clone(),
        };
        // `session` and `attachment` borrows end here before mutating other
        // service fields.
        drop(decoder);
        self.prefix_cache = None;
        let provider_safety = session.provider_safety_observation();
        self.state = if provider_safety.requires_recovery()
            || provider_safety.requires_process_restart()
        {
            ServiceState::Failed
        } else {
            ServiceState::Ready
        };
        if stop_reason == "cancelled" {
            return Err(ServiceError::Cancelled);
        }
        Ok(report)
    }

    /// Greedy speculative generation using the loaded target and draft.
    pub fn generate_speculative<F>(
        &mut self,
        options: &GenerationOptions,
        cancel: &AtomicBool,
        sink: F,
    ) -> Result<GenerationReport, ServiceError>
    where
        F: FnMut(&str) -> Result<(), String>,
    {
        let pending_overlap = self.pending_pipeline.is_some();
        self.hybrid_pipeline
            .record_request_begin("speculative", pending_overlap);
        let result = self.generate_speculative_inner(options, cancel, sink);
        self.record_legacy_pipeline_result("speculative", &result);
        result
    }

    fn generate_speculative_inner<F>(
        &mut self,
        options: &GenerationOptions,
        cancel: &AtomicBool,
        mut sink: F,
    ) -> Result<GenerationReport, ServiceError>
    where
        F: FnMut(&str) -> Result<(), String>,
    {
        self.ensure_generic_kv_mutations_allowed("speculative generation")?;
        if self.state != ServiceState::Ready {
            return Err(ServiceError::InvalidState {
                expected: "ready".to_string(),
                actual: self.state,
            });
        }
        if options.temperature > 0.0 || options.top_k.is_some() || options.top_p.is_some() {
            return Err(ServiceError::Configuration(
                "speculative decoding is greedy-only: temperature must be 0 and top-k/top-p unset"
                    .to_string(),
            ));
        }
        if options.prompt.is_empty() {
            return Err(ServiceError::Configuration("prompt is empty".to_string()));
        }
        if self.draft_session.is_none() {
            return Err(ServiceError::Configuration(
                "no speculative draft session is loaded".to_string(),
            ));
        }
        self.ensure_inference_execution_supported()?;
        let prompt_tokens = self.encode_prompt_text(&options.prompt)?;
        if prompt_tokens.is_empty() {
            return Err(ServiceError::Tokenizer(
                "prompt tokenization produced no tokens".to_string(),
            ));
        }
        let native_model = self
            .model
            .as_ref()
            .ok_or_else(|| ServiceError::InvalidState {
                expected: "model loaded".to_string(),
                actual: self.state,
            })?;
        let eos = self.eos_token_id();
        let mut decoder =
            ProviderStreamingDecoder::new(native_model).map_err(tokenizer_contract_error)?;
        if prompt_tokens.len() >= self.plan.effective.context_tokens as usize {
            return Err(ServiceError::Configuration(format!(
                "prompt has {} tokens but context length is {}",
                prompt_tokens.len(),
                self.plan.effective.context_tokens
            )));
        }
        let reused = self.reusable_prefix(&prompt_tokens);
        // Any cached prefix is invalidated by speculative execution until a
        // successful generation publishes a fresh one below.
        self.prefix_cache = None;
        let draft_tokens = self.draft_tokens.max(1);
        let effective = self.session.as_ref().map(|session| {
            (
                session.context_length(),
                session.effective_batch_tokens(),
                session.effective_ubatch_tokens(),
                session.effective_threads(),
                session.effective_sequence_max(),
            )
        });
        let target = self
            .session
            .as_mut()
            .ok_or_else(|| ServiceError::InvalidState {
                expected: "session ready".to_string(),
                actual: self.state,
            })?;
        let draft = self
            .draft_session
            .as_mut()
            .ok_or_else(|| ServiceError::InvalidState {
                expected: "draft session ready".to_string(),
                actual: self.state,
            })?;
        if reused == 0 {
            for session in [&mut *target, &mut *draft] {
                if let Err(error) = session.try_clear_kv() {
                    self.prefix_cache = None;
                    self.state = ServiceState::Failed;
                    return Err(ServiceError::Execution(format!(
                        "speculative KV reset failed: {error}"
                    )));
                }
            }
        } else {
            for session in [&mut *target, &mut *draft] {
                if let Err(error) = session.remove_kv_range(0, reused as u32, None) {
                    self.prefix_cache = None;
                    return Err(ServiceError::Execution(format!(
                        "speculative prefix reuse could not trim KV: {error}"
                    )));
                }
            }
        }
        self.state = ServiceState::Generating;
        let rss_before = process_rss();
        let io_before = process_io();
        let (minor_before, major_before) = process_faults();
        let started = Instant::now();
        let mut text = String::new();
        let mut sink_error: Option<String> = None;
        let mut decode_error: Option<String> = None;
        let mut cancelled = false;
        let result = crate::speculative::generate_speculative(
            target,
            draft,
            &prompt_tokens,
            crate::SpeculativeConfig {
                max_draft_tokens: draft_tokens,
                max_tokens: options.max_tokens,
                adaptive: self.adaptive_speculation,
                min_draft_tokens: self.min_draft_tokens.min(draft_tokens),
                storage_bound: self.storage_bound,
                prefix_reused_tokens: reused as u32,
            },
            eos,
            |token| {
                if cancel.load(Ordering::Relaxed) {
                    cancelled = true;
                    return Err(crate::ForgeCoreAdapterError::Decode(
                        "cancelled".to_string(),
                    ));
                }
                let piece = match decoder.push(token) {
                    Ok(piece) => piece,
                    Err(error) => {
                        let mapped = tokenizer_contract_error(error);
                        decode_error = Some(mapped.to_string());
                        return Err(crate::ForgeCoreAdapterError::Decode(mapped.to_string()));
                    }
                };
                if !piece.is_empty() {
                    text.push_str(&piece);
                    if let Err(error) = sink(&piece) {
                        sink_error = Some(error.clone());
                        return Err(crate::ForgeCoreAdapterError::Decode(error));
                    }
                }
                Ok(())
            },
        );
        let trailing_result = decoder.finish();
        if let Ok(trailing) = &trailing_result {
            if !trailing.is_empty() {
                text.push_str(trailing);
                let _ = sink(trailing);
            }
        }
        let total_ns = started.elapsed().as_nanos() as u64;
        let target_safety = target.provider_safety_observation();
        let draft_safety = draft.provider_safety_observation();
        let provider_requires_recovery =
            target_safety.requires_recovery() || draft_safety.requires_recovery();
        let provider_safety_summary = target_safety.summary();
        self.state = if provider_requires_recovery {
            ServiceState::Failed
        } else {
            ServiceState::Ready
        };
        let output = match result {
            Ok(output) => output,
            Err(error) => {
                if cancelled {
                    return Err(ServiceError::Cancelled);
                }
                if let Some(error) = decode_error {
                    return Err(ServiceError::Tokenizer(error));
                }
                if let Some(error) = sink_error {
                    return Err(ServiceError::Sink(error));
                }
                if provider_requires_recovery {
                    self.prefix_cache = None;
                    return Err(ServiceError::Execution(format!(
                        "{error}; provider safety requires context recovery/unload: {provider_safety_summary}"
                    )));
                }
                return Err(ServiceError::Execution(error.to_string()));
            }
        };
        trailing_result.map_err(tokenizer_contract_error)?;
        let io_after = process_io();
        let (minor_after, major_after) = process_faults();
        let memory_split = process_memory_split();
        let delta = |before: Option<u64>, after: Option<u64>| Some(after?.saturating_sub(before?));
        let spec_stats = &output.stats;
        let prompt_ns = spec_stats.prompt_ns;
        let first_token_ns = spec_stats.first_token_ns;
        let decode_ns = first_token_ns.map(|first| total_ns.saturating_sub(first));
        let generated = output.token_ids.len() as u64;
        let generation = GenerationStats {
            prompt_tokens: prompt_tokens.len() as u64,
            prompt_reused_tokens: spec_stats.prompt_reused_tokens,
            generated_tokens: generated,
            prompt_processing_ns: prompt_ns,
            time_to_first_token_ns: first_token_ns,
            decode_ns,
            total_generation_ns: total_ns,
            prompt_tokens_per_second: rate(
                prompt_tokens
                    .len()
                    .saturating_sub(spec_stats.prompt_reused_tokens as usize)
                    as u64,
                prompt_ns,
            ),
            decode_tokens_per_second: decode_ns.map(|ns| rate(generated.saturating_sub(1), ns)),
            generation_tokens_per_second: rate(generated, total_ns),
            stop_reason: spec_stats.stop_reason.clone(),
            sampling_seed: None,
            rss_before_bytes: rss_before,
            rss_after_bytes: process_rss(),
            storage_read_bytes: delta(
                io_before.as_ref().map(|io| io.read_bytes),
                io_after.as_ref().map(|io| io.read_bytes),
            ),
            rchar_bytes: delta(
                io_before.as_ref().map(|io| io.rchar_bytes),
                io_after.as_ref().map(|io| io.rchar_bytes),
            ),
            read_syscalls: delta(
                io_before.as_ref().map(|io| io.read_syscalls),
                io_after.as_ref().map(|io| io.read_syscalls),
            ),
            major_faults: delta(major_before, major_after),
            minor_faults: delta(minor_before, minor_after),
            pss_bytes: memory_split.map(|split| split.pss_bytes),
            pss_file_bytes: memory_split.and_then(|split| split.pss_file_bytes),
            pss_anon_bytes: memory_split.and_then(|split| split.pss_anon_bytes),
            anonymous_bytes: memory_split.map(|split| split.anonymous_bytes),
            swap_bytes: memory_split.map(|split| split.swap_bytes),
            token_io: Vec::new(),
        };
        let report = GenerationReport {
            text,
            token_ids: output.token_ids,
            stats: generation,
            effective_context_tokens: effective
                .map(|value| value.0)
                .unwrap_or(self.plan.effective.context_tokens),
            effective_batch_tokens: effective
                .map(|value| value.1)
                .unwrap_or(self.plan.effective.batch_tokens),
            effective_ubatch_tokens: effective
                .map(|value| value.2)
                .unwrap_or(self.plan.effective.ubatch_tokens),
            effective_threads: effective
                .map(|value| value.3)
                .unwrap_or(self.plan.effective.threads),
            effective_sequence_max: effective
                .map(|value| value.4)
                .unwrap_or(self.plan.effective.sequence_max),
            speculative: Some(output.stats),
            n3_experiment_authorization: self.n3_experiment_authorization.clone(),
        };
        if self.prefix_reuse {
            self.prefix_cache = Some(PrefixCache {
                key: self.prefix_key(),
                tokens: prompt_tokens.clone(),
            });
        }
        Ok(report)
    }

    fn force_finalize_cuda_paged_kv_unload(&mut self) {
        if let Some(mut attachment) = self.cuda_paged_kv.take() {
            // Cleanup failed before taking the runtime. Drop the context first
            // so native context destruction occurs, then finalize RAMforge owner
            // records and shut down the runtime. This fallback is explicitly not
            // reported as verified native paged-KV cleanup.
            self.session = None;
            attachment.manager.finalize_after_context_drop();
            let pre_stats = attachment.runtime.stats().ok();
            match attachment.runtime.shutdown() {
                Ok(()) => {
                    let stats_note = pre_stats
                        .map(|stats| {
                            format!(
                                "stats_before_shutdown(owned={},registered={},device={},leases={},bindings={},inflight={})",
                                stats.current_owned_bytes,
                                stats.current_registered_bytes,
                                stats.current_device_bytes,
                                stats.active_leases,
                                stats.active_bindings,
                                stats.inflight_operations
                            )
                        })
                        .unwrap_or_else(|| "stats_before_shutdown=unavailable".to_string());
                    let detail = format!(
                        "forced unload after cleanup failure: context dropped, RAMforge owner records finalized without native paged observations; {stats_note}; R12 runtime shutdown succeeded; native cleanup before context drop was not verified"
                    );
                    let _ = self
                        .cuda_paged_kv_operational
                        .force_shutdown_after_context_drop(true, detail);
                }
                Err(error) => {
                    let detail = format!(
                        "forced unload after cleanup failure: context dropped and owner records finalized, but R12 runtime shutdown failed: {error}"
                    );
                    self.errors.push(detail.clone());
                    let _ = self
                        .cuda_paged_kv_operational
                        .force_shutdown_after_context_drop(false, detail);
                }
            }
        }
    }

    fn unload_mapping_paths(&self) -> Vec<PathBuf> {
        let mut paths: Vec<PathBuf> = self
            .model
            .as_ref()
            .and_then(|model| model.tensor_mappings().ok())
            .map(|mappings| {
                mappings
                    .into_iter()
                    .filter_map(|mapping| mapping.file_path.map(PathBuf::from))
                    .collect()
            })
            .unwrap_or_default();
        if paths.is_empty() {
            paths.push(PathBuf::from(&self.plan.model_path));
        }
        paths.sort();
        paths.dedup();
        paths
    }

    /// Drop the context and model, returning an observation of the unload
    /// boundary that separates service ownership clearing and mapping removal
    /// from process-level allocator/heap retention.
    pub fn unload_with_report(&mut self) -> ServiceUnloadReport {
        self.hybrid_pipeline.record_unload_begin();
        let previous_state = self.state;
        let errors_before = self.errors.len();
        let provider_safety_before_unload = Some(self.provider_safety_observation());
        let mut gpu_residency_before_unload = self.current_gpu_execution_residency();
        let context_lifetime = self
            .session
            .as_ref()
            .and_then(|session| session.lifetime_state().ok())
            .map(|state| ServiceContextLifetime {
                context_id: state.context_id,
                execution_generation: state.execution_generation,
                inflight: state.inflight,
                synchronized: state.synchronized,
            });
        let model_lifetime = self
            .model
            .as_ref()
            .and_then(|model| model.lifetime_state().ok())
            .or_else(|| {
                self.session
                    .as_ref()
                    .and_then(|session| session.model_lifetime_state().ok())
            })
            .map(|state| ServiceModelLifetime {
                instance_id: state.instance_id,
                active_contexts: state.active_contexts,
                inflight_contexts: state.inflight_contexts,
                quiescent: state.quiescent,
            });
        let mapping_paths = self.unload_mapping_paths();
        let mapping_before = if mapping_paths.is_empty() {
            None
        } else {
            crate::page_residency::model_mapping_residency_paths(
                mapping_paths.iter().map(PathBuf::as_path),
            )
        };
        let process_before = process_memory_split();
        let rss_before = process_before
            .as_ref()
            .map(|split| split.rss_bytes)
            .or_else(process_rss);
        let pss_before = process_before.as_ref().map(|split| split.pss_bytes);
        let anonymous_before = process_before.as_ref().map(|split| split.anonymous_bytes);

        self.prefix_cache = None;
        let _ = self.abort_staged_pipeline();
        if let Err(error) = self.cleanup_cuda_paged_kv_attachment() {
            self.errors.push(error.to_string());
        }
        self.force_finalize_cuda_paged_kv_unload();
        self.pinned_pool.clear();
        self.session = None;
        self.draft_session = None;
        self.model = None;
        self.draft_model = None;
        self.tokenizer = None;
        self.provider_tokenizer_info = None;
        self.n3_experiment_authorization = None;
        self.staging_status.clear();
        self.staging_plan = None;
        self.bounded_cpu_admission = None;
        self.bounded_cpu_residency = None;
        self.bounded_cpu_requirements = None;
        self.bounded_cpu_model_profile = None;
        let mut cuda_dynamic_expert_residual_state = None;
        if let Some(bridge) = self.cuda_dynamic_expert_boundary.take() {
            let stats = bridge.stats();
            if let Some(report) = gpu_residency_before_unload.as_mut() {
                report.dynamic_expert_stats = serde_json::to_value(&stats).ok();
            }
            let residual = CudaDynamicExpertResidualState::from_stats(&stats);
            if !residual.is_clean() {
                self.errors.push(format!(
                    "GPU dynamic expert bridge retained residual state after unload: {}",
                    residual.summary()
                ));
            }
            let close_deadline = Instant::now() + Duration::from_secs(2);
            let close_result = loop {
                match bridge.try_shutdown() {
                    Ok(report) => break Ok(report),
                    Err(CudaDynamicExpertError::Busy(_)) if Instant::now() < close_deadline => {
                        std::thread::sleep(Duration::from_millis(2));
                    }
                    Err(error) => break Err(error),
                }
            };
            if let Err(error) = close_result {
                self.errors.push(format!(
                    "close GPU dynamic expert bridge during unload: {error}"
                ));
            }
            let after_close = CudaDynamicExpertResidualState::from_stats(&bridge.stats());
            if !after_close.is_clean() {
                self.errors.push(format!(
                    "GPU dynamic expert bridge retained residual state after close: {}",
                    after_close.summary()
                ));
            }
            cuda_dynamic_expert_residual_state = Some(after_close);
        }
        self.gpu_execution_admission = None;
        self.gpu_execution_residency = None;
        self.adaptive_context_tokens = None;
        self.adaptive_loaded_decision = None;
        self.adaptive_initial_decision = None;
        self.adaptive_device_memory = None;
        self.adaptive_host_available = None;
        self.state = ServiceState::Terminated;

        let mapping_after = if mapping_paths.is_empty() {
            None
        } else {
            crate::page_residency::model_mapping_residency_paths(
                mapping_paths.iter().map(PathBuf::as_path),
            )
        };
        let process_after = process_memory_split();
        let rss_after = process_after
            .as_ref()
            .map(|split| split.rss_bytes)
            .or_else(process_rss);
        let pss_after = process_after.as_ref().map(|split| split.pss_bytes);
        let anonymous_after = process_after.as_ref().map(|split| split.anonymous_bytes);
        let errors = self.errors[errors_before..].to_vec();
        let residual_clean = cuda_dynamic_expert_residual_state
            .as_ref()
            .map(CudaDynamicExpertResidualState::is_clean);
        let cleanup_ok = errors.is_empty() && residual_clean != Some(false);
        self.hybrid_pipeline
            .record_unload_result(cleanup_ok, residual_clean, &errors);
        let pipeline_snapshot = self.hybrid_pipeline.snapshot();
        let report = ServiceUnloadReport {
            schema_version: 1,
            previous_state,
            model_instance_id: model_lifetime.as_ref().map(|state| state.instance_id),
            context_id: context_lifetime.as_ref().map(|state| state.context_id),
            model_lifetime,
            context_lifetime,
            mapping_paths: mapping_paths
                .iter()
                .map(|path| path.to_string_lossy().to_string())
                .collect(),
            mapping_before,
            mapping_after,
            process_rss_before_bytes: rss_before,
            process_rss_after_bytes: rss_after,
            process_pss_before_bytes: pss_before,
            process_pss_after_bytes: pss_after,
            process_anonymous_before_bytes: anonymous_before,
            process_anonymous_after_bytes: anonymous_after,
            model_present_after: self.model.is_some(),
            session_present_after: self.session.is_some(),
            tokenizer_present_after: self.tokenizer.is_some()
                || self.provider_tokenizer_info.is_some(),
            state_after: self.state,
            errors,
            notes: vec![
                "service ownership clearing and mapping removal are native lifecycle facts; process RSS/PSS include allocator, heap and process metadata retention until process exit".to_string(),
                "no RSS baseline forcing or allocator trimming is performed".to_string(),
            ],
            gpu_execution_residency_before_unload: gpu_residency_before_unload,
            provider_safety_before_unload,
            provider_safety_after_unload: Some(self.provider_safety_observation()),
            cuda_dynamic_expert_residual_state,
            hybrid_pipeline: Some(pipeline_snapshot),
        };
        self.last_unload_report = Some(report.clone());
        report
    }

    /// Drop the context and model; the service can be loaded again.
    pub fn unload(&mut self) {
        let _ = self.unload_with_report();
    }
}

impl Drop for InferenceService {
    fn drop(&mut self) {
        // Never drop a live context while a pipeline transfer or pending slot
        // may still reference device memory.
        let _ = self.abort_staged_pipeline();
        if self.cuda_paged_kv.is_some() && self.cleanup_cuda_paged_kv_attachment().is_err() {
            self.force_finalize_cuda_paged_kv_unload();
        }
        // Drop native session/model ownership before closing the bridge so the
        // provider demand handler is detached before resource teardown.
        self.session = None;
        self.draft_session = None;
        if let Some(bridge) = self.cuda_dynamic_expert_boundary.take() {
            let _ = bridge.close();
        }
    }
}

fn append_error_context(primary: ServiceError, context: String) -> ServiceError {
    match primary {
        ServiceError::Configuration(message) => {
            ServiceError::Configuration(format!("{message}; {context}"))
        }
        ServiceError::Execution(message) => {
            ServiceError::Execution(format!("{message}; {context}"))
        }
        other => ServiceError::Execution(format!("{other}; {context}")),
    }
}

fn discard_pending_after_failure(
    session: &crate::ForgeCoreSession,
    primary: ServiceError,
) -> ServiceError {
    match session.discard_pending_cuda() {
        Ok(()) => primary,
        Err(error) => append_error_context(
            primary,
            format!("failed to discard pending staged layers: {error}"),
        ),
    }
}

fn fail_pipeline_commit(
    pool: &mut PinnedPool,
    session: &crate::ForgeCoreSession,
    pending: &mut PendingPipeline,
    async_host: &mut Option<crate::staging::StagingBuffer>,
    primary: ServiceError,
    mark_failed: bool,
) -> (ServiceError, bool) {
    if let Some(host) = async_host.take() {
        pool.release(host);
    }
    if let Some(host) = pending.host.take() {
        pool.release(host);
    }
    if let Some(job) = pending.read_job.take() {
        // A still-owned read job can only be reached if an error occurred
        // before it was joined; finish it so the buffer returns to the pool.
        match job.finish() {
            Ok((host, _, _, _)) => pool.release(host),
            Err((error, Some(host))) => {
                pool.release(host);
                let primary = append_error_context(
                    primary,
                    format!("pending host read job failed during cleanup: {error}"),
                );
                return finish_pipeline_discard(session, primary, mark_failed);
            }
            Err((error, None)) => {
                let primary = append_error_context(
                    primary,
                    format!("pending host read job failed without a buffer: {error}"),
                );
                return finish_pipeline_discard(session, primary, true);
            }
        }
    }
    finish_pipeline_discard(session, primary, mark_failed)
}

fn finish_pipeline_discard(
    session: &crate::ForgeCoreSession,
    primary: ServiceError,
    mark_failed: bool,
) -> (ServiceError, bool) {
    match session.discard_pending_cuda() {
        Ok(()) => (primary, mark_failed),
        Err(error) => (
            append_error_context(
                primary,
                format!("failed to discard pending staged layers: {error}"),
            ),
            true,
        ),
    }
}

fn current_staged_layers(session: &crate::ForgeCoreSession) -> Result<Vec<u32>, ServiceError> {
    let count = session
        .staged_layer_count()
        .map_err(|error| ServiceError::Execution(error.to_string()))?;
    let mut layers = Vec::with_capacity(count as usize);
    for index in 0..count {
        layers.push(
            session
                .staged_layer_at(index)
                .map_err(|error| ServiceError::Execution(error.to_string()))?
                .layer,
        );
    }
    layers.sort_unstable();
    Ok(layers)
}

fn statuses_for_layers(
    session: &crate::ForgeCoreSession,
    layers: &[u32],
) -> Vec<StagedLayerStatus> {
    layers
        .iter()
        .filter_map(|layer| {
            session
                .staged_layer_info(*layer)
                .ok()
                .map(|info| StagedLayerStatus {
                    layer: *layer,
                    tensor_count: info.tensor_count,
                    device_bytes: info.device_bytes,
                    graph_substitutions: info.graph_substitutions,
                    promoted_from_standby: info.promoted_from_standby,
                })
        })
        .collect()
}

/// Allocate one native staged layer, copy its weights from the model and return
/// the live native metadata. On error the caller is responsible for releasing a
/// partially staged layer (native allocation is reclaimed by the context even if
/// the transfer fails).
#[allow(clippy::too_many_arguments)]
fn stage_layer_data(
    model: &ForgeCoreModel,
    session: &crate::ForgeCoreSession,
    engine: &Engine,
    pool: &mut PinnedPool,
    mappings: &HashMap<String, forge_core::TensorMappingInfo>,
    mode: HostStagingMode,
    batching: ReadBatching,
    concurrency: usize,
    max_outstanding_bytes: u64,
    layer: u32,
) -> Result<(StagedLayerStatus, HostStagingReport), ServiceError> {
    #[cfg(debug_assertions)]
    {
        if std::env::var("RAMFORGE_TEST_FAIL_STAGE_ALL").as_deref() == Ok("1") {
            return Err(ServiceError::Execution(
                "injected staging failure (all layers)".to_string(),
            ));
        }
        if std::env::var("RAMFORGE_TEST_FAIL_STAGE_LAYER")
            .ok()
            .and_then(|value| value.parse::<u32>().ok())
            == Some(layer)
        {
            return Err(ServiceError::Execution(format!(
                "injected staging failure (layer {layer})"
            )));
        }
    }
    session
        .stage_layer_cuda(layer)
        .map_err(|error| ServiceError::Execution(error.to_string()))?;
    // Any failure after the native stage call must evict the layer before
    // returning: callers treat a failed layer as unstaged and rollback must
    // never inherit a half-staged selection.
    let staged = (|| -> Result<(StagedLayerStatus, HostStagingReport), ServiceError> {
        #[cfg(debug_assertions)]
        if std::env::var("RAMFORGE_TEST_FAIL_STAGE_AFTER_NATIVE_LAYER")
            .ok()
            .and_then(|value| value.parse::<u32>().ok())
            == Some(layer)
        {
            return Err(ServiceError::Execution(format!(
                "injected post-stage failure (layer {layer})"
            )));
        }
        let count = session
            .staged_tensor_count(layer)
            .map_err(|error| ServiceError::Execution(error.to_string()))?;
        let mut tensors = Vec::with_capacity(count as usize);
        for index in 0..count {
            tensors.push(
                session
                    .staged_tensor_info(layer, index)
                    .map_err(|error| ServiceError::Execution(error.to_string()))?,
            );
        }
        let total: u64 = tensors.iter().map(|tensor| tensor.bytes).sum();
        let prepare_started = Instant::now();
        let (host, pinned_reused) = pool.acquire(engine, total)?;
        let (offsets, mut report) = match crate::host_staging::read_tensors_into_host(
            model,
            &tensors,
            &host,
            mode,
            batching,
            mappings,
            concurrency,
            max_outstanding_bytes,
        ) {
            Ok(result) => result,
            Err(error) => {
                pool.release(host);
                return Err(error);
            }
        };
        report.prepare_ns = duration_ns(prepare_started.elapsed());
        report.pinned_reused = pinned_reused;
        let device_ptrs: Vec<u64> = tensors.iter().map(|tensor| tensor.device_ptr).collect();
        let sizes: Vec<u64> = tensors.iter().map(|tensor| tensor.bytes).collect();
        if let Err(error) =
            engine.submit_batch_to_device_ptrs(&host, &offsets, &device_ptrs, &sizes)
        {
            pool.release(host);
            return Err(ServiceError::Execution(format!(
                "layer {layer} H2D submission failed: {error}"
            )));
        }
        if let Err(error) = engine.wait() {
            pool.release(host);
            return Err(ServiceError::Execution(format!(
                "layer {layer} H2D wait failed: {error}"
            )));
        }
        pool.release(host);
        let info = session
            .staged_layer_info(layer)
            .map_err(|error| ServiceError::Execution(error.to_string()))?;
        Ok((
            StagedLayerStatus {
                layer,
                tensor_count: info.tensor_count,
                device_bytes: info.device_bytes,
                graph_substitutions: info.graph_substitutions,
                promoted_from_standby: info.promoted_from_standby,
            },
            report,
        ))
    })();
    match staged {
        Ok(value) => Ok(value),
        Err(error) => match session.evict_layer_cuda(layer) {
            Ok(()) => Err(error),
            Err(evict_error) => Err(append_error_context(
                error,
                format!("failed to evict partially staged layer {layer}: {evict_error}"),
            )),
        },
    }
}

pub(crate) fn duration_ns(duration: Duration) -> u64 {
    u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX)
}

fn token_io_sample(
    phase: TokenPhase,
    token_index: u32,
    elapsed: Duration,
    io_before: Option<ProcessIo>,
    io_after: Option<ProcessIo>,
    faults_before: (Option<u64>, Option<u64>),
    faults_after: (Option<u64>, Option<u64>),
) -> TokenIo {
    let delta = |before: Option<u64>, after: Option<u64>| Some(after?.saturating_sub(before?));
    TokenIo {
        phase,
        token_index,
        elapsed_ns: duration_ns(elapsed),
        storage_read_bytes: delta(
            io_before.as_ref().map(|io| io.read_bytes),
            io_after.as_ref().map(|io| io.read_bytes),
        ),
        rchar_bytes: delta(
            io_before.as_ref().map(|io| io.rchar_bytes),
            io_after.as_ref().map(|io| io.rchar_bytes),
        ),
        read_syscalls: delta(
            io_before.as_ref().map(|io| io.read_syscalls),
            io_after.as_ref().map(|io| io.read_syscalls),
        ),
        major_faults: delta(faults_before.1, faults_after.1),
        minor_faults: delta(faults_before.0, faults_after.0),
    }
}

fn rate(tokens: u64, ns: u64) -> f64 {
    if ns == 0 {
        0.0
    } else {
        tokens as f64 * 1_000_000_000.0 / ns as f64
    }
}

#[cfg(test)]
mod nemochonk_probe;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::machine_profile::{collect_machine_profile, MachineProfileConfig};
    use crate::model_requirements::RequirementBytes;
    use crate::runtime_plan::{CustomRuntimeRequest, RuntimeProfileKind};

    #[test]
    fn adaptive_gpu_context_rounds_to_native_steps_and_respects_configured_maximum() {
        assert_eq!(adaptive_context_tokens_for_request(8192, 0), 256);
        assert_eq!(adaptive_context_tokens_for_request(8192, 1), 256);
        assert_eq!(adaptive_context_tokens_for_request(8192, 144), 256);
        assert_eq!(adaptive_context_tokens_for_request(8192, 256), 256);
        assert_eq!(adaptive_context_tokens_for_request(8192, 257), 512);
        assert_eq!(adaptive_context_tokens_for_request(8192, 690), 768);
        assert_eq!(adaptive_context_tokens_for_request(8192, 8192), 8192);
        assert_eq!(adaptive_context_tokens_for_request(8192, 100_000), 8192);
        assert_eq!(adaptive_context_tokens_for_request(1024, 1024), 1024);
        assert_eq!(adaptive_context_tokens_for_request(256, 100), 256);
        assert_eq!(adaptive_context_tokens_for_request(128, 50), 128);
    }

    #[test]
    fn adaptive_gpu_context_is_opt_in_reports_active_size_and_clears_on_unload() {
        let mut configured = plan();
        configured.effective.context_tokens = 8192;
        let service = InferenceService::new(configured.clone()).expect("service");
        assert!(!service.adaptive_gpu_context_enabled);
        assert!(!service
            .capabilities()
            .notes
            .iter()
            .any(|note| note.contains("request-bounded native context sizing")));

        let mut adaptive = InferenceService::new(configured)
            .expect("service")
            .with_adaptive_gpu_context();
        assert!(adaptive.adaptive_gpu_context_enabled);
        // Without an admitted adaptive load decision no growth is attempted
        // and the normally configured plan remains untouched.
        adaptive
            .ensure_adaptive_gpu_context_capacity(700)
            .expect("disabled growth is a no-op");
        assert_eq!(adaptive.adaptive_context_tokens, None);

        // Once a session is active at a bounded size, capabilities report the
        // configured maximum separately from the active effective context.
        adaptive.adaptive_context_tokens = Some(256);
        assert!(adaptive
            .capabilities()
            .notes
            .iter()
            .any(|note| note.contains("request-bounded native context sizing")));
        assert_eq!(adaptive.capabilities().max_context_tokens, Some(8192));

        let report = adaptive.unload_with_report();
        assert_eq!(report.state_after, ServiceState::Terminated);
        assert_eq!(adaptive.adaptive_context_tokens, None);
        assert_eq!(adaptive.adaptive_loaded_decision, None);
        assert_eq!(adaptive.adaptive_initial_decision, None);
        assert!(adaptive.adaptive_device_memory.is_none());
        assert_eq!(adaptive.adaptive_host_available, None);
        assert!(!adaptive
            .capabilities()
            .notes
            .iter()
            .any(|note| note.contains("request-bounded native context sizing")));
    }

    fn llama_architecture() -> crate::model_architecture::ModelArchitecture {
        crate::model_architecture::ModelArchitecture {
            kind: crate::model_architecture::ArchitectureKind::Dense,
            architecture: Some("llama".to_string()),
            layer_count: Some(1),
            nextn_predict_layers: None,
            head_count: Some(4),
            head_count_kv: Some(4),
            head_count_kv_per_layer: None,
            head_count_per_layer: None,
            key_length: Some(16),
            value_length: Some(16),
            sliding_window: None,
            non_kv_state: Vec::new(),
            embedding_length: Some(64),
            context_max: Some(128),
            expert_count: None,
            expert_used_count: None,
            routed_expert_fraction_bps: None,
            provenance: "test".to_string(),
            notes: Vec::new(),
            limitations: Vec::new(),
        }
    }

    fn nemochonk_architecture() -> crate::model_architecture::ModelArchitecture {
        crate::model_architecture::ModelArchitecture {
            kind: crate::model_architecture::ArchitectureKind::MixtureOfExperts,
            architecture: Some("nemochonk".to_string()),
            layer_count: Some(40),
            nextn_predict_layers: None,
            head_count: Some(16),
            head_count_kv: None,
            head_count_kv_per_layer: Some(
                (0..40)
                    .map(|layer| {
                        if matches!(layer, 3 | 7 | 12 | 17 | 22 | 27 | 32 | 36) {
                            1
                        } else {
                            0
                        }
                    })
                    .collect(),
            ),
            head_count_per_layer: None,
            key_length: Some(256),
            value_length: Some(256),
            sliding_window: None,
            non_kv_state: vec![
                crate::model_architecture::NonKvStateMetadata {
                    kind: "ssm".to_string(),
                    parameters: [
                        ("conv_kernel", 4u64),
                        ("group_count", 24),
                        ("inner_size", 1536),
                        ("state_size", 128),
                        ("time_step_rank", 24),
                    ]
                    .into_iter()
                    .map(|(key, value)| (key.to_string(), value))
                    .collect(),
                },
                crate::model_architecture::NonKvStateMetadata {
                    kind: "indexer".to_string(),
                    parameters: [("head_count", 4u64), ("key_length", 128), ("top_k", 2048)]
                        .into_iter()
                        .map(|(key, value)| (key.to_string(), value))
                        .collect(),
                },
            ],
            embedding_length: Some(3072),
            context_max: Some(1_048_576),
            expert_count: Some(512),
            expert_used_count: Some(10),
            routed_expert_fraction_bps: Some(195),
            provenance: "test".to_string(),
            notes: Vec::new(),
            limitations: Vec::new(),
        }
    }

    fn plan() -> RuntimePlan {
        let machine = collect_machine_profile(&MachineProfileConfig::default());
        let requirements = crate::model_requirements::ModelRequirements {
            schema_version: crate::model_requirements::MODEL_REQUIREMENTS_SCHEMA_VERSION,
            model_fingerprint: Some("fnv:test".to_string()),
            model_name: Some("test".to_string()),
            architecture: Some("llama".to_string()),
            architecture_info: Some(llama_architecture()),
            quantization: Some("q4".to_string()),
            tensor_count: 1,
            file_bytes: RequirementBytes::exact(100, "test"),
            tensor_payload_bytes: RequirementBytes::exact(100, "test"),
            fully_resident_weight_bytes: RequirementBytes::exact(100, "test"),
            kv_cache_bytes: RequirementBytes::estimated(10, "test"),
            state_breakdown: None,
            context_tokens: 128,
            batch_tokens: 1,
            model_max_context_tokens: Some(128),
            resident_weights_plus_kv_bytes: RequirementBytes::estimated(110, "test"),
            mapped_weights_plus_kv_bytes: RequirementBytes::estimated(10, "test"),
            unknown_requirements: Vec::new(),
            assumptions: Vec::new(),
        };
        RuntimePlan::resolve(
            &machine,
            &requirements,
            "/definitely/not/a/model.gguf",
            RuntimeProfileKind::Balanced,
            &CustomRuntimeRequest::default(),
        )
        .unwrap()
    }

    #[test]
    fn hybrid_pipeline_report_is_explicit_for_unloaded_and_unmanaged_service() {
        let service = InferenceService::new(plan()).expect("service");
        let pipeline = service.status().hybrid_pipeline;
        assert_eq!(
            pipeline.backend,
            crate::hybrid_pipeline::PipelineResidencyBackend::Unmanaged
        );
        assert_eq!(
            pipeline.stage,
            crate::hybrid_pipeline::HybridPipelineStage::Unloaded
        );
        assert!(!pipeline.cache.telemetry_available);
        assert!(pipeline.cache.unavailable_reason.is_some());
        assert!(!pipeline.transfers.provider_async_available);
        assert_eq!(pipeline.cache.active_windows, None);
        assert_eq!(pipeline.cache.observed_capacity_utilization_bps, None);
        assert_eq!(pipeline.cache.observed_unique_demand_experts, None);
        assert_eq!(pipeline.cache.observed_unique_demand_bytes, None);
        assert_eq!(pipeline.cache.observed_peak_resident_bytes, None);
        assert_eq!(pipeline.cache.observed_working_set_capacity_bps, None);
        assert_eq!(
            pipeline.transfers.staged_layers.pending_transfer_progress,
            None
        );
        assert_eq!(
            pipeline
                .transfers
                .staged_layers
                .provider_transfer_overlap_supported,
            None
        );
        assert!(pipeline.provider_safety_ok);
        assert!(pipeline
            .residency
            .notes
            .iter()
            .any(|note| note.contains("unmanaged")));
        assert_eq!(pipeline.native_execution_successful_batches, 0);
        assert!(!pipeline.native_execution_observed);
        let policy_pipeline = service.execution_policy_report().hybrid_pipeline;
        assert_eq!(policy_pipeline.stage, pipeline.stage);
        assert_eq!(policy_pipeline.backend, pipeline.backend);
    }

    #[test]
    fn service_state_and_capabilities_are_explicit() {
        let service = InferenceService::new(plan()).expect("service");
        assert_eq!(service.state(), ServiceState::Empty);
        let capabilities = service.capabilities();
        assert_eq!(capabilities.api_version, INFERENCE_SERVICE_API_VERSION);
        assert!(capabilities.streaming);
        assert!(capabilities.inference_execution_supported);
        assert_eq!(
            capabilities.tokenizer_contract.as_deref(),
            Some("sentencepiece/bpe")
        );
        assert!(!capabilities.concurrent_generation);
        assert_eq!(service.status().state, ServiceState::Empty);
        let contract = service.bounded_cpu_service_contract();
        assert!(contract.architecture_registered);
        assert!(contract.metadata_validation);
        assert!(contract.inference_execution_supported);
        assert_eq!(contract.capacity_stage, "inference-execution-validated");
    }

    #[test]
    fn nemochonk_service_capabilities_keep_load_and_inference_stages_separate() {
        let mut plan = plan();
        plan.architecture = Some(nemochonk_architecture());
        let service = InferenceService::new(plan).expect("service");
        let capabilities = service.capabilities();
        assert!(!capabilities.streaming);
        assert!(!capabilities.cooperative_cancellation);
        assert!(!capabilities.inference_execution_supported);
        assert!(capabilities
            .inference_execution_reason
            .as_deref()
            .is_some_and(|reason| reason.contains("forgecore-model-load=yes")
                && reason.contains("forgecore-inference=not-yet")));
        assert_eq!(
            capabilities.tokenizer_contract.as_deref(),
            Some("provider-native tekken-num3")
        );
        let contract = service.bounded_cpu_service_contract();
        assert!(contract.architecture_registered);
        assert!(contract.metadata_validation);
        assert!(!contract.inference_execution_supported);
        assert_eq!(
            contract.capacity_stage,
            "metadata/load/context/tokenizer-validated; inference-execution-not-validated"
        );
        assert!(!contract.cooperative_cancellation_available);
        assert!(contract.explicit_token_input_available);
    }

    #[test]
    fn inference_entry_points_reject_unvalidated_nemochonk_execution() {
        let mut plan = plan();
        plan.architecture = Some(nemochonk_architecture());
        let mut service = InferenceService::new(plan).expect("service");
        service.state = ServiceState::Ready;
        let cancel = AtomicBool::new(false);
        let error = service
            .generate(
                &GenerationOptions {
                    prompt: "hi".to_string(),
                    ..GenerationOptions::default()
                },
                &cancel,
                |_| Ok(()),
            )
            .unwrap_err();
        assert!(matches!(error, ServiceError::UnsupportedExecution(_)));

        let error = service
            .generate_from_tokens(
                &TokenGenerationOptions {
                    prompt_tokens: vec![1],
                    ..TokenGenerationOptions::default()
                },
                &cancel,
                |_| Ok(()),
            )
            .unwrap_err();
        assert!(matches!(error, ServiceError::UnsupportedExecution(_)));

        let error = service.sequence_probe(&["hi"], false).unwrap_err();
        assert!(matches!(error, ServiceError::UnsupportedExecution(_)));
        let error = service
            .sequence_generation_probe(&["hi"], 1, false)
            .unwrap_err();
        assert!(matches!(error, ServiceError::UnsupportedExecution(_)));
        let error = service.contiguous_logit_probe("hi", &[1]).unwrap_err();
        assert!(matches!(error, ServiceError::UnsupportedExecution(_)));
    }

    #[test]
    fn unload_report_separates_service_state_from_process_residue() {
        let mut service = InferenceService::new(plan()).expect("service");
        let report = service.unload_with_report();
        assert_eq!(report.previous_state, ServiceState::Empty);
        assert_eq!(report.state_after, ServiceState::Terminated);
        assert!(!report.model_present_after);
        assert!(!report.session_present_after);
        assert!(!report.tokenizer_present_after);
        assert!(report.errors.is_empty());
        assert!(report.mapping_before.is_none());
        assert!(report.process_rss_before_bytes.is_some());
        assert!(report.process_rss_after_bytes.is_some());
        assert!(!report.notes.is_empty());
        assert_eq!(service.last_unload_report(), Some(&report));
    }

    #[test]
    fn prefix_cache_is_invalidated_at_session_and_model_epoch_boundaries() {
        let mut service = InferenceService::new(plan()).expect("service");
        let seed_cache = |service: &mut InferenceService| {
            service.prefix_cache = Some(PrefixCache {
                key: service.prefix_key(),
                tokens: vec![1, 2, 3],
            });
        };
        seed_cache(&mut service);
        service.unload();
        assert!(
            service.prefix_cache.is_none(),
            "unload clears cached prefix"
        );

        seed_cache(&mut service);
        service.state = ServiceState::Empty;
        let _ = service.load();
        assert!(service.prefix_cache.is_none(), "load clears cached prefix");

        seed_cache(&mut service);
        service.state = ServiceState::ModelLoaded;
        let _ = service.create_session();
        assert!(
            service.prefix_cache.is_none(),
            "create_session clears cached prefix before context replacement"
        );
    }

    #[test]
    fn text_tokenization_and_decoding_require_loaded_state() {
        let service = InferenceService::new(plan()).expect("service");
        let error = service
            .encode_prompt_text("hello")
            .expect_err("unloaded service cannot tokenize");
        assert!(matches!(error, ServiceError::InvalidState { .. }));
        let error =
            decode_token_text(None, &[1]).expect_err("unloaded decoder has no tokenizer source");
        assert!(matches!(error, ServiceError::InvalidState { .. }));
    }

    #[test]
    fn generation_requires_ready_state_and_nonempty_prompt() {
        let mut service = InferenceService::new(plan()).expect("service");
        let cancel = AtomicBool::new(false);
        let error = service
            .generate(&GenerationOptions::default(), &cancel, |_| Ok(()))
            .unwrap_err();
        assert!(matches!(error, ServiceError::InvalidState { .. }));
        let error = service
            .generate(
                &GenerationOptions {
                    prompt: "hi".to_string(),
                    ..GenerationOptions::default()
                },
                &cancel,
                |_| Ok(()),
            )
            .unwrap_err();
        assert!(matches!(error, ServiceError::InvalidState { .. }));
    }

    #[test]
    fn gpu_plan_is_rejected_without_silent_cpu_fallback() {
        let mut plan = plan();
        plan.effective.execution_mode = crate::runtime_plan::ExecutionMode::Hybrid;
        plan.effective.gpu_layers = 1;
        plan.effective.backend = "hybrid".to_string();
        let mut service = InferenceService::new(plan).expect("service");
        let error = service.load().unwrap_err();
        assert!(matches!(
            error,
            ServiceError::UnsupportedExecution(_)
                | ServiceError::Configuration(_)
                | ServiceError::Model(_)
        ));
        assert_eq!(service.state(), ServiceState::Empty);
    }

    #[test]
    fn model_load_failure_is_typed_and_leaves_state_empty() {
        let mut service = InferenceService::new(plan()).expect("service");
        let error = service.load().unwrap_err();
        assert!(matches!(error, ServiceError::Model(_)));
        assert_eq!(service.state(), ServiceState::Empty);
    }

    #[test]
    fn native_kv_checkpoint_unsupported_reasons_cover_prefix_reuse_and_provider_paged_kv() {
        let plain = InferenceService::new(plan()).expect("service");
        let reason = plain
            .native_kv_checkpoint_unsupported_reason()
            .expect("prefix reuse disabled reason");
        assert!(reason.contains("prefix reuse"), "{reason}");
        let prefixed = plain.with_prefix_reuse(true);
        assert!(prefixed.native_kv_checkpoint_unsupported_reason().is_none());
        let paged = prefixed
            .with_cuda_paged_kv(CudaPagedKvConfig::default())
            .expect("paged KV config");
        let reason = paged
            .native_kv_checkpoint_unsupported_reason()
            .expect("provider-owned paged-KV reason");
        assert!(reason.contains("provider-owned CUDA paged-KV"), "{reason}");
    }

    #[test]
    #[ignore = "requires FORGE_TEST_MODEL and a native build"]
    fn native_kv_checkpoint_corrupt_import_failure_clears_prefix_and_accounts_failure() {
        use crate::native_kv_state::NativeKvStateId;
        use crate::paged_kv::KvEvictionPolicy;
        let Some(path) = std::env::var_os("FORGE_TEST_MODEL").map(PathBuf::from) else {
            eprintln!("SKIP: FORGE_TEST_MODEL not set");
            return;
        };
        let model = crate::forgecore::ForgeCoreModel::load_with_options(
            &path,
            crate::forgecore::ForgeCoreModelOptions::default(),
        )
        .expect("load model");
        let session = model
            .open_context(crate::forgecore::ForgeCoreContextOptions {
                n_ctx: Some(256),
                n_threads: 2,
                n_threads_batch: Some(2),
                n_batch: Some(1),
                n_ubatch: Some(1),
                n_seq_max: Some(1),
                kv_type_k: crate::context_config::KvCacheType::F16,
                kv_type_v: crate::context_config::KvCacheType::F16,
                offload_kqv: Some(true),
                ..Default::default()
            })
            .expect("context");
        let context_key = NativeKvContextKey::from_session(&session);
        let budget = Arc::new(SharedMemoryBudget::new(1024).expect("budget"));
        let cache = NativeKvStateCache::new(
            NativeKvStateConfig {
                max_bytes: 1024,
                max_entries: 2,
                max_snapshot_bytes: 512,
                min_prefix_tokens: 1,
                eviction_policy: KvEvictionPolicy::Reject,
            },
            budget,
        )
        .expect("cache");
        let reservation = cache
            .reserve_export(&context_key, &[1, 2, 3], 8)
            .expect("reserve corrupt snapshot");
        let entry_id = reservation
            .commit(forge_core::SeqState::from_bytes(vec![0u8; 8]))
            .expect("commit corrupt snapshot");
        assert_eq!(entry_id, NativeKvStateId::new(1));

        let mut service = InferenceService::new(plan()).expect("service");
        service.session = Some(session);
        service.state = ServiceState::Ready;
        service.prefix_reuse = true;
        service.prefix_cache = Some(PrefixCache {
            key: service.prefix_key(),
            tokens: vec![1, 2, 3],
        });
        let error = service
            .restore_native_kv_checkpoint(&cache, entry_id, &[1, 2, 3])
            .expect_err("corrupt snapshot import must fail");
        assert!(!error.to_string().is_empty());
        assert!(
            service.prefix_cache.is_none(),
            "failed import must not leave a reusable prefix"
        );
        assert_eq!(
            service.state,
            ServiceState::Ready,
            "successful KV clear leaves service ready but empty"
        );
        let stats = cache.stats().expect("stats");
        assert_eq!(stats.restores_failed, 1);
        assert_eq!(stats.restores_succeeded, 0);
        assert_eq!(stats.active_leases, 0);
        assert!(cache.verify_accounting().expect("accounting").ok);
        let second_error = service
            .restore_native_kv_checkpoint(&cache, entry_id, &[1, 2, 3])
            .expect_err("repeated corrupt import must also fail");
        assert!(!second_error.to_string().is_empty());
        assert!(service.prefix_cache.is_none());
        let stats = cache.stats().expect("stats");
        assert_eq!(stats.restores_failed, 2);
        assert_eq!(stats.active_leases, 0);
        assert!(cache.verify_accounting().expect("accounting").ok);
        cache.shutdown().expect("shutdown");
    }

    #[test]
    fn native_kv_cache_builder_attaches_and_validates_config() {
        use crate::native_kv_state::{NativeKvStateCache, NativeKvStateConfig};
        use crate::paged_kv::KvEvictionPolicy;
        use crate::shared_budget::SharedMemoryBudget;
        let service = InferenceService::new(plan()).expect("service");
        assert!(service.native_kv_state_cache().is_none());
        let config = NativeKvStateConfig {
            max_bytes: 4096,
            max_entries: 2,
            max_snapshot_bytes: 2048,
            min_prefix_tokens: 1,
            eviction_policy: KvEvictionPolicy::EvictUnreferencedLru,
        };
        let service = service
            .with_native_kv_cache(config.clone())
            .expect("cache attached");
        assert!(service.native_kv_state_cache().is_some());
        let budget = Arc::new(SharedMemoryBudget::new(4096).expect("budget"));
        let cache = Arc::new(NativeKvStateCache::new(config, budget).expect("cache"));
        let service = service.with_native_kv_state_cache(cache);
        assert!(service.native_kv_state_cache().is_some());
        let bad = NativeKvStateConfig {
            max_bytes: 0,
            ..Default::default()
        };
        assert!(matches!(
            InferenceService::new(plan())
                .expect("service")
                .with_native_kv_cache(bad),
            Err(ServiceError::Configuration(_))
        ));
    }

    #[test]
    fn r15_operational_and_read_only_preflight_are_explicit_before_runtime() {
        let service = InferenceService::new(plan()).expect("service");
        assert!(
            service.cuda_paged_kv_operational_snapshot().state
                == GpuOperationalState::Uninitialized
        );
        assert!(
            service
                .cuda_paged_kv_operational_snapshot()
                .transitions_total
                == 0
        );
        assert!(service.cuda_paged_kv_diagnostics().expect("diag").is_none());
        assert!(service.status().cuda_paged_kv_operational_state.is_none());

        let service = service
            .with_cuda_paged_kv(CudaPagedKvConfig::default())
            .expect("paged config");
        let status = service.status();
        assert_eq!(
            status.cuda_paged_kv_operational_state,
            Some(GpuOperationalState::Uninitialized)
        );
        assert!(status.cuda_paged_kv_capability.is_none());
        assert_eq!(status.cuda_paged_kv_admission_requests_total, 0);
        let request = GpuPagedKvAdmissionRequest::BeginSequence {
            sequence: None,
            required_tokens: 3,
            device_selector: None,
        };
        let decision = service.cuda_paged_kv_preflight(&request);
        assert!(!decision.accepted);
        assert_eq!(
            decision.rejection.as_ref().expect("rejection").code,
            crate::gpu_admission::GpuAdmissionRejectionCode::RuntimeNotReady
        );
        assert_eq!(decision.evaluated_state, GpuOperationalState::Uninitialized);
        assert_eq!(service.cuda_paged_kv_admission_snapshot().requests_total, 0);
        let diagnostics = service
            .cuda_paged_kv_diagnostics()
            .expect("diag")
            .expect("requested config diagnostics");
        assert!(diagnostics.paged_kv.is_none());
        assert!(diagnostics.operational.is_some());
        assert!(diagnostics.admission.is_some());
        assert!(diagnostics.capability.is_none());
    }

    #[test]
    fn cuda_paged_kv_builder_validates_config_and_rejects_conflicts() {
        let service = InferenceService::new(plan()).expect("service");
        assert!(!service.cuda_paged_kv_enabled());
        let config = CudaPagedKvConfig::default();
        let service = service
            .with_cuda_paged_kv(config.clone())
            .expect("paged config");
        assert!(service.cuda_paged_kv_enabled());
        assert!(service.capabilities().cuda_paged_kv_requested);
        assert_eq!(
            service.capabilities().r12_cuda_paged_kv,
            R12CapabilityState::RequiresProbe
        );
        let bad = CudaPagedKvConfig {
            kv_type_k: KvCacheType::Q8_0,
            kv_type_v: KvCacheType::Q8_0,
            ..Default::default()
        };
        assert!(matches!(
            InferenceService::new(plan())
                .expect("service")
                .with_cuda_paged_kv(bad),
            Err(ServiceError::UnsupportedExecution(_))
        ));
        let with_cache = InferenceService::new(plan())
            .expect("service")
            .with_native_kv_cache(NativeKvStateConfig {
                max_bytes: 4096,
                max_entries: 1,
                max_snapshot_bytes: 4096,
                min_prefix_tokens: 1,
                eviction_policy: crate::paged_kv::KvEvictionPolicy::Reject,
            })
            .expect("native cache");
        assert!(matches!(
            with_cache.with_cuda_paged_kv(config),
            Err(ServiceError::Configuration(_))
        ));
    }

    #[test]
    fn prefix_reuse_keeps_one_token_for_logits() {
        assert_eq!(common_reusable_prefix(&[1, 2, 3], &[1, 2, 3]), 2);
        assert_eq!(common_reusable_prefix(&[1, 2, 3], &[1, 2, 4]), 2);
        assert_eq!(common_reusable_prefix(&[1, 2, 3], &[9, 2, 3]), 0);
        assert_eq!(common_reusable_prefix(&[1], &[1]), 0);
        assert_eq!(common_reusable_prefix(&[], &[1, 2]), 0);
    }

    #[test]
    fn prompt_token_id_validation_is_bounded_by_vocabulary() {
        assert!(validate_prompt_token_ids(&[0, 1, 9], 10).is_ok());
        let error = validate_prompt_token_ids(&[1, 10], 10).unwrap_err();
        assert!(matches!(error, ServiceError::Configuration(_)));
        assert!(error.to_string().contains("outside vocabulary size 10"));
        let error = validate_prompt_token_ids(&[1], 0).unwrap_err();
        assert!(matches!(error, ServiceError::Tokenizer(_)));
    }

    fn bounded_decision(admitted: bool) -> BoundedCpuAdmissionDecision {
        BoundedCpuAdmissionDecision {
            schema_version: crate::bounded_cpu::BOUNDED_CPU_SCHEMA_VERSION,
            model_fingerprint: Some("fnv:test".to_string()),
            outcome: if admitted {
                crate::bounded_cpu::BoundedCpuAdmissionOutcome::Admitted
            } else {
                crate::bounded_cpu::BoundedCpuAdmissionOutcome::Rejected
            },
            rejection: (!admitted).then(|| BoundedCpuRejection {
                code: BoundedCpuRejectionCode::InvalidPlan,
                detail: "test rejection".to_string(),
            }),
            policy: BoundedCpuPolicy::default(),
            model_file_bytes: None,
            model_payload_bytes: None,
            file_backed_model_bytes: None,
            host_anonymous_required_bytes: Some(1024),
            known_host_anonymous_lower_bound_bytes: 1024,
            safety_headroom_bytes: 0,
            host_required_with_headroom_bytes: Some(1024),
            host_available_bytes: Some(2048),
            os_available_bytes: Some(2048),
            cgroup_limit_bytes: None,
            cgroup_current_bytes: None,
            cgroup_available_bytes: None,
            swap_total_bytes: None,
            swap_free_bytes: None,
            host_remaining_after_admission_bytes: Some(1024),
            components: Vec::new(),
            assumptions: Vec::new(),
            unknowns: Vec::new(),
            observed_at_unix_ms: None,
            observation_sequence: None,
        }
    }

    fn service_with_bounded_policy() -> InferenceService {
        InferenceService::new(plan())
            .expect("service")
            .with_bounded_cpu(BoundedCpuPolicy::default())
            .expect("bounded policy")
    }

    #[test]
    fn bounded_rejection_cleanup_clears_runtime_state_and_retains_policy() {
        let mut service = service_with_bounded_policy();
        service.state = ServiceState::ModelLoaded;
        service.bounded_cpu_residency =
            Some(crate::bounded_cpu::verify_bounded_cpu_tensor_residency(&[]));
        let error = service.reject_bounded_cpu_decision(bounded_decision(false));
        assert!(matches!(
            error,
            ServiceError::BoundedCpuAdmissionRejected(_)
        ));
        assert_eq!(service.state(), ServiceState::Terminated);
        assert!(service.session.is_none());
        assert!(service.model.is_none());
        assert!(service.tokenizer.is_none());
        assert!(service.draft_session.is_none());
        assert!(service.bounded_cpu_residency.is_none());
        assert!(service.bounded_cpu_requirements.is_none());
        assert!(service.bounded_cpu_model_profile.is_none());
        assert!(service.bounded_cpu_policy().is_some());
        assert_eq!(
            service
                .bounded_cpu_admission()
                .and_then(|decision| decision.rejection.as_ref())
                .map(|rejection| rejection.code),
            Some(BoundedCpuRejectionCode::InvalidPlan)
        );

        let mut service = service_with_bounded_policy();
        service.state = ServiceState::Ready;
        service.bounded_cpu_admission = Some(bounded_decision(true));
        service.bounded_cpu_residency =
            Some(crate::bounded_cpu::verify_bounded_cpu_tensor_residency(&[]));
        let error = service.reject_bounded_cpu_with_rejection(BoundedCpuRejection {
            code: BoundedCpuRejectionCode::ContextLimitExceeded,
            detail: "effective n_ctx=256 exceeds policy".to_string(),
        });
        assert!(matches!(
            error,
            ServiceError::BoundedCpuAdmissionRejected(_)
        ));
        assert_eq!(service.state(), ServiceState::Terminated);
        assert!(service.session.is_none());
        assert!(service.model.is_none());
        assert!(service.tokenizer.is_none());
        assert!(service.bounded_cpu_residency.is_none());
        assert!(service.bounded_cpu_policy().is_some());
        let rejection = service
            .bounded_cpu_admission()
            .and_then(|decision| decision.rejection.as_ref())
            .expect("stored rejection");
        assert_eq!(
            rejection.code,
            BoundedCpuRejectionCode::ContextLimitExceeded
        );
        assert!(rejection.detail.contains("effective n_ctx=256"));
    }

    #[test]
    fn sampling_helper_rejects_non_finite_logits_and_preserves_finite_greedy() {
        let cases = [
            (f32::NAN, "NaN"),
            (f32::INFINITY, "+Inf"),
            (f32::NEG_INFINITY, "-Inf"),
        ];
        for (invalid, label) in cases {
            let error =
                sample_generation_token(&Sampler::greedy(), &[0.0, invalid, 1.0]).unwrap_err();
            assert!(matches!(error, ServiceError::Execution(_)));
            assert_eq!(
                error.to_string(),
                format!("execution: sampling failed: logits contain {label} at index 1")
            );
        }
        assert_eq!(
            sample_generation_token(&Sampler::greedy(), &[-1.0, 3.0, 2.0]).unwrap(),
            1
        );
    }

    fn gpu_moe_plan() -> RuntimePlan {
        let mut plan = n3_plan();
        plan.effective.execution_mode = crate::runtime_plan::ExecutionMode::Hybrid;
        plan.effective.backend = "cuda".to_string();
        plan.effective.device_id = "cuda:0".to_string();
        plan.effective.gpu_layers = 4;
        plan.requested_gpu_layers = Some(4);
        plan.effective.load_mode = "mmap-no-prefetch".to_string();
        plan.effective.weight_repacking = false;
        plan.effective.batch_tokens = 1;
        plan.effective.ubatch_tokens = 1;
        plan.effective.sequence_max = 1;
        plan.effective.kv_unified = false;
        plan.effective.offload_kqv = true;
        plan.effective.op_offload = false;
        plan
    }

    #[test]
    fn generic_gpu_moe_gate_uses_capability_policy_and_plan_not_target_identity() {
        let plan = gpu_moe_plan();
        let service = InferenceService::new(plan.clone())
            .expect("service")
            .with_gpu_execution(crate::gpu_execution::GpuExecutionPolicy::default())
            .expect("policy");
        let capabilities = service.capabilities();
        assert!(capabilities.inference_execution_supported);
        assert!(capabilities.gpu_inference_supported);
        assert!(capabilities.gpu_inference_reason.is_none());
        assert!(!capabilities.bounded_cpu_inference_supported);
        assert!(capabilities
            .notes
            .iter()
            .any(|note| note.contains("GPU/MoE contract")));
        let contract = service.gpu_execution_service_contract();
        assert!(contract.inference_execution_supported);
        assert!(contract
            .capacity_stage
            .contains("gpu-moe-execution-validated"));
        assert!(contract.policy.is_some());
        let options = GenerationOptions {
            prompt: "hi".to_string(),
            max_tokens: 2,
            temperature: 0.0,
            top_k: None,
            top_p: None,
        };
        assert!(service
            .generation_gate(
                N3ExperimentInputMode::TextPromptStreaming,
                Some(1),
                &options
            )
            .is_ok());
        // Generic GPU sampling parameters are validated and accepted; the
        // sampler path performs finite-logit checking and preserves greedy at
        // temperature 0.
        let mut sampled = options.clone();
        sampled.temperature = 0.5;
        sampled.top_k = Some(8);
        sampled.top_p = Some(0.9);
        assert!(service
            .generation_gate(
                N3ExperimentInputMode::TextPromptStreaming,
                Some(1),
                &sampled
            )
            .is_ok());
        for invalid in [
            GenerationOptions {
                temperature: -0.5,
                ..sampled.clone()
            },
            GenerationOptions {
                temperature: f32::NAN,
                ..sampled.clone()
            },
            GenerationOptions {
                top_k: Some(0),
                ..sampled.clone()
            },
            GenerationOptions {
                top_p: Some(0.0),
                ..sampled.clone()
            },
            GenerationOptions {
                top_p: Some(1.5),
                ..sampled.clone()
            },
        ] {
            assert!(matches!(
                service.generation_gate(
                    N3ExperimentInputMode::TextPromptStreaming,
                    Some(1),
                    &invalid
                ),
                Err(ServiceError::Configuration(_))
            ));
        }
        assert!(matches!(
            service.generation_gate(
                N3ExperimentInputMode::TextPromptStreaming,
                Some(64),
                &options
            ),
            Err(ServiceError::Configuration(_))
        ));
        // Without the explicit policy, the GPU-only architecture stays closed.
        let no_policy = InferenceService::new(plan.clone()).expect("service");
        assert!(!no_policy.capabilities().inference_execution_supported);
        assert!(!no_policy.capabilities().gpu_inference_supported);
        assert!(matches!(
            no_policy.generation_gate(
                N3ExperimentInputMode::TextPromptStreaming,
                Some(1),
                &options
            ),
            Err(ServiceError::UnsupportedExecution(_))
        ));
        // Plan-level violations fail the GPU contract even with a policy.
        let mut repacked = plan.clone();
        repacked.effective.weight_repacking = true;
        let repacked = InferenceService::new(repacked)
            .expect("service")
            .with_gpu_execution(crate::gpu_execution::GpuExecutionPolicy::default())
            .expect("policy");
        assert!(!repacked.capabilities().gpu_inference_supported);
        let mut wide = plan.clone();
        wide.effective.batch_tokens = 16;
        wide.effective.ubatch_tokens = 16;
        let wide = InferenceService::new(wide)
            .expect("service")
            .with_gpu_execution(crate::gpu_execution::GpuExecutionPolicy::default())
            .expect("policy");
        assert!(wide.capabilities().gpu_inference_supported);
        let mut too_wide = plan;
        too_wide.effective.batch_tokens = 17;
        too_wide.effective.ubatch_tokens = 17;
        let too_wide = InferenceService::new(too_wide)
            .expect("service")
            .with_gpu_execution(crate::gpu_execution::GpuExecutionPolicy::default())
            .expect("policy");
        assert!(!too_wide.capabilities().gpu_inference_supported);
    }

    fn n3_plan() -> RuntimePlan {
        let machine = collect_machine_profile(&MachineProfileConfig::default());
        let mut requirements = crate::model_requirements::ModelRequirements {
            schema_version: crate::model_requirements::MODEL_REQUIREMENTS_SCHEMA_VERSION,
            model_fingerprint: Some(crate::n3_experiment::N3_TARGET_MODEL_FINGERPRINT.to_string()),
            model_name: Some("synthetic nemo target metadata".to_string()),
            architecture: Some("nemochonk".to_string()),
            architecture_info: Some(nemochonk_architecture()),
            quantization: Some("MXFP4".to_string()),
            tensor_count: 1,
            file_bytes: RequirementBytes::exact(53_382_844_864, "test"),
            tensor_payload_bytes: RequirementBytes::exact(53_363_567_164, "test"),
            fully_resident_weight_bytes: RequirementBytes::exact(53_363_567_164, "test"),
            kv_cache_bytes: RequirementBytes::estimated(10, "test"),
            state_breakdown: None,
            context_tokens: 64,
            batch_tokens: 1,
            model_max_context_tokens: Some(1_048_576),
            resident_weights_plus_kv_bytes: RequirementBytes::estimated(53_363_567_174, "test"),
            mapped_weights_plus_kv_bytes: RequirementBytes::estimated(10, "test"),
            unknown_requirements: Vec::new(),
            assumptions: Vec::new(),
        };
        requirements
            .apply_kv_cache_types(KvCacheType::F16, KvCacheType::F16)
            .unwrap();
        RuntimePlan::resolve_bounded_cpu(
            &machine,
            &requirements,
            "/definitely/not/a/model.gguf",
            &crate::bounded_cpu::BoundedCpuRequest {
                context_tokens: 64,
                batch_tokens: 1,
                ubatch_tokens: Some(1),
                threads: 2,
                kv_type_k: Some(KvCacheType::F16),
                kv_type_v: Some(KvCacheType::F16),
            },
        )
        .unwrap()
    }

    fn n3_service() -> InferenceService {
        InferenceService::new(n3_plan())
            .expect("service")
            .with_bounded_cpu(BoundedCpuPolicy::default())
            .expect("bounded policy")
    }

    fn n3_authorization(mode: N3ExperimentInputMode) -> N3ExperimentAuthorization {
        N3ExperimentAuthorization {
            schema_version: crate::n3_experiment::N3_EXPERIMENT_SCHEMA_VERSION,
            experiment_id: "n3-unit-test".to_string(),
            target_model_fingerprint: crate::n3_experiment::N3_TARGET_MODEL_FINGERPRINT.to_string(),
            input_mode: mode,
            max_generated_tokens: 2,
            max_prompt_tokens: 8,
        }
    }

    #[test]
    fn n3_activation_is_explicit_target_scoped_and_scoped_by_request() {
        let mut service = n3_service();
        let explicit = n3_authorization(N3ExperimentInputMode::ExplicitTokens);
        assert!(service
            .authorize_n3_bounded_cpu_experiment(explicit.clone())
            .is_ok());
        assert_eq!(service.n3_experiment_authorization(), Some(&explicit));
        assert!(service
            .capabilities()
            .n3_experiment_authorization
            .as_ref()
            .is_some());

        let explicit_options = GenerationOptions {
            prompt: String::new(),
            max_tokens: 2,
            temperature: 0.0,
            top_k: None,
            top_p: None,
        };
        assert!(service
            .generation_gate(
                N3ExperimentInputMode::ExplicitTokens,
                Some(1),
                &explicit_options
            )
            .is_ok());
        // Wrong input mode, over-budget output, non-greedy sampling and prompt
        // over authorization limit must fail closed.
        assert!(matches!(
            service.generation_gate(
                N3ExperimentInputMode::TextPromptStreaming,
                Some(1),
                &explicit_options
            ),
            Err(ServiceError::UnsupportedExecution(_))
        ));
        let mut over_budget = explicit_options.clone();
        over_budget.max_tokens = 3;
        assert!(matches!(
            service.generation_gate(N3ExperimentInputMode::ExplicitTokens, Some(1), &over_budget),
            Err(ServiceError::Configuration(_))
        ));
        let mut non_greedy = explicit_options.clone();
        non_greedy.temperature = 0.5;
        assert!(matches!(
            service.generation_gate(N3ExperimentInputMode::ExplicitTokens, Some(1), &non_greedy),
            Err(ServiceError::Configuration(_))
        ));
        assert!(matches!(
            service.generation_gate(
                N3ExperimentInputMode::ExplicitTokens,
                Some(9),
                &explicit_options
            ),
            Err(ServiceError::Configuration(_))
        ));

        // Missing N3 authorization falls back to the generic bounded CPU
        // contract when the plan and attached policy are valid; non-greedy
        // shapes still fail closed and general/multi-sequence entry points
        // remain unavailable.
        let no_auth = n3_service();
        assert!(no_auth
            .generation_gate(
                N3ExperimentInputMode::ExplicitTokens,
                Some(1),
                &explicit_options
            )
            .is_ok());
        assert!(no_auth.n3_experiment_authorization().is_none());
        let capabilities = no_auth.capabilities();
        assert!(capabilities.inference_execution_supported);
        assert!(capabilities.bounded_cpu_inference_supported);
        assert!(capabilities
            .notes
            .iter()
            .any(|note| note.contains("bounded CPU contract")));
        let mut non_greedy_no_auth = explicit_options.clone();
        non_greedy_no_auth.temperature = 0.25;
        assert!(matches!(
            no_auth.generation_gate(
                N3ExperimentInputMode::ExplicitTokens,
                Some(1),
                &non_greedy_no_auth
            ),
            Err(ServiceError::Configuration(_))
        ));
        assert!(matches!(
            no_auth.ensure_inference_execution_supported(),
            Err(ServiceError::UnsupportedExecution(_))
        ));
        let llama = InferenceService::new(plan()).expect("llama service");
        assert!(llama
            .generation_gate(
                N3ExperimentInputMode::TextPromptStreaming,
                None,
                &GenerationOptions {
                    prompt: "hi".to_string(),
                    ..GenerationOptions::default()
                }
            )
            .is_ok());
    }

    #[test]
    fn generic_bounded_cpu_gate_uses_metadata_and_policy_not_target_identity() {
        // Synthetic metadata with no N3 fingerprint and an unrelated model
        // name must pass the generic bounded CPU contract.
        let mut plan = n3_plan();
        plan.model_fingerprint = Some("fnv:unrelated-synthetic-metadata".to_string());
        let mut requirements_name = plan.model_path.clone();
        requirements_name.push_str(".synthetic");
        plan.model_path = requirements_name;
        let service = InferenceService::new(plan)
            .expect("service")
            .with_bounded_cpu(BoundedCpuPolicy::default())
            .expect("policy");
        let capabilities = service.capabilities();
        assert!(capabilities.inference_execution_supported);
        assert!(capabilities.bounded_cpu_inference_supported);
        assert!(capabilities.inference_execution_reason.is_none());
        assert!(capabilities.n3_experiment_authorization.is_none());
        assert_eq!(
            capabilities.tokenizer_contract.as_deref(),
            Some("provider-native tekken-num3")
        );
        let contract = service.bounded_cpu_service_contract();
        assert!(contract.inference_execution_supported);
        assert!(contract
            .capacity_stage
            .contains("bounded-cpu-inference-validated"));
        assert!(contract
            .notes
            .iter()
            .any(|note| note.contains("BoundedCpuPolicy")));
        assert!(!contract.text_prompt_input_requires_validated_inference);
        assert!(contract.cooperative_cancellation_available);
        let options = GenerationOptions {
            prompt: "hi".to_string(),
            max_tokens: 2,
            temperature: 0.0,
            top_k: None,
            top_p: None,
        };
        assert!(service
            .generation_gate(
                N3ExperimentInputMode::TextPromptStreaming,
                Some(1),
                &options
            )
            .is_ok());
        let token_options = TokenGenerationOptions {
            prompt_tokens: vec![1],
            max_tokens: 2,
            temperature: 0.0,
            top_k: None,
            top_p: None,
        };
        let explicit_options = GenerationOptions {
            prompt: String::new(),
            max_tokens: token_options.max_tokens,
            temperature: token_options.temperature,
            top_k: token_options.top_k,
            top_p: token_options.top_p,
        };
        assert!(service
            .generation_gate(
                N3ExperimentInputMode::ExplicitTokens,
                Some(token_options.prompt_tokens.len()),
                &explicit_options
            )
            .is_ok());
    }

    #[test]
    fn generic_bounded_cpu_gate_rejects_missing_policy_and_invalid_shapes() {
        let mut plan = n3_plan();
        plan.model_fingerprint = Some("fnv:synthetic-no-policy".to_string());
        let no_policy = InferenceService::new(plan.clone()).expect("service");
        assert!(!no_policy.capabilities().inference_execution_supported);
        assert!(!no_policy.capabilities().bounded_cpu_inference_supported);
        assert!(no_policy
            .capabilities()
            .bounded_cpu_inference_reason
            .as_deref()
            .is_some_and(|reason| reason.contains("BoundedCpuPolicy")));
        let options = GenerationOptions {
            prompt: "hi".to_string(),
            max_tokens: 2,
            temperature: 0.0,
            top_k: None,
            top_p: None,
        };
        assert!(matches!(
            no_policy.generation_gate(
                N3ExperimentInputMode::TextPromptStreaming,
                Some(1),
                &options
            ),
            Err(ServiceError::UnsupportedExecution(_))
        ));

        let service = InferenceService::new(plan.clone())
            .expect("service")
            .with_bounded_cpu(BoundedCpuPolicy::default())
            .expect("policy");
        // Non-greedy sampling and max_tokens=0 reject at the generic gate.
        let mut non_greedy = options.clone();
        non_greedy.temperature = 0.5;
        assert!(matches!(
            service.generation_gate(
                N3ExperimentInputMode::TextPromptStreaming,
                Some(1),
                &non_greedy
            ),
            Err(ServiceError::Configuration(_))
        ));
        let mut top_k = options.clone();
        top_k.top_k = Some(4);
        assert!(matches!(
            service.generation_gate(N3ExperimentInputMode::TextPromptStreaming, Some(1), &top_k),
            Err(ServiceError::Configuration(_))
        ));
        let mut zero = options.clone();
        zero.max_tokens = 0;
        assert!(matches!(
            service.generation_gate(N3ExperimentInputMode::TextPromptStreaming, Some(1), &zero),
            Err(ServiceError::Configuration(_))
        ));
        // Prompt length must be non-zero and strictly below planned context.
        assert!(matches!(
            service.generation_gate(
                N3ExperimentInputMode::TextPromptStreaming,
                Some(0),
                &options
            ),
            Err(ServiceError::Configuration(_))
        ));
        assert!(matches!(
            service.generation_gate(
                N3ExperimentInputMode::TextPromptStreaming,
                Some(64),
                &options
            ),
            Err(ServiceError::Configuration(_))
        ));

        // Plan-level violations fail the generic gate and capability.
        let mut gpu_plan = n3_plan();
        gpu_plan.effective.execution_mode = crate::runtime_plan::ExecutionMode::Gpu;
        gpu_plan.effective.device_id = "cuda:0".to_string();
        gpu_plan.effective.backend = "cuda".to_string();
        gpu_plan.effective.gpu_layers = 1;
        let gpu_service = InferenceService::new(gpu_plan)
            .expect("service")
            .with_bounded_cpu(BoundedCpuPolicy::default())
            .expect("policy");
        assert!(!gpu_service.capabilities().bounded_cpu_inference_supported);
        assert!(matches!(
            gpu_service.generation_gate(
                N3ExperimentInputMode::TextPromptStreaming,
                Some(1),
                &options
            ),
            Err(ServiceError::UnsupportedExecution(_))
        ));

        let mut wide = n3_plan();
        wide.effective.sequence_max = 2;
        let wide_service = InferenceService::new(wide)
            .expect("service")
            .with_bounded_cpu(BoundedCpuPolicy::default())
            .expect("policy");
        assert!(!wide_service.capabilities().bounded_cpu_inference_supported);

        let mut repacked = n3_plan();
        repacked.effective.weight_repacking = true;
        let repacked_service = InferenceService::new(repacked)
            .expect("service")
            .with_bounded_cpu(BoundedCpuPolicy::default())
            .expect("policy");
        assert!(
            !repacked_service
                .capabilities()
                .bounded_cpu_inference_supported
        );

        // Policy context cap is enforced (context 64 > cap 32).
        let capped = InferenceService::new(n3_plan())
            .expect("service")
            .with_bounded_cpu(BoundedCpuPolicy {
                max_context_tokens: 32,
                ..BoundedCpuPolicy::default()
            })
            .expect("policy");
        assert!(!capped.capabilities().bounded_cpu_inference_supported);

        // Invalid architecture metadata and unvalidated architectures reject.
        let mut invalid_plan = n3_plan();
        invalid_plan
            .architecture
            .as_mut()
            .expect("architecture")
            .non_kv_state[0]
            .parameters
            .insert("state_size".to_string(), 8);
        let invalid = InferenceService::new(invalid_plan)
            .expect("service")
            .with_bounded_cpu(BoundedCpuPolicy::default())
            .expect("policy");
        assert!(!invalid.capabilities().bounded_cpu_inference_supported);
        assert!(invalid
            .capabilities()
            .bounded_cpu_inference_reason
            .as_deref()
            .is_some_and(|reason| reason.contains("metadata validation")));

        let mut mistral_plan = n3_plan();
        mistral_plan
            .architecture
            .as_mut()
            .expect("architecture")
            .architecture = Some("mistral".to_string());
        let mistral = InferenceService::new(mistral_plan)
            .expect("service")
            .with_bounded_cpu(BoundedCpuPolicy::default())
            .expect("policy");
        assert!(!mistral.capabilities().bounded_cpu_inference_supported);
    }

    #[test]
    fn n3_activation_rejects_wrong_target_policy_configuration_and_variants() {
        // Wrong fingerprint.
        let mut bad_auth = n3_authorization(N3ExperimentInputMode::ExplicitTokens);
        bad_auth.target_model_fingerprint = "fnv1a64:0000000000000000:size=1".to_string();
        assert!(n3_service()
            .authorize_n3_bounded_cpu_experiment(bad_auth)
            .is_err());
        // Wrong architecture.
        let mut llama = InferenceService::new(plan())
            .expect("service")
            .with_bounded_cpu(BoundedCpuPolicy::default())
            .expect("policy");
        assert!(llama
            .authorize_n3_bounded_cpu_experiment(n3_authorization(
                N3ExperimentInputMode::ExplicitTokens
            ))
            .is_err());
        // Wrong bounded policy.
        let mut non_default_policy = n3_service();
        non_default_policy.bounded_cpu_policy = Some(BoundedCpuPolicy {
            safety_headroom_bytes: 128 * 1024 * 1024,
            ..BoundedCpuPolicy::default()
        });
        assert!(non_default_policy
            .authorize_n3_bounded_cpu_experiment(n3_authorization(
                N3ExperimentInputMode::ExplicitTokens
            ))
            .is_err());
        // Wrong context / batch / KV / thread / GPU configuration.
        let explicit_auth = n3_authorization(N3ExperimentInputMode::ExplicitTokens);
        for mutate in [
            |plan: &mut RuntimePlan| plan.effective.context_tokens = 32,
            |plan: &mut RuntimePlan| plan.effective.batch_tokens = 2,
            |plan: &mut RuntimePlan| plan.effective.threads = 1,
            |plan: &mut RuntimePlan| plan.effective.kv_type_k = "f32".to_string(),
            |plan: &mut RuntimePlan| plan.effective.gpu_layers = 1,
        ] {
            let mut plan = n3_plan();
            mutate(&mut plan);
            assert!(crate::n3_experiment::validate_n3_activation(
                &plan,
                Some(&BoundedCpuPolicy::default()),
                &explicit_auth
            )
            .is_err());
        }
        // Unsupported NemoChonk metadata variant stays rejected.
        let mut invalid_plan = n3_plan();
        invalid_plan
            .architecture
            .as_mut()
            .expect("architecture")
            .non_kv_state[0]
            .parameters
            .insert("state_size".to_string(), 8);
        let mut invalid = InferenceService::new(invalid_plan)
            .expect("service")
            .with_bounded_cpu(BoundedCpuPolicy::default())
            .expect("policy");
        assert!(invalid
            .authorize_n3_bounded_cpu_experiment(n3_authorization(
                N3ExperimentInputMode::ExplicitTokens
            ))
            .is_err());
        // Authorization clears at unload; missing/invalid id fails validation.
        let mut auth = n3_authorization(N3ExperimentInputMode::ExplicitTokens);
        auth.experiment_id.clear();
        assert!(n3_service()
            .authorize_n3_bounded_cpu_experiment(auth)
            .is_err());
        let mut service = n3_service();
        assert!(service
            .authorize_n3_bounded_cpu_experiment(n3_authorization(
                N3ExperimentInputMode::ExplicitTokens
            ))
            .is_ok());
        let report = service.unload_with_report();
        assert_eq!(report.state_after, ServiceState::Terminated);
        assert!(service.n3_experiment_authorization().is_none());
    }

    #[test]
    fn recover_failed_context_requires_failed_state_and_loaded_model() {
        let mut service = InferenceService::new(plan()).expect("service");
        let error = service.recover_failed_context().unwrap_err();
        assert!(matches!(error, ServiceError::InvalidState { .. }));
        service.state = ServiceState::Failed;
        let error = service.recover_failed_context().unwrap_err();
        assert!(matches!(error, ServiceError::InvalidState { .. }));
        assert_eq!(service.state(), ServiceState::Failed);
    }

    #[test]
    fn bounded_generation_reports_predecode_state_and_validation_failures() {
        let mut service = InferenceService::new(plan()).expect("service");
        let cancel = AtomicBool::new(false);
        let request = BoundedGenerationRequest {
            prompt: None,
            prompt_tokens: Some(vec![1]),
            max_generated_tokens: 2,
            max_prompt_tokens: Some(8),
            temperature: 0.0,
            top_k: None,
            top_p: None,
            seed: None,
            stop_tokens: Vec::new(),
            timeout_ms: Some(1000),
            resource_limits: crate::bounded_generation::GenerationResourceLimits {
                min_host_available_bytes: Some(1),
                max_anonymous_bytes: Some(2),
                max_anonymous_growth_bytes: None,
                max_file_backed_resident_bytes: Some(3),
                max_file_backed_growth_bytes: None,
            },
            context_reuse: crate::bounded_generation::ContextReusePolicy::ServiceDefault,
            observation_profile: crate::performance::ObservationProfile::Full,
        };
        let report = service.generate_bounded(&request, &cancel, |_| Ok(()));
        assert_eq!(report.outcome, GenerationOutcome::Failed);
        assert_eq!(report.stop_reason, GenerationStopReason::IllegalState);
        assert_eq!(
            report.context_disposition,
            GenerationContextDisposition::Unchanged
        );
        assert!(report.observations.is_empty());
        assert!(!report.successful);

        let mut invalid = request;
        invalid.max_generated_tokens = 0;
        let report = service.generate_bounded(&invalid, &cancel, |_| Ok(()));
        assert_eq!(report.stop_reason, GenerationStopReason::InvalidRequest);
        assert_eq!(
            report.context_disposition,
            GenerationContextDisposition::Unchanged
        );
    }

    #[test]
    fn n3_authorization_allows_bounded_campaign_envelope() {
        let mut service = n3_service();
        let mut authorization = n3_authorization(N3ExperimentInputMode::ExplicitTokens);
        authorization.max_generated_tokens = crate::n3_experiment::N3_MAX_GENERATED_TOKENS;
        authorization.max_prompt_tokens = crate::n3_experiment::N3_MAX_PROMPT_TOKENS;
        assert!(service
            .authorize_n3_bounded_cpu_experiment(authorization)
            .is_ok());
        let options = GenerationOptions {
            prompt: String::new(),
            max_tokens: crate::n3_experiment::N3_MAX_GENERATED_TOKENS,
            temperature: 0.0,
            top_k: None,
            top_p: None,
        };
        assert!(service
            .generation_gate(
                N3ExperimentInputMode::ExplicitTokens,
                Some(crate::n3_experiment::N3_MAX_PROMPT_TOKENS as usize),
                &options
            )
            .is_ok());
        let mut over = options.clone();
        over.max_tokens = crate::n3_experiment::N3_MAX_GENERATED_TOKENS + 1;
        assert!(matches!(
            service.generation_gate(N3ExperimentInputMode::ExplicitTokens, Some(1), &over),
            Err(ServiceError::Configuration(_))
        ));
        assert!(matches!(
            service.generation_gate(
                N3ExperimentInputMode::ExplicitTokens,
                Some(crate::n3_experiment::N3_MAX_PROMPT_TOKENS as usize + 1),
                &options
            ),
            Err(ServiceError::Configuration(_))
        ));
    }

    #[test]
    fn sequence_probe_helpers_are_deterministic() {
        assert_eq!(argmax(&[0.1, 0.9, 0.2]), 1);
        assert_eq!(argmax(&[-1.0, -0.5]), 1);
        assert_eq!(fnv1a64(b"abc"), fnv1a64(b"abc"));
        assert_ne!(fnv1a64(b"abc"), fnv1a64(b"abd"));
        let output = sequence_probe_output(2, 7, "abc", &[0.0, 2.0, 1.0]);
        assert_eq!(output.sequence, 2);
        assert_eq!(output.first_token_id, 1);
        assert_eq!(output.prompt_tokens, 7);
        assert!(output.prompt_digest.contains("len=3"));
    }

    #[test]
    fn cuda_paged_kv_retirement_errors_map_to_service_execution_without_losing_detail() {
        let pending = cuda_paged_kv_service_error(CudaPagedKvError::CopyPendingRetirement(
            "owner-thread drain pending".to_string(),
        ));
        match pending {
            ServiceError::Execution(message) => {
                assert!(message.contains("owner-thread drain pending"));
            }
            other => panic!("unexpected service error: {other:?}"),
        }
        let cleanup = cuda_paged_kv_service_error(CudaPagedKvError::CleanupIncomplete(
            "retry drain".to_string(),
        ));
        assert!(matches!(cleanup, ServiceError::Execution(message) if message.contains("retry drain")));
        let busy = cuda_paged_kv_service_error(CudaPagedKvError::Busy("drain".to_string()));
        assert!(matches!(busy, ServiceError::Execution(message) if message.contains("drain")));
        let retained = cuda_paged_kv_service_error(CudaPagedKvError::FailedRetained(
            "process restart required".to_string(),
        ));
        assert!(matches!(retained, ServiceError::Execution(message) if message.contains("process restart required")));
        let unsupported = cuda_paged_kv_service_error(CudaPagedKvError::Unsupported(
            "no cuda".to_string(),
        ));
        assert!(matches!(unsupported, ServiceError::UnsupportedExecution(_)));
        let config = cuda_paged_kv_service_error(CudaPagedKvError::InvalidConfiguration(
            "bad layout".to_string(),
        ));
        assert!(matches!(config, ServiceError::Configuration(_)));
    }

}

struct ForgeCoreContinuousEngine<'a> {
    session: &'a mut ForgeCoreSession,
    eos: Option<u32>,
    context_length: u32,
}

impl ContinuousEngine for ForgeCoreContinuousEngine<'_> {
    fn step(&mut self, steps: &[ContinuousStep]) -> Result<Vec<ContinuousStepOutput>, String> {
        let native = steps
            .iter()
            .map(|step| ForgeCoreContinuousStep {
                sequence: step.sequence,
                tokens: step.tokens.clone(),
                start_position: step.start_position,
                want_logits: step.want_logits,
            })
            .collect::<Vec<_>>();
        let outputs = self
            .session
            .decode_continuous_steps(&native)
            .map_err(|error| error.to_string())?;
        if outputs.len() != steps.len() {
            return Err(format!(
                "continuous native step returned {} outputs for {} steps",
                outputs.len(),
                steps.len()
            ));
        }
        Ok(outputs
            .into_iter()
            .zip(steps.iter())
            .map(|(logits, step)| ContinuousStepOutput {
                sequence: step.sequence,
                logits: logits.map(|logits| logits.values().to_vec()),
            })
            .collect())
    }

    fn release_sequence(&mut self, sequence: u32) -> Result<(), String> {
        if self.session.provider_owned_paged_kv_active() {
            return Err(format!(
                "continuous release_sequence refuses generic KV range removal while provider-owned paged-KV is active (sequence {sequence})"
            ));
        }
        self.session
            .remove_kv_range(sequence, 0, None)
            .map_err(|error| error.to_string())
    }

    fn eos_token(&self) -> Option<u32> {
        self.eos
    }

    fn context_length_per_sequence(&self) -> u32 {
        self.context_length
    }
}
