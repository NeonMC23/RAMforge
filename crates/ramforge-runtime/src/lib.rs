//! RAMforge runtime for budgeted, profiled out-of-core inference.
//!
//! This crate builds on `ramforge-core` to provide:
//! - RAMforge-managed allocation accounting (scoped temporary reservations)
//! - File-backed tensor data source
//! - Bounded LRU cache whose contents are charged to the budget
//! - Planning logic for `ramforge plan`
//! - Explicit discovery → Planner → compiler → runtime orchestration
//! - Versioned, bounded ExecutionPlan persistence and compatibility validation
//! - CPU inference for llama/qwen2 (F32/F16/BF16 + ggml quant formats),
//!   out-of-core layer streaming with compact quantized residency
//! - SIMD (AVX2) + rayon-threaded F32 matvec hot path
//! - Static ForgeCore device discovery, selection, and capability diagnostics
//!
//! RAMforge-managed memory is defined as memory explicitly tracked via
//! `MemoryBudget`. It does NOT include total process RSS or OS page cache.

pub(crate) mod accounting;
pub mod async_bench;
pub mod async_streaming;
pub mod backend;
pub mod benchmark_runner;
pub mod bounded_cpu;
pub mod budget_coordination;
pub mod capacity;
pub mod context_config;
pub mod cooperative;
pub mod cuda_dynamic_expert;
pub mod cuda_external_experts;
pub mod cuda_paged_kv;
pub mod cuda_paged_kv_bench;
pub mod device_budget;
pub mod dense_residency;
pub mod host_staging;
pub mod hybrid_pipeline;
pub mod hw_calibration;
pub mod cgroup;
pub mod calibration;
pub mod calibration_compatibility;
pub(crate) mod compute_dispatch;
pub mod discovery;
pub mod dynamic_expert;
pub mod expert_boundary;
pub mod expert_cache;
pub mod execution;
pub mod execution_candidate;
pub mod execution_intel;
pub mod execution_profile;
pub mod forgecore;
pub mod gpu_admission;
pub mod gpu_observability;
pub mod gpu_operational;
pub mod gpu_execution;
pub mod gpu_runtime;
pub mod graph_manifest;
pub mod inference;
pub mod inference_service;
pub mod intelligence;
pub mod kv_cache;
pub mod kv_intel;
pub mod layer;
pub(crate) mod layer_cache;
pub(crate) mod layer_read;
pub mod memory_hierarchy;
pub mod memory_intel;
pub mod memory_ledger;
pub mod memory_report;
pub mod model;
pub mod machine_profile;
pub mod model_architecture;
pub mod model_executor;
pub mod model_requirements;
pub mod moe_routing;
pub mod multi_gpu;
pub mod model_storage;
pub mod native_kv_state;
pub mod native_kv_state_bench;
pub mod native_execution_bench;
pub mod observation_contract;
pub mod onboarding;
pub mod ops;
pub mod optimization_loop;
pub mod orchestration;
pub mod page_residency;
pub mod paged_kv;
pub mod paged_kv_bench;
pub mod persistent;
pub mod plan;
pub mod plan_compiler;
pub mod plan_persistence;
pub mod planner;
pub mod prediction;
pub mod prediction_planner;
pub mod prediction_sim;
pub mod adaptive;
pub use adaptive::{
    applied_report_from_observation, assess_budget, baseline_strategy, build_calibration_report,
    build_plan, compare_experiments, environment_changes, generate_candidates, record_invalidation,
    resolve_compatibility, resolve_compatibility_with_evidence, revalidate_plan, select_best,
    AdaptivePlan, AdaptiveStrategy,
    AppliedPlanReport, BestSelection, BudgetClass, BudgetComponent, CalibrationExperiment,
    CalibrationReport, CandidateComparison, CandidateLimits, CandidateSet, CandidateStatus,
    CompatibilityReport, CompatibilityRequest, Evidence, EvidenceSource, ExecutionEnvironment,
    ExecutionFeature, ExperimentStatus, FeatureSupport, FieldObservation, FieldState, Invalidation,
    InvalidationReason, MeasurementSummary, ObjectivePreference, PlanDecision, PlanStatus,
    PlanValidation, ResourceBudget, ResourceComparison, RuntimeObservation, StrategyAxis,
    StrategyCandidate,
    SupportClass, ADAPTIVE_PLAN_SCHEMA_VERSION, ADAPTIVE_SCHEMA_VERSION,
    CAPABILITY_SCHEMA_VERSION, EXECUTION_ENVIRONMENT_SCHEMA_VERSION,
    RESOURCE_BUDGET_SCHEMA_VERSION,
};
pub mod profiling;
pub use profiling::{
    hardware_profile, model_profile, performance_identity, performance_identity_with_devices, performance_identity_with_plan,
    recommend, workload_from_plan,
    AdaptiveRecommendation, HardwareProfile, MeasuredSummary, MeasurementConditions,
    MeasurementProvenance, ModelProfile, PerformanceIdentity, PerformanceProfileStore,
    CalibrationRunRecord, PerformanceRecord, PlacementAdvice, QualityEvidence, QuantizationBucket,
    ResidencyAdvice, SpeculativeAdvice, WorkloadProfile, CALIBRATION_RUN_SCHEMA_VERSION,
    MAX_CALIBRATION_RUNS, MAX_STORED_MODELS, PROFILING_SCHEMA_VERSION,
};
pub mod profile;
pub mod request_scheduler;
pub mod residency;
pub mod residency_engine;
pub mod residency_plan;
pub mod resource_lifetime;
pub mod runtime_calibration;
pub mod runtime_config;
pub mod runtime_measurement;
pub mod residency_prediction;
pub mod runtime_plan;
pub mod runtime_intel;
pub mod scheduler_policy;
pub mod sampling;
pub mod service_server;
pub mod simd;
pub mod speculative;
pub mod staging_plan;
pub mod streaming_model;
pub mod streaming_overlap;
pub mod shared_budget;
pub mod weight_streaming;
pub mod bounded_generation;
pub mod execution_policy;
pub mod execution_session;
pub mod performance;
pub mod n3_campaign;
pub mod session_campaign;
pub mod n3_experiment;
pub mod support;
pub mod tokenizer_contract;
pub use tokenizer_contract::{ProviderStreamingDecoder, TokenizerContract, TokenizerContractError};
pub use performance::{
    ExecutionConfigurationSummary, GenerationPerformanceSummary, GenerationTimingBreakdown,
    LatencyDistributionSummary, LatencySummary, ObservationProfile, ProviderTimingObservation,
    SessionPerformanceSummary, PERFORMANCE_SCHEMA_VERSION,
};
pub use execution_policy::{
    build_execution_policy_report, ExecutionPolicyReport, ExecutionStrategyDescriptor,
    ExecutionStrategyKind, ExecutionStrategyState, FallbackPolicy, HardwareObservationSummary,
    PerformancePolicyFoundation, ProviderAsyncExpertSummary, ProviderCapabilitySummary,
    StrategyAdmissionSummary,
    StrategyMemoryEnvelope, EXECUTION_POLICY_SCHEMA_VERSION,
};
pub use hybrid_pipeline::{
    classify_bridge_error, classify_staging_error, plan_expert_demand,
    ExpertDemandSchedulingInput, HybridPipelineCoordinator, HybridPipelineCoordinatorSnapshot,
    HybridPipelineEvent, HybridPipelineReport, HybridPipelineRequestReport, HybridPipelineStage,
    PipelineBackpressureReason, PipelineCacheSummary, PipelineFailureKind,
    PipelineLifecycleSummary, PipelineRequestOutcome, PipelineResidencyBackend,
    PipelineResidencyEntry, PipelineResidencyState, PipelineResidencySummary,
    PipelineResidencyVerification, PipelineSchedulingDecision, PipelineSchedulingSummary,
    PipelineTransferSummary, StagedLayerTransferSummary, HYBRID_PIPELINE_EVENT_CAPACITY,
    HYBRID_PIPELINE_RESIDENCY_REPORT_LIMIT, HYBRID_PIPELINE_SCHEMA_VERSION,
};
pub use execution_session::{
    ExecutionSession, ExecutionSessionBudgetStatus, ExecutionSessionCapabilities,
    ExecutionSessionHealth, ExecutionSessionPolicy, ExecutionSessionSnapshot,
    ExecutionSessionState, SessionCheckpointCleanupReport, SessionCheckpointCreateReport,
    SessionCheckpointError, SessionCheckpointErrorCode, SessionCheckpointListReport,
    SessionCheckpointReleaseReport, SessionCheckpointRestoreReport, SessionContextReuseCapability,
    SessionContextReuseMode, SessionContextReusePolicy, SessionContextResetReport,
    SessionExhaustion, SessionExhaustionReason, SessionMappingReleaseReport,
    SessionRecoveryAction, SessionRequestOutcome, SessionRequestRecord,
    SessionRequestRejection, SessionRequestRejectionCode, SessionResourceSample,
    EXECUTION_SESSION_SCHEMA_VERSION, SESSION_CHECKPOINT_SCHEMA_VERSION,
};
pub use bounded_generation::{
    analyze_logits, capture_generation_guard_snapshot, capture_generation_resource_snapshot,
    check_generation_resource_limits, check_generation_resource_limits_strict,
    summarize_generation_emissions, validate_decode_observation,
    validate_observation_progression, BoundedGenerationReport, BoundedGenerationRequest,
    CheckpointObservationPolicy, CheckpointObservationStats, ContextReusePolicy,
    GenerationCheckpointAbort, GenerationCheckpointAbortKind,
    GenerationContextDisposition, GenerationDecodeObservation, GenerationEmissionEvent,
    GenerationEmissionSource, GenerationEmissionSummary, GenerationExecutionMonitor,
    GenerationObservationError, GenerationObservationErrorKind, GenerationOutcome,
    GenerationPeakMetrics, GenerationResourceLimitBreach, GenerationResourceLimitBreachKind,
    GenerationResourceLimits, GenerationResourceObservation, GenerationResourceSnapshot,
    GenerationStopReason, LogitsAnalysis, ResourceObservationKind,
    BOUNDED_GENERATION_SCHEMA_VERSION,
};
pub use session_campaign::{
    run_bounded_session_campaign, SessionCampaignBoundedCpu, SessionCampaignComparison,
    SessionCampaignExpectation, SessionCampaignMappingReleaseEvent, SessionCampaignPlan,
    SessionCampaignReport, SessionCampaignRequestResult, SessionCampaignRequestSpec,
    SessionCampaignResetEvent, SESSION_CAMPAIGN_MAX_REQUESTS, SESSION_CAMPAIGN_SCHEMA_VERSION,
};
pub use n3_campaign::{
    run_n3_bounded_generation_campaign, N3CampaignComparison, N3CampaignExpectation,
    N3CampaignPlan, N3CampaignReport, N3CampaignRequestResult, N3CampaignRequestSpec,
    N3_CAMPAIGN_DEFAULT_MAX_FILE_BACKED_RESIDENT_BYTES, N3_CAMPAIGN_MAX_REQUESTS,
    N3_CAMPAIGN_MIN_HOST_AVAILABLE_BYTES, N3_CAMPAIGN_SCHEMA_VERSION,
};
pub use gpu_execution::{
    evaluate_gpu_execution_admission, gpu_model_geometry, host_resident_expert_patterns,
    host_resident_expert_tensor_names, observe_gpu_device_memory, open_gpu_runtime_for_device,
    project_gpu_offload, select_gpu_layers, validate_gpu_execution_plan,
    verify_host_resident_expert_residency, GpuDeviceMemoryObservation,
    GpuExecutionAdmissionDecision, GpuExecutionPolicy, GpuExecutionRejection,
    GpuExecutionRejectionCode, GpuExecutionResidencyReport, GpuExpertResidencyStrategy,
    GpuLayerSelectionMode,
    GpuHostResidentExpertResidencyReport, GpuLayerSelection, GpuModelGeometry,
    GpuMoeCachePriority, AdaptiveResidencyPolicy,
    GPU_EXECUTION_ADAPTIVE_HARD_MAX_PENDING_EXPERT_TRANSFERS,
    GPU_EXECUTION_ADAPTIVE_MAX_PENDING_EXPERT_TRANSFERS,
    GPU_EXECUTION_ADAPTIVE_MIN_PENDING_EXPERT_TRANSFERS, GPU_EXECUTION_DEFAULT_MOE_CACHE_BYTES,
    GPU_EXECUTION_DEFAULT_MOE_CACHE_CPU_SHARE, GPU_EXECUTION_SCHEMA_VERSION,
    GPU_EXECUTION_WORKING_SET_FIRST_MIN_NON_EXPERT_BPS,
    HOST_RESIDENT_MOE_CACHE_MAX_HOST_UBATCH_TOKENS,
};
pub use n3_experiment::{
    check_n3_resource_guard, capture_n3_resource_snapshot, run_n3_bounded_cpu_experiment,
    validate_n3_activation, N3DecodeObservation, N3DeterminismReport, N3ExperimentAuthorization,
    N3ExperimentInputMode, N3ExperimentReport, N3ExperimentRequest, N3ExperimentRun,
    N3ResourceSnapshot, N3StageSnapshot, N3_AVAILABLE_MEMORY_STOP_BYTES,
    N3_EXPERIMENT_SCHEMA_VERSION, N3_MAX_GENERATED_TOKENS, N3_MAX_PROMPT_TOKENS,
    N3_REQUIRED_BATCH_TOKENS, N3_REQUIRED_CONTEXT_TOKENS, N3_REQUIRED_SEQUENCE_MAX,
    N3_REQUIRED_THREADS, N3_REQUIRED_UBATCH_TOKENS, N3_TARGET_ARCHITECTURE,
    N3_TARGET_MODEL_FINGERPRINT,
};
pub mod telemetry;
pub mod validation;

use ramforge_core::{
    cache::BoundedCache, datasource::GgufDataSource, memory::MemoryBudget, GgufModel,
};

pub use crate::execution::{
    CapabilityState, DeviceCapabilities, DeviceInfo, DeviceKind, DeviceRegistry, DeviceSelection,
    DeviceSelectionError, ExecutionConfig, ExecutionConfigError, SelectedDevice,
};
pub use crate::streaming_overlap::{
    run_forward_overlap, OverlapForwardReport, OVERLAP_MODEL_SCHEMA_VERSION,
};
pub use crate::dynamic_expert::{
    open_dynamic_expert_bridge, verify_dynamic_bridge_model, DynamicExpertBridge,
    DynamicExpertBridgeSnapshot, DynamicExpertContextStateSnapshot, DynamicExpertError,
    DynamicExpertEvidenceSnapshot, DynamicExpertResourceObservationSnapshot,
    DynamicExpertResourceReport, DynamicExpertStats, DynamicExpertWindowReport,
    DYNAMIC_EXPERT_SCHEMA_VERSION,
};
pub use crate::cuda_dynamic_expert::{
    verify_cuda_dynamic_bridge_model, CudaDynamicExpertBridge, CudaDynamicExpertBridgeSnapshot,
    CudaDynamicExpertCallbackUploadDrainReport, CudaDynamicExpertCallbackUploadReport,
    CudaDynamicExpertCallbackUploadStage, CudaDynamicExpertError,
    CudaDynamicExpertEvidenceSnapshot, CudaDynamicExpertResidualState,
    CudaDynamicExpertResourceReport, CudaDynamicExpertStats,
    CudaDynamicExpertUploadCancellation, CudaDynamicExpertWindowReport,
    CudaDynamicNativeStateSnapshot, CudaExpertFallbackObservationSnapshot,
    CudaExpertFallbackTensorSnapshot, ProviderExpertTransferPolicy,
    CUDA_DYNAMIC_EXPERT_SCHEMA_VERSION,
};
pub use crate::cuda_external_experts::{
    CudaAsyncExpertAbandonmentReport, CudaAsyncExpertCancellationReport,
    CudaAsyncExpertLifecycleDiagnostics, CudaAsyncExpertTransferCancellationDisposition,
    CudaAsyncExpertTransferDrainReport, CudaAsyncExpertTransferGroupMemberReport,
    CudaAsyncExpertTransferGroupMemberState, CudaAsyncExpertTransferGroupPublishReport,
    CudaAsyncExpertTransferGroupReport, CudaAsyncExpertTransferGroupSpec,
    CudaAsyncExpertTransferGroupState, CudaAsyncExpertTransferGroupStats,
    CudaAsyncExpertTransferGroupsSnapshot, CudaAsyncExpertTransferLifecycleReport,
    CudaAsyncExpertTransferLifecycleStage, CudaAsyncExpertTransferReport,
    CudaAsyncExpertTransferSnapshot, CudaAsyncExpertTransferState, CudaAsyncExpertTransferStats,
    CudaAsyncExpertTransferSubmission, CudaAsyncExpertTransferSubmissionResult,
    CudaAsyncProviderAccountingSnapshot, CudaCancellationOutcome,
    CudaExternalExpertBindReport, CudaExternalExpertCleanupReport, CudaExternalExpertDrainReport,
    CudaExternalExpertError, CudaExternalExpertManager, CudaExternalExpertNativeStateSnapshot,
    CudaExternalExpertRegistrationReport, CudaExternalExpertReleaseReport,
    CudaExternalExpertResourceSnapshot, CudaExternalExpertResourceState, CudaExternalExpertSlice,
    CudaExternalExpertSnapshot, CudaExternalExpertStats, CudaExternalExpertTensorBindingSnapshot,
    CudaExternalExpertUnbindReport, CUDA_ASYNC_EXPERT_TRANSFER_SCHEMA_VERSION,
    CUDA_EXTERNAL_EXPERT_SCHEMA_VERSION, DEFAULT_MAX_ASYNC_EXPERT_GROUPS,
    DEFAULT_MAX_ASYNC_EXPERT_STAGING_BYTES, DEFAULT_MAX_ASYNC_EXPERT_TRANSFERS,
    MAX_ASYNC_EXPERT_GROUP_HISTORY, MAX_ASYNC_EXPERT_TRANSFER_HISTORY,
};
pub use crate::expert_boundary::{
    open_expert_boundary, verify_bridge_model, ExpertBoundaryBridge, ExpertBoundaryError,
    ExpertBoundaryStats, StaticExpertBinding, StaticExpertPlacementReport,
    EXPERT_BOUNDARY_SCHEMA_VERSION,
};
pub use crate::expert_cache::{
    expert_model_id, generate_deterministic_trace, generate_deterministic_trace_for_layers,
    run_expert_trace, AsyncExpertWindowLoad, AsyncPrefetchResult, AsyncPrefetchSubmission,
    DemandProvenance,
    ExpertCacheCloseReport, ExpertCacheConfig, ExpertCacheEntry, ExpertCacheError,
    ExpertCacheManager, ExpertCacheSnapshot, ExpertCacheStats, ExpertCatalog, ExpertDemand,
    ExpertId, ExpertLayerCatalog, ExpertResidencyState, ExpertTrace, ExpertTraceReport,
    ExpertTraceRunOptions, ExpertWindowCompletion, ExpertWindowReport, ExpertWindowToken,
    ExpertWorkloadKind, PrefetchCandidate, PrefetchConfig, PrefetchPolicy, PrefetchRunReport,
    PrefetchStats, TraceOrigin, TraceStorageIo, EXPERT_CACHE_SCHEMA_VERSION,
    MAX_PREFETCH_HISTORY_WINDOWS, MAX_TRACE_WINDOWS,
};
pub use crate::async_bench::{
    run_async_expert_benchmark, run_async_weight_benchmark, AsyncDedupSummary,
    AsyncExpertBenchmarkInput, AsyncExpertBenchmarkReport, AsyncExpertScenario, AsyncLoadMode,
    AsyncRequestSummary, AsyncWeightBenchmarkReport, LatencyDistribution,
    ASYNC_BENCH_SCHEMA_VERSION, MAX_REPORT_REQUESTS,
};
pub use crate::async_streaming::{
    AsyncLoadCompletion, AsyncLoadOptions, AsyncRequestState, AsyncShutdownReport,
    AsyncStreamingConfig, AsyncStreamingStats, AsyncWeightRuntime, LoadPriority, WeightLoadTicket,
    ASYNC_STREAMING_SCHEMA_VERSION,
};
pub use crate::paged_kv::{
    KvAccountingCheck, KvAppendReport, KvBlock, KvBlockId, KvBlockLayout, KvBlockTable,
    KvCacheConfig, KvCacheManager, KvCacheSnapshot, KvCacheStats, KvContextId, KvError,
    KvEvictionPolicy, KvForkReport, KvLayerRange, KvLayerToken, KvPositionMapping, KvPrefixId,
    KvPrefixInfo, KvPrefixReleaseReport, KvReclaimReport, KvReleaseReport, KvSequence,
    KvSequenceId, KvShutdownReport, KvTokenData, KvTruncateReport, PAGED_KV_SCHEMA_VERSION,
};
pub use crate::paged_kv_bench::{
    run_paged_kv_benchmark, PagedKvBenchError, PagedKvBenchmarkInput, PagedKvBenchmarkReport,
    PagedKvContiguousComparison, PagedKvMeasurement, PagedKvPressureDetails, PagedKvPressureSource,
    PagedKvScenario, PAGED_KV_BENCH_SCHEMA_VERSION,
};
pub use crate::native_kv_state::{
    NativeKvContextKey, NativeKvExportReservation, NativeKvStateAccountingCheck,
    NativeKvStateCache, NativeKvStateConfig, NativeKvStateEntryInfo, NativeKvStateError,
    NativeKvStateId, NativeKvStateLease, NativeKvStateReclaimReport,
    NativeKvStateReleaseReport, NativeKvStateRestoreReport, NativeKvStateShutdownReport,
    NativeKvStateSnapshot, NativeKvStateStats, NativeKvStateStoreReport,
    NATIVE_KV_STATE_SCHEMA_VERSION,
};
pub use crate::native_kv_state_bench::{
    run_native_kv_state_benchmark, NativeKvStateBenchError, NativeKvStateBenchmarkInput,
    NativeKvStateBenchmarkReport, NativeKvStateComparison,
    NATIVE_KV_STATE_BENCH_SCHEMA_VERSION,
};
pub use crate::native_execution_bench::{
    run_native_execution_benchmark, NativeExecutionBenchError, NativeExecutionBenchmarkInput,
    NativeExecutionBenchmarkReport, NativeExecutionBindingSummary,
    NativeExecutionCancellationSummary, NativeExecutionFailureSummary,
    NativeExecutionGenerationSummary, NativeExecutionLifecycleSummary,
    NativeExecutionRunSummary, NATIVE_EXECUTION_BENCH_SCHEMA_VERSION,
};
pub use crate::shared_budget::{
    BudgetCategory, BudgetCategoryUsage, SharedBudgetError, SharedBudgetSnapshot,
    SharedMemoryBudget, SHARED_BUDGET_SCHEMA_VERSION,
};
pub use crate::cuda_paged_kv::{
    diagnose_model_compatibility, kv_cache_type_to_dtype, layout_for_model,
    validate_model_metadata_binding, validate_model_preflight, CudaPagedKvAttachment,
    CudaPagedKvBlockObservationSnapshot, CudaPagedKvBlockSnapshot, CudaPagedKvBlockState,
    CudaPagedKvCleanupReport, CudaPagedKvCompatibilityCode, CudaPagedKvCompatibilityDiagnostic,
    CudaPagedKvConfig, CudaPagedKvConsistencyCheck, CudaPagedKvCopyObservationSnapshot,
    CudaPagedKvCopyReport, CudaPagedKvCowCapability, CudaPagedKvCowReport, CudaPagedKvError,
    CudaPagedKvEvictionPolicy, CudaPagedKvEvictionReport, CudaPagedKvEvictionSkip,
    CudaPagedKvLayoutSnapshot, CudaPagedKvLogicalBlockBinding, CudaPagedKvManager,
    CudaPagedKvMirrorIntegritySnapshot, CudaPagedKvMutationIntegritySnapshot,
    CudaPagedKvNativeStateSnapshot, CudaPagedKvOperationSafety, CudaPagedKvPendingReleaseReport,
    CudaPagedKvPendingCopySnapshot, CudaPagedKvPoolCounters, CudaPagedKvPoolCounts,
    CudaPagedKvReleaseCompletionSnapshot, CudaPagedKvRetirementSnapshot,
    CudaPagedKvSequenceReleaseReport, CudaPagedKvSequenceSnapshot, CudaPagedKvSnapshot,
    LogitProbeReport, LogitProbeStep, NativeStreamingObservationSnapshot,
    NativeStreamingStateSnapshot, CUDA_PAGED_KV_CONTRACT_VERSION,
    CUDA_PAGED_KV_DIAGNOSTIC_SCHEMA_VERSION, CUDA_PAGED_KV_PROVIDER_BYTE_TRANSACTION_CONTRACT_VERSION,
    CUDA_PAGED_KV_PROVIDER_EXPERT_GROUP_ATOMICITY_CONTRACT_VERSION,
    CUDA_PAGED_KV_PROVIDER_FORK_CONTRACT_VERSION,
    CUDA_PAGED_KV_PROVIDER_MUTATION_INTEGRITY_CONTRACT_VERSION, CUDA_PAGED_KV_SCHEMA_VERSION,
    CUDA_PAGED_KV_SUPPORTED_ARCHITECTURES,
};
pub use crate::cuda_paged_kv_bench::{
    cuda_paged_kv_benchmark_plan, cuda_paged_kv_benchmark_plan_with_sequence_max,
    run_cuda_paged_kv_benchmark, run_cuda_paged_kv_m2_benchmark, CudaPagedKvBenchError,
    CudaPagedKvBenchmarkInput, CudaPagedKvBenchmarkReport,
    CudaPagedKvM2BaselineEvidence, CudaPagedKvM2BenchmarkReport, CudaPagedKvM2BudgetFailureEvidence,
    CudaPagedKvM2CowEvidence, CudaPagedKvM2EvictionEvidence, CudaPagedKvM2MultiSequenceEvidence,
    CudaPagedKvM2ReuseEvidence, CorruptionEvidence, HostBudgetEvidence, LogitProbeSummary,
    ModelMetadataEvidence, NativeCounterEvidence, OutputEvidence, ProbeStepSummary, RemapEvidence,
    StepParityEvidence, CUDA_PAGED_KV_BENCH_SCHEMA_VERSION, CUDA_PAGED_KV_M2_BENCH_SCHEMA_VERSION,
};
pub use crate::bounded_cpu::{
    effective_bounded_cpu_requirements, evaluate_bounded_cpu_admission,
    validate_bounded_cpu_effective_configuration, verify_bounded_cpu_tensor_residency,
    BoundedCpuAdmissionDecision, BoundedCpuAdmissionOutcome, BoundedCpuComponent,
    BoundedCpuEffectiveConfiguration, BoundedCpuMemoryClass, BoundedCpuPolicy, BoundedCpuRejection,
    BoundedCpuRejectionCode, BoundedCpuRequest, BoundedCpuResidencyReport,
    BOUNDED_CPU_DEFAULT_HEADROOM_BYTES, BOUNDED_CPU_DEFAULT_MAX_CONTEXT_TOKENS,
    BOUNDED_CPU_DEFAULT_MAX_HOST_UTILIZATION_BPS, BOUNDED_CPU_DEFAULT_MAX_SEQUENCES,
    BOUNDED_CPU_SCHEMA_VERSION,
};
pub use crate::budget_coordination::{
    BudgetCoordinationError, BudgetCoordinator, DeviceBudgetView, HostBudgetEntry,
    HostBudgetMetricSupport, HostBudgetView, HostDeviceBudgetSnapshot,
    BUDGET_COORDINATION_SCHEMA_VERSION,
};
pub use crate::device_budget::{
    DeviceBudgetAccountingCheck, DeviceBudgetAuditEvent, DeviceBudgetEntry, DeviceBudgetError,
    DeviceBudgetSnapshot, DeviceBudgetTransitionKind, DeviceMemoryBudget, DeviceReservationState,
    DEVICE_BUDGET_AUDIT_CAPACITY, DEVICE_BUDGET_SCHEMA_VERSION,
};
pub use crate::gpu_admission::{
    evaluate_gpu_paged_kv_admission, reject_admission_without_runtime, GpuAdmissionContext,
    GpuAdmissionCowBlock, GpuAdmissionDecision, GpuAdmissionOperation, GpuAdmissionRejection,
    GpuAdmissionRejectionCode, GpuAdmissionSequenceState, GpuAdmissionSnapshot,
    GpuAdmissionState, GpuPagedKvAdmissionRequest, GPU_ADMISSION_SCHEMA_VERSION,
};
pub use crate::gpu_operational::{
    assess_cuda_paged_kv_capacity, assess_cuda_paged_kv_capacity_with_geometry,
    inspect_cuda_paged_kv_readiness, orchestrate_paged_kv_cleanup,
    CudaPagedKvCapacityAssessment, CudaPagedKvCapacityCode, CudaPagedKvCapacityInformation,
    CudaPagedKvReadinessReport, GpuCapabilityAssessment, GpuCleanupFailure, GpuCleanupStage,
    GpuDeviceReadiness, GpuOperationalError, GpuOperationalFault, GpuOperationalSnapshot,
    GpuOperationalState, GpuOperationalTracker, GpuOperationalTransition,
    GpuOperationalTrigger, GpuReadinessInspectionError, GpuRecoveryOutcome,
    GPU_OPERATIONAL_HISTORY_CAPACITY, GPU_OPERATIONAL_SCHEMA_VERSION,
};
pub use crate::gpu_runtime::{
    discover_r12_gpu, loaded_cuda_library_paths, GpuAdapterError, GpuDeviceCapabilitiesSnapshot,
    GpuDeviceSnapshot, GpuMemorySnapshot, GpuRuntimeStatsSnapshot, R12CapabilityState,
    R12GpuDiscoveryReport, R12GpuRuntime, R12GpuRuntimeReport, R12PagedKvProbeResult,
    R12_4_FORGECORE_REV, R12_4_NATIVE_SERIES_CHANGED_FILES, R12_4_NATIVE_SERIES_MANIFEST_SHA256,
    R12_4_NATIVE_SERIES_PATCHES, R12_4_NATIVE_UPSTREAM_PIN,
    R12_4_REFERENCE_CUDA_ARTIFACT_SHA256, R12_GPU_ADAPTER_SCHEMA_VERSION,
    R12_NATIVE_REQUIRED_PROCS,
};
pub use crate::weight_streaming::{
    resolve_weight_unit, weight_tier_boundaries, ResidentWeightSegment, ResidentWeightUnit,
    WeightLoadReport, WeightReadMember, WeightReadPlan, WeightReadRange, WeightResidencyEntry,
    WeightResidencyState, WeightSegment, WeightStreamingConfig, WeightStreamingError,
    WeightStreamingManager, WeightStreamingSnapshot, WeightStreamingStats, WeightTier,
    WeightTierBoundary, WeightUnitId, WeightUnitPlan, WEIGHT_STREAMING_SCHEMA_VERSION,
};
pub use crate::forgecore::{
    ForgeCoreAdapterError, ForgeCoreContextConfiguration, ForgeCoreContextOptions,
    ForgeCoreContinuousStep, ForgeCoreLogits, ForgeCoreModel, ForgeCoreModelMetadata,
    ForgeCoreModelOptions, ForgeCoreSession, ForgeCoreTokenizerInfo, ProviderSafetyObservation,
    provider_process_safety_observation,
};
pub use forge_core::{
    ExpertBindOutcome, ExpertBindingInfo, ExpertBoundaryEvent, ExpertBoundaryEventKind,
    ExpertBoundarySummary, ExpertDemandHandler, ExpertDemandRequest, ExpertLifecycleState,
    ExpertPlacement, ExpertReleaseRequest, ExpertRoutingObservation, ExpertRoutingOptions,
    ExpertRoutingSummary, ExpertSlice, ExpertSliceId, ExpertTensorInfo, ExpertTensorKind,
    ExpertWindowOutcome, ModelExpertInfo, NodeDispatchBackend, NodeDispatchEvent,
    NodeDispatchOptions, NodeDispatchSource, NodeDispatchSummary, NodeSamplingStrategy,
    GpuOperationObservation, GpuOperationSafetyState, GpuPagedKvMirrorCoherence,
    GpuPagedKvMirrorIntegrityObservation, MemoryMutationIntegrityObservation,
    MemoryMutationPolicy, PageReleaseResult, PageSample, PageSampleStatus, SeqState, State,
    GpuPagedKvScratchObservation, TensorMappingInfo, CUDA_PAGED_KV_BYTE_TRANSACTION_CONTRACT_VERSION,
    CUDA_PAGED_KV_POPULATED_FORK_CONTRACT_VERSION,
    CUDA_PAGED_KV_PRESSURE_RECLAMATION_CONTRACT_VERSION,
    CUDA_PAGED_KV_SCRATCH_POOL_CONTRACT_VERSION, NATIVE_EXPERT_GROUP_ATOMICITY_CONTRACT_VERSION,
    PAGED_KV_MUTATION_INTEGRITY_CONTRACT_VERSION, MAX_NODE_DISPATCH_EVENTS,
};
pub use cooperative::{
    assess_cooperative, ActivityVerdict, CooperativeEvidence, COOPERATIVE_EVIDENCE_SCHEMA_VERSION,
};
pub use benchmark_runner::{
    run_benchmark, BenchmarkConfig, BenchmarkReport, BenchmarkRun, CpuUtilization,
    BENCHMARK_SCHEMA_VERSION,
};
pub use context_config::{ContextConfig, FlashAttentionMode, KvCacheType};
pub use dense_residency::{decide_dense_residency, DenseResidencyDecision};
pub use capacity::{expert_accounting, ExpertAccounting};
pub use calibration_compatibility::{
    CalibrationCompatibility, CompatibilityClass, CompatibilityTarget, DimensionResult,
    DimensionStatus, EvidenceUse, CALIBRATION_COMPATIBILITY_SCHEMA_VERSION,
    MAX_CALIBRATION_AGE_MS,
};
pub use execution_candidate::{
    candidate_plans, compare_plans, compare_plans_with_calibration, compare_plans_with_evidence,
    evaluate_plan, evaluate_plan_with_calibration, CandidateRequest, ExecutionPlanCandidate,
    Feasibility, MappingStrategy, PlanBackend, PlanComparison, PlanEvaluation, PlanProfile,
    PlanReason, EXECUTION_CANDIDATE_SCHEMA_VERSION,
};
pub use machine_profile::{
    collect_gpu_inventory, collect_machine_profile, collect_storage_devices, BackendInventory,
    CpuRuntimeSettings, Freshness, GpuClass, GpuDeviceProfile, GpuTelemetry, MachineProfile,
    MachineProfileConfig, ObservationState, Observed, PcieLinkProfile, Provenance,
    RegisteredBackend, StorageBenchmarkConfig, StorageDeviceProfile, StoragePartitionProfile,
    StorageProfile, StorageTransport, GPU_INVENTORY_SCHEMA_VERSION, MACHINE_PROFILE_SCHEMA_VERSION,
    STORAGE_INVENTORY_SCHEMA_VERSION,
};
pub use forge_core::staging;
pub use gpu_observability::{
    collect_observability, BufferObservation, CounterObservation, DeviceObservation,
    GpuObservability, LayerStorageObservation, MemoryObservation, MemoryObservationState,
    ObservationScope, ObservationSource, StagingCounters, StagingObservation, StagingState,
    TransferObservation, GPU_OBSERVABILITY_SCHEMA_VERSION,
};
pub use memory_hierarchy::{
    build_memory_hierarchy, build_placement_model, build_placement_model_for_plan,
    evaluate_hierarchy_feasibility, ComponentPlacement, DeviceMemory, HierarchyFeasibility,
    MemoryCategory, MemoryCategoryObservation, MemoryHierarchy, ObservationQuality, PlacementModel,
    PlacementState, MEMORY_HIERARCHY_SCHEMA_VERSION,
};
pub use model_architecture::{inspect_architecture, ArchitectureKind, ModelArchitecture};
pub use multi_gpu::{
    normalized_split, plan_multi_gpu, GpuAssignment, MultiGpuPlan, MultiGpuSplitMode,
    MULTI_GPU_PLAN_SCHEMA_VERSION,
};
pub use moe_routing::{
    aggregate_routing, expert_byte_ranges, expert_layout, plan_expert_residency, ExpertByteRange,
    ExpertLayerLayout, ExpertLayout, ExpertResidencyPolicy, HotExpert, LayerRoutingReport,
    PrefetchAssessment, ResidencySimulation, RoutingAggregate, RoutingObservationRecord,
    SimulationPolicy, EXPERT_POLICY_SCHEMA_VERSION, MOE_ROUTING_SCHEMA_VERSION,
};
pub use model_storage::{
    assess_storage, copy_model_verified, CopyReport, DestinationAssessment, StorageRecommendation,
    MODEL_STORAGE_SCHEMA_VERSION,
};
pub use model_requirements::{
    model_file_fingerprint, model_requirements, ModelRequirementConfig, ModelRequirements,
    RequirementBytes, RequirementCertainty, MODEL_REQUIREMENTS_SCHEMA_VERSION,
};
pub use optimization_loop::{
    run_profile_optimization, OptimizationConfig, OptimizationRecommendation, OptimizationReport,
    ProfileMeasurement, OPTIMIZATION_SCHEMA_VERSION,
};
pub use observation_contract::{
    provenance_for_status, ContractError, DispatchEvidence, ObservationProvenance,
    ObservationStrategy, PageAccount, SchedulerObservation, SourceAttribution,
    MAX_CONTRACT_DISPATCHES, SCHEDULER_OBSERVATION_SCHEMA_VERSION,
};
pub use orchestration::{
    OrchestratedRuntime, OrchestrationError, OrchestrationRequest, PlanningSession,
    RuntimeOrchestrator,
};
pub use plan::{plan_model, PlanResult};
pub use plan_compiler::{PlanCompilationContext, PlanCompilationError, PlanCompiler};
pub use plan_persistence::{
    PersistedExecutionPlan, PersistedPlanCompatibilityContext, PersistedPlanValidationError,
    PlanCompatibilityReason, PlanCompatibilityReport, PlanPersistenceError,
    PERSISTED_EXECUTION_PLAN_SCHEMA_VERSION,
};
pub use residency_plan::{
    plan_residency, refine_tier_for_device, tier_from_storage_kind, DataState, ResidencyAdmission,
    ResidencyPlan, TierAllocation, TierKind, RESIDENCY_PLAN_SCHEMA_VERSION,
};
pub use ramforge_core::{
    CacheError, CacheStats, DataSourceError, GgufError, MemoryError, ParseSizeError,
};
pub use runtime_calibration::{
    build_attribution, build_calibration, CalibrationEvidence, EstimateComparison, MachineIdentity,
    ModelIdentity, ObservationConditions, RuntimeCalibration, RuntimeConfiguration,
    KV_TYPE_SOURCE_ADAPTER_DEFAULT, RUNTIME_CALIBRATION_SCHEMA_VERSION,
};
pub use runtime_measurement::{
    capture_snapshot, BackendMemorySnapshot, LifecycleDeltas, LifecycleRecorder, LifecycleStage,
    MemoryComponent, ModelMappingMemory, ProcessMemorySnapshot, RuntimeAttribution,
    RuntimeSnapshot, SystemMemorySnapshot, MAX_RUNTIME_SNAPSHOTS,
};
pub use inference_service::{
    BatchedGenerationOutput, BatchedGenerationReport, BatchedGenerationRequest,
    BoundedCpuServiceContract, ContinuousGenerationInput, ContinuousGenerationRequest,
    CudaPagedKvDiagnosticsSnapshot, CudaPagedKvRecoveryReport, CudaPagedKvSequenceReply,
    GenerationControls, GenerationOptions, GenerationReport, GenerationStats, InferenceService,
    PipelineCommitReport,
    SequenceGenerationOutput, SequenceGenerationReport, SequenceProbeOutput, SequenceProbeReport,
    ServiceCapabilities, ServiceContextLifetime, ServiceError, ServiceModelLifetime, ServiceState,
    ServiceStatus, ServiceUnloadReport, StagedLayerStatus, StagingLifecycleStatus,
    TokenGenerationOptions, INFERENCE_SERVICE_API_VERSION,
};
pub use request_scheduler::{
    bounded_execution_work_units, RequestResourceDemand, RequestScheduler,
    RequestSchedulerConfig, RequestSchedulerCounters, RequestSchedulerPolicy,
    RequestSchedulerResourcePolicy, RequestSchedulerStatus, ScheduledRequestRecord,
    ScheduledRequestResource, ScheduledRequestState, ScheduledRequestSummary,
    ScheduledExecutionResult, SchedulerCancelError, SchedulerCancelOutcome,
    SchedulerConfigureError, SchedulerFairnessGroupSummary,
    SchedulerResourceContext, SchedulerResourceCounters, SchedulerResourceDecision,
    SchedulerResourceDecisionCode, SchedulerResourceDeviceContext,
    SchedulerResourceDomainObservation, SchedulerResourceObservation,
    SchedulerResourceReservationState, SchedulerResourceSummary, SchedulerSelectionOutcome,
    SchedulerSubmitError, DEFAULT_SCHEDULER_MAX_HISTORY, DEFAULT_SCHEDULER_MAX_QUEUE,
    DEFAULT_SCHEDULER_RESOURCE_OBSERVATION_MAX_AGE_MS, MAX_SCHEDULER_FAIRNESS_KEY_BYTES,
    MAX_SCHEDULER_MAX_HISTORY, MAX_SCHEDULER_MAX_QUEUE, REQUEST_SCHEDULER_SCHEMA_VERSION,
    SCHEDULER_RESOURCE_SCHEMA_VERSION,
};
pub use service_server::{serve_stdio, ServiceServerError};
pub use host_staging::{
    HostStagingMode, HostStagingReport, PinnedPool, PooledPinnedStats, ReadBatching,
};
pub use hw_calibration::{
    default_calibration_path, run_calibration, CalibrationIdentity, CalibrationRecord,
    CalibrationStatus, HW_CALIBRATION_SCHEMA_VERSION,
};
pub use residency_prediction::{
    PredictionConfidence, PredictionStatus, PredictionStrategy, ResidencyPrediction,
    TransitionPredictor,
};
pub use scheduler_policy::{
    AdaptiveController, DecisionConfidence, DecisionContext, StrategyDecision, TransferStrategy,
};
pub use speculative::{
    draft_vocabulary_compatible, generate_speculative, SpeculativeConfig, SpeculativeOutput,
    SpeculativeRound, SpeculativeStats,
};
pub use staging_plan::{
    SelectionPolicy, StagingLayerPlan, StagingPlan, StagingPlanState, StagingRequest,
    DEFAULT_STAGING_SAFETY_MARGIN_BYTES, STAGING_PLAN_SCHEMA_VERSION,
};
pub use runtime_plan::{
    CustomRuntimeRequest, EffectiveRuntimeConfig, ExecutionMode, FieldStatus, PlanField,
    RuntimePlan, RuntimeProfileKind, RUNTIME_PLAN_SCHEMA_VERSION,
};
pub use runtime_config::{RuntimeConfig, RuntimeConfigError, RuntimeExecutionDevice};

/// Basic raw-tensor cache runtime retained as a public utility.
///
/// This is separate from `InferenceEngine` and its generation-local,
/// decoded-layer cache; it is not the model execution planner.
#[derive(Debug)]
pub struct Runtime {
    pub data_source: GgufDataSource,
    pub budget: MemoryBudget,
    pub cache: BoundedCache,
}

impl Runtime {
    fn copy_returned_bytes(data: &[u8], name: &str) -> Result<Vec<u8>, DataSourceError> {
        let mut returned = Vec::new();
        returned.try_reserve_exact(data.len()).map_err(|error| {
            DataSourceError::General(format!(
                "failed to reserve compatibility tensor copy '{}': {}",
                name, error
            ))
        })?;
        returned.extend_from_slice(data);
        Ok(returned)
    }

    pub fn new<P: AsRef<std::path::Path>>(
        model_path: P,
        ram_budget_bytes: u64,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let data_source = GgufDataSource::open(&model_path)?;
        let budget = MemoryBudget::new(ram_budget_bytes)?;

        // The cache capacity is a hard bound; its contents are charged to the
        // budget per entry via `insert_budgeted` – no double-counted capacity
        // pre-reservation. Keep the 80% policy in integer arithmetic so a
        // byte-size conversion cannot silently round or overflow.
        let cache_capacity_80 = (ram_budget_bytes / 5)
            .checked_mul(4)
            .and_then(|base| base.checked_add((ram_budget_bytes % 5) * 4 / 5))
            .ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "cache capacity arithmetic overflow",
                )
            })?;
        let cache_headroom = ram_budget_bytes.saturating_sub(1024 * 1024);
        let cache_capacity = cache_capacity_80
            .max(1024 * 1024)
            .min(cache_headroom);
        let cache = BoundedCache::new(cache_capacity)?;

        Ok(Self {
            data_source,
            budget,
            cache,
        })
    }

    /// Read a tensor, using the raw cache when possible.
    ///
    /// This compatibility API returns a caller-owned `Vec` clone. The cache
    /// charge covers only the cached copy and is not retained for the returned
    /// buffer; managed inference paths use caller-owned buffers with an
    /// enclosing charge instead.
    pub fn get_tensor(&mut self, name: &str) -> Result<Vec<u8>, DataSourceError> {
        if let Some(data) = self.cache.get(name) {
            return Self::copy_returned_bytes(data, name);
        }
        let file_bytes = self
            .data_source
            .get_descriptor(name)?
            .byte_length
            .ok_or_else(|| {
                DataSourceError::General(format!(
                    "cannot cache tensor '{}': byte length is unknown",
                    name
                ))
            })?;
        // The builder runs only after the cache charge is live. If the entry is
        // too large or the budget cannot fit it, read once as an explicitly
        // unmanaged compatibility fallback.
        let data_source = &self.data_source;
        let cache = &mut self.cache;
        let budget = &mut self.budget;
        let insertion = cache.insert_budgeted_with(
            budget,
            name.to_string(),
            file_bytes,
            || {
                data_source
                    .read_tensor(name)
                    .map_err(|error| ramforge_core::CacheError::General(error.to_string()))
            },
        );
        match insertion {
            Ok(true) => {
                let data = cache.get(name).ok_or_else(|| {
                    DataSourceError::General(format!(
                        "cache reported insertion for '{}' but the entry was missing",
                        name
                    ))
                })?;
                Self::copy_returned_bytes(data, name)
            },
            Ok(false) | Err(ramforge_core::CacheError::TooLarge { .. }) => data_source.read_tensor(name),
            Err(error) => Err(DataSourceError::General(format!(
                "cache insert failed: {}",
                error
            ))),
        }
    }

    pub fn model(&self) -> &GgufModel {
        self.data_source.model()
    }

    pub fn cache_stats(&self) -> CacheStats {
        self.cache.stats()
    }
}
