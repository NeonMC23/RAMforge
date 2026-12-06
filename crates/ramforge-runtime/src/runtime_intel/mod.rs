//! R7-R9 unified runtime intelligence: scheduling, residency and I/O.

pub mod io;
pub mod registry;
pub mod residency;
pub mod scheduler;
pub mod streaming;
pub mod unified;

pub use io::{
    plan_io_pipeline, plan_oversized, run_read_pipeline, IoObjective, IoPipelinePlan,
    LayerWorkingSet, ModelWorkingSet, OversizedPlan, OversizedPlanInput, ReadPipelineConfig,
    ReadPipelineReport, ResidencyStrategy, StorageClass, StorageDescriptor, StrategyCandidate,
    StreamingPolicy, IO_SCHEMA_VERSION,
};
pub use registry::{
    IoRunRecord, RequestRunSummary, ResidencyPlanRecord, ResidencyRunRecord, RuntimeRegistry,
    SchedulerRunRecord, MAX_IO_RUNS, MAX_RESIDENCY_PLANS, MAX_RESIDENCY_RUNS, MAX_SCHEDULER_RUNS,
    RUNTIME_REGISTRY_SCHEMA_VERSION,
};
pub use residency::{
    moe_residency_advice, CapabilityContract, CapabilityMatrix, CapabilityStatus,
    DecisionConfidence, MemoryTier, MoeResidencyAdvice, ResidencyAction, ResidencyDecision,
    ResidencyObjective, ResidencyOperation, ResidencyPlan, ResidencyPlanner, ResidencyState,
    ResourceDescriptor, ResourceKind, TierPlanSummary, TierState, TransitionLedger,
    TransitionRecord, RESIDENCY_SCHEMA_VERSION,
};
pub use scheduler::{
    AdmissionDecision, AdmissionSnapshot, BatchOutcome, BatchPlan, DualAdmission, DualBudgetLimits,
    RequestRecord, RequestSpec, RequestState, Scheduler, SchedulerConfig, SchedulerPolicy,
    StateChange, SCHEDULER_SCHEMA_VERSION,
};
pub use streaming::{
    access_mechanisms, movement_matrix, plan_legacy_layer_streaming, run_overlap_pipeline,
    run_overlap_pipeline_controlled, streaming_policies, AccessMechanism, AccessMechanismInfo,
    LayerStreamRange, MovementRow, MovementSupport, OutOfCoreEvidence, OverlapConfig, OverlapMode,
    OverlapReport, PolicyStatus, StreamingPlan, StreamingPolicyInfo, STREAMING_SCHEMA_VERSION,
};
pub use unified::{UnifiedPlan, UnifiedPlanner, UNIFIED_SCHEMA_VERSION};
