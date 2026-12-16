//! R7-R9 unified runtime intelligence: scheduling, residency and I/O.

pub mod adaptation;
pub mod candidate_gen;
pub mod capability_model;
pub mod continuous;
pub mod controller;
pub mod events;
pub mod feedback;
pub mod io;
pub mod operations;
pub mod optimization;
pub mod proposal;
pub mod reconciliation;
pub mod registry;
pub mod residency;
pub mod resource_model;
pub mod scheduler;
pub mod session_transition;
pub mod shadow_planner;
pub mod streaming;
pub mod supervisor;
pub mod transition;
pub mod unified;

pub use adaptation::{
    adaptation_operation_baseline, begin_adaptation_operation, execute_adaptation,
    finish_adaptation_operation, parameter_mutability_inventory, record_adaptation_operation,
    restore_config_version, validate_live_transition, AdaptationBundle, AdaptationChange,
    AdaptationConfig, AdaptationOutcome, AdaptationOutcomeState, ConfigMutability, ConfigStore,
    ParameterMutability, VersionedAdaptationConfig, ADAPTATION_SCHEMA_VERSION,
};
pub use candidate_gen::{
    arbitrate_candidates, generate_runtime_candidates, signature_of, CandidateGenerationReport,
    CandidatePolicy, ExperimentMemory, ExperimentRecord, GeneratedCandidate, WorkloadSignal,
    CANDIDATE_SCHEMA_VERSION,
};
pub use capability_model::{
    CapabilityCheck, CapabilityContract as OperationCapabilityContract, CapabilityOperation,
    CapabilityRegistry, CapabilityScope, CapabilityStatus as OperationCapabilityStatus,
    CAPABILITY_SCHEMA_VERSION,
};
pub use continuous::{
    evaluate_stage_calibration, run_continuous_session, ContinuousConfig, ContinuousEngine,
    ContinuousGepGate, StageCalibrationRecord, StageCalibrationReport,
    ContinuousIteration,
    ContinuousObservation, ContinuousReconciliation, ContinuousRequest, ContinuousRequestOutcome,
    ContinuousRequestState, ContinuousRunInput, ContinuousSessionReport, ContinuousStep,
    ContinuousStepOutput, ContinuousTotals, CONTINUOUS_SCHEMA_VERSION,
};
pub use events::{
    decide_replan, EventPushOutcome, EventQueueStats, ReplanAction, ReplanBoundary, ReplanRecord,
    RuntimeEvent, RuntimeEventKind, RuntimeEventQueue, EVENT_SCHEMA_VERSION,
};
pub use controller::{
    ControllerEvaluation, ControllerObservation, ControllerQuality, ControllerReconciliation,
    ControllerRequest, ControllerRun, ControllerState, ControllerTransition, ExecutionController,
    ReconciliationCheck, ReconciliationStatus, CONTROLLER_SCHEMA_VERSION,
};
pub use feedback::{
    evaluate_feedback, record_promotion, record_rollback, FeedbackDecision, FeedbackObservation,
    FeedbackPolicy, FeedbackState, FeedbackVerdict, FEEDBACK_SCHEMA_VERSION,
};
pub use operations::{
    load_registry_snapshot, save_registry_snapshot, save_registry_snapshot_with_hook,
    GlobalOperationRecord,
    GlobalOperationRegistry, GlobalOperationState, OperationRegistryManifest,
    OperationRegistrySnapshot, OPERATION_SCHEMA_VERSION,
};
pub use optimization::{
    arbitrate_optimization_proposals, candidate_signature, classify_workload_compatibility,
    continuous_identity, correction_scope,
    evaluate_interaction,
    evaluate_objectives, evaluate_optimization, evaluate_recovery, generate_candidates,
    parameter_descriptors, validate_prediction_history,
    update_correction, CandidateBudget, CandidateProposal, ComponentExperiment,
    ConfigurationStatus, ContinuousConfigSummary, ContinuousRunSummary, ContinuousWorkloadKey,
    HardConstraintResult,
    InteractionResult, ObjectiveSummary, OptimizationCandidate, OptimizationDecision,
    OptimizationArbitration, OptimizationArbitrationSnapshot, OptimizationConflict,
    OptimizationDecisionRecord, OptimizationExperiment, OptimizationGuards,
    OptimizationParameter, OptimizationPolicy, OptimizationProposal, OptimizationRegistry,
    OptimizationVerdict, ParameterChange, ParameterDescriptor, ParetoStatus, PredictedInterval,
    PredictionComparison, PredictionCorrection, PredictionValidationReport,
    PromotedContinuousConfig, QualitySummary, RecoveryDecision, RecoveryEvaluation,
    RecoveryJournalRecord, RecoveryPolicy, RegressionSignal, RejectedCandidate, RollbackRecord,
    RollbackState, RuntimeConfigValues, ValidationMetricReport, VersionedConfiguration,
    WorkloadCompatibility, WorkloadCompatibilityClass, OPTIMIZATION_SCHEMA_VERSION,
};
pub use proposal::{
    ActionKind, AutonomyClass, AutonomyPolicy, CapabilityRequirement, PlannerKind, PlannerProposal,
    PredictionRef, ProposalMetrics, ProposalStatus, ProposedAction, QualityRequirement,
    QualityStatus, Reversibility, AUTONOMY_POLICY_SCHEMA_VERSION, PROPOSAL_SCHEMA_VERSION,
};
pub use resource_model::{
    aggregate_requirements, check_capacity, AccountingMode, AggregatedRequirements, CapacityCheck,
    DomainCapacity, DomainUsage, LifetimeClass, MeasurementBasis, MemoryDomain,
    ObservationIdentity, ObservationPhase, Reservation, ReservationId, ReservationLedger,
    ReservationStatus, ResidencyState as ResourceResidencyState, ResourceBytes, ResourceId,
    ResourceKind as CanonicalResourceKind, ResourceOwnership, ResourceRecord, ResourceRequirement,
    ResourceSnapshot, ShadowReservation, ShadowReservationId, RESOURCE_MODEL_SCHEMA_VERSION,
};
pub use shadow_planner::{
    default_planners_for, CandidateConflict, CandidateMetrics, CandidatePlan, ConflictKind,
    ExecutionMode, Feasibility, KvFormatOption, PlannerDiagnostic, PlannerOptions, PlanningBounds,
    PlanningContext, PlanningObjective, PlanningSnapshot, ShadowPlan, ShadowPlanner,
    ShadowPlannerConfig, SpecializedPlanner, WorkloadDescriptor, SHADOW_PLANNER_SCHEMA_VERSION,
};

pub use io::{
    plan_io_pipeline, plan_oversized, run_read_pipeline, IoObjective, IoPipelinePlan,
    LayerWorkingSet, ModelWorkingSet, OversizedPlan, OversizedPlanInput, ReadPipelineConfig,
    ReadPipelineReport, ResidencyStrategy, StorageClass, StorageDescriptor, StrategyCandidate,
    StreamingPolicy, IO_SCHEMA_VERSION,
};
pub use registry::{
    IoRunRecord, RequestRunSummary, ResidencyPlanRecord, ResidencyRunRecord, RuntimeRegistry,
    SchedulerRunRecord, ShadowPlanRecord, MAX_IO_RUNS, MAX_RESIDENCY_PLANS, MAX_RESIDENCY_RUNS,
    MAX_SCHEDULER_RUNS, MAX_SHADOW_PLANS, RUNTIME_REGISTRY_SCHEMA_VERSION,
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
    run_overlap_pipeline_controlled, run_overlap_pipeline_with_control, streaming_policies,
    AccessMechanism, AccessMechanismInfo, EvidenceClass, EvidenceConditions, LayerStreamRange,
    MovementRow, MovementSupport, OutOfCoreEvidence, OverlapConfig, OverlapMode, OverlapReport,
    PolicyStatus, ReadAccounting, StreamingPlan, StreamingPolicyInfo, STREAMING_SCHEMA_VERSION,
};
pub use session_transition::{
    plan_session_transition, SessionTransitionPlan, SessionTransitionRequest,
    SessionTransitionState, SessionTransitionStrategy, TransitionCompatibility,
    SESSION_TRANSITION_SCHEMA_VERSION,
};
pub use supervisor::{
    load_snapshot, load_snapshot_manifest, save_snapshot, save_snapshot_with_hook,
    snapshot_generations, ChildProcessCleanup, ChildProcessSummary, DurableJournal, JournalHealth,
    JournalKind, JournalLock, JournalLockStatus, JournalRecord, OutputProvenance, OutputState,
    RecoveryAuthorization, RecoveryClassification, RecoveryMode, ShutdownOptions, ShutdownReport,
    SnapshotManifest, SupervisorHealthReport, supervisor_health, SNAPSHOT_GENERATIONS_RETAINED,
    RuntimeSupervisor, SupervisedWorkload, SupervisorPolicy,
    SupervisorRecoveryReport, SupervisorSnapshot, SupervisorState, SupervisorTick,
    WorkloadExecution, WorkloadExecutionResult, WorkloadExecutor, WorkloadExecutorError,
    WorkloadOutcome, WorkloadState, DEFAULT_JOURNAL_CAPACITY, DEFAULT_SHUTDOWN_DRAIN_TIMEOUT_MS,
    JOURNAL_SCHEMA_VERSION, MAX_WORKLOADS, SHUTDOWN_SCHEMA_VERSION, SUPERVISOR_SCHEMA_VERSION,
};
pub use reconciliation::{
    failed_reconciliation_report, reconcile_runtime_state, reconcile_runtime_state_locked,
    reconcile_runtime_state_with_hook, ReconciliationAction, ReconciliationReport,
    RECONCILIATION_AUTHORIZATION, RECONCILIATION_SCHEMA_VERSION,
    STARTUP_RECONCILIATION_AUTHORIZATION,
};
pub use transition::{
    RecoveryRecord, ResidencyTransition, ResidencyTransitionCoordinator, TransitionEvent,
    TransitionResource, TransitionState, TransitionVerification, TRANSITION_SCHEMA_VERSION,
};
pub use unified::{
    arbitrate_adaptations, AdaptationArbitration, AdaptationCandidate, AdaptationConflict,
    AdaptationParameter, AdaptationSnapshot, GlobalOperationArbitration, GlobalOperationKind,
    GlobalOperationProposal, GlobalOperationSnapshot, SupervisionArbitration, SupervisionDecision,
    SupervisionProposal, SupervisionSnapshot, SupervisionVerdict, UnifiedPlan, UnifiedPlanner,
    UNIFIED_SCHEMA_VERSION,
};
