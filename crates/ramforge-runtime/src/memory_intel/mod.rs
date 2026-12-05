//! R4 unified memory and residency intelligence.

pub mod estimate;
pub mod moe;
pub mod plan;
pub mod pressure;
pub mod registry;
pub mod runtime;
pub mod transfer;
pub mod types;

pub use estimate::{estimate_memory, estimate_memory_named};
pub use moe::{analyze_moe, MoeLayerMemory, MoeWorkingSet, MOE_MEMORY_SCHEMA_VERSION};
pub use plan::{plan_memory, prediction, residency_capabilities};
pub use pressure::classify_pressure;
pub use registry::{
    MemoryCalibrationRun, MemoryRegistry, MAX_MEMORY_CALIBRATIONS, MAX_MEMORY_PLANS,
    MAX_MEMORY_SNAPSHOTS, MAX_MOE_PROFILES, MAX_TRANSFER_MEASUREMENTS,
    MEMORY_REGISTRY_SCHEMA_VERSION,
};
pub use runtime::{build_snapshot, BufferUsage, RuntimeMemoryObservation, TensorStorageRecord};
pub use transfer::{benchmark_transfer, TransferMeasurement};
pub use types::{
    Capability, ComponentKind, MeasurementBasis, MemoryComponent, MemoryConstraints,
    MemoryEstimate, MemoryObjective, MemoryPlan, MemoryPressure, MemoryPressureState,
    MemorySnapshot, MemoryTier, PlacementCandidate, PredictedPerformance, ResidencyCapability,
    ResidencyOperation, ResidencyState, TierCapacity, MEMORY_INTEL_SCHEMA_VERSION,
};
