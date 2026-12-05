//! R3 adaptive hardware and model onboarding.
//!
//! The module turns discovery, inspection, registry lookup, calibration
//! selection, bounded execution and persistence into one explainable lifecycle.
//! It builds on the R2 `PerformanceProfileStore`; it does not introduce a
//! parallel measurement database.

pub mod adapter;
pub mod hardware;
pub mod lifecycle;
pub mod model;
pub mod policy;
pub mod registry;

pub use adapter::{
    select_adapter, AdapterSelection, CalibrationAdapter, CalibrationLevel, CalibrationStatus,
    CalibrationWorkload, CALIBRATION_ADAPTER_SCHEMA_VERSION,
};
pub use hardware::{
    validate_hardware, HardwareState, HardwareValidity, HARDWARE_STATE_SCHEMA_VERSION,
};
pub use lifecycle::{
    onboard, CalibrationExecution, CalibrationExecutor, CalibrationFailure, CalibrationOutcome,
    OnboardingReport, OnboardingRequest, ONBOARDING_SCHEMA_VERSION,
};
pub use model::{
    inspect_model, inspect_model_set, ArtifactIdentity, ArtifactVerification, ModelIntelligence,
    Modality, StructureSummary, TaskKind, MODEL_INTELLIGENCE_SCHEMA_VERSION,
};
pub use policy::{
    decide_onboarding, ExistingEvidence, OnboardingAction, OnboardingBudget, OnboardingDecision,
    ONBOARDING_POLICY_SCHEMA_VERSION,
};
pub use registry::{OnboardingRegistry, RegistryStatus, RegistrySummary, REGISTRY_SCHEMA_VERSION};
