//! R3.1 user-controlled validation and calibration.
//!
//! Quality testing and performance calibration are independent, explicit
//! operations. The default mode performs no generation and no benchmark.

pub mod generation;
pub mod mode;
pub mod quality_run;
pub mod registry;
pub mod runner;
pub mod scenario;

pub use generation::{GenerationOutcome, GenerationResult};
pub use mode::ValidationMode;
pub use quality_run::{
    new_quality_run, QualityEvidenceStatus, QualityRunRecord, ScenarioAttempt, ScenarioResult,
    QUALITY_RUN_SCHEMA_VERSION,
};
pub use registry::{
    builtin_suite, builtin_suites, ScenarioSuite, ValidationRegistry, ValidationSummary,
    MAX_QUALITY_RUNS, MAX_SUITES, MAX_USER_SCENARIOS, VALIDATION_REGISTRY_SCHEMA_VERSION,
};
pub use runner::{
    run_manual_scenario, run_quality_suite, QualityExecutor, TestBudget, TestSuiteRequest,
    TEST_BUDGET_SCHEMA_VERSION,
};
pub use scenario::{
    builtin_scenario, builtin_scenarios, manual_scenario, scenario_from_prompt_file,
    select_automatic_scenarios, Difficulty, ExpectedCheck, ModelSizeBand, Scenario,
    ScenarioSelection, ScenarioSelectionPolicy, ScenarioSelectionStatus, ScenarioSource,
    SCENARIO_SCHEMA_VERSION,
};
