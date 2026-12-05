//! Bounded quality-test execution with explicit fallback.

use serde::{Deserialize, Serialize};

use crate::profiling::PerformanceIdentity;

use super::generation::{GenerationOutcome, GenerationResult};
use super::mode::ValidationMode;
use super::quality_run::{
    evaluate_attempt, new_quality_run, scenario_result, QualityEvidenceStatus, QualityRunRecord,
    ScenarioAttempt,
};
use super::scenario::Scenario;

pub const TEST_BUDGET_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TestBudget {
    pub schema_version: u32,
    pub max_scenarios: u32,
    pub max_attempts_per_scenario: u32,
    pub max_total_tokens: u32,
    pub max_minutes: u32,
}

impl Default for TestBudget {
    fn default() -> Self {
        Self {
            schema_version: TEST_BUDGET_SCHEMA_VERSION,
            max_scenarios: 8,
            max_attempts_per_scenario: 3,
            max_total_tokens: 2_048,
            max_minutes: 10,
        }
    }
}

impl TestBudget {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != TEST_BUDGET_SCHEMA_VERSION {
            return Err(format!(
                "unsupported test budget schema {}",
                self.schema_version
            ));
        }
        if self.max_scenarios == 0 || self.max_scenarios > 32 {
            return Err("test scenario budget must be within 1..=32".to_string());
        }
        if self.max_attempts_per_scenario == 0 || self.max_attempts_per_scenario > 4 {
            return Err("test attempts per scenario must be within 1..=4".to_string());
        }
        if self.max_total_tokens == 0 || self.max_total_tokens > 16_384 {
            return Err("test token budget must be within 1..=16384".to_string());
        }
        if self.max_minutes == 0 {
            return Err("test time budget must be greater than zero".to_string());
        }
        Ok(())
    }
}

/// Executes one scenario. Implementations must classify load/runtime errors in
/// the returned `GenerationResult`; they must not panic or retry internally.
pub trait QualityExecutor {
    fn execute(&mut self, scenario: &Scenario, target: &PerformanceIdentity) -> GenerationResult;
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TestSuiteRequest {
    pub suite_id: String,
    pub suite_version: u32,
    pub mode: ValidationMode,
    pub scenarios: Vec<Scenario>,
    pub fallback: Option<Scenario>,
    pub budget: TestBudget,
}

/// Run a bounded suite. Fallback is tried only after a prompt-level failure and
/// only once per scenario; both results are preserved.
pub fn run_quality_suite(
    model_fingerprint: Option<String>,
    target: &PerformanceIdentity,
    request: &TestSuiteRequest,
    executor: &mut dyn QualityExecutor,
) -> QualityRunRecord {
    let started = crate::profiling::now_unix_ms();
    let mut results = Vec::new();
    let mut total_tokens = 0u32;
    for scenario in request
        .scenarios
        .iter()
        .take(request.budget.max_scenarios as usize)
    {
        let scenario_tokens = scenario.token_budget.saturating_mul(scenario.runs.max(1));
        if total_tokens.saturating_add(scenario_tokens) > request.budget.max_total_tokens {
            results.push(scenario_result(
                scenario,
                vec![ScenarioAttempt {
                    scenario_id: scenario.id.clone(),
                    scenario_version: scenario.version,
                    outcome: GenerationOutcome::Inconclusive,
                    generated_tokens: 0,
                    stop_reason: String::new(),
                    output_text: String::new(),
                    token_ids: Vec::new(),
                    status: QualityEvidenceStatus::NotEvaluated,
                    evaluation_method: "not executed".to_string(),
                    checks: Vec::new(),
                    duration_ms: 0,
                    error: Some("test token budget exhausted".to_string()),
                    limitations: vec![
                        "scenario was not executed due to the suite budget".to_string()
                    ],
                }],
            ));
            continue;
        }
        total_tokens = total_tokens.saturating_add(scenario_tokens);
        let mut runs = Vec::new();
        let run_count = scenario
            .runs
            .min(request.budget.max_attempts_per_scenario)
            .max(1);
        for _ in 0..run_count {
            let result = executor.execute(scenario, target);
            let terminal = matches!(
                result.outcome,
                GenerationOutcome::ModelLoadError
                    | GenerationOutcome::UnsupportedModel
                    | GenerationOutcome::RuntimeError
                    | GenerationOutcome::Timeout
            );
            runs.push(result);
            if terminal {
                break;
            }
        }
        let attempt = evaluate_attempt(scenario, &runs);
        let mut attempts = vec![attempt];
        if attempts[0].status == QualityEvidenceStatus::PromptIncompatible
            && request.budget.max_attempts_per_scenario > 1
        {
            if let Some(fallback) = request.fallback.as_ref() {
                let fallback_result = executor.execute(fallback, target);
                attempts.push(evaluate_attempt(fallback, &[fallback_result]));
            }
        }
        results.push(scenario_result(scenario, attempts));
    }
    let mut run = new_quality_run(
        request.mode,
        model_fingerprint,
        target.hardware_fingerprint.clone(),
        target.key(),
        target.workload.context_tokens,
        request.suite_id.clone(),
        request.suite_version,
        results,
        started,
    );
    if total_tokens >= request.budget.max_total_tokens {
        run.limitations
            .push("suite token budget was reached; later scenarios may not have run".to_string());
    }
    run
}

/// Run one manual prompt. No fallback and no silent rewrite.
pub fn run_manual_scenario(
    model_fingerprint: Option<String>,
    target: &PerformanceIdentity,
    scenario: &Scenario,
    executor: &mut dyn QualityExecutor,
) -> QualityRunRecord {
    let request = TestSuiteRequest {
        suite_id: format!("manual.{}", scenario.id),
        suite_version: scenario.version,
        mode: ValidationMode::QualityOnly,
        scenarios: vec![scenario.clone()],
        fallback: None,
        budget: TestBudget::default(),
    };
    run_quality_suite(model_fingerprint, target, &request, executor)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profiling::{PerformanceIdentity, WorkloadProfile, PROFILING_SCHEMA_VERSION};
    use crate::validation::scenario::builtin_scenario;

    struct MockExecutor {
        outcome: GenerationOutcome,
        calls: u32,
    }

    impl QualityExecutor for MockExecutor {
        fn execute(
            &mut self,
            _scenario: &Scenario,
            _target: &PerformanceIdentity,
        ) -> GenerationResult {
            self.calls += 1;
            if self.outcome == GenerationOutcome::ImmediateEos && self.calls == 1 {
                GenerationResult::classify(Vec::new(), String::new(), "eos".to_string(), 1, None)
            } else if self.outcome == GenerationOutcome::ImmediateEos {
                GenerationResult::successful(
                    vec![4, 5, 6],
                    "RAMforge ready".to_string(),
                    "eos".to_string(),
                    1,
                )
            } else {
                GenerationResult::successful(
                    vec![1, 2, 3],
                    "Paris".to_string(),
                    "eos".to_string(),
                    1,
                )
            }
        }
    }

    fn target() -> PerformanceIdentity {
        PerformanceIdentity {
            model_fingerprint: Some("m".to_string()),
            architecture: Some("qwen2".to_string()),
            quantization: Some("Q4_0".to_string()),
            hardware_fingerprint: "hw".to_string(),
            backend: "cpu".to_string(),
            device_id: "cpu".to_string(),
            workload: WorkloadProfile {
                context_tokens: 256,
                batch_tokens: 64,
                ubatch_tokens: 64,
                sequence_max: 1,
                threads: 4,
                gpu_layers: 0,
                kv_type_k: "f16".to_string(),
                kv_type_v: "f16".to_string(),
                load_mode: "mmap".to_string(),
                no_repack: false,
                backend: "cpu".to_string(),
                device_id: "cpu".to_string(),
                residency: "off".to_string(),
                draft_model_fingerprint: None,
                draft_tokens: None,
                max_tokens: Some(16),
                ram_budget_bytes: None,
            },
            context_key: String::new(),
            multi_device_ids: Vec::new(),
            runtime_schema: PROFILING_SCHEMA_VERSION,
        }
    }

    #[test]
    fn fallback_is_bounded_and_preserved() {
        let scenarios = vec![builtin_scenario("builtin.factual.capital.v1").unwrap()];
        let request = TestSuiteRequest {
            suite_id: "test".to_string(),
            suite_version: 1,
            mode: ValidationMode::QualityOnly,
            scenarios,
            fallback: Some(builtin_scenario("builtin.echo.ready.v1").unwrap()),
            budget: TestBudget::default(),
        };
        let mut executor = MockExecutor {
            outcome: GenerationOutcome::ImmediateEos,
            calls: 0,
        };
        let run = run_quality_suite(Some("m".to_string()), &target(), &request, &mut executor);
        assert_eq!(run.status, QualityEvidenceStatus::Inconclusive);
        assert_eq!(run.scenarios[0].attempts.len(), 2);
        assert_eq!(
            run.scenarios[0].attempts[0].status,
            QualityEvidenceStatus::PromptIncompatible
        );
    }

    #[test]
    fn manual_run_has_no_fallback() {
        let scenario = builtin_scenario("builtin.factual.capital.v1").unwrap();
        let mut executor = MockExecutor {
            outcome: GenerationOutcome::ImmediateEos,
            calls: 0,
        };
        let run = run_manual_scenario(Some("m".to_string()), &target(), &scenario, &mut executor);
        assert_eq!(run.scenarios[0].attempts.len(), 1);
        assert_eq!(run.status, QualityEvidenceStatus::PromptIncompatible);
    }

    #[test]
    fn token_budget_marks_remaining_scenarios_not_evaluated() {
        let scenarios = vec![
            builtin_scenario("builtin.smoke.ready.v1").unwrap(),
            builtin_scenario("builtin.echo.ready.v1").unwrap(),
        ];
        let request = TestSuiteRequest {
            suite_id: "budget".to_string(),
            suite_version: 1,
            mode: ValidationMode::QualityOnly,
            scenarios,
            fallback: None,
            budget: TestBudget {
                max_total_tokens: 8,
                ..TestBudget::default()
            },
        };
        let mut executor = MockExecutor {
            outcome: GenerationOutcome::SuccessfulGeneration,
            calls: 0,
        };
        let run = run_quality_suite(Some("m".to_string()), &target(), &request, &mut executor);
        assert_eq!(run.scenarios.len(), 2);
        assert_eq!(
            run.scenarios[1].attempts[0].status,
            QualityEvidenceStatus::NotEvaluated
        );
    }
}
