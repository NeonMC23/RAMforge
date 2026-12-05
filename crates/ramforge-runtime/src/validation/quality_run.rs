//! Quality-test evidence records and scenario-level evaluation.

use serde::{Deserialize, Serialize};

use crate::intelligence::quality::{
    evaluate_quality, OutputSample, QualityGateConfig, QualityStatus,
};

use super::generation::{GenerationOutcome, GenerationResult};
use super::mode::ValidationMode;
use super::scenario::{ExpectedCheck, Scenario, ScenarioSource};

pub const QUALITY_RUN_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QualityEvidenceStatus {
    NotRequested,
    NotEvaluated,
    Passed,
    Failed,
    Inconclusive,
    PromptIncompatible,
    Unsupported,
}

impl QualityEvidenceStatus {
    pub fn label(self) -> &'static str {
        match self {
            Self::NotRequested => "not-requested",
            Self::NotEvaluated => "not-evaluated",
            Self::Passed => "passed",
            Self::Failed => "failed",
            Self::Inconclusive => "inconclusive",
            Self::PromptIncompatible => "prompt-incompatible",
            Self::Unsupported => "unsupported",
        }
    }

    pub fn is_objective_pass(self) -> bool {
        self == Self::Passed
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScenarioAttempt {
    pub scenario_id: String,
    pub scenario_version: u32,
    pub outcome: GenerationOutcome,
    pub generated_tokens: u64,
    pub stop_reason: String,
    pub output_text: String,
    pub token_ids: Vec<u32>,
    pub status: QualityEvidenceStatus,
    pub evaluation_method: String,
    pub checks: Vec<String>,
    pub duration_ms: u64,
    pub error: Option<String>,
    pub limitations: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScenarioResult {
    pub scenario_id: String,
    pub scenario_version: u32,
    pub source: ScenarioSource,
    pub prompt: String,
    #[serde(default)]
    pub expected: super::scenario::ExpectedCheck,
    #[serde(default)]
    pub token_budget: u32,
    #[serde(default)]
    pub runs: u32,
    #[serde(default)]
    pub temperature: u32,
    pub attempts: Vec<ScenarioAttempt>,
    pub status: QualityEvidenceStatus,
    pub reasons: Vec<String>,
    pub limitations: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QualityRunRecord {
    pub schema_version: u32,
    pub run_id: String,
    pub mode: ValidationMode,
    pub model_fingerprint: Option<String>,
    pub hardware_fingerprint: String,
    pub runtime_key: String,
    #[serde(default)]
    pub context_tokens: u32,
    pub suite_id: String,
    pub suite_version: u32,
    pub started_at_unix_ms: Option<u64>,
    pub finished_at_unix_ms: Option<u64>,
    pub status: QualityEvidenceStatus,
    pub scenarios: Vec<ScenarioResult>,
    pub limitations: Vec<String>,
}

impl QualityRunRecord {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != QUALITY_RUN_SCHEMA_VERSION {
            return Err(format!(
                "unsupported quality run schema {}",
                self.schema_version
            ));
        }
        if self.run_id.is_empty() || self.suite_id.is_empty() {
            return Err("quality run identity is empty".to_string());
        }
        if self.model_fingerprint.is_none() {
            return Err("quality run has no model fingerprint".to_string());
        }
        for scenario in &self.scenarios {
            if scenario.scenario_id.is_empty() {
                return Err("quality scenario result has no id".to_string());
            }
            if scenario.attempts.is_empty() {
                return Err("quality scenario result has no attempts".to_string());
            }
        }
        Ok(())
    }

    /// Aggregate status preserves individual scenario results. A fallback
    /// success never converts the original scenario into a pass.
    pub fn aggregate_status(scenarios: &[ScenarioResult]) -> QualityEvidenceStatus {
        if scenarios.is_empty() {
            return QualityEvidenceStatus::NotEvaluated;
        }
        if scenarios.len() == 1 {
            return scenarios[0].status;
        }
        if scenarios
            .iter()
            .any(|scenario| scenario.status == QualityEvidenceStatus::Failed)
        {
            return QualityEvidenceStatus::Failed;
        }
        if scenarios
            .iter()
            .all(|scenario| scenario.status == QualityEvidenceStatus::Unsupported)
        {
            return QualityEvidenceStatus::Unsupported;
        }
        if scenarios
            .iter()
            .any(|scenario| scenario.status == QualityEvidenceStatus::Passed)
            && scenarios
                .iter()
                .all(|scenario| scenario.status == QualityEvidenceStatus::Passed)
        {
            return QualityEvidenceStatus::Passed;
        }
        if scenarios.iter().any(|scenario| {
            matches!(
                scenario.status,
                QualityEvidenceStatus::PromptIncompatible
                    | QualityEvidenceStatus::Inconclusive
                    | QualityEvidenceStatus::NotEvaluated
            )
        }) {
            return QualityEvidenceStatus::Inconclusive;
        }
        QualityEvidenceStatus::Inconclusive
    }
}

fn normalise(text: &str) -> String {
    let mut result = String::new();
    let mut last_space = true;
    for character in text.chars() {
        if character.is_alphanumeric() {
            for lower in character.to_lowercase() {
                result.push(lower);
            }
            last_space = false;
        } else if !last_space {
            result.push(' ');
            last_space = true;
        }
    }
    result.trim().to_string()
}

fn expected_check(
    expected: &ExpectedCheck,
    generation: &GenerationResult,
) -> Option<(bool, String)> {
    match expected {
        ExpectedCheck::ExactText(value) => {
            let actual = normalise(&generation.text);
            let expected = normalise(value);
            Some((
                actual == expected,
                format!("normalised exact text match against {value:?}"),
            ))
        }
        ExpectedCheck::Contains(value) => {
            let actual = normalise(&generation.text);
            let expected = normalise(value);
            Some((
                !expected.is_empty() && actual.contains(&expected),
                format!("normalised contains check against {value:?}"),
            ))
        }
        ExpectedCheck::TokenIds(value) => Some((
            generation.token_ids == *value,
            "exact token-id sequence".to_string(),
        )),
        ExpectedCheck::None => None,
    }
}

fn repeated_deterministic(runs: &[GenerationResult]) -> bool {
    runs.windows(2).all(|pair| {
        pair[0].token_ids == pair[1].token_ids
            && pair[0].text == pair[1].text
            && pair[0].stop_reason == pair[1].stop_reason
    })
}

/// Evaluate one attempt, including repeated-run determinism.
pub fn evaluate_attempt(scenario: &Scenario, runs: &[GenerationResult]) -> ScenarioAttempt {
    let primary = runs.first().cloned().unwrap_or_else(|| {
        GenerationResult::failure(
            GenerationOutcome::Inconclusive,
            "no generation result was produced",
        )
    });
    let mut checks = Vec::new();
    let mut limitations = scenario.limitations.clone();
    let deterministic = repeated_deterministic(runs);
    if runs.len() > 1 {
        let samples: Vec<OutputSample> = runs
            .iter()
            .map(|run| OutputSample {
                token_ids: run.token_ids.clone(),
                text: Some(run.text.clone()),
                stop_reason: run.stop_reason.clone(),
            })
            .collect();
        let report = evaluate_quality(
            &samples[..1],
            &samples[1..],
            &QualityGateConfig {
                require_exact: true,
                ..QualityGateConfig::default()
            },
        );
        checks.push(format!(
            "repeated-run comparison: {:?} (exact {} / {})",
            report.status, report.exact_matches, report.prompts
        ));
        if report.status != QualityStatus::ExactValidated {
            limitations.push("repeated greedy runs were not identical".to_string());
        }
    }

    let status = match primary.outcome {
        GenerationOutcome::ImmediateEos | GenerationOutcome::PromptIncompatible => {
            QualityEvidenceStatus::PromptIncompatible
        }
        GenerationOutcome::EmptyGeneration => QualityEvidenceStatus::Inconclusive,
        GenerationOutcome::Timeout
        | GenerationOutcome::RuntimeError
        | GenerationOutcome::Inconclusive => QualityEvidenceStatus::Inconclusive,
        GenerationOutcome::ModelLoadError | GenerationOutcome::UnsupportedModel => {
            QualityEvidenceStatus::Unsupported
        }
        GenerationOutcome::SuccessfulGeneration => {
            let chars = primary.text.chars().count() as u32;
            if chars < scenario.min_output_chars {
                checks.push(format!(
                    "output length {chars} is below minimum {}",
                    scenario.min_output_chars
                ));
                QualityEvidenceStatus::Failed
            } else if chars > scenario.max_output_chars {
                checks.push(format!(
                    "output length {chars} exceeds maximum {}",
                    scenario.max_output_chars
                ));
                QualityEvidenceStatus::Failed
            } else if !deterministic {
                QualityEvidenceStatus::Inconclusive
            } else if let Some((passed, method)) = expected_check(&scenario.expected, &primary) {
                checks.push(method);
                if passed {
                    QualityEvidenceStatus::Passed
                } else {
                    QualityEvidenceStatus::Failed
                }
            } else {
                checks.push(
                    "no objective expected answer; only non-empty and length checks were applied"
                        .to_string(),
                );
                limitations.push(
                    "limited smoke check: execution and length only, not semantic correctness"
                        .to_string(),
                );
                QualityEvidenceStatus::Inconclusive
            }
        }
    };
    ScenarioAttempt {
        scenario_id: scenario.id.clone(),
        scenario_version: scenario.version,
        outcome: primary.outcome,
        generated_tokens: primary.generated_tokens,
        stop_reason: primary.stop_reason,
        output_text: primary.text,
        token_ids: primary.token_ids,
        status,
        evaluation_method: "objective output checks + repeated-run determinism".to_string(),
        checks,
        duration_ms: primary.duration_ms,
        error: primary.error,
        limitations,
    }
}

/// Build a scenario result from one or more attempts. A fallback attempt is
/// preserved but does not turn a prompt-incompatible original into a pass.
pub fn scenario_result(scenario: &Scenario, attempts: Vec<ScenarioAttempt>) -> ScenarioResult {
    let mut reasons = Vec::new();
    let status = if attempts.len() == 1 {
        attempts[0].status
    } else if attempts
        .iter()
        .any(|attempt| attempt.status == QualityEvidenceStatus::Failed)
    {
        QualityEvidenceStatus::Failed
    } else if attempts
        .iter()
        .all(|attempt| attempt.status == QualityEvidenceStatus::Passed)
    {
        QualityEvidenceStatus::Passed
    } else if let Some(first) = attempts.first() {
        if first.status == QualityEvidenceStatus::PromptIncompatible
            && attempts
                .iter()
                .skip(1)
                .any(|attempt| attempt.status == QualityEvidenceStatus::Passed)
        {
            reasons.push(
                "the original prompt was incompatible; a fallback succeeded and is recorded separately"
                    .to_string(),
            );
            QualityEvidenceStatus::Inconclusive
        } else if first.status == QualityEvidenceStatus::Unsupported {
            QualityEvidenceStatus::Unsupported
        } else {
            QualityEvidenceStatus::Inconclusive
        }
    } else {
        QualityEvidenceStatus::NotEvaluated
    };
    ScenarioResult {
        scenario_id: scenario.id.clone(),
        scenario_version: scenario.version,
        source: scenario.source,
        prompt: scenario.prompt.clone(),
        expected: scenario.expected.clone(),
        token_budget: scenario.token_budget,
        runs: scenario.runs,
        temperature: scenario.temperature,
        attempts,
        status,
        reasons,
        limitations: scenario.limitations.clone(),
    }
}

pub fn new_quality_run(
    mode: ValidationMode,
    model_fingerprint: Option<String>,
    hardware_fingerprint: String,
    runtime_key: String,
    context_tokens: u32,
    suite_id: String,
    suite_version: u32,
    scenarios: Vec<ScenarioResult>,
    started_at_unix_ms: Option<u64>,
) -> QualityRunRecord {
    let finished_at = crate::profiling::now_unix_ms();
    let status = QualityRunRecord::aggregate_status(&scenarios);
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in format!(
        "{:?}|{}|{}|{}|{}",
        model_fingerprint, hardware_fingerprint, runtime_key, suite_id, suite_version
    )
    .as_bytes()
    {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    QualityRunRecord {
        schema_version: QUALITY_RUN_SCHEMA_VERSION,
        run_id: format!("qrun-{hash:016x}-{}", finished_at.unwrap_or(0)),
        mode,
        model_fingerprint,
        hardware_fingerprint,
        runtime_key,
        context_tokens,
        suite_id,
        suite_version,
        started_at_unix_ms,
        finished_at_unix_ms: finished_at,
        status,
        scenarios,
        limitations: vec![
            "quality evidence is scoped to the listed scenarios and configuration".to_string(),
            "lexical checks do not establish semantic equivalence".to_string(),
            "scenario timeouts are bounded metadata; the synchronous executor does not preempt an in-flight generation"
                .to_string(),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::validation::scenario::builtin_scenario;

    fn generation(text: &str, tokens: Vec<u32>, stop: &str) -> GenerationResult {
        GenerationResult::successful(tokens, text.to_string(), stop.to_string(), 1)
    }

    #[test]
    fn objective_contains_passes() {
        let scenario = builtin_scenario("builtin.factual.capital.v1").unwrap();
        let attempt = evaluate_attempt(&scenario, &[generation("Paris", vec![1], "eos")]);
        assert_eq!(attempt.status, QualityEvidenceStatus::Passed);
    }

    #[test]
    fn objective_contains_fails() {
        let scenario = builtin_scenario("builtin.factual.capital.v1").unwrap();
        let attempt = evaluate_attempt(&scenario, &[generation("London", vec![2], "eos")]);
        assert_eq!(attempt.status, QualityEvidenceStatus::Failed);
    }

    #[test]
    fn no_expected_answer_is_only_inconclusive() {
        let scenario = builtin_scenario("builtin.instruction.list.v1").unwrap();
        let attempt =
            evaluate_attempt(&scenario, &[generation("red, green, blue", vec![1], "eos")]);
        assert_eq!(attempt.status, QualityEvidenceStatus::Inconclusive);
        assert!(attempt
            .limitations
            .iter()
            .any(|line| line.contains("limited smoke")));
    }

    #[test]
    fn immediate_eos_is_prompt_incompatible() {
        let scenario = builtin_scenario("builtin.smoke.ready.v1").unwrap();
        let result =
            GenerationResult::classify(Vec::new(), String::new(), "eos".to_string(), 1, None);
        let attempt = evaluate_attempt(&scenario, &[result]);
        assert_eq!(attempt.status, QualityEvidenceStatus::PromptIncompatible);
    }

    #[test]
    fn fallback_success_does_not_make_original_pass() {
        let scenario = builtin_scenario("builtin.smoke.ready.v1").unwrap();
        let failed = evaluate_attempt(
            &scenario,
            &[GenerationResult::classify(
                Vec::new(),
                String::new(),
                "eos".to_string(),
                1,
                None,
            )],
        );
        let passed = evaluate_attempt(&scenario, &[generation("ready", vec![1], "eos")]);
        let result = scenario_result(&scenario, vec![failed, passed]);
        assert_eq!(result.status, QualityEvidenceStatus::Inconclusive);
        assert!(result
            .reasons
            .iter()
            .any(|reason| reason.contains("fallback")));
    }

    #[test]
    fn non_deterministic_runs_are_inconclusive() {
        let scenario = builtin_scenario("builtin.factual.capital.v1").unwrap();
        let attempt = evaluate_attempt(
            &scenario,
            &[
                generation("Paris", vec![1], "eos"),
                generation("Lyon", vec![2], "eos"),
            ],
        );
        assert_ne!(attempt.status, QualityEvidenceStatus::Passed);
    }
}
