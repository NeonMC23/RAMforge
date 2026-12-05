//! Versioned test scenarios and model-aware automatic selection.
//!
//! Scenarios are data, not code. Built-ins are deterministic and versioned.
//! Selection is conservative: unsupported tasks, unknown models and missing
//! size information abstain rather than running a misleading text prompt.

use serde::{Deserialize, Serialize};

use crate::onboarding::model::{Modality, ModelIntelligence, TaskKind};

pub const SCENARIO_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScenarioSource {
    BuiltIn,
    User,
    Imported,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Difficulty {
    Smoke,
    Basic,
    Moderate,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModelSizeBand {
    Tiny,
    Small,
    Medium,
    Large,
    VeryLarge,
    Unknown,
}

impl ModelSizeBand {
    pub fn label(self) -> &'static str {
        match self {
            Self::Tiny => "tiny",
            Self::Small => "small",
            Self::Medium => "medium",
            Self::Large => "large",
            Self::VeryLarge => "very-large",
            Self::Unknown => "unknown",
        }
    }

    pub fn from_parameters(parameters: Option<u64>) -> Self {
        match parameters {
            Some(value) if value < 1_000_000_000 => Self::Tiny,
            Some(value) if value < 4_000_000_000 => Self::Small,
            Some(value) if value < 14_000_000_000 => Self::Medium,
            Some(value) if value < 34_000_000_000 => Self::Large,
            Some(_) => Self::VeryLarge,
            None => Self::Unknown,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExpectedCheck {
    /// Normalised exact text match.
    ExactText(String),
    /// Normalised substring match.
    Contains(String),
    /// Exact token-id sequence.
    TokenIds(Vec<u32>),
    /// No objective expected answer; only smoke/length checks apply.
    #[default]
    None,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Scenario {
    pub schema_version: u32,
    pub id: String,
    pub version: u32,
    pub name: String,
    pub description: String,
    pub task: TaskKind,
    pub modalities: Vec<Modality>,
    pub prompt: String,
    pub expected: ExpectedCheck,
    pub min_output_chars: u32,
    pub max_output_chars: u32,
    pub token_budget: u32,
    pub timeout_ms: u64,
    pub runs: u32,
    pub temperature: u32,
    pub difficulty: Difficulty,
    pub purpose: String,
    pub limitations: Vec<String>,
    pub tags: Vec<String>,
    pub source: ScenarioSource,
    pub created_at_unix_ms: Option<u64>,
    pub updated_at_unix_ms: Option<u64>,
}

impl Scenario {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != SCENARIO_SCHEMA_VERSION {
            return Err(format!(
                "unsupported scenario schema {}",
                self.schema_version
            ));
        }
        if self.id.trim().is_empty() {
            return Err("scenario id is empty".to_string());
        }
        if self.version == 0 {
            return Err("scenario version must be greater than zero".to_string());
        }
        if self.name.trim().is_empty() {
            return Err("scenario name is empty".to_string());
        }
        if self.prompt.is_empty() {
            return Err("scenario prompt is empty".to_string());
        }
        if self.prompt.len() > 32 * 1024 {
            return Err("scenario prompt exceeds 32 KiB".to_string());
        }
        if self.token_budget == 0 || self.token_budget > 512 {
            return Err("scenario token budget must be within 1..=512".to_string());
        }
        if self.timeout_ms == 0 || self.timeout_ms > 600_000 {
            return Err("scenario timeout must be within 1..=600000 ms".to_string());
        }
        if self.runs == 0 || self.runs > 3 {
            return Err("scenario runs must be within 1..=3".to_string());
        }
        if self.temperature > 0 {
            return Err(
                "quality scenarios currently require greedy decoding (temperature 0)".to_string(),
            );
        }
        if self.min_output_chars > self.max_output_chars {
            return Err("minimum output length exceeds maximum".to_string());
        }
        if self.max_output_chars > 32_768 {
            return Err("maximum output length is unreasonable".to_string());
        }
        Ok(())
    }

    pub fn is_builtin(&self) -> bool {
        self.source == ScenarioSource::BuiltIn
    }
}

fn builtin(
    id: &str,
    name: &str,
    prompt: &str,
    expected: ExpectedCheck,
    token_budget: u32,
    difficulty: Difficulty,
    min_output_chars: u32,
    max_output_chars: u32,
) -> Scenario {
    Scenario {
        schema_version: SCENARIO_SCHEMA_VERSION,
        id: id.to_string(),
        version: 1,
        name: name.to_string(),
        description: format!("Built-in {difficulty:?} text-generation check"),
        task: TaskKind::TextGeneration,
        modalities: vec![Modality::Text],
        prompt: prompt.to_string(),
        expected,
        min_output_chars,
        max_output_chars,
        token_budget,
        timeout_ms: 60_000,
        runs: 1,
        temperature: 0,
        difficulty,
        purpose: "bounded execution and objective output check".to_string(),
        limitations: vec![
            "short prompt; not a general capability benchmark".to_string(),
            "lexical checks do not establish semantic correctness".to_string(),
        ],
        tags: vec!["builtin".to_string(), "text".to_string()],
        source: ScenarioSource::BuiltIn,
        created_at_unix_ms: None,
        updated_at_unix_ms: None,
    }
}

/// Deterministic built-in scenario library.
pub fn builtin_scenarios() -> Vec<Scenario> {
    vec![
        builtin(
            "builtin.smoke.ready.v1",
            "Smoke: single word",
            "Reply with the single word: ready.",
            ExpectedCheck::Contains("ready".to_string()),
            8,
            Difficulty::Smoke,
            1,
            128,
        ),
        builtin(
            "builtin.echo.ready.v1",
            "Echo: short phrase",
            "Repeat exactly: RAMforge ready.",
            ExpectedCheck::Contains("RAMforge ready".to_string()),
            16,
            Difficulty::Smoke,
            1,
            96,
        ),
        builtin(
            "builtin.factual.capital.v1",
            "Factual: capital of France",
            "What is the capital of France? Answer with the city name only.",
            ExpectedCheck::Contains("Paris".to_string()),
            16,
            Difficulty::Basic,
            1,
            512,
        ),
        builtin(
            "builtin.math.add.v1",
            "Arithmetic: 2 + 2",
            "What is 2 + 2? Answer with the number only.",
            ExpectedCheck::Contains("4".to_string()),
            8,
            Difficulty::Basic,
            1,
            128,
        ),
        builtin(
            "builtin.instruction.list.v1",
            "Instruction: comma-separated list",
            "List three primary colors as a comma-separated list.",
            ExpectedCheck::None,
            32,
            Difficulty::Moderate,
            5,
            256,
        ),
    ]
}

pub fn builtin_scenario(id: &str) -> Option<Scenario> {
    builtin_scenarios()
        .into_iter()
        .find(|scenario| scenario.id == id)
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScenarioSelectionPolicy {
    pub max_scenarios: usize,
    pub allow_fallback: bool,
    pub max_token_budget: u32,
}

impl Default for ScenarioSelectionPolicy {
    fn default() -> Self {
        Self {
            max_scenarios: 2,
            allow_fallback: true,
            max_token_budget: 64,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScenarioSelectionStatus {
    Selected,
    Abstain,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScenarioSelection {
    pub status: ScenarioSelectionStatus,
    pub scenarios: Vec<Scenario>,
    pub fallback: Option<Scenario>,
    pub reasons: Vec<String>,
    pub limitations: Vec<String>,
    pub size_band: ModelSizeBand,
}

fn scenario_by_id(id: &str) -> Scenario {
    builtin_scenario(id).expect("built-in scenario id must exist")
}

/// Select bounded automatic scenarios for a model.
///
/// This is intentionally conservative. It never substitutes a text prompt for
/// an image/audio/embedding task, and it does not treat parameter count as a
/// quality measurement.
pub fn select_automatic_scenarios(
    model: &ModelIntelligence,
    policy: &ScenarioSelectionPolicy,
) -> ScenarioSelection {
    let band = ModelSizeBand::from_parameters(model.structure.parameter_count);
    let mut reasons = Vec::new();
    let mut limitations = vec![
        "automatic tests are short execution checks, not general quality benchmarks".to_string(),
        "parameter count informs difficulty but is not a measure of model quality".to_string(),
    ];
    if !model.supports_task(TaskKind::TextGeneration) || !model.modalities.contains(&Modality::Text)
    {
        return ScenarioSelection {
            status: ScenarioSelectionStatus::Abstain,
            scenarios: Vec::new(),
            fallback: None,
            reasons: vec![format!(
                "no automatic text scenario for tasks {:?} and modalities {:?}",
                model.tasks, model.modalities
            )],
            limitations,
            size_band: band,
        };
    }
    if !model.execution.is_forgecore_supported() {
        return ScenarioSelection {
            status: ScenarioSelectionStatus::Abstain,
            scenarios: Vec::new(),
            fallback: None,
            reasons: vec![
                "the model architecture is not supported by the current execution runtime"
                    .to_string(),
            ],
            limitations,
            size_band: band,
        };
    }
    if band == ModelSizeBand::Unknown {
        return ScenarioSelection {
            status: ScenarioSelectionStatus::Abstain,
            scenarios: Vec::new(),
            fallback: None,
            reasons: vec![
                "parameter count is unavailable; automatic size-aware selection abstains"
                    .to_string(),
            ],
            limitations,
            size_band: band,
        };
    }

    let mut ids: Vec<&str> = match band {
        ModelSizeBand::Tiny => vec!["builtin.smoke.ready.v1", "builtin.echo.ready.v1"],
        ModelSizeBand::Small => vec!["builtin.smoke.ready.v1", "builtin.factual.capital.v1"],
        ModelSizeBand::Medium | ModelSizeBand::Large | ModelSizeBand::VeryLarge => vec![
            "builtin.smoke.ready.v1",
            "builtin.factual.capital.v1",
            "builtin.math.add.v1",
        ],
        ModelSizeBand::Unknown => Vec::new(),
    };
    if policy.max_scenarios == 0 {
        return ScenarioSelection {
            status: ScenarioSelectionStatus::Abstain,
            scenarios: Vec::new(),
            fallback: None,
            reasons: vec!["automatic scenario budget is zero".to_string()],
            limitations,
            size_band: band,
        };
    }
    ids.truncate(policy.max_scenarios.min(ids.len()));
    let scenarios: Vec<Scenario> = ids
        .into_iter()
        .map(scenario_by_id)
        .filter(|scenario| scenario.token_budget <= policy.max_token_budget)
        .collect();
    if scenarios.is_empty() {
        return ScenarioSelection {
            status: ScenarioSelectionStatus::Abstain,
            scenarios,
            fallback: None,
            reasons: vec!["no built-in scenario fits the token budget".to_string()],
            limitations,
            size_band: band,
        };
    }
    reasons.push(format!(
        "selected {} scenario(s) for a {} model",
        scenarios.len(),
        band.label()
    ));
    if band == ModelSizeBand::Tiny {
        limitations.push(
            "tiny models may produce terse or instruction-incompatible output; EOS is diagnosed separately"
                .to_string(),
        );
    }
    let fallback = policy
        .allow_fallback
        .then(|| scenario_by_id("builtin.echo.ready.v1"));
    ScenarioSelection {
        status: ScenarioSelectionStatus::Selected,
        scenarios,
        fallback,
        reasons,
        limitations,
        size_band: band,
    }
}

/// Build a manual scenario from a user prompt. The ID is stable for the prompt
/// and budget so repeated tests can be compared without pretending to be a
/// built-in scenario.
pub fn manual_scenario(
    prompt: String,
    expected: Option<String>,
    token_budget: u32,
    timeout_ms: u64,
    min_output_chars: u32,
    max_output_chars: u32,
    runs: u32,
) -> Result<Scenario, String> {
    if prompt.trim().is_empty() {
        return Err("manual prompt is empty".to_string());
    }
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in prompt.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    let scenario = Scenario {
        schema_version: SCENARIO_SCHEMA_VERSION,
        id: format!("user.manual.{hash:016x}.b{token_budget}"),
        version: 1,
        name: "Manual prompt".to_string(),
        description: "User-supplied prompt".to_string(),
        task: TaskKind::TextGeneration,
        modalities: vec![Modality::Text],
        prompt,
        expected: expected
            .map(|value| ExpectedCheck::Contains(value))
            .unwrap_or(ExpectedCheck::None),
        min_output_chars,
        max_output_chars,
        token_budget,
        timeout_ms,
        runs,
        temperature: 0,
        difficulty: Difficulty::Smoke,
        purpose: "manual execution and optional objective check".to_string(),
        limitations: vec![
            "manual prompt scope only".to_string(),
            "non-empty output is not proof of semantic correctness".to_string(),
        ],
        tags: vec!["manual".to_string()],
        source: ScenarioSource::User,
        created_at_unix_ms: Some(crate::profiling::now_unix_ms().unwrap_or(0)),
        updated_at_unix_ms: None,
    };
    scenario.validate()?;
    Ok(scenario)
}

/// Build a manual scenario from a prompt file. The file is read as UTF-8 and
/// bounded; it is data, never executable code.
pub fn scenario_from_prompt_file(path: &std::path::Path, prompt: &str) -> Result<Scenario, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|error| format!("read prompt file {}: {error}", path.display()))?;
    if text.len() > 32 * 1024 {
        return Err("prompt file exceeds 32 KiB".to_string());
    }
    manual_scenario(text, None, 64, 60_000, 1, 4_096, 1).map(|mut scenario| {
        scenario.name = prompt.to_string();
        scenario
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtins_are_valid_and_versioned() {
        let scenarios = builtin_scenarios();
        assert!(!scenarios.is_empty());
        for scenario in scenarios {
            assert!(scenario.validate().is_ok(), "{:?}", scenario.id);
            assert_eq!(scenario.version, 1);
            assert!(scenario.is_builtin());
        }
    }

    #[test]
    fn size_bands_are_ordered() {
        assert_eq!(
            ModelSizeBand::from_parameters(Some(100)),
            ModelSizeBand::Tiny
        );
        assert_eq!(
            ModelSizeBand::from_parameters(Some(1_500_000_000)),
            ModelSizeBand::Small
        );
        assert_eq!(
            ModelSizeBand::from_parameters(Some(7_000_000_000)),
            ModelSizeBand::Medium
        );
        assert_eq!(
            ModelSizeBand::from_parameters(Some(20_000_000_000)),
            ModelSizeBand::Large
        );
        assert_eq!(
            ModelSizeBand::from_parameters(Some(40_000_000_000)),
            ModelSizeBand::VeryLarge
        );
        assert_eq!(ModelSizeBand::from_parameters(None), ModelSizeBand::Unknown);
    }

    #[test]
    fn manual_scenario_rejects_invalid_budget() {
        assert!(manual_scenario("x".to_string(), None, 0, 1_000, 0, 100, 1).is_err());
        assert!(manual_scenario("x".to_string(), None, 16, 0, 0, 100, 1).is_err());
        assert!(manual_scenario(String::new(), None, 16, 1_000, 0, 100, 1).is_err());
    }

    #[test]
    fn different_prompts_get_different_manual_ids() {
        let a = manual_scenario("one".to_string(), None, 16, 1_000, 0, 100, 1).unwrap();
        let b = manual_scenario("two".to_string(), None, 16, 1_000, 0, 100, 1).unwrap();
        assert_ne!(a.id, b.id);
    }
}
