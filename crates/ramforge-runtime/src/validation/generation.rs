//! Generation-result classification.
//!
//! An immediate EOS is a prompt-level result, not proof that the model or
//! runtime is broken. This module keeps that distinction explicit.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GenerationOutcome {
    SuccessfulGeneration,
    EmptyGeneration,
    ImmediateEos,
    Timeout,
    RuntimeError,
    ModelLoadError,
    UnsupportedModel,
    PromptIncompatible,
    Inconclusive,
}

impl GenerationOutcome {
    pub fn label(self) -> &'static str {
        match self {
            Self::SuccessfulGeneration => "successful-generation",
            Self::EmptyGeneration => "empty-generation",
            Self::ImmediateEos => "immediate-eos",
            Self::Timeout => "timeout",
            Self::RuntimeError => "runtime-error",
            Self::ModelLoadError => "model-load-error",
            Self::UnsupportedModel => "unsupported-model",
            Self::PromptIncompatible => "prompt-incompatible",
            Self::Inconclusive => "inconclusive",
        }
    }

    pub fn is_non_empty_generation(self) -> bool {
        self == Self::SuccessfulGeneration
    }

    pub fn is_prompt_level(self) -> bool {
        matches!(self, Self::ImmediateEos | Self::PromptIncompatible)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GenerationResult {
    pub outcome: GenerationOutcome,
    pub token_ids: Vec<u32>,
    pub text: String,
    pub stop_reason: String,
    pub generated_tokens: u64,
    pub duration_ms: u64,
    pub error: Option<String>,
}

impl GenerationResult {
    pub fn successful(
        token_ids: Vec<u32>,
        text: String,
        stop_reason: String,
        duration_ms: u64,
    ) -> Self {
        let generated_tokens = token_ids.len() as u64;
        Self {
            outcome: GenerationOutcome::SuccessfulGeneration,
            token_ids,
            text,
            stop_reason,
            generated_tokens,
            duration_ms,
            error: None,
        }
    }

    pub fn failure(outcome: GenerationOutcome, message: impl Into<String>) -> Self {
        Self {
            outcome,
            token_ids: Vec::new(),
            text: String::new(),
            stop_reason: String::new(),
            generated_tokens: 0,
            duration_ms: 0,
            error: Some(message.into()),
        }
    }

    pub fn classify(
        token_ids: Vec<u32>,
        text: String,
        stop_reason: String,
        duration_ms: u64,
        error: Option<String>,
    ) -> Self {
        let generated_tokens = token_ids.len() as u64;
        let outcome = if let Some(error) = error.as_ref() {
            let error = error.to_ascii_lowercase();
            if error.contains("load") || error.contains("model") {
                GenerationOutcome::ModelLoadError
            } else if error.contains("unsupported") {
                GenerationOutcome::UnsupportedModel
            } else if error.contains("timeout") || error.contains("timed out") {
                GenerationOutcome::Timeout
            } else {
                GenerationOutcome::RuntimeError
            }
        } else if stop_reason == "cancelled" {
            GenerationOutcome::Inconclusive
        } else if generated_tokens == 0 {
            if stop_reason.eq_ignore_ascii_case("eos") {
                GenerationOutcome::ImmediateEos
            } else if stop_reason.eq_ignore_ascii_case("timeout") {
                GenerationOutcome::Timeout
            } else {
                GenerationOutcome::EmptyGeneration
            }
        } else if stop_reason == "context_length" {
            // A non-empty truncated answer is usable evidence but incomplete.
            GenerationOutcome::Inconclusive
        } else {
            GenerationOutcome::SuccessfulGeneration
        };
        Self {
            outcome,
            token_ids,
            text,
            stop_reason,
            generated_tokens,
            duration_ms,
            error,
        }
    }

    /// Classify a manual prompt. An immediate EOS is reported as
    /// prompt-incompatible for the user's exact prompt, never silently retried.
    pub fn classify_manual(result: Self) -> Self {
        if result.outcome == GenerationOutcome::ImmediateEos {
            Self {
                outcome: GenerationOutcome::PromptIncompatible,
                ..result
            }
        } else {
            result
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_tokens_with_eos_is_immediate_eos() {
        let result =
            GenerationResult::classify(Vec::new(), String::new(), "eos".to_string(), 10, None);
        assert_eq!(result.outcome, GenerationOutcome::ImmediateEos);
        assert!(result.outcome.is_prompt_level());
    }

    #[test]
    fn zero_tokens_with_max_tokens_is_empty() {
        let result = GenerationResult::classify(
            Vec::new(),
            String::new(),
            "max_tokens".to_string(),
            10,
            None,
        );
        assert_eq!(result.outcome, GenerationOutcome::EmptyGeneration);
    }

    #[test]
    fn non_empty_eos_is_successful() {
        let result = GenerationResult::classify(
            vec![1, 2, 3],
            "ok".to_string(),
            "eos".to_string(),
            10,
            None,
        );
        assert_eq!(result.outcome, GenerationOutcome::SuccessfulGeneration);
    }

    #[test]
    fn load_error_is_not_a_model_quality_failure() {
        let result = GenerationResult::classify(
            Vec::new(),
            String::new(),
            String::new(),
            0,
            Some("model load failed".to_string()),
        );
        assert_eq!(result.outcome, GenerationOutcome::ModelLoadError);
        assert!(!result.outcome.is_prompt_level());
    }

    #[test]
    fn manual_eos_is_prompt_incompatible() {
        let result =
            GenerationResult::classify(Vec::new(), String::new(), "eos".to_string(), 10, None);
        let manual = GenerationResult::classify_manual(result);
        assert_eq!(manual.outcome, GenerationOutcome::PromptIncompatible);
    }
}
