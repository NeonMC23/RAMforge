//! Modality-aware calibration adapters.
//!
//! An adapter describes a bounded test procedure and its requirements. The
//! current implementation executes the text-generation adapter through the
//! existing benchmark path; other modality adapters are registered with
//! explicit unsupported/not-implemented states so onboarding can skip them
//! safely rather than pretending to calibrate them.

use serde::{Deserialize, Serialize};

use super::model::{Modality, ModelIntelligence, TaskKind};

pub const CALIBRATION_ADAPTER_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CalibrationLevel {
    Structural,
    Smoke,
    Microbenchmark,
    Extended,
}

impl CalibrationLevel {
    pub fn number(self) -> u8 {
        match self {
            Self::Structural => 0,
            Self::Smoke => 1,
            Self::Microbenchmark => 2,
            Self::Extended => 3,
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value.to_ascii_lowercase().as_str() {
            "0" | "structural" => Some(Self::Structural),
            "1" | "smoke" => Some(Self::Smoke),
            "2" | "microbenchmark" | "micro" | "quick" => Some(Self::Microbenchmark),
            "3" | "extended" => Some(Self::Extended),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Structural => "structural",
            Self::Smoke => "smoke",
            Self::Microbenchmark => "microbenchmark",
            Self::Extended => "extended",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CalibrationStatus {
    Selected,
    Completed,
    Failed,
    Skipped,
    NotSupported,
    NotApplicable,
    InsufficientInputs,
    UnsupportedRuntime,
}

impl CalibrationStatus {
    pub fn label(self) -> &'static str {
        match self {
            Self::Selected => "selected",
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Skipped => "skipped",
            Self::NotSupported => "not-supported",
            Self::NotApplicable => "not-applicable",
            Self::InsufficientInputs => "insufficient-inputs",
            Self::UnsupportedRuntime => "unsupported-runtime",
        }
    }

    pub fn is_terminal_without_measurement(self) -> bool {
        matches!(
            self,
            Self::Skipped
                | Self::NotSupported
                | Self::NotApplicable
                | Self::InsufficientInputs
                | Self::UnsupportedRuntime
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CalibrationAdapter {
    pub schema_version: u32,
    pub id: String,
    pub display_name: String,
    pub tasks: Vec<TaskKind>,
    pub modalities: Vec<Modality>,
    pub implemented: bool,
    pub requires_execution: bool,
    pub quality_evaluation: bool,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibrationWorkload {
    pub adapter_id: String,
    pub level: CalibrationLevel,
    pub prompt: Option<String>,
    pub max_tokens: u32,
    pub runs: u32,
    pub warmup_runs: u32,
    pub context_tokens: u32,
    pub temperature: f32,
    pub expected_contains: Option<String>,
    pub notes: Vec<String>,
}

impl CalibrationWorkload {
    pub fn validate(&self) -> Result<(), String> {
        if self.adapter_id.is_empty() {
            return Err("calibration workload has no adapter id".to_string());
        }
        if self.runs == 0 || self.runs > 10 {
            return Err("calibration runs must be within 1..=10".to_string());
        }
        if self.warmup_runs > 3 {
            return Err("calibration warmup runs must be at most 3".to_string());
        }
        if self.max_tokens == 0 || self.max_tokens > 512 {
            return Err("calibration max tokens must be within 1..=512".to_string());
        }
        if self.context_tokens == 0 {
            return Err("calibration context must be greater than zero".to_string());
        }
        Ok(())
    }

    /// Bounded run count for the requested level.
    pub fn for_level(level: CalibrationLevel) -> (u32, u32, u32) {
        match level {
            CalibrationLevel::Structural => (0, 0, 0),
            CalibrationLevel::Smoke => (1, 0, 8),
            CalibrationLevel::Microbenchmark => (3, 1, 16),
            CalibrationLevel::Extended => (3, 1, 32),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdapterSelection {
    pub status: CalibrationStatus,
    pub adapter: Option<CalibrationAdapter>,
    pub workload: Option<CalibrationWorkload>,
    pub reason: String,
    pub limitations: Vec<String>,
}

fn text_adapter() -> CalibrationAdapter {
    CalibrationAdapter {
        schema_version: CALIBRATION_ADAPTER_SCHEMA_VERSION,
        id: "llm.text-generation.v1".to_string(),
        display_name: "Text generation smoke/microbenchmark".to_string(),
        tasks: vec![TaskKind::TextGeneration],
        modalities: vec![Modality::Text],
        implemented: true,
        requires_execution: true,
        quality_evaluation: true,
        notes: vec![
            "deterministic greedy generation".to_string(),
            "short factual smoke output; not a task-quality benchmark".to_string(),
        ],
    }
}

fn descriptor(
    id: &str,
    name: &str,
    tasks: Vec<TaskKind>,
    modalities: Vec<Modality>,
    note: &str,
) -> CalibrationAdapter {
    CalibrationAdapter {
        schema_version: CALIBRATION_ADAPTER_SCHEMA_VERSION,
        id: id.to_string(),
        display_name: name.to_string(),
        tasks,
        modalities,
        implemented: false,
        requires_execution: true,
        quality_evaluation: false,
        notes: vec![note.to_string()],
    }
}

/// Select a bounded adapter for the model and requested level.
pub fn select_adapter(
    model: &ModelIntelligence,
    level: CalibrationLevel,
    context_tokens: u32,
) -> AdapterSelection {
    if level == CalibrationLevel::Structural {
        return AdapterSelection {
            status: CalibrationStatus::Skipped,
            adapter: None,
            workload: None,
            reason: "structural-only onboarding requested; no execution".to_string(),
            limitations: vec!["no performance measurement was requested".to_string()],
        };
    }

    let text =
        model.supports_task(TaskKind::TextGeneration) && model.modalities.contains(&Modality::Text);
    if text {
        if !model.execution.is_forgecore_supported() {
            return AdapterSelection {
                status: CalibrationStatus::UnsupportedRuntime,
                adapter: Some(text_adapter()),
                workload: None,
                reason: format!(
                    "architecture {:?} is not supported by the current forgeCORE execution registry",
                    model.artifact.architecture
                ),
                limitations: vec![
                    "the model remains inspectable; no measurement was produced".to_string(),
                ],
            };
        }
        let adapter = text_adapter();
        let (runs, warmup_runs, max_tokens) = CalibrationWorkload::for_level(level);
        let workload = CalibrationWorkload {
            adapter_id: adapter.id.clone(),
            level,
            prompt: Some(
                "What is the capital of France? Answer with the city name only.".to_string(),
            ),
            max_tokens,
            runs,
            warmup_runs,
            context_tokens,
            temperature: 0.0,
            expected_contains: Some("Paris".to_string()),
            notes: vec![
                "greedy deterministic output".to_string(),
                "one prompt per invocation; not a multi-prompt quality suite".to_string(),
            ],
        };
        let valid = workload.validate().is_ok();
        return AdapterSelection {
            status: if valid {
                CalibrationStatus::Selected
            } else {
                CalibrationStatus::InsufficientInputs
            },
            adapter: Some(adapter),
            workload: valid.then_some(workload),
            reason: if valid {
                "text-generation adapter is available".to_string()
            } else {
                "calibration workload is invalid".to_string()
            },
            limitations: vec![
                "one short prompt cannot characterize long-context behaviour".to_string(),
            ],
        };
    }

    if model.supports_task(TaskKind::SpeechRecognition) {
        return AdapterSelection {
            status: CalibrationStatus::UnsupportedRuntime,
            adapter: Some(descriptor(
                "stt.whisper.v1",
                "Speech recognition",
                vec![TaskKind::SpeechRecognition],
                vec![Modality::Audio],
                "no STT calibration executor in the current runtime",
            )),
            workload: None,
            reason: "speech-recognition architecture is not executable by the current runtime"
                .to_string(),
            limitations: vec![
                "requires audio fixture and supported native STT path".to_string(),
                "no WER/CER claim is made".to_string(),
            ],
        };
    }
    if model.supports_task(TaskKind::ImageGeneration) {
        return AdapterSelection {
            status: CalibrationStatus::UnsupportedRuntime,
            adapter: Some(descriptor(
                "image.generation.v1",
                "Image generation",
                vec![TaskKind::ImageGeneration],
                vec![Modality::Image, Modality::ThreeD],
                "no image-generation calibration executor in the current runtime",
            )),
            workload: None,
            reason: "image-generation architecture is not executable by the current runtime"
                .to_string(),
            limitations: vec!["no image fixture or quality metric was used".to_string()],
        };
    }
    if model.supports_task(TaskKind::Embedding) {
        return AdapterSelection {
            status: CalibrationStatus::NotSupported,
            adapter: Some(descriptor(
                "embedding.text.v1",
                "Text embedding",
                vec![TaskKind::Embedding],
                vec![Modality::Text],
                "embedding calibration is not implemented",
            )),
            workload: None,
            reason: "embedding adapter is registered but not implemented".to_string(),
            limitations: vec!["throughput/latency calibration is unavailable".to_string()],
        };
    }
    if model.supports_task(TaskKind::Unknown) {
        return AdapterSelection {
            status: CalibrationStatus::InsufficientInputs,
            adapter: None,
            workload: None,
            reason: "model task and modality are unknown".to_string(),
            limitations: vec![
                "structural estimates only; no adapter can select a safe deterministic input"
                    .to_string(),
            ],
        };
    }

    AdapterSelection {
        status: CalibrationStatus::NotApplicable,
        adapter: None,
        workload: None,
        reason: format!("no calibration adapter for tasks {:?}", model.tasks),
        limitations: vec!["no safe deterministic procedure is defined".to_string()],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workload_levels_are_bounded() {
        assert_eq!(
            CalibrationWorkload::for_level(CalibrationLevel::Structural),
            (0, 0, 0)
        );
        assert_eq!(
            CalibrationWorkload::for_level(CalibrationLevel::Smoke),
            (1, 0, 8)
        );
        assert_eq!(
            CalibrationWorkload::for_level(CalibrationLevel::Microbenchmark),
            (3, 1, 16)
        );
        let workload = CalibrationWorkload {
            adapter_id: "x".to_string(),
            level: CalibrationLevel::Smoke,
            prompt: None,
            max_tokens: 8,
            runs: 1,
            warmup_runs: 0,
            context_tokens: 256,
            temperature: 0.0,
            expected_contains: None,
            notes: Vec::new(),
        };
        assert!(workload.validate().is_ok());
    }

    #[test]
    fn text_generation_gets_an_executable_adapter() {
        let model = fake_model(vec![TaskKind::TextGeneration], vec![Modality::Text], true);
        let selection = select_adapter(&model, CalibrationLevel::Microbenchmark, 256);
        assert_eq!(selection.status, CalibrationStatus::Selected);
        assert!(selection.adapter.unwrap().implemented);
        assert_eq!(selection.workload.unwrap().runs, 3);
    }

    #[test]
    fn unsupported_runtime_is_not_a_failure() {
        let model = fake_model(
            vec![TaskKind::SpeechRecognition],
            vec![Modality::Audio],
            false,
        );
        let selection = select_adapter(&model, CalibrationLevel::Smoke, 256);
        assert_eq!(selection.status, CalibrationStatus::UnsupportedRuntime);
        assert!(selection.status.is_terminal_without_measurement());
        assert!(selection.workload.is_none());
    }

    #[test]
    fn unknown_model_abstains() {
        let model = fake_model(vec![TaskKind::Unknown], vec![Modality::Unknown], false);
        let selection = select_adapter(&model, CalibrationLevel::Smoke, 256);
        assert_eq!(selection.status, CalibrationStatus::InsufficientInputs);
    }

    fn fake_model(
        tasks: Vec<TaskKind>,
        modalities: Vec<Modality>,
        supported: bool,
    ) -> ModelIntelligence {
        use crate::model_architecture::{ArchitectureKind, ModelArchitecture};
        use crate::onboarding::model::{ArtifactIdentity, StructureSummary};
        use crate::profiling::ModelProfile;
        use crate::support::{ModelExecutionSupport, RunSupport};
        ModelIntelligence {
            schema_version: 1,
            profile: ModelProfile {
                schema_version: 4,
                fingerprint: Some("model".to_string()),
                path: None,
                architecture: Some("test".to_string()),
                kind: ArchitectureKind::Dense,
                parameters: Some(1),
                file_bytes: 1,
                tensor_payload_bytes: Some(1),
                tensor_count: 1,
                layer_count: Some(1),
                embedding_length: Some(1),
                head_count: Some(1),
                head_count_kv: Some(1),
                head_count_kv_per_layer: None,
                head_count_per_layer: None,
                key_length: None,
                value_length: None,
                sliding_window: None,
                non_kv_state: Vec::new(),
                context_max: Some(256),
                vocab_size: Some(1),
                tokenizer_model: Some("gpt2".to_string()),
                expert_count: None,
                expert_used_count: None,
                quantization: Some("Q4_0".to_string()),
                quantization_mix: Vec::new(),
                legacy_execution_supported: supported,
                forgecore_execution_supported: supported,
                unsupported_tensor_formats: Vec::new(),
                routed_expert_bytes: None,
                estimated_active_weight_bytes: None,
                notes: Vec::new(),
            },
            architecture: ModelArchitecture {
                kind: ArchitectureKind::Dense,
                architecture: Some("test".to_string()),
                layer_count: Some(1),
                nextn_predict_layers: None,
                head_count: Some(1),
                head_count_kv: Some(1),
                embedding_length: Some(1),
                context_max: Some(256),
                expert_count: None,
                expert_used_count: None,
                routed_expert_fraction_bps: None,
                provenance: "test".to_string(),
                notes: Vec::new(),
                head_count_kv_per_layer: None,
                head_count_per_layer: None,
                key_length: None,
                value_length: None,
                sliding_window: None,
                non_kv_state: Vec::new(),
                limitations: Vec::new(),
            },
            structure: StructureSummary {
                kind: ArchitectureKind::Dense,
                layers: Some(1),
                hidden_size: Some(1),
                heads: Some(1),
                kv_heads: Some(1),
                context_max: Some(256),
                vocab_size: Some(1),
                experts: None,
                experts_used: None,
                tensor_count: 1,
                parameter_count: Some(1),
            },
            tasks,
            modalities,
            artifact: ArtifactIdentity {
                fingerprint: Some("model".to_string()),
                method: "test".to_string(),
                file_bytes: 1,
                shard_count: 1,
                architecture: Some("test".to_string()),
                quantization: Some("Q4_0".to_string()),
                complete: true,
                verification: crate::onboarding::model::ArtifactVerification::FastUnverified,
            },
            execution: ModelExecutionSupport {
                architecture: Some("test".to_string()),
                legacy_run: if supported {
                    RunSupport::Supported
                } else {
                    RunSupport::NotYet
                },
                forgecore_run: if supported {
                    RunSupport::Supported
                } else {
                    RunSupport::NotYet
                },
                bounded_cpu_run: if supported {
                    RunSupport::Supported
                } else {
                    RunSupport::NotYet
                },
                gpu_run: if supported {
                    RunSupport::Supported
                } else {
                    RunSupport::NotYet
                },
                unsupported_tensor_formats: Vec::new(),
            },
            classification_reasons: Vec::new(),
            unknown_fields: Vec::new(),
            inspected_at_unix_ms: Some(1),
        }
    }
}
