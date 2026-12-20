//! Structural model intelligence and task/modality classification.
//!
//! Classification is evidence-based: GGUF architecture and metadata first,
//! names only as a secondary hint. Ambiguous models remain `Unknown`.

use serde::{Deserialize, Serialize};

use ramforge_core::GgufModel;

use crate::model_architecture::{inspect_architecture, ArchitectureKind, ModelArchitecture};
use crate::profiling::{model_profile, ModelProfile};
use crate::support::{model_execution_support, ModelExecutionSupport};

pub const MODEL_INTELLIGENCE_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskKind {
    TextGeneration,
    Embedding,
    Reranking,
    SpeechRecognition,
    TextToSpeech,
    Ocr,
    ImageGeneration,
    ImageUnderstanding,
    VideoUnderstanding,
    MultimodalGeneration,
    Other,
    Unknown,
}

impl TaskKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::TextGeneration => "text-generation",
            Self::Embedding => "embedding",
            Self::Reranking => "reranking",
            Self::SpeechRecognition => "speech-recognition",
            Self::TextToSpeech => "text-to-speech",
            Self::Ocr => "ocr",
            Self::ImageGeneration => "image-generation",
            Self::ImageUnderstanding => "image-understanding",
            Self::VideoUnderstanding => "video-understanding",
            Self::MultimodalGeneration => "multimodal-generation",
            Self::Other => "other",
            Self::Unknown => "unknown",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Modality {
    Text,
    Audio,
    Image,
    Video,
    ThreeD,
    Unknown,
}

impl Modality {
    pub fn label(self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::Audio => "audio",
            Self::Image => "image",
            Self::Video => "video",
            Self::ThreeD => "3d",
            Self::Unknown => "unknown",
        }
    }
}

/// Bounded artifact identity. The fingerprint is not a cryptographic hash; it
/// samples a bounded header and includes the exact file size.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArtifactVerification {
    /// Fast header sample + size; not cryptographic.
    #[default]
    FastUnverified,
    /// A complete artifact hash was computed and cached.
    CompleteCached,
    /// Some shards or metadata were unavailable.
    Incomplete,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactIdentity {
    pub fingerprint: Option<String>,
    pub method: String,
    pub file_bytes: u64,
    pub shard_count: usize,
    pub architecture: Option<String>,
    pub quantization: Option<String>,
    pub complete: bool,
    #[serde(default)]
    pub verification: ArtifactVerification,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StructureSummary {
    pub kind: ArchitectureKind,
    pub layers: Option<u64>,
    pub hidden_size: Option<u64>,
    pub heads: Option<u64>,
    pub kv_heads: Option<u64>,
    pub context_max: Option<u64>,
    pub vocab_size: Option<u64>,
    pub experts: Option<u64>,
    pub experts_used: Option<u64>,
    pub tensor_count: usize,
    pub parameter_count: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelIntelligence {
    pub schema_version: u32,
    pub profile: ModelProfile,
    pub architecture: ModelArchitecture,
    pub structure: StructureSummary,
    pub tasks: Vec<TaskKind>,
    pub modalities: Vec<Modality>,
    pub artifact: ArtifactIdentity,
    pub execution: ModelExecutionSupport,
    pub classification_reasons: Vec<String>,
    pub unknown_fields: Vec<String>,
    pub inspected_at_unix_ms: Option<u64>,
}

impl ModelIntelligence {
    /// Exact model identity; `None` means an exact profile must not be applied.
    pub fn fingerprint(&self) -> Option<&str> {
        self.artifact.fingerprint.as_deref()
    }

    pub fn supports_task(&self, task: TaskKind) -> bool {
        self.tasks.contains(&task)
    }

    pub fn classified_task(&self) -> TaskKind {
        self.tasks
            .iter()
            .copied()
            .find(|task| *task != TaskKind::Unknown)
            .unwrap_or(TaskKind::Unknown)
    }
}

fn has_metadata_prefix(model: &GgufModel, prefix: &str) -> bool {
    model.metadata.keys().any(|key| key.starts_with(prefix))
}

fn add_task(tasks: &mut Vec<TaskKind>, reasons: &mut Vec<String>, task: TaskKind, reason: &str) {
    if !tasks.contains(&task) {
        tasks.push(task);
        reasons.push(reason.to_string());
    }
}

fn add_modality(
    modalities: &mut Vec<Modality>,
    reasons: &mut Vec<String>,
    modality: Modality,
    reason: &str,
) {
    if !modalities.contains(&modality) {
        modalities.push(modality);
        reasons.push(reason.to_string());
    }
}

/// Inspect a loaded GGUF model. This performs no execution and does not mutate
/// the model.
pub fn inspect_model(model: &GgufModel) -> ModelIntelligence {
    let profile = model_profile(model);
    let architecture = inspect_architecture(model);
    let execution = model_execution_support(model);
    let info = model.info();
    let architecture_name = info
        .architecture
        .as_deref()
        .unwrap_or("")
        .to_ascii_lowercase();
    let name = info.name.as_deref().unwrap_or("").to_ascii_lowercase();
    let description = info
        .description
        .as_deref()
        .unwrap_or("")
        .to_ascii_lowercase();
    let mut tasks = Vec::new();
    let mut modalities = Vec::new();
    let mut reasons = Vec::new();

    if has_metadata_prefix(model, "stt.") || architecture_name.contains("whisper") {
        add_task(
            &mut tasks,
            &mut reasons,
            TaskKind::SpeechRecognition,
            "STT metadata or whisper architecture",
        );
        add_modality(
            &mut modalities,
            &mut reasons,
            Modality::Audio,
            "speech input",
        );
    }

    if architecture_name.contains("idol") || has_metadata_prefix(model, "idol.") {
        add_task(
            &mut tasks,
            &mut reasons,
            TaskKind::ImageGeneration,
            "Idol decoder metadata",
        );
        add_modality(
            &mut modalities,
            &mut reasons,
            Modality::Image,
            "image/3D decoder",
        );
        add_modality(
            &mut modalities,
            &mut reasons,
            Modality::ThreeD,
            "octree/Gaussian decoder",
        );
    }

    if architecture_name.contains("clip")
        || architecture_name.contains("llava")
        || architecture_name.contains("mllama")
        || architecture_name.contains("qwen2vl")
        || architecture_name.contains("internvl")
        || has_metadata_prefix(model, "clip.")
        || has_metadata_prefix(model, "vision.")
    {
        add_task(
            &mut tasks,
            &mut reasons,
            TaskKind::ImageUnderstanding,
            "vision projector or multimodal metadata",
        );
        add_modality(
            &mut modalities,
            &mut reasons,
            Modality::Image,
            "vision encoder",
        );
    }

    if architecture_name.contains("bark")
        || architecture_name.contains("parler")
        || architecture_name.contains("xtts")
        || has_metadata_prefix(model, "tts.")
    {
        add_task(
            &mut tasks,
            &mut reasons,
            TaskKind::TextToSpeech,
            "TTS architecture metadata",
        );
        add_modality(
            &mut modalities,
            &mut reasons,
            Modality::Audio,
            "speech output",
        );
    }

    let embedding_hint = architecture_name.contains("bert")
        || architecture_name.contains("nomic")
        || architecture_name.contains("jina")
        || architecture_name.contains("gte")
        || architecture_name.contains("bge")
        || model
            .metadata
            .keys()
            .any(|key| key.contains("pooling_type"));
    if embedding_hint {
        add_task(
            &mut tasks,
            &mut reasons,
            TaskKind::Embedding,
            "encoder/pooling metadata suggests embeddings",
        );
        add_modality(
            &mut modalities,
            &mut reasons,
            Modality::Text,
            "text embeddings",
        );
    } else if architecture_name.contains("rerank")
        || name.contains("rerank")
        || description.contains("rerank")
    {
        add_task(
            &mut tasks,
            &mut reasons,
            TaskKind::Reranking,
            "reranker naming/metadata",
        );
        add_modality(
            &mut modalities,
            &mut reasons,
            Modality::Text,
            "text reranking",
        );
    }

    let non_text_architecture = matches!(
        architecture_name.as_str(),
        "whisper" | "idol" | "wav2vec" | "wav2vec2" | "bark" | "parler" | "xtts"
    ) || architecture_name.contains("clip")
        || architecture_name.contains("vision");
    let known_decoder = matches!(
        architecture_name.as_str(),
        "llama"
            | "qwen2"
            | "qwen3"
            | "qwen2moe"
            | "qwen3moe"
            | "deepseek2"
            | "gptneox"
            | "gpt2"
            | "phi3"
            | "mistral"
            | "mixtral"
            | "gemma"
            | "gemma2"
            | "lfm3"
            | "glm"
            | "command-r"
    );
    let structural_decoder = matches!(
        architecture.kind,
        ArchitectureKind::Dense | ArchitectureKind::MixtureOfExperts
    ) && info.block_count.is_some()
        && info.tokenizer_model.is_some();
    let text_generation =
        !embedding_hint && !non_text_architecture && (known_decoder || structural_decoder);
    if text_generation {
        add_task(
            &mut tasks,
            &mut reasons,
            TaskKind::TextGeneration,
            "decoder architecture with token vocabulary",
        );
        add_modality(
            &mut modalities,
            &mut reasons,
            Modality::Text,
            "text input/output",
        );
    }

    if tasks.is_empty() {
        add_task(
            &mut tasks,
            &mut reasons,
            TaskKind::Unknown,
            "no task evidence in metadata",
        );
        add_modality(
            &mut modalities,
            &mut reasons,
            Modality::Unknown,
            "no modality evidence in metadata",
        );
    }
    if tasks.len() > 1
        && tasks.iter().any(|task| {
            matches!(
                task,
                TaskKind::ImageUnderstanding | TaskKind::SpeechRecognition
            )
        })
        && tasks.contains(&TaskKind::TextGeneration)
    {
        add_task(
            &mut tasks,
            &mut reasons,
            TaskKind::MultimodalGeneration,
            "multiple generation modalities",
        );
    }

    let mut unknown_fields = Vec::new();
    if info.architecture.is_none() {
        unknown_fields.push("general.architecture".to_string());
    }
    if info.block_count.is_none() {
        unknown_fields.push("block_count".to_string());
    }
    if info.embedding_length.is_none() {
        unknown_fields.push("embedding_length".to_string());
    }
    if info.head_count.is_none() {
        unknown_fields.push("head_count".to_string());
    }
    if info.head_count_kv.is_none() && architecture.head_count_kv_per_layer.is_none() {
        unknown_fields.push("head_count_kv".to_string());
    }
    if info.expert_count.is_none() {
        unknown_fields.push("expert_count".to_string());
    }
    if info.tokenizer_model.is_none() {
        unknown_fields.push("tokenizer_model".to_string());
    }

    let structure = StructureSummary {
        kind: architecture.kind,
        layers: info.block_count,
        hidden_size: info.embedding_length,
        heads: info.head_count,
        kv_heads: info.head_count_kv,
        context_max: info.context_length,
        vocab_size: info.vocab_size.map(|value| value as u64),
        experts: info.expert_count,
        experts_used: info.expert_used_count,
        tensor_count: model.tensors.len(),
        parameter_count: profile.parameters,
    };

    ModelIntelligence {
        schema_version: MODEL_INTELLIGENCE_SCHEMA_VERSION,
        artifact: ArtifactIdentity {
            fingerprint: profile.fingerprint.clone(),
            method: "GGUF header sample + exact file size (FNV-1a, non-cryptographic)".to_string(),
            file_bytes: model.file_size,
            shard_count: 1,
            architecture: info.architecture.clone(),
            quantization: profile.quantization.clone(),
            complete: profile.fingerprint.is_some() && info.architecture.is_some(),
            verification: ArtifactVerification::FastUnverified,
        },
        profile,
        architecture,
        structure,
        tasks,
        modalities,
        execution,
        classification_reasons: reasons,
        unknown_fields,
        inspected_at_unix_ms: crate::profiling::now_unix_ms(),
    }
}

/// Inspect a model-set, including all shard headers in the fast fingerprint.
///
/// This does not claim cryptographic identity. A multi-shard model gets
/// `shard_count > 1` and a fingerprint that changes if any shard header/size
/// changes. Missing or unreadable shards keep verification incomplete.
pub fn inspect_model_set(
    model: &GgufModel,
    shard_paths: &[std::path::PathBuf],
) -> ModelIntelligence {
    let mut intelligence = inspect_model(model);
    if shard_paths.len() > 1 {
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        let mut total = 0u64;
        let mut readable = true;
        for (index, path) in shard_paths.iter().enumerate() {
            let metadata = match std::fs::metadata(path) {
                Ok(metadata) => metadata,
                Err(_) => {
                    readable = false;
                    break;
                }
            };
            total = total.saturating_add(metadata.len());
            hash ^= index as u64;
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            hash ^= metadata.len();
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            let mut file = match std::fs::File::open(path) {
                Ok(file) => file,
                Err(_) => {
                    readable = false;
                    break;
                }
            };
            let mut header = vec![0u8; 64 * 1024];
            use std::io::Read;
            let read = match file.read(&mut header) {
                Ok(read) => read,
                Err(_) => {
                    readable = false;
                    break;
                }
            };
            for byte in &header[..read] {
                hash ^= u64::from(*byte);
                hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        if readable {
            intelligence.artifact.fingerprint = Some(format!(
                "fnv1a64:{hash:016x}:shards={}:size={total}",
                shard_paths.len()
            ));
            intelligence.artifact.method = format!(
                "multi-shard GGUF headers + exact shard sizes (FNV-1a, non-cryptographic), {} shards",
                shard_paths.len()
            );
            intelligence.artifact.shard_count = shard_paths.len();
            intelligence.artifact.file_bytes = total;
            intelligence.artifact.verification = ArtifactVerification::FastUnverified;
        } else {
            intelligence.artifact.verification = ArtifactVerification::Incomplete;
            intelligence
                .unknown_fields
                .push("complete shard set".to_string());
        }
    }
    intelligence
}

#[cfg(test)]
mod tests {
    use super::*;
    use ramforge_core::{GgmlType, MetadataValue, TensorDescriptor};
    use std::collections::BTreeMap;

    fn model(architecture: &str, extra: &[(&str, MetadataValue)]) -> GgufModel {
        let mut metadata = BTreeMap::new();
        metadata.insert(
            "general.architecture".to_string(),
            MetadataValue::String(architecture.to_string()),
        );
        metadata.insert(
            "general.name".to_string(),
            MetadataValue::String(format!("{architecture}-test")),
        );
        for (key, value) in extra {
            metadata.insert((*key).to_string(), value.clone());
        }
        GgufModel {
            path: std::path::PathBuf::from("/tmp/model.gguf"),
            file_size: 1024,
            version: 3,
            metadata,
            tensors: vec![TensorDescriptor {
                name: "blk.0.attn_q.weight".to_string(),
                dimensions: vec![8, 8],
                ggml_type: GgmlType::F32,
                offset: 0,
                file_offset: 0,
                byte_length: Some(256),
                num_elements: 64,
            }],
            alignment: 32,
            data_start_offset: 0,
        }
    }

    #[test]
    fn qwen_is_text_generation() {
        let intelligence = inspect_model(&model("qwen2", &[]));
        assert!(intelligence.supports_task(TaskKind::TextGeneration));
        assert!(intelligence.modalities.contains(&Modality::Text));
        assert_eq!(intelligence.classified_task(), TaskKind::TextGeneration);
    }

    #[test]
    fn whisper_is_speech_recognition() {
        let intelligence = inspect_model(&model(
            "whisper",
            &[("stt.frontend.sample_rate", MetadataValue::UInt32(16_000))],
        ));
        assert!(intelligence.supports_task(TaskKind::SpeechRecognition));
        assert!(intelligence.modalities.contains(&Modality::Audio));
    }

    #[test]
    fn idol_is_image_generation_not_text() {
        let intelligence = inspect_model(&model(
            "idol",
            &[("idol.version", MetadataValue::UInt32(1))],
        ));
        assert!(intelligence.supports_task(TaskKind::ImageGeneration));
        assert!(!intelligence.supports_task(TaskKind::TextGeneration));
        assert!(intelligence.modalities.contains(&Modality::ThreeD));
    }

    #[test]
    fn bert_with_pooling_is_embedding() {
        let intelligence = inspect_model(&model(
            "bert",
            &[("bert.pooling_type", MetadataValue::UInt32(1))],
        ));
        assert!(intelligence.supports_task(TaskKind::Embedding));
        assert!(!intelligence.supports_task(TaskKind::TextGeneration));
    }

    #[test]
    fn unknown_architecture_stays_unknown() {
        let intelligence = inspect_model(&model("phonon", &[]));
        assert!(intelligence.supports_task(TaskKind::Unknown));
        assert!(intelligence
            .unknown_fields
            .contains(&"block_count".to_string()));
    }

    #[test]
    fn modifying_the_artifact_changes_the_fast_fingerprint() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("model.gguf");
        std::fs::write(&path, vec![1u8; 4096]).unwrap();
        let mut model = model("qwen2", &[]);
        model.path = path.clone();
        let first = inspect_model(&model).artifact.fingerprint;
        let mut bytes = vec![1u8; 4096];
        bytes[10] = 9;
        std::fs::write(&path, bytes).unwrap();
        let second = inspect_model(&model).artifact.fingerprint;
        assert_ne!(first, second);
    }

    #[test]
    fn multi_shard_fingerprint_includes_every_shard() {
        let directory = tempfile::tempdir().unwrap();
        let first = directory.path().join("model-00001-of-00002.gguf");
        let second = directory.path().join("model-00002-of-00002.gguf");
        std::fs::write(&first, vec![1u8; 2048]).unwrap();
        std::fs::write(&second, vec![2u8; 2048]).unwrap();
        let mut model = model("qwen2", &[]);
        model.path = first.clone();
        let one = inspect_model_set(&model, &[first.clone()]);
        let two = inspect_model_set(&model, &[first.clone(), second.clone()]);
        assert_eq!(one.artifact.shard_count, 1);
        assert_eq!(two.artifact.shard_count, 2);
        assert_ne!(one.artifact.fingerprint, two.artifact.fingerprint);
        assert_eq!(
            two.artifact.verification,
            ArtifactVerification::FastUnverified
        );
        std::fs::write(&second, vec![3u8; 2048]).unwrap();
        let changed = inspect_model_set(&model, &[first, second]);
        assert_ne!(two.artifact.fingerprint, changed.artifact.fingerprint);
    }

    #[test]
    fn missing_shard_marks_identity_incomplete() {
        let directory = tempfile::tempdir().unwrap();
        let first = directory.path().join("model-00001-of-00002.gguf");
        let missing = directory.path().join("model-00002-of-00002.gguf");
        std::fs::write(&first, vec![1u8; 2048]).unwrap();
        let mut model = model("qwen2", &[]);
        model.path = first.clone();
        let result = inspect_model_set(&model, &[first, missing]);
        assert_eq!(
            result.artifact.verification,
            ArtifactVerification::Incomplete
        );
    }

    #[test]
    fn fingerprint_is_present_for_local_model() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("model.gguf");
        std::fs::write(&path, vec![0u8; 2048]).unwrap();
        let mut model = model("llama", &[]);
        model.path = path;
        let intelligence = inspect_model(&model);
        assert!(intelligence.artifact.fingerprint.is_some());
        assert!(intelligence.artifact.method.contains("FNV-1a"));
    }
}
