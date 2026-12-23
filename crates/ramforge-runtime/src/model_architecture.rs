//! GGUF-derived architecture metadata for planning and reporting.
//!
//! Fields come from GGUF metadata only. Missing, array-valued or ambiguous
//! metadata stays explicitly represented instead of being silently collapsed
//! into a scalar assumption. Active parameter fractions are explicitly
//! estimates and do not prove execution.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use ramforge_core::{GgufModel, MetadataValue};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArchitectureKind {
    Dense,
    MixtureOfExperts,
    Unknown,
}

/// Named non-KV state metadata recognized from GGUF (for example SSM or
/// indexer parameters). Presence is recorded explicitly; byte accounting for
/// this state is not invented by the KV cache estimator.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NonKvStateMetadata {
    pub kind: String,
    pub parameters: BTreeMap<String, u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelArchitecture {
    pub kind: ArchitectureKind,
    pub architecture: Option<String>,
    pub layer_count: Option<u64>,
    /// Optional trailing NextN/MTP block count (`nextn_predict_layers`).
    /// `None` means the metadata key is absent (zero trailing blocks).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nextn_predict_layers: Option<u64>,
    pub head_count: Option<u64>,
    pub head_count_kv: Option<u64>,
    /// Per-layer `attention.head_count_kv` array when that metadata is encoded
    /// as an array rather than a scalar. `None` for scalar metadata.
    #[serde(default)]
    pub head_count_kv_per_layer: Option<Vec<u64>>,
    /// Per-layer `attention.head_count` array when encoded as an array.
    #[serde(default)]
    pub head_count_per_layer: Option<Vec<u64>>,
    #[serde(default)]
    pub key_length: Option<u64>,
    #[serde(default)]
    pub value_length: Option<u64>,
    #[serde(default)]
    pub sliding_window: Option<u64>,
    /// Recognized non-KV cache/state metadata (SSM, indexer). Values are
    /// metadata facts; their runtime byte layout and residency are not claimed.
    #[serde(default)]
    pub non_kv_state: Vec<NonKvStateMetadata>,
    pub embedding_length: Option<u64>,
    pub context_max: Option<u64>,
    pub expert_count: Option<u64>,
    pub expert_used_count: Option<u64>,
    /// Routed-expert fraction in basis points (2500 = 25%). Shared weights
    /// are not separated by GGUF metadata, so this is not a complete active
    /// parameter ratio.
    pub routed_expert_fraction_bps: Option<u32>,
    pub provenance: String,
    pub notes: Vec<String>,
    /// Metadata interpretation limitations (incomplete, ambiguous or
    /// unsupported representations). These are not execution errors.
    #[serde(default)]
    pub limitations: Vec<String>,
}

fn arch_metadata<'a>(
    model: &'a GgufModel,
    architecture: Option<&str>,
    suffix: &str,
) -> Option<&'a MetadataValue> {
    let arch = architecture.unwrap_or("unknown");
    [format!("{arch}.{suffix}"), format!("llama.{suffix}")]
        .into_iter()
        .find_map(|key| model.get_metadata(&key))
}

fn scalar_u64_from_value(
    value: &MetadataValue,
    label: &str,
    limitations: &mut Vec<String>,
) -> Option<u64> {
    if let Some(value) = value.as_u64() {
        return Some(value);
    }
    if value.as_array().is_some() {
        limitations.push(format!(
            "{label} is array-valued; scalar value is not assumed"
        ));
    } else {
        limitations.push(format!(
            "{label} has unsupported metadata type {}",
            value.type_name()
        ));
    }
    None
}

fn array_u64_from_value(
    value: &MetadataValue,
    label: &str,
    limitations: &mut Vec<String>,
) -> Option<Vec<u64>> {
    let Some(array) = value.as_array() else {
        limitations.push(format!(
            "{label} is not an array (metadata type {})",
            value.type_name()
        ));
        return None;
    };
    if array.values.is_empty() {
        limitations.push(format!("{label} array is empty"));
        return None;
    }
    let mut values = Vec::with_capacity(array.values.len());
    for (index, value) in array.values.iter().enumerate() {
        match value.as_u64() {
            Some(value) => values.push(value),
            None => {
                limitations.push(format!(
                    "{label}[{index}] is not an unsigned integer (type {})",
                    value.type_name()
                ));
                return None;
            }
        }
    }
    Some(values)
}

fn per_layer_values(
    model: &GgufModel,
    architecture: Option<&str>,
    block_count: Option<u64>,
    suffix: &str,
    limitations: &mut Vec<String>,
) -> (Option<u64>, Option<Vec<u64>>) {
    let label = format!("attention.{suffix}");
    let Some(value) = arch_metadata(model, architecture, &label) else {
        return (None, None);
    };
    if value.as_array().is_some() {
        let values = array_u64_from_value(value, &label, limitations);
        if let (Some(values), Some(layers)) = (values.as_ref(), block_count) {
            if values.len() as u64 != layers {
                limitations.push(format!(
                    "{label} array has {} entries but block_count is {}",
                    values.len(),
                    layers
                ));
            }
        }
        (None, values)
    } else {
        (scalar_u64_from_value(value, &label, limitations), None)
    }
}

fn non_kv_state_metadata(
    model: &GgufModel,
    architecture: Option<&str>,
    limitations: &mut Vec<String>,
) -> Vec<NonKvStateMetadata> {
    let arch = architecture.unwrap_or("unknown");
    let prefixes = [
        ("ssm", format!("{arch}.ssm.")),
        ("indexer", format!("{arch}.attention.indexer.")),
    ];
    let mut state = Vec::new();
    for (kind, prefix) in prefixes {
        let mut parameters = BTreeMap::new();
        for (key, value) in &model.metadata {
            let Some(suffix) = key.strip_prefix(&prefix) else {
                continue;
            };
            if let Some(number) = value.as_u64() {
                parameters.insert(suffix.to_string(), number);
            } else if value.as_array().is_some() {
                limitations.push(format!(
                    "non-KV state metadata '{key}' is array-valued and omitted from the scalar parameter summary"
                ));
            } else {
                limitations.push(format!(
                    "non-KV state metadata '{key}' has unsupported type {} and is omitted from parameter summary",
                    value.type_name()
                ));
            }
        }
        if !parameters.is_empty() {
            state.push(NonKvStateMetadata {
                kind: kind.to_string(),
                parameters,
            });
        }
    }
    state
}

pub fn inspect_architecture(model: &GgufModel) -> ModelArchitecture {
    let info = model.info();
    let architecture = info.architecture.clone();
    let expert_count = info.expert_count;
    let expert_used = info.expert_used_count;
    let kind = match (expert_count, expert_used) {
        (Some(count), Some(used)) if count > 1 && used > 0 => ArchitectureKind::MixtureOfExperts,
        (Some(_), _) => ArchitectureKind::Unknown,
        _ => ArchitectureKind::Dense,
    };
    let routed_fraction = expert_count
        .filter(|count| *count > 0)
        .zip(expert_used)
        .map(|(count, used)| {
            u32::try_from(used.saturating_mul(10_000) / count).unwrap_or(u32::MAX)
        });
    let mut limitations = Vec::new();
    let (head_count, head_count_per_layer) = per_layer_values(
        model,
        architecture.as_deref(),
        info.block_count,
        "head_count",
        &mut limitations,
    );
    let (head_count_kv, head_count_kv_per_layer) = per_layer_values(
        model,
        architecture.as_deref(),
        info.block_count,
        "head_count_kv",
        &mut limitations,
    );
    let key_length = arch_metadata(model, architecture.as_deref(), "attention.key_length")
        .and_then(|value| scalar_u64_from_value(value, "attention.key_length", &mut limitations));
    let value_length = arch_metadata(model, architecture.as_deref(), "attention.value_length")
        .and_then(|value| scalar_u64_from_value(value, "attention.value_length", &mut limitations));
    let sliding_window = arch_metadata(model, architecture.as_deref(), "attention.sliding_window")
        .and_then(|value| {
            scalar_u64_from_value(value, "attention.sliding_window", &mut limitations)
        });
    let nextn_predict_layers =
        arch_metadata(model, architecture.as_deref(), "nextn_predict_layers").and_then(|value| {
            scalar_u64_from_value(value, "nextn_predict_layers", &mut limitations)
        });
    let non_kv_state = non_kv_state_metadata(model, architecture.as_deref(), &mut limitations);
    if let Some(values) = &head_count_kv_per_layer {
        if values.contains(&0) {
            let zero_count = values.iter().filter(|value| **value == 0).count();
            limitations.push(format!(
                "per-layer attention.head_count_kv contains {zero_count} zero entries; generic KV accounting refuses zero entries unless an architecture-specific validated layout accounts for them"
            ));
        }
    }
    if !non_kv_state.is_empty() {
        limitations.push(format!(
            "non-KV state metadata present ({}); these bytes are not included in generic KV/weight estimates unless an architecture-specific validated layout accounts for them",
            non_kv_state
                .iter()
                .map(|state| state.kind.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    if info.block_count.is_none() {
        limitations.push("block_count metadata is unavailable".to_string());
    }
    if info.embedding_length.is_none() {
        limitations.push("embedding_length metadata is unavailable".to_string());
    }
    let mut notes = Vec::new();
    if kind == ArchitectureKind::MixtureOfExperts {
        notes.push(
            "routed expert fraction is not a complete active-parameter ratio; shared weights are unknown"
                .to_string(),
        );
    }
    if kind == ArchitectureKind::Unknown {
        notes.push("expert metadata is incomplete".to_string());
    }
    ModelArchitecture {
        kind,
        architecture,
        layer_count: info.block_count,
        nextn_predict_layers,
        head_count,
        head_count_kv,
        head_count_kv_per_layer,
        head_count_per_layer,
        key_length,
        value_length,
        sliding_window,
        non_kv_state,
        embedding_length: info.embedding_length,
        context_max: info.context_length,
        expert_count,
        expert_used_count: expert_used,
        routed_expert_fraction_bps: routed_fraction,
        provenance: "GGUF metadata".to_string(),
        notes,
        limitations,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use ramforge_core::{GgmlType, MetadataValue, TensorDescriptor};

    use super::*;

    fn model(metadata: BTreeMap<String, MetadataValue>) -> GgufModel {
        GgufModel {
            path: std::path::PathBuf::from("/m"),
            file_size: 1,
            version: 3,
            metadata,
            tensors: vec![TensorDescriptor {
                name: "x".to_string(),
                dimensions: vec![1],
                ggml_type: GgmlType::F32,
                offset: 0,
                file_offset: 0,
                byte_length: Some(4),
                num_elements: 1,
            }],
            alignment: 32,
            data_start_offset: 0,
        }
    }

    fn base() -> BTreeMap<String, MetadataValue> {
        let mut values = BTreeMap::new();
        values.insert(
            "general.architecture".to_string(),
            MetadataValue::String("llama".to_string()),
        );
        values
    }

    fn u64_array(values: &[u64]) -> MetadataValue {
        MetadataValue::Array(ramforge_core::types::ArrayValue {
            element_type: ramforge_core::types::GgufValueType::UInt64,
            values: values
                .iter()
                .map(|value| MetadataValue::UInt64(*value))
                .collect(),
        })
    }

    #[test]
    fn dense_architecture_is_detected_without_expert_metadata() {
        let architecture = inspect_architecture(&model(base()));
        assert_eq!(architecture.kind, ArchitectureKind::Dense);
        assert_eq!(architecture.architecture.as_deref(), Some("llama"));
    }

    #[test]
    fn moe_metadata_is_explicit_and_fraction_is_estimated() {
        let mut metadata = base();
        metadata.insert("llama.expert_count".to_string(), MetadataValue::UInt64(8));
        metadata.insert(
            "llama.expert_used_count".to_string(),
            MetadataValue::UInt64(2),
        );
        let architecture = inspect_architecture(&model(metadata));
        assert_eq!(architecture.kind, ArchitectureKind::MixtureOfExperts);
        assert_eq!(architecture.routed_expert_fraction_bps, Some(2500));
        assert!(architecture
            .notes
            .iter()
            .any(|note| note.contains("shared")));
    }

    #[test]
    fn incomplete_expert_metadata_is_unknown() {
        let mut metadata = base();
        metadata.insert("llama.expert_count".to_string(), MetadataValue::UInt64(8));
        let architecture = inspect_architecture(&model(metadata));
        assert_eq!(architecture.kind, ArchitectureKind::Unknown);
    }

    #[test]
    fn per_layer_kv_and_non_kv_state_metadata_are_represented() {
        let mut metadata = base();
        metadata.insert("llama.block_count".to_string(), MetadataValue::UInt64(4));
        metadata.insert(
            "llama.attention.head_count".to_string(),
            MetadataValue::UInt64(16),
        );
        metadata.insert(
            "llama.attention.head_count_kv".to_string(),
            u64_array(&[1, 0, 2, 1]),
        );
        metadata.insert(
            "llama.attention.key_length".to_string(),
            MetadataValue::UInt64(256),
        );
        metadata.insert(
            "llama.attention.value_length".to_string(),
            MetadataValue::UInt64(192),
        );
        metadata.insert(
            "llama.ssm.state_size".to_string(),
            MetadataValue::UInt64(128),
        );
        metadata.insert(
            "llama.ssm.inner_size".to_string(),
            MetadataValue::UInt64(1536),
        );
        metadata.insert(
            "llama.attention.indexer.top_k".to_string(),
            MetadataValue::UInt64(2048),
        );
        let architecture = inspect_architecture(&model(metadata));
        assert_eq!(architecture.head_count, Some(16));
        assert_eq!(architecture.head_count_kv, None);
        assert_eq!(architecture.head_count_kv_per_layer, Some(vec![1, 0, 2, 1]));
        assert_eq!(architecture.key_length, Some(256));
        assert_eq!(architecture.value_length, Some(192));
        assert_eq!(architecture.non_kv_state.len(), 2);
        assert_eq!(architecture.non_kv_state[0].kind, "ssm");
        assert_eq!(
            architecture.non_kv_state[0].parameters.get("state_size"),
            Some(&128)
        );
        assert_eq!(architecture.non_kv_state[1].kind, "indexer");
        assert!(architecture
            .limitations
            .iter()
            .any(|note| note.contains("non-KV state") && note.contains("not included")));
        assert!(architecture
            .limitations
            .iter()
            .any(|note| note.contains("zero entries")));
    }

    #[test]
    fn invalid_per_layer_metadata_is_limited_not_assumed() {
        let mut metadata = base();
        metadata.insert("llama.block_count".to_string(), MetadataValue::UInt64(3));
        metadata.insert(
            "llama.attention.head_count_kv".to_string(),
            u64_array(&[1, 2]),
        );
        metadata.insert(
            "llama.attention.key_length".to_string(),
            MetadataValue::String("not-a-number".to_string()),
        );
        let architecture = inspect_architecture(&model(metadata));
        assert_eq!(architecture.head_count_kv_per_layer, Some(vec![1, 2]));
        assert_eq!(architecture.key_length, None);
        assert!(architecture
            .limitations
            .iter()
            .any(|note| note.contains("block_count is 3")));
        assert!(architecture
            .limitations
            .iter()
            .any(|note| note.contains("attention.key_length")
                && note.contains("unsupported metadata type")));
    }

    #[test]
    fn nextn_predict_layers_is_preserved_as_optional_metadata() {
        let architecture = inspect_architecture(&model(base()));
        assert_eq!(architecture.nextn_predict_layers, None);
        let mut metadata = base();
        metadata.insert(
            "llama.nextn_predict_layers".to_string(),
            MetadataValue::UInt64(1),
        );
        let architecture = inspect_architecture(&model(metadata));
        assert_eq!(architecture.nextn_predict_layers, Some(1));
    }
}
