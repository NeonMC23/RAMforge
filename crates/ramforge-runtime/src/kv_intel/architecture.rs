//! Architecture-derived KV dimensions and memory estimates.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use ramforge_core::GgufModel;

use crate::context_config::KvCacheType;
use crate::model_architecture::{inspect_architecture, ModelArchitecture, NonKvStateMetadata};
use crate::profiling::ModelProfile;

pub const KV_ARCH_SCHEMA_VERSION: u32 = 1;

/// ggml CPU tensor allocation alignment at the adopted native pin
/// (`ggml/src/ggml-impl.h`, `TENSOR_ALIGNMENT`).
const GGML_CPU_TENSOR_ALIGNMENT: u64 = 32;

/// Fixed architecture constant from adopted `models/nemochonk.cpp`:
/// `hparams.ssm_householder_count = 3`.
const NEMOCHONK_SSM_HOUSEHOLDER_COUNT: u64 = 3;

/// Validated hybrid state layout for the adopted NemoChonk architecture.
///
/// The fields are derived from GGUF metadata and the adopted native source
/// (`models/nemochonk.cpp`, `llama-memory-hybrid-idx.cpp`,
/// `llama-memory-recurrent.cpp`, `llama-kv-cache.cpp`). This is intentionally
/// gated to the exact metadata shape the adopted native loader accepts; any
/// variant outside that shape stays unknown rather than being guessed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HybridStateLayout {
    pub layout: String,
    pub attention_layers: u64,
    pub recurrent_layers: u64,
    pub indexer_layers: u64,
    /// Head dimension of the K-only per-token indexer side cache.
    pub indexer_head_dim: u64,
    /// Conv-history elements per recurrent layer per cell (`n_embd_r`).
    pub ssm_conv_state_elements: u64,
    /// Recurrent state elements per recurrent layer per cell (`n_embd_s`).
    pub ssm_recurrent_state_elements: u64,
    /// Native recurrent cache type is forced to F32 in `create_memory`.
    pub ssm_bytes_per_element: u64,
    pub assumptions: Vec<String>,
}

/// Component breakdown for an architecture-derived hybrid context state.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvStateBreakdown {
    pub attention_kv_bytes: u64,
    pub indexer_cache_bytes: u64,
    pub recurrent_state_bytes: u64,
    pub total_state_bytes: u64,
}

/// Layer-aware placement split for a validated hybrid context state.
///
/// The total always equals the full architecture-derived estimate. Device
/// bytes cover the transformer layers offloaded to the GPU; host bytes cover
/// the layers left on the CPU. This lets admission charge each side for the
/// state that actually lives there instead of inventing a split from a model
/// name or fingerprint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HybridStatePlacementSplit {
    pub allocated_context_tokens: u64,
    pub total_state_bytes: u64,
    pub device_state_bytes: u64,
    pub host_state_bytes: u64,
    pub device_attention_kv_bytes: u64,
    pub device_indexer_cache_bytes: u64,
    pub device_recurrent_state_bytes: u64,
    pub host_attention_kv_bytes: u64,
    pub host_indexer_cache_bytes: u64,
    pub host_recurrent_state_bytes: u64,
    pub device_attention_layers: u64,
    pub device_recurrent_layers: u64,
    pub host_attention_layers: u64,
    pub host_recurrent_layers: u64,
}

fn required_metadata_param(
    params: &BTreeMap<String, u64>,
    kind: &str,
    key: &str,
) -> Result<u64, String> {
    params
        .get(key)
        .copied()
        .ok_or_else(|| format!("missing {kind}.{key} metadata"))
}

impl HybridStateLayout {
    /// Return `Ok(None)` for architectures other than `nemochonk`.
    /// For `nemochonk`, validate every metadata fact that determines the
    /// native state layout; unsupported variants return `Err` so RAMforge
    /// keeps the requirement unknown.
    pub fn from_architecture(metadata: &ModelArchitecture) -> Result<Option<Self>, String> {
        if metadata.architecture.as_deref() != Some("nemochonk") {
            return Ok(None);
        }
        if metadata.nextn_predict_layers.unwrap_or(0) != 0 {
            return Err(
                "NextN/MTP draft layers are not part of the default NemoChonk trunk-state layout"
                    .to_string(),
            );
        }
        if metadata.sliding_window.is_some() {
            return Err(
                "sliding-window metadata is outside the adopted NemoChonk hybrid memory layout"
                    .to_string(),
            );
        }
        let layers = metadata
            .layer_count
            .filter(|layers| *layers > 0)
            .ok_or_else(|| "layer count is unavailable or zero".to_string())?;
        if metadata.head_count_per_layer.is_some() {
            return Err(
                "per-layer attention.head_count is outside the adopted NemoChonk layout"
                    .to_string(),
            );
        }
        let query_heads = metadata
            .head_count
            .filter(|heads| *heads > 0)
            .ok_or_else(|| "NemoChonk query head count is unavailable or zero".to_string())?;
        let values = metadata.head_count_kv_per_layer.as_ref().ok_or_else(|| {
            "NemoChonk per-layer attention.head_count_kv is unavailable".to_string()
        })?;
        if values.len() as u64 != layers {
            return Err(format!(
                "per-layer attention.head_count_kv array has {} entries but layer count is {}",
                values.len(),
                layers
            ));
        }
        let mut attention_layers = 0u64;
        let mut recurrent_layers = 0u64;
        for value in values {
            match value {
                0 => recurrent_layers += 1,
                1 => attention_layers += 1,
                other => {
                    return Err(format!(
                        "unsupported NemoChonk attention.head_count_kv value {other}; expected 0 (recurrent SSM) or 1 (attention)"
                    ))
                }
            }
        }
        if attention_layers == 0 || recurrent_layers == 0 {
            return Err(
                "NemoChonk hybrid layout requires both attention and recurrent layers".to_string(),
            );
        }
        let key_dim = metadata
            .key_length
            .filter(|value| *value > 0)
            .ok_or_else(|| "NemoChonk attention.key_length is unavailable or zero".to_string())?;
        let value_dim = metadata
            .value_length
            .filter(|value| *value > 0)
            .ok_or_else(|| "NemoChonk attention.value_length is unavailable or zero".to_string())?;
        if key_dim != value_dim {
            return Err(
                "NemoChonk attention.key_length and attention.value_length must match".to_string(),
            );
        }

        let ssm_matches: Vec<&NonKvStateMetadata> = metadata
            .non_kv_state
            .iter()
            .filter(|state| state.kind == "ssm")
            .collect();
        if ssm_matches.len() != 1 {
            return Err("NemoChonk ssm metadata is missing or duplicated".to_string());
        }
        let ssm = &ssm_matches[0].parameters;
        let state_size = required_metadata_param(ssm, "ssm", "state_size")?;
        let group_count = required_metadata_param(ssm, "ssm", "group_count")?;
        let inner_size = required_metadata_param(ssm, "ssm", "inner_size")?;
        let conv_kernel = required_metadata_param(ssm, "ssm", "conv_kernel")?;
        let time_step_rank = required_metadata_param(ssm, "ssm", "time_step_rank")?;
        // These invariants mirror the adopted native NemoChonk loader; a
        // different configuration is rejected there (or would change layout).
        if state_size != 128 {
            return Err(format!(
                "unsupported NemoChonk ssm.state_size {state_size}; adopted native layout requires 128"
            ));
        }
        if conv_kernel != 4 {
            return Err(format!(
                "unsupported NemoChonk ssm.conv_kernel {conv_kernel}; adopted native layout requires 4"
            ));
        }
        if group_count == 0 || group_count > 256 {
            return Err(format!(
                "unsupported NemoChonk ssm.group_count {group_count}; expected 1..=256"
            ));
        }
        if time_step_rank != group_count {
            return Err(format!(
                "unsupported NemoChonk ssm.time_step_rank {time_step_rank}; expected ssm.group_count {group_count}"
            ));
        }
        if inner_size != 64u64.saturating_mul(group_count) {
            return Err(format!(
                "unsupported NemoChonk ssm.inner_size {inner_size}; expected 64 * ssm.group_count"
            ));
        }
        let q = group_count
            .checked_mul(state_size)
            .ok_or_else(|| "NemoChonk SSM conv-state arithmetic overflowed".to_string())?;
        let q_plus_inner = q
            .checked_add(inner_size)
            .ok_or_else(|| "NemoChonk SSM conv-state arithmetic overflowed".to_string())?;
        let householder_terms = NEMOCHONK_SSM_HOUSEHOLDER_COUNT
            .checked_mul(q_plus_inner)
            .ok_or_else(|| "NemoChonk SSM conv-state arithmetic overflowed".to_string())?;
        let channels = q
            .checked_add(householder_terms)
            .ok_or_else(|| "NemoChonk SSM conv-state arithmetic overflowed".to_string())?;
        let ssm_conv_state_elements = (conv_kernel - 1)
            .checked_mul(channels)
            .ok_or_else(|| "NemoChonk SSM conv-state arithmetic overflowed".to_string())?;
        let ssm_recurrent_state_elements = state_size
            .checked_mul(state_size)
            .and_then(|value| value.checked_mul(group_count))
            .ok_or_else(|| "NemoChonk SSM recurrent-state arithmetic overflowed".to_string())?;

        let indexer_matches: Vec<&NonKvStateMetadata> = metadata
            .non_kv_state
            .iter()
            .filter(|state| state.kind == "indexer")
            .collect();
        if indexer_matches.len() != 1 {
            return Err("NemoChonk indexer metadata is missing or duplicated".to_string());
        }
        let indexer = &indexer_matches[0].parameters;
        for key in indexer.keys() {
            if !matches!(key.as_str(), "head_count" | "key_length" | "top_k") {
                return Err(format!(
                    "unsupported NemoChonk indexer metadata parameter '{key}' outside the adopted layout"
                ));
            }
        }
        let indexer_head_count = required_metadata_param(indexer, "indexer", "head_count")?;
        let indexer_head_dim = required_metadata_param(indexer, "indexer", "key_length")?;
        let indexer_top_k = required_metadata_param(indexer, "indexer", "top_k")?;
        if indexer_head_count == 0 || indexer_head_dim == 0 || indexer_top_k == 0 {
            return Err(
                "NemoChonk indexer head_count, key_length and top_k must be greater than zero"
                    .to_string(),
            );
        }
        let indexer_layers = attention_layers;
        let assumptions = vec![
            "NemoChonk hybrid layout follows adopted native b13531 source: per-layer attention.head_count_kv==0 marks recurrent SSM layers, while positive entries are 1-KV-head attention layers with an indexer side cache".to_string(),
            format!(
                "NemoChonk hybrid state layout: {attention_layers} attention KV layers (query_heads={query_heads}, 1 KV head, head_dim={key_dim}), {indexer_layers} K-only indexer cache layers (cache key head dim={indexer_head_dim}, indexer query heads={indexer_head_count}, top_k={indexer_top_k}), {recurrent_layers} recurrent SSM layers (conv_state_elements={ssm_conv_state_elements}, recurrent_state_elements={ssm_recurrent_state_elements}, F32 per-sequence state)"
            ),
            "Hybrid state estimate uses 256-token-native context padding and 32-byte ggml CPU tensor padding; quantized K/V formats include the native per-layer rotation-matrix buffers when the head dimension is divisible by 64".to_string(),
            "Hybrid state bytes are source-derived estimates from GGUF metadata and the adopted native layout; they are not a measured native context allocation and must be verified against the native memory breakdown when context creation is authorized (provider context n_rs_seq defaults to 0, MTP draft context is not included)".to_string(),
        ];
        Ok(Some(Self {
            layout: "nemochonk-hybrid-v1".to_string(),
            attention_layers,
            recurrent_layers,
            indexer_layers,
            indexer_head_dim,
            ssm_conv_state_elements,
            ssm_recurrent_state_elements,
            ssm_bytes_per_element: 4,
            assumptions,
        }))
    }
}

fn align_tensor_bytes(bytes: u64) -> Option<u64> {
    let remainder = bytes % GGML_CPU_TENSOR_ALIGNMENT;
    if remainder == 0 {
        Some(bytes)
    } else {
        bytes.checked_add(GGML_CPU_TENSOR_ALIGNMENT - remainder)
    }
}

/// Native `llama_kv_cache::init_rotation` allocates one F32 Hadamard rotation
/// tensor per matching layer when K/V is quantized and the head dimension is
/// divisible by 64. The V rotation width is fixed at 64; the K rotation width
/// doubles while it still divides the head dimension.
fn rotation_matrix_bytes(
    format: KvCacheType,
    head_dim: u64,
    layers: u64,
    is_value: bool,
) -> Option<u64> {
    if !format.is_quantized() || !head_dim.is_multiple_of(64) || layers == 0 {
        return Some(0);
    }
    let n_rot = if is_value {
        64
    } else {
        let mut width = 64u64;
        while head_dim.is_multiple_of(2 * width) {
            width *= 2;
        }
        width
    };
    let per_layer = n_rot.checked_mul(n_rot)?.checked_mul(4)?;
    align_tensor_bytes(per_layer)?.checked_mul(layers)
}

/// Native KV sequence-storage mode. The pinned runtime defaults to split
/// per-sequence storage; unified storage is opt-in through `kv_unified`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvSequenceMode {
    /// `n_ctx` is padded to 256 and divided across sequences, with each
    /// per-sequence cell count padded to 256 again.
    PerSequence,
    /// One cell budget is shared by all sequences. `n_ctx_seq` is the full
    /// padded context and total KV bytes do not grow with sequence count.
    Unified,
}

impl Default for KvSequenceMode {
    fn default() -> Self {
        Self::PerSequence
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AttentionKind {
    Mha,
    Gqa,
    Mqa,
    MlaLike,
    Heterogeneous,
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvArchitecture {
    pub schema_version: u32,
    pub model_fingerprint: Option<String>,
    pub architecture: Option<String>,
    pub attention_kind: AttentionKind,
    pub layers: u64,
    pub query_heads: Option<u64>,
    /// Homogeneous KV head count. `0` when per-layer geometry is used
    /// (`kv_heads_per_layer` is authoritative then).
    pub kv_heads: u64,
    /// Per-layer `attention.head_count_kv` values when metadata is array-valued.
    #[serde(default)]
    pub kv_heads_per_layer: Option<Vec<u64>>,
    /// Non-KV state metadata present on the model (SSM/indexer). These bytes
    /// are not included in generic KV estimates; their presence is surfaced in
    /// unknowns unless an architecture-specific validated layout accounts for
    /// them.
    #[serde(default)]
    pub non_kv_state: Vec<NonKvStateMetadata>,
    /// Validated architecture-specific hybrid state layout (currently only the
    /// adopted NemoChonk layout). `None` preserves fail-closed generic behavior.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hybrid_state: Option<HybridStateLayout>,
    pub head_dim_k: u64,
    pub head_dim_v: u64,
    pub context_max: Option<u64>,
    pub sliding_window: Option<u64>,
    pub mla_like: bool,
    pub assumptions: Vec<String>,
    pub unknowns: Vec<String>,
}

impl KvArchitecture {
    fn attention_kind_for(
        query_heads: Option<u64>,
        kv_heads: u64,
        mla_like: bool,
    ) -> AttentionKind {
        if mla_like {
            AttentionKind::MlaLike
        } else if let Some(heads) = query_heads {
            if kv_heads == heads {
                AttentionKind::Mha
            } else if kv_heads == 1 {
                AttentionKind::Mqa
            } else {
                AttentionKind::Gqa
            }
        } else {
            AttentionKind::Unknown
        }
    }

    /// Build KV architecture metadata from the shared GGUF architecture view.
    ///
    /// Scalar and validated all-positive per-layer `head_count_kv` encodings
    /// are supported. Arrays with zero entries, wrong lengths or ambiguous
    /// non-KV state return a precise limitation rather than a scalar guess.
    pub fn from_architecture(
        metadata: &ModelArchitecture,
        model_fingerprint: Option<String>,
    ) -> Result<Self, String> {
        let layers = metadata
            .layer_count
            .filter(|layers| *layers > 0)
            .ok_or_else(|| "layer count is unavailable or zero".to_string())?;
        let architecture = metadata.architecture.clone();
        let mla_like = architecture.as_deref().is_some_and(|arch| {
            arch.contains("deepseek2") || arch.contains("deepseek_v4") || arch.contains("deepseek4")
        });
        let mut assumptions = vec!["KV dimensions are derived from GGUF metadata".to_string()];
        let mut unknowns = Vec::new();
        let query_heads = metadata.head_count;
        if query_heads.is_none() && metadata.head_count_per_layer.is_some() {
            unknowns.push(
                "per-layer attention.head_count metadata is present; query head count is not represented as a scalar"
                    .to_string(),
            );
        }

        let hybrid_layout = match HybridStateLayout::from_architecture(metadata) {
            Ok(layout) => layout,
            Err(reason) => {
                let zero_layers: Vec<usize> = metadata
                    .head_count_kv_per_layer
                    .as_ref()
                    .map(|values| {
                        values
                            .iter()
                            .enumerate()
                            .filter_map(|(layer, value)| (*value == 0).then_some(layer))
                            .collect()
                    })
                    .unwrap_or_default();
                if !zero_layers.is_empty() {
                    let positive_layers: Vec<usize> = metadata
                        .head_count_kv_per_layer
                        .as_ref()
                        .map(|values| {
                            values
                                .iter()
                                .enumerate()
                                .filter_map(|(layer, value)| (*value > 0).then_some(layer))
                                .collect()
                        })
                        .unwrap_or_default();
                    return Err(format!(
                        "per-layer attention.head_count_kv array contains {} zero entries (positive layers {:?}, zero layers {:?}); zero-entry semantics and non-KV state are not established for this metadata variant (NemoChonk hybrid state accounting unavailable: {reason}), so scalar/homogeneous KV accounting is refused",
                        zero_layers.len(),
                        positive_layers,
                        zero_layers
                    ));
                }
                return Err(format!(
                    "NemoChonk hybrid state accounting unavailable: {reason}"
                ));
            }
        };
        let mut hybrid_state = None;

        let mut kv_heads_per_layer = None;
        let attention_kind;
        let kv_heads: u64;
        if let Some(values) = &metadata.head_count_kv_per_layer {
            if values.len() as u64 != layers {
                return Err(format!(
                    "per-layer attention.head_count_kv array has {} entries but layer count is {}; KV geometry is unsupported",
                    values.len(),
                    layers
                ));
            }
            if values.contains(&0) {
                if let Some(layout) = hybrid_layout {
                    hybrid_state = Some(layout);
                } else {
                    let zero_layers: Vec<usize> = values
                        .iter()
                        .enumerate()
                        .filter_map(|(layer, value)| (*value == 0).then_some(layer))
                        .collect();
                    let positive_layers: Vec<usize> = values
                        .iter()
                        .enumerate()
                        .filter_map(|(layer, value)| (*value > 0).then_some(layer))
                        .collect();
                    return Err(format!(
                        "per-layer attention.head_count_kv array contains {} zero entries (positive layers {:?}, zero layers {:?}); zero-entry semantics and non-KV state are not established, so scalar/homogeneous KV accounting is refused",
                        zero_layers.len(),
                        positive_layers,
                        zero_layers
                    ));
                }
            }
            let uniform = values.iter().all(|value| *value == values[0]);
            if uniform {
                kv_heads = values[0];
                assumptions.push(format!(
                    "per-layer attention.head_count_kv array is uniform ({} KV heads across {} layers)",
                    kv_heads, layers
                ));
                attention_kind = Self::attention_kind_for(query_heads, kv_heads, mla_like);
            } else {
                kv_heads = 0;
                if hybrid_state.is_some() {
                    assumptions.push(
                        "per-layer attention.head_count_kv array used; zero entries are recurrent SSM layers and positive entries are attention KV layers"
                            .to_string(),
                    );
                } else {
                    assumptions.push(
                        "per-layer attention.head_count_kv array used; KV estimate sums each layer's KV heads"
                            .to_string(),
                    );
                }
                attention_kind = if mla_like {
                    AttentionKind::MlaLike
                } else {
                    AttentionKind::Heterogeneous
                };
            }
            kv_heads_per_layer = Some(values.clone());
        } else if let Some(value) = metadata.head_count_kv {
            if value == 0 {
                return Err("KV head count must be greater than zero".to_string());
            }
            kv_heads = value;
            attention_kind = Self::attention_kind_for(query_heads, value, mla_like);
        } else {
            let Some(heads) = query_heads.filter(|heads| *heads > 0) else {
                return Err(
                    "KV head count is unavailable and query head count cannot provide an MHA fallback"
                        .to_string(),
                );
            };
            kv_heads = heads;
            attention_kind = if mla_like {
                AttentionKind::MlaLike
            } else {
                AttentionKind::Mha
            };
            assumptions.push(
                "attention.head_count_kv metadata is absent; assuming MHA where every query head owns a KV head"
                    .to_string(),
            );
            unknowns.push(
                "attention.head_count_kv metadata is absent; MHA fallback is an assumption"
                    .to_string(),
            );
        }

        let derived_head_dim = match (metadata.embedding_length, metadata.head_count) {
            (Some(embedding), Some(heads)) if heads > 0 && embedding % heads == 0 => {
                Some(embedding / heads)
            }
            _ => None,
        };
        let (head_dim_k, head_dim_v) = match (metadata.key_length, metadata.value_length) {
            (Some(key), Some(value)) => {
                assumptions.push(
                    "explicit key_length and value_length metadata were used for K and V"
                        .to_string(),
                );
                (key, value)
            }
            (None, None) => {
                let derived = derived_head_dim.ok_or_else(|| {
                    "K/V head dimension cannot be derived and explicit key_length/value_length metadata is absent"
                        .to_string()
                })?;
                assumptions.push(
                    "K and V head dimensions derived from embedding_length / attention.head_count; explicit key_length/value_length metadata is absent"
                        .to_string(),
                );
                unknowns.push(
                    "explicit key_length/value_length metadata is absent; derived head dimension used"
                        .to_string(),
                );
                (derived, derived)
            }
            (Some(key), None) => {
                let derived = derived_head_dim.ok_or_else(|| {
                    "value_length is absent and V head dimension cannot be derived from embedding_length / attention.head_count"
                        .to_string()
                })?;
                unknowns.push(
                    "attention.value_length metadata is absent; derived V head dimension used"
                        .to_string(),
                );
                (key, derived)
            }
            (None, Some(value)) => {
                let derived = derived_head_dim.ok_or_else(|| {
                    "key_length is absent and K head dimension cannot be derived from embedding_length / attention.head_count"
                        .to_string()
                })?;
                unknowns.push(
                    "attention.key_length metadata is absent; derived K head dimension used"
                        .to_string(),
                );
                (derived, value)
            }
        };
        if head_dim_k == 0 || head_dim_v == 0 {
            return Err("K/V head dimensions must be greater than zero".to_string());
        }
        if kv_heads == 0 && kv_heads_per_layer.is_none() {
            return Err("KV head count must be greater than zero".to_string());
        }
        if metadata.head_count.is_none() && query_heads.is_none() {
            unknowns.push("query head count is unavailable".to_string());
        }
        if mla_like {
            assumptions.push("MLA-like architecture: K/V cache types must match".to_string());
        }
        let non_kv_state = metadata.non_kv_state.clone();
        if let Some(layout) = hybrid_state.as_ref() {
            assumptions.extend(layout.assumptions.iter().cloned());
        } else if !non_kv_state.is_empty() {
            assumptions.push(
                "non-KV state is represented separately and excluded from the KV byte estimate"
                    .to_string(),
            );
            unknowns.push(format!(
                "non-KV state metadata present ({}) and not included in KV byte estimate",
                non_kv_state
                    .iter()
                    .map(|state| state.kind.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
        for limitation in &metadata.limitations {
            let resolved_hybrid_note = hybrid_state.is_some()
                && (limitation.contains("zero entries") || limitation.contains("non-KV state"));
            if !resolved_hybrid_note
                && (limitation.contains("attention.")
                    || limitation.contains("head_count")
                    || limitation.contains("key_length")
                    || limitation.contains("value_length"))
                && !unknowns.contains(limitation)
            {
                unknowns.push(limitation.clone());
            }
        }
        Ok(Self {
            schema_version: KV_ARCH_SCHEMA_VERSION,
            model_fingerprint,
            architecture,
            attention_kind,
            layers,
            query_heads,
            kv_heads,
            kv_heads_per_layer,
            non_kv_state,
            hybrid_state,
            head_dim_k,
            head_dim_v,
            context_max: metadata.context_max,
            sliding_window: metadata.sliding_window,
            mla_like,
            assumptions,
            unknowns,
        })
    }

    /// Build KV architecture metadata directly from GGUF plus the model profile.
    pub fn from_gguf(gguf: &GgufModel, model: &ModelProfile) -> Result<Self, String> {
        let architecture = inspect_architecture(gguf);
        Self::from_architecture(&architecture, model.fingerprint.clone())
    }

    pub fn from_model(
        model: &ModelProfile,
        key_length: Option<u64>,
        value_length: Option<u64>,
        sliding_window: Option<u64>,
    ) -> Result<Self, String> {
        let layers = model
            .layer_count
            .ok_or_else(|| "layer count is unavailable".to_string())?;
        if layers == 0 {
            return Err("layer count must be greater than zero".to_string());
        }
        let heads = model.head_count;
        let kv_heads = model
            .head_count_kv
            .or(model.head_count)
            .ok_or_else(|| "KV head count is unavailable".to_string())?;
        let derived_head_dim = match (model.embedding_length, model.head_count) {
            (Some(embedding), Some(heads)) if heads > 0 && embedding % heads == 0 => {
                Some(embedding / heads)
            }
            _ => None,
        };
        let head_dim_k = match key_length {
            Some(value) => value,
            None => derived_head_dim.ok_or_else(|| {
                "K head dimension cannot be derived and key_length is absent".to_string()
            })?,
        };
        let head_dim_v = match value_length {
            Some(value) => value,
            None => derived_head_dim.ok_or_else(|| {
                "V head dimension cannot be derived and value_length is absent".to_string()
            })?,
        };
        if kv_heads == 0 {
            return Err("KV head count must be greater than zero".to_string());
        }
        if head_dim_k == 0 || head_dim_v == 0 {
            return Err("K/V head dimensions must be greater than zero".to_string());
        }
        let architecture = model.architecture.clone();
        let mla_like = architecture.as_deref().is_some_and(|arch| {
            arch.contains("deepseek2") || arch.contains("deepseek_v4") || arch.contains("deepseek4")
        });
        let attention_kind = if mla_like {
            AttentionKind::MlaLike
        } else if let Some(heads) = heads {
            if kv_heads == heads {
                AttentionKind::Mha
            } else if kv_heads == 1 {
                AttentionKind::Mqa
            } else {
                AttentionKind::Gqa
            }
        } else {
            AttentionKind::Unknown
        };
        let mut assumptions = vec!["KV dimensions are derived from GGUF metadata".to_string()];
        let mut unknowns = Vec::new();
        match (key_length, value_length) {
            (Some(_), Some(_)) => assumptions.push(
                "explicit key_length and value_length metadata were used for K and V".to_string(),
            ),
            _ => {
                assumptions.push(
                    "K and V are assumed equal unless key_length/value_length metadata is present"
                        .to_string(),
                );
                unknowns.push("explicit key_length/value_length metadata is absent".to_string());
            }
        }
        if model.head_count.is_none() {
            unknowns.push("query head count is unavailable".to_string());
        }
        if mla_like {
            assumptions.push("MLA-like architecture: K/V cache types must match".to_string());
        }
        Ok(Self {
            schema_version: KV_ARCH_SCHEMA_VERSION,
            model_fingerprint: model.fingerprint.clone(),
            architecture,
            attention_kind,
            layers,
            query_heads: heads,
            kv_heads,
            kv_heads_per_layer: None,
            non_kv_state: Vec::new(),
            hybrid_state: None,
            head_dim_k,
            head_dim_v,
            context_max: model.context_max,
            sliding_window,
            mla_like,
            assumptions,
            unknowns,
        })
    }

    fn side_bytes_for_context(
        &self,
        format: KvCacheType,
        head_dim: u64,
        allocated_context_tokens: u64,
    ) -> Option<u64> {
        if let Some(layers) = &self.kv_heads_per_layer {
            if layers.len() as u64 != self.layers {
                return None;
            }
            let mut total = 0u64;
            for heads in layers {
                if *heads == 0 {
                    if self.hybrid_state.is_some() {
                        continue;
                    }
                    return None;
                }
                let layer_bytes =
                    format.cache_side_bytes(1, *heads, head_dim, allocated_context_tokens)?;
                total = total.checked_add(layer_bytes)?;
            }
            Some(total)
        } else {
            if self.kv_heads == 0 {
                return None;
            }
            format.cache_side_bytes(
                self.layers,
                self.kv_heads,
                head_dim,
                allocated_context_tokens,
            )
        }
    }

    /// Total K+V element count for a padded context, without choosing a KV
    /// dtype. Used by callers that model a legacy bytes-per-element setting.
    pub fn element_count(
        &self,
        context_tokens: u64,
        sequences: u64,
        sequence_mode: KvSequenceMode,
    ) -> Option<u64> {
        let (allocated_total, _) =
            allocated_context_tokens_checked(context_tokens, sequences, sequence_mode).ok()?;
        let heads_total = if let Some(layers) = &self.kv_heads_per_layer {
            if layers.len() as u64 != self.layers || layers.contains(&0) {
                return None;
            }
            layers
                .iter()
                .try_fold(0u64, |total, heads| total.checked_add(*heads))?
        } else {
            if self.kv_heads == 0 {
                return None;
            }
            self.layers.checked_mul(self.kv_heads)?
        };
        let dim_sum = self.head_dim_k.checked_add(self.head_dim_v)?;
        allocated_total
            .checked_mul(heads_total)?
            .checked_mul(dim_sum)
    }

    pub fn estimate(
        &self,
        format_k: KvCacheType,
        format_v: KvCacheType,
        context_tokens: u64,
        sequences: u64,
    ) -> Result<KvEstimate, String> {
        self.estimate_with_mode(
            format_k,
            format_v,
            context_tokens,
            sequences,
            KvSequenceMode::PerSequence,
        )
    }

    pub fn estimate_with_mode(
        &self,
        format_k: KvCacheType,
        format_v: KvCacheType,
        context_tokens: u64,
        sequences: u64,
        sequence_mode: KvSequenceMode,
    ) -> Result<KvEstimate, String> {
        if context_tokens == 0 || sequences == 0 {
            return Err("context and sequences must be greater than zero".to_string());
        }
        if let Some(layers) = &self.kv_heads_per_layer {
            if layers.len() as u64 != self.layers {
                return Err(
                    "per-layer KV head metadata length does not match layer count".to_string(),
                );
            }
            if layers.contains(&0) && self.hybrid_state.is_none() {
                return Err(
                    "per-layer KV head metadata contains zero entries and cannot be estimated"
                        .to_string(),
                );
            }
        } else if self.kv_heads == 0 {
            return Err("KV head count must be greater than zero".to_string());
        }
        let (allocated_total, allocated_per_sequence) =
            allocated_context_tokens_checked(context_tokens, sequences, sequence_mode)?;
        let (k_bytes, v_bytes, indexer_cache_bytes, recurrent_state_bytes) = if let Some(hybrid) =
            &self.hybrid_state
        {
            let layers = self.kv_heads_per_layer.as_ref().ok_or_else(|| {
                "hybrid state layout requires per-layer attention.head_count_kv metadata"
                    .to_string()
            })?;
            let positive_layers = layers.iter().filter(|heads| **heads > 0).count() as u64;
            if positive_layers != hybrid.attention_layers
                || hybrid.indexer_layers != hybrid.attention_layers
            {
                return Err(
                    "hybrid state layout does not match per-layer attention KV metadata"
                        .to_string(),
                );
            }
            let align = |bytes: u64| {
                align_tensor_bytes(bytes)
                    .ok_or_else(|| "hybrid state tensor alignment overflowed".to_string())
            };
            let attention_k_cache = format_k
                .cache_side_bytes(1, 1, self.head_dim_k, allocated_total)
                .ok_or_else(|| "K cache byte arithmetic overflowed".to_string())?;
            let attention_v_cache = format_v
                .cache_side_bytes(1, 1, self.head_dim_v, allocated_total)
                .ok_or_else(|| "V cache byte arithmetic overflowed".to_string())?;
            let k_bytes = align(attention_k_cache)?
                .checked_mul(hybrid.attention_layers)
                .and_then(|bytes| {
                    rotation_matrix_bytes(format_k, self.head_dim_k, hybrid.attention_layers, false)
                        .and_then(|rotation| bytes.checked_add(rotation))
                })
                .ok_or_else(|| "K cache byte arithmetic overflowed".to_string())?;
            let v_bytes = align(attention_v_cache)?
                .checked_mul(hybrid.attention_layers)
                .and_then(|bytes| {
                    rotation_matrix_bytes(format_v, self.head_dim_v, hybrid.attention_layers, true)
                        .and_then(|rotation| bytes.checked_add(rotation))
                })
                .ok_or_else(|| "V cache byte arithmetic overflowed".to_string())?;
            let indexer_tensor = format_k
                .cache_side_bytes(1, 1, hybrid.indexer_head_dim, allocated_total)
                .ok_or_else(|| "indexer cache byte arithmetic overflowed".to_string())?;
            let indexer_cache_bytes = align(indexer_tensor)?
                .checked_mul(hybrid.indexer_layers)
                .and_then(|bytes| {
                    rotation_matrix_bytes(
                        format_k,
                        hybrid.indexer_head_dim,
                        hybrid.indexer_layers,
                        false,
                    )
                    .and_then(|rotation| bytes.checked_add(rotation))
                })
                .ok_or_else(|| "indexer cache byte arithmetic overflowed".to_string())?;
            // The provider path leaves n_rs_seq at its default 0; recurrent
            // state has one row per sequence cell (max(1, n_seq_max)).
            let rows = sequences.max(1);
            let conv_tensor = hybrid
                .ssm_conv_state_elements
                .checked_mul(rows)
                .and_then(|elements| elements.checked_mul(hybrid.ssm_bytes_per_element))
                .ok_or_else(|| "SSM conv-state byte arithmetic overflowed".to_string())?;
            let state_tensor = hybrid
                .ssm_recurrent_state_elements
                .checked_mul(rows)
                .and_then(|elements| elements.checked_mul(hybrid.ssm_bytes_per_element))
                .ok_or_else(|| "SSM recurrent-state byte arithmetic overflowed".to_string())?;
            let recurrent_state_bytes = align(conv_tensor)?
                .checked_add(align(state_tensor)?)
                .and_then(|bytes| bytes.checked_mul(hybrid.recurrent_layers))
                .ok_or_else(|| "SSM state byte arithmetic overflowed".to_string())?;
            (k_bytes, v_bytes, indexer_cache_bytes, recurrent_state_bytes)
        } else {
            let k_bytes = self
                .side_bytes_for_context(format_k, self.head_dim_k, allocated_total)
                .ok_or_else(|| "K cache byte arithmetic overflowed".to_string())?;
            let v_bytes = self
                .side_bytes_for_context(format_v, self.head_dim_v, allocated_total)
                .ok_or_else(|| "V cache byte arithmetic overflowed".to_string())?;
            (k_bytes, v_bytes, 0, 0)
        };
        let total = k_bytes
            .checked_add(v_bytes)
            .and_then(|bytes| bytes.checked_add(indexer_cache_bytes))
            .and_then(|bytes| bytes.checked_add(recurrent_state_bytes))
            .ok_or_else(|| "KV/state total overflowed".to_string())?;
        let bytes_per_token = total / allocated_total.max(1);
        Ok(KvEstimate {
            schema_version: KV_ARCH_SCHEMA_VERSION,
            model_fingerprint: self.model_fingerprint.clone(),
            attention_kind: self.attention_kind,
            format_k: format_k.label().to_string(),
            format_v: format_v.label().to_string(),
            context_tokens,
            sequences,
            sequence_mode,
            allocated_context_tokens: allocated_total,
            allocated_context_tokens_per_sequence: allocated_per_sequence,
            k_bytes,
            v_bytes,
            indexer_cache_bytes,
            recurrent_state_bytes,
            total_bytes: total,
            bytes_per_token,
            confidence_bps: if self.hybrid_state.is_some() {
                6_500
            } else if self.unknowns.is_empty() {
                8_000
            } else {
                6_000
            },
            assumptions: self.assumptions.clone(),
            unknowns: self.unknowns.clone(),
        })
    }

    /// Split a validated hybrid state estimate between offloaded transformer
    /// layers (device) and the remaining layers (host).
    ///
    /// Returns `Ok(None)` for non-hybrid layouts so callers keep their
    /// existing conservative full-model billing. For a hybrid layout every
    /// per-layer contribution is summed and checked against the whole-model
    /// estimate; any mismatch is an error rather than a guessed split.
    pub fn estimate_hybrid_state_placement(
        &self,
        format_k: KvCacheType,
        format_v: KvCacheType,
        context_tokens: u64,
        sequences: u64,
        sequence_mode: KvSequenceMode,
        offloaded_layers: &[u32],
    ) -> Result<Option<HybridStatePlacementSplit>, String> {
        let Some(hybrid) = self.hybrid_state.as_ref() else {
            return Ok(None);
        };
        let estimate =
            self.estimate_with_mode(format_k, format_v, context_tokens, sequences, sequence_mode)?;
        let layers_meta = self.kv_heads_per_layer.as_ref().ok_or_else(|| {
            "hybrid state placement requires per-layer attention.head_count_kv metadata".to_string()
        })?;
        if layers_meta.len() as u64 != self.layers {
            return Err(
                "hybrid state placement layer metadata does not match layer count".to_string(),
            );
        }
        let mut offloaded = vec![false; self.layers as usize];
        for layer in offloaded_layers {
            let slot = offloaded.get_mut(*layer as usize).ok_or_else(|| {
                format!("offloaded layer {layer} is outside the model layer count")
            })?;
            *slot = true;
        }
        let allocated_total = estimate.allocated_context_tokens;
        let align = |bytes: u64| {
            align_tensor_bytes(bytes)
                .ok_or_else(|| "hybrid state placement alignment overflowed".to_string())
        };
        let attention_k_per_layer = align(
            format_k
                .cache_side_bytes(1, 1, self.head_dim_k, allocated_total)
                .ok_or_else(|| "K cache byte arithmetic overflowed".to_string())?,
        )?
        .checked_add(
            rotation_matrix_bytes(format_k, self.head_dim_k, 1, false)
                .ok_or_else(|| "K cache rotation byte arithmetic overflowed".to_string())?,
        )
        .ok_or_else(|| "K cache per-layer arithmetic overflowed".to_string())?;
        let attention_v_per_layer = align(
            format_v
                .cache_side_bytes(1, 1, self.head_dim_v, allocated_total)
                .ok_or_else(|| "V cache byte arithmetic overflowed".to_string())?,
        )?
        .checked_add(
            rotation_matrix_bytes(format_v, self.head_dim_v, 1, true)
                .ok_or_else(|| "V cache rotation byte arithmetic overflowed".to_string())?,
        )
        .ok_or_else(|| "V cache per-layer arithmetic overflowed".to_string())?;
        let indexer_per_layer = align(
            format_k
                .cache_side_bytes(1, 1, hybrid.indexer_head_dim, allocated_total)
                .ok_or_else(|| "indexer cache byte arithmetic overflowed".to_string())?,
        )?
        .checked_add(
            rotation_matrix_bytes(format_k, hybrid.indexer_head_dim, 1, false)
                .ok_or_else(|| "indexer rotation byte arithmetic overflowed".to_string())?,
        )
        .ok_or_else(|| "indexer per-layer arithmetic overflowed".to_string())?;
        let rows = sequences.max(1);
        let conv_tensor = hybrid
            .ssm_conv_state_elements
            .checked_mul(rows)
            .and_then(|elements| elements.checked_mul(hybrid.ssm_bytes_per_element))
            .ok_or_else(|| "SSM conv-state byte arithmetic overflowed".to_string())?;
        let state_tensor = hybrid
            .ssm_recurrent_state_elements
            .checked_mul(rows)
            .and_then(|elements| elements.checked_mul(hybrid.ssm_bytes_per_element))
            .ok_or_else(|| "SSM recurrent-state byte arithmetic overflowed".to_string())?;
        let recurrent_per_layer = align(conv_tensor)?
            .checked_add(align(state_tensor)?)
            .ok_or_else(|| "SSM state per-layer arithmetic overflowed".to_string())?;

        let mut split = HybridStatePlacementSplit {
            allocated_context_tokens: allocated_total,
            total_state_bytes: estimate.total_bytes,
            device_state_bytes: 0,
            host_state_bytes: 0,
            device_attention_kv_bytes: 0,
            device_indexer_cache_bytes: 0,
            device_recurrent_state_bytes: 0,
            host_attention_kv_bytes: 0,
            host_indexer_cache_bytes: 0,
            host_recurrent_state_bytes: 0,
            device_attention_layers: 0,
            device_recurrent_layers: 0,
            host_attention_layers: 0,
            host_recurrent_layers: 0,
        };
        for (layer, heads) in layers_meta.iter().enumerate() {
            let on_device = offloaded[layer];
            if *heads > 0 {
                let attention = attention_k_per_layer
                    .checked_add(attention_v_per_layer)
                    .ok_or_else(|| "attention cache per-layer arithmetic overflowed".to_string())?;
                if on_device {
                    split.device_attention_kv_bytes = split
                        .device_attention_kv_bytes
                        .checked_add(attention)
                        .ok_or_else(|| "device attention cache sum overflowed".to_string())?;
                    split.device_indexer_cache_bytes = split
                        .device_indexer_cache_bytes
                        .checked_add(indexer_per_layer)
                        .ok_or_else(|| "device indexer cache sum overflowed".to_string())?;
                    split.device_attention_layers += 1;
                } else {
                    split.host_attention_kv_bytes = split
                        .host_attention_kv_bytes
                        .checked_add(attention)
                        .ok_or_else(|| "host attention cache sum overflowed".to_string())?;
                    split.host_indexer_cache_bytes = split
                        .host_indexer_cache_bytes
                        .checked_add(indexer_per_layer)
                        .ok_or_else(|| "host indexer cache sum overflowed".to_string())?;
                    split.host_attention_layers += 1;
                }
            } else {
                if on_device {
                    split.device_recurrent_state_bytes = split
                        .device_recurrent_state_bytes
                        .checked_add(recurrent_per_layer)
                        .ok_or_else(|| "device recurrent state sum overflowed".to_string())?;
                    split.device_recurrent_layers += 1;
                } else {
                    split.host_recurrent_state_bytes = split
                        .host_recurrent_state_bytes
                        .checked_add(recurrent_per_layer)
                        .ok_or_else(|| "host recurrent state sum overflowed".to_string())?;
                    split.host_recurrent_layers += 1;
                }
            }
        }
        split.device_state_bytes = split
            .device_attention_kv_bytes
            .checked_add(split.device_indexer_cache_bytes)
            .and_then(|bytes| bytes.checked_add(split.device_recurrent_state_bytes))
            .ok_or_else(|| "device hybrid state sum overflowed".to_string())?;
        split.host_state_bytes = split
            .host_attention_kv_bytes
            .checked_add(split.host_indexer_cache_bytes)
            .and_then(|bytes| bytes.checked_add(split.host_recurrent_state_bytes))
            .ok_or_else(|| "host hybrid state sum overflowed".to_string())?;
        let attention_total = split
            .device_attention_kv_bytes
            .checked_add(split.host_attention_kv_bytes)
            .ok_or_else(|| "attention cache total overflowed".to_string())?;
        let indexer_total = split
            .device_indexer_cache_bytes
            .checked_add(split.host_indexer_cache_bytes)
            .ok_or_else(|| "indexer cache total overflowed".to_string())?;
        let recurrent_total = split
            .device_recurrent_state_bytes
            .checked_add(split.host_recurrent_state_bytes)
            .ok_or_else(|| "recurrent state total overflowed".to_string())?;
        let total = split
            .device_state_bytes
            .checked_add(split.host_state_bytes)
            .ok_or_else(|| "hybrid state placement total overflowed".to_string())?;
        let expected_attention = estimate.k_bytes.saturating_add(estimate.v_bytes);
        if total != estimate.total_bytes
            || attention_total != expected_attention
            || indexer_total != estimate.indexer_cache_bytes
            || recurrent_total != estimate.recurrent_state_bytes
            || split.device_attention_layers + split.host_attention_layers
                != hybrid.attention_layers
            || split.device_recurrent_layers + split.host_recurrent_layers
                != hybrid.recurrent_layers
        {
            return Err(
                "layer-aware hybrid state split does not reconcile with the whole-model estimate"
                    .to_string(),
            );
        }
        Ok(Some(split))
    }

    /// Largest requested context that fits `budget_bytes` after native
    /// 256-token padding and sequence partitioning. Returns `None` when even
    /// one token does not fit. `cap` defaults to 1,048,576 tokens to keep the
    /// search bounded; pass an explicit cap for larger models.
    pub fn max_context_for_budget(
        &self,
        format_k: KvCacheType,
        format_v: KvCacheType,
        sequences: u64,
        budget_bytes: u64,
        cap: Option<u64>,
    ) -> Result<Option<(u64, KvEstimate)>, String> {
        self.max_context_for_budget_with_mode(
            format_k,
            format_v,
            sequences,
            budget_bytes,
            cap,
            KvSequenceMode::PerSequence,
        )
    }

    pub fn max_context_for_budget_with_mode(
        &self,
        format_k: KvCacheType,
        format_v: KvCacheType,
        sequences: u64,
        budget_bytes: u64,
        cap: Option<u64>,
        sequence_mode: KvSequenceMode,
    ) -> Result<Option<(u64, KvEstimate)>, String> {
        if sequences == 0 {
            return Err("sequences must be greater than zero".to_string());
        }
        let cap = cap.unwrap_or(1_048_576).max(1);
        let fits = |context: u64| -> Result<Option<KvEstimate>, String> {
            let estimate =
                self.estimate_with_mode(format_k, format_v, context, sequences, sequence_mode)?;
            Ok((estimate.total_bytes <= budget_bytes).then_some(estimate))
        };
        let Some(first) = fits(1)? else {
            return Ok(None);
        };
        let mut low = 1u64;
        let mut high = cap;
        if let Some(best) = fits(high)? {
            return Ok(Some((high, best)));
        }
        let mut best: Option<(u64, KvEstimate)> = Some((1, first));
        while low + 1 < high {
            let mid = low + (high - low) / 2;
            match fits(mid)? {
                Some(estimate) => {
                    low = mid;
                    best = Some((mid, estimate));
                }
                None => high = mid,
            }
        }
        Ok(best)
    }
}

/// Native llama.cpp pads `n_ctx` to a multiple of 256. Non-unified KV caches
/// then divide the padded context across `n_seq_max` streams, padding each
/// stream's cell count to 256 again. The total cell count is the product, so
/// requesting more sequences can allocate more cells than the requested
/// context, while per-sequence capacity shrinks.
///
/// Unified KV shares one padded cell budget across sequences; total cells do
/// not grow with sequence count and every sequence can see the full window.
pub fn allocated_context_tokens_checked(
    context_tokens: u64,
    sequences: u64,
    sequence_mode: KvSequenceMode,
) -> Result<(u64, u64), String> {
    if context_tokens == 0 || sequences == 0 {
        return Err("context and sequences must be greater than zero".to_string());
    }
    let padded = context_tokens
        .max(1)
        .checked_add(255)
        .ok_or_else(|| "context padding overflowed".to_string())?
        .div_euclid(256)
        .checked_mul(256)
        .ok_or_else(|| "context padding overflowed".to_string())?;
    let (total, per_sequence) = match sequence_mode {
        KvSequenceMode::Unified => (padded, padded),
        KvSequenceMode::PerSequence => {
            let per_sequence = (padded / sequences)
                .max(1)
                .checked_add(255)
                .ok_or_else(|| "per-sequence context padding overflowed".to_string())?
                .div_euclid(256)
                .checked_mul(256)
                .ok_or_else(|| "per-sequence context padding overflowed".to_string())?;
            let total = per_sequence
                .checked_mul(sequences)
                .ok_or_else(|| "sequence cell count overflowed".to_string())?;
            (total, per_sequence)
        }
    };
    Ok((total, per_sequence))
}

/// Backwards-compatible per-sequence helper. Extreme values saturate rather
/// than panic; callers that need errors should use the checked function.
pub fn allocated_context_tokens(context_tokens: u64, sequences: u64) -> (u64, u64) {
    allocated_context_tokens_checked(context_tokens, sequences, KvSequenceMode::PerSequence)
        .unwrap_or((u64::MAX, u64::MAX))
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvEstimate {
    pub schema_version: u32,
    pub model_fingerprint: Option<String>,
    pub attention_kind: AttentionKind,
    pub format_k: String,
    pub format_v: String,
    pub context_tokens: u64,
    pub sequences: u64,
    #[serde(default)]
    pub sequence_mode: KvSequenceMode,
    /// Native allocated cell count after 256-token padding and sequence
    /// partitioning. This is the quantity the memory estimate is based on.
    pub allocated_context_tokens: u64,
    pub allocated_context_tokens_per_sequence: u64,
    /// Attention K cache bytes (including K rotation buffers for quantized K).
    pub k_bytes: u64,
    /// Attention V cache bytes (including V rotation buffers for quantized V).
    pub v_bytes: u64,
    /// Per-token indexer key-cache bytes for validated hybrid layouts.
    #[serde(default)]
    pub indexer_cache_bytes: u64,
    /// Recurrent/SSM resident state bytes for validated hybrid layouts.
    #[serde(default)]
    pub recurrent_state_bytes: u64,
    pub total_bytes: u64,
    pub bytes_per_token: u64,
    pub confidence_bps: u16,
    pub assumptions: Vec<String>,
    pub unknowns: Vec<String>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model_architecture::ArchitectureKind;

    fn model(kv_heads: u64, heads: u64, hidden: u64) -> ModelProfile {
        ModelProfile {
            schema_version: 4,
            fingerprint: Some("m".to_string()),
            path: None,
            architecture: Some("qwen2".to_string()),
            kind: ArchitectureKind::Dense,
            parameters: Some(1),
            file_bytes: 1,
            tensor_payload_bytes: Some(1),
            tensor_count: 1,
            layer_count: Some(28),
            embedding_length: Some(hidden),
            head_count: Some(heads),
            head_count_kv: Some(kv_heads),
            head_count_kv_per_layer: None,
            head_count_per_layer: None,
            key_length: None,
            value_length: None,
            sliding_window: None,
            non_kv_state: Vec::new(),
            context_max: Some(32768),
            vocab_size: Some(100),
            tokenizer_model: Some("gpt2".to_string()),
            expert_count: None,
            expert_used_count: None,
            quantization: Some("Q4_0".to_string()),
            quantization_mix: Vec::new(),
            legacy_execution_supported: true,
            forgecore_execution_supported: true,
            unsupported_tensor_formats: Vec::new(),
            routed_expert_bytes: None,
            estimated_active_weight_bytes: None,
            notes: Vec::new(),
        }
    }

    #[test]
    fn gqa_is_classified() {
        let arch = KvArchitecture::from_model(&model(2, 12, 1536), None, None, None).unwrap();
        assert_eq!(arch.attention_kind, AttentionKind::Gqa);
        assert_eq!(arch.head_dim_k, 128);
    }

    #[test]
    fn missing_kv_head_metadata_is_treated_as_mha() {
        let mut profile = model(1, 64, 6144);
        profile.head_count_kv = None;
        profile.layer_count = Some(44);
        let arch = KvArchitecture::from_model(&profile, None, None, None).unwrap();
        assert_eq!(arch.attention_kind, AttentionKind::Mha);
        assert_eq!(arch.kv_heads, 64);
        assert_eq!(arch.head_dim_k, 96);
    }

    #[test]
    fn invalid_dimensions_are_rejected() {
        let mut profile = model(2, 12, 1536);
        profile.layer_count = Some(0);
        assert!(KvArchitecture::from_model(&profile, None, None, None).is_err());
        let mut profile = model(2, 12, 1536);
        profile.head_count_kv = Some(0);
        assert!(KvArchitecture::from_model(&profile, None, None, None).is_err());
    }

    #[test]
    fn mqa_is_classified() {
        let arch = KvArchitecture::from_model(&model(1, 12, 1536), None, None, None).unwrap();
        assert_eq!(arch.attention_kind, AttentionKind::Mqa);
    }

    #[test]
    fn qwen_sized_estimates_match_native_context_bytes() {
        let arch = KvArchitecture::from_model(&model(2, 12, 1536), None, None, None).unwrap();
        let f16 = arch
            .estimate(KvCacheType::F16, KvCacheType::F16, 256, 1)
            .unwrap();
        assert_eq!(f16.k_bytes, 3_670_016);
        assert_eq!(f16.v_bytes, 3_670_016);
        assert_eq!(f16.total_bytes, 7_340_032);
        let q8 = arch
            .estimate(KvCacheType::Q8_0, KvCacheType::Q8_0, 256, 1)
            .unwrap();
        assert_eq!(q8.total_bytes, 3_899_392);
        let q4 = arch
            .estimate(KvCacheType::Q4_0, KvCacheType::Q4_0, 256, 1)
            .unwrap();
        assert_eq!(q4.total_bytes, 2_064_384);
        // Non-unified KV allocates a fixed total cell budget, not
        // sequences * context; sequences only partition the cells.
        let two = arch
            .estimate(KvCacheType::F16, KvCacheType::F16, 512, 2)
            .unwrap();
        assert_eq!(two.total_bytes, f16.total_bytes * 2);
        assert_eq!(two.allocated_context_tokens, 512);
        assert_eq!(two.allocated_context_tokens_per_sequence, 256);
    }

    #[test]
    fn native_padding_is_modelled() {
        assert_eq!(allocated_context_tokens(100, 1), (256, 256));
        assert_eq!(allocated_context_tokens(300, 1), (512, 512));
        assert_eq!(allocated_context_tokens(300, 2), (512, 256));
        assert_eq!(allocated_context_tokens(300, 3), (768, 256));
        assert_eq!(allocated_context_tokens(700, 2), (1024, 512));
    }

    #[test]
    fn unified_context_shares_one_cell_budget() {
        assert_eq!(
            allocated_context_tokens_checked(300, 3, KvSequenceMode::Unified).unwrap(),
            (512, 512)
        );
        assert_eq!(
            allocated_context_tokens_checked(100, 2, KvSequenceMode::Unified).unwrap(),
            (256, 256)
        );
        assert_eq!(
            allocated_context_tokens_checked(300, 3, KvSequenceMode::PerSequence).unwrap(),
            (768, 256)
        );
        let arch = KvArchitecture::from_model(&model(2, 12, 1536), None, None, None).unwrap();
        let split = arch
            .estimate_with_mode(
                KvCacheType::F16,
                KvCacheType::F16,
                300,
                3,
                KvSequenceMode::PerSequence,
            )
            .unwrap();
        let unified = arch
            .estimate_with_mode(
                KvCacheType::F16,
                KvCacheType::F16,
                300,
                3,
                KvSequenceMode::Unified,
            )
            .unwrap();
        assert_eq!(split.total_bytes, unified.total_bytes * 3 / 2);
        assert_eq!(unified.allocated_context_tokens, 512);
    }

    #[test]
    fn extreme_values_do_not_panic() {
        assert!(
            allocated_context_tokens_checked(u64::MAX, 1, KvSequenceMode::PerSequence).is_err()
        );
        assert!(allocated_context_tokens_checked(u64::MAX, 1, KvSequenceMode::Unified).is_err());
        let arch = KvArchitecture::from_model(&model(2, 12, 1536), None, None, None).unwrap();
        assert!(arch
            .estimate(KvCacheType::F16, KvCacheType::F16, u64::MAX, 1)
            .is_err());
    }

    #[test]
    fn budget_search_respects_padding_and_cap() {
        let arch = KvArchitecture::from_model(&model(2, 12, 1536), None, None, None).unwrap();
        let per_256 = arch
            .estimate(KvCacheType::F16, KvCacheType::F16, 256, 1)
            .unwrap()
            .total_bytes;
        let (context, estimate) = arch
            .max_context_for_budget(KvCacheType::F16, KvCacheType::F16, 1, per_256, Some(4096))
            .unwrap()
            .unwrap();
        // One full 256-token block fits; 257 tokens needs two blocks.
        assert_eq!(context, 256);
        assert_eq!(estimate.total_bytes, per_256);
        assert!(arch
            .max_context_for_budget(KvCacheType::F16, KvCacheType::F16, 1, per_256 / 2, None)
            .unwrap()
            .is_none());
    }

    #[test]
    fn zero_sequences_is_rejected() {
        let arch = KvArchitecture::from_model(&model(2, 12, 1536), None, None, None).unwrap();
        assert!(arch
            .estimate(KvCacheType::F16, KvCacheType::F16, 256, 0)
            .is_err());
    }

    fn architecture(
        layers: u64,
        kv_heads: Option<u64>,
        kv_heads_per_layer: Option<Vec<u64>>,
        key_length: Option<u64>,
        value_length: Option<u64>,
    ) -> ModelArchitecture {
        ModelArchitecture {
            kind: ArchitectureKind::Dense,
            architecture: Some("llama".to_string()),
            layer_count: Some(layers),
            nextn_predict_layers: None,
            head_count: Some(16),
            head_count_kv: kv_heads,
            head_count_kv_per_layer: kv_heads_per_layer,
            head_count_per_layer: None,
            key_length,
            value_length,
            sliding_window: None,
            non_kv_state: Vec::new(),
            embedding_length: Some(1024),
            context_max: Some(4096),
            expert_count: None,
            expert_used_count: None,
            routed_expert_fraction_bps: None,
            provenance: "test".to_string(),
            notes: Vec::new(),
            limitations: Vec::new(),
        }
    }

    #[test]
    fn per_layer_positive_kv_heads_are_summed_by_layer() {
        let arch = KvArchitecture::from_architecture(
            &architecture(4, None, Some(vec![1, 2, 1, 2]), Some(64), Some(32)),
            Some("m".to_string()),
        )
        .unwrap();
        assert_eq!(arch.attention_kind, AttentionKind::Heterogeneous);
        assert_eq!(arch.kv_heads, 0);
        assert_eq!(arch.kv_heads_per_layer, Some(vec![1, 2, 1, 2]));
        let estimate = arch
            .estimate(KvCacheType::F16, KvCacheType::F16, 256, 1)
            .unwrap();
        // 6 summed layer KV heads * (64 + 32) * 256 tokens * 2 bytes.
        assert_eq!(estimate.total_bytes, 294_912);
    }

    #[test]
    fn zero_per_layer_kv_heads_are_rejected_without_scalar_fallback() {
        let error = KvArchitecture::from_architecture(
            &architecture(2, None, Some(vec![1, 0]), Some(16), Some(16)),
            None,
        )
        .unwrap_err();
        assert!(error.contains("zero entries"));
        assert!(error.contains("positive layers"));
        assert!(error.contains("zero layers"));
        assert!(error.contains("refused"));
    }

    #[test]
    fn explicit_kv_dimensions_and_non_kv_state_are_explicit() {
        let mut meta = architecture(2, Some(2), None, Some(64), Some(32));
        meta.non_kv_state.push(NonKvStateMetadata {
            kind: "ssm".to_string(),
            parameters: [("state_size".to_string(), 128)].into_iter().collect(),
        });
        let arch = KvArchitecture::from_architecture(&meta, None).unwrap();
        assert_eq!(arch.head_dim_k, 64);
        assert_eq!(arch.head_dim_v, 32);
        assert_eq!(arch.non_kv_state.len(), 1);
        assert!(arch
            .unknowns
            .iter()
            .any(|note| note.contains("non-KV state")));
        let estimate = arch
            .estimate(KvCacheType::F16, KvCacheType::F16, 256, 1)
            .unwrap();
        assert_eq!(estimate.confidence_bps, 6_000);
        assert!(estimate
            .unknowns
            .iter()
            .any(|note| note.contains("non-KV state")));
    }

    #[test]
    fn per_layer_kv_array_length_mismatch_is_rejected() {
        let error = KvArchitecture::from_architecture(
            &architecture(4, None, Some(vec![1, 2]), Some(16), Some(16)),
            None,
        )
        .unwrap_err();
        assert!(error.contains("2 entries"));
        assert!(error.contains("layer count is 4"));
    }

    #[test]
    fn q8_kv_is_about_53_percent_of_f16() {
        let arch = KvArchitecture::from_model(&model(2, 12, 1536), None, None, None).unwrap();
        let f16 = arch
            .estimate(KvCacheType::F16, KvCacheType::F16, 256, 1)
            .unwrap();
        let q8 = arch
            .estimate(KvCacheType::Q8_0, KvCacheType::Q8_0, 256, 1)
            .unwrap();
        assert!(q8.total_bytes < f16.total_bytes);
    }

    fn nemochonk_hybrid() -> ModelArchitecture {
        let mut head_count_kv = vec![0u64; 40];
        for layer in [3usize, 7, 12, 17, 22, 27, 32, 36] {
            head_count_kv[layer] = 1;
        }
        ModelArchitecture {
            kind: ArchitectureKind::MixtureOfExperts,
            architecture: Some("nemochonk".to_string()),
            layer_count: Some(40),
            nextn_predict_layers: None,
            head_count: Some(16),
            head_count_kv: None,
            head_count_kv_per_layer: Some(head_count_kv),
            head_count_per_layer: None,
            key_length: Some(256),
            value_length: Some(256),
            sliding_window: None,
            non_kv_state: vec![
                NonKvStateMetadata {
                    kind: "ssm".to_string(),
                    parameters: [
                        ("conv_kernel".to_string(), 4),
                        ("group_count".to_string(), 24),
                        ("inner_size".to_string(), 1536),
                        ("state_size".to_string(), 128),
                        ("time_step_rank".to_string(), 24),
                    ]
                    .into_iter()
                    .collect(),
                },
                NonKvStateMetadata {
                    kind: "indexer".to_string(),
                    parameters: [
                        ("head_count".to_string(), 4),
                        ("key_length".to_string(), 128),
                        ("top_k".to_string(), 2048),
                    ]
                    .into_iter()
                    .collect(),
                },
            ],
            embedding_length: Some(3072),
            context_max: Some(1_048_576),
            expert_count: Some(512),
            expert_used_count: Some(10),
            routed_expert_fraction_bps: None,
            provenance: "synthetic nemochonk metadata".to_string(),
            notes: Vec::new(),
            limitations: Vec::new(),
        }
    }

    #[test]
    fn nemochonk_hybrid_state_layout_matches_native_formulas() {
        let arch =
            KvArchitecture::from_architecture(&nemochonk_hybrid(), Some("m".to_string())).unwrap();
        let hybrid = arch.hybrid_state.as_ref().expect("validated hybrid layout");
        assert_eq!(hybrid.attention_layers, 8);
        assert_eq!(hybrid.recurrent_layers, 32);
        assert_eq!(hybrid.indexer_layers, 8);
        assert_eq!(hybrid.ssm_conv_state_elements, 50_688);
        assert_eq!(hybrid.ssm_recurrent_state_elements, 393_216);
        assert_eq!(hybrid.ssm_bytes_per_element, 4);
        assert!(arch.unknowns.is_empty());
        assert_eq!(arch.kv_heads_per_layer.as_ref().map(Vec::len), Some(40));

        // Requested context 64 pads to 256 cells, n_seq_max=1:
        // attention K/V: 8 layers * 256 dim * 256 cells * 2 B = 1,048,576 each
        // indexer: 8 layers * 128 dim * 256 cells * 2 B = 524,288
        // recurrent: 32 layers * (50,688 + 393,216) * 4 B = 56,819,712
        let f16 = arch
            .estimate(KvCacheType::F16, KvCacheType::F16, 64, 1)
            .unwrap();
        assert_eq!(f16.allocated_context_tokens, 256);
        assert_eq!(f16.k_bytes, 1_048_576);
        assert_eq!(f16.v_bytes, 1_048_576);
        assert_eq!(f16.indexer_cache_bytes, 524_288);
        assert_eq!(f16.recurrent_state_bytes, 56_819_712);
        assert_eq!(f16.total_bytes, 59_441_152);
        assert_eq!(f16.confidence_bps, 6_500);

        let f16_4096 = arch
            .estimate(KvCacheType::F16, KvCacheType::F16, 4096, 1)
            .unwrap();
        assert_eq!(f16_4096.allocated_context_tokens, 4096);
        assert_eq!(f16_4096.k_bytes, 16_777_216);
        assert_eq!(f16_4096.v_bytes, 16_777_216);
        assert_eq!(f16_4096.indexer_cache_bytes, 8_388_608);
        assert_eq!(f16_4096.recurrent_state_bytes, 56_819_712);
        assert_eq!(f16_4096.total_bytes, 98_762_752);

        // Q8_0 includes the native rotation-matrix buffers: attention K rot
        // 256x256 F32 per layer, V rot 64x64 F32 per layer, indexer K rot
        // 128x128 F32 per layer.
        let q8 = arch
            .estimate(KvCacheType::Q8_0, KvCacheType::Q8_0, 256, 1)
            .unwrap();
        assert_eq!(q8.k_bytes, 2_654_208);
        assert_eq!(q8.v_bytes, 688_128);
        assert_eq!(q8.indexer_cache_bytes, 802_816);
        assert_eq!(q8.recurrent_state_bytes, 56_819_712);
        assert_eq!(q8.total_bytes, 60_964_864);
    }

    #[test]
    fn nemochonk_hybrid_state_placement_splits_by_offloaded_layers() {
        let arch =
            KvArchitecture::from_architecture(&nemochonk_hybrid(), Some("m".to_string())).unwrap();
        let offloaded: Vec<u32> = (28..40).collect();
        let split = arch
            .estimate_hybrid_state_placement(
                KvCacheType::F16,
                KvCacheType::F16,
                32768,
                1,
                KvSequenceMode::PerSequence,
                &offloaded,
            )
            .unwrap()
            .expect("hybrid split");
        assert_eq!(split.allocated_context_tokens, 32768);
        assert_eq!(split.total_state_bytes, 392_364_032);
        assert_eq!(split.device_attention_layers, 2);
        assert_eq!(split.device_recurrent_layers, 10);
        assert_eq!(split.host_attention_layers, 6);
        assert_eq!(split.host_recurrent_layers, 22);
        // 2 attention layers * (16 MiB K + 16 MiB V + 8 MiB indexer) +
        // 10 recurrent layers * (202,752 conv + 1,572,864 state).
        assert_eq!(split.device_state_bytes, 83_886_080 + 17_756_160);
        assert_eq!(
            split.host_state_bytes,
            split.total_state_bytes - split.device_state_bytes
        );
        assert_eq!(
            split.device_state_bytes + split.host_state_bytes,
            split.total_state_bytes
        );

        let all = arch
            .estimate_hybrid_state_placement(
                KvCacheType::F16,
                KvCacheType::F16,
                4096,
                1,
                KvSequenceMode::PerSequence,
                &(0..40).collect::<Vec<_>>(),
            )
            .unwrap()
            .unwrap();
        assert_eq!(all.device_state_bytes, 98_762_752);
        assert_eq!(all.host_state_bytes, 0);
        let none = arch
            .estimate_hybrid_state_placement(
                KvCacheType::F16,
                KvCacheType::F16,
                4096,
                1,
                KvSequenceMode::PerSequence,
                &[],
            )
            .unwrap()
            .unwrap();
        assert_eq!(none.device_state_bytes, 0);
        assert_eq!(none.host_state_bytes, 98_762_752);
        let q8 = arch
            .estimate_hybrid_state_placement(
                KvCacheType::Q8_0,
                KvCacheType::Q8_0,
                256,
                1,
                KvSequenceMode::PerSequence,
                &offloaded,
            )
            .unwrap()
            .unwrap();
        assert_eq!(q8.total_state_bytes, 60_964_864);
        assert_eq!(
            q8.device_state_bytes + q8.host_state_bytes,
            q8.total_state_bytes
        );
        assert!(arch
            .estimate_hybrid_state_placement(
                KvCacheType::F16,
                KvCacheType::F16,
                4096,
                1,
                KvSequenceMode::PerSequence,
                &[40],
            )
            .is_err());
        // Non-hybrid layouts return None so existing conservative billing stays.
        let non_hybrid = KvArchitecture::from_architecture(
            &architecture(4, Some(2), None, Some(64), Some(64)),
            None,
        )
        .unwrap();
        assert!(non_hybrid
            .estimate_hybrid_state_placement(
                KvCacheType::F16,
                KvCacheType::F16,
                256,
                1,
                KvSequenceMode::PerSequence,
                &[3],
            )
            .unwrap()
            .is_none());
    }

    #[test]
    fn nemochonk_hybrid_layout_variants_fail_closed() {
        let mut meta = nemochonk_hybrid();
        meta.nextn_predict_layers = Some(1);
        let error = KvArchitecture::from_architecture(&meta, None).unwrap_err();
        assert!(error.contains("zero entries"));
        assert!(error.contains("NextN/MTP"));

        let mut meta = nemochonk_hybrid();
        meta.sliding_window = Some(128);
        let error = KvArchitecture::from_architecture(&meta, None).unwrap_err();
        assert!(error.contains("sliding-window"));

        let mut meta = nemochonk_hybrid();
        meta.non_kv_state[0]
            .parameters
            .insert("state_size".to_string(), 64);
        let error = KvArchitecture::from_architecture(&meta, None).unwrap_err();
        assert!(error.contains("ssm.state_size 64"));

        let mut meta = nemochonk_hybrid();
        meta.non_kv_state[1]
            .parameters
            .insert("kpool".to_string(), 4);
        let error = KvArchitecture::from_architecture(&meta, None).unwrap_err();
        assert!(error.contains("indexer metadata parameter 'kpool'"));

        let mut meta = nemochonk_hybrid();
        let values = meta.head_count_kv_per_layer.as_mut().unwrap();
        values[3] = 2;
        let error = KvArchitecture::from_architecture(&meta, None).unwrap_err();
        assert!(error.contains("attention.head_count_kv value 2"));
    }
}
