//! Architecture-derived KV dimensions and memory estimates.

use serde::{Deserialize, Serialize};

use ramforge_core::GgufModel;

use crate::context_config::KvCacheType;
use crate::model_architecture::{inspect_architecture, ModelArchitecture, NonKvStateMetadata};
use crate::profiling::ModelProfile;

pub const KV_ARCH_SCHEMA_VERSION: u32 = 1;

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
    /// are not included in KV estimates; their presence is surfaced in unknowns.
    #[serde(default)]
    pub non_kv_state: Vec<NonKvStateMetadata>,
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
                assumptions.push(
                    "per-layer attention.head_count_kv array used; KV estimate sums each layer's KV heads"
                        .to_string(),
                );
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
        if !non_kv_state.is_empty() {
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
            if (limitation.contains("attention.")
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
            if layers.contains(&0) {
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
        let k_bytes = self
            .side_bytes_for_context(format_k, self.head_dim_k, allocated_total)
            .ok_or_else(|| "K cache byte arithmetic overflowed".to_string())?;
        let v_bytes = self
            .side_bytes_for_context(format_v, self.head_dim_v, allocated_total)
            .ok_or_else(|| "V cache byte arithmetic overflowed".to_string())?;
        let total = k_bytes
            .checked_add(v_bytes)
            .ok_or_else(|| "KV total overflowed".to_string())?;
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
            total_bytes: total,
            bytes_per_token,
            confidence_bps: if self.unknowns.is_empty() {
                8_000
            } else {
                6_000
            },
            assumptions: self.assumptions.clone(),
            unknowns: self.unknowns.clone(),
        })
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
    pub k_bytes: u64,
    pub v_bytes: u64,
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
}
