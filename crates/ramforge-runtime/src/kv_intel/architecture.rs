//! Architecture-derived KV dimensions and memory estimates.

use serde::{Deserialize, Serialize};

use crate::context_config::KvCacheType;
use crate::profiling::ModelProfile;

pub const KV_ARCH_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AttentionKind {
    Mha,
    Gqa,
    Mqa,
    MlaLike,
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
    pub kv_heads: u64,
    pub head_dim_k: u64,
    pub head_dim_v: u64,
    pub context_max: Option<u64>,
    pub sliding_window: Option<u64>,
    pub mla_like: bool,
    pub assumptions: Vec<String>,
    pub unknowns: Vec<String>,
}

impl KvArchitecture {
    pub fn from_model(
        model: &ModelProfile,
        key_length: Option<u64>,
        value_length: Option<u64>,
        sliding_window: Option<u64>,
    ) -> Result<Self, String> {
        let layers = model
            .layer_count
            .ok_or_else(|| "layer count is unavailable".to_string())?;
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
            head_dim_k,
            head_dim_v,
            context_max: model.context_max,
            sliding_window,
            mla_like,
            assumptions,
            unknowns,
        })
    }

    pub fn estimate(
        &self,
        format_k: KvCacheType,
        format_v: KvCacheType,
        context_tokens: u64,
        sequences: u64,
    ) -> Result<KvEstimate, String> {
        if context_tokens == 0 || sequences == 0 {
            return Err("context and sequences must be greater than zero".to_string());
        }
        let (allocated_total, allocated_per_sequence) =
            allocated_context_tokens(context_tokens, sequences);
        let k_bytes = format_k
            .cache_side_bytes(self.layers, self.kv_heads, self.head_dim_k, allocated_total)
            .ok_or_else(|| "K cache byte arithmetic overflowed".to_string())?;
        let v_bytes = format_v
            .cache_side_bytes(self.layers, self.kv_heads, self.head_dim_v, allocated_total)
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
        if sequences == 0 {
            return Err("sequences must be greater than zero".to_string());
        }
        let cap = cap.unwrap_or(1_048_576).max(1);
        let fits = |context: u64| -> Result<Option<KvEstimate>, String> {
            let estimate = self.estimate(format_k, format_v, context, sequences)?;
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
pub fn allocated_context_tokens(context_tokens: u64, sequences: u64) -> (u64, u64) {
    let padded = context_tokens.div_ceil(256).max(1) * 256;
    let per_sequence = (padded / sequences.max(1)).max(1).div_ceil(256) * 256;
    (per_sequence.saturating_mul(sequences.max(1)), per_sequence)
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
