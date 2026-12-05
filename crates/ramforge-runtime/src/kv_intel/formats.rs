//! KV format capability registry grounded in the pinned runtime rules.

use serde::{Deserialize, Serialize};

use crate::context_config::KvCacheType;

pub const KV_FORMAT_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvSupport {
    Supported,
    SupportedWithRestrictions,
    Unknown,
    Unsupported,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvFormatCapability {
    pub format: String,
    pub native_type: String,
    pub quantized: bool,
    pub block_width: Option<u32>,
    pub block_bytes: Option<u32>,
    pub k_supported: KvSupport,
    pub v_supported: KvSupport,
    pub independent_kv: KvSupport,
    /// Retained compatibility flag: true when the V side needs flash attention.
    pub requires_flash_attention: bool,
    pub k_requires_flash_attention: bool,
    pub v_requires_flash_attention: bool,
    pub note: String,
}

fn capability(format: KvCacheType) -> KvFormatCapability {
    let quantized = format.is_quantized();
    let (width, bytes) = match format {
        KvCacheType::Q8_0 => (Some(32), Some(34)),
        KvCacheType::Q5_1 => (Some(32), Some(24)),
        KvCacheType::Q5_0 => (Some(32), Some(22)),
        KvCacheType::Q4_1 => (Some(32), Some(20)),
        KvCacheType::Q4_0 => (Some(32), Some(18)),
        _ => (None, None),
    };
    KvFormatCapability {
        format: format.label().to_string(),
        native_type: format.label().to_string(),
        quantized,
        block_width: width,
        block_bytes: bytes,
        k_supported: if quantized {
            KvSupport::SupportedWithRestrictions
        } else {
            KvSupport::Supported
        },
        v_supported: if quantized {
            KvSupport::SupportedWithRestrictions
        } else {
            KvSupport::Supported
        },
        independent_kv: KvSupport::Supported,
        requires_flash_attention: quantized,
        k_requires_flash_attention: false,
        v_requires_flash_attention: quantized,
        note: if quantized {
            "block size must divide the head dimension; quantized V requires flash attention; MLA/DeepSeek4 require matching K/V"
                .to_string()
        } else {
            "unquantized KV; no flash-attention restriction for V".to_string()
        },
    }
}

/// Format matrix at the pinned runtime. This is a capability declaration; it is
/// not proof that every backend kernel supports every format. Use allocation
/// and quality experiments to validate a backend/model combination.
pub fn format_matrix() -> Vec<KvFormatCapability> {
    [
        KvCacheType::F32,
        KvCacheType::F16,
        KvCacheType::BF16,
        KvCacheType::Q8_0,
        KvCacheType::Q5_1,
        KvCacheType::Q5_0,
        KvCacheType::Q4_1,
        KvCacheType::Q4_0,
    ]
    .into_iter()
    .map(capability)
    .collect()
}

/// Side of the KV cache. Quantized V requires flash attention; quantized K
/// does not at the pinned revision.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvSide {
    K,
    V,
}

/// Runtime restrictions for one KV side.
pub fn format_supported_for_side(
    format: KvCacheType,
    side: KvSide,
    head_dim: u64,
    flash_attention: bool,
    mla_like: bool,
) -> (KvSupport, Vec<String>) {
    let mut notes = Vec::new();
    if head_dim == 0 {
        return (
            KvSupport::Unsupported,
            vec!["head dimension must be greater than zero".to_string()],
        );
    }
    if format.is_quantized() {
        if side == KvSide::V && !flash_attention {
            return (
                KvSupport::Unsupported,
                vec!["quantized V requires flash attention".to_string()],
            );
        }
        let width = 32u64;
        if head_dim % width != 0 {
            return (
                KvSupport::Unsupported,
                vec![format!(
                    "block size {width} does not divide {:?} head dimension {head_dim}",
                    side
                )],
            );
        }
        if side == KvSide::K && !flash_attention {
            notes.push(
                "quantized K without flash attention is accepted by the pinned runtime but backend kernels still need empirical validation"
                    .to_string(),
            );
        }
    }
    if mla_like {
        notes.push("MLA/DeepSeek4 require matching K and V cache types".to_string());
    }
    if format.is_quantized() {
        notes.push("backend kernel support must be validated empirically".to_string());
    }
    let status = if format.is_quantized() {
        KvSupport::SupportedWithRestrictions
    } else {
        KvSupport::Supported
    };
    (status, notes)
}

/// Conservative both-sides check retained for callers that do not model K and
/// V separately. A quantized V requires flash attention.
pub fn format_supported(
    format: KvCacheType,
    head_dim_k: u64,
    head_dim_v: u64,
    flash_attention: bool,
    mla_like: bool,
) -> (KvSupport, Vec<String>) {
    let (k_status, mut notes) =
        format_supported_for_side(format, KvSide::K, head_dim_k, flash_attention, mla_like);
    let (v_status, v_notes) =
        format_supported_for_side(format, KvSide::V, head_dim_v, flash_attention, mla_like);
    notes.extend(v_notes);
    if k_status == KvSupport::Unsupported || v_status == KvSupport::Unsupported {
        (KvSupport::Unsupported, notes)
    } else if format.is_quantized() {
        (KvSupport::SupportedWithRestrictions, notes)
    } else {
        (KvSupport::Supported, notes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matrix_contains_all_supported_kinds() {
        let matrix = format_matrix();
        assert_eq!(matrix.len(), 8);
        assert!(matrix
            .iter()
            .any(|entry| entry.format == "q8_0" && entry.quantized));
        assert!(matrix
            .iter()
            .any(|entry| entry.format == "bf16" && !entry.quantized));
    }

    #[test]
    fn quantized_v_requires_flash_but_quantized_k_does_not() {
        let (status, _) =
            format_supported_for_side(KvCacheType::Q4_0, KvSide::V, 128, false, false);
        assert_eq!(status, KvSupport::Unsupported);
        let (status, notes) =
            format_supported_for_side(KvCacheType::Q4_0, KvSide::K, 128, false, false);
        assert_eq!(status, KvSupport::SupportedWithRestrictions);
        assert!(notes.iter().any(|note| note.contains("empirical")));
        let (status, _) = format_supported_for_side(KvCacheType::Q4_0, KvSide::V, 80, true, false);
        assert_eq!(status, KvSupport::Unsupported);
        let (status, _) = format_supported_for_side(KvCacheType::Q4_0, KvSide::V, 128, true, false);
        assert_eq!(status, KvSupport::SupportedWithRestrictions);
        let (status, _) = format_supported_for_side(KvCacheType::F16, KvSide::V, 0, false, false);
        assert_eq!(status, KvSupport::Unsupported);
    }
}
