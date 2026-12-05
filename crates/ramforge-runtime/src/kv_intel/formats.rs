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
    pub requires_flash_attention: bool,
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

/// Runtime restrictions for a model.
pub fn format_supported(
    format: KvCacheType,
    head_dim_k: u64,
    head_dim_v: u64,
    flash_attention: bool,
    mla_like: bool,
) -> (KvSupport, Vec<String>) {
    let mut notes = Vec::new();
    if format.is_quantized() {
        if !flash_attention {
            return (
                KvSupport::Unsupported,
                vec!["quantized KV requires flash attention".to_string()],
            );
        }
        let width = 32u64;
        if head_dim_k % width != 0 || head_dim_v % width != 0 {
            return (
                KvSupport::Unsupported,
                vec![format!(
                    "block size {width} does not divide K/V head dimensions {head_dim_k}/{head_dim_v}"
                )],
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
    fn quantized_requires_flash_and_alignment() {
        let (status, _) = format_supported(KvCacheType::Q4_0, 128, 128, false, false);
        assert_eq!(status, KvSupport::Unsupported);
        let (status, _) = format_supported(KvCacheType::Q4_0, 80, 128, true, false);
        assert_eq!(status, KvSupport::Unsupported);
        let (status, _) = format_supported(KvCacheType::Q4_0, 128, 128, true, false);
        assert_eq!(status, KvSupport::SupportedWithRestrictions);
    }
}
