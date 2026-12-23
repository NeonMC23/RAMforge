//! Conservative model resource requirements derived from GGUF metadata.
//!
//! File size, tensor payload size, mapped size, resident memory, and runtime
//! allocation are distinct facts. Estimates stay labeled as estimates and
//! missing metadata stays unknown.

use serde::{Deserialize, Serialize};

use ramforge_core::GgufModel;

use crate::context_config::KvCacheType;

pub const MODEL_REQUIREMENTS_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RequirementCertainty {
    Exact,
    Estimated,
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RequirementBytes {
    pub bytes: Option<u64>,
    pub certainty: RequirementCertainty,
    pub provenance: String,
    pub detail: Option<String>,
}

impl RequirementBytes {
    pub fn exact(bytes: u64, provenance: impl Into<String>) -> Self {
        Self {
            bytes: Some(bytes),
            certainty: RequirementCertainty::Exact,
            provenance: provenance.into(),
            detail: None,
        }
    }

    pub fn estimated(bytes: u64, detail: impl Into<String>) -> Self {
        Self {
            bytes: Some(bytes),
            certainty: RequirementCertainty::Estimated,
            provenance: "derived estimate".to_string(),
            detail: Some(detail.into()),
        }
    }

    pub fn unknown(detail: impl Into<String>) -> Self {
        Self {
            bytes: None,
            certainty: RequirementCertainty::Unknown,
            provenance: "unavailable".to_string(),
            detail: Some(detail.into()),
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        match (self.certainty, self.bytes) {
            (RequirementCertainty::Unknown, None) => Ok(()),
            (RequirementCertainty::Unknown, Some(_)) => {
                Err("unknown requirement carries a byte value".to_string())
            }
            (_, Some(_)) => Ok(()),
            (_, None) => Err("exact/estimated requirement has no byte value".to_string()),
        }
    }

    pub fn checked_add(&self, other: &Self) -> Self {
        let Some(left) = self.bytes else {
            return Self::unknown(
                self.detail
                    .clone()
                    .unwrap_or_else(|| "left unknown".to_string()),
            );
        };
        let Some(right) = other.bytes else {
            return Self::unknown(
                other
                    .detail
                    .clone()
                    .unwrap_or_else(|| "right unknown".to_string()),
            );
        };
        let Some(sum) = left.checked_add(right) else {
            return Self::unknown("requirement byte sum overflow");
        };
        let (certainty, provenance, detail) = if self.certainty == RequirementCertainty::Exact
            && other.certainty == RequirementCertainty::Exact
        {
            (RequirementCertainty::Exact, "exact sum", None)
        } else {
            (
                RequirementCertainty::Estimated,
                "estimated sum",
                Some("one or more contributions is estimated".to_string()),
            )
        };
        Self {
            bytes: Some(sum),
            certainty,
            provenance: provenance.to_string(),
            detail,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelRequirementConfig {
    pub context_tokens: u32,
    pub batch_tokens: u32,
    /// Bytes per KV element. GGUF does not always expose this; f16 (2) is a
    /// common assumption and remains marked as an estimate.
    pub kv_bytes_per_element: u8,
}

impl Default for ModelRequirementConfig {
    fn default() -> Self {
        Self {
            context_tokens: 2048,
            batch_tokens: 1,
            kv_bytes_per_element: 2,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelRequirements {
    pub schema_version: u32,
    pub model_fingerprint: Option<String>,
    pub model_name: Option<String>,
    pub architecture: Option<String>,
    pub architecture_info: Option<crate::model_architecture::ModelArchitecture>,
    pub quantization: Option<String>,
    pub tensor_count: usize,
    pub file_bytes: RequirementBytes,
    pub tensor_payload_bytes: RequirementBytes,
    pub fully_resident_weight_bytes: RequirementBytes,
    pub kv_cache_bytes: RequirementBytes,
    /// Component breakdown when a validated architecture-specific hybrid state
    /// layout accounts for attention KV, indexer cache and recurrent state.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state_breakdown: Option<crate::kv_intel::KvStateBreakdown>,
    pub context_tokens: u32,
    pub batch_tokens: u32,
    pub model_max_context_tokens: Option<u64>,
    pub resident_weights_plus_kv_bytes: RequirementBytes,
    pub mapped_weights_plus_kv_bytes: RequirementBytes,
    pub unknown_requirements: Vec<String>,
    pub assumptions: Vec<String>,
}

impl ModelRequirements {
    /// Recompute the KV estimate for a selected cache dtype.
    ///
    /// The base estimate in [`model_requirements`] keeps the historical
    /// F16-per-element assumption. This method replaces it with exact
    /// per-type block accounting when architecture metadata is available and
    /// refreshes the dependent sums. It never claims a native allocation.
    pub fn apply_kv_cache_type(&mut self, kv_type: KvCacheType) -> Result<(), String> {
        self.apply_kv_cache_types(kv_type, kv_type)
    }

    /// Recompute the KV estimate with independent K and V cache dtypes.
    pub fn apply_kv_cache_types(
        &mut self,
        kv_type_k: KvCacheType,
        kv_type_v: KvCacheType,
    ) -> Result<(), String> {
        let architecture = self
            .architecture_info
            .clone()
            .ok_or_else(|| "architecture metadata is unavailable; cannot size KV".to_string())?;
        clear_kv_notes(&mut self.assumptions, &mut self.unknown_requirements);
        let layout = match crate::kv_intel::KvArchitecture::from_architecture(
            &architecture,
            self.model_fingerprint.clone(),
        ) {
            Ok(layout) => layout,
            Err(reason) => {
                let detail = format!("KV accounting unavailable: {reason}");
                self.unknown_requirements.push(detail.clone());
                for state in &architecture.non_kv_state {
                    self.unknown_requirements.push(format!(
                        "non-KV state ({}) is present but not included in KV byte estimate",
                        state.kind
                    ));
                }
                self.state_breakdown = None;
                self.kv_cache_bytes = RequirementBytes::unknown(detail.clone());
                self.resident_weights_plus_kv_bytes = self
                    .fully_resident_weight_bytes
                    .checked_add(&self.kv_cache_bytes);
                self.mapped_weights_plus_kv_bytes =
                    RequirementBytes::unknown(format!("KV estimate unavailable: {detail}"));
                return Ok(());
            }
        };
        let estimate = match layout.estimate_with_mode(
            kv_type_k,
            kv_type_v,
            u64::from(self.context_tokens),
            1,
            crate::kv_intel::KvSequenceMode::PerSequence,
        ) {
            Ok(estimate) => estimate,
            Err(reason) => {
                self.state_breakdown = None;
                return Err(reason);
            }
        };
        if layout.hybrid_state.is_some() {
            self.assumptions.push(hybrid_state_assumption(
                &layout,
                &estimate,
                self.context_tokens,
            ));
        } else {
            let kv_heads_description = if layout.kv_heads_per_layer.is_some() {
                "per-layer".to_string()
            } else {
                layout.kv_heads.to_string()
            };
            let head_dim_description = if layout.head_dim_k == layout.head_dim_v {
                layout.head_dim_k.to_string()
            } else {
                format!("K={} / V={}", layout.head_dim_k, layout.head_dim_v)
            };
            let assumption = format!(
                "KV estimate uses {} K / {} V block accounting: {} layers, {} KV heads, head dimension {}, {} context tokens; batch traffic is not included",
                kv_type_k.label(),
                kv_type_v.label(),
                layout.layers,
                kv_heads_description,
                head_dim_description,
                self.context_tokens
            );
            self.assumptions.push(assumption);
        }
        if layout.mla_like {
            self.assumptions.push(
                "MLA architectures may allocate additional compressed/rope KV state beyond the head-count formula; treat this estimate as a lower bound and prefer native context readback"
                    .to_string(),
            );
        }
        push_kv_layout_unknowns(&layout, &mut self.unknown_requirements);
        self.state_breakdown = state_breakdown_for(&layout, &estimate);
        let (detail, mapped_detail) = if self.state_breakdown.is_some() {
            (
                hybrid_state_detail(&estimate),
                "mapped weights are not assumed resident; only the hybrid state estimate is included"
                    .to_string(),
            )
        } else {
            (
                "architecture-derived KV cache estimate".to_string(),
                "mapped weights are not assumed resident; only the KV estimate is included"
                    .to_string(),
            )
        };
        self.kv_cache_bytes = RequirementBytes::estimated(estimate.total_bytes, detail);
        self.resident_weights_plus_kv_bytes = self
            .fully_resident_weight_bytes
            .checked_add(&self.kv_cache_bytes);
        self.mapped_weights_plus_kv_bytes =
            RequirementBytes::estimated(estimate.total_bytes, mapped_detail);
        Ok(())
    }

    pub fn validate(&self) -> Result<(), String> {
        for requirement in [
            &self.file_bytes,
            &self.tensor_payload_bytes,
            &self.fully_resident_weight_bytes,
            &self.kv_cache_bytes,
            &self.resident_weights_plus_kv_bytes,
            &self.mapped_weights_plus_kv_bytes,
        ] {
            requirement.validate()?;
        }
        if let Some(breakdown) = &self.state_breakdown {
            let sum = breakdown
                .attention_kv_bytes
                .checked_add(breakdown.indexer_cache_bytes)
                .and_then(|value| value.checked_add(breakdown.recurrent_state_bytes))
                .ok_or_else(|| "hybrid state breakdown byte sum overflowed".to_string())?;
            if sum != breakdown.total_state_bytes {
                return Err(
                    "hybrid state breakdown components do not sum to total_state_bytes".to_string(),
                );
            }
            if let Some(bytes) = self.kv_cache_bytes.bytes {
                if bytes != breakdown.total_state_bytes {
                    return Err("hybrid state breakdown does not match kv_cache_bytes".to_string());
                }
            }
        }
        if self.context_tokens == 0 {
            return Err("context_tokens must be greater than zero".to_string());
        }
        if self.batch_tokens == 0 {
            return Err("batch_tokens must be greater than zero".to_string());
        }
        Ok(())
    }

    pub fn to_json(&self) -> Result<serde_json::Value, String> {
        serde_json::to_value(self).map_err(|error| error.to_string())
    }
}

/// Stable-enough, non-cryptographic file fingerprint for local comparison.
/// Reads a bounded header sample and the file size; it is not a security hash.
pub fn model_file_fingerprint(model: &GgufModel) -> Option<String> {
    use std::io::Read;
    let mut file = std::fs::File::open(&model.path).ok()?;
    let mut header = vec![0u8; 64 * 1024];
    let read = file.read(&mut header).ok()?;
    header.truncate(read);
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in &header {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash ^= model.file_size;
    hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    Some(format!("fnv1a64:{hash:016x}:size={}", model.file_size))
}

/// Derive requirements from GGUF metadata without reading tensor payloads.
pub fn model_requirements(model: &GgufModel, config: ModelRequirementConfig) -> ModelRequirements {
    let info = model.info();
    let mut unknown_requirements = Vec::new();
    let mut assumptions = Vec::new();

    let tensor_payload = match sum_tensor_bytes(model) {
        Some(bytes) => RequirementBytes::exact(bytes, "sum of GGUF tensor byte lengths"),
        None => {
            unknown_requirements.push("some tensor byte lengths are unknown".to_string());
            RequirementBytes::unknown("one or more tensor byte lengths are unavailable")
        }
    };
    let file = RequirementBytes::exact(model.file_size, "GGUF file size");
    let fully_resident = if tensor_payload.bytes.is_some() {
        RequirementBytes::estimated(
            tensor_payload.bytes.unwrap_or(0),
            "assumes GGUF tensor payloads are resident without alignment or backend overhead",
        )
    } else {
        RequirementBytes::unknown("tensor payload size is incomplete")
    };
    let fingerprint = model_file_fingerprint(model);
    let architecture_info = crate::model_architecture::inspect_architecture(model);
    let (kv, state_breakdown) = kv_cache_requirement(
        &architecture_info,
        fingerprint.as_deref(),
        config,
        &mut unknown_requirements,
        &mut assumptions,
    );
    let resident_sum = fully_resident.checked_add(&kv);
    // A file-backed mapping does not imply that all weights are resident. The
    // mapped-plus-KV figure is intentionally only a lower-bound-shaped estimate
    // for planning discussion, not a fit guarantee.
    let mapped_sum = if let Some(kv_bytes) = kv.bytes {
        RequirementBytes::estimated(
            kv_bytes,
            "mapped weights are not assumed resident; only the KV estimate is included",
        )
    } else {
        RequirementBytes::unknown("KV estimate unavailable; mapped residency cannot be bounded")
    };

    ModelRequirements {
        schema_version: MODEL_REQUIREMENTS_SCHEMA_VERSION,
        model_fingerprint: fingerprint,
        model_name: info.name.clone(),
        architecture: info.architecture.clone(),
        architecture_info: Some(architecture_info),
        quantization: info.file_type.map(quantization_label),
        tensor_count: model.tensors.len(),
        file_bytes: file,
        tensor_payload_bytes: tensor_payload,
        fully_resident_weight_bytes: fully_resident,
        kv_cache_bytes: kv,
        state_breakdown,
        context_tokens: config.context_tokens,
        batch_tokens: config.batch_tokens,
        model_max_context_tokens: info.context_length,
        resident_weights_plus_kv_bytes: resident_sum,
        mapped_weights_plus_kv_bytes: mapped_sum,
        unknown_requirements,
        assumptions,
    }
}

fn sum_tensor_bytes(model: &GgufModel) -> Option<u64> {
    let mut total = 0u64;
    for tensor in &model.tensors {
        let bytes = tensor.byte_length?;
        total = total.checked_add(bytes)?;
    }
    Some(total)
}

fn clear_kv_notes(assumptions: &mut Vec<String>, unknown: &mut Vec<String>) {
    assumptions.retain(|value| {
        !value.starts_with("KV estimate ")
            && !value.starts_with("Hybrid state estimate")
            && !value.starts_with("MLA architectures")
            && !value.starts_with("KV accounting")
            && !value.starts_with("non-KV state")
    });
    unknown.retain(|value| {
        !value.starts_with("KV accounting")
            && !value.starts_with("non-KV state")
            && !value.starts_with("attention.head_count_kv metadata is absent")
            && !value.starts_with("Hybrid state accounting")
    });
}

fn push_kv_layout_unknowns(layout: &crate::kv_intel::KvArchitecture, unknown: &mut Vec<String>) {
    for note in &layout.unknowns {
        let entry = if note.starts_with("non-KV state") {
            note.clone()
        } else {
            format!("KV accounting: {note}")
        };
        if !unknown.contains(&entry) {
            unknown.push(entry);
        }
    }
}

fn state_breakdown_for(
    layout: &crate::kv_intel::KvArchitecture,
    estimate: &crate::kv_intel::KvEstimate,
) -> Option<crate::kv_intel::KvStateBreakdown> {
    layout
        .hybrid_state
        .as_ref()
        .map(|_| crate::kv_intel::KvStateBreakdown {
            attention_kv_bytes: estimate.k_bytes.saturating_add(estimate.v_bytes),
            indexer_cache_bytes: estimate.indexer_cache_bytes,
            recurrent_state_bytes: estimate.recurrent_state_bytes,
            total_state_bytes: estimate.total_bytes,
        })
}

fn hybrid_state_detail(estimate: &crate::kv_intel::KvEstimate) -> String {
    format!(
        "architecture-derived hybrid state estimate (attention KV + indexer cache + recurrent F32 state): attention_kv={} indexer_cache={} recurrent_state={} total={} bytes; source-derived estimate, not a native measured allocation",
        estimate.k_bytes.saturating_add(estimate.v_bytes),
        estimate.indexer_cache_bytes,
        estimate.recurrent_state_bytes,
        estimate.total_bytes
    )
}

fn hybrid_state_assumption(
    layout: &crate::kv_intel::KvArchitecture,
    estimate: &crate::kv_intel::KvEstimate,
    context_tokens: u32,
) -> String {
    let hybrid = layout
        .hybrid_state
        .as_ref()
        .expect("hybrid assumption requires validated layout");
    format!(
        "Hybrid state estimate uses {} K / {} V block accounting (source-derived native layout): {} attention layers, {} indexer layers (key dim {}), {} recurrent SSM layers (F32 state), {} context tokens, allocated cells {} -> attention KV {} B + indexer cache {} B + recurrent state {} B = {} B; batch traffic is not included; n_rs_seq=0 and default trunk context only; not a native measured allocation",
        estimate.format_k,
        estimate.format_v,
        hybrid.attention_layers,
        hybrid.indexer_layers,
        hybrid.indexer_head_dim,
        hybrid.recurrent_layers,
        context_tokens,
        estimate.allocated_context_tokens,
        estimate.k_bytes.saturating_add(estimate.v_bytes),
        estimate.indexer_cache_bytes,
        estimate.recurrent_state_bytes,
        estimate.total_bytes,
    )
}

fn kv_cache_requirement(
    architecture: &crate::model_architecture::ModelArchitecture,
    model_fingerprint: Option<&str>,
    config: ModelRequirementConfig,
    unknown: &mut Vec<String>,
    assumptions: &mut Vec<String>,
) -> (RequirementBytes, Option<crate::kv_intel::KvStateBreakdown>) {
    if config.kv_bytes_per_element == 0 {
        unknown.push("KV element size is zero".to_string());
        return (RequirementBytes::unknown("KV element size is zero"), None);
    }
    let layout = match crate::kv_intel::KvArchitecture::from_architecture(
        architecture,
        model_fingerprint.map(str::to_string),
    ) {
        Ok(layout) => layout,
        Err(reason) => {
            let detail = format!("KV accounting unavailable: {reason}");
            if !unknown.contains(&detail) {
                unknown.push(detail.clone());
            }
            for state in &architecture.non_kv_state {
                let note = format!(
                    "non-KV state ({}) is present but not included in KV byte estimate",
                    state.kind
                );
                if !unknown.contains(&note) {
                    unknown.push(note);
                }
            }
            return (RequirementBytes::unknown(detail), None);
        }
    };
    let context_tokens = u64::from(config.context_tokens);
    let (bytes, state_breakdown, estimate) = if config.kv_bytes_per_element == 2 {
        match layout.estimate(KvCacheType::F16, KvCacheType::F16, context_tokens, 1) {
            Ok(estimate) => {
                let breakdown = state_breakdown_for(&layout, &estimate);
                (estimate.total_bytes, breakdown, Some(estimate))
            }
            Err(reason) => {
                let detail = format!("KV accounting unavailable: {reason}");
                if !unknown.contains(&detail) {
                    unknown.push(detail.clone());
                }
                return (RequirementBytes::unknown(detail), None);
            }
        }
    } else {
        if layout.hybrid_state.is_some() {
            let detail = "Hybrid state accounting unavailable: typed K/V cache types are required because recurrent state is fixed F32 and indexer cache follows K type; legacy bytes-per-element cannot represent this layout".to_string();
            if !unknown.contains(&detail) {
                unknown.push(detail.clone());
            }
            return (RequirementBytes::unknown(detail), None);
        }
        let Some(elements) = layout.element_count(
            context_tokens,
            1,
            crate::kv_intel::KvSequenceMode::PerSequence,
        ) else {
            let detail =
                "KV accounting unavailable: K/V element count could not be computed".to_string();
            if !unknown.contains(&detail) {
                unknown.push(detail.clone());
            }
            return (RequirementBytes::unknown(detail), None);
        };
        let Some(bytes) = elements.checked_mul(u64::from(config.kv_bytes_per_element)) else {
            let detail = "KV accounting unavailable: KV byte count overflowed".to_string();
            if !unknown.contains(&detail) {
                unknown.push(detail.clone());
            }
            return (RequirementBytes::unknown(detail), None);
        };
        (bytes, None, None)
    };
    if layout.hybrid_state.is_some() {
        let estimate = estimate.as_ref().expect("hybrid estimate is available");
        assumptions.push(hybrid_state_assumption(
            &layout,
            estimate,
            config.context_tokens,
        ));
    } else {
        let kv_heads_description = if layout.kv_heads_per_layer.is_some() {
            "per-layer".to_string()
        } else {
            layout.kv_heads.to_string()
        };
        let head_dim_description = if layout.head_dim_k == layout.head_dim_v {
            layout.head_dim_k.to_string()
        } else {
            format!("K={} / V={}", layout.head_dim_k, layout.head_dim_v)
        };
        assumptions.push(format!(
            "KV estimate uses {} bytes per element K and V with 256-token-native padding: {} layers, {} KV heads, head dimension {}, {} context tokens; batch {} is not included in the KV total",
            config.kv_bytes_per_element,
            layout.layers,
            kv_heads_description,
            head_dim_description,
            config.context_tokens,
            config.batch_tokens,
        ));
    }
    push_kv_layout_unknowns(&layout, unknown);
    let detail = if state_breakdown.is_some() {
        estimate
            .as_ref()
            .map(hybrid_state_detail)
            .unwrap_or_else(|| "architecture-derived hybrid state estimate".to_string())
    } else {
        "architecture-derived KV cache estimate".to_string()
    };
    (RequirementBytes::estimated(bytes, detail), state_breakdown)
}

pub fn quantization_label(file_type: u32) -> String {
    match file_type {
        0 => "all-f32",
        1 => "mostly-f16",
        2 => "mostly-q4_0",
        3 => "mostly-q4_1",
        7 => "mostly-q8_0",
        8 => "mostly-q5_0",
        9 => "mostly-q5_1",
        10 => "mostly-q2_k",
        11 => "mostly-q3_k_s",
        12 => "mostly-q3_k_m",
        13 => "mostly-q3_k_l",
        14 => "mostly-q4_k_s",
        15 => "mostly-q4_k_m",
        16 => "mostly-q5_k_s",
        17 => "mostly-q5_k_m",
        18 => "mostly-q6_k",
        19 => "mostly-iq2_xxs",
        20 => "mostly-iq2_xs",
        21 => "mostly-q2_k_s",
        22 => "mostly-iq3_xs",
        23 => "mostly-iq3_xxs",
        24 => "mostly-iq1_s",
        25 => "mostly-iq4_nl",
        26 => "mostly-iq3_s",
        27 => "mostly-iq3_m",
        28 => "mostly-iq2_s",
        29 => "mostly-iq2_m",
        30 => "mostly-iq4_xs",
        31 => "mostly-iq1_m",
        32 => "mostly-bf16",
        36 => "mostly-tq1_0",
        37 => "mostly-tq2_0",
        38 => "mostly-mxfp4_moe",
        39 => "mostly-nvfp4",
        40 => "mostly-q1_0",
        41 => "mostly-q2_0",
        other => return format!("unknown-file-type-{other}"),
    }
    .to_string()
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use ramforge_core::{GgmlType, MetadataValue, TensorDescriptor};

    use super::*;

    fn tensor(name: &str, length: Option<u64>) -> TensorDescriptor {
        TensorDescriptor {
            name: name.to_string(),
            dimensions: vec![16, 16],
            ggml_type: GgmlType::F16,
            offset: 0,
            file_offset: 0,
            byte_length: length,
            num_elements: 256,
        }
    }

    fn model(
        tensors: Vec<TensorDescriptor>,
        metadata: BTreeMap<String, MetadataValue>,
    ) -> GgufModel {
        GgufModel {
            path: std::path::PathBuf::from("/models/test.gguf"),
            file_size: 4096,
            version: 3,
            metadata,
            tensors,
            alignment: 32,
            data_start_offset: 0,
        }
    }

    fn metadata() -> BTreeMap<String, MetadataValue> {
        let mut values = BTreeMap::new();
        values.insert(
            "general.architecture".to_string(),
            MetadataValue::String("llama".to_string()),
        );
        values.insert("llama.block_count".to_string(), MetadataValue::UInt64(2));
        values.insert(
            "llama.attention.head_count".to_string(),
            MetadataValue::UInt64(4),
        );
        values.insert(
            "llama.attention.head_count_kv".to_string(),
            MetadataValue::UInt64(2),
        );
        values.insert(
            "llama.embedding_length".to_string(),
            MetadataValue::UInt64(128),
        );
        values.insert("general.file_type".to_string(), MetadataValue::UInt32(12));
        values
    }

    #[test]
    fn kv_cache_type_recomputes_exact_block_accounting() {
        let model = model(
            vec![tensor("a", Some(1000)), tensor("b", Some(24))],
            metadata(),
        );
        let mut requirements = model_requirements(
            &model,
            ModelRequirementConfig {
                context_tokens: 512,
                batch_tokens: 1,
                kv_bytes_per_element: 2,
            },
        );
        requirements
            .apply_kv_cache_type(KvCacheType::Q8_0)
            .expect("q8 accounting");
        // 2 layers * 2 K/V * 2 kv heads * 1 block per 32-wide head * 34 B * 512 tokens
        assert_eq!(requirements.kv_cache_bytes.bytes, Some(139_264));
        assert!(requirements
            .assumptions
            .iter()
            .any(|value| value.contains("q8_0 K / q8_0 V block accounting")));

        requirements
            .apply_kv_cache_type(KvCacheType::Q4_0)
            .expect("q4 accounting");
        // 2 layers * 2 K/V * 2 kv heads * 1 block * 18 B * 512 tokens
        assert_eq!(requirements.kv_cache_bytes.bytes, Some(73_728));
        assert!(!requirements
            .assumptions
            .iter()
            .any(|value| value.contains("q8_0 K / q8_0 V block accounting")));
    }

    #[test]
    fn exact_and_estimated_requirements_stay_distinct() {
        let model = model(
            vec![tensor("a", Some(1000)), tensor("b", Some(24))],
            metadata(),
        );
        let requirements = model_requirements(
            &model,
            ModelRequirementConfig {
                context_tokens: 512,
                batch_tokens: 1,
                kv_bytes_per_element: 2,
            },
        );
        requirements.validate().expect("requirements");
        assert_eq!(
            requirements.file_bytes.certainty,
            RequirementCertainty::Exact
        );
        assert_eq!(requirements.tensor_payload_bytes.bytes, Some(1024));
        assert_eq!(
            requirements.tensor_payload_bytes.certainty,
            RequirementCertainty::Exact
        );
        assert_eq!(
            requirements.kv_cache_bytes.certainty,
            RequirementCertainty::Estimated
        );
        // 2 layers * 2 (K/V) * 2 kv heads * 32 head_dim * 512 tokens * 2 bytes
        assert_eq!(requirements.kv_cache_bytes.bytes, Some(262_144));
        assert_eq!(
            requirements.resident_weights_plus_kv_bytes.certainty,
            RequirementCertainty::Estimated
        );
    }

    #[test]
    fn missing_metadata_is_unknown_not_zero() {
        let model = model(vec![tensor("a", None)], BTreeMap::new());
        let requirements = model_requirements(&model, ModelRequirementConfig::default());
        requirements.validate().expect("requirements");
        assert_eq!(requirements.tensor_payload_bytes.bytes, None);
        assert_eq!(
            requirements.tensor_payload_bytes.certainty,
            RequirementCertainty::Unknown
        );
        assert_eq!(requirements.kv_cache_bytes.bytes, None);
        assert!(!requirements.unknown_requirements.is_empty());
        assert_eq!(requirements.resident_weights_plus_kv_bytes.bytes, None);
    }

    #[test]
    fn overflow_is_reported_as_unknown() {
        let left = RequirementBytes::exact(u64::MAX, "test");
        let right = RequirementBytes::exact(1, "test");
        let sum = left.checked_add(&right);
        assert_eq!(sum.bytes, None);
        assert_eq!(sum.certainty, RequirementCertainty::Unknown);
    }

    #[test]
    fn requirement_serialization_is_deterministic() {
        let model = model(vec![tensor("a", Some(100))], metadata());
        let requirements = model_requirements(&model, ModelRequirementConfig::default());
        let first = serde_json::to_string(&requirements).unwrap();
        let second = serde_json::to_string(&requirements).unwrap();
        assert_eq!(first, second);
        let decoded: ModelRequirements = serde_json::from_str(&first).unwrap();
        assert_eq!(decoded, requirements);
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
    fn explicit_kv_dimensions_and_native_padding_match_kv_inspect() {
        let mut metadata = metadata();
        metadata.insert(
            "llama.attention.key_length".to_string(),
            MetadataValue::UInt64(64),
        );
        metadata.insert(
            "llama.attention.value_length".to_string(),
            MetadataValue::UInt64(32),
        );
        let model = model(vec![tensor("a", Some(100))], metadata);
        let mut requirements = model_requirements(
            &model,
            ModelRequirementConfig {
                context_tokens: 300,
                batch_tokens: 1,
                kv_bytes_per_element: 2,
            },
        );
        let kv = crate::kv_intel::KvArchitecture::from_gguf(&model, &crate::model_profile(&model))
            .expect("KV architecture");
        assert_eq!(kv.head_dim_k, 64);
        assert_eq!(kv.head_dim_v, 32);
        let expected = kv
            .estimate(KvCacheType::F16, KvCacheType::F16, 300, 1)
            .unwrap()
            .total_bytes;
        // 300 tokens pad to 512 native cells; 2 layers * 2 heads * (64 + 32)
        // head dimensions * 512 cells * 2 bytes = 393216.
        assert_eq!(expected, 393_216);
        assert_eq!(requirements.kv_cache_bytes.bytes, Some(expected));

        requirements
            .apply_kv_cache_types(KvCacheType::Q8_0, KvCacheType::Q8_0)
            .unwrap();
        let q8 = kv
            .estimate(KvCacheType::Q8_0, KvCacheType::Q8_0, 300, 1)
            .unwrap()
            .total_bytes;
        assert_eq!(requirements.kv_cache_bytes.bytes, Some(q8));
    }

    #[test]
    fn per_layer_positive_kv_array_sums_by_layer_and_matches_kv_inspect() {
        let mut metadata = metadata();
        metadata.remove("llama.attention.head_count_kv");
        metadata.insert(
            "llama.attention.head_count_kv".to_string(),
            u64_array(&[1, 2]),
        );
        metadata.insert(
            "llama.attention.key_length".to_string(),
            MetadataValue::UInt64(64),
        );
        metadata.insert(
            "llama.attention.value_length".to_string(),
            MetadataValue::UInt64(32),
        );
        let model = model(vec![tensor("a", Some(100))], metadata);
        let mut requirements = model_requirements(
            &model,
            ModelRequirementConfig {
                context_tokens: 300,
                batch_tokens: 1,
                kv_bytes_per_element: 2,
            },
        );
        let kv = crate::kv_intel::KvArchitecture::from_gguf(&model, &crate::model_profile(&model))
            .expect("KV architecture");
        assert_eq!(
            kv.attention_kind,
            crate::kv_intel::AttentionKind::Heterogeneous
        );
        assert_eq!(kv.kv_heads, 0);
        assert_eq!(kv.kv_heads_per_layer, Some(vec![1, 2]));
        let expected = kv
            .estimate(KvCacheType::F16, KvCacheType::F16, 300, 1)
            .unwrap()
            .total_bytes;
        // 3 summed layer KV heads * (64 + 32) * 512 cells * 2 bytes = 294912.
        assert_eq!(expected, 294_912);
        assert_eq!(requirements.kv_cache_bytes.bytes, Some(expected));
        requirements
            .apply_kv_cache_types(KvCacheType::Q4_0, KvCacheType::Q4_0)
            .unwrap();
        let q4 = kv
            .estimate(KvCacheType::Q4_0, KvCacheType::Q4_0, 300, 1)
            .unwrap()
            .total_bytes;
        assert_eq!(requirements.kv_cache_bytes.bytes, Some(q4));
    }

    #[test]
    fn zero_per_layer_kv_and_non_kv_state_remain_explicitly_unknown() {
        let mut metadata = metadata();
        metadata.remove("llama.attention.head_count_kv");
        metadata.insert(
            "llama.attention.head_count_kv".to_string(),
            u64_array(&[1, 0]),
        );
        metadata.insert(
            "llama.attention.key_length".to_string(),
            MetadataValue::UInt64(16),
        );
        metadata.insert(
            "llama.attention.value_length".to_string(),
            MetadataValue::UInt64(16),
        );
        metadata.insert("llama.ssm.state_size".to_string(), MetadataValue::UInt64(8));
        metadata.insert(
            "llama.attention.indexer.top_k".to_string(),
            MetadataValue::UInt64(4),
        );
        let model = model(vec![tensor("a", Some(100))], metadata);
        let mut requirements = model_requirements(
            &model,
            ModelRequirementConfig {
                context_tokens: 256,
                batch_tokens: 1,
                kv_bytes_per_element: 2,
            },
        );
        assert_eq!(requirements.kv_cache_bytes.bytes, None);
        assert_eq!(
            requirements.kv_cache_bytes.certainty,
            RequirementCertainty::Unknown
        );
        assert!(requirements
            .unknown_requirements
            .iter()
            .any(|note| note.contains("zero entries")));
        assert!(requirements
            .unknown_requirements
            .iter()
            .any(|note| note.contains("non-KV state")));
        requirements.validate().unwrap();

        requirements
            .apply_kv_cache_types(KvCacheType::Q8_0, KvCacheType::Q8_0)
            .unwrap();
        assert_eq!(requirements.kv_cache_bytes.bytes, None);
        assert!(requirements
            .unknown_requirements
            .iter()
            .any(|note| note.contains("non-KV state")));
    }

    fn nemochonk_target_metadata() -> BTreeMap<String, MetadataValue> {
        let mut values = BTreeMap::new();
        values.insert(
            "general.architecture".to_string(),
            MetadataValue::String("nemochonk".to_string()),
        );
        values.insert(
            "nemochonk.block_count".to_string(),
            MetadataValue::UInt64(40),
        );
        values.insert(
            "nemochonk.context_length".to_string(),
            MetadataValue::UInt64(1_048_576),
        );
        values.insert(
            "nemochonk.embedding_length".to_string(),
            MetadataValue::UInt64(3072),
        );
        values.insert(
            "nemochonk.attention.head_count".to_string(),
            MetadataValue::UInt64(16),
        );
        let mut head_count_kv = vec![0u64; 40];
        for layer in [3usize, 7, 12, 17, 22, 27, 32, 36] {
            head_count_kv[layer] = 1;
        }
        values.insert(
            "nemochonk.attention.head_count_kv".to_string(),
            u64_array(&head_count_kv),
        );
        values.insert(
            "nemochonk.attention.key_length".to_string(),
            MetadataValue::UInt64(256),
        );
        values.insert(
            "nemochonk.attention.value_length".to_string(),
            MetadataValue::UInt64(256),
        );
        values.insert(
            "nemochonk.ssm.conv_kernel".to_string(),
            MetadataValue::UInt64(4),
        );
        values.insert(
            "nemochonk.ssm.group_count".to_string(),
            MetadataValue::UInt64(24),
        );
        values.insert(
            "nemochonk.ssm.inner_size".to_string(),
            MetadataValue::UInt64(1536),
        );
        values.insert(
            "nemochonk.ssm.state_size".to_string(),
            MetadataValue::UInt64(128),
        );
        values.insert(
            "nemochonk.ssm.time_step_rank".to_string(),
            MetadataValue::UInt64(24),
        );
        values.insert(
            "nemochonk.attention.indexer.head_count".to_string(),
            MetadataValue::UInt64(4),
        );
        values.insert(
            "nemochonk.attention.indexer.key_length".to_string(),
            MetadataValue::UInt64(128),
        );
        values.insert(
            "nemochonk.attention.indexer.top_k".to_string(),
            MetadataValue::UInt64(2048),
        );
        values
    }

    #[test]
    fn nemochonk_hybrid_state_requirements_are_accounted_from_metadata() {
        let model = model(vec![tensor("a", Some(100))], nemochonk_target_metadata());
        let mut requirements = model_requirements(
            &model,
            ModelRequirementConfig {
                context_tokens: 64,
                batch_tokens: 1,
                kv_bytes_per_element: 2,
            },
        );
        requirements.validate().unwrap();
        assert!(requirements.unknown_requirements.is_empty());
        assert_eq!(requirements.kv_cache_bytes.bytes, Some(59_441_152));
        assert_eq!(
            requirements.kv_cache_bytes.certainty,
            RequirementCertainty::Estimated
        );
        let breakdown = requirements
            .state_breakdown
            .as_ref()
            .expect("hybrid breakdown");
        assert_eq!(breakdown.attention_kv_bytes, 2_097_152);
        assert_eq!(breakdown.indexer_cache_bytes, 524_288);
        assert_eq!(breakdown.recurrent_state_bytes, 56_819_712);
        assert_eq!(breakdown.total_state_bytes, 59_441_152);
        assert_eq!(
            requirements.resident_weights_plus_kv_bytes.bytes,
            Some(59_441_252)
        );
        assert!(requirements
            .assumptions
            .iter()
            .any(|note| note.contains("Hybrid state estimate")));

        requirements
            .apply_kv_cache_types(KvCacheType::Q8_0, KvCacheType::Q8_0)
            .unwrap();
        requirements.validate().unwrap();
        assert_eq!(requirements.kv_cache_bytes.bytes, Some(60_964_864));
        assert_eq!(
            requirements
                .state_breakdown
                .as_ref()
                .map(|value| value.total_state_bytes),
            Some(60_964_864)
        );
        assert!(requirements.unknown_requirements.is_empty());

        requirements
            .apply_kv_cache_types(KvCacheType::F16, KvCacheType::F16)
            .unwrap();
        assert_eq!(requirements.kv_cache_bytes.bytes, Some(59_441_152));

        let legacy = model_requirements(
            &model,
            ModelRequirementConfig {
                context_tokens: 64,
                batch_tokens: 1,
                kv_bytes_per_element: 4,
            },
        );
        assert_eq!(legacy.kv_cache_bytes.bytes, None);
        assert!(legacy.state_breakdown.is_none());
        assert!(legacy
            .unknown_requirements
            .iter()
            .any(|note| note.contains("typed K/V cache types are required")));
    }
}
