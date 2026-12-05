//! Empirical performance and resource envelopes.
//!
//! An envelope summarises what was observed for one compatible configuration.
//! It is deliberately multidimensional: throughput, latency, memory and
//! storage are separate metrics, and a small sample never claims high
//! reliability. Envelopes are descriptive evidence; predictions are produced
//! by [`super::predict`].

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::profiling::{PerformanceProfileStore, PerformanceRecord};

pub const ENVELOPE_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EnvelopeMetric {
    GenerationTokensPerSecond,
    DecodeTokensPerSecond,
    PromptTokensPerSecond,
    TimeToFirstTokenNs,
    PeakRamBytes,
    PeakVramBytes,
    StorageReadBytesPerSecond,
}

impl EnvelopeMetric {
    pub fn unit(self) -> &'static str {
        match self {
            Self::GenerationTokensPerSecond => "tokens/s",
            Self::DecodeTokensPerSecond => "tokens/s",
            Self::PromptTokensPerSecond => "tokens/s",
            Self::TimeToFirstTokenNs => "ns",
            Self::PeakRamBytes => "bytes",
            Self::PeakVramBytes => "bytes",
            Self::StorageReadBytesPerSecond => "bytes/s",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::GenerationTokensPerSecond => "generation.throughput",
            Self::DecodeTokensPerSecond => "decode.throughput",
            Self::PromptTokensPerSecond => "prefill.throughput",
            Self::TimeToFirstTokenNs => "time-to-first-token",
            Self::PeakRamBytes => "peak.ram",
            Self::PeakVramBytes => "peak.vram",
            Self::StorageReadBytesPerSecond => "storage.read",
        }
    }

    /// True when a larger value is better.
    pub fn higher_is_better(self) -> bool {
        !matches!(
            self,
            Self::TimeToFirstTokenNs | Self::PeakRamBytes | Self::PeakVramBytes
        )
    }

    pub fn value(self, record: &PerformanceRecord) -> Option<f64> {
        let value = match self {
            Self::GenerationTokensPerSecond => Some(record.generation_tokens_per_second),
            Self::DecodeTokensPerSecond => record.decode_tokens_per_second,
            Self::PromptTokensPerSecond => record.prompt_tokens_per_second,
            Self::TimeToFirstTokenNs => record.time_to_first_token_ns.map(|value| value as f64),
            Self::PeakRamBytes => record
                .conditions
                .peak_ram_bytes
                .or(record.pss_bytes)
                .map(|value| value as f64),
            Self::PeakVramBytes => record
                .staged_vram_bytes
                .or(record.conditions.peak_vram_bytes)
                .map(|value| value as f64),
            Self::StorageReadBytesPerSecond => record
                .conditions
                .storage_read_bytes_per_second
                .map(|value| value as f64),
        };
        value.filter(|value| value.is_finite() && *value >= 0.0)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Distribution {
    pub count: u32,
    pub min: f64,
    pub max: f64,
    pub mean: f64,
    pub median: f64,
    pub stddev: f64,
    pub p25: f64,
    pub p75: f64,
    pub p90: f64,
    pub p95: f64,
    /// `(max - min) / median` in basis points. A spread measure, not a
    /// confidence interval.
    pub variability_bps: u32,
}

impl Distribution {
    pub fn from_values(mut values: Vec<f64>) -> Option<Self> {
        values.retain(|value| value.is_finite());
        if values.is_empty() {
            return None;
        }
        values.sort_by(|left, right| left.total_cmp(right));
        let count = values.len() as u32;
        let mean = values.iter().sum::<f64>() / f64::from(count);
        let variance = if count > 1 {
            values
                .iter()
                .map(|value| {
                    let delta = value - mean;
                    delta * delta
                })
                .sum::<f64>()
                / f64::from(count - 1)
        } else {
            0.0
        };
        let median = percentile_sorted(&values, 0.5);
        let spread = values[values.len() - 1] - values[0];
        let variability_bps = if median > 0.0 {
            ((spread / median) * 10_000.0).round().clamp(0.0, 100_000.0) as u32
        } else {
            0
        };
        Some(Self {
            count,
            min: values[0],
            max: values[values.len() - 1],
            mean,
            median,
            stddev: variance.sqrt(),
            p25: percentile_sorted(&values, 0.25),
            p75: percentile_sorted(&values, 0.75),
            p90: percentile_sorted(&values, 0.90),
            p95: percentile_sorted(&values, 0.95),
            variability_bps,
        })
    }
}

pub fn percentile_sorted(sorted: &[f64], fraction: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let position = fraction.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let lower = position.floor() as usize;
    let upper = position.ceil() as usize;
    if lower == upper {
        sorted[lower]
    } else {
        let weight = position - lower as f64;
        sorted[lower] * (1.0 - weight) + sorted[upper] * weight
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MetricEnvelope {
    pub metric: EnvelopeMetric,
    pub unit: String,
    pub distribution: Distribution,
    /// A coarse reliability label derived from sample count and spread.
    /// `high` is never claimed from fewer than five observations.
    pub reliability: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResourceEnvelope {
    pub peak_ram_bytes: Option<Distribution>,
    pub peak_vram_bytes: Option<Distribution>,
    pub storage_read_bytes: Option<Distribution>,
    pub storage_read_bytes_per_second: Option<Distribution>,
    pub kv_bytes_observed: Option<Distribution>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PerformanceEnvelope {
    pub schema_version: u32,
    pub model_fingerprint: Option<String>,
    pub architecture: Option<String>,
    pub quantization: Option<String>,
    pub hardware_fingerprint: String,
    pub backend: String,
    pub device_id: String,
    pub residency: String,
    pub context_bucket: String,
    pub context_min: u32,
    pub context_max: u32,
    pub batch_min: u32,
    pub batch_max: u32,
    pub gpu_layers_min: u32,
    pub gpu_layers_max: u32,
    pub threads_min: u32,
    pub threads_max: u32,
    pub observations: u32,
    pub first_captured_unix_ms: Option<u64>,
    pub last_captured_unix_ms: Option<u64>,
    pub stale: bool,
    pub metrics: BTreeMap<String, MetricEnvelope>,
    pub resource: ResourceEnvelope,
    pub limitations: Vec<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct EnvelopeIndex {
    pub schema_version: u32,
    pub envelopes: Vec<PerformanceEnvelope>,
}

/// Freshness window used when building envelopes. Older records remain in the
/// store but are marked stale.
pub const ENVELOPE_FRESHNESS_MS: u64 = 30 * 24 * 60 * 60 * 1000;

pub fn context_bucket(context: u32) -> String {
    match context {
        0..=512 => "ctx<=512".to_string(),
        513..=2048 => "ctx<=2048".to_string(),
        2049..=8192 => "ctx<=8192".to_string(),
        _ => "ctx>8192".to_string(),
    }
}

fn group_key(record: &PerformanceRecord) -> String {
    format!(
        "{}|{}|{}|{}|{}|{}|{}",
        record.identity.model_fingerprint.as_deref().unwrap_or(""),
        record.identity.hardware_fingerprint,
        record.identity.backend,
        record.identity.device_id,
        record.identity.quantization.as_deref().unwrap_or(""),
        record.identity.workload.residency,
        context_bucket(record.identity.workload.context_tokens),
    )
}

fn reliability(distribution: &Distribution) -> &'static str {
    if distribution.count >= 5 && distribution.variability_bps <= 1_000 {
        "high"
    } else if distribution.count >= 3 && distribution.variability_bps <= 2_500 {
        "medium"
    } else {
        "low"
    }
}

fn envelope_from_records(
    records: &[&PerformanceRecord],
    now_unix_ms: Option<u64>,
) -> PerformanceEnvelope {
    let first = records[0];
    let mut metrics = BTreeMap::new();
    for metric in [
        EnvelopeMetric::GenerationTokensPerSecond,
        EnvelopeMetric::DecodeTokensPerSecond,
        EnvelopeMetric::PromptTokensPerSecond,
        EnvelopeMetric::TimeToFirstTokenNs,
    ] {
        let values: Vec<f64> = records
            .iter()
            .filter_map(|record| metric.value(record))
            .collect();
        if let Some(distribution) = Distribution::from_values(values) {
            metrics.insert(
                metric.label().to_string(),
                MetricEnvelope {
                    metric,
                    unit: metric.unit().to_string(),
                    reliability: reliability(&distribution).to_string(),
                    distribution,
                },
            );
        }
    }

    let collect = |metric: EnvelopeMetric| {
        Distribution::from_values(
            records
                .iter()
                .filter_map(|record| metric.value(record))
                .collect(),
        )
    };
    let storage_read = Distribution::from_values(
        records
            .iter()
            .filter_map(|record| record.storage_read_bytes.map(|value| value as f64))
            .collect(),
    );
    let kv_bytes_observed = Distribution::from_values(
        records
            .iter()
            .filter_map(|record| {
                record
                    .conditions
                    .peak_vram_bytes
                    .or(record.staged_vram_bytes)
                    .map(|value| value as f64)
            })
            .collect(),
    );
    let resource = ResourceEnvelope {
        peak_ram_bytes: collect(EnvelopeMetric::PeakRamBytes),
        peak_vram_bytes: collect(EnvelopeMetric::PeakVramBytes),
        storage_read_bytes: storage_read,
        storage_read_bytes_per_second: collect(EnvelopeMetric::StorageReadBytesPerSecond),
        kv_bytes_observed,
    };

    let context_min = records
        .iter()
        .map(|record| record.identity.workload.context_tokens)
        .min()
        .unwrap_or(0);
    let context_max = records
        .iter()
        .map(|record| record.identity.workload.context_tokens)
        .max()
        .unwrap_or(0);
    let batch_min = records
        .iter()
        .map(|record| record.identity.workload.batch_tokens)
        .min()
        .unwrap_or(0);
    let batch_max = records
        .iter()
        .map(|record| record.identity.workload.batch_tokens)
        .max()
        .unwrap_or(0);
    let gpu_layers_min = records
        .iter()
        .map(|record| record.identity.workload.gpu_layers)
        .min()
        .unwrap_or(0);
    let gpu_layers_max = records
        .iter()
        .map(|record| record.identity.workload.gpu_layers)
        .max()
        .unwrap_or(0);
    let threads_min = records
        .iter()
        .map(|record| record.identity.workload.threads)
        .min()
        .unwrap_or(0);
    let threads_max = records
        .iter()
        .map(|record| record.identity.workload.threads)
        .max()
        .unwrap_or(0);
    let first_captured = records
        .iter()
        .filter_map(|record| record.captured_at_unix_ms)
        .min();
    let last_captured = records
        .iter()
        .filter_map(|record| record.captured_at_unix_ms)
        .max();
    let stale = match (now_unix_ms, last_captured) {
        (Some(now), Some(captured)) => now.saturating_sub(captured) > ENVELOPE_FRESHNESS_MS,
        _ => false,
    };
    let mut limitations = vec![
        "Envelopes describe observations; they are not guarantees.".to_string(),
        "Variability is a range ratio, not a confidence interval.".to_string(),
    ];
    if records.len() < 3 {
        limitations
            .push("fewer than three observations: statistical reliability is low".to_string());
    }
    if stale {
        limitations.push("the newest observation in this envelope is stale".to_string());
    }
    if first.identity.workload.gpu_layers != 0 {
        limitations.push(
            "GPU-layer placement is grouped; per-layer-count differences remain inside this envelope"
                .to_string(),
        );
    }

    PerformanceEnvelope {
        schema_version: ENVELOPE_SCHEMA_VERSION,
        model_fingerprint: first.identity.model_fingerprint.clone(),
        architecture: first.identity.architecture.clone(),
        quantization: first.identity.quantization.clone(),
        hardware_fingerprint: first.identity.hardware_fingerprint.clone(),
        backend: first.identity.backend.clone(),
        device_id: first.identity.device_id.clone(),
        residency: first.identity.workload.residency.clone(),
        context_bucket: context_bucket(first.identity.workload.context_tokens),
        context_min,
        context_max,
        batch_min,
        batch_max,
        gpu_layers_min,
        gpu_layers_max,
        threads_min,
        threads_max,
        observations: records.len() as u32,
        first_captured_unix_ms: first_captured,
        last_captured_unix_ms: last_captured,
        stale,
        metrics,
        resource,
        limitations,
    }
}

/// Group stored records into envelopes. Records with the same model, hardware,
/// backend, device, quantization, residency and context bucket are compared;
/// records from incompatible configurations are never merged.
pub fn build_envelopes(store: &PerformanceProfileStore, now_unix_ms: Option<u64>) -> EnvelopeIndex {
    let mut grouped: BTreeMap<String, Vec<&PerformanceRecord>> = BTreeMap::new();
    for record in &store.records {
        grouped.entry(group_key(record)).or_default().push(record);
    }
    let mut envelopes = Vec::new();
    for records in grouped.values() {
        envelopes.push(envelope_from_records(records, now_unix_ms));
    }
    envelopes.sort_by(|left, right| {
        left.hardware_fingerprint
            .cmp(&right.hardware_fingerprint)
            .then_with(|| left.model_fingerprint.cmp(&right.model_fingerprint))
            .then_with(|| left.context_bucket.cmp(&right.context_bucket))
            .then_with(|| left.backend.cmp(&right.backend))
    });
    EnvelopeIndex {
        schema_version: ENVELOPE_SCHEMA_VERSION,
        envelopes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profiling::{
        MeasurementConditions, MeasurementProvenance, PerformanceIdentity, WorkloadProfile,
        PROFILING_SCHEMA_VERSION,
    };

    fn record(context: u32, batch: u32, tps: f64, ram: u64, captured: u64) -> PerformanceRecord {
        PerformanceRecord {
            identity: PerformanceIdentity {
                model_fingerprint: Some("m".to_string()),
                architecture: Some("qwen2".to_string()),
                quantization: Some("Q4_0".to_string()),
                hardware_fingerprint: "hw".to_string(),
                backend: "cpu".to_string(),
                device_id: "cpu".to_string(),
                workload: WorkloadProfile {
                    context_tokens: context,
                    batch_tokens: batch,
                    ubatch_tokens: batch,
                    sequence_max: 1,
                    threads: 4,
                    gpu_layers: 0,
                    kv_type_k: "f16".to_string(),
                    kv_type_v: "f16".to_string(),
                    load_mode: "mmap".to_string(),
                    no_repack: false,
                    backend: "cpu".to_string(),
                    device_id: "cpu".to_string(),
                    residency: "off".to_string(),
                    draft_model_fingerprint: None,
                    draft_tokens: None,
                    max_tokens: Some(8),
                    ram_budget_bytes: None,
                },
                context_key: String::new(),
                multi_device_ids: Vec::new(),
                runtime_schema: PROFILING_SCHEMA_VERSION,
            },
            captured_at_unix_ms: Some(captured),
            generation_tokens_per_second: tps,
            decode_tokens_per_second: Some(tps * 1.1),
            prompt_tokens_per_second: Some(100.0),
            time_to_first_token_ns: Some(1_000_000),
            total_generation_ns: 1_000_000,
            emitted_tokens: 8,
            target_forwards: None,
            accepted_tokens: None,
            draft_tokens_generated: None,
            acceptance_rate_bps: None,
            storage_read_bytes: Some(1_024),
            pss_bytes: Some(ram),
            target_forward_ns: None,
            draft_forward_ns: None,
            cpu_busy_bps: Some(5_000),
            staged_vram_bytes: None,
            condition: "warm".to_string(),
            limitations: Vec::new(),
            provenance: MeasurementProvenance::Measured,
            conditions: MeasurementConditions {
                peak_ram_bytes: Some(ram),
                ..MeasurementConditions::default()
            },
            quality: None,
        }
    }

    #[test]
    fn distribution_reports_ordered_percentiles() {
        let distribution = Distribution::from_values(vec![1.0, 2.0, 3.0, 4.0, 10.0]).unwrap();
        assert_eq!(distribution.count, 5);
        assert_eq!(distribution.min, 1.0);
        assert_eq!(distribution.max, 10.0);
        assert!(distribution.p25 <= distribution.median);
        assert!(distribution.median <= distribution.p75);
        assert!(distribution.p75 <= distribution.p95);
    }

    #[test]
    fn context_buckets_separate_envelopes() {
        let mut store = PerformanceProfileStore::default();
        store.insert(record(256, 64, 10.0, 1_000, 1_000));
        store.insert(record(256, 65, 12.0, 1_100, 1_100));
        store.insert(record(4096, 64, 4.0, 3_000, 1_200));
        let index = build_envelopes(&store, Some(2_000));
        assert_eq!(index.envelopes.len(), 2);
        let small = index
            .envelopes
            .iter()
            .find(|envelope| envelope.context_bucket == "ctx<=512")
            .unwrap();
        assert_eq!(small.observations, 2);
        assert_eq!(
            small.metrics["generation.throughput"].distribution.median,
            11.0
        );
        let large = index
            .envelopes
            .iter()
            .find(|envelope| envelope.context_bucket == "ctx<=8192")
            .unwrap();
        assert_eq!(large.observations, 1);
        assert_eq!(large.metrics["generation.throughput"].reliability, "low");
    }

    #[test]
    fn stale_envelope_is_flagged() {
        let mut store = PerformanceProfileStore::default();
        store.insert(record(256, 64, 10.0, 1_000, 1_000));
        let index = build_envelopes(&store, Some(1_000 + ENVELOPE_FRESHNESS_MS + 1));
        assert!(index.envelopes[0].stale);
    }
}
