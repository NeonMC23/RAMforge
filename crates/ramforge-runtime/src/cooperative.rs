//! Evidence for CPU/GPU cooperative execution.
//!
//! This module does not create parallelism. It records whether CPU and GPU
//! activity were observed in the same sampling interval, alongside storage
//! reads and GPU idle time, so a claim about "cooperative execution" can be
//! tested instead of inferred from a layer split.
//!
//! Concurrent sampled activity is **not** proof of useful overlap: a GPU can be
//! busy with an unrelated compositor while the CPU computes, and a CPU can be
//! busy faulting pages while the GPU waits. The verdict is therefore separated
//! from `overlap_proven`, which stays false unless a future native hook can
//! measure transfer and compute intervals directly.

use serde::{Deserialize, Serialize};

use crate::telemetry::TelemetrySummary;

pub const COOPERATIVE_EVIDENCE_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActivityVerdict {
    CpuOnly,
    GpuOnly,
    ConcurrentCpuGpu,
    Neither,
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CooperativeEvidence {
    pub schema_version: u32,
    pub verdict: ActivityVerdict,
    pub cpu_busy_mean_bps: Option<u32>,
    pub cpu_busy_max_bps: Option<u32>,
    pub cpu_iowait_max_bps: Option<u32>,
    pub gpu_utilization_mean_bps: Option<u32>,
    pub gpu_utilization_max_bps: Option<u32>,
    pub gpu_idle_sample_count: Option<u32>,
    pub storage_read_bytes: Option<u64>,
    pub storage_read_bytes_per_second_max: Option<u64>,
    /// True only when a native measurement can attribute overlapping transfer
    /// and compute intervals. Never set from coarse counters.
    pub overlap_proven: bool,
    pub notes: Vec<String>,
}

impl CooperativeEvidence {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != COOPERATIVE_EVIDENCE_SCHEMA_VERSION {
            return Err(format!(
                "unsupported cooperative evidence schema {}",
                self.schema_version
            ));
        }
        for value in [
            self.cpu_busy_mean_bps,
            self.cpu_busy_max_bps,
            self.cpu_iowait_max_bps,
            self.gpu_utilization_mean_bps,
            self.gpu_utilization_max_bps,
        ]
        .into_iter()
        .flatten()
        {
            if value > 10_000 {
                return Err(format!("utilization basis points out of range: {value}"));
            }
        }
        Ok(())
    }
}

/// Assess one measured run from its telemetry summary.
///
/// `storage_read_bytes` should be the run's actual storage read counter. The
/// storage rate is taken from the sampler's per-device maximum.
pub fn assess_cooperative(
    telemetry: &TelemetrySummary,
    storage_read_bytes: Option<u64>,
) -> CooperativeEvidence {
    let cpu_busy_mean = telemetry.cpu_busy_mean_bps;
    let cpu_busy_max = telemetry.cpu_busy_max_bps;
    let iowait_max = telemetry.cpu_iowait_max_bps;
    let gpu_mean = telemetry
        .gpus
        .iter()
        .filter_map(|gpu| gpu.utilization_mean_bps)
        .max();
    let gpu_max = telemetry
        .gpus
        .iter()
        .filter_map(|gpu| gpu.utilization_max_bps)
        .max();
    let gpu_idle = telemetry
        .gpus
        .iter()
        .filter_map(|gpu| gpu.utilization_max_bps)
        .min()
        .map(|max| u32::from(max == 0));
    let storage_rate = telemetry
        .storage
        .iter()
        .filter_map(|device| device.read_bytes_per_second_max)
        .max();
    let cpu_active = cpu_busy_mean.is_some_and(|value| value >= 1_000);
    let gpu_active = gpu_mean.is_some_and(|value| value >= 500);
    let verdict = match (cpu_busy_mean, gpu_mean) {
        (None, None) => ActivityVerdict::Unknown,
        (_, None) => {
            if cpu_active {
                ActivityVerdict::CpuOnly
            } else if cpu_busy_mean.is_some() {
                ActivityVerdict::Neither
            } else {
                ActivityVerdict::Unknown
            }
        }
        (Some(_), Some(_)) => match (cpu_active, gpu_active) {
            (true, true) => ActivityVerdict::ConcurrentCpuGpu,
            (true, false) => ActivityVerdict::CpuOnly,
            (false, true) => ActivityVerdict::GpuOnly,
            (false, false) => ActivityVerdict::Neither,
        },
        (None, Some(_)) => {
            if gpu_active {
                ActivityVerdict::GpuOnly
            } else {
                ActivityVerdict::Unknown
            }
        }
    };
    let mut notes = Vec::new();
    match verdict {
        ActivityVerdict::ConcurrentCpuGpu => notes.push(
            "CPU and GPU activity were sampled in the same run; this is concurrency, not proof of useful overlap."
                .to_string(),
        ),
        ActivityVerdict::CpuOnly => notes.push(
            "No GPU activity was sampled; this run cannot demonstrate CPU/GPU overlap.".to_string(),
        ),
        ActivityVerdict::GpuOnly => notes.push(
            "GPU activity was sampled with little CPU activity; the target path may be fully offloaded."
                .to_string(),
        ),
        ActivityVerdict::Neither => {
            notes.push("Neither CPU nor GPU activity exceeded its threshold.".to_string())
        }
        ActivityVerdict::Unknown => {
            notes.push("Activity counters were unavailable for one or both processors.".to_string())
        }
    }
    if iowait_max.is_some_and(|value| value >= 1_000) {
        notes.push(
            "I/O wait reached at least 10% of an interval; storage latency may serialize work that a pipeline could overlap."
                .to_string(),
        );
    }
    if gpu_mean.is_some() && gpu_mean.unwrap_or(0) < 500 {
        notes.push(
            "GPU utilization stayed below 5%; a claimed GPU path would be idle or blocked on host work."
                .to_string(),
        );
    }
    CooperativeEvidence {
        schema_version: COOPERATIVE_EVIDENCE_SCHEMA_VERSION,
        verdict,
        cpu_busy_mean_bps: cpu_busy_mean,
        cpu_busy_max_bps: cpu_busy_max,
        cpu_iowait_max_bps: iowait_max,
        gpu_utilization_mean_bps: gpu_mean,
        gpu_utilization_max_bps: gpu_max,
        gpu_idle_sample_count: gpu_idle,
        storage_read_bytes,
        storage_read_bytes_per_second_max: storage_rate,
        overlap_proven: false,
        notes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::telemetry::{GpuTelemetrySummary, TelemetrySummary, TELEMETRY_SCHEMA_VERSION};

    fn telemetry(cpu: Option<u32>, gpu: Option<u32>) -> TelemetrySummary {
        TelemetrySummary {
            schema_version: TELEMETRY_SCHEMA_VERSION,
            interval_ms: 50,
            sample_count: 10,
            duration_ms: 500,
            dropped_samples: 0,
            cpu_busy_mean_bps: cpu,
            cpu_busy_max_bps: cpu,
            cpu_iowait_mean_bps: Some(100),
            cpu_iowait_max_bps: Some(200),
            per_core_busy_max_bps: Vec::new(),
            memory_available_min_bytes: None,
            memory_pressure_full_max_bps: None,
            swap_used_max_bytes: None,
            process_rss_max_bytes: None,
            gpus: gpu
                .map(|value| {
                    vec![GpuTelemetrySummary {
                        index: 0,
                        name: "gpu".to_string(),
                        utilization_mean_bps: Some(value),
                        utilization_max_bps: Some(value),
                        memory_used_max_bytes: None,
                        memory_free_min_bytes: None,
                        temperature_max_celsius: None,
                        power_mean_milliwatts: None,
                        power_max_milliwatts: None,
                    }]
                })
                .unwrap_or_default(),
            storage: Vec::new(),
            notes: Vec::new(),
        }
    }

    #[test]
    fn concurrent_activity_is_reported_but_not_proven_overlap() {
        let evidence = assess_cooperative(&telemetry(Some(6_000), Some(4_000)), Some(1 << 20));
        assert_eq!(evidence.verdict, ActivityVerdict::ConcurrentCpuGpu);
        assert!(!evidence.overlap_proven);
        evidence.validate().expect("valid evidence");
    }

    #[test]
    fn cpu_only_run_does_not_claim_gpu_cooperation() {
        let evidence = assess_cooperative(&telemetry(Some(6_000), Some(0)), None);
        assert_eq!(evidence.verdict, ActivityVerdict::CpuOnly);
        assert!(!evidence.overlap_proven);
    }

    #[test]
    fn missing_counters_remain_unknown() {
        let evidence = assess_cooperative(&telemetry(None, None), None);
        assert_eq!(evidence.verdict, ActivityVerdict::Unknown);
        assert!(evidence.cpu_busy_mean_bps.is_none());
    }
}
