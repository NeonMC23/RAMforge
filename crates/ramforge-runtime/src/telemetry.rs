//! Low-overhead system telemetry for inference runs.
//!
//! The planner consumes *stable* hardware facts; this module measures the
//! *dynamic* side: CPU utilization and iowait, memory and swap pressure,
//! NVIDIA utilization/power/clocks, and per-device storage reads. Missing
//! interfaces stay `None` with a source-specific note instead of becoming zero.
//!
//! Sampling is explicit: [`TelemetrySampler`] runs a background thread at a
//! bounded interval, keeps a bounded number of snapshots, and returns a summary
//! when stopped. `nvidia-smi` is the only subprocess and is throttled to at
//! most once per second. CPU and storage counters come from `/proc` deltas.
//!
//! This module does not change execution. It records what happened so the
//! planner, benchmark identity, and diagnostics can use evidence rather than
//! guesses.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::machine_profile::gpu::{query_gpu_telemetry, GpuTelemetrySample};

pub const TELEMETRY_SCHEMA_VERSION: u32 = 1;

/// Maximum snapshots retained for one run. At the default 500 ms this is
/// roughly 28 minutes; older snapshots are dropped and counted.
pub const MAX_TELEMETRY_SAMPLES: usize = 4096;

/// Basis-point utilization split for one interval.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CpuUtilization {
    pub busy_bps: u32,
    pub user_bps: u32,
    pub system_bps: u32,
    pub iowait_bps: u32,
    pub idle_bps: u32,
    pub interval_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CpuSample {
    pub aggregate: Option<CpuUtilization>,
    pub per_core: Vec<CpuUtilization>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemorySample {
    pub total_bytes: Option<u64>,
    pub available_bytes: Option<u64>,
    pub used_bytes: Option<u64>,
    pub swap_total_bytes: Option<u64>,
    pub swap_free_bytes: Option<u64>,
    /// `/proc/pressure/memory` `some avg10`, in basis points of time stalled.
    pub pressure_some_avg10_bps: Option<u32>,
    pub pressure_full_avg10_bps: Option<u32>,
    pub process_rss_bytes: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuSample {
    pub index: u32,
    pub name: String,
    pub utilization_bps: Option<u32>,
    pub memory_utilization_bps: Option<u32>,
    pub total_bytes: Option<u64>,
    pub free_bytes: Option<u64>,
    pub used_bytes: Option<u64>,
    pub temperature_celsius: Option<i32>,
    pub power_milliwatts: Option<u64>,
    pub graphics_clock_mhz: Option<u32>,
    pub memory_clock_mhz: Option<u32>,
    /// Age of the underlying `nvidia-smi` query when the sampler reuses a
    /// throttled reading.
    pub sampled_age_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StorageSample {
    pub device: String,
    pub read_bytes: u64,
    pub read_ops: u64,
    pub read_ms: u64,
    pub read_bytes_per_second: Option<u64>,
    pub read_latency_us: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TelemetrySnapshot {
    pub schema_version: u32,
    pub sequence: u64,
    pub sampled_at_unix_ms: u64,
    pub interval_ms: u64,
    pub cpu: CpuSample,
    pub memory: MemorySample,
    pub gpus: Vec<GpuSample>,
    pub storage: Vec<StorageSample>,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuTelemetrySummary {
    pub index: u32,
    pub name: String,
    pub utilization_mean_bps: Option<u32>,
    pub utilization_max_bps: Option<u32>,
    pub memory_used_max_bytes: Option<u64>,
    pub memory_free_min_bytes: Option<u64>,
    pub temperature_max_celsius: Option<i32>,
    pub power_mean_milliwatts: Option<u64>,
    pub power_max_milliwatts: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StorageTelemetrySummary {
    pub device: String,
    pub read_bytes: u64,
    pub read_ops: u64,
    pub read_bytes_per_second_mean: Option<u64>,
    pub read_bytes_per_second_max: Option<u64>,
    pub read_latency_mean_us: Option<u64>,
    pub read_latency_max_us: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TelemetrySummary {
    pub schema_version: u32,
    pub interval_ms: u64,
    pub sample_count: usize,
    pub duration_ms: u64,
    pub dropped_samples: usize,
    pub cpu_busy_mean_bps: Option<u32>,
    pub cpu_busy_max_bps: Option<u32>,
    pub cpu_iowait_mean_bps: Option<u32>,
    pub cpu_iowait_max_bps: Option<u32>,
    pub per_core_busy_max_bps: Vec<u32>,
    pub memory_available_min_bytes: Option<u64>,
    pub memory_pressure_full_max_bps: Option<u32>,
    pub swap_used_max_bytes: Option<u64>,
    pub process_rss_max_bytes: Option<u64>,
    pub gpus: Vec<GpuTelemetrySummary>,
    pub storage: Vec<StorageTelemetrySummary>,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TelemetrySeries {
    pub summary: TelemetrySummary,
    pub snapshots: Vec<TelemetrySnapshot>,
}

impl TelemetrySeries {
    pub fn to_json(&self) -> Result<serde_json::Value, String> {
        serde_json::to_value(self).map_err(|error| error.to_string())
    }
}

impl TelemetrySummary {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != TELEMETRY_SCHEMA_VERSION {
            return Err(format!(
                "unsupported telemetry schema {}",
                self.schema_version
            ));
        }
        for value in [
            self.cpu_busy_mean_bps,
            self.cpu_busy_max_bps,
            self.cpu_iowait_mean_bps,
            self.cpu_iowait_max_bps,
        ]
        .into_iter()
        .flatten()
        {
            if value > 10_000 {
                return Err(format!("CPU basis points out of range: {value}"));
            }
        }
        Ok(())
    }
}

/// Start a background sampler. The returned handle stops sampling explicitly;
/// dropping it stops the thread as well.
pub struct TelemetrySampler {
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<TelemetrySeries>>,
    interval: Duration,
}

impl TelemetrySampler {
    pub fn start(interval: Duration) -> Self {
        let interval = interval.max(Duration::from_millis(50));
        let stop = Arc::new(AtomicBool::new(false));
        let stop_thread = Arc::clone(&stop);
        let handle = std::thread::Builder::new()
            .name("ramforge-telemetry".to_string())
            .spawn(move || run_sampler(stop_thread, interval))
            .ok();
        Self {
            stop,
            handle,
            interval,
        }
    }

    pub fn interval(&self) -> Duration {
        self.interval
    }

    /// Stop sampling and return the collected series. Safe to call once;
    /// subsequent calls return an empty series.
    pub fn stop(mut self) -> TelemetrySeries {
        self.stop.store(true, Ordering::Relaxed);
        match self.handle.take() {
            Some(handle) => handle
                .join()
                .unwrap_or_else(|_| empty_series(self.interval)),
            None => empty_series(self.interval),
        }
    }
}

impl Drop for TelemetrySampler {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn empty_series(interval: Duration) -> TelemetrySeries {
    TelemetrySeries {
        summary: TelemetrySummary {
            schema_version: TELEMETRY_SCHEMA_VERSION,
            interval_ms: interval.as_millis() as u64,
            sample_count: 0,
            duration_ms: 0,
            dropped_samples: 0,
            cpu_busy_mean_bps: None,
            cpu_busy_max_bps: None,
            cpu_iowait_mean_bps: None,
            cpu_iowait_max_bps: None,
            per_core_busy_max_bps: Vec::new(),
            memory_available_min_bytes: None,
            memory_pressure_full_max_bps: None,
            swap_used_max_bytes: None,
            process_rss_max_bytes: None,
            gpus: Vec::new(),
            storage: Vec::new(),
            notes: vec!["telemetry sampler did not run".to_string()],
        },
        snapshots: Vec::new(),
    }
}

fn run_sampler(stop: Arc<AtomicBool>, interval: Duration) -> TelemetrySeries {
    let mut previous = RawCounters::capture();
    let mut snapshots = Vec::new();
    let mut dropped = 0usize;
    let started = Instant::now();
    let mut last_gpu: Option<(Instant, Vec<GpuTelemetrySample>)> = None;
    while !stop.load(Ordering::Relaxed) {
        // Sleep in short slices so an explicit stop is observed promptly.
        let slice = interval.min(Duration::from_millis(100));
        let until = Instant::now() + interval;
        while Instant::now() < until {
            if stop.load(Ordering::Relaxed) {
                break;
            }
            std::thread::sleep(slice.min(until.saturating_duration_since(Instant::now())));
        }
        if stop.load(Ordering::Relaxed) {
            break;
        }
        let now = Instant::now();
        let current = RawCounters::capture();
        let gpu_age = last_gpu.as_ref().map(|(at, _)| now.duration_since(*at));
        let gpus = match gpu_age {
            Some(age) if age < Duration::from_millis(900) => last_gpu
                .as_ref()
                .map(|(_, rows)| rows.clone())
                .unwrap_or_default(),
            _ => {
                let rows = query_gpu_telemetry();
                last_gpu = Some((now, rows.clone()));
                rows
            }
        };
        let age_ms = last_gpu
            .as_ref()
            .map(|(at, _)| now.duration_since(*at).as_millis() as u64)
            .unwrap_or(0);
        let snapshot = build_snapshot(
            snapshots.len() as u64 + 1,
            &previous,
            &current,
            interval,
            &gpus,
            age_ms,
        );
        previous = current;
        if snapshots.len() >= MAX_TELEMETRY_SAMPLES {
            snapshots.remove(0);
            dropped += 1;
        }
        snapshots.push(snapshot);
    }
    let duration_ms = started.elapsed().as_millis() as u64;
    let summary = summarize(&snapshots, interval, duration_ms, dropped);
    TelemetrySeries { summary, snapshots }
}

/// One snapshot outside of a sampler, for CLI diagnostics. Returns the
/// snapshot plus a note when no delta is available yet.
pub fn capture_snapshot() -> TelemetrySnapshot {
    let current = RawCounters::capture();
    let gpus = query_gpu_telemetry();
    build_snapshot(1, &current, &current, Duration::from_millis(0), &gpus, 0)
}

struct RawCounters {
    cpu: Vec<RawCpu>,
    memory: MemorySample,
    storage: BTreeMap<String, RawStorage>,
}

#[derive(Clone, Copy)]
struct RawCpu {
    user: u64,
    system: u64,
    idle: u64,
    iowait: u64,
    total: u64,
}

#[derive(Clone, Copy)]
struct RawStorage {
    sectors: u64,
    reads: u64,
    read_ms: u64,
}

impl RawCounters {
    fn capture() -> Self {
        Self {
            cpu: read_cpu(),
            memory: read_memory(),
            storage: read_storage(),
        }
    }
}

fn build_snapshot(
    sequence: u64,
    previous: &RawCounters,
    current: &RawCounters,
    interval: Duration,
    gpus: &[GpuTelemetrySample],
    gpu_age_ms: u64,
) -> TelemetrySnapshot {
    let interval_ms = interval.as_millis() as u64;
    let aggregate = current
        .cpu
        .first()
        .zip(previous.cpu.first())
        .and_then(|(now, before)| cpu_delta(now, before, interval_ms));
    let per_core = current
        .cpu
        .iter()
        .skip(1)
        .zip(previous.cpu.iter().skip(1))
        .filter_map(|(now, before)| cpu_delta(now, before, interval_ms))
        .collect();
    let mut notes = Vec::new();
    if aggregate.is_none() {
        notes.push("CPU utilization needs two samples".to_string());
    }
    if gpus.is_empty() {
        notes.push("no GPU telemetry source (nvidia-smi unavailable or no GPU)".to_string());
    }
    if gpu_age_ms > 100 {
        notes.push(format!(
            "GPU telemetry is {gpu_age_ms} ms old due to throttling"
        ));
    }
    let storage = current
        .storage
        .iter()
        .map(|(device, now)| {
            let before = previous.storage.get(device).copied().unwrap_or(RawStorage {
                sectors: now.sectors,
                reads: now.reads,
                read_ms: now.read_ms,
            });
            let sectors = now.sectors.saturating_sub(before.sectors);
            let reads = now.reads.saturating_sub(before.reads);
            let read_ms = now.read_ms.saturating_sub(before.read_ms);
            let bytes = sectors.saturating_mul(512);
            let elapsed = interval_ms.max(1);
            StorageSample {
                device: device.clone(),
                read_bytes: now.sectors.saturating_mul(512),
                read_ops: now.reads,
                read_ms: now.read_ms,
                read_bytes_per_second: if interval_ms == 0 {
                    None
                } else {
                    Some(bytes.saturating_mul(1000) / elapsed)
                },
                read_latency_us: if reads == 0 {
                    None
                } else {
                    Some(read_ms.saturating_mul(1000) / reads)
                },
            }
        })
        .collect();
    TelemetrySnapshot {
        schema_version: TELEMETRY_SCHEMA_VERSION,
        sequence,
        sampled_at_unix_ms: unix_millis(),
        interval_ms,
        cpu: CpuSample {
            aggregate,
            per_core,
        },
        memory: current.memory.clone(),
        gpus: gpus
            .iter()
            .map(|gpu| GpuSample {
                index: gpu.index,
                name: gpu.name.clone(),
                utilization_bps: gpu.utilization_percent.map(|value| value * 100),
                memory_utilization_bps: gpu.memory_utilization_percent.map(|value| value * 100),
                total_bytes: gpu.memory_total_bytes,
                free_bytes: gpu.memory_free_bytes,
                used_bytes: gpu
                    .memory_total_bytes
                    .zip(gpu.memory_free_bytes)
                    .map(|(total, free)| total.saturating_sub(free)),
                temperature_celsius: gpu.temperature_celsius,
                power_milliwatts: gpu.power_milliwatts,
                graphics_clock_mhz: gpu.graphics_clock_mhz,
                memory_clock_mhz: gpu.memory_clock_mhz,
                sampled_age_ms: gpu_age_ms,
            })
            .collect(),
        storage,
        notes,
    }
}

fn cpu_delta(now: &RawCpu, before: &RawCpu, interval_ms: u64) -> Option<CpuUtilization> {
    let total = now.total.checked_sub(before.total)?;
    if total == 0 {
        return None;
    }
    let idle = now.idle.saturating_sub(before.idle);
    let iowait = now.iowait.saturating_sub(before.iowait);
    let user = now.user.saturating_sub(before.user);
    let system = now.system.saturating_sub(before.system);
    let busy = total.saturating_sub(idle).saturating_sub(iowait);
    let scale = |value: u64| ((value as u128 * 10_000) / total as u128) as u32;
    Some(CpuUtilization {
        busy_bps: scale(busy),
        user_bps: scale(user),
        system_bps: scale(system),
        iowait_bps: scale(iowait),
        idle_bps: scale(idle),
        interval_ms,
    })
}

fn read_cpu() -> Vec<RawCpu> {
    let Ok(text) = std::fs::read_to_string("/proc/stat") else {
        return Vec::new();
    };
    let mut cpus = Vec::new();
    for line in text.lines() {
        if !line.starts_with("cpu") {
            continue;
        }
        let mut fields = line.split_whitespace();
        let name = fields.next().unwrap_or_default();
        if name != "cpu"
            && !name[3..]
                .chars()
                .all(|character| character.is_ascii_digit())
        {
            continue;
        }
        let values: Vec<u64> = fields
            .take(8)
            .map(|value| value.parse::<u64>().unwrap_or(0))
            .collect();
        if values.len() < 4 {
            continue;
        }
        let user = values[0] + values[1];
        let system = values[2] + values[5] + values[6];
        let idle = values[3];
        let iowait = values.get(4).copied().unwrap_or(0);
        let total = values.iter().sum::<u64>();
        cpus.push(RawCpu {
            user,
            system,
            idle,
            iowait,
            total,
        });
    }
    cpus
}

fn read_memory() -> MemorySample {
    let mut total = None;
    let mut available = None;
    let mut swap_total = None;
    let mut swap_free = None;
    if let Ok(text) = std::fs::read_to_string("/proc/meminfo") {
        for line in text.lines() {
            let mut fields = line.split_whitespace();
            let Some(key) = fields.next() else {
                continue;
            };
            let value = fields
                .next()
                .and_then(|value| value.parse::<u64>().ok())
                .map(|kilobytes| kilobytes.saturating_mul(1024));
            match key {
                "MemTotal:" => total = value,
                "MemAvailable:" => available = value,
                "SwapTotal:" => swap_total = value,
                "SwapFree:" => swap_free = value,
                _ => {}
            }
        }
    }
    let used = total
        .zip(available)
        .map(|(total, available)| total.saturating_sub(available));
    let (some, full) = read_memory_pressure();
    MemorySample {
        total_bytes: total,
        available_bytes: available,
        used_bytes: used,
        swap_total_bytes: swap_total,
        swap_free_bytes: swap_free,
        pressure_some_avg10_bps: some,
        pressure_full_avg10_bps: full,
        process_rss_bytes: read_process_rss(),
    }
}

fn read_memory_pressure() -> (Option<u32>, Option<u32>) {
    let Ok(text) = std::fs::read_to_string("/proc/pressure/memory") else {
        return (None, None);
    };
    let mut some = None;
    let mut full = None;
    for line in text.lines() {
        let mut fields = line.split_whitespace();
        let kind = fields.next().unwrap_or_default();
        let avg10 = fields
            .find_map(|field| field.strip_prefix("avg10="))
            .and_then(|value| value.parse::<f64>().ok())
            .map(|percent| (percent * 100.0).round() as u32);
        match kind {
            "some" => some = avg10,
            "full" => full = avg10,
            _ => {}
        }
    }
    (some, full)
}

fn read_process_rss() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let kilobytes = rest.split_whitespace().next()?.parse::<u64>().ok()?;
            return Some(kilobytes.saturating_mul(1024));
        }
    }
    None
}

fn read_storage() -> BTreeMap<String, RawStorage> {
    let mut devices = BTreeMap::new();
    let Ok(text) = std::fs::read_to_string("/proc/diskstats") else {
        return devices;
    };
    for line in text.lines() {
        let fields: Vec<&str> = line.split_whitespace().collect();
        if fields.len() < 14 {
            continue;
        }
        let name = fields[2];
        if name.starts_with("loop") || name.starts_with("ram") {
            continue;
        }
        let parse = |index: usize| {
            fields
                .get(index)
                .and_then(|value| value.parse::<u64>().ok())
                .unwrap_or(0)
        };
        devices.insert(
            name.to_string(),
            RawStorage {
                reads: parse(3),
                sectors: parse(5),
                read_ms: parse(6),
            },
        );
    }
    devices
}

fn summarize(
    snapshots: &[TelemetrySnapshot],
    interval: Duration,
    duration_ms: u64,
    dropped: usize,
) -> TelemetrySummary {
    let mut notes = Vec::new();
    let cpu_busy: Vec<u32> = snapshots
        .iter()
        .filter_map(|snapshot| snapshot.cpu.aggregate.as_ref().map(|cpu| cpu.busy_bps))
        .collect();
    let cpu_iowait: Vec<u32> = snapshots
        .iter()
        .filter_map(|snapshot| snapshot.cpu.aggregate.as_ref().map(|cpu| cpu.iowait_bps))
        .collect();
    let core_count = snapshots
        .iter()
        .map(|snapshot| snapshot.cpu.per_core.len())
        .max()
        .unwrap_or(0);
    let mut per_core_busy_max_bps = vec![0u32; core_count];
    for snapshot in snapshots {
        for (index, core) in snapshot.cpu.per_core.iter().enumerate() {
            if index < per_core_busy_max_bps.len() {
                per_core_busy_max_bps[index] = per_core_busy_max_bps[index].max(core.busy_bps);
            }
        }
    }
    let memory_available_min_bytes = snapshots
        .iter()
        .filter_map(|snapshot| snapshot.memory.available_bytes)
        .min();
    let memory_pressure_full_max_bps = snapshots
        .iter()
        .filter_map(|snapshot| snapshot.memory.pressure_full_avg10_bps)
        .max();
    let swap_used_max_bytes = snapshots
        .iter()
        .filter_map(|snapshot| {
            snapshot
                .memory
                .swap_total_bytes
                .zip(snapshot.memory.swap_free_bytes)
                .map(|(total, free)| total.saturating_sub(free))
        })
        .max();
    let process_rss_max_bytes = snapshots
        .iter()
        .filter_map(|snapshot| snapshot.memory.process_rss_bytes)
        .max();
    if snapshots.is_empty() {
        notes.push("no telemetry samples were collected".to_string());
    }
    if memory_pressure_full_max_bps.is_some_and(|value| value >= 500) {
        notes.push("memory pressure exceeded 5% full-stall during the run".to_string());
    }
    let gpus = summarize_gpus(snapshots);
    let storage = summarize_storage(snapshots, duration_ms);
    TelemetrySummary {
        schema_version: TELEMETRY_SCHEMA_VERSION,
        interval_ms: interval.as_millis() as u64,
        sample_count: snapshots.len(),
        duration_ms,
        dropped_samples: dropped,
        cpu_busy_mean_bps: mean_u32(&cpu_busy),
        cpu_busy_max_bps: cpu_busy.iter().copied().max(),
        cpu_iowait_mean_bps: mean_u32(&cpu_iowait),
        cpu_iowait_max_bps: cpu_iowait.iter().copied().max(),
        per_core_busy_max_bps,
        memory_available_min_bytes,
        memory_pressure_full_max_bps,
        swap_used_max_bytes,
        process_rss_max_bytes,
        gpus,
        storage,
        notes,
    }
}

fn summarize_gpus(snapshots: &[TelemetrySnapshot]) -> Vec<GpuTelemetrySummary> {
    let mut by_index: BTreeMap<u32, Vec<&GpuSample>> = BTreeMap::new();
    for snapshot in snapshots {
        for gpu in &snapshot.gpus {
            by_index.entry(gpu.index).or_default().push(gpu);
        }
    }
    by_index
        .into_iter()
        .map(|(index, samples)| {
            let name = samples
                .first()
                .map(|gpu| gpu.name.clone())
                .unwrap_or_default();
            let utilization: Vec<u32> = samples
                .iter()
                .filter_map(|gpu| gpu.utilization_bps)
                .collect();
            let power: Vec<u64> = samples
                .iter()
                .filter_map(|gpu| gpu.power_milliwatts)
                .collect();
            GpuTelemetrySummary {
                index,
                name,
                utilization_mean_bps: mean_u32(&utilization),
                utilization_max_bps: utilization.iter().copied().max(),
                memory_used_max_bytes: samples.iter().filter_map(|gpu| gpu.used_bytes).max(),
                memory_free_min_bytes: samples.iter().filter_map(|gpu| gpu.free_bytes).min(),
                temperature_max_celsius: samples
                    .iter()
                    .filter_map(|gpu| gpu.temperature_celsius)
                    .max(),
                power_mean_milliwatts: mean_u64(&power),
                power_max_milliwatts: power.iter().copied().max(),
            }
        })
        .collect()
}

fn summarize_storage(
    snapshots: &[TelemetrySnapshot],
    duration_ms: u64,
) -> Vec<StorageTelemetrySummary> {
    let mut by_device: BTreeMap<String, Vec<&StorageSample>> = BTreeMap::new();
    for snapshot in snapshots {
        for device in &snapshot.storage {
            by_device
                .entry(device.device.clone())
                .or_default()
                .push(device);
        }
    }
    by_device
        .into_iter()
        .map(|(device, samples)| {
            let rates: Vec<u64> = samples
                .iter()
                .filter_map(|sample| sample.read_bytes_per_second)
                .collect();
            let latencies: Vec<u64> = samples
                .iter()
                .filter_map(|sample| sample.read_latency_us)
                .collect();
            let first = samples.first().map(|sample| sample.read_bytes).unwrap_or(0);
            let last = samples
                .last()
                .map(|sample| sample.read_bytes)
                .unwrap_or(first);
            let first_ops = samples.first().map(|sample| sample.read_ops).unwrap_or(0);
            let last_ops = samples
                .last()
                .map(|sample| sample.read_ops)
                .unwrap_or(first_ops);
            let _ = duration_ms;
            StorageTelemetrySummary {
                device,
                read_bytes: last.saturating_sub(first),
                read_ops: last_ops.saturating_sub(first_ops),
                read_bytes_per_second_mean: mean_u64(&rates),
                read_bytes_per_second_max: rates.iter().copied().max(),
                read_latency_mean_us: mean_u64(&latencies),
                read_latency_max_us: latencies.iter().copied().max(),
            }
        })
        .collect()
}

fn mean_u32(values: &[u32]) -> Option<u32> {
    if values.is_empty() {
        return None;
    }
    Some((values.iter().map(|value| *value as u64).sum::<u64>() / values.len() as u64) as u32)
}

fn mean_u64(values: &[u64]) -> Option<u64> {
    if values.is_empty() {
        return None;
    }
    Some(values.iter().sum::<u64>() / values.len() as u64)
}

fn unix_millis() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis() as u64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_delta_is_bounded_and_explains_idle() {
        let before = RawCpu {
            user: 100,
            system: 50,
            idle: 850,
            iowait: 0,
            total: 1000,
        };
        let now = RawCpu {
            user: 300,
            system: 100,
            idle: 1650,
            iowait: 50,
            total: 2100,
        };
        let usage = cpu_delta(&now, &before, 500).expect("delta");
        assert_eq!(usage.busy_bps, 2272);
        assert_eq!(usage.user_bps, 1818);
        assert_eq!(usage.iowait_bps, 454);
        assert_eq!(usage.idle_bps, 7272);
    }

    #[test]
    fn zero_interval_delta_is_unknown() {
        let cpu = RawCpu {
            user: 1,
            system: 1,
            idle: 1,
            iowait: 0,
            total: 3,
        };
        assert!(cpu_delta(&cpu, &cpu, 100).is_none());
    }

    #[test]
    fn snapshot_never_fabricates_missing_metrics() {
        let snapshot = capture_snapshot();
        assert!(!snapshot.notes.is_empty());
        // A first snapshot cannot have a CPU delta.
        assert!(snapshot.cpu.aggregate.is_none());
        assert_eq!(snapshot.schema_version, TELEMETRY_SCHEMA_VERSION);
    }

    #[test]
    fn sampler_collects_at_least_one_snapshot() {
        let sampler = TelemetrySampler::start(Duration::from_millis(60));
        std::thread::sleep(Duration::from_millis(180));
        let series = sampler.stop();
        assert!(!series.snapshots.is_empty());
        series.summary.validate().expect("valid summary");
        assert_eq!(series.summary.sample_count, series.snapshots.len());
    }

    #[test]
    fn summary_does_not_turn_unknown_cpu_into_zero() {
        let snapshot = TelemetrySnapshot {
            schema_version: TELEMETRY_SCHEMA_VERSION,
            sequence: 1,
            sampled_at_unix_ms: 0,
            interval_ms: 0,
            cpu: CpuSample {
                aggregate: None,
                per_core: Vec::new(),
            },
            memory: MemorySample {
                total_bytes: None,
                available_bytes: None,
                used_bytes: None,
                swap_total_bytes: None,
                swap_free_bytes: None,
                pressure_some_avg10_bps: None,
                pressure_full_avg10_bps: None,
                process_rss_bytes: None,
            },
            gpus: Vec::new(),
            storage: Vec::new(),
            notes: Vec::new(),
        };
        let summary = summarize(&[snapshot], Duration::from_millis(0), 0, 0);
        assert!(summary.cpu_busy_mean_bps.is_none());
        assert!(summary.memory_available_min_bytes.is_none());
    }
}
