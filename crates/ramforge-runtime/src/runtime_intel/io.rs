//! Storage-aware working-set planning and a bounded real read pipeline for R9.
//!
//! The planner reports only strategies that the current substrate supports. It
//! does not describe memory-mapped demand paging as controlled streaming.

use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc};
use std::time::Instant;

use serde::{Deserialize, Serialize};

pub const IO_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StorageClass {
    Nvme,
    SataSsd,
    Hdd,
    Usb,
    Network,
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StorageDescriptor {
    pub path: String,
    pub filesystem: Option<String>,
    pub class: StorageClass,
    pub capacity_bytes: Option<u64>,
    pub available_bytes: Option<u64>,
    pub measured_read_bytes_per_second: Option<u64>,
    pub measured_write_bytes_per_second: Option<u64>,
    pub measured_latency_ns: Option<u64>,
    pub queue_depth: Option<u32>,
    pub confidence_bps: u16,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayerWorkingSet {
    pub layer: u32,
    pub tensor_bytes: u64,
    pub tensor_count: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelWorkingSet {
    pub model_path: String,
    pub model_bytes: u64,
    pub tensor_payload_bytes: u64,
    pub persistent_bytes: u64,
    pub layers: Vec<LayerWorkingSet>,
    pub kv_bytes: u64,
    pub scratch_bytes: u64,
    pub total_required_bytes: u64,
    pub notes: Vec<String>,
}

impl ModelWorkingSet {
    pub fn largest_layer_bytes(&self) -> u64 {
        self.layers
            .iter()
            .map(|layer| layer.tensor_bytes)
            .max()
            .unwrap_or(0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResidencyStrategy {
    FullyResidentHost,
    GpuResident,
    StaticHybrid,
    MmapDemandPaging,
    ControlledLayerStreaming,
    Infeasible,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StrategyCandidate {
    pub strategy: ResidencyStrategy,
    pub feasible: bool,
    pub host_required_bytes: Option<u64>,
    pub vram_required_bytes: Option<u64>,
    pub storage_required_bytes: Option<u64>,
    pub reason: String,
    pub confidence_bps: u16,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OversizedPlan {
    pub schema_version: u32,
    pub working_set: ModelWorkingSet,
    pub host_budget_bytes: u64,
    pub vram_budget_bytes: u64,
    pub headroom_bytes: u64,
    pub selected: ResidencyStrategy,
    pub candidates: Vec<StrategyCandidate>,
    pub explanations: Vec<String>,
    pub limitations: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IoObjective {
    MinLatency,
    MaxThroughput,
    MinMemory,
    Balanced,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StreamingPolicy {
    Sequential,
    WindowedPrefetch,
    PressureAware,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IoPipelinePlan {
    pub schema_version: u32,
    pub objective: IoObjective,
    pub policy: StreamingPolicy,
    pub strategy: ResidencyStrategy,
    pub chunk_bytes: u64,
    pub queue_depth: u32,
    pub prefetch_chunks: u32,
    pub buffer_bytes: u64,
    pub storage: StorageDescriptor,
    pub expected_read_ns_per_chunk: Option<u64>,
    pub expected_layer_read_ns: Option<u64>,
    pub overlap_supported: bool,
    pub explanations: Vec<String>,
    pub limitations: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OversizedPlanInput<'a> {
    pub working_set: &'a ModelWorkingSet,
    pub host_budget_bytes: u64,
    pub vram_budget_bytes: u64,
    pub headroom_bytes: u64,
    pub gpu_layers: u32,
    pub controlled_layer_streaming_supported: bool,
}

pub fn plan_oversized(input: &OversizedPlanInput<'_>) -> OversizedPlan {
    let set = input.working_set;
    let host_budget = input.host_budget_bytes.saturating_sub(input.headroom_bytes);
    let vram_budget = input.vram_budget_bytes.saturating_sub(input.headroom_bytes);
    let total = set.total_required_bytes;
    let total_capacity = host_budget.saturating_add(vram_budget);
    let mut candidates = Vec::new();

    let host_feasible = total <= host_budget;
    candidates.push(StrategyCandidate {
        strategy: ResidencyStrategy::FullyResidentHost,
        feasible: host_feasible,
        host_required_bytes: Some(total),
        vram_required_bytes: Some(0),
        storage_required_bytes: Some(set.model_bytes),
        reason: if host_feasible {
            "working set fits the host budget".to_string()
        } else {
            format!("working set {total} exceeds host budget {host_budget}")
        },
        confidence_bps: 8_000,
    });

    let gpu_feasible = total <= vram_budget;
    candidates.push(StrategyCandidate {
        strategy: ResidencyStrategy::GpuResident,
        feasible: gpu_feasible,
        host_required_bytes: Some(0),
        vram_required_bytes: Some(total),
        storage_required_bytes: Some(set.model_bytes),
        reason: if gpu_feasible {
            "working set fits the VRAM budget".to_string()
        } else {
            format!("working set {total} exceeds VRAM budget {vram_budget}")
        },
        confidence_bps: 7_000,
    });

    let layer_total = set
        .layers
        .iter()
        .map(|layer| layer.tensor_bytes)
        .fold(0u64, u64::saturating_add);
    let persistent = set.persistent_bytes;
    let offload_fraction = if layer_total == 0 {
        0.0
    } else {
        (f64::from(input.gpu_layers) / set.layers.len().max(1) as f64).min(1.0)
    };
    let estimated_hybrid_vram = persistent
        .saturating_add((layer_total as f64 * offload_fraction) as u64)
        .saturating_add(set.kv_bytes);
    let estimated_hybrid_host = total.saturating_sub(estimated_hybrid_vram.min(total));
    let hybrid_feasible = estimated_hybrid_vram <= vram_budget
        && estimated_hybrid_host <= host_budget
        && input.gpu_layers > 0
        && input.gpu_layers < set.layers.len() as u32;
    candidates.push(StrategyCandidate {
        strategy: ResidencyStrategy::StaticHybrid,
        feasible: hybrid_feasible,
        host_required_bytes: Some(estimated_hybrid_host),
        vram_required_bytes: Some(estimated_hybrid_vram),
        storage_required_bytes: Some(set.model_bytes),
        reason: if hybrid_feasible {
            format!(
                "{} of {} layers statically offloaded; estimated host {} / VRAM {}",
                input.gpu_layers,
                set.layers.len(),
                estimated_hybrid_host,
                estimated_hybrid_vram
            )
        } else {
            format!(
                "hybrid split {} layers needs host {} / VRAM {}, budgets {} / {}",
                input.gpu_layers,
                estimated_hybrid_host,
                estimated_hybrid_vram,
                host_budget,
                vram_budget
            )
        },
        confidence_bps: 6_500,
    });

    candidates.push(StrategyCandidate {
        strategy: ResidencyStrategy::ControlledLayerStreaming,
        feasible: input.controlled_layer_streaming_supported && total > host_budget,
        host_required_bytes: Some(persistent.saturating_add(set.largest_layer_bytes()).saturating_add(set.kv_bytes).saturating_add(set.scratch_bytes)),
        vram_required_bytes: Some(0),
        storage_required_bytes: Some(set.model_bytes),
        reason: if input.controlled_layer_streaming_supported {
            "a bounded layer-streaming path exists; only the persistent set and one layer need residency".to_string()
        } else {
            "no safe controlled layer-streaming API is exposed by the pinned ForgeCore/native path".to_string()
        },
        confidence_bps: if input.controlled_layer_streaming_supported { 5_500 } else { 10_000 },
    });

    let mmap_possible = total > host_budget && total_capacity > 0;
    candidates.push(StrategyCandidate {
        strategy: ResidencyStrategy::MmapDemandPaging,
        feasible: mmap_possible,
        host_required_bytes: None,
        vram_required_bytes: None,
        storage_required_bytes: Some(set.model_bytes),
        reason: if mmap_possible {
            "model can be memory-mapped; VM demand paging may execute but does not provide controlled streaming or bounded prefetch".to_string()
        } else {
            "no memory-mapped path is available".to_string()
        },
        confidence_bps: 4_000,
    });

    let feasible = candidates
        .iter()
        .filter(|candidate| candidate.feasible)
        .collect::<Vec<_>>();
    let selected = if feasible
        .iter()
        .any(|candidate| candidate.strategy == ResidencyStrategy::GpuResident)
    {
        ResidencyStrategy::GpuResident
    } else if feasible
        .iter()
        .any(|candidate| candidate.strategy == ResidencyStrategy::FullyResidentHost)
    {
        ResidencyStrategy::FullyResidentHost
    } else if feasible
        .iter()
        .any(|candidate| candidate.strategy == ResidencyStrategy::StaticHybrid)
    {
        ResidencyStrategy::StaticHybrid
    } else if feasible
        .iter()
        .any(|candidate| candidate.strategy == ResidencyStrategy::ControlledLayerStreaming)
    {
        ResidencyStrategy::ControlledLayerStreaming
    } else if feasible
        .iter()
        .any(|candidate| candidate.strategy == ResidencyStrategy::MmapDemandPaging)
    {
        ResidencyStrategy::MmapDemandPaging
    } else {
        ResidencyStrategy::Infeasible
    };
    let mut explanations = vec![format!(
        "working set {} bytes vs host {}, VRAM {}, headroom {}",
        total, host_budget, vram_budget, input.headroom_bytes
    )];
    explanations.push(format!("selected {:?}", selected));
    for candidate in &candidates {
        explanations.push(format!(
            "{:?}: feasible={} ({})",
            candidate.strategy, candidate.feasible, candidate.reason
        ));
    }
    let mut limitations = vec![
        "host and VRAM budgets are analytical; native allocation observations remain authoritative"
            .to_string(),
        "mmap demand paging is not equivalent to controlled out-of-core streaming".to_string(),
    ];
    if !input.controlled_layer_streaming_supported {
        limitations.push(
            "controlled CPU-side layer streaming is unavailable through the current ForgeCore path; only legacy non-ForgeCore streaming exists"
                .to_string(),
        );
    }
    OversizedPlan {
        schema_version: IO_SCHEMA_VERSION,
        working_set: set.clone(),
        host_budget_bytes: host_budget,
        vram_budget_bytes: vram_budget,
        headroom_bytes: input.headroom_bytes,
        selected,
        candidates,
        explanations,
        limitations,
    }
}

pub fn plan_io_pipeline(
    strategy: ResidencyStrategy,
    objective: IoObjective,
    storage: StorageDescriptor,
    working_set: &ModelWorkingSet,
    chunk_bytes: u64,
    queue_depth: u32,
) -> Result<IoPipelinePlan, String> {
    if chunk_bytes == 0 || queue_depth == 0 {
        return Err("chunk size and queue depth must be positive".to_string());
    }
    if queue_depth > 64 {
        return Err("queue depth above 64 is refused".to_string());
    }
    let (prefetch_chunks, policy) = match objective {
        IoObjective::MinLatency => (queue_depth, StreamingPolicy::WindowedPrefetch),
        IoObjective::MaxThroughput => (queue_depth * 2, StreamingPolicy::WindowedPrefetch),
        IoObjective::MinMemory => (1, StreamingPolicy::Sequential),
        IoObjective::Balanced => (queue_depth.max(2), StreamingPolicy::PressureAware),
    };
    let buffer_bytes = chunk_bytes
        .checked_mul(u64::from(prefetch_chunks))
        .ok_or_else(|| "I/O buffer arithmetic overflowed".to_string())?;
    let expected_read_ns_per_chunk = storage
        .measured_read_bytes_per_second
        .filter(|rate| *rate > 0)
        .map(|rate| chunk_bytes.saturating_mul(1_000_000_000) / rate);
    let expected_layer_read_ns = expected_read_ns_per_chunk.map(|chunk_ns| {
        let layers = working_set.layers.len().max(1) as u64;
        let layer_bytes = working_set
            .layers
            .iter()
            .map(|layer| layer.tensor_bytes)
            .fold(0u64, u64::saturating_add)
            / layers;
        let chunks = layer_bytes.div_ceil(chunk_bytes);
        chunk_ns.saturating_mul(chunks)
    });
    let overlap_supported = strategy == ResidencyStrategy::ControlledLayerStreaming;
    let mut limitations = vec![
        "storage throughput is measured separately from end-to-end execution".to_string(),
        "logical reads may be served from the page cache".to_string(),
    ];
    if !overlap_supported {
        limitations.push(
            "genuine read/compute overlap is not claimed for the selected strategy".to_string(),
        );
    }
    Ok(IoPipelinePlan {
        schema_version: IO_SCHEMA_VERSION,
        objective,
        policy,
        strategy,
        chunk_bytes,
        queue_depth,
        prefetch_chunks,
        buffer_bytes,
        storage,
        expected_read_ns_per_chunk,
        expected_layer_read_ns,
        overlap_supported,
        explanations: vec![format!(
            "{:?} pipeline with {} chunk(s) of {} bytes and {} buffers",
            objective, prefetch_chunks, chunk_bytes, prefetch_chunks
        )],
        limitations,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReadPipelineConfig {
    pub offset_bytes: u64,
    pub bytes: u64,
    pub chunk_bytes: u64,
    pub queue_depth: u32,
    pub iterations: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReadPipelineReport {
    pub schema_version: u32,
    pub path: String,
    pub offset_bytes: u64,
    pub requested_bytes: u64,
    pub logical_bytes: u64,
    pub physical_read_bytes: Option<u64>,
    pub rchar_bytes: Option<u64>,
    pub chunks: u64,
    pub queue_depth: u32,
    pub chunk_bytes: u64,
    pub iterations: u32,
    pub duration_ns: u64,
    pub bytes_per_second: f64,
    pub chunk_ns_median: Option<u64>,
    pub chunk_ns_max: Option<u64>,
    pub short_reads: u64,
    pub cache_state: String,
    pub notes: Vec<String>,
}

fn read_process_io() -> (Option<u64>, Option<u64>) {
    let text = std::fs::read_to_string("/proc/self/io").ok();
    let Some(text) = text else {
        return (None, None);
    };
    let mut read_bytes = None;
    let mut rchar = None;
    for line in text.lines() {
        if let Some(value) = line.strip_prefix("read_bytes:") {
            read_bytes = value.trim().parse().ok();
        } else if let Some(value) = line.strip_prefix("rchar:") {
            rchar = value.trim().parse().ok();
        }
    }
    (read_bytes, rchar)
}

/// Read a bounded byte range with a fixed number of concurrent positional
/// readers. No writes are performed. The file is opened read-only.
pub fn run_read_pipeline(
    path: &Path,
    config: ReadPipelineConfig,
) -> Result<ReadPipelineReport, String> {
    if config.chunk_bytes == 0 || config.queue_depth == 0 || config.queue_depth > 64 {
        return Err("invalid pipeline chunk or queue depth".to_string());
    }
    if config.iterations == 0 {
        return Err("pipeline iterations must be positive".to_string());
    }
    let file = File::open(path).map_err(|error| format!("open {}: {error}", path.display()))?;
    let metadata = file
        .metadata()
        .map_err(|error| format!("metadata {}: {error}", path.display()))?;
    let file_len = metadata.len();
    if config.offset_bytes >= file_len {
        return Err(format!(
            "offset {} is at or beyond file size {}",
            config.offset_bytes, file_len
        ));
    }
    let requested = config
        .bytes
        .min(file_len.saturating_sub(config.offset_bytes));
    if requested == 0 {
        return Err("requested byte range is empty".to_string());
    }
    let chunk_bytes = config.chunk_bytes.min(requested);
    let chunks = requested.div_ceil(chunk_bytes);
    let (before_read, before_rchar) = read_process_io();
    let started = Instant::now();
    let physical_before = before_read;
    let rchar_before = before_rchar;
    let mut logical = 0u64;
    let mut short_reads = 0u64;
    let mut chunk_ns = Vec::new();
    for _ in 0..config.iterations {
        let file = Arc::new(File::from(
            file.try_clone()
                .map_err(|error| format!("clone file handle: {error}"))?,
        ));
        let next_chunk = Arc::new(AtomicU64::new(0));
        let (sender, receiver) = mpsc::sync_channel::<(u64, u64, u64)>(config.queue_depth as usize);
        let mut workers = Vec::new();
        for _ in 0..config.queue_depth {
            let file = Arc::clone(&file);
            let next_chunk = Arc::clone(&next_chunk);
            let sender = sender.clone();
            workers.push(std::thread::spawn(move || -> Result<(), String> {
                let mut buffer = vec![0u8; chunk_bytes as usize];
                loop {
                    let index = next_chunk.fetch_add(1, Ordering::Relaxed);
                    if index >= chunks {
                        break;
                    }
                    let relative = index.saturating_mul(chunk_bytes);
                    let offset = config.offset_bytes.saturating_add(relative);
                    let remaining = requested.saturating_sub(relative);
                    let want = remaining.min(chunk_bytes);
                    let read_started = Instant::now();
                    let read = file
                        .read_at(&mut buffer[..want as usize], offset)
                        .map_err(|error| format!("read_at offset {offset}: {error}"))?;
                    let elapsed = read_started.elapsed().as_nanos() as u64;
                    sender
                        .send((read as u64, elapsed, want))
                        .map_err(|error| format!("pipeline receiver closed: {error}"))?;
                }
                Ok(())
            }));
        }
        drop(sender);
        let mut iteration_bytes = 0u64;
        for _ in 0..chunks {
            let (read, elapsed, want) = receiver
                .recv()
                .map_err(|error| format!("pipeline receive: {error}"))?;
            if read < want as u64 {
                short_reads = short_reads.saturating_add(1);
            }
            logical = logical.saturating_add(read);
            iteration_bytes = iteration_bytes.saturating_add(read);
            chunk_ns.push(elapsed);
        }
        for worker in workers {
            worker
                .join()
                .map_err(|_| "pipeline worker panicked".to_string())??;
        }
        if iteration_bytes == 0 {
            return Err("pipeline read no bytes".to_string());
        }
    }
    let duration_ns = started.elapsed().as_nanos() as u64;
    let (after_read, after_rchar) = read_process_io();
    let (physical_read_bytes, rchar_bytes) = match (after_read, after_rchar) {
        (Some(after), Some(after_char)) => (
            physical_before.map(|before| after.saturating_sub(before)),
            rchar_before.map(|before| after_char.saturating_sub(before)),
        ),
        _ => (None, None),
    };
    chunk_ns.sort_unstable();
    let chunk_ns_median = chunk_ns.get(chunk_ns.len() / 2).copied();
    let chunk_ns_max = chunk_ns.last().copied();
    let bytes_per_second = if duration_ns == 0 {
        0.0
    } else {
        logical as f64 / (duration_ns as f64 / 1_000_000_000.0)
    };
    let cache_state = match physical_read_bytes {
        Some(physical) if physical >= logical.saturating_mul(8) / 10 => {
            "cold-or-physical".to_string()
        }
        Some(physical) if physical <= logical / 10 => "warm-or-cache-served".to_string(),
        Some(_) => "mixed".to_string(),
        None => "unknown".to_string(),
    };
    Ok(ReadPipelineReport {
        schema_version: IO_SCHEMA_VERSION,
        path: path.to_string_lossy().to_string(),
        offset_bytes: config.offset_bytes,
        requested_bytes: requested,
        logical_bytes: logical,
        physical_read_bytes,
        rchar_bytes,
        chunks,
        queue_depth: config.queue_depth,
        chunk_bytes,
        iterations: config.iterations,
        duration_ns,
        bytes_per_second,
        chunk_ns_median,
        chunk_ns_max,
        short_reads,
        cache_state,
        notes: vec![
            "read-only positional reads; no writes or cache eviction".to_string(),
            "queue_depth worker threads issue concurrent reads".to_string(),
            "physical read_bytes is from /proc/self/io when available".to_string(),
        ],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn working_set(total: u64, layers: usize) -> ModelWorkingSet {
        let layer_bytes = total / layers.max(1) as u64;
        ModelWorkingSet {
            model_path: "test.gguf".to_string(),
            model_bytes: total,
            tensor_payload_bytes: total,
            persistent_bytes: layer_bytes / 10,
            layers: (0..layers)
                .map(|layer| LayerWorkingSet {
                    layer: layer as u32,
                    tensor_bytes: layer_bytes,
                    tensor_count: 10,
                })
                .collect(),
            kv_bytes: 1024,
            scratch_bytes: 1024,
            total_required_bytes: total + 2048,
            notes: Vec::new(),
        }
    }

    #[test]
    fn resident_and_hybrid_selection() {
        let set = working_set(1000, 10);
        let resident = plan_oversized(&OversizedPlanInput {
            working_set: &set,
            host_budget_bytes: 10_000,
            vram_budget_bytes: 0,
            headroom_bytes: 0,
            gpu_layers: 0,
            controlled_layer_streaming_supported: false,
        });
        assert_eq!(resident.selected, ResidencyStrategy::FullyResidentHost);
        let hybrid = plan_oversized(&OversizedPlanInput {
            working_set: &set,
            host_budget_bytes: 1_600,
            vram_budget_bytes: 1_800,
            headroom_bytes: 0,
            gpu_layers: 5,
            controlled_layer_streaming_supported: false,
        });
        assert_eq!(hybrid.selected, ResidencyStrategy::StaticHybrid);
    }

    #[test]
    fn oversized_without_streaming_is_not_called_controlled() {
        let set = working_set(10_000, 10);
        let plan = plan_oversized(&OversizedPlanInput {
            working_set: &set,
            host_budget_bytes: 2_000,
            vram_budget_bytes: 1_000,
            headroom_bytes: 0,
            gpu_layers: 0,
            controlled_layer_streaming_supported: false,
        });
        assert_eq!(plan.selected, ResidencyStrategy::MmapDemandPaging);
        assert!(plan
            .limitations
            .iter()
            .any(|value| value.contains("not equivalent")));
    }

    #[test]
    fn pipeline_plan_is_bounded() {
        let set = working_set(1 << 20, 4);
        let storage = StorageDescriptor {
            path: "test".to_string(),
            filesystem: None,
            class: StorageClass::Nvme,
            capacity_bytes: None,
            available_bytes: None,
            measured_read_bytes_per_second: Some(1_000_000_000),
            measured_write_bytes_per_second: None,
            measured_latency_ns: None,
            queue_depth: Some(4),
            confidence_bps: 5000,
        };
        let plan = plan_io_pipeline(
            ResidencyStrategy::MmapDemandPaging,
            IoObjective::Balanced,
            storage,
            &set,
            4096,
            4,
        )
        .unwrap();
        assert_eq!(plan.buffer_bytes, 4096 * plan.prefetch_chunks as u64);
        assert!(!plan.overlap_supported);
        assert!(plan_io_pipeline(
            ResidencyStrategy::MmapDemandPaging,
            IoObjective::Balanced,
            plan.storage,
            &set,
            4096,
            65
        )
        .is_err());
    }

    #[test]
    fn read_pipeline_reads_bounded_bytes() {
        let path = std::env::temp_dir().join(format!(
            "ramforge-r9-io-{}-{}.bin",
            std::process::id(),
            crate::profiling::now_unix_ms().unwrap_or(0)
        ));
        let mut file = File::create(&path).unwrap();
        let data = vec![0x5au8; 1024 * 1024];
        file.write_all(&data).unwrap();
        file.sync_all().unwrap();
        drop(file);
        let report = run_read_pipeline(
            &path,
            ReadPipelineConfig {
                offset_bytes: 0,
                bytes: 256 * 1024,
                chunk_bytes: 32 * 1024,
                queue_depth: 4,
                iterations: 2,
            },
        )
        .unwrap();
        assert_eq!(report.logical_bytes, 256 * 1024 * 2);
        assert_eq!(report.short_reads, 0);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn read_pipeline_rejects_offset_beyond_file() {
        let path =
            std::env::temp_dir().join(format!("ramforge-r9-offset-{}.bin", std::process::id()));
        let file = File::create(&path).unwrap();
        file.set_len(1024).unwrap();
        drop(file);
        assert!(run_read_pipeline(
            &path,
            ReadPipelineConfig {
                offset_bytes: 1024,
                bytes: 10,
                chunk_bytes: 10,
                queue_depth: 1,
                iterations: 1,
            }
        )
        .is_err());
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn read_pipeline_rejects_invalid_configuration() {
        let path = std::env::temp_dir();
        assert!(run_read_pipeline(
            &path,
            ReadPipelineConfig {
                offset_bytes: 0,
                bytes: 10,
                chunk_bytes: 0,
                queue_depth: 1,
                iterations: 1,
            }
        )
        .is_err());
    }
}
