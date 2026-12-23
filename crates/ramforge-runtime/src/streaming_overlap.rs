//! Real-model read/compute overlap evidence for the legacy streaming engine.
//!
//! This module runs the same token through the serial and overlapped streaming
//! forward paths and reports measured timing, I/O and output parity. It never
//! substitutes synthetic work for model compute: both paths execute
//! `ModelExecutor::execute_layer` on real GGUF tensors.

use std::path::Path;
use std::time::Instant;

use ramforge_core::{
    datasource::GgufDataSource, memory::MemoryBudget, tokenizer::Tokenizer,
};

use crate::backend::CpuBackend;
use crate::kv_cache::KvCache;
use crate::residency::ResidencyStats;
use crate::runtime_config::RuntimeConfig;
use crate::streaming_model::{OverlappedForwardStats, StreamingLlamaModel};

pub const OVERLAP_MODEL_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct OverlapForwardReport {
    pub schema_version: u32,
    pub path: String,
    pub ram_budget_bytes: u64,
    pub threads: usize,
    pub prompt: String,
    pub token_id: u32,
    pub position: usize,
    pub serial_wall_ns: u64,
    pub serial_read_bytes: u64,
    pub serial_logical_bytes: u64,
    pub overlapped: OverlappedForwardStats,
    pub overlapped_wall_ns: u64,
    pub overlapped_read_bytes: u64,
    pub overlapped_logical_bytes: u64,
    pub hidden_max_abs_diff: f32,
    pub outputs_match: bool,
    pub overlap_observed: bool,
    pub claim: String,
    pub notes: Vec<String>,
}

impl OverlapForwardReport {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != OVERLAP_MODEL_SCHEMA_VERSION {
            return Err(format!(
                "unsupported overlap report schema {}",
                self.schema_version
            ));
        }
        if self.token_id == 0 && self.prompt.is_empty() {
            return Err("overlap report has no token identity".to_string());
        }
        self.overlapped.validate()?;
        if !self.hidden_max_abs_diff.is_finite() {
            return Err("overlap report hidden diff is not finite".to_string());
        }
        if self.overlap_observed
            && (self.overlapped.overlapped_windows == 0 || !self.outputs_match)
        {
            return Err("overlap claim lacks observed overlap or matching output".to_string());
        }
        Ok(())
    }
}

/// Run one token through the serial and overlapped streaming forwards.
pub fn run_forward_overlap(
    path: &Path,
    ram_budget_bytes: u64,
    threads: usize,
    prompt: &str,
) -> Result<OverlapForwardReport, String> {
    if ram_budget_bytes == 0 {
        return Err("overlap RAM budget must be positive".to_string());
    }
    let threads = if threads == 0 {
        std::thread::available_parallelism()
            .map(|value| value.get())
            .unwrap_or(1)
    } else {
        threads
    };
    let data_source = GgufDataSource::open(path)
        .map_err(|error| format!("open {}: {error}", path.display()))?;
    // This legacy overlap path uses the pure-Rust tokenizer below; it is valid
    // only for legacy-executable architectures (llama/qwen2). Reject
    // architecture-specific models such as NemoChonk before tokenization.
    crate::support::ensure_model_execution_supported(data_source.model())?;
    data_source.set_profiling(true);
    let tokenizer = Tokenizer::from_gguf(data_source.model())
        .map_err(|error| format!("load tokenizer: {error}"))?;
    let token_ids = tokenizer.encode(prompt, true);
    let token_id = *token_ids
        .first()
        .ok_or_else(|| "prompt produced no tokens".to_string())?;

    let mut budget = MemoryBudget::new(ram_budget_bytes)
        .map_err(|error| format!("invalid RAM budget: {error}"))?;
    let config = RuntimeConfig::new(threads, ram_budget_bytes, false, 0, true, true)
        .map_err(|error| format!("invalid runtime configuration: {error}"))?;
    let model = StreamingLlamaModel::load_with_runtime_config(&data_source, &mut budget, &config)?;
    let backend = CpuBackend::try_with_threads(threads)?;
    let n_embd = model.config.embedding_length;
    let mut stats = ResidencyStats::new(model.total_weight_bytes);

    let mut serial_hidden = vec![0.0f32; n_embd];
    let mut serial_kv = KvCache::new_with_budget(
        model.config.block_count,
        model.config.head_count_kv,
        model.config.head_dim,
        1,
        &mut budget,
        "kv:serial",
    )?;
    let serial_io_before = data_source.io_profile();
    let serial_started = Instant::now();
    model.forward_single_streaming(
        token_id,
        0,
        &mut serial_kv,
        &backend,
        &data_source,
        &mut budget,
        &mut stats,
        &mut serial_hidden,
    )?;
    let serial_wall_ns = serial_started.elapsed().as_nanos() as u64;
    let serial_io_after = data_source.io_profile();
    drop(serial_kv);
    budget
        .release("kv:serial")
        .map_err(|error| format!("release serial KV charge: {error}"))?;

    let mut overlap_hidden = vec![0.0f32; n_embd];
    let mut overlap_kv = KvCache::new_with_budget(
        model.config.block_count,
        model.config.head_count_kv,
        model.config.head_dim,
        1,
        &mut budget,
        "kv:overlap",
    )?;
    let overlap_io_before = data_source.io_profile();
    let overlap_started = Instant::now();
    let overlapped = model.forward_single_streaming_overlapped(
        token_id,
        0,
        &mut overlap_kv,
        &backend,
        &data_source,
        &mut budget,
        &mut stats,
        &mut overlap_hidden,
    )?;
    let overlapped_wall_ns = overlap_started.elapsed().as_nanos() as u64;
    let overlap_io_after = data_source.io_profile();
    drop(overlap_kv);
    budget
        .release("kv:overlap")
        .map_err(|error| format!("release overlap KV charge: {error}"))?;

    let hidden_max_abs_diff = serial_hidden
        .iter()
        .zip(overlap_hidden.iter())
        .map(|(serial, overlap)| (serial - overlap).abs())
        .fold(0.0f32, f32::max);
    let outputs_match = hidden_max_abs_diff <= 1e-5;
    let overlap_observed =
        overlapped.overlapped_windows > 0 && overlapped.overlap_ns > 0 && outputs_match;
    let claim = if overlap_observed {
        "legacy-cpu layer load overlapped with real layer compute".to_string()
    } else {
        "no measured load/compute overlap in this run".to_string()
    };
    let report = OverlapForwardReport {
        schema_version: OVERLAP_MODEL_SCHEMA_VERSION,
        path: path.to_string_lossy().to_string(),
        ram_budget_bytes,
        threads,
        prompt: prompt.to_string(),
        token_id,
        position: 0,
        serial_wall_ns,
        serial_read_bytes: serial_io_after
            .bytes_read
            .saturating_sub(serial_io_before.bytes_read),
        serial_logical_bytes: serial_io_after
            .logical_tensor_bytes
            .saturating_sub(serial_io_before.logical_tensor_bytes),
        overlapped,
        overlapped_wall_ns,
        overlapped_read_bytes: overlap_io_after
            .bytes_read
            .saturating_sub(overlap_io_before.bytes_read),
        overlapped_logical_bytes: overlap_io_after
            .logical_tensor_bytes
            .saturating_sub(overlap_io_before.logical_tensor_bytes),
        hidden_max_abs_diff,
        outputs_match,
        overlap_observed,
        claim,
        notes: vec![
            "both paths execute the real legacy CPU layer forward".to_string(),
            "overlap timing is wall-clock, measured in this process".to_string(),
            "this is not ForgeCore, GPU or native-kernel overlap evidence".to_string(),
            "the overlapped path holds two layer representations and bypasses the decoded-layer cache"
                .to_string(),
        ],
    };
    report.validate()?;
    Ok(report)
}
