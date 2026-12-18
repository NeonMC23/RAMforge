//! Real-model evidence runners for the RAMforge R12.4 CUDA paged-KV path.
//!
//! The workloads are intentionally small and correctness-focused. They are
//! not throughput or performance claims. The M1 runner records baseline
//! contiguous-KV and paged-KV logits, remapping/corruption checks, native
//! counters, accounting and cleanup. The M2 runner additionally records two
//! independent interleaved sequences on disjoint mutable blocks, bounded
//! free-pool reuse with advanced assignment generations, deterministic LRU
//! eviction, low-budget second-sequence failure with survivor parity,
//! separate host/device budget diagnostics, M3's R14 COW capability
//! observation and cleanup for Qwen2.5-1.5B Q4_0 F16 on the local RTX 3050.
//! Dedicated M3 tests in `cuda_paged_kv_m3_real` validate actual native D2D
//! copy, fork and COW behavior.

use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::context_config::{ContextConfig, FlashAttentionMode, KvCacheType};
use crate::cuda_paged_kv::{
    CudaPagedKvCleanupReport, CudaPagedKvConfig, CudaPagedKvCowCapability, CudaPagedKvError,
    CudaPagedKvEvictionPolicy, CudaPagedKvEvictionReport, CudaPagedKvPoolCounts,
    CudaPagedKvSequenceReleaseReport, CudaPagedKvSnapshot, LogitProbeReport, LogitProbeStep,
};
use crate::inference_service::{
    CudaPagedKvDiagnosticsSnapshot, GenerationOptions, GenerationReport, InferenceService,
    ServiceError,
};
use crate::budget_coordination::HostDeviceBudgetSnapshot;
use crate::machine_profile::{collect_machine_profile, MachineProfileConfig};
use crate::model_architecture::{inspect_architecture, ModelArchitecture};
use crate::model_requirements::{model_requirements, ModelRequirementConfig};
use crate::runtime_plan::{CustomRuntimeRequest, RuntimePlan, RuntimeProfileKind};

pub const CUDA_PAGED_KV_BENCH_SCHEMA_VERSION: u32 = 1;
pub const CUDA_PAGED_KV_M2_BENCH_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum CudaPagedKvBenchError {
    #[error("CUDA paged-KV benchmark model error: {0}")]
    Model(String),
    #[error("CUDA paged-KV benchmark plan error: {0}")]
    Plan(String),
    #[error("CUDA paged-KV benchmark service error: {0}")]
    Service(String),
    #[error("CUDA paged-KV benchmark error: {0}")]
    PagedKv(String),
    #[error("CUDA paged-KV benchmark generation error: {0}")]
    Generation(String),
    #[error("CUDA paged-KV benchmark evidence verification failed: {0:?}")]
    Verification(Vec<String>),
}

impl From<ServiceError> for CudaPagedKvBenchError {
    fn from(error: ServiceError) -> Self {
        Self::Service(error.to_string())
    }
}

impl From<CudaPagedKvError> for CudaPagedKvBenchError {
    fn from(error: CudaPagedKvError) -> Self {
        Self::PagedKv(error.to_string())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaPagedKvBenchmarkInput {
    pub model_path: String,
    pub prompt: String,
    pub context: u32,
    pub batch_tokens: u32,
    pub threads: u32,
    pub max_tokens: u32,
    pub block_tokens: u32,
    pub kv_type: KvCacheType,
    pub device_selector: Option<String>,
    pub vram_budget_bytes: Option<u64>,
    pub vram_headroom_bytes: u64,
    pub no_repack: bool,
    pub no_prefetch: bool,
}

impl Default for CudaPagedKvBenchmarkInput {
    fn default() -> Self {
        Self {
            model_path: String::new(),
            prompt: "The capital of France is".to_string(),
            context: 128,
            batch_tokens: 16,
            threads: 4,
            max_tokens: 4,
            block_tokens: 3,
            kv_type: KvCacheType::F16,
            device_selector: Some("cuda:0".to_string()),
            vram_budget_bytes: None,
            vram_headroom_bytes: 128 * 1024 * 1024,
            no_repack: true,
            no_prefetch: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelMetadataEvidence {
    pub model_path: String,
    pub model_size_bytes: u64,
    pub tensor_count: usize,
    pub architecture: ModelArchitecture,
    pub layout: Option<crate::cuda_paged_kv::CudaPagedKvLayoutSnapshot>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OutputEvidence {
    pub token_ids: Vec<u32>,
    pub text: String,
    pub prompt_tokens: u64,
    pub generated_tokens: u64,
    pub prompt_processing_ns: u64,
    pub total_generation_ns: u64,
    pub stop_reason: String,
}

impl From<&GenerationReport> for OutputEvidence {
    fn from(report: &GenerationReport) -> Self {
        Self {
            token_ids: report.token_ids.clone(),
            text: report.text.clone(),
            prompt_tokens: report.stats.prompt_tokens,
            generated_tokens: report.stats.generated_tokens,
            prompt_processing_ns: report.stats.prompt_processing_ns,
            total_generation_ns: report.stats.total_generation_ns,
            stop_reason: report.stats.stop_reason.clone(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProbeStepSummary {
    pub label: String,
    pub position: u32,
    pub token_id: Option<u32>,
    pub argmax: u32,
    pub top10: Vec<u32>,
    pub logits_len: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LogitProbeSummary {
    pub schema_version: u32,
    pub mode: String,
    pub prompt: String,
    pub prompt_tokens: Vec<u32>,
    pub continuation_tokens: Vec<u32>,
    pub steps: Vec<ProbeStepSummary>,
    pub reversed_physical_order: bool,
    pub corrupted_block_id: Option<u64>,
    pub paged_kv_snapshot_before_cleanup: Option<CudaPagedKvSnapshot>,
    pub paged_kv_cleanup: Option<CudaPagedKvCleanupReport>,
    pub notes: Vec<String>,
}

impl From<&LogitProbeReport> for LogitProbeSummary {
    fn from(value: &LogitProbeReport) -> Self {
        Self {
            schema_version: value.schema_version,
            mode: value.mode.clone(),
            prompt: value.prompt.clone(),
            prompt_tokens: value.prompt_tokens.clone(),
            continuation_tokens: value.continuation_tokens.clone(),
            steps: value
                .steps
                .iter()
                .map(|step| ProbeStepSummary {
                    label: step.label.clone(),
                    position: step.position,
                    token_id: step.token_id,
                    argmax: argmax(&step.logits),
                    top10: top_k(&step.logits, 10),
                    logits_len: step.logits.len(),
                })
                .collect(),
            reversed_physical_order: value.reversed_physical_order,
            corrupted_block_id: value.corrupted_block_id,
            paged_kv_snapshot_before_cleanup: value.paged_kv_snapshot_before_cleanup.clone(),
            paged_kv_cleanup: value.paged_kv_cleanup.clone(),
            notes: value.notes.clone(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepParityEvidence {
    pub label: String,
    pub position: u32,
    pub token_id: Option<u32>,
    pub baseline_flash_argmax: u32,
    pub paged_argmax: u32,
    pub argmax_equal: bool,
    pub baseline_flash_top10: Vec<u32>,
    pub paged_top10: Vec<u32>,
    pub top10_overlap: usize,
    pub max_abs_logit_diff: f32,
    pub baseline_flash_vs_nonflash_spread: f32,
    pub max_allowed_diff: f32,
    pub within_bound: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RemapEvidence {
    pub max_abs_diff: f32,
    pub per_step_diffs: Vec<f32>,
    pub steps: usize,
    pub within_1e_5: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CorruptionEvidence {
    pub corrupted_block_id: Option<u64>,
    pub uncorrupted_label: String,
    pub corrupted_label: String,
    pub max_abs_diff: f32,
    pub above_1e_2: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostBudgetEvidence {
    pub attached: bool,
    pub before: Option<crate::shared_budget::SharedBudgetSnapshot>,
    pub after: Option<crate::shared_budget::SharedBudgetSnapshot>,
    pub note: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeCounterEvidence {
    pub native_attention_paged: bool,
    pub registered_blocks: u32,
    pub mapped_blocks: u32,
    pub active_sequences: u32,
    pub metadata_transfer_bytes: u64,
    pub total_block_reads: u64,
    pub total_token_writes: u64,
    pub last_table_generation: u64,
    pub registry_live_resources: u32,
    pub registry_copied_bytes: u64,
    pub registry_bound_resources: u32,
    pub registry_inflight_operations: u32,
}

impl NativeCounterEvidence {
    fn from_snapshot(snapshot: &CudaPagedKvSnapshot) -> Option<Self> {
        let state = snapshot.native_state.as_ref()?;
        Some(Self {
            native_attention_paged: state.native_attention_paged,
            registered_blocks: state.registered_blocks,
            mapped_blocks: state.mapped_blocks,
            active_sequences: state.active_sequences,
            metadata_transfer_bytes: state.metadata_transfer_bytes,
            total_block_reads: state.total_block_reads,
            total_token_writes: state.total_token_writes,
            last_table_generation: state.last_table_generation,
            registry_live_resources: state.registry.live_resources,
            registry_copied_bytes: state.registry.copied_bytes,
            registry_bound_resources: state.registry.bound_resources,
            registry_inflight_operations: state.registry.inflight_operations,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CudaPagedKvBenchmarkReport {
    pub schema_version: u32,
    pub input: CudaPagedKvBenchmarkInput,
    pub cli_args: Vec<String>,
    pub ramforge_commit: Option<String>,
    pub forgecore_dependency_rev: String,
    pub model: ModelMetadataEvidence,
    pub baseline_flash: OutputEvidence,
    pub baseline_nonflash_probe_steps: usize,
    pub paged_generation: OutputEvidence,
    pub generated_tokens_equal: bool,
    pub baseline_flash_probe: LogitProbeSummary,
    pub paged_normal_probe: LogitProbeSummary,
    pub paged_reversed_probe: LogitProbeSummary,
    pub paged_corruption_probe: LogitProbeSummary,
    pub step_parity: Vec<StepParityEvidence>,
    pub remap: RemapEvidence,
    pub corruption: CorruptionEvidence,
    pub native_counters_before_cleanup: Option<NativeCounterEvidence>,
    pub native_counters_after_cleanup: Option<NativeCounterEvidence>,
    pub runtime_before: Option<crate::gpu_runtime::R12GpuRuntimeReport>,
    pub runtime_after_probes: Option<crate::gpu_runtime::R12GpuRuntimeReport>,
    pub probe_result: Option<crate::gpu_runtime::R12PagedKvProbeResult>,
    pub post_generate_snapshot: Option<CudaPagedKvSnapshot>,
    pub final_snapshot_before_shutdown: Option<CudaPagedKvSnapshot>,
    pub final_cleanup: Option<CudaPagedKvCleanupReport>,
    pub host_budget: HostBudgetEvidence,
    pub verification_passed: bool,
    pub verification_notes: Vec<String>,
    pub failure_events: Vec<String>,
    pub notes: Vec<String>,
    pub wall_ns: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CudaPagedKvM2BaselineEvidence {
    pub prompt_a: String,
    pub prompt_b: String,
    pub tokens_a: Vec<u32>,
    pub tokens_b: Vec<u32>,
    pub generated_tokens_a: u64,
    pub generated_tokens_b: u64,
    pub target_tokens: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CudaPagedKvM2MultiSequenceEvidence {
    pub sequence_a: u32,
    pub sequence_b: u32,
    pub initial_blocks_a: Vec<u64>,
    pub initial_blocks_b: Vec<u64>,
    pub initial_blocks_disjoint: bool,
    pub initial_blocks_set_a: Vec<u64>,
    pub initial_blocks_set_b: Vec<u64>,
    pub initial_snapshot: CudaPagedKvSnapshot,
    pub interleaved_tokens_a: Vec<u32>,
    pub interleaved_tokens_b: Vec<u32>,
    pub tokens_match_baseline_a: bool,
    pub tokens_match_baseline_b: bool,
    pub active_snapshot: CudaPagedKvSnapshot,
    pub active_combined_budget: HostDeviceBudgetSnapshot,
    pub active_diagnostics: CudaPagedKvDiagnosticsSnapshot,
    pub status_pool_counts: Option<CudaPagedKvPoolCounts>,
    pub status_pending_release_bytes: u64,
    pub status_clean: Option<bool>,
    pub active_consistency_ok: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CudaPagedKvM2ReuseEvidence {
    pub finish_report_a: CudaPagedKvSequenceReleaseReport,
    pub snapshot_after_finish_a: CudaPagedKvSnapshot,
    pub seq_b_still_mapped: bool,
    pub retained_free_reusable: u32,
    pub retained_blocks_still_charged: bool,
    pub new_sequence_slot: u32,
    pub reused_blocks_a: Vec<u64>,
    pub reuse_matches_finished_blocks: bool,
    pub reuse_disjoint_from_b: bool,
    pub reused_assignment_generations: Vec<u64>,
    pub blocks_reused_counter: u64,
    pub budget_used_after_reuse: u64,
    pub reused_first_token_matches_baseline_a: bool,
    pub reused_second_token_matches_baseline_a: bool,
    pub seq_b_next_token_matches_baseline_b: bool,
    pub snapshot_after_reuse: CudaPagedKvSnapshot,
    pub consistency_ok: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CudaPagedKvM2EvictionEvidence {
    pub finish_report_b: CudaPagedKvSequenceReleaseReport,
    pub finish_report_reused_a: CudaPagedKvSequenceReleaseReport,
    pub explicit_eviction: CudaPagedKvEvictionReport,
    pub snapshot_after_eviction: CudaPagedKvSnapshot,
    pub consistency_ok: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CudaPagedKvM2BudgetFailureEvidence {
    pub block_bytes: u64,
    pub budget_bytes: u64,
    pub first_sequence_blocks: Vec<u64>,
    pub second_sequence_error: String,
    pub second_sequence_rejected: bool,
    pub snapshot_after_failure: CudaPagedKvSnapshot,
    pub consistency_after_failure_ok: bool,
    pub first_sequence_next_token_matches_baseline_a: bool,
    pub cancel_report: CudaPagedKvSequenceReleaseReport,
    pub snapshot_after_cancel: CudaPagedKvSnapshot,
    pub cleanup: Option<CudaPagedKvCleanupReport>,
    pub cleanup_complete: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CudaPagedKvM2CowEvidence {
    pub capability: CudaPagedKvCowCapability,
    pub copy_rejected: bool,
    pub copy_error: Option<String>,
    #[serde(default)]
    pub copy_supported: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CudaPagedKvM2BenchmarkReport {
    pub schema_version: u32,
    pub input: CudaPagedKvBenchmarkInput,
    pub prompt_b: String,
    pub max_free_blocks: u32,
    pub eviction_policy: CudaPagedKvEvictionPolicy,
    pub cli_args: Vec<String>,
    pub ramforge_commit: Option<String>,
    pub forgecore_dependency_rev: String,
    pub model: ModelMetadataEvidence,
    pub baseline: CudaPagedKvM2BaselineEvidence,
    pub multi_sequence: CudaPagedKvM2MultiSequenceEvidence,
    pub completion_and_reuse: CudaPagedKvM2ReuseEvidence,
    pub eviction: CudaPagedKvM2EvictionEvidence,
    pub budget_failure: CudaPagedKvM2BudgetFailureEvidence,
    pub cow: CudaPagedKvM2CowEvidence,
    pub final_snapshot_before_cleanup: CudaPagedKvSnapshot,
    pub final_cleanup: Option<CudaPagedKvCleanupReport>,
    pub runtime_before_cleanup: Option<crate::gpu_runtime::R12GpuRuntimeReport>,
    pub probe_result: Option<crate::gpu_runtime::R12PagedKvProbeResult>,
    pub host_budget_attached_empty: bool,
    pub host_budget_bytes_used: u64,
    pub device_budget_bytes_used: u64,
    pub verification_passed: bool,
    pub verification_notes: Vec<String>,
    pub failure_events: Vec<String>,
    pub notes: Vec<String>,
    pub wall_ns: u64,
}

fn argmax(values: &[f32]) -> u32 {
    values
        .iter()
        .enumerate()
        .max_by(|(left_index, left), (right_index, right)| {
            left.total_cmp(right)
                .then_with(|| right_index.cmp(left_index))
        })
        .map(|(index, _)| index as u32)
        .unwrap_or(0)
}

fn top_k(values: &[f32], k: usize) -> Vec<u32> {
    let mut indexes = (0..values.len()).collect::<Vec<_>>();
    indexes.sort_by(|left, right| {
        values[*right]
            .total_cmp(&values[*left])
            .then_with(|| left.cmp(right))
    });
    indexes
        .into_iter()
        .take(k)
        .map(|index| index as u32)
        .collect()
}

fn top_k_overlap(left: &[u32], right: &[u32], k: usize) -> usize {
    let left = left
        .iter()
        .take(k)
        .copied()
        .collect::<std::collections::BTreeSet<_>>();
    let right = right
        .iter()
        .take(k)
        .copied()
        .collect::<std::collections::BTreeSet<_>>();
    left.intersection(&right).count()
}

fn max_abs_diff(left: &[f32], right: &[f32]) -> f32 {
    if left.len() != right.len() {
        return f32::INFINITY;
    }
    left.iter()
        .zip(right)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max)
}

fn compare_steps(
    baseline_flash: &[LogitProbeStep],
    baseline_nonflash: &[LogitProbeStep],
    paged: &[LogitProbeStep],
) -> Result<Vec<StepParityEvidence>, CudaPagedKvBenchError> {
    if baseline_flash.len() != paged.len() || baseline_flash.len() != baseline_nonflash.len() {
        return Err(CudaPagedKvBenchError::PagedKv(format!(
            "probe step counts differ: flash={} nonflash={} paged={}",
            baseline_flash.len(),
            baseline_nonflash.len(),
            paged.len()
        )));
    }
    let mut rows = Vec::with_capacity(baseline_flash.len());
    for ((flash, nonflash), paged) in baseline_flash.iter().zip(baseline_nonflash).zip(paged) {
        if flash.label != paged.label || flash.label != nonflash.label {
            return Err(CudaPagedKvBenchError::PagedKv(format!(
                "probe step label mismatch: flash={} nonflash={} paged={}",
                flash.label, nonflash.label, paged.label
            )));
        }
        if flash.logits.len() != paged.logits.len() || flash.logits.len() != nonflash.logits.len() {
            return Err(CudaPagedKvBenchError::PagedKv(format!(
                "logit vector length mismatch at {}: flash={} nonflash={} paged={}",
                flash.label,
                flash.logits.len(),
                nonflash.logits.len(),
                paged.logits.len()
            )));
        }
        let baseline_flash_argmax = argmax(&flash.logits);
        let paged_argmax = argmax(&paged.logits);
        let baseline_flash_top10 = top_k(&flash.logits, 10);
        let paged_top10 = top_k(&paged.logits, 10);
        let max_abs_logit_diff = max_abs_diff(&flash.logits, &paged.logits);
        let baseline_flash_vs_nonflash_spread = max_abs_diff(&flash.logits, &nonflash.logits);
        let max_allowed_diff = baseline_flash_vs_nonflash_spread * 1.5 + 0.25;
        let overlap = top_k_overlap(&baseline_flash_top10, &paged_top10, 10);
        rows.push(StepParityEvidence {
            label: flash.label.clone(),
            position: flash.position,
            token_id: flash.token_id,
            baseline_flash_argmax,
            paged_argmax,
            argmax_equal: baseline_flash_argmax == paged_argmax,
            baseline_flash_top10,
            paged_top10,
            top10_overlap: overlap,
            max_abs_logit_diff,
            baseline_flash_vs_nonflash_spread,
            max_allowed_diff,
            within_bound: max_abs_logit_diff <= max_allowed_diff,
        });
    }
    Ok(rows)
}

fn compare_remap(
    normal: &LogitProbeReport,
    reversed: &LogitProbeReport,
) -> Result<RemapEvidence, CudaPagedKvBenchError> {
    if normal.steps.len() != reversed.steps.len() {
        return Err(CudaPagedKvBenchError::PagedKv(
            "normal and reversed probe step counts differ".to_string(),
        ));
    }
    let mut per_step_diffs = Vec::with_capacity(normal.steps.len());
    for (left, right) in normal.steps.iter().zip(&reversed.steps) {
        if left.label != right.label || left.logits.len() != right.logits.len() {
            return Err(CudaPagedKvBenchError::PagedKv(
                "normal and reversed probe step identity differs".to_string(),
            ));
        }
        per_step_diffs.push(max_abs_diff(&left.logits, &right.logits));
    }
    let max_abs_diff = per_step_diffs.iter().copied().fold(0.0f32, f32::max);
    Ok(RemapEvidence {
        max_abs_diff,
        per_step_diffs,
        steps: normal.steps.len(),
        within_1e_5: max_abs_diff <= 1e-5,
    })
}

fn compare_corruption(
    uncorrupted: &LogitProbeReport,
    corrupted: &LogitProbeReport,
) -> Result<CorruptionEvidence, CudaPagedKvBenchError> {
    let last_normal = uncorrupted
        .steps
        .last()
        .ok_or_else(|| CudaPagedKvBenchError::PagedKv("normal probe has no steps".to_string()))?;
    let last_corrupted = corrupted.steps.last().ok_or_else(|| {
        CudaPagedKvBenchError::PagedKv("corruption probe has no steps".to_string())
    })?;
    if last_normal.logits.len() != last_corrupted.logits.len() {
        return Err(CudaPagedKvBenchError::PagedKv(
            "corruption probe logit length differs".to_string(),
        ));
    }
    let diff = max_abs_diff(&last_normal.logits, &last_corrupted.logits);
    Ok(CorruptionEvidence {
        corrupted_block_id: corrupted.corrupted_block_id,
        uncorrupted_label: last_normal.label.clone(),
        corrupted_label: last_corrupted.label.clone(),
        max_abs_diff: diff,
        above_1e_2: diff > 1e-2,
    })
}

fn build_plan(
    path: &Path,
    input: &CudaPagedKvBenchmarkInput,
    flash_attn: FlashAttentionMode,
    paged: bool,
) -> Result<(RuntimePlan, ModelArchitecture), CudaPagedKvBenchError> {
    build_plan_with_sequence_max(path, input, flash_attn, paged, 1)
}

fn build_plan_with_sequence_max(
    path: &Path,
    input: &CudaPagedKvBenchmarkInput,
    flash_attn: FlashAttentionMode,
    paged: bool,
    sequence_max: u32,
) -> Result<(RuntimePlan, ModelArchitecture), CudaPagedKvBenchError> {
    let model_set = ramforge_core::discover_model_set(path)
        .map_err(|error| CudaPagedKvBenchError::Model(error.to_string()))?;
    let gguf = model_set.merged_model();
    let architecture = inspect_architecture(&gguf);
    let layer_count = architecture.layer_count.ok_or_else(|| {
        CudaPagedKvBenchError::Model(
            "model architecture layer_count metadata is unavailable".to_string(),
        )
    })? as u32;
    let context = input.context.max(1);
    let batch_tokens = input.batch_tokens.max(1).min(context);
    let requirements = model_requirements(
        &gguf,
        ModelRequirementConfig {
            context_tokens: context,
            batch_tokens,
            kv_bytes_per_element: 2,
        },
    );
    let machine = collect_machine_profile(&MachineProfileConfig {
        model_path: Some(path.to_path_buf()),
        ..MachineProfileConfig::default()
    });
    let context_config = ContextConfig {
        kv_type_k: Some(input.kv_type),
        kv_type_v: Some(input.kv_type),
        flash_attn: Some(flash_attn),
        batch_tokens: Some(batch_tokens),
        ubatch_tokens: Some(batch_tokens),
        sequence_max: Some(sequence_max.max(1)),
        kv_unified: Some(false),
        threads_batch: Some(input.threads.max(1)),
        offload_kqv: Some(true),
        op_offload: Some(true),
    };
    let custom = CustomRuntimeRequest {
        context_tokens: Some(context),
        batch_tokens: Some(batch_tokens),
        threads: Some(input.threads.max(1)),
        load_mode: Some(if input.no_prefetch {
            "mmap-no-prefetch".to_string()
        } else {
            "mmap".to_string()
        }),
        no_repack: Some(input.no_repack),
        device: Some("auto".to_string()),
        gpu_layers: Some(layer_count.saturating_add(1)),
    };
    let plan = RuntimePlan::resolve_with_context(
        &machine,
        &requirements,
        path.to_string_lossy().as_ref(),
        RuntimeProfileKind::Custom,
        &custom,
        &context_config,
    )
    .map_err(CudaPagedKvBenchError::Plan)?;
    if plan.effective.execution_mode != crate::runtime_plan::ExecutionMode::Gpu {
        return Err(CudaPagedKvBenchError::Plan(format!(
            "CUDA paged-KV benchmark requires a full GPU plan; resolved mode is {:?} with gpu_layers={} (model layers={})",
            plan.effective.execution_mode,
            plan.effective.gpu_layers,
            layer_count
        )));
    }
    if paged && plan.effective.kv_type_k != input.kv_type.label()
        || paged && plan.effective.kv_type_v != input.kv_type.label()
    {
        return Err(CudaPagedKvBenchError::Plan(
            "resolved plan KV dtype does not match requested paged-KV dtype".to_string(),
        ));
    }
    Ok((plan, architecture))
}

/// Build the full-GPU RuntimePlan used by the benchmark/tests.
pub fn cuda_paged_kv_benchmark_plan(
    path: &Path,
    input: &CudaPagedKvBenchmarkInput,
    flash_attn: FlashAttentionMode,
    paged: bool,
) -> Result<RuntimePlan, CudaPagedKvBenchError> {
    build_plan(path, input, flash_attn, paged).map(|(plan, _)| plan)
}

/// Build a full-GPU RuntimePlan with an explicit native `n_seq_max` for
/// multi-sequence CUDA paged-KV validation.
pub fn cuda_paged_kv_benchmark_plan_with_sequence_max(
    path: &Path,
    input: &CudaPagedKvBenchmarkInput,
    flash_attn: FlashAttentionMode,
    paged: bool,
    sequence_max: u32,
) -> Result<RuntimePlan, CudaPagedKvBenchError> {
    build_plan_with_sequence_max(path, input, flash_attn, paged, sequence_max)
        .map(|(plan, _)| plan)
}

fn generation_options(prompt: &str, max_tokens: u32) -> GenerationOptions {
    GenerationOptions {
        prompt: prompt.to_string(),
        max_tokens,
        temperature: 0.0,
        top_k: None,
        top_p: None,
    }
}

fn read_git_head() -> Option<String> {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let repo = manifest_dir.parent()?.parent()?;
    let output = std::process::Command::new("git")
        .arg("-C")
        .arg(repo)
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&output.stdout).trim().to_string())
}

pub fn run_cuda_paged_kv_benchmark(
    input: &CudaPagedKvBenchmarkInput,
) -> Result<CudaPagedKvBenchmarkReport, CudaPagedKvBenchError> {
    let started = std::time::Instant::now();
    let path = PathBuf::from(&input.model_path);
    if !path.is_file() {
        return Err(CudaPagedKvBenchError::Model(format!(
            "model path does not exist: {}",
            path.display()
        )));
    }
    if input.max_tokens == 0 {
        return Err(CudaPagedKvBenchError::Plan(
            "max_tokens must be greater than zero".to_string(),
        ));
    }
    let model_set = ramforge_core::discover_model_set(&path)
        .map_err(|error| CudaPagedKvBenchError::Model(error.to_string()))?;
    let gguf = model_set.merged_model();
    let model_architecture = inspect_architecture(&gguf);
    let model_size_bytes = gguf.file_size;
    let tensor_count = gguf.tensors.len();

    // 1. Contiguous flash baseline: real greedy generation + logits probe.
    let (flash_plan, _) = build_plan(&path, input, FlashAttentionMode::Enabled, false)?;
    let mut baseline_flash = InferenceService::new(flash_plan)?;
    baseline_flash.load()?;
    baseline_flash.create_session()?;
    let flash_generation = baseline_flash.generate(
        &generation_options(&input.prompt, input.max_tokens),
        &AtomicBool::new(false),
        |_| Ok(()),
    )?;
    let continuation_tokens = flash_generation.token_ids.clone();
    if continuation_tokens.is_empty() {
        return Err(CudaPagedKvBenchError::Generation(
            "baseline flash generation produced no tokens".to_string(),
        ));
    }
    let baseline_flash_probe =
        baseline_flash.contiguous_logit_probe(&input.prompt, &continuation_tokens)?;
    baseline_flash.unload();
    drop(baseline_flash);

    // 2. Contiguous non-flash baseline spread for the same tokens.
    let (nonflash_plan, _) = build_plan(&path, input, FlashAttentionMode::Disabled, false)?;
    let mut baseline_nonflash = InferenceService::new(nonflash_plan)?;
    baseline_nonflash.load()?;
    baseline_nonflash.create_session()?;
    let baseline_nonflash_probe =
        baseline_nonflash.contiguous_logit_probe(&input.prompt, &continuation_tokens)?;
    baseline_nonflash.unload();
    drop(baseline_nonflash);

    // 3. CUDA paged-KV service: generation + normal/remapped/corruption probes.
    let (paged_plan, _) = build_plan(&path, input, FlashAttentionMode::Disabled, true)?;
    let paged_config = CudaPagedKvConfig {
        block_tokens: input.block_tokens,
        kv_type_k: input.kv_type,
        kv_type_v: input.kv_type,
        vram_budget_bytes: input.vram_budget_bytes,
        vram_headroom_bytes: input.vram_headroom_bytes,
        device_selector: input.device_selector.clone(),
        ..CudaPagedKvConfig::default()
    };
    let mut paged_service =
        InferenceService::new(paged_plan)?.with_cuda_paged_kv(paged_config.clone())?;
    paged_service.load()?;
    paged_service.create_session()?;
    let runtime_before = paged_service.cuda_paged_kv_runtime_report()?;
    let probe_result = paged_service.cuda_paged_kv_probe();
    let layout_snapshot = paged_service
        .cuda_paged_kv_snapshot()?
        .map(|snapshot| snapshot.layout);
    let paged_generation = paged_service.generate(
        &generation_options(&input.prompt, input.max_tokens),
        &AtomicBool::new(false),
        |_| Ok(()),
    )?;
    let post_generate_snapshot = paged_service.cuda_paged_kv_snapshot()?;
    let paged_normal_probe = paged_service.cuda_paged_kv_logit_probe(
        &input.prompt,
        &continuation_tokens,
        false,
        false,
    )?;
    let paged_reversed_probe = paged_service.cuda_paged_kv_logit_probe(
        &input.prompt,
        &continuation_tokens,
        true,
        false,
    )?;
    let paged_corruption_probe = paged_service.cuda_paged_kv_logit_probe(
        &input.prompt,
        &continuation_tokens,
        false,
        true,
    )?;
    let final_snapshot_before_shutdown = paged_service.cuda_paged_kv_snapshot()?;
    let runtime_after_probes = paged_service.cuda_paged_kv_runtime_report()?;
    let final_cleanup = paged_service.cuda_paged_kv_cleanup()?;
    paged_service.unload();
    drop(paged_service);

    let step_parity = compare_steps(
        &baseline_flash_probe.steps,
        &baseline_nonflash_probe.steps,
        &paged_normal_probe.steps,
    )?;
    let remap = compare_remap(&paged_normal_probe, &paged_reversed_probe)?;
    let corruption = compare_corruption(&paged_normal_probe, &paged_corruption_probe)?;
    let native_before = paged_normal_probe
        .paged_kv_snapshot_before_cleanup
        .as_ref()
        .and_then(NativeCounterEvidence::from_snapshot);
    let native_after = final_cleanup
        .as_ref()
        .and_then(|report| report.native_state_after.as_ref())
        .map(|state| NativeCounterEvidence {
            native_attention_paged: state.native_attention_paged,
            registered_blocks: state.registered_blocks,
            mapped_blocks: state.mapped_blocks,
            active_sequences: state.active_sequences,
            metadata_transfer_bytes: state.metadata_transfer_bytes,
            total_block_reads: state.total_block_reads,
            total_token_writes: state.total_token_writes,
            last_table_generation: state.last_table_generation,
            registry_live_resources: state.registry.live_resources,
            registry_copied_bytes: state.registry.copied_bytes,
            registry_bound_resources: state.registry.bound_resources,
            registry_inflight_operations: state.registry.inflight_operations,
        });
    let generated_tokens_equal = flash_generation.token_ids == paged_generation.token_ids;

    let mut failures = Vec::new();
    if !probe_result
        .as_ref()
        .is_some_and(|probe| probe.state == crate::gpu_runtime::R12CapabilityState::Supported)
    {
        failures.push("R12.4 native paged-KV probe did not report supported".to_string());
    }
    if !generated_tokens_equal {
        failures.push(format!(
            "baseline and paged-KV greedy tokens differ: baseline={:?} paged={:?}",
            flash_generation.token_ids, paged_generation.token_ids
        ));
    }
    for step in &step_parity {
        if !step.argmax_equal {
            failures.push(format!(
                "argmax mismatch at {}: baseline={} paged={}",
                step.label, step.baseline_flash_argmax, step.paged_argmax
            ));
        }
        if step.top10_overlap < 8 {
            failures.push(format!(
                "top-10 overlap {} < 8 at {}",
                step.top10_overlap, step.label
            ));
        }
        if !step.within_bound {
            failures.push(format!(
                "logit diff {} exceeds bound {} at {} (baseline spread {})",
                step.max_abs_logit_diff,
                step.max_allowed_diff,
                step.label,
                step.baseline_flash_vs_nonflash_spread
            ));
        }
    }
    if !remap.within_1e_5 {
        failures.push(format!(
            "reversed logical-to-physical mapping max diff {} exceeds 1e-5",
            remap.max_abs_diff
        ));
    }
    if !corruption.above_1e_2 {
        failures.push(format!(
            "external block corruption diff {} is not greater than 1e-2",
            corruption.max_abs_diff
        ));
    }
    if let Some(native) = native_before.as_ref() {
        if !native.native_attention_paged {
            failures.push("native_attention_paged is false".to_string());
        }
        if native.total_block_reads == 0 {
            failures.push("native block reads are zero".to_string());
        }
        if native.total_token_writes == 0 {
            failures.push("native token writes are zero".to_string());
        }
        if native.metadata_transfer_bytes == 0 {
            failures.push("native metadata transfer bytes are zero".to_string());
        }
        if native.registry_copied_bytes != 0 {
            failures.push(format!(
                "native registry copied bytes {} != 0",
                native.registry_copied_bytes
            ));
        }
        if native.registered_blocks == 0
            || native.mapped_blocks == 0
            || native.active_sequences == 0
        {
            failures.push(format!(
                "native paged-KV state before cleanup incomplete: registered={} mapped={} active_sequences={}",
                native.registered_blocks, native.mapped_blocks, native.active_sequences
            ));
        }
    } else {
        failures.push("missing native counters before cleanup".to_string());
    }
    for (label, probe) in [
        ("normal", &paged_normal_probe),
        ("reversed", &paged_reversed_probe),
        ("corruption", &paged_corruption_probe),
    ] {
        match probe.paged_kv_cleanup.as_ref() {
            Some(cleanup) if cleanup.complete && cleanup.budget_after.used_bytes == 0 => {}
            Some(cleanup) => failures.push(format!(
                "probe cleanup incomplete ({label}): blocks_remaining={} sequences_remaining={} budget={} errors={:?}",
                cleanup.blocks_remaining,
                cleanup.sequences_remaining,
                cleanup.budget_after.used_bytes,
                cleanup.errors
            )),
            None => failures.push(format!("probe cleanup report missing ({label})")),
        }
    }
    match final_cleanup.as_ref() {
        Some(cleanup) if cleanup.complete && cleanup.budget_after.used_bytes == 0 => {}
        Some(cleanup) => failures.push(format!(
            "final cleanup incomplete: blocks_remaining={} sequences_remaining={} budget={} errors={:?}",
            cleanup.blocks_remaining,
            cleanup.sequences_remaining,
            cleanup.budget_after.used_bytes,
            cleanup.errors
        )),
        None => failures.push("final cleanup report missing".to_string()),
    }
    if let Some(snapshot) = final_snapshot_before_shutdown.as_ref() {
        if snapshot.budget.used_bytes != 0
            || !snapshot.blocks.is_empty()
            || !snapshot.sequences.is_empty()
        {
            failures.push(format!(
                "post-probe snapshot not clean: budget={} blocks={} sequences={}",
                snapshot.budget.used_bytes,
                snapshot.blocks.len(),
                snapshot.sequences.len()
            ));
        }
    }
    if let Some(runtime) = runtime_after_probes.as_ref() {
        if runtime.stats.current_owned_bytes != 0
            || runtime.stats.current_registered_bytes != 0
            || runtime.stats.current_device_bytes != 0
            || runtime.stats.inflight_operations != 0
        {
            failures.push(format!(
                "R12.0 runtime stats after cleanup not zero: owned={} registered={} device={} inflight={}",
                runtime.stats.current_owned_bytes,
                runtime.stats.current_registered_bytes,
                runtime.stats.current_device_bytes,
                runtime.stats.inflight_operations
            ));
        }
    }
    if let Some(native) = native_after.as_ref() {
        if native.registry_copied_bytes != 0
            || native.registered_blocks != 0
            || native.mapped_blocks != 0
            || native.active_sequences != 0
            || native.registry_live_resources != 0
        {
            failures.push(format!(
                "native state after cleanup not zero: copied={} registered={} mapped={} sequences={} live={}",
                native.registry_copied_bytes,
                native.registered_blocks,
                native.mapped_blocks,
                native.active_sequences,
                native.registry_live_resources
            ));
        }
    }
    let verification_passed = failures.is_empty();
    let notes = vec![
        "Correctness/lifecycle evidence only; no performance or speedup claim.".to_string(),
        "Qwen2.5-1.5B Q4_0 strict logit parity is not claimed; metrics are reported against measured flash-vs-nonflash baseline spread.".to_string(),
        "Host shared-memory budget is not attached to this GPU-only paged-KV path; device VRAM ledger and R12.0 runtime stats are reported separately.".to_string(),
        "External block zero overwrite is an explicit evidence transfer via R12.0, not an execution-time KV staging copy.".to_string(),
    ];
    let verification_notes = vec![
        "baseline flash/nonflash and paged-KV ran through real InferenceService native decode".to_string(),
        "paged-KV probe used model-level Context::gpu_paged_kv_* with unique mutable blocks and lazy page-boundary extension".to_string(),
        "normal probe counters prove native CUDA paged store/attention reads/writes with zero native copied bytes".to_string(),
        "reversed physical block order and external block corruption provide direct external-page proof".to_string(),
        "every probe and final cleanup released sequences, blocks, owner buffers, device budget and R12.0 runtime".to_string(),
    ];

    let report = CudaPagedKvBenchmarkReport {
        schema_version: CUDA_PAGED_KV_BENCH_SCHEMA_VERSION,
        input: input.clone(),
        cli_args: std::env::args().collect(),
        ramforge_commit: read_git_head(),
        forgecore_dependency_rev: crate::gpu_runtime::R12_4_FORGECORE_REV.to_string(),
        model: ModelMetadataEvidence {
            model_path: path.to_string_lossy().into_owned(),
            model_size_bytes,
            tensor_count,
            architecture: model_architecture,
            layout: layout_snapshot,
        },
        baseline_flash: OutputEvidence::from(&flash_generation),
        baseline_nonflash_probe_steps: baseline_nonflash_probe.steps.len(),
        paged_generation: OutputEvidence::from(&paged_generation),
        generated_tokens_equal,
        baseline_flash_probe: LogitProbeSummary::from(&baseline_flash_probe),
        paged_normal_probe: LogitProbeSummary::from(&paged_normal_probe),
        paged_reversed_probe: LogitProbeSummary::from(&paged_reversed_probe),
        paged_corruption_probe: LogitProbeSummary::from(&paged_corruption_probe),
        step_parity,
        remap,
        corruption,
        native_counters_before_cleanup: native_before,
        native_counters_after_cleanup: native_after,
        runtime_before,
        runtime_after_probes,
        probe_result,
        post_generate_snapshot,
        final_snapshot_before_shutdown,
        final_cleanup,
        host_budget: HostBudgetEvidence {
            attached: false,
            before: None,
            after: None,
            note: "no RAMforge SharedMemoryBudget is attached to the GPU-only paged-KV path; host ledger bytes are unchanged/absent; native model/context allocations remain native-owned".to_string(),
        },
        verification_passed,
        verification_notes,
        failure_events: failures.clone(),
        notes,
        wall_ns: started.elapsed().as_nanos() as u64,
    };
    Ok(report)
}

/// M2 multi-sequence, reuse/eviction, budget-coordination, failure and COW
/// rejection evidence on a real model. Correctness/lifecycle evidence only;
/// no throughput or performance claim.
pub fn run_cuda_paged_kv_m2_benchmark(
    input: &CudaPagedKvBenchmarkInput,
    prompt_b: &str,
    max_free_blocks: u32,
    eviction_policy: CudaPagedKvEvictionPolicy,
) -> Result<CudaPagedKvM2BenchmarkReport, CudaPagedKvBenchError> {
    let started = std::time::Instant::now();
    let path = PathBuf::from(&input.model_path);
    if !path.is_file() {
        return Err(CudaPagedKvBenchError::Model(format!(
            "model path does not exist: {}",
            path.display()
        )));
    }
    if input.max_tokens < 2 {
        return Err(CudaPagedKvBenchError::Plan(
            "M2 benchmark requires --max-tokens >= 2".to_string(),
        ));
    }
    if input.prompt.is_empty() || prompt_b.is_empty() {
        return Err(CudaPagedKvBenchError::Plan(
            "M2 benchmark prompts must be non-empty".to_string(),
        ));
    }
    if max_free_blocks == 0 {
        return Err(CudaPagedKvBenchError::Plan(
            "M2 benchmark requires --max-free-blocks > 0 to observe reuse".to_string(),
        ));
    }
    if eviction_policy != CudaPagedKvEvictionPolicy::EvictFreeLru {
        return Err(CudaPagedKvBenchError::Plan(
            "M2 benchmark requires --eviction-policy evict-free-lru".to_string(),
        ));
    }
    let expected_capacity = 12u32.min(input.context / 2).max(2);
    let model_set = ramforge_core::discover_model_set(&path)
        .map_err(|error| CudaPagedKvBenchError::Model(error.to_string()))?;
    let gguf = model_set.merged_model();
    let model_architecture = inspect_architecture(&gguf);
    let model_size_bytes = gguf.file_size;
    let tensor_count = gguf.tensors.len();

    // 1. Contiguous single-sequence baselines for both prompts.
    let baseline_plan = cuda_paged_kv_benchmark_plan_with_sequence_max(
        &path,
        input,
        FlashAttentionMode::Disabled,
        false,
        1,
    )?;
    let mut baseline = InferenceService::new(baseline_plan)?;
    baseline.load()?;
    baseline.create_session()?;
    let baseline_generate_count = input.max_tokens + 1;
    let baseline_a = baseline.generate(
        &generation_options(&input.prompt, baseline_generate_count),
        &AtomicBool::new(false),
        |_| Ok(()),
    )?;
    let baseline_b = baseline.generate(
        &generation_options(prompt_b, baseline_generate_count),
        &AtomicBool::new(false),
        |_| Ok(()),
    )?;
    let target_tokens = (input.max_tokens as usize)
        .min(baseline_a.token_ids.len().saturating_sub(1))
        .min(baseline_b.token_ids.len().saturating_sub(1));
    if target_tokens < 2 {
        return Err(CudaPagedKvBenchError::Generation(format!(
            "baseline produced too few tokens: prompt_a={:?} prompt_b={:?}",
            baseline_a.token_ids, baseline_b.token_ids
        )));
    }
    let baseline_tokens_a = baseline_a.token_ids.clone();
    let baseline_tokens_b = baseline_b.token_ids.clone();
    let baseline_evidence = CudaPagedKvM2BaselineEvidence {
        prompt_a: input.prompt.clone(),
        prompt_b: prompt_b.to_string(),
        tokens_a: baseline_tokens_a.clone(),
        tokens_b: baseline_tokens_b.clone(),
        generated_tokens_a: baseline_a.stats.generated_tokens,
        generated_tokens_b: baseline_b.stats.generated_tokens,
        target_tokens: target_tokens as u32,
    };
    baseline.unload();
    drop(baseline);

    // 2. Multi-sequence CUDA paged-KV service with an empty, real host budget
    // ledger attached (no synthetic host charges are fabricated).
    let plan = cuda_paged_kv_benchmark_plan_with_sequence_max(
        &path,
        input,
        FlashAttentionMode::Disabled,
        true,
        2,
    )?;
    let config = CudaPagedKvConfig {
        block_tokens: input.block_tokens,
        kv_type_k: input.kv_type,
        kv_type_v: input.kv_type,
        vram_budget_bytes: input.vram_budget_bytes,
        vram_headroom_bytes: input.vram_headroom_bytes,
        device_selector: input.device_selector.clone(),
        max_free_blocks,
        eviction_policy,
    };
    let host_budget = Arc::new(
        crate::shared_budget::SharedMemoryBudget::new(64 * 1024 * 1024).map_err(|error| {
            CudaPagedKvBenchError::Plan(format!("host budget: {error}"))
        })?,
    );
    let mut service = InferenceService::new(plan)?
        .with_cuda_paged_kv(config)?
        .with_cuda_paged_kv_host_budget(host_budget.clone());
    service.load()?;
    service.create_session()?;
    let probe_result = service.cuda_paged_kv_probe();
    let initial_snapshot_service = service
        .cuda_paged_kv_snapshot()?
        .ok_or_else(|| CudaPagedKvBenchError::PagedKv("missing initial snapshot".to_string()))?;
    let layout_snapshot = initial_snapshot_service.layout.clone();
    let block_bytes = layout_snapshot.total_block_bytes;
    let mut failures = Vec::new();

    let reply_a = service.cuda_paged_kv_begin_sequence_prompt(
        &input.prompt,
        None,
        Some(expected_capacity),
    )?;
    let reply_b = service.cuda_paged_kv_begin_sequence_prompt(
        prompt_b,
        None,
        Some(expected_capacity),
    )?;
    let initial_blocks_a = reply_a.block_ids.clone();
    let initial_blocks_b = reply_b.block_ids.clone();
    let set_a = initial_blocks_a.iter().copied().collect::<std::collections::BTreeSet<_>>();
    let set_b = initial_blocks_b.iter().copied().collect::<std::collections::BTreeSet<_>>();
    let initial_disjoint = set_a.is_disjoint(&set_b);
    let initial_snapshot = service
        .cuda_paged_kv_snapshot()?
        .ok_or_else(|| CudaPagedKvBenchError::PagedKv("missing initial snapshot".to_string()))?;

    // 3. Interleave independent greedy decodes for both sequences.
    let mut logits_a = reply_a.last_logits.clone();
    let mut logits_b = reply_b.last_logits.clone();
    let mut tokens_a = Vec::with_capacity(target_tokens);
    let mut tokens_b = Vec::with_capacity(target_tokens);
    for step in 0..target_tokens {
        let token_a = argmax(&logits_a);
        let token_b = argmax(&logits_b);
        tokens_a.push(token_a);
        tokens_b.push(token_b);
        if step + 1 < target_tokens {
            let next_a = service.cuda_paged_kv_decode_sequence(reply_a.sequence, &[token_a])?;
            let next_b = service.cuda_paged_kv_decode_sequence(reply_b.sequence, &[token_b])?;
            logits_a = next_a.last_logits;
            logits_b = next_b.last_logits;
        }
    }
    let tokens_match_a = tokens_a == baseline_tokens_a[..target_tokens];
    let tokens_match_b = tokens_b == baseline_tokens_b[..target_tokens];
    let active_snapshot = service
        .cuda_paged_kv_snapshot()?
        .ok_or_else(|| CudaPagedKvBenchError::PagedKv("missing active snapshot".to_string()))?;
    let active_combined_budget = service
        .cuda_paged_kv_combined_budget()?
        .ok_or_else(|| CudaPagedKvBenchError::PagedKv("missing combined budget".to_string()))?;
    let active_diagnostics = service
        .cuda_paged_kv_diagnostics()?
        .ok_or_else(|| CudaPagedKvBenchError::PagedKv("missing diagnostics".to_string()))?;
    let active_status = service.status();
    let active_consistency_ok = active_snapshot
        .consistency
        .as_ref()
        .is_some_and(|check| check.ok);
    let multi_evidence = CudaPagedKvM2MultiSequenceEvidence {
        sequence_a: reply_a.sequence,
        sequence_b: reply_b.sequence,
        initial_blocks_a,
        initial_blocks_b,
        initial_blocks_disjoint: initial_disjoint,
        initial_blocks_set_a: set_a.iter().copied().collect(),
        initial_blocks_set_b: set_b.iter().copied().collect(),
        initial_snapshot,
        interleaved_tokens_a: tokens_a.clone(),
        interleaved_tokens_b: tokens_b.clone(),
        tokens_match_baseline_a: tokens_match_a,
        tokens_match_baseline_b: tokens_match_b,
        active_snapshot: active_snapshot.clone(),
        active_combined_budget,
        active_diagnostics,
        status_pool_counts: active_status.cuda_paged_kv_pool_counts.clone(),
        status_pending_release_bytes: active_status.cuda_paged_kv_pending_release_bytes,
        status_clean: active_status.cuda_paged_kv_clean,
        active_consistency_ok,
    };

    let final_blocks_a = active_snapshot
        .sequences
        .iter()
        .find(|sequence| sequence.sequence == reply_a.sequence)
        .map(|sequence| sequence.managed_block_ids.clone())
        .unwrap_or_default();
    let final_blocks_b = active_snapshot
        .sequences
        .iter()
        .find(|sequence| sequence.sequence == reply_b.sequence)
        .map(|sequence| sequence.managed_block_ids.clone())
        .unwrap_or_default();
    let final_set_a = final_blocks_a.iter().copied().collect::<std::collections::BTreeSet<_>>();
    let final_set_b = final_blocks_b.iter().copied().collect::<std::collections::BTreeSet<_>>();
    let total_blocks_before_finish = (final_blocks_a.len() + final_blocks_b.len()) as u64;
    let budget_before_finish = active_snapshot.budget.used_bytes;

    // 4. Finish seq A normally, keep its blocks in the bounded free pool.
    let finish_report_a = service.cuda_paged_kv_finish_sequence(reply_a.sequence)?;
    let snapshot_after_finish_a = service
        .cuda_paged_kv_snapshot()?
        .ok_or_else(|| CudaPagedKvBenchError::PagedKv("missing finish snapshot".to_string()))?;
    let seq_b_still_mapped = snapshot_after_finish_a.sequences.len() == 1
        && snapshot_after_finish_a.sequences[0].sequence == reply_b.sequence
        && final_set_b.iter().all(|block_id| {
            snapshot_after_finish_a
                .blocks
                .iter()
                .any(|block| {
                    block.block_id == *block_id
                        && block.sequence == Some(reply_b.sequence)
                        && block.state == "mapped"
                })
        });
    let retained_free_reusable = snapshot_after_finish_a
        .blocks
        .iter()
        .filter(|block| final_set_a.contains(&block.block_id) && block.state == "free" && block.reusable)
        .count() as u32;
    let retained_blocks_still_charged =
        snapshot_after_finish_a.budget.used_bytes == budget_before_finish
            && snapshot_after_finish_a.budget.used_bytes
                == total_blocks_before_finish * block_bytes;

    // 5. Begin another independent sequence; it must reuse A's blocks.
    let reply_reused = service.cuda_paged_kv_begin_sequence_prompt(
        &input.prompt,
        None,
        Some(expected_capacity),
    )?;
    let reused_set = reply_reused
        .block_ids
        .iter()
        .copied()
        .collect::<std::collections::BTreeSet<_>>();
    let reuse_matches = reused_set == final_set_a;
    let reuse_disjoint = reused_set.is_disjoint(&final_set_b);
    let snapshot_after_reuse = service
        .cuda_paged_kv_snapshot()?
        .ok_or_else(|| CudaPagedKvBenchError::PagedKv("missing reuse snapshot".to_string()))?;
    let reused_generations = snapshot_after_reuse
        .sequences
        .iter()
        .find(|sequence| sequence.sequence == reply_reused.sequence)
        .map(|sequence| {
            sequence
                .logical_mapping
                .iter()
                .map(|binding| binding.assignment_generation)
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    let blocks_reused_counter = snapshot_after_reuse.counters.blocks_reused_total;
    let budget_used_after_reuse = snapshot_after_reuse.budget.used_bytes;
    let reused_first_matches = argmax(&reply_reused.last_logits) == baseline_tokens_a[0];
    let reused_next = service.cuda_paged_kv_decode_sequence(
        reply_reused.sequence,
        &[argmax(&reply_reused.last_logits)],
    )?;
    let reused_second_matches = argmax(&reused_next.last_logits) == baseline_tokens_a[1];
    let seq_b_last_token = tokens_b[target_tokens - 1];
    let seq_b_next = service.cuda_paged_kv_decode_sequence(reply_b.sequence, &[seq_b_last_token])?;
    let seq_b_next_matches = argmax(&seq_b_next.last_logits) == baseline_tokens_b[target_tokens];
    let reuse_consistency_ok = snapshot_after_reuse
        .consistency
        .as_ref()
        .is_some_and(|check| check.ok);
    let reuse_evidence = CudaPagedKvM2ReuseEvidence {
        finish_report_a,
        snapshot_after_finish_a,
        seq_b_still_mapped,
        retained_free_reusable,
        retained_blocks_still_charged,
        new_sequence_slot: reply_reused.sequence,
        reused_blocks_a: reply_reused.block_ids.clone(),
        reuse_matches_finished_blocks: reuse_matches,
        reuse_disjoint_from_b: reuse_disjoint,
        reused_assignment_generations: reused_generations,
        blocks_reused_counter,
        budget_used_after_reuse,
        reused_first_token_matches_baseline_a: reused_first_matches,
        reused_second_token_matches_baseline_a: reused_second_matches,
        seq_b_next_token_matches_baseline_b: seq_b_next_matches,
        snapshot_after_reuse,
        consistency_ok: reuse_consistency_ok,
    };

    // 6. Finish remaining sequences to the free pool, then explicitly evict 1
    // deterministic LRU free block.
    let finish_report_b = service.cuda_paged_kv_finish_sequence(reply_b.sequence)?;
    let finish_report_reused_a =
        service.cuda_paged_kv_finish_sequence(reply_reused.sequence)?;
    let explicit_eviction = service.cuda_paged_kv_evict_free_blocks(Some(1))?;
    let snapshot_after_eviction = service
        .cuda_paged_kv_snapshot()?
        .ok_or_else(|| CudaPagedKvBenchError::PagedKv("missing eviction snapshot".to_string()))?;
    let eviction_consistency_ok = snapshot_after_eviction
        .consistency
        .as_ref()
        .is_some_and(|check| check.ok);
    let eviction_evidence = CudaPagedKvM2EvictionEvidence {
        finish_report_b,
        finish_report_reused_a,
        explicit_eviction,
        snapshot_after_eviction,
        consistency_ok: eviction_consistency_ok,
    };

    // 7. R14 COW capability observation. Dedicated M3 real tests validate the
    // native D2D copy/fork/COW paths; this M2 benchmark records only the
    // capability now advertised by the adopted forgeCORE R14 pin.
    let cow_capability = service.cuda_paged_kv_cow_capability().ok_or_else(|| {
        CudaPagedKvBenchError::PagedKv("missing COW capability".to_string())
    })?;
    let copy_supported = cow_capability.supported;
    let cow_evidence = CudaPagedKvM2CowEvidence {
        capability: cow_capability,
        copy_rejected: false,
        copy_error: None,
        copy_supported,
    };

    // 8. Final snapshot, cleanup and runtime evidence.
    let runtime_before_cleanup = service.cuda_paged_kv_runtime_report()?;
    let final_snapshot_before_cleanup = service
        .cuda_paged_kv_snapshot()?
        .ok_or_else(|| CudaPagedKvBenchError::PagedKv("missing final snapshot".to_string()))?;
    let final_cleanup = service.cuda_paged_kv_cleanup()?;
    let host_budget_used = host_budget.used_bytes().unwrap_or(0);
    service.unload();
    drop(service);

    // 9. Low-budget two-sequence failure: second sequence rejected, first
    // remains valid/decodable, cancellation and cleanup restore zero residue.
    let low_plan = cuda_paged_kv_benchmark_plan_with_sequence_max(
        &path,
        input,
        FlashAttentionMode::Disabled,
        true,
        2,
    )?;
    let budget_blocks = reply_reused.block_ids.len() as u64;
    let low_budget_bytes = block_bytes.saturating_mul(budget_blocks);
    let low_config = CudaPagedKvConfig {
        block_tokens: input.block_tokens,
        kv_type_k: input.kv_type,
        kv_type_v: input.kv_type,
        vram_budget_bytes: Some(low_budget_bytes),
        vram_headroom_bytes: 0,
        device_selector: input.device_selector.clone(),
        max_free_blocks: 0,
        eviction_policy: CudaPagedKvEvictionPolicy::EvictFreeLru,
    };
    let mut low = InferenceService::new(low_plan)?
        .with_cuda_paged_kv(low_config)?;
    low.load()?;
    low.create_session()?;
    let low_a = low.cuda_paged_kv_begin_sequence_prompt(
        &input.prompt,
        None,
        Some(expected_capacity),
    )?;
    let low_b_error = low.cuda_paged_kv_begin_sequence_prompt(prompt_b, None, None);
    let (second_sequence_rejected, second_sequence_error) = match low_b_error {
        Ok(_) => (
            false,
            "second sequence unexpectedly fit in low budget".to_string(),
        ),
        Err(error) => (true, error.to_string()),
    };
    let low_snapshot_after_failure = low
        .cuda_paged_kv_snapshot()?
        .ok_or_else(|| CudaPagedKvBenchError::PagedKv("missing low failure snapshot".to_string()))?;
    let low_consistency_ok = low_snapshot_after_failure
        .consistency
        .as_ref()
        .is_some_and(|check| check.ok);
    let low_first_token = argmax(&low_a.last_logits);
    let low_next = low.cuda_paged_kv_decode_sequence(low_a.sequence, &[low_first_token])?;
    let low_next_matches = argmax(&low_next.last_logits) == baseline_tokens_a[1];
    let low_cancel = low.cuda_paged_kv_cancel_sequence(low_a.sequence)?;
    let low_snapshot_after_cancel = low
        .cuda_paged_kv_snapshot()?
        .ok_or_else(|| CudaPagedKvBenchError::PagedKv("missing low cancel snapshot".to_string()))?;
    let low_cleanup = low.cuda_paged_kv_cleanup()?;
    let low_cleanup_complete = low_cleanup.as_ref().is_some_and(|report| report.complete);
    low.unload();
    drop(low);
    let budget_failure_evidence = CudaPagedKvM2BudgetFailureEvidence {
        block_bytes,
        budget_bytes: low_budget_bytes,
        first_sequence_blocks: low_a.block_ids,
        second_sequence_error,
        second_sequence_rejected,
        snapshot_after_failure: low_snapshot_after_failure,
        consistency_after_failure_ok: low_consistency_ok,
        first_sequence_next_token_matches_baseline_a: low_next_matches,
        cancel_report: low_cancel,
        snapshot_after_cancel: low_snapshot_after_cancel,
        cleanup: low_cleanup,
        cleanup_complete: low_cleanup_complete,
    };

    // Verification checks: every claim in this report must have a predicate.
    if !multi_evidence.initial_blocks_disjoint {
        failures.push("initial multi-sequence blocks overlap".to_string());
    }
    if active_snapshot.pool_counts.active_sequences != 2 {
        failures.push(format!(
            "expected 2 active sequences, got {}",
            active_snapshot.pool_counts.active_sequences
        ));
    }
    if !active_consistency_ok {
        failures.push("active multi-sequence consistency check failed".to_string());
    }
    if !tokens_match_a || !tokens_match_b {
        failures.push(format!(
            "interleaved tokens differ from contiguous baseline: a={:?} baseline_a={:?} b={:?} baseline_b={:?}",
            tokens_a,
            &baseline_tokens_a[..target_tokens],
            tokens_b,
            &baseline_tokens_b[..target_tokens]
        ));
    }
    if !multi_evidence.active_combined_budget.host.attached
        || multi_evidence
            .active_combined_budget
            .host
            .snapshot
            .as_ref()
            .is_none_or(|host| host.used_bytes != 0)
    {
        failures.push("host budget was not attached empty/separate".to_string());
    }
    if multi_evidence.active_combined_budget.native_model_context_allocations_included {
        failures.push("native allocations were misreported as RAMforge budget".to_string());
    }
    if let Some(device) = multi_evidence.active_combined_budget.devices.first() {
        if device.snapshot.used_bytes != active_snapshot.budget.used_bytes {
            failures.push(format!(
                "combined device budget {} != paged-KV budget {}",
                device.snapshot.used_bytes, active_snapshot.budget.used_bytes
            ));
        }
    } else {
        failures.push("combined budget missing device section".to_string());
    }
    if !multi_evidence
        .active_diagnostics
        .cow_capability
        .as_ref()
        .is_some_and(|cow| cow.supported)
    {
        failures.push("COW capability was not reported supported by forgeCORE R14".to_string());
    }
    if !reuse_evidence.seq_b_still_mapped {
        failures.push("sibling sequence B was not preserved after finishing A".to_string());
    }
    if reuse_evidence.retained_free_reusable == 0 {
        failures.push("no reusable free blocks retained after finishing A".to_string());
    }
    if !reuse_evidence.retained_blocks_still_charged {
        failures.push("retained free blocks were not still charged to device budget".to_string());
    }
    if !reuse_evidence.reuse_matches_finished_blocks {
        failures.push(format!(
            "reused blocks {:?} != finished A blocks {:?}",
            reuse_evidence.reused_blocks_a, final_blocks_a
        ));
    }
    if !reuse_evidence.reuse_disjoint_from_b {
        failures.push("reused blocks overlap active sibling sequence".to_string());
    }
    if reuse_evidence.new_sequence_slot != reply_a.sequence {
        failures.push(format!(
            "reused sequence slot {} != freed slot {}",
            reuse_evidence.new_sequence_slot, reply_a.sequence
        ));
    }
    if reuse_evidence
        .reused_assignment_generations
        .iter()
        .any(|generation| *generation < 2)
    {
        failures.push(format!(
            "reused blocks did not advance assignment generation: {:?}",
            reuse_evidence.reused_assignment_generations
        ));
    }
    if reuse_evidence.blocks_reused_counter < reply_reused.block_ids.len() as u64 {
        failures.push(format!(
            "blocks_reused counter {} < reused block count {}",
            reuse_evidence.blocks_reused_counter,
            reply_reused.block_ids.len()
        ));
    }
    if !reuse_evidence.reused_first_token_matches_baseline_a
        || !reuse_evidence.reused_second_token_matches_baseline_a
        || !reuse_evidence.seq_b_next_token_matches_baseline_b
    {
        failures.push("reused or sibling sequence token parity failed".to_string());
    }
    if !reuse_evidence.consistency_ok {
        failures.push("post-reuse consistency check failed".to_string());
    }
    if reuse_evidence.budget_used_after_reuse != budget_before_finish {
        failures.push(format!(
            "budget after reuse {} != before finish {}",
            reuse_evidence.budget_used_after_reuse, budget_before_finish
        ));
    }
    if eviction_evidence.explicit_eviction.evicted_blocks.len() != 1 {
        failures.push(format!(
            "explicit eviction evicted {:?}, expected 1 block",
            eviction_evidence.explicit_eviction
        ));
    }
    if !eviction_evidence.explicit_eviction.errors.is_empty() {
        failures.push(format!(
            "explicit eviction errors: {:?}",
            eviction_evidence.explicit_eviction.errors
        ));
    }
    if !eviction_evidence.consistency_ok {
        failures.push("post-eviction consistency check failed".to_string());
    }
    if !cow_evidence.copy_supported {
        failures.push("COW capability was not reported supported".to_string());
    }
    match final_cleanup.as_ref() {
        Some(report) if report.complete && report.budget_after.used_bytes == 0 => {}
        Some(report) => failures.push(format!(
            "final cleanup incomplete: blocks_remaining={} sequences_remaining={} budget={} errors={:?}",
            report.blocks_remaining,
            report.sequences_remaining,
            report.budget_after.used_bytes,
            report.errors
        )),
        None => failures.push("final cleanup report missing".to_string()),
    }
    if let Some(report) = final_cleanup.as_ref() {
        if let Some(native) = report.native_state_after.as_ref() {
            if native.registry.copied_bytes != 0
                || native.registered_blocks != 0
                || native.mapped_blocks != 0
                || native.active_sequences != 0
                || native.registry.live_resources != 0
            {
                failures.push(format!(
                    "native state after cleanup not zero: copied={} registered={} mapped={} sequences={} live={}",
                    native.registry.copied_bytes,
                    native.registered_blocks,
                    native.mapped_blocks,
                    native.active_sequences,
                    native.registry.live_resources
                ));
            }
        } else {
            failures.push("final cleanup missing native state".to_string());
        }
    }
    if let Some(runtime) = runtime_before_cleanup.as_ref() {
        if runtime.stats.current_owned_bytes == 0
            && final_snapshot_before_cleanup.budget.used_bytes != 0
        {
            failures.push(
                "runtime owned bytes zero while retained blocks still charged".to_string(),
            );
        }
    }
    if !budget_failure_evidence.second_sequence_rejected {
        failures.push("low-budget second sequence was not rejected".to_string());
    }
    if !budget_failure_evidence.consistency_after_failure_ok {
        failures.push("low-budget failure left inconsistent state".to_string());
    }
    if budget_failure_evidence
        .snapshot_after_failure
        .pool_counts
        .active_sequences
        != 1
    {
        failures.push("low-budget failure did not leave exactly one active sequence".to_string());
    }
    if !budget_failure_evidence.first_sequence_next_token_matches_baseline_a {
        failures.push("surviving low-budget sequence token parity failed".to_string());
    }
    if budget_failure_evidence.snapshot_after_cancel.budget.used_bytes != 0
        || !budget_failure_evidence.snapshot_after_cancel.clean
    {
        failures.push("low-budget cancel did not clean budget/state".to_string());
    }
    if !budget_failure_evidence.cleanup_complete {
        failures.push("low-budget cleanup incomplete".to_string());
    }
    if let Some(report) = budget_failure_evidence.cleanup.as_ref() {
        if !report.complete || report.budget_after.used_bytes != 0 {
            failures.push(format!(
                "low-budget cleanup residue: complete={} budget={} errors={:?}",
                report.complete, report.budget_after.used_bytes, report.errors
            ));
        }
    }
    if host_budget_used != 0 {
        failures.push(format!(
            "host budget used {} despite no host charge",
            host_budget_used
        ));
    }

    let verification_passed = failures.is_empty();
    let notes = vec![
        "M2 correctness/lifecycle evidence only; no throughput, latency or speedup claim.".to_string(),
        "Two independent sequences use unique mutable blocks in this M2 benchmark; dedicated M3 tests exercise R14 shared-prefix fork and COW.".to_string(),
        "The host SharedMemoryBudget is attached with zero charges to demonstrate separate ledgers; no synthetic host charge is fabricated.".to_string(),
        "DeviceMemoryBudget remains RAMforge-owned GPU block allocations only; native model/context/compute allocations are excluded.".to_string(),
        "Link-time M2 default remains max_free_blocks=0; this benchmark explicitly opts into observation of free-pool reuse and LRU eviction.".to_string(),
        "forgeCORE R14 reports native D2D copy/fork/COW capable; this M2 benchmark records only the capability and leaves payload copy/fork/COW validation to dedicated M3 tests.".to_string(),
    ];
    let verification_notes = vec![
        "baseline tokens for both prompts ran through real InferenceService contiguous decode".to_string(),
        "interleaved multi-sequence decode ran on the real R12.4 model-level CUDA paged-KV path with n_seq_max=2".to_string(),
        "each active sequence owned disjoint physical blocks and passed managed/native consistency checks".to_string(),
        "normal completion retained bounded free blocks, sibling sequence stayed mapped, and reuse advanced assignment generations/counters".to_string(),
        "explicit deterministic LRU eviction reclaimed one free quiescent block".to_string(),
        "low-budget second-sequence failure left the first sequence valid and decodable; cancel and cleanup restored zero residue".to_string(),
        "deferred-release quiescence, lease blocking and strict LRU ordering are additionally covered by cuda_paged_kv_real tests".to_string(),
        "COW capability reported supported by forgeCORE R14; dedicated M3 tests validate native D2D copy/fork/COW".to_string(),
    ];

    let report = CudaPagedKvM2BenchmarkReport {
        schema_version: CUDA_PAGED_KV_M2_BENCH_SCHEMA_VERSION,
        input: input.clone(),
        prompt_b: prompt_b.to_string(),
        max_free_blocks,
        eviction_policy,
        cli_args: std::env::args().collect(),
        ramforge_commit: read_git_head(),
        forgecore_dependency_rev: crate::gpu_runtime::R12_4_FORGECORE_REV.to_string(),
        model: ModelMetadataEvidence {
            model_path: path.to_string_lossy().into_owned(),
            model_size_bytes,
            tensor_count,
            architecture: model_architecture,
            layout: Some(layout_snapshot),
        },
        baseline: baseline_evidence,
        multi_sequence: multi_evidence,
        completion_and_reuse: reuse_evidence,
        eviction: eviction_evidence,
        budget_failure: budget_failure_evidence,
        cow: cow_evidence,
        final_snapshot_before_cleanup,
        final_cleanup,
        runtime_before_cleanup,
        probe_result,
        host_budget_attached_empty: host_budget_used == 0,
        host_budget_bytes_used: host_budget_used,
        device_budget_bytes_used: budget_before_finish,
        verification_passed,
        verification_notes,
        failure_events: failures,
        notes,
        wall_ns: started.elapsed().as_nanos() as u64,
    };
    Ok(report)
}
