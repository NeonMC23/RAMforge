//! Real-model evidence runner for the RAMforge R12.4 CUDA paged-KV path.
//!
//! The workload is intentionally small and correctness-focused. It is not a
//! throughput or performance claim. It records baseline contiguous-KV and
//! CUDA paged-KV logits, remapping/corruption checks, native counters,
//! accounting, and cleanup for Qwen2.5-1.5B Q4_0 F16 on the local RTX 3050.

use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::context_config::{ContextConfig, FlashAttentionMode, KvCacheType};
use crate::cuda_paged_kv::{
    CudaPagedKvCleanupReport, CudaPagedKvConfig, CudaPagedKvError, CudaPagedKvSnapshot,
    LogitProbeReport, LogitProbeStep,
};
use crate::inference_service::{
    GenerationOptions, GenerationReport, InferenceService, ServiceError,
};
use crate::machine_profile::{collect_machine_profile, MachineProfileConfig};
use crate::model_architecture::{inspect_architecture, ModelArchitecture};
use crate::model_requirements::{model_requirements, ModelRequirementConfig};
use crate::runtime_plan::{CustomRuntimeRequest, RuntimePlan, RuntimeProfileKind};

pub const CUDA_PAGED_KV_BENCH_SCHEMA_VERSION: u32 = 1;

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
        sequence_max: Some(1),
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
