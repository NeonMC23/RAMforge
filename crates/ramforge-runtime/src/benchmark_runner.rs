//! Bounded repeated generation benchmarks over the inference service.
//!
//! Tokens per second are measured from actual native generation. Model load and
//! context creation are reported separately; no synthetic throughput is used.

use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::gpu_observability::GpuObservability;
use crate::inference_service::StagedLayerStatus;
use crate::inference_service::{
    GenerationOptions, InferenceService, ServiceError, StagingLifecycleStatus, TokenIo,
    INFERENCE_SERVICE_API_VERSION,
};
use crate::memory_report::process_io;
use crate::page_residency::model_mapping_residency;
use crate::residency_engine::process_faults;
use crate::runtime_plan::RuntimePlan;

pub const BENCHMARK_SCHEMA_VERSION: u32 = 23;

/// Whole-machine CPU utilization over one measured generation. This is not
/// RAMforge-only CPU time and not per-core utilization.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct CpuUtilization {
    pub busy_bps: u32,
    pub user_bps: u32,
    pub system_bps: u32,
    pub iowait_bps: u32,
    pub idle_bps: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchmarkRun {
    pub index: u32,
    pub generated_tokens: u64,
    pub prompt_tokens: u64,
    /// Prompt tokens served from a retained KV prefix.
    #[serde(default)]
    pub prompt_reused_tokens: u64,
    pub generation_ns: u64,
    pub time_to_first_token_ns: Option<u64>,
    pub decode_ns: Option<u64>,
    pub prompt_tokens_per_second: f64,
    pub decode_tokens_per_second: Option<f64>,
    pub generation_tokens_per_second: f64,
    pub stop_reason: String,
    pub rss_before_bytes: Option<u64>,
    pub rss_after_bytes: Option<u64>,
    pub storage_read_bytes: Option<u64>,
    pub rchar_bytes: Option<u64>,
    pub read_syscalls: Option<u64>,
    pub major_faults: Option<u64>,
    pub minor_faults: Option<u64>,
    pub pss_bytes: Option<u64>,
    pub pss_file_bytes: Option<u64>,
    pub pss_anon_bytes: Option<u64>,
    pub anonymous_bytes: Option<u64>,
    pub swap_bytes: Option<u64>,
    pub token_io: Vec<TokenIo>,
    pub speculative: Option<crate::SpeculativeStats>,
    pub output_token_ids: Vec<u32>,
    /// Generated text for free-output quality evaluation. `None` for reports
    /// produced before this field existed.
    #[serde(default)]
    pub output_text: Option<String>,
    /// Whole-machine CPU utilization during this run, when `/proc/stat` is
    /// available.
    #[serde(default)]
    pub cpu: Option<CpuUtilization>,
    /// Sampled system telemetry (per-core CPU, memory pressure, GPU counters,
    /// storage reads) for this run. Missing sources stay unknown.
    #[serde(default)]
    pub telemetry: Option<crate::telemetry::TelemetrySummary>,
    /// Coarse CPU/GPU concurrency evidence derived from the telemetry summary.
    #[serde(default)]
    pub cooperative: Option<crate::cooperative::CooperativeEvidence>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchmarkReport {
    pub schema_version: u32,
    pub api_version: u32,
    pub profile: String,
    pub model_path: String,
    /// Draft model used for greedy speculative decoding, if any.
    pub draft_model: Option<String>,
    pub draft_tokens: Option<u32>,
    /// Exact resolved plan, including requested/effective field statuses.
    pub plan: RuntimePlan,
    pub prompt: String,
    pub max_tokens: u32,
    pub runs: u32,
    pub warmup_runs: u32,
    pub model_load_ns: u64,
    pub device_id: String,
    pub requested_gpu_layers: Option<u32>,
    /// Native placement readback after model load.
    pub effective_gpu_layers: Option<u32>,
    #[serde(default)]
    pub layer_devices: Vec<String>,
    #[serde(default)]
    pub multi_device_ids: Vec<String>,
    pub gpu_transformer_layers: Option<u32>,
    pub cpu_transformer_layers: Option<u32>,
    pub output_device_type: Option<String>,
    /// Native context readback after session creation. `None` means the
    /// field was not observed, never zero.
    #[serde(default)]
    pub effective_context_tokens: Option<u32>,
    #[serde(default)]
    pub effective_batch_tokens: Option<u32>,
    #[serde(default)]
    pub effective_ubatch_tokens: Option<u32>,
    #[serde(default)]
    pub effective_threads: Option<u32>,
    #[serde(default)]
    pub effective_threads_batch: Option<u32>,
    #[serde(default)]
    pub effective_sequence_max: Option<u32>,
    /// False when the native revision has no KV dtype getter. A forwarded
    /// option is not a verified effective value.
    #[serde(default)]
    pub kv_types_native_readback: Option<bool>,
    /// True only when KV/flash options were actually handed to the native
    /// context for this run.
    #[serde(default)]
    pub kv_options_forwarded: bool,
    /// Native free-memory snapshots for the selected device.
    pub device_memory_free_before_bytes: Option<u64>,
    pub device_memory_free_after_load_bytes: Option<u64>,
    /// Free device memory after warmup contexts were created; includes
    /// backend/compute buffers. Still a point-in-time value, not a peak.
    pub device_memory_free_after_warmup_bytes: Option<u64>,
    pub device_memory_free_after_unload_bytes: Option<u64>,
    /// Native/derived observability snapshots at lifecycle boundaries.
    pub memory_after_warmup: Option<GpuObservability>,
    pub memory_after_generation: Option<GpuObservability>,
    pub memory_after_unload: Option<GpuObservability>,
    /// Staged layer readback after generation, including graph substitutions.
    pub staged_layers: Vec<StagedLayerStatus>,
    pub staging_plan: Option<crate::staging_plan::StagingPlan>,
    pub staging_lifecycle: Option<StagingLifecycleStatus>,
    pub context_create_ns: Vec<u64>,
    /// Measured runs that reused the already-created context instead of
    /// reopening it (and re-staging layers) for every run.
    pub context_reuse_count: u32,
    /// Storage I/O and fault cost of the one-time context setup, including
    /// configured layer staging. Zero when the model is already page-cache hot.
    pub context_setup_read_bytes: Option<u64>,
    pub context_setup_rchar_bytes: Option<u64>,
    pub context_setup_major_faults: Option<u64>,
    pub context_setup_minor_faults: Option<u64>,
    /// Model-mapping residency from `/proc/self/smaps`; `rss` includes shared
    /// file pages, `pss` apportions them. Not RAMforge-controlled residency.
    pub mapping_mapped_bytes: Option<u64>,
    pub mapping_resident_bytes_before: Option<u64>,
    pub mapping_resident_bytes_after_load: Option<u64>,
    pub mapping_resident_bytes_after_generation: Option<u64>,
    pub mapping_pss_bytes_after_generation: Option<u64>,
    pub runs_detail: Vec<BenchmarkRun>,
    pub median_generation_tokens_per_second: f64,
    pub min_generation_tokens_per_second: f64,
    pub max_generation_tokens_per_second: f64,
    pub p25_generation_tokens_per_second: f64,
    pub p75_generation_tokens_per_second: f64,
    pub p95_generation_tokens_per_second: f64,
    pub iqr_generation_tokens_per_second: f64,
    pub median_prompt_tokens_per_second: Option<f64>,
    pub median_decode_tokens_per_second: Option<f64>,
    pub median_time_to_first_token_ns: Option<u64>,
    pub median_context_create_ns: u64,
    /// Median whole-machine CPU busy percentage (basis points) across runs.
    #[serde(default)]
    pub median_cpu_busy_bps: Option<u32>,
    pub condition: String,
    pub limitations: Vec<String>,
    /// Native memory observation captured before unload. Present only when the
    /// service could produce it; never inferred from requested settings.
    #[serde(default)]
    pub memory_observation: Option<crate::memory_intel::RuntimeMemoryObservation>,
}

impl BenchmarkReport {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != BENCHMARK_SCHEMA_VERSION {
            return Err(format!(
                "unsupported benchmark schema {}",
                self.schema_version
            ));
        }
        if self.runs == 0 || self.runs_detail.is_empty() {
            return Err("benchmark has no measured runs".to_string());
        }
        if self.context_create_ns.is_empty() {
            return Err("benchmark has no context-creation measurements".to_string());
        }
        let ordered = self.min_generation_tokens_per_second
            <= self.p25_generation_tokens_per_second
            && self.p25_generation_tokens_per_second <= self.median_generation_tokens_per_second
            && self.median_generation_tokens_per_second <= self.p75_generation_tokens_per_second
            && self.p75_generation_tokens_per_second <= self.p95_generation_tokens_per_second
            && self.p95_generation_tokens_per_second <= self.max_generation_tokens_per_second;
        if !ordered {
            return Err("generation throughput statistics are not ordered".to_string());
        }
        let iqr = self.p75_generation_tokens_per_second - self.p25_generation_tokens_per_second;
        if (iqr - self.iqr_generation_tokens_per_second).abs() > 1e-9 {
            return Err("generation throughput IQR does not match P25/P75".to_string());
        }
        Ok(())
    }

    pub fn to_json(&self) -> Result<serde_json::Value, String> {
        serde_json::to_value(self).map_err(|error| error.to_string())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct BenchmarkConfig {
    pub runs: u32,
    pub warmup_runs: u32,
    pub prompt: String,
    pub max_tokens: u32,
    /// Explicit graph-integrated staged layers (empty = normal execution).
    pub staged_layers: Vec<u32>,
    pub staged_budget_bytes: Option<u64>,
    pub staged_auto: bool,
    pub staged_margin_bytes: u64,
    pub selection_policy: crate::staging_plan::SelectionPolicy,
    pub host_staging_mode: crate::host_staging::HostStagingMode,
    pub read_batching: crate::host_staging::ReadBatching,
    pub pinned_pool_bytes: u64,
    pub storage_concurrency: usize,
    pub storage_max_outstanding_bytes: u64,
    pub draft_model: Option<std::path::PathBuf>,
    pub draft_tokens: u32,
    pub draft_threads: u32,
    /// Adapt the draft length between rounds from measured acceptance.
    pub adaptive_draft_tokens: bool,
    /// Lower bound for adaptive K.
    pub min_draft_tokens: u32,
    /// Reuse the resident KV prefix between requests.
    pub prefix_reuse: bool,
    /// Explicit ordered multi-device IDs (empty = single-device path).
    pub multi_device_ids: Vec<String>,
    pub tensor_split: Option<Vec<f32>>,
    pub split_mode: String,
}

impl Default for BenchmarkConfig {
    fn default() -> Self {
        Self {
            runs: 3,
            warmup_runs: 1,
            prompt: "The capital of France is".to_string(),
            max_tokens: 4,
            staged_layers: Vec::new(),
            staged_budget_bytes: None,
            staged_auto: false,
            staged_margin_bytes: crate::staging_plan::DEFAULT_STAGING_SAFETY_MARGIN_BYTES,
            selection_policy: crate::staging_plan::SelectionPolicy::Ascending,
            host_staging_mode: crate::host_staging::HostStagingMode::Copy,
            read_batching: crate::host_staging::ReadBatching::Coalesced,
            pinned_pool_bytes: 0,
            storage_concurrency: 1,
            storage_max_outstanding_bytes: 0,
            draft_model: None,
            draft_tokens: 4,
            draft_threads: 0,
            adaptive_draft_tokens: false,
            min_draft_tokens: 4,
            prefix_reuse: false,
            multi_device_ids: Vec::new(),
            tensor_split: None,
            split_mode: "layer".to_string(),
        }
    }
}

impl BenchmarkConfig {
    pub fn validate(&self) -> Result<(), String> {
        if !(1..=10).contains(&self.runs) {
            return Err("benchmark runs must be in 1..=10".to_string());
        }
        if self.adaptive_draft_tokens {
            if self.draft_model.is_none() {
                return Err("adaptive draft tokens require a draft model".to_string());
            }
            if self.min_draft_tokens == 0 {
                return Err("minimum draft tokens must be greater than zero".to_string());
            }
            if self.min_draft_tokens > self.draft_tokens {
                return Err(
                    "minimum draft tokens must not exceed the maximum draft tokens".to_string(),
                );
            }
        }
        if !self.multi_device_ids.is_empty() {
            if self.multi_device_ids.len() < 2 {
                return Err("multi-device benchmark requires at least two devices".to_string());
            }
            if let Some(split) = self.tensor_split.as_ref() {
                if split.len() < self.multi_device_ids.len()
                    || split.iter().any(|value| !value.is_finite() || *value < 0.0)
                {
                    return Err(
                        "tensor split must cover every device with finite, non-negative values"
                            .to_string(),
                    );
                }
            }
            crate::multi_gpu::MultiGpuSplitMode::parse(&self.split_mode)?;
        }
        if self.warmup_runs > 3 {
            return Err("benchmark warmup runs must be at most 3".to_string());
        }
        if self.prompt.is_empty() {
            return Err("benchmark prompt is empty".to_string());
        }
        if self.max_tokens > 512 {
            return Err("benchmark max_tokens must be at most 512".to_string());
        }
        Ok(())
    }
}

/// Run bounded repeated generation. Model load is measured once; each measured
/// run creates a fresh context before generating.
pub fn run_benchmark(
    plan: RuntimePlan,
    config: BenchmarkConfig,
) -> Result<BenchmarkReport, ServiceError> {
    config.validate().map_err(ServiceError::Configuration)?;
    let architecture = plan
        .architecture
        .as_ref()
        .and_then(|architecture| architecture.architecture.as_deref())
        .ok_or_else(|| {
            ServiceError::UnsupportedExecution(
                "benchmark plan has no architecture metadata; inference execution eligibility is unestablished"
                    .to_string(),
            )
        })?;
    crate::support::ensure_forgecore_inference_supported(architecture)
        .map_err(ServiceError::UnsupportedExecution)?;
    let profile = format!("{:?}", plan.profile).to_ascii_lowercase();
    let model_path = plan.model_path.clone();
    let plan_snapshot = plan.clone();
    let device_id = plan_snapshot.effective.device_id.clone();
    let requested_gpu_layers = plan_snapshot.requested_gpu_layers;
    let model_path_for_mapping = std::path::PathBuf::from(&plan.model_path);
    let mapping_before = model_mapping_residency(&model_path_for_mapping);
    let free_before = device_free_bytes(&device_id);
    let staging_request = crate::staging_plan::StagingRequest {
        layers: config.staged_layers.clone(),
        budget_bytes: config.staged_budget_bytes,
        auto: config.staged_auto,
        safety_margin_bytes: config.staged_margin_bytes,
    };
    let selection_policy = config.selection_policy;
    let mut service = InferenceService::new(plan)?
        .with_selection_policy(selection_policy)
        .with_host_staging(
            config.host_staging_mode,
            config.read_batching,
            config.pinned_pool_bytes,
        )
        .with_storage_pipeline(
            config.storage_concurrency,
            config.storage_max_outstanding_bytes,
        )
        .with_staging_request(staging_request)
        .with_prefix_reuse(config.prefix_reuse);
    if !config.multi_device_ids.is_empty() {
        service = service.with_multi_device(
            config.multi_device_ids.clone(),
            config.tensor_split.clone(),
            crate::multi_gpu::MultiGpuSplitMode::parse(&config.split_mode)
                .map_err(ServiceError::Configuration)?,
        );
    }
    if let Some(draft_model) = config.draft_model.clone() {
        service = if config.adaptive_draft_tokens {
            service.with_adaptive_speculation(config.min_draft_tokens)
        } else {
            service
        };
        service = service.with_speculative_draft(
            draft_model,
            config.draft_tokens,
            if config.draft_threads == 0 {
                plan_snapshot.effective.threads
            } else {
                config.draft_threads
            },
        );
    }
    let load_started = Instant::now();
    service.load()?;
    let model_load_ns = duration_ns(load_started.elapsed());
    let load_status = service.status();
    let mapping_after_load = model_mapping_residency(&model_path_for_mapping);
    let free_after_load = device_free_bytes(&device_id);
    let options = GenerationOptions {
        prompt: config.prompt.clone(),
        max_tokens: config.max_tokens,
        temperature: 0.0,
        top_k: None,
        top_p: None,
    };
    let cancel = AtomicBool::new(false);
    // Create once and reuse: generation clears only the KV cache. Reopening
    // the context per run would reallocate KV/compute buffers and re-stage
    // configured layers, measuring setup work rather than steady-state decode.
    let mut context_ns = Vec::new();
    let io_before_setup = process_io();
    let (minor_before_setup, major_before_setup) = process_faults();
    let context_started = Instant::now();
    service.ensure_session()?;
    context_ns.push(duration_ns(context_started.elapsed()));
    let io_after_setup = process_io();
    let (minor_after_setup, major_after_setup) = process_faults();
    let counter_delta =
        |before: Option<u64>, after: Option<u64>| Some(after?.saturating_sub(before?));
    let context_setup_read_bytes = counter_delta(
        io_before_setup.as_ref().map(|io| io.read_bytes),
        io_after_setup.as_ref().map(|io| io.read_bytes),
    );
    let context_setup_rchar_bytes = counter_delta(
        io_before_setup.as_ref().map(|io| io.rchar_bytes),
        io_after_setup.as_ref().map(|io| io.rchar_bytes),
    );
    let context_setup_major_faults = counter_delta(major_before_setup, major_after_setup);
    let context_setup_minor_faults = counter_delta(minor_before_setup, minor_after_setup);
    let mut context_reuse_count = 0u32;
    for _ in 0..config.warmup_runs {
        if config.draft_model.is_some() {
            let _ = service.generate_speculative(&options, &cancel, |_| Ok(()))?;
        } else {
            let _ = service.generate(&options, &cancel, |_| Ok(()))?;
        }
        context_reuse_count = context_reuse_count.saturating_add(1);
    }
    let free_after_warmup = device_free_bytes(&device_id);
    let memory_after_warmup = Some(service.memory_observability()?);
    let mut runs = Vec::with_capacity(config.runs as usize);
    for index in 0..config.runs {
        let cpu_before = read_cpu_times();
        let sampler =
            crate::telemetry::TelemetrySampler::start(std::time::Duration::from_millis(50));
        let report = if config.draft_model.is_some() {
            service.generate_speculative(&options, &cancel, |_| Ok(()))?
        } else {
            service.generate(&options, &cancel, |_| Ok(()))?
        };
        context_reuse_count = context_reuse_count.saturating_add(1);
        let cpu_after = read_cpu_times();
        let telemetry = sampler.stop().summary;
        let cooperative = Some(crate::cooperative::assess_cooperative(
            &telemetry,
            report.stats.storage_read_bytes,
        ));
        runs.push(BenchmarkRun {
            index,
            generated_tokens: report.stats.generated_tokens,
            prompt_tokens: report.stats.prompt_tokens,
            prompt_reused_tokens: report.stats.prompt_reused_tokens,
            generation_ns: report.stats.total_generation_ns,
            time_to_first_token_ns: report.stats.time_to_first_token_ns,
            decode_ns: report.stats.decode_ns,
            prompt_tokens_per_second: report.stats.prompt_tokens_per_second,
            decode_tokens_per_second: report.stats.decode_tokens_per_second,
            generation_tokens_per_second: report.stats.generation_tokens_per_second,
            stop_reason: report.stats.stop_reason,
            rss_before_bytes: report.stats.rss_before_bytes,
            rss_after_bytes: report.stats.rss_after_bytes,
            storage_read_bytes: report.stats.storage_read_bytes,
            rchar_bytes: report.stats.rchar_bytes,
            read_syscalls: report.stats.read_syscalls,
            major_faults: report.stats.major_faults,
            minor_faults: report.stats.minor_faults,
            pss_bytes: report.stats.pss_bytes,
            pss_file_bytes: report.stats.pss_file_bytes,
            pss_anon_bytes: report.stats.pss_anon_bytes,
            anonymous_bytes: report.stats.anonymous_bytes,
            swap_bytes: report.stats.swap_bytes,
            token_io: report.stats.token_io,
            speculative: report.speculative,
            output_token_ids: report.token_ids,
            output_text: Some(report.text),
            cpu: match (cpu_before, cpu_after) {
                (Some(before), Some(after)) => cpu_utilization(before, after),
                _ => None,
            },
            telemetry: Some(telemetry),
            cooperative,
        });
    }
    let memory_after_generation = Some(service.memory_observability()?);
    let memory_observation = service.memory_observation().ok();
    let mapping_after_generation = model_mapping_residency(&model_path_for_mapping);
    let status_after_generation = service.status();
    let staged_layers = status_after_generation.staged_layers;
    let staging_plan = status_after_generation.staging_plan;
    let staging_lifecycle = status_after_generation.staging_lifecycle;
    service.unload();
    let free_after_unload = device_free_bytes(&device_id);
    let memory_after_unload = Some(service.memory_observability()?);
    let mut rates: Vec<f64> = runs
        .iter()
        .map(|run| run.generation_tokens_per_second)
        .collect();
    let mut decode_rates: Vec<f64> = runs
        .iter()
        .filter_map(|run| run.decode_tokens_per_second)
        .collect();
    let mut prompt_rates: Vec<f64> = runs
        .iter()
        .map(|run| run.prompt_tokens_per_second)
        .collect();
    let mut ttfts: Vec<u64> = runs
        .iter()
        .filter_map(|run| run.time_to_first_token_ns)
        .collect();
    rates.sort_by(|left, right| left.total_cmp(right));
    decode_rates.sort_by(|left, right| left.total_cmp(right));
    prompt_rates.sort_by(|left, right| left.total_cmp(right));
    ttfts.sort_unstable();
    let median = median_f64(&rates);
    let min = rates.first().copied().unwrap_or(0.0);
    let max = rates.last().copied().unwrap_or(0.0);
    let p25 = percentile_f64(&rates, 1, 4).unwrap_or(median);
    let p75 = percentile_f64(&rates, 3, 4).unwrap_or(median);
    let p95 = percentile_f64(&rates, 95, 100).unwrap_or(max);
    let report = BenchmarkReport {
        schema_version: BENCHMARK_SCHEMA_VERSION,
        api_version: INFERENCE_SERVICE_API_VERSION,
        profile,
        model_path,
        draft_model: config.draft_model.as_ref().map(|path| path.display().to_string()),
        draft_tokens: config.draft_model.as_ref().map(|_| config.draft_tokens),
        plan: plan_snapshot,
        prompt: config.prompt,
        max_tokens: config.max_tokens,
        runs: config.runs,
        warmup_runs: config.warmup_runs,
        model_load_ns,
        device_id,
        requested_gpu_layers,
        effective_gpu_layers: load_status.effective_gpu_layers,
        layer_devices: status_after_generation.layer_devices,
        multi_device_ids: status_after_generation.multi_device_ids,
        gpu_transformer_layers: load_status.gpu_transformer_layers,
        cpu_transformer_layers: load_status.cpu_transformer_layers,
        output_device_type: load_status.output_device_type,
        effective_context_tokens: status_after_generation.effective_context_tokens,
        effective_batch_tokens: status_after_generation.effective_batch_tokens,
        effective_ubatch_tokens: status_after_generation.effective_ubatch_tokens,
        effective_threads: status_after_generation.effective_threads,
        effective_threads_batch: status_after_generation.effective_threads_batch,
        effective_sequence_max: status_after_generation.effective_sequence_max,
        kv_types_native_readback: status_after_generation.kv_types_native_readback,
        kv_options_forwarded: status_after_generation.kv_types_native_readback.is_some(),
        device_memory_free_before_bytes: free_before,
        device_memory_free_after_load_bytes: free_after_load,
        device_memory_free_after_warmup_bytes: free_after_warmup,
        device_memory_free_after_unload_bytes: free_after_unload,
        memory_after_warmup,
        memory_after_generation,
        memory_after_unload,
        staged_layers,
        staging_plan,
        staging_lifecycle,
        median_context_create_ns: median_u64(&mut context_ns.clone()),
        median_cpu_busy_bps: median_optional_u32(
            &runs
                .iter()
                .filter_map(|run| run.cpu.as_ref().map(|cpu| cpu.busy_bps))
                .collect::<Vec<_>>(),
        ),
        context_create_ns: context_ns,
        context_reuse_count,
        context_setup_read_bytes,
        context_setup_rchar_bytes,
        context_setup_major_faults,
        context_setup_minor_faults,
        mapping_mapped_bytes: mapping_after_generation.as_ref().map(|value| value.mapped_bytes),
        mapping_resident_bytes_before: mapping_before.as_ref().map(|value| value.rss_bytes),
        mapping_resident_bytes_after_load: mapping_after_load.as_ref().map(|value| value.rss_bytes),
        mapping_resident_bytes_after_generation: mapping_after_generation
            .as_ref()
            .map(|value| value.rss_bytes),
        mapping_pss_bytes_after_generation: mapping_after_generation
            .as_ref()
            .map(|value| value.pss_bytes),
        median_decode_tokens_per_second: if decode_rates.is_empty() {
            None
        } else {
            Some(median_f64(&decode_rates))
        },
        median_time_to_first_token_ns: if ttfts.is_empty() {
            None
        } else {
            Some(ttfts[ttfts.len() / 2])
        },
        runs_detail: runs,
        median_generation_tokens_per_second: median,
        min_generation_tokens_per_second: min,
        max_generation_tokens_per_second: max,
        p25_generation_tokens_per_second: p25,
        p75_generation_tokens_per_second: p75,
        p95_generation_tokens_per_second: p95,
        iqr_generation_tokens_per_second: (p75 - p25).max(0.0),
        median_prompt_tokens_per_second: if prompt_rates.is_empty() {
            None
        } else {
            Some(median_f64(&prompt_rates))
        },
        condition: "warm-uncontrolled".to_string(),
        limitations: vec![
            "Single-machine warm observation; no cold-cache claim.".to_string(),
            "Model load is measured once and excluded from generation rate.".to_string(),
            "The context is created once before warmup and reused; generation clears only the KV cache."
                .to_string(),
            "Context creation is measured once and included in no generation rate.".to_string(),
            "Storage read bytes come from /proc/self/io and include prompt processing plus decode; page-cache hits are not storage reads."
                .to_string(),
            "No GPU or synthetic throughput is claimed.".to_string(),
        ],
        memory_observation,
    };
    report.validate().map_err(ServiceError::Configuration)?;
    Ok(report)
}

fn duration_ns(duration: Duration) -> u64 {
    u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX)
}

#[derive(Debug, Clone, Copy, Default)]
struct CpuTimes {
    user: u64,
    nice: u64,
    system: u64,
    idle: u64,
    iowait: u64,
    irq: u64,
    softirq: u64,
    steal: u64,
}

impl CpuTimes {
    fn total(self) -> u64 {
        self.user
            .saturating_add(self.nice)
            .saturating_add(self.system)
            .saturating_add(self.idle)
            .saturating_add(self.iowait)
            .saturating_add(self.irq)
            .saturating_add(self.softirq)
            .saturating_add(self.steal)
    }
}

fn read_cpu_times() -> Option<CpuTimes> {
    let text = std::fs::read_to_string("/proc/stat").ok()?;
    parse_cpu_times(&text)
}

fn parse_cpu_times(text: &str) -> Option<CpuTimes> {
    let line = text.lines().find(|line| line.starts_with("cpu "))?;
    let values: Vec<u64> = line
        .split_whitespace()
        .skip(1)
        .filter_map(|value| value.parse().ok())
        .collect();
    if values.len() < 8 {
        return None;
    }
    Some(CpuTimes {
        user: values[0],
        nice: values[1],
        system: values[2],
        idle: values[3],
        iowait: values[4],
        irq: values[5],
        softirq: values[6],
        steal: values[7],
    })
}

fn cpu_utilization(before: CpuTimes, after: CpuTimes) -> Option<CpuUtilization> {
    let total = after.total().checked_sub(before.total())?;
    if total == 0 {
        return None;
    }
    let delta = |a: u64, b: u64| b.saturating_sub(a);
    let user = delta(before.user, after.user) + delta(before.nice, after.nice);
    let system = delta(before.system, after.system)
        + delta(before.irq, after.irq)
        + delta(before.softirq, after.softirq);
    let idle = delta(before.idle, after.idle);
    let iowait = delta(before.iowait, after.iowait);
    let busy = total.saturating_sub(idle).saturating_sub(iowait);
    let bps = |value: u64| ((value.saturating_mul(10_000)) / total) as u32;
    Some(CpuUtilization {
        busy_bps: bps(busy),
        user_bps: bps(user),
        system_bps: bps(system),
        iowait_bps: bps(iowait),
        idle_bps: bps(idle),
    })
}

fn median_optional_u32(values: &[u32]) -> Option<u32> {
    if values.is_empty() {
        return None;
    }
    let mut values = values.to_vec();
    values.sort_unstable();
    let len = values.len();
    Some(if len.is_multiple_of(2) {
        let low = values[len / 2 - 1];
        let high = values[len / 2];
        low / 2 + high / 2 + (low % 2 + high % 2) / 2
    } else {
        values[len / 2]
    })
}

fn median_f64(sorted: &[f64]) -> f64 {
    match sorted.len() {
        0 => 0.0,
        len if len.is_multiple_of(2) => (sorted[len / 2 - 1] + sorted[len / 2]) / 2.0,
        len => sorted[len / 2],
    }
}

fn device_free_bytes(device_id: &str) -> Option<u64> {
    if device_id == "cpu" {
        return None;
    }
    crate::DeviceRegistry::discover()
        .devices()
        .iter()
        .find(|device| device.id.as_str() == device_id)
        .and_then(|device| device.memory_free.bytes())
}

fn percentile_f64(sorted: &[f64], numerator: usize, denominator: usize) -> Option<f64> {
    if sorted.is_empty() || denominator == 0 {
        return None;
    }
    sorted
        .get(sorted.len().saturating_mul(numerator) / denominator)
        .copied()
}

fn median_u64(values: &mut [u64]) -> u64 {
    if values.is_empty() {
        return 0;
    }
    values.sort_unstable();
    let len = values.len();
    if len.is_multiple_of(2) {
        let low = values[len / 2 - 1];
        let high = values[len / 2];
        low / 2 + high / 2 + (low % 2 + high % 2) / 2
    } else {
        values[len / 2]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn benchmark_config_is_bounded() {
        assert!(BenchmarkConfig {
            runs: 0,
            warmup_runs: 0,
            prompt: "x".to_string(),
            max_tokens: 1,
            staged_layers: Vec::new(),
            staged_budget_bytes: None,
            staged_auto: false,
            staged_margin_bytes: crate::staging_plan::DEFAULT_STAGING_SAFETY_MARGIN_BYTES,
            selection_policy: crate::staging_plan::SelectionPolicy::Ascending,
            host_staging_mode: crate::host_staging::HostStagingMode::Copy,
            read_batching: crate::host_staging::ReadBatching::Coalesced,
            pinned_pool_bytes: 0,
            storage_concurrency: 1,
            storage_max_outstanding_bytes: 0,
            draft_model: None,
            draft_tokens: 4,
            draft_threads: 0,
            adaptive_draft_tokens: false,
            min_draft_tokens: 4,
            prefix_reuse: false,
            multi_device_ids: Vec::new(),
            tensor_split: None,
            split_mode: "layer".to_string(),
        }
        .validate()
        .is_err());
        assert!(BenchmarkConfig {
            runs: 1,
            warmup_runs: 4,
            prompt: "x".to_string(),
            max_tokens: 1,
            staged_layers: Vec::new(),
            staged_budget_bytes: None,
            staged_auto: false,
            staged_margin_bytes: crate::staging_plan::DEFAULT_STAGING_SAFETY_MARGIN_BYTES,
            selection_policy: crate::staging_plan::SelectionPolicy::Ascending,
            host_staging_mode: crate::host_staging::HostStagingMode::Copy,
            read_batching: crate::host_staging::ReadBatching::Coalesced,
            pinned_pool_bytes: 0,
            storage_concurrency: 1,
            storage_max_outstanding_bytes: 0,
            draft_model: None,
            draft_tokens: 4,
            draft_threads: 0,
            adaptive_draft_tokens: false,
            min_draft_tokens: 4,
            prefix_reuse: false,
            multi_device_ids: Vec::new(),
            tensor_split: None,
            split_mode: "layer".to_string(),
        }
        .validate()
        .is_err());
        assert!(BenchmarkConfig::default().validate().is_ok());
    }

    #[test]
    fn multi_device_configuration_is_validated() {
        let one = BenchmarkConfig {
            multi_device_ids: vec!["a".to_string()],
            ..BenchmarkConfig::default()
        };
        assert!(one.validate().is_err());

        let short_split = BenchmarkConfig {
            multi_device_ids: vec!["a".to_string(), "b".to_string()],
            tensor_split: Some(vec![1.0]),
            ..BenchmarkConfig::default()
        };
        assert!(short_split.validate().is_err());

        let bad_mode = BenchmarkConfig {
            multi_device_ids: vec!["a".to_string(), "b".to_string()],
            split_mode: "magic".to_string(),
            ..BenchmarkConfig::default()
        };
        assert!(bad_mode.validate().is_err());

        let valid = BenchmarkConfig {
            multi_device_ids: vec!["a".to_string(), "b".to_string()],
            tensor_split: Some(vec![0.25, 0.75]),
            ..BenchmarkConfig::default()
        };
        assert!(valid.validate().is_ok());
    }

    #[test]
    fn median_handles_empty_and_ordered_values() {
        assert_eq!(median_f64(&[]), 0.0);
        assert_eq!(median_f64(&[1.0, 2.0, 3.0]), 2.0);
        assert_eq!(median_f64(&[1.0, 2.0, 3.0, 4.0]), 2.5);
        assert_eq!(median_u64(&mut []), 0);
        assert_eq!(median_u64(&mut [3, 1, 2]), 2);
        assert_eq!(median_u64(&mut [4, 1, 3, 2]), 2);
        assert_eq!(median_u64(&mut [1, 4]), 2);
    }

    #[test]
    fn nearest_rank_percentiles_are_ordered_and_handle_small_samples() {
        let values = [96.17, 102.43, 102.80, 102.98, 103.02];
        assert_eq!(percentile_f64(&values, 1, 4), Some(102.43));
        assert_eq!(percentile_f64(&values, 3, 4), Some(102.98));
        assert_eq!(percentile_f64(&values, 95, 100), Some(103.02));
        assert_eq!(percentile_f64(&[7.0], 1, 4), Some(7.0));
        assert_eq!(percentile_f64(&[7.0], 3, 4), Some(7.0));
        assert_eq!(percentile_f64(&[], 1, 4), None);
    }
    #[test]
    fn cpu_utilization_is_derived_from_proc_stat_deltas() {
        let before = parse_cpu_times("cpu  100 0 50 800 50 0 0 0 0 0\n").unwrap();
        let after = parse_cpu_times("cpu  200 0 100 900 100 0 0 0 0 0\n").unwrap();
        let utilization = cpu_utilization(before, after).unwrap();
        assert_eq!(utilization.user_bps, 3_333);
        assert_eq!(utilization.system_bps, 1_666);
        assert_eq!(utilization.iowait_bps, 1_666);
        assert_eq!(utilization.busy_bps, 5_000);
    }

    #[test]
    fn missing_or_malformed_cpu_stat_is_not_invented() {
        assert!(parse_cpu_times("intr 1 2 3\n").is_none());
        assert!(parse_cpu_times("cpu 1 2\n").is_none());
    }
}
