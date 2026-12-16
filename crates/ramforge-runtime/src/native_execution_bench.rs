//! Real native-execution integration benchmark/diagnostics.
//!
//! Runs actual `InferenceService` generation with:
//! - an asynchronous R11.3 expert-boundary bridge installed on the native
//!   context;
//! - actual native routed-expert demand callbacks driving the expert cache;
//! - optional explicit static expert placement whose native consume counters
//!   prove selected-slice consumption;
//! - R11.6 native KV state snapshot storage/restore sharing the same
//!   `SharedMemoryBudget`;
//! - cancellation and injected-demand-failure cleanup checks;
//! - full offload/paths cleanup and zero-residue accounting.
//!
//! Native `MUL_MAT_ID` consumes streamed expert slices only for statically
//! bound slices; unbound live demand is cache residency/observation plus native
//! model-storage fallback. No dense weight streaming, dynamic per-layer
//! binding, paged KV attention or VRAM transfer is claimed.

use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Instant;

use ramforge_core::discover_model_set;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::async_streaming::{AsyncStreamingConfig, AsyncStreamingStats};
use crate::expert_boundary::{
    ExpertBoundaryBridge, ExpertBoundaryError, ExpertBoundaryStats, StaticExpertPlacementReport,
};
use crate::expert_cache::{
    ExpertCacheCloseReport, ExpertCacheConfig, ExpertCacheError, PrefetchConfig,
};
use crate::inference_service::{GenerationOptions, InferenceService, ServiceError, ServiceState};
use crate::native_kv_state::{
    NativeKvStateAccountingCheck, NativeKvStateCache, NativeKvStateConfig, NativeKvStateError,
    NativeKvStateShutdownReport, NativeKvStateStats,
};
use crate::shared_budget::{SharedBudgetError, SharedBudgetSnapshot, SharedMemoryBudget};
use crate::weight_streaming::WeightStreamingError;
use crate::{
    collect_machine_profile, model_requirements, CustomRuntimeRequest, ExpertBindingInfo,
    ExpertLifecycleState, ExpertPlacement, ExpertRoutingObservation, ExpertRoutingOptions,
    MachineProfileConfig, ModelRequirementConfig, RuntimePlan, RuntimeProfileKind,
};

pub const NATIVE_EXECUTION_BENCH_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Error)]
pub enum NativeExecutionBenchError {
    #[error(transparent)]
    Service(#[from] ServiceError),
    #[error(transparent)]
    ExpertBoundary(#[from] ExpertBoundaryError),
    #[error(transparent)]
    ExpertCache(#[from] ExpertCacheError),
    #[error(transparent)]
    NativeKvState(#[from] NativeKvStateError),
    #[error(transparent)]
    Budget(#[from] SharedBudgetError),
    #[error(transparent)]
    WeightStreaming(#[from] WeightStreamingError),
    #[error("model/gguf error: {0}")]
    Model(String),
    #[error("invalid native execution benchmark input: {0}")]
    InvalidInput(String),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeExecutionBenchmarkInput {
    pub model_path: String,
    pub prompt: String,
    pub context: u32,
    pub batch_tokens: u32,
    pub threads: u32,
    pub max_tokens: u32,
    /// Shared budget total for expert weights/staging and native KV snapshots.
    pub budget_bytes: u64,
    pub expert_cache: ExpertCacheConfig,
    pub async_config: AsyncStreamingConfig,
    pub kv_cache: NativeKvStateConfig,
    /// Bind this many actual baseline-routed experts for the first observed MoE
    /// layer. Zero disables static placement.
    pub static_experts_per_layer: u32,
    /// Optional injected-demand failure layer for cleanup validation.
    pub failure_layer: Option<u32>,
    pub no_repack: bool,
    pub no_prefetch: bool,
}

impl Default for NativeExecutionBenchmarkInput {
    fn default() -> Self {
        Self {
            model_path: String::new(),
            prompt: "The capital of France is".to_string(),
            context: 256,
            batch_tokens: 64,
            threads: 4,
            max_tokens: 1,
            budget_bytes: 1024 * 1024 * 1024,
            expert_cache: ExpertCacheConfig {
                weight: crate::weight_streaming::WeightStreamingConfig {
                    resident_capacity_bytes: 256 * 1024 * 1024,
                    staging_bytes: 8 * 1024 * 1024,
                },
                prefetch: PrefetchConfig::demand_only(),
            },
            async_config: AsyncStreamingConfig {
                worker_count: 2,
                queue_capacity: 64,
            },
            kv_cache: NativeKvStateConfig {
                max_bytes: 32 * 1024 * 1024,
                max_entries: 4,
                max_snapshot_bytes: 16 * 1024 * 1024,
                min_prefix_tokens: 1,
                ..NativeKvStateConfig::default()
            },
            static_experts_per_layer: 2,
            failure_layer: Some(2),
            no_repack: true,
            no_prefetch: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NativeExecutionGenerationSummary {
    pub text: String,
    pub token_ids: Vec<u32>,
    pub prompt_tokens: u64,
    pub prompt_reused_tokens: u64,
    pub generated_tokens: u64,
    pub prompt_processing_ns: u64,
    pub time_to_first_token_ns: Option<u64>,
    pub decode_ns: Option<u64>,
    pub total_generation_ns: u64,
    pub generation_tokens_per_second: f64,
    pub decode_tokens_per_second: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeExecutionLifecycleSummary {
    pub observer_installed: bool,
    pub active_windows: u32,
    pub demand_windows: u64,
    pub completed_windows: u64,
    pub failed_windows: u64,
    pub cancelled_windows: u64,
    pub aborted_executions: u64,
}

impl From<&ExpertLifecycleState> for NativeExecutionLifecycleSummary {
    fn from(state: &ExpertLifecycleState) -> Self {
        Self {
            observer_installed: state.observer_installed,
            active_windows: state.active_windows,
            demand_windows: state.demand_windows,
            completed_windows: state.completed_windows,
            failed_windows: state.failed_windows,
            cancelled_windows: state.cancelled_windows,
            aborted_executions: state.aborted_executions,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeExecutionBindingSummary {
    pub tensor_name: String,
    pub layer: u32,
    pub expert: u32,
    pub bytes: u64,
    pub binding_generation: u64,
    pub consume_count: u64,
    pub bound: bool,
    pub effective_placement: String,
}

fn binding_summaries(bindings: Vec<ExpertBindingInfo>) -> Vec<NativeExecutionBindingSummary> {
    bindings
        .into_iter()
        .map(|binding| NativeExecutionBindingSummary {
            tensor_name: binding.tensor_name,
            layer: binding.layer,
            expert: binding.expert,
            bytes: binding.bytes,
            binding_generation: binding.binding_generation,
            consume_count: binding.consume_count,
            bound: binding.bound,
            effective_placement: match binding.effective_placement {
                ExpertPlacement::HostBoundSlab => "host-bound-slab".to_string(),
                ExpertPlacement::ModelStorage => "model-storage".to_string(),
            },
        })
        .collect()
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NativeExecutionRunSummary {
    pub generation: NativeExecutionGenerationSummary,
    pub boundary_stats: ExpertBoundaryStats,
    pub async_stats: Option<AsyncStreamingStats>,
    pub lifecycle: Option<NativeExecutionLifecycleSummary>,
    pub kv_cache_stats: NativeKvStateStats,
    pub bindings: Vec<NativeExecutionBindingSummary>,
    pub static_placement: Option<StaticExpertPlacementReport>,
    pub budget: SharedBudgetSnapshot,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeExecutionCancellationSummary {
    pub returned_cancelled: bool,
    pub boundary_stats: ExpertBoundaryStats,
    pub lifecycle: Option<NativeExecutionLifecycleSummary>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeExecutionFailureSummary {
    pub injected_layer: u32,
    pub error: String,
    pub service_state_after_failure: String,
    pub boundary_stats: ExpertBoundaryStats,
    pub lifecycle: Option<NativeExecutionLifecycleSummary>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NativeExecutionBenchmarkReport {
    pub schema_version: u32,
    pub input: NativeExecutionBenchmarkInput,
    pub model_id: String,
    pub expert_count: u32,
    pub expert_used_count: Option<u32>,
    pub moe_layer_count: usize,
    pub baseline_generation: NativeExecutionGenerationSummary,
    pub baseline_routing_observations: usize,
    pub baseline_complete_decode_observations: u64,
    pub selected_static_layer: Option<u32>,
    pub selected_static_experts: Vec<u32>,
    pub routing_selection_complete_for_token: Option<bool>,
    pub first_run: NativeExecutionRunSummary,
    pub second_run: NativeExecutionRunSummary,
    pub cancellation: NativeExecutionCancellationSummary,
    pub failure: Option<NativeExecutionFailureSummary>,
    pub expert_close: ExpertCacheCloseReport,
    pub kv_shutdown: NativeKvStateShutdownReport,
    pub kv_accounting_before_shutdown: NativeKvStateAccountingCheck,
    pub kv_accounting_after_shutdown: NativeKvStateAccountingCheck,
    pub budget_before_cleanup: SharedBudgetSnapshot,
    pub budget_after_cleanup: SharedBudgetSnapshot,
    pub verification_passed: bool,
    pub verification_notes: Vec<String>,
    pub failure_events: Vec<String>,
    pub wall_ns: u64,
    pub notes: Vec<String>,
}

fn elapsed_ns(started: Instant) -> u64 {
    started.elapsed().as_nanos().min(u64::MAX as u128) as u64
}

fn generation_summary(
    report: &crate::inference_service::GenerationReport,
) -> NativeExecutionGenerationSummary {
    let stats = &report.stats;
    NativeExecutionGenerationSummary {
        text: report.text.clone(),
        token_ids: report.token_ids.clone(),
        prompt_tokens: stats.prompt_tokens,
        prompt_reused_tokens: stats.prompt_reused_tokens,
        generated_tokens: stats.generated_tokens,
        prompt_processing_ns: stats.prompt_processing_ns,
        time_to_first_token_ns: stats.time_to_first_token_ns,
        decode_ns: stats.decode_ns,
        total_generation_ns: stats.total_generation_ns,
        generation_tokens_per_second: stats.generation_tokens_per_second,
        decode_tokens_per_second: stats.decode_tokens_per_second,
    }
}

fn build_service(
    path: &Path,
    input: &NativeExecutionBenchmarkInput,
    routing: Option<ExpertRoutingOptions>,
) -> Result<InferenceService, NativeExecutionBenchError> {
    let model_set = discover_model_set(path)
        .map_err(|error| NativeExecutionBenchError::Model(error.to_string()))?;
    let gguf = model_set.merged_model();
    let batch_tokens = input.batch_tokens.min(input.context).max(1);
    let requirements = model_requirements(
        &gguf,
        ModelRequirementConfig {
            context_tokens: input.context,
            batch_tokens,
            kv_bytes_per_element: 2,
        },
    );
    let machine = collect_machine_profile(&MachineProfileConfig {
        model_path: Some(path.to_path_buf()),
        ram_budget_bytes: Some(input.budget_bytes),
        ..MachineProfileConfig::default()
    });
    let plan = RuntimePlan::resolve(
        &machine,
        &requirements,
        path.to_string_lossy().as_ref(),
        RuntimeProfileKind::Custom,
        &CustomRuntimeRequest {
            context_tokens: Some(input.context),
            batch_tokens: Some(batch_tokens),
            threads: Some(input.threads),
            load_mode: Some(if input.no_prefetch {
                "mmap-no-prefetch".to_string()
            } else {
                "mmap".to_string()
            }),
            no_repack: Some(input.no_repack),
            device: Some("cpu".to_string()),
            gpu_layers: Some(0),
        },
    )
    .map_err(NativeExecutionBenchError::Model)?;
    let mut service = InferenceService::new(plan)?;
    if let Some(options) = routing {
        service = service.with_routing_observation(options);
    }
    Ok(service)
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

fn select_static_experts(
    observations: &[ExpertRoutingObservation],
    count: u32,
) -> Option<(u32, Vec<u32>, bool)> {
    if count == 0 {
        return None;
    }
    for observation in observations {
        let Some(layer) = observation
            .layer
            .and_then(|layer| u32::try_from(layer).ok())
        else {
            continue;
        };
        if observation.selected_experts.is_empty() {
            continue;
        }
        let mut experts = observation.selected_experts.clone();
        experts.sort_unstable();
        experts.dedup();
        experts.truncate(count as usize);
        if !experts.is_empty() {
            return Some((layer, experts, observation.complete_for_token));
        }
    }
    None
}

pub fn run_native_execution_benchmark(
    input: &NativeExecutionBenchmarkInput,
) -> Result<NativeExecutionBenchmarkReport, NativeExecutionBenchError> {
    if input.model_path.trim().is_empty() {
        return Err(NativeExecutionBenchError::InvalidInput(
            "model_path is required".to_string(),
        ));
    }
    if input.prompt.trim().is_empty() {
        return Err(NativeExecutionBenchError::InvalidInput(
            "prompt is empty".to_string(),
        ));
    }
    if input.context == 0 || input.batch_tokens == 0 || input.threads == 0 {
        return Err(NativeExecutionBenchError::InvalidInput(
            "context, batch_tokens and threads must be positive".to_string(),
        ));
    }
    if input.budget_bytes == 0 {
        return Err(NativeExecutionBenchError::InvalidInput(
            "budget_bytes must be positive".to_string(),
        ));
    }
    input.expert_cache.validate()?;
    input.async_config.validate()?;
    input.kv_cache.validate()?;
    if input.kv_cache.max_bytes > input.budget_bytes {
        return Err(NativeExecutionBenchError::InvalidInput(
            "kv_cache.max_bytes cannot exceed shared budget_bytes".to_string(),
        ));
    }
    let path = std::path::PathBuf::from(&input.model_path);
    let model_set = discover_model_set(&path)
        .map_err(|error| NativeExecutionBenchError::Model(error.to_string()))?;
    let gguf = model_set.merged_model();
    let info = gguf.info();
    let expert_count = info.expert_count.ok_or_else(|| {
        NativeExecutionBenchError::InvalidInput(
            "model is not a MoE model (expert_count metadata missing)".to_string(),
        )
    })?;
    let expert_count_u32 = u32::try_from(expert_count)
        .map_err(|_| NativeExecutionBenchError::InvalidInput("expert_count exceeds u32".into()))?;
    let expert_used_count = info
        .expert_used_count
        .map(|value| {
            u32::try_from(value).map_err(|_| {
                NativeExecutionBenchError::InvalidInput("expert_used_count exceeds u32".into())
            })
        })
        .transpose()?;
    let routing_options = ExpertRoutingOptions {
        max_observations: 4096,
        expert_count: expert_count_u32,
        expert_used_count: expert_used_count.unwrap_or(1),
    };

    forge_core::model::set_log_quiet(true);
    let wall_started = Instant::now();
    let mut failure_events = Vec::new();

    // Baseline: real InferenceService generation with routing observation and
    // no expert boundary or native KV cache.
    let mut baseline_service = build_service(&path, input, Some(routing_options))?;
    baseline_service.load()?;
    baseline_service.create_session()?;
    let cancel = AtomicBool::new(false);
    let baseline_report = baseline_service.generate(
        &generation_options(&input.prompt, input.max_tokens),
        &cancel,
        |_| Ok(()),
    )?;
    let baseline_generation = generation_summary(&baseline_report);
    let baseline_observations = baseline_service.routing_observations();
    let baseline_routing_summary = baseline_service.routing_summary();
    let baseline_routing_count = baseline_observations.len();
    let baseline_complete_decode_observations = baseline_routing_summary
        .map(|summary| summary.complete_decode_observations)
        .unwrap_or(0);
    baseline_service.unload();
    drop(baseline_service);

    let mut selected_static_layer = None;
    let mut selected_static_experts = Vec::new();
    let mut routing_selection_complete = None;
    if input.static_experts_per_layer > 0 {
        if let Some((layer, experts, complete)) =
            select_static_experts(&baseline_observations, input.static_experts_per_layer)
        {
            selected_static_layer = Some(layer);
            selected_static_experts = experts;
            routing_selection_complete = Some(complete);
        } else {
            failure_events.push(
                "static expert placement requested but baseline routing produced no observation"
                    .to_string(),
            );
        }
    }

    // Shared budget and caches: R11.3 async expert cache + R11.6 native KV
    // state cache share the same MemoryBudget.
    let budget = Arc::new(SharedMemoryBudget::new(input.budget_bytes)?);
    let bridge = Arc::new(ExpertBoundaryBridge::new_async_with_budget(
        &path,
        input.expert_cache,
        input.async_config,
        Arc::clone(&budget),
    )?);
    let catalog = bridge.manager().catalog();
    let model_id = catalog.model_id.clone();
    let moe_layer_count = catalog.moe_layer_count;
    let kv_cache = Arc::new(NativeKvStateCache::new(
        input.kv_cache.clone(),
        Arc::clone(&budget),
    )?);
    if let Some(layer) = input.failure_layer {
        if bridge.manager().catalog().layer(layer).is_none() {
            return Err(NativeExecutionBenchError::InvalidInput(format!(
                "failure_layer {layer} is not a routed-expert layer in this model"
            )));
        }
    }

    // First integrated run: real generation with async expert boundary, KV
    // snapshot creation, optional static placement.
    let mut first_service = build_service(&path, input, None)?
        .with_expert_boundary(Arc::clone(&bridge))
        .with_native_kv_state_cache(Arc::clone(&kv_cache));
    first_service.load()?;
    first_service.create_session()?;
    let first_placement = if let Some(layer) = selected_static_layer {
        Some(first_service.bind_static_experts(layer, &selected_static_experts)?)
    } else {
        None
    };
    let first_generation_report = first_service.generate(
        &generation_options(&input.prompt, input.max_tokens),
        &cancel,
        |_| Ok(()),
    )?;
    let first_bindings = binding_summaries(first_service.expert_bindings()?);
    let first_lifecycle = first_service
        .expert_lifecycle_state()
        .ok()
        .map(|state| NativeExecutionLifecycleSummary::from(&state));
    let first_run = NativeExecutionRunSummary {
        generation: generation_summary(&first_generation_report),
        boundary_stats: bridge.stats(),
        async_stats: bridge.async_streaming_stats(),
        lifecycle: first_lifecycle,
        kv_cache_stats: kv_cache.stats()?,
        bindings: first_bindings,
        static_placement: first_placement,
        budget: budget.snapshot()?,
    };
    first_service.unload();
    drop(first_service);

    // Second integrated run in a fresh model/context: native KV snapshot
    // restore and expert cache reuse under the same shared budget.
    let mut second_service = build_service(&path, input, None)?
        .with_expert_boundary(Arc::clone(&bridge))
        .with_native_kv_state_cache(Arc::clone(&kv_cache));
    second_service.load()?;
    second_service.create_session()?;
    let second_placement = if let Some(layer) = selected_static_layer {
        Some(second_service.bind_static_experts(layer, &selected_static_experts)?)
    } else {
        None
    };
    let second_generation_report = second_service.generate(
        &generation_options(&input.prompt, input.max_tokens),
        &cancel,
        |_| Ok(()),
    )?;
    let second_bindings = binding_summaries(second_service.expert_bindings()?);
    let second_lifecycle = second_service
        .expert_lifecycle_state()
        .ok()
        .map(|state| NativeExecutionLifecycleSummary::from(&state));
    let second_run = NativeExecutionRunSummary {
        generation: generation_summary(&second_generation_report),
        boundary_stats: bridge.stats(),
        async_stats: bridge.async_streaming_stats(),
        lifecycle: second_lifecycle,
        kv_cache_stats: kv_cache.stats()?,
        bindings: second_bindings,
        static_placement: second_placement,
        budget: budget.snapshot()?,
    };

    // Cooperative cancellation between native decode steps: prompt prefill
    // completes, cancellation is observed before sampling, and all windows
    // must be released.
    let cancel_true = AtomicBool::new(true);
    let cancel_result =
        second_service.generate(&generation_options(&input.prompt, 1), &cancel_true, |_| {
            Ok(())
        });
    let cancellation = NativeExecutionCancellationSummary {
        returned_cancelled: matches!(cancel_result, Err(ServiceError::Cancelled)),
        boundary_stats: bridge.stats(),
        lifecycle: second_service
            .expert_lifecycle_state()
            .ok()
            .map(|state| NativeExecutionLifecycleSummary::from(&state)),
    };

    // Injected native demand failure cleanup.
    let failure = if let Some(layer) = input.failure_layer {
        let stats_before = bridge.stats();
        bridge.set_injected_demand_failure(Some(layer))?;
        let failure_result =
            second_service.generate(&generation_options(&input.prompt, 1), &cancel, |_| Ok(()));
        let error = failure_result
            .err()
            .map(|error| error.to_string())
            .unwrap_or_else(|| "injected demand failure did not abort decode".to_string());
        bridge.set_injected_demand_failure(None)?;
        let stats_after = bridge.stats();
        let failure_summary = NativeExecutionFailureSummary {
            injected_layer: layer,
            error,
            service_state_after_failure: format!("{:?}", second_service.state()),
            boundary_stats: stats_after.clone(),
            lifecycle: second_service
                .expert_lifecycle_state()
                .ok()
                .map(|state| NativeExecutionLifecycleSummary::from(&state)),
        };
        if stats_after.demand_failures <= stats_before.demand_failures {
            failure_events
                .push("injected demand failure did not increment demand_failures".to_string());
        }
        if stats_after.active_windows != 0
            || failure_summary
                .lifecycle
                .as_ref()
                .is_some_and(|lifecycle| lifecycle.active_windows != 0)
        {
            failure_events.push("injected failure left active expert windows".to_string());
        }
        if !failure_summary.error.contains("injected RAMforge") {
            failure_events.push(format!(
                "injected failure returned unexpected error: {}",
                failure_summary.error
            ));
        }
        if second_service.state() != ServiceState::Ready {
            failure_events.push(format!(
                "service state after injected failure was {:?}, expected Ready",
                second_service.state()
            ));
        }
        Some(failure_summary)
    } else {
        None
    };
    second_service.unload();
    drop(second_service);

    let kv_accounting_before_shutdown = kv_cache.verify_accounting()?;
    let budget_before_cleanup = budget.snapshot()?;
    let expert_close = bridge.close()?;
    let kv_shutdown = kv_cache.shutdown()?;
    let kv_accounting_after_shutdown = kv_cache.verify_accounting()?;
    let budget_after_cleanup = budget.snapshot()?;

    // Verification checks.
    if baseline_generation.token_ids != first_run.generation.token_ids {
        failure_events.push(format!(
            "first integrated tokens differ from baseline: baseline={:?} integrated={:?}",
            baseline_generation.token_ids, first_run.generation.token_ids
        ));
    }
    if baseline_generation.token_ids != second_run.generation.token_ids {
        failure_events.push(format!(
            "second integrated tokens differ from baseline: baseline={:?} integrated={:?}",
            baseline_generation.token_ids, second_run.generation.token_ids
        ));
    }
    if first_run.boundary_stats.demand_requests == 0
        || first_run.boundary_stats.demand_successes == 0
        || first_run.boundary_stats.demand_failures != 0
        || first_run.boundary_stats.active_windows != 0
    {
        failure_events.push(format!(
            "first run expert boundary stats unexpected: {:?}",
            first_run.boundary_stats
        ));
    }
    match first_run.async_stats.as_ref() {
        Some(stats)
            if stats.completed_loads > 0
                && stats.failed == 0
                && stats.worker_panics == 0
                && stats.worker_count == input.async_config.worker_count =>
        {
            if first_run.boundary_stats.async_demand_windows == 0
                || first_run.boundary_stats.async_requests == 0
            {
                failure_events.push(
                    "async bridge stats did not record async demand windows/requests".to_string(),
                );
            }
        }
        other => failure_events.push(format!(
            "async runtime did not report completed loads: {other:?}"
        )),
    }
    if first_run.kv_cache_stats.stores_succeeded == 0 || first_run.kv_cache_stats.entries == 0 {
        failure_events.push("first integrated run did not store a native KV snapshot".to_string());
    }
    if second_run.generation.prompt_reused_tokens == 0 {
        failure_events.push("second integrated run did not restore a native KV prefix".to_string());
    }
    if second_run.kv_cache_stats.restores_succeeded == 0 {
        failure_events.push("native KV cache did not record a successful restore".to_string());
    }
    if second_run.boundary_stats.active_windows != 0
        || second_run
            .lifecycle
            .as_ref()
            .is_some_and(|lifecycle| lifecycle.active_windows != 0)
    {
        failure_events.push("second run left active expert windows".to_string());
    }
    if selected_static_layer.is_some() {
        let first_consumed = first_run
            .bindings
            .iter()
            .filter(|binding| binding.consume_count > 0)
            .count();
        if first_run.bindings.is_empty() || first_consumed != first_run.bindings.len() {
            failure_events.push(format!(
                "static bindings were not all consumed by native execution: {} of {}",
                first_consumed,
                first_run.bindings.len()
            ));
        }
        if let Some(placement) = first_run.static_placement.as_ref() {
            if placement.native_copied_bytes == 0 || placement.native_slab_bytes == 0 {
                failure_events.push("static placement copied zero bytes".to_string());
            }
        } else {
            failure_events.push("static placement missing in first run".to_string());
        }
        // The second run restores the KV prefix and decodes only the final
        // prompt token, so first-token-routed static experts are not guaranteed
        // to be selected again. Binding presence is required; the first run
        // proves native consumption for the selected slices.
        if second_run.bindings.is_empty() {
            failure_events
                .push("second-run static placement produced no native bindings".to_string());
        }
    }
    if !cancellation.returned_cancelled {
        failure_events.push("cooperative cancellation did not return Cancelled".to_string());
    }
    if cancellation.boundary_stats.active_windows != 0
        || cancellation
            .lifecycle
            .as_ref()
            .is_some_and(|lifecycle| lifecycle.active_windows != 0)
    {
        failure_events.push("cancellation left active expert windows".to_string());
    }
    if !kv_accounting_before_shutdown.ok {
        failure_events.push(format!(
            "native KV accounting issues before shutdown: {:?}",
            kv_accounting_before_shutdown.issues
        ));
    }
    if !kv_accounting_after_shutdown.ok {
        failure_events.push(format!(
            "native KV accounting issues after shutdown: {:?}",
            kv_accounting_after_shutdown.issues
        ));
    }
    if expert_close.active_windows_cancelled != 0 {
        failure_events.push(format!(
            "expert bridge close cancelled {} active windows",
            expert_close.active_windows_cancelled
        ));
    }
    if let Some(shutdown) = expert_close.async_shutdown.as_ref() {
        if !shutdown.shutdown_complete || shutdown.remaining_in_flight != 0 {
            failure_events.push(format!("async runtime shutdown incomplete: {shutdown:?}"));
        }
    } else {
        failure_events.push("async runtime shutdown report missing".to_string());
    }
    if !kv_shutdown.shutdown_complete || kv_shutdown.repeated {
        failure_events.push(format!("native KV shutdown unexpected: {kv_shutdown:?}"));
    }
    if budget_after_cleanup.used_bytes != 0 {
        failure_events.push(format!(
            "shared budget after cleanup is {} bytes, expected 0",
            budget_after_cleanup.used_bytes
        ));
    }

    let verification_passed = failure_events.is_empty();
    let wall_ns = elapsed_ns(wall_started);
    Ok(NativeExecutionBenchmarkReport {
        schema_version: NATIVE_EXECUTION_BENCH_SCHEMA_VERSION,
        input: input.clone(),
        model_id,
        expert_count: expert_count_u32,
        expert_used_count,
        moe_layer_count,
        baseline_generation,
        baseline_routing_observations: baseline_routing_count,
        baseline_complete_decode_observations,
        selected_static_layer,
        selected_static_experts,
        routing_selection_complete_for_token: routing_selection_complete,
        first_run,
        second_run,
        cancellation,
        failure,
        expert_close,
        kv_shutdown,
        kv_accounting_before_shutdown,
        kv_accounting_after_shutdown,
        budget_before_cleanup,
        budget_after_cleanup,
        verification_passed,
        verification_notes: vec![
            "real InferenceService native decode with actual post-top-k MoE routing callbacks; no synthetic trace".to_string(),
            "static selected experts were chosen from the baseline's actual routing observation and copied to native host slabs; consume_count proves native MUL_MAT_ID consumption for those slices only".to_string(),
            "unbound live demand requests load/pin RAMforge expert cache bytes and use native model-storage fallback; live consumed bytes are not claimed for unbound slices".to_string(),
            "R11.3 async runtime and R11.6 native KV snapshot cache share one SharedMemoryBudget during real generation".to_string(),
            "cancellation is cooperative between decode steps; native demand callbacks are synchronous".to_string(),
            "the second run restores the KV prefix and decodes only the final prompt token; first-token-routed static experts may only be partially consumed on that shorter decode path, while the first run's consume_count proves native consumption of statically bound slices".to_string(),
        ],
        failure_events,
        wall_ns,
        notes: vec![
            "real native model execution integration benchmark; not a sustained throughput benchmark".to_string(),
            "no dense weight streaming, dynamic per-layer expert binding, paged KV attention, or GPU/VRAM transfer is implemented or claimed".to_string(),
            "native model/context allocations remain outside RAMforge MemoryBudget; budget covers expert cache/staging and native KV snapshots".to_string(),
        ],
    })
}
