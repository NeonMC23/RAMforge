//! Opt-in real-model validation for RAMforge NIGHT-DYNAMIC-EXPERT Priority A:
//! R11.8 callback-scoped CPU external expert streaming.
//!
//! Requires an existing local MoE GGUF and the pinned native CPU build:
//! - `FORGE_TINY_QWEN2MOE=<tiny-qwen2moe.gguf>` for deterministic fixture coverage
//! - `FORGE_TEST_MODEL=<DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf>` for real-model coverage

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Instant;

use ramforge_runtime::{
    collect_machine_profile, model_requirements, AsyncStreamingConfig, CustomRuntimeRequest,
    DynamicExpertBridge, ExpertCacheConfig, ExpertRoutingOptions, ExpertTensorKind,
    ForgeCoreContextOptions, ForgeCoreModel, ForgeCoreModelOptions, GenerationOptions,
    InferenceService, MachineProfileConfig, ModelRequirementConfig, PrefetchConfig,
    RuntimePlan, RuntimeProfileKind, SharedMemoryBudget, WeightStreamingConfig,
};
use serde::Serialize;

const PROMPT_TOKENS: [u32; 2] = [1, 2];
const LOGIT_PARITY_TOLERANCE: f32 = 1e-5;

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

fn env_u32(name: &str, default: u32) -> u32 {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

fn max_abs_diff(left: &[f32], right: &[f32]) -> f32 {
    assert_eq!(left.len(), right.len());
    left.iter()
        .zip(right.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max)
}

fn argmax(values: &[f32]) -> u32 {
    values
        .iter()
        .enumerate()
        .max_by(|(_, left), (_, right)| left.total_cmp(right))
        .map(|(index, _)| index as u32)
        .expect("non-empty logits")
}

fn routing_by_layer(
    observations: &[ramforge_runtime::ExpertRoutingObservation],
) -> BTreeMap<u32, BTreeSet<u32>> {
    let mut map = BTreeMap::new();
    for observation in observations {
        if let Some(layer) = observation
            .layer
            .and_then(|layer| u32::try_from(layer).ok())
        {
            let entry: &mut BTreeSet<u32> = map.entry(layer).or_default();
            entry.extend(observation.selected_experts.iter().copied());
        }
    }
    map
}

fn session_options(
    info: &forge_core::ModelExpertInfo,
    threads: u32,
    routing: bool,
) -> ForgeCoreContextOptions {
    let mut options = ForgeCoreContextOptions {
        n_ctx: Some(256),
        n_threads: threads as usize,
        n_threads_batch: Some(threads as usize),
        n_batch: Some(16),
        n_ubatch: Some(16),
        n_seq_max: Some(1),
        ..ForgeCoreContextOptions::default()
    };
    if routing {
        options.routing = Some(ExpertRoutingOptions {
            max_observations: 4096,
            expert_count: info.n_expert,
            expert_used_count: info.n_expert_used,
        });
    }
    options
}

#[derive(Debug, Serialize)]
struct DynamicFixtureEvidence {
    label: String,
    model_architecture: Option<String>,
    n_expert: u32,
    n_expert_used: u32,
    n_layer: u32,
    moe_tensor_count: usize,
    baseline_token0_argmax: u32,
    baseline_token1_argmax: u32,
    dynamic_token0_argmax: u32,
    dynamic_token1_argmax: u32,
    token0_max_logit_diff: f32,
    token1_max_logit_diff: f32,
    windows_observed: usize,
    layers_per_token: usize,
    native_consume_total: u64,
    native_copied_bytes_total: u64,
    external_resources_registered: u64,
    external_bytes_reserved_total: u64,
    external_bytes_released_total: u64,
    external_bytes_peak: u64,
    external_bytes_outstanding: u64,
    cache_hits: u64,
    cache_misses: u64,
    cache_bytes_loaded: u64,
    failure_error: String,
    failure_demand_failures: u64,
    failure_external_outstanding: u64,
    corrupt_max_logit_diff: f32,
    close_active_windows_cancelled: u64,
    budget_before_close: SharedBudgetSnapshotView,
    budget_after_close: SharedBudgetSnapshotView,
    elapsed_ms: u64,
    notes: Vec<String>,
}

#[derive(Debug, Serialize)]
struct SharedBudgetSnapshotView {
    total_bytes: u64,
    used_bytes: u64,
    peak_used_bytes: u64,
    available_bytes: u64,
    category_experts_bytes: u64,
    category_staging_bytes: u64,
    category_other_bytes: u64,
}

fn budget_view(snapshot: &ramforge_runtime::SharedBudgetSnapshot) -> SharedBudgetSnapshotView {
    let bytes = |label: &str| {
        snapshot
            .categories
            .iter()
            .find(|entry| entry.category.label() == label)
            .map(|entry| entry.bytes)
            .unwrap_or(0)
    };
    SharedBudgetSnapshotView {
        total_bytes: snapshot.total_bytes,
        used_bytes: snapshot.used_bytes,
        peak_used_bytes: snapshot.peak_used_bytes,
        available_bytes: snapshot.available_bytes,
        category_experts_bytes: bytes("experts"),
        category_staging_bytes: bytes("staging"),
        category_other_bytes: bytes("other"),
    }
}

#[allow(clippy::too_many_arguments)]
fn run_dynamic_flow(path: &Path, label: &str) -> DynamicFixtureEvidence {
    forge_core::model::set_log_quiet(true);
    let started = Instant::now();
    let threads = env_u32("FORGE_TEST_THREADS", 4);
    let cache_mb = env_u64("FORGE_DYNAMIC_CACHE_MB", 256);
    let budget_mb = env_u64("FORGE_DYNAMIC_BUDGET_MB", 1_024);

    let model = ForgeCoreModel::load_with_options(
        path,
        ForgeCoreModelOptions {
            use_extra_bufts: false,
            load_mode: forge_core::ModelLoadMode::MmapNoPrefetch,
            ..ForgeCoreModelOptions::default()
        },
    )
    .expect("load CPU MoE model");
    let info = model.expert_info().expect("expert info");
    assert!(info.is_moe && info.n_expert > 1);
    let architecture = model.metadata().description.clone();
    let _ = architecture;
    let tensors = model.expert_tensors().expect("expert tensors");
    let routed_tensors: Vec<_> = tensors
        .iter()
        .filter(|tensor| tensor.kind == ExpertTensorKind::Routed)
        .collect();
    assert!(!routed_tensors.is_empty());
    let moe_layers: BTreeSet<u32> = routed_tensors
        .iter()
        .filter_map(|tensor| tensor.layer)
        .collect();
    assert!(!moe_layers.is_empty());

    // Baseline CPU decode with routing observation enabled, no streaming
    // observer or external resources.
    let mut baseline = model
        .open_context(session_options(&info, threads, true))
        .expect("baseline context");
    let baseline_logits0 = baseline
        .decode_tokens(&[PROMPT_TOKENS[0]], 0)
        .expect("baseline token 0")
        .values()
        .to_vec();
    let baseline_routing0 = routing_by_layer(&baseline.routing_observations());
    baseline.clear_routing_observations();
    let baseline_logits1 = baseline
        .decode_tokens(&[PROMPT_TOKENS[1]], 1)
        .expect("baseline token 1")
        .values()
        .to_vec();
    let baseline_routing1 = routing_by_layer(&baseline.routing_observations());
    assert!(!baseline_routing0.is_empty());
    assert_eq!(baseline_routing0.len(), baseline_routing1.len());
    let baseline_argmax0 = argmax(&baseline_logits0);
    let baseline_argmax1 = argmax(&baseline_logits1);
    drop(baseline);

    let budget = Arc::new(SharedMemoryBudget::new(budget_mb * 1024 * 1024).expect("shared budget"));
    let bridge = DynamicExpertBridge::new_async_with_budget(
        path,
        ExpertCacheConfig {
            weight: WeightStreamingConfig {
                resident_capacity_bytes: cache_mb * 1024 * 1024,
                staging_bytes: 8 * 1024 * 1024,
            },
            prefetch: PrefetchConfig::demand_only(),
        },
        AsyncStreamingConfig {
            worker_count: 2,
            queue_capacity: 64,
        },
        Arc::clone(&budget),
    )
    .expect("dynamic expert bridge");

    let mut dynamic = model
        .open_context(session_options(&info, threads, false))
        .expect("dynamic context");
    dynamic
        .set_streaming_expert_demand_handler(bridge.handler())
        .expect("install R11.8 streaming expert handler");
    let dynamic_logits0 = dynamic
        .decode_tokens(&[PROMPT_TOKENS[0]], 0)
        .expect("dynamic token 0")
        .values()
        .to_vec();
    let dynamic_logits1 = dynamic
        .decode_tokens(&[PROMPT_TOKENS[1]], 1)
        .expect("dynamic token 1")
        .values()
        .to_vec();
    let token0_diff = max_abs_diff(&baseline_logits0, &dynamic_logits0);
    let token1_diff = max_abs_diff(&baseline_logits1, &dynamic_logits1);
    assert!(
        token0_diff <= LOGIT_PARITY_TOLERANCE,
        "{label}: dynamic token0 logits differ by {token0_diff}"
    );
    assert!(
        token1_diff <= LOGIT_PARITY_TOLERANCE,
        "{label}: dynamic token1 logits differ by {token1_diff}"
    );
    assert_eq!(argmax(&dynamic_logits0), baseline_argmax0);
    assert_eq!(argmax(&dynamic_logits1), baseline_argmax1);

    let windows = bridge.windows();
    assert_eq!(windows.len(), moe_layers.len() * 2);
    let per_token = moe_layers.len();
    for (index, window) in windows.iter().enumerate() {
        let routing = if index < per_token {
            &baseline_routing0
        } else {
            &baseline_routing1
        };
        let expected = routing
            .get(&window.layer)
            .unwrap_or_else(|| panic!("{label}: unexpected window layer {}", window.layer));
        let actual: BTreeSet<u32> = window.unique_experts.iter().copied().collect();
        assert_eq!(
            &actual, expected,
            "{label}: window {index} layer {} experts mismatch",
            window.layer
        );
        assert_eq!(window.outcome, "completed");
        assert!(
            window.cleanup_ok,
            "{label}: window cleanup failed: {:?}",
            window.error
        );
        assert!(window.error.is_none());
        assert!(!window.resources.is_empty());
        assert!(window.external_bytes > 0);
        assert_eq!(window.copied_bytes, 0);
        assert!(window.total_consume > 0);
        for resource in &window.resources {
            assert_eq!(resource.placement, "external_host");
            assert!(resource.immutable);
            assert!(resource.consume_count > 0);
            assert_eq!(resource.copied_bytes, 0);
            assert!(resource.binding_generation >= 1);
        }
    }
    let stats = bridge.stats();
    assert_eq!(stats.demand_requests as usize, windows.len());
    assert_eq!(stats.demand_successes as usize, windows.len());
    assert_eq!(stats.demand_failures, 0);
    assert_eq!(stats.release_completed as usize, windows.len());
    assert_eq!(stats.release_failures, 0);
    assert_eq!(stats.active_windows, 0);
    assert_eq!(
        stats.external_resources_registered,
        stats.external_bind_operations
    );
    assert_eq!(
        stats.external_resources_registered,
        stats.external_unbind_operations
    );
    assert_eq!(
        stats.external_resources_registered,
        stats.external_unregister_operations
    );
    assert_eq!(
        stats.external_bytes_reserved_total,
        stats.external_bytes_released_total
    );
    assert_eq!(stats.external_bytes_outstanding, 0);
    assert!(stats.external_bytes_peak > 0);
    assert!(stats.native_consume_total > 0);
    assert_eq!(stats.native_copied_bytes_total, 0);
    assert!(stats.cache_hits + stats.cache_misses > 0);

    let state = dynamic.streaming_state().expect("native streaming state");
    assert_eq!(state.active_windows, 0);
    assert_eq!(state.registered_expert_resources, 0);
    assert_eq!(state.bound_expert_resources, 0);
    assert!(state.total_expert_consumptions > 0);
    assert_eq!(state.total_copy_bytes, 0);
    assert!(dynamic
        .streaming_resources(Some(forge_core::StreamingResourceKind::Expert))
        .expect("native streaming resources")
        .is_empty());
    // Model-level callback-scoped expert mutation requires the sole active
    // context; close the first successful context before opening another one.
    drop(dynamic);

    // A zeroed external buffer at the first MoE layer must change logits,
    // proving native MUL_MAT_ID consumes the externally supplied bytes.
    let first_layer = *moe_layers.iter().next().expect("first MoE layer");
    bridge
        .set_corrupt_layer(Some(first_layer))
        .expect("enable corrupt layer");
    let mut corrupt_context = model
        .open_context(session_options(&info, threads, false))
        .expect("corrupt context");
    corrupt_context
        .set_streaming_expert_demand_handler(bridge.handler())
        .expect("install corrupt streaming handler");
    let corrupt_logits0 = corrupt_context
        .decode_tokens(&[PROMPT_TOKENS[0]], 0)
        .expect("corrupt dynamic token 0")
        .values()
        .to_vec();
    let corrupt_diff = max_abs_diff(&baseline_logits0, &corrupt_logits0);
    assert!(
        corrupt_diff > 1e-6,
        "{label}: zeroed external experts at layer {first_layer} did not change logits (diff {corrupt_diff})"
    );
    assert_eq!(bridge.stats().external_bytes_outstanding, 0);
    bridge.set_corrupt_layer(None).expect("clear corrupt layer");
    drop(corrupt_context);

    // Inject failure after a layer's external resources are registered and
    // bound; RAMforge must unbind/unregister/release budget and roll back the
    // cache window while native reports the aborted callback cleanly.
    bridge
        .set_injected_demand_failure_after_bind(Some(first_layer))
        .expect("enable post-bind fault");
    let mut failed_context = model
        .open_context(session_options(&info, threads, false))
        .expect("failure context");
    failed_context
        .set_streaming_expert_demand_handler(bridge.handler())
        .expect("install failing streaming handler");
    let failure_error = failed_context
        .decode_tokens(&[PROMPT_TOKENS[0]], 0)
        .expect_err("injected post-bind failure must abort decode")
        .to_string();
    assert!(!failure_error.is_empty());
    let failure_stats = bridge.stats();
    assert!(failure_stats.demand_failures >= 1);
    assert!(
        failure_stats.last_error.as_deref().is_some_and(
            |error| error.contains("injected RAMforge dynamic expert failure after binding")
        ),
        "{label}: dynamic handler did not record injected post-bind failure: {:?}",
        failure_stats.last_error
    );
    assert_eq!(failure_stats.active_windows, 0);
    assert_eq!(failure_stats.external_bytes_outstanding, 0);
    assert_eq!(
        failure_stats.external_bytes_reserved_total,
        failure_stats.external_bytes_released_total
    );
    let failed_state = failed_context
        .streaming_state()
        .expect("failed context streaming state");
    assert_eq!(failed_state.active_windows, 0);
    assert_eq!(failed_state.registered_expert_resources, 0);
    assert_eq!(failed_state.bound_expert_resources, 0);
    assert!(failed_context
        .streaming_resources(Some(forge_core::StreamingResourceKind::Expert))
        .expect("failed resources")
        .is_empty());
    // Successful context remains usable after clearing the injected fault,
    // and a fresh context reproduces baseline logits with zero native residue.
    bridge
        .set_injected_demand_failure_after_bind(None)
        .expect("clear post-bind fault");
    drop(failed_context);
    let mut recovered = model
        .open_context(session_options(&info, threads, false))
        .expect("recovery context");
    recovered
        .set_streaming_expert_demand_handler(bridge.handler())
        .expect("install recovery streaming handler");
    let recovered_logits0 = recovered
        .decode_tokens(&[PROMPT_TOKENS[0]], 0)
        .expect("recovery dynamic token 0")
        .values()
        .to_vec();
    let recovery_diff = max_abs_diff(&baseline_logits0, &recovered_logits0);
    assert!(
        recovery_diff <= LOGIT_PARITY_TOLERANCE,
        "{label}: recovery logits differed by {recovery_diff}"
    );
    assert_eq!(
        recovered
            .streaming_resources(Some(forge_core::StreamingResourceKind::Expert))
            .expect("post-fault resources")
            .len(),
        0
    );
    assert_eq!(bridge.stats().external_bytes_outstanding, 0);
    drop(recovered);

    let budget_before_close = budget.snapshot().expect("budget before close");
    let close = bridge.close().expect("close dynamic bridge");
    assert_eq!(close.active_windows_cancelled, 0);
    if let Some(shutdown) = close.async_shutdown.as_ref() {
        assert!(shutdown.shutdown_complete);
        assert_eq!(shutdown.remaining_in_flight, 0);
    }
    let budget_after_close = budget.snapshot().expect("budget after close");
    assert_eq!(budget_after_close.used_bytes, 0);
    let final_stats = bridge.stats();
    assert_eq!(final_stats.external_bytes_outstanding, 0);

    DynamicFixtureEvidence {
        label: label.to_string(),
        model_architecture: Some(model.metadata().description.clone()),
        n_expert: info.n_expert,
        n_expert_used: info.n_expert_used,
        n_layer: info.n_layer,
        moe_tensor_count: routed_tensors.len(),
        baseline_token0_argmax: baseline_argmax0,
        baseline_token1_argmax: baseline_argmax1,
        dynamic_token0_argmax: argmax(&dynamic_logits0),
        dynamic_token1_argmax: argmax(&dynamic_logits1),
        token0_max_logit_diff: token0_diff,
        token1_max_logit_diff: token1_diff,
        windows_observed: windows.len(),
        layers_per_token: per_token,
        native_consume_total: final_stats.native_consume_total,
        native_copied_bytes_total: final_stats.native_copied_bytes_total,
        external_resources_registered: final_stats.external_resources_registered,
        external_bytes_reserved_total: final_stats.external_bytes_reserved_total,
        external_bytes_released_total: final_stats.external_bytes_released_total,
        external_bytes_peak: final_stats.external_bytes_peak,
        external_bytes_outstanding: final_stats.external_bytes_outstanding,
        cache_hits: final_stats.cache_hits,
        cache_misses: final_stats.cache_misses,
        cache_bytes_loaded: final_stats.cache_bytes_loaded,
        failure_error,
        failure_demand_failures: failure_stats.demand_failures,
        failure_external_outstanding: failure_stats.external_bytes_outstanding,
        corrupt_max_logit_diff: corrupt_diff,
        close_active_windows_cancelled: close.active_windows_cancelled,
        budget_before_close: budget_view(&budget_before_close),
        budget_after_close: budget_view(&budget_after_close),
        elapsed_ms: started.elapsed().as_millis() as u64,
        notes: vec![
            "callback-scoped R11.8 CPU external host expert streaming; no pre-decode static binding".to_string(),
            "native MUL_MAT_ID consume_count/copied_bytes observations plus zeroed-external-buffer logit change prove consumption".to_string(),
            "external host buffer bytes are charged to the same RAMforge SharedMemoryBudget as cache/staging and released after unregister".to_string(),
            "not a performance claim; manual validation NOT TESTED".to_string(),
        ],
    }
}

#[test]
#[ignore = "requires FORGE_TINY_QWEN2MOE=<tiny-qwen2moe GGUF> and native CPU build"]
fn dynamic_expert_tiny_qwen2moe_callback_scoped_cpu_consumption() {
    let Some(path) = std::env::var_os("FORGE_TINY_QWEN2MOE").map(PathBuf::from) else {
        eprintln!("SKIP: FORGE_TINY_QWEN2MOE not set");
        return;
    };
    if !path.is_file() {
        eprintln!("SKIP: FORGE_TINY_QWEN2MOE fixture missing");
        return;
    }
    let evidence = run_dynamic_flow(&path, "tiny-qwen2moe");
    eprintln!(
        "{}",
        serde_json::to_string(&evidence).expect("serialize evidence")
    );
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL=<DeepSeek-Coder-V2-Lite GGUF> and native CPU build"]
fn dynamic_expert_deepseek_cpu_callback_scoped_consumption() {
    let Some(path) = std::env::var_os("FORGE_TEST_MODEL").map(PathBuf::from) else {
        eprintln!("SKIP: FORGE_TEST_MODEL not set");
        return;
    };
    if !path.is_file() {
        eprintln!("SKIP: FORGE_TEST_MODEL missing");
        return;
    }
    let evidence = run_dynamic_flow(&path, "deepseek-coder-v2-lite-cpu");
    eprintln!(
        "{}",
        serde_json::to_string(&evidence).expect("serialize evidence")
    );
}

#[test]
#[ignore = "requires FORGE_TINY_QWEN2MOE=<tiny-qwen2moe GGUF> and native CPU build"]
fn dynamic_expert_service_integration_tiny_qwen2moe() {
    let Some(path) = std::env::var_os("FORGE_TINY_QWEN2MOE").map(PathBuf::from) else {
        eprintln!("SKIP: FORGE_TINY_QWEN2MOE not set");
        return;
    };
    if !path.is_file() {
        eprintln!("SKIP: FORGE_TINY_QWEN2MOE fixture missing");
        return;
    }
    forge_core::model::set_log_quiet(true);
    let model_set = ramforge_core::discover_model_set(&path).expect("model set");
    let gguf = model_set.merged_model();
    let requirements = model_requirements(
        &gguf,
        ModelRequirementConfig {
            context_tokens: 64,
            batch_tokens: 1,
            kv_bytes_per_element: 2,
        },
    );
    let machine = collect_machine_profile(&MachineProfileConfig {
        model_path: Some(path.clone()),
        ram_budget_bytes: Some(1024 * 1024 * 1024),
        ..MachineProfileConfig::default()
    });
    let plan = RuntimePlan::resolve(
        &machine,
        &requirements,
        path.to_string_lossy().as_ref(),
        RuntimeProfileKind::Custom,
        &CustomRuntimeRequest {
            context_tokens: Some(64),
            batch_tokens: Some(1),
            threads: Some(2),
            load_mode: Some("mmap".to_string()),
            no_repack: Some(true),
            device: Some("cpu".to_string()),
            gpu_layers: Some(0),
        },
    )
    .expect("runtime plan");

    let budget = Arc::new(
        SharedMemoryBudget::new(1024 * 1024 * 1024).expect("shared budget"),
    );
    let bridge = Arc::new(
        DynamicExpertBridge::new_async_with_budget(
            &path,
            ExpertCacheConfig {
                weight: WeightStreamingConfig {
                    resident_capacity_bytes: 64 * 1024 * 1024,
                    staging_bytes: 4 * 1024 * 1024,
                },
                prefetch: PrefetchConfig::demand_only(),
            },
            AsyncStreamingConfig {
                worker_count: 2,
                queue_capacity: 32,
            },
            Arc::clone(&budget),
        )
        .expect("dynamic bridge"),
    );
    let mut service = InferenceService::new(plan)
        .expect("service")
        .with_dynamic_expert_boundary(Arc::clone(&bridge));
    service.load().expect("service load");
    service.create_session().expect("service session");
    let cancel = AtomicBool::new(false);
    let report = service
        .generate(
            &GenerationOptions {
                prompt: "hello".to_string(),
                max_tokens: 1,
                temperature: 0.0,
                top_k: None,
                top_p: None,
            },
            &cancel,
            |_| Ok(()),
        )
        .expect("service generation through callback-scoped dynamic experts");
    assert!(!report.token_ids.is_empty());
    assert_eq!(report.token_ids.len(), 1);
    let evidence = service
        .dynamic_expert_evidence()
        .expect("service evidence")
        .expect("dynamic bridge attached");
    let context_state = evidence
        .context_state
        .as_ref()
        .expect("live context streaming state");
    assert_eq!(context_state.active_windows, 0);
    assert_eq!(context_state.registered_expert_resources, 0);
    assert_eq!(context_state.bound_expert_resources, 0);
    assert!(context_state.total_expert_consumptions > 0);
    assert_eq!(context_state.total_copy_bytes, 0);
    assert!(!context_state.inflight);
    assert!(evidence.active_resources.is_empty());
    let stats = &evidence.bridge.stats;
    assert!(
        stats.demand_requests >= 2,
        "expected routed-expert demand windows during prefill/decode, got {}",
        stats.demand_requests
    );
    assert_eq!(stats.demand_successes, stats.demand_requests);
    assert_eq!(stats.demand_failures, 0);
    assert_eq!(stats.release_completed, stats.demand_requests);
    assert_eq!(stats.release_failures, 0);
    assert_eq!(stats.active_windows, 0);
    assert!(stats.native_consume_total > 0);
    assert_eq!(stats.native_copied_bytes_total, 0);
    assert_eq!(stats.external_bytes_outstanding, 0);
    assert!(stats.external_bytes_reserved_total > 0);
    assert_eq!(
        stats.external_bytes_reserved_total,
        stats.external_bytes_released_total
    );
    assert_eq!(
        stats.external_resources_registered,
        stats.external_unbind_operations
    );
    assert_eq!(
        stats.external_resources_registered,
        stats.external_unregister_operations
    );
    service.unload();
    drop(service);
    let close = bridge.close().expect("bridge close");
    assert_eq!(close.active_windows_cancelled, 0);
    let final_snapshot = bridge.snapshot().expect("final bridge snapshot");
    assert_eq!(final_snapshot.stats.external_bytes_outstanding, 0);
    assert_eq!(final_snapshot.budget.used_bytes, 0);
    eprintln!(
        "{}",
        serde_json::to_string(&serde_json::json!({
            "label": "service-tiny-qwen2moe",
            "token_ids": report.token_ids,
            "demand_requests": stats.demand_requests,
            "native_consume_total": stats.native_consume_total,
            "native_copied_bytes_total": stats.native_copied_bytes_total,
            "external_bytes_reserved_total": stats.external_bytes_reserved_total,
            "budget_used_after_close": final_snapshot.budget.used_bytes,
        }))
        .expect("serialize evidence")
    );
}
