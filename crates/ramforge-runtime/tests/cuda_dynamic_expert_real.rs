//! Real RTX 3050 validation for RAMforge callback-scoped CUDA dynamic expert
//! execution over the verified public forgeCORE `GpuExpertDemandHandler`
//! contract (public revision `55166f98...`, F32 tiny-qwen2moe fixture only).
//!
//! Requires `FORGE_TINY_QWEN2MOE=<tiny-qwen2moe.gguf>`, the CUDA-enabled native
//! build with native patch 0013, and a physical CUDA GPU.

use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::{Duration, Instant};

use ramforge_runtime::{
    collect_machine_profile, model_requirements, AdaptiveResidencyPolicy, AsyncStreamingConfig,
    CudaDynamicExpertBridge, CudaDynamicExpertCallbackUploadStage, CudaDynamicExpertError,
    CustomRuntimeRequest, DeviceKind, DeviceMemoryBudget, DeviceRegistry, DeviceSelection,
    ExecutionConfig, ExpertCacheConfig, FlashAttentionMode, ForgeCoreContextOptions,
    ForgeCoreModel, ForgeCoreModelOptions, ForgeCoreSession, GenerationOptions,
    HybridPipelineCoordinator, HybridPipelineStage, InferenceService, MachineProfileConfig,
    ModelRequirementConfig, PipelineResidencyBackend, PrefetchConfig, ProviderExpertTransferPolicy,
    R12GpuRuntime, RuntimePlan, RuntimeProfileKind, SharedMemoryBudget, WeightStreamingConfig,
};
use serde::Serialize;

const PROMPT_TOKENS: [u32; 2] = [1, 2];
const PARITY_GPU_TOLERANCE: f32 = 1e-4;
const PARITY_CPU_TOLERANCE: f32 = 1e-3;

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

fn context_options() -> ForgeCoreContextOptions {
    ForgeCoreContextOptions {
        n_ctx: Some(64),
        n_threads: 1,
        n_threads_batch: Some(1),
        n_batch: Some(16),
        n_ubatch: Some(16),
        n_seq_max: Some(1),
        flash_attn: FlashAttentionMode::Disabled,
        ..ForgeCoreContextOptions::default()
    }
}

fn load_cpu_model(path: &Path) -> ForgeCoreModel {
    ForgeCoreModel::load_with_options(
        path,
        ForgeCoreModelOptions {
            use_extra_bufts: false,
            load_mode: forge_core::ModelLoadMode::MmapNoPrefetch,
            ..ForgeCoreModelOptions::default()
        },
    )
    .expect("load CPU model")
}

fn load_gpu_model(path: &Path, runtime: &R12GpuRuntime) -> ForgeCoreModel {
    let registry = DeviceRegistry::discover();
    let cuda_ordinal = runtime.device().ordinal;
    let selected = registry
        .devices()
        .iter()
        .find(|device| {
            device.kind == DeviceKind::Gpu
                && device.selectable
                && (device.id.as_str().contains(&format!("cuda:{cuda_ordinal}"))
                    || device.name == runtime.device().name)
        })
        .or_else(|| {
            registry
                .devices()
                .iter()
                .find(|device| device.kind == DeviceKind::Gpu && device.selectable)
        })
        .expect("selectable CUDA device in RAMforge registry")
        .clone();
    let execution = ExecutionConfig {
        device: DeviceSelection::by_id(selected.id.clone()),
        cpu_thread_count: 1,
        context_length: Some(64),
        check_tensors: false,
    };
    let options = ForgeCoreModelOptions {
        use_extra_bufts: false,
        gpu_layers: 999,
        gpu_device_index: selected.registry_index,
        load_mode: forge_core::ModelLoadMode::MmapNoPrefetch,
        ..ForgeCoreModelOptions::default()
    };
    ForgeCoreModel::load_for_execution_with_options(path, execution, &registry, options)
        .expect("load GPU-offloaded model")
}

fn decode_at(session: &mut ForgeCoreSession, tokens: &[u32], position: u32) -> Vec<f32> {
    session
        .decode_tokens(tokens, position)
        .expect("decode tokens")
        .values()
        .to_vec()
}

fn new_bridge(
    path: &Path,
    runtime: &R12GpuRuntime,
    host_budget: Arc<SharedMemoryBudget>,
    device_budget: Arc<DeviceMemoryBudget>,
) -> CudaDynamicExpertBridge {
    CudaDynamicExpertBridge::new_async_with_budgets(
        path,
        ExpertCacheConfig {
            weight: WeightStreamingConfig {
                resident_capacity_bytes: 16 * 1024 * 1024,
                staging_bytes: 4 * 1024 * 1024,
            },
            prefetch: PrefetchConfig::demand_only(),
        },
        AsyncStreamingConfig {
            worker_count: 2,
            queue_capacity: 32,
        },
        host_budget,
        device_budget,
        runtime,
    )
    .expect("build CUDA dynamic expert bridge")
}

fn new_session(model: &ForgeCoreModel, bridge: &CudaDynamicExpertBridge) -> ForgeCoreSession {
    let mut session = model
        .open_context(context_options())
        .expect("open GPU context");
    bridge
        .install_on_session(&mut session)
        .expect("open GPU expert streaming and install callback demand handler");
    session
}

fn assert_zero_native_and_budget_residue(
    session: &ForgeCoreSession,
    bridge: &CudaDynamicExpertBridge,
    label: &str,
) {
    let state = session.gpu_expert_state().expect("native GPU expert state");
    assert_eq!(state.live_resources, 0, "{label}: live native resources");
    assert_eq!(state.bound_resources, 0, "{label}: bound native resources");
    assert_eq!(state.copied_bytes, 0, "{label}: native copied bytes");
    assert!(
        session
            .gpu_expert_resources()
            .expect("native resources")
            .is_empty(),
        "{label}: native resources remained"
    );
    let streaming = session.streaming_state().expect("streaming state");
    assert_eq!(streaming.active_windows, 0, "{label}: active windows");
    assert_eq!(
        streaming.registered_expert_resources, 0,
        "{label}: registered expert resources"
    );
    assert_eq!(
        streaming.bound_expert_resources, 0,
        "{label}: bound expert resources"
    );
    assert_eq!(streaming.total_copy_bytes, 0, "{label}: copy bytes");
    let snapshot = bridge.snapshot().expect("bridge snapshot");
    assert_eq!(
        snapshot.stats.active_windows, 0,
        "{label}: bridge active windows"
    );
    assert_eq!(
        snapshot.stats.device_bytes_outstanding, 0,
        "{label}: outstanding device bytes"
    );
    assert_eq!(
        snapshot.stats.host_staging_bytes_outstanding, 0,
        "{label}: outstanding host staging bytes"
    );
    assert_eq!(
        snapshot.stats.pending_releases, 0,
        "{label}: pending releases"
    );
    assert_eq!(
        snapshot.device_budget.used_bytes, 0,
        "{label}: device budget residue"
    );
}

#[derive(Debug, Serialize)]
struct CudaDynamicEvidence {
    model_architecture: Option<String>,
    windows: usize,
    callback_resources_registered: u64,
    callback_uploads: u64,
    upload_bytes_total: u64,
    upload_host_staging_bytes_total: u64,
    upload_stream_wait_ns_total: u64,
    native_consume_total: u64,
    native_copied_bytes_total: u64,
    fallback_observation_count: u64,
    full_binding_fallback_consumptions: u64,
    full_binding_fallback_bytes: u64,
    full_binding_tracked_tensors: u64,
    full_binding_total_experts: u64,
    partial_fallback_consumptions: u64,
    partial_fallback_bytes: u64,
    partial_external_consume_total: u64,
    recovery_external_consume_total: u64,
    device_bytes_reserved_total: u64,
    device_bytes_released_total: u64,
    device_bytes_peak: u64,
    device_budget_used_before_close: u64,
    host_staging_bytes_reserved_total: u64,
    host_staging_bytes_released_total: u64,
    host_staging_bytes_peak: u64,
    host_budget_used_before_close: u64,
    host_budget_used_after_close: u64,
    device_budget_used_after_close: u64,
    parity_gpu_prompt_diff: f32,
    parity_gpu_next_diff: f32,
    parity_cpu_prompt_diff: f32,
    parity_cpu_next_diff: f32,
    corrupt_prompt_logit_diff: f32,
    injected_after_bind_demand_failures: u64,
    stale_binding_rejections: u64,
    budget_rejection_test_passed: bool,
    runtime_owned_bytes_before_shutdown: u64,
    runtime_registered_bytes_before_shutdown: u64,
    runtime_inflight_operations_before_shutdown: u64,
    elapsed_ms: u64,
    notes: Vec<String>,
}

#[test]
#[ignore = "requires FORGE_TINY_QWEN2MOE=<tiny-qwen2moe GGUF>, CUDA R12.3/0013 native build and RTX 3050"]
fn cuda_dynamic_expert_tiny_qwen2moe_callback_demand_streaming() {
    let Some(path) = std::env::var_os("FORGE_TINY_QWEN2MOE").map(PathBuf::from) else {
        eprintln!("SKIP: FORGE_TINY_QWEN2MOE not set");
        return;
    };
    if !path.is_file() {
        eprintln!("SKIP: FORGE_TINY_QWEN2MOE fixture missing");
        return;
    }
    forge_core::model::set_log_quiet(true);
    let started = std::time::Instant::now();

    // CPU and normal GPU baselines for the same prompt + next-token step.
    let cpu_model = load_cpu_model(&path);
    let mut cpu_context = cpu_model
        .open_context(context_options())
        .expect("CPU context");
    let cpu_prompt = decode_at(&mut cpu_context, &PROMPT_TOKENS, 0);
    let cpu_next = decode_at(&mut cpu_context, &[3], 2);
    drop(cpu_context);

    let runtime = R12GpuRuntime::open(Some("cuda:0")).expect("R12 GPU runtime");
    let gpu_model = load_gpu_model(&path, &runtime);
    let architecture = gpu_model.metadata().description.clone();
    assert!(
        gpu_model.metadata().effective_gpu_layers > 0,
        "model must be GPU offloaded for callback-scoped CUDA experts"
    );
    let mut normal_context = gpu_model
        .open_context(context_options())
        .expect("normal GPU context");
    let gpu_prompt = decode_at(&mut normal_context, &PROMPT_TOKENS, 0);
    let gpu_next = decode_at(&mut normal_context, &[3], 2);
    drop(normal_context);

    let host_budget = Arc::new(SharedMemoryBudget::new(64 * 1024 * 1024).expect("host budget"));
    let device_budget = Arc::new(
        DeviceMemoryBudget::new(
            format!(
                "cuda:{} {}",
                runtime.device().ordinal,
                runtime.device().name
            ),
            64 * 1024 * 1024,
            0,
        )
        .expect("device budget"),
    );
    let bridge = new_bridge(
        &path,
        &runtime,
        Arc::clone(&host_budget),
        Arc::clone(&device_budget),
    );
    let pipeline = Arc::new(HybridPipelineCoordinator::new());
    bridge.set_pipeline_coordinator(Some(Arc::clone(&pipeline)));

    // ---- 1. Real callback demand -> upload -> bind -> native consume/parity.
    let mut session = new_session(&gpu_model, &bridge);
    let dynamic_prompt = decode_at(&mut session, &PROMPT_TOKENS, 0);
    let dynamic_next = decode_at(&mut session, &[3], 2);
    let parity_gpu_prompt = max_abs_diff(&gpu_prompt, &dynamic_prompt);
    let parity_gpu_next = max_abs_diff(&gpu_next, &dynamic_next);
    let parity_cpu_prompt = max_abs_diff(&cpu_prompt, &dynamic_prompt);
    let parity_cpu_next = max_abs_diff(&cpu_next, &dynamic_next);
    assert!(
        parity_gpu_prompt <= PARITY_GPU_TOLERANCE,
        "prompt GPU parity {parity_gpu_prompt}"
    );
    assert!(
        parity_gpu_next <= PARITY_GPU_TOLERANCE,
        "next GPU parity {parity_gpu_next}"
    );
    assert!(
        parity_cpu_prompt <= PARITY_CPU_TOLERANCE,
        "prompt CPU parity {parity_cpu_prompt}"
    );
    assert!(
        parity_cpu_next <= PARITY_CPU_TOLERANCE,
        "next CPU parity {parity_cpu_next}"
    );
    assert_eq!(argmax(&dynamic_prompt), argmax(&gpu_prompt));
    assert_eq!(argmax(&dynamic_next), argmax(&gpu_next));

    let stats_after_initial = bridge.stats();
    assert!(
        stats_after_initial.demand_requests >= 2,
        "expected real callback demand windows, got {}",
        stats_after_initial.demand_requests
    );
    assert_eq!(
        stats_after_initial.demand_successes,
        stats_after_initial.demand_requests
    );
    assert_eq!(stats_after_initial.demand_failures, 0);
    assert_eq!(
        stats_after_initial.release_completed,
        stats_after_initial.demand_requests
    );
    assert_eq!(stats_after_initial.release_failures, 0);
    let initial_pipeline = pipeline.snapshot();
    assert!(initial_pipeline.events_total >= stats_after_initial.demand_requests);
    assert!(
        initial_pipeline
            .scheduling
            .decisions
            .get("admit")
            .copied()
            .unwrap_or(0)
            + initial_pipeline
                .scheduling
                .decisions
                .get("reuse_resident")
                .copied()
                .unwrap_or(0)
            >= 1
    );
    assert!(
        initial_pipeline
            .scheduling
            .decisions
            .get("release")
            .copied()
            .unwrap_or(0)
            >= 1
    );
    assert!(
        !initial_pipeline.scheduling.backpressure.is_empty()
            || initial_pipeline.scheduling.decisions.get("wait").is_none()
    );
    assert_eq!(stats_after_initial.active_windows, 0);
    assert!(stats_after_initial.callback_resources_registered > 0);
    assert!(stats_after_initial.callback_uploads > 0);
    assert!(stats_after_initial.upload_bytes_total > 0);
    assert!(stats_after_initial.native_consume_total > 0);
    assert_eq!(stats_after_initial.native_copied_bytes_total, 0);
    assert_eq!(stats_after_initial.device_bytes_outstanding, 0);
    assert_eq!(stats_after_initial.host_staging_bytes_outstanding, 0);
    assert_eq!(
        stats_after_initial.device_bytes_reserved_total,
        stats_after_initial.device_bytes_released_total
    );
    assert_eq!(
        stats_after_initial.host_staging_bytes_reserved_total,
        stats_after_initial.host_staging_bytes_released_total
    );
    assert!(stats_after_initial.fallback_observation_count >= 2);
    assert_eq!(stats_after_initial.last_fallback_consumptions, 0);
    assert_eq!(stats_after_initial.last_fallback_bytes, 0);
    assert_eq!(stats_after_initial.last_fallback_tracked_tensors, 6);
    assert_eq!(stats_after_initial.last_fallback_total_experts, 24);
    assert_eq!(stats_after_initial.last_fallback_bound_experts, 0);
    let initial_windows = bridge.windows();
    assert!(initial_windows.len() >= 2);
    for window in &initial_windows {
        assert_eq!(window.outcome, "completed");
        assert!(
            window.cleanup_ok,
            "window cleanup failed: {:?}",
            window.error
        );
        assert!(window.error.is_none());
        assert!(!window.resources.is_empty());
        assert!(window.upload_count > 0);
        assert_eq!(window.native_copied_bytes_total, 0);
        assert!(window.external_consume_total > 0);
        assert!(window.fallback.as_ref().is_some_and(|fallback| {
            fallback.fallback_consumptions == 0
                && fallback.fallback_bytes == 0
                && fallback.tracked_tensors == 6
                && fallback.total_experts == 24
        }));
        for resource in &window.resources {
            assert_eq!(resource.placement, "external_device");
            assert!(resource.immutable);
            assert!(resource.direct_pointer_binding_verified);
            assert!(resource.consume_count > 0);
            assert_eq!(resource.copied_bytes, 0);
            assert!(resource.released);
        }
    }
    let fallback_after_full = session
        .expert_fallback_observation()
        .expect("fallback observation after full binding");
    assert_eq!(fallback_after_full.contract_version, 1);
    assert_eq!(fallback_after_full.total_routed_tensors, 6);
    assert_eq!(fallback_after_full.tracked_tensors, 6);
    assert_eq!(fallback_after_full.total_experts, 24);
    assert_eq!(fallback_after_full.bound_experts, 0);
    assert_eq!(fallback_after_full.fallback_consumptions, 0);
    assert_eq!(fallback_after_full.fallback_bytes, 0);
    assert_eq!(fallback_after_full.tensors.len(), 6);
    assert_zero_native_and_budget_residue(&session, &bridge, "initial full binding");
    let native_state_after_initial = session.gpu_expert_state().expect("state");
    assert!(
        native_state_after_initial.total_consumptions == stats_after_initial.native_consume_total
    );
    assert!(native_state_after_initial.destroyed_resources > 0);

    // ---- 2. Controlled external data change proves native use of uploads.
    bridge
        .set_corrupt_layer(Some(0))
        .expect("set corrupt layer");
    session.clear_kv();
    let corrupt_prompt = decode_at(&mut session, &PROMPT_TOKENS, 0);
    let corrupt_diff = max_abs_diff(&gpu_prompt, &corrupt_prompt);
    assert!(
        corrupt_diff > 1e-3,
        "corrupted callback-uploaded experts did not change logits: {corrupt_diff}"
    );
    bridge.set_corrupt_layer(None).expect("clear corrupt layer");
    assert_zero_native_and_budget_residue(&session, &bridge, "after corrupt layer");
    drop(session);

    // ---- 3. Injected post-bind failure rolls back all native/budget state.
    bridge
        .set_injected_failure_after_bind(Some(0))
        .expect("enable failure after bind");
    let failures_before = bridge.stats().demand_failures;
    let mut failed_session = new_session(&gpu_model, &bridge);
    let failed = failed_session.decode_tokens(&PROMPT_TOKENS, 0);
    assert!(
        failed.is_err(),
        "injected post-bind failure must abort decode"
    );
    let failure_error = failed.expect_err("decode error").to_string();
    assert!(!failure_error.is_empty());
    let stats_after_failure = bridge.stats();
    assert!(stats_after_failure.demand_failures > failures_before);
    assert!(
        stats_after_failure
            .last_error
            .as_deref()
            .is_some_and(|error| error
                .contains("injected RAMforge CUDA dynamic expert failure after binding")),
        "unexpected failure diagnostic: {:?}",
        stats_after_failure.last_error
    );
    assert_zero_native_and_budget_residue(&failed_session, &bridge, "after post-bind failure");
    let failed_pipeline = pipeline.snapshot();
    assert_eq!(
        failed_pipeline.scheduling.last_failure_kind.as_deref(),
        Some("demand_failed")
    );
    assert!(failed_pipeline
        .events
        .iter()
        .any(|event| event.failure_kind.as_deref() == Some("demand_failed")));
    drop(failed_session);
    bridge
        .set_injected_failure_after_bind(None)
        .expect("clear failure after bind");
    let mut recovery_session = new_session(&gpu_model, &bridge);
    let recovery_prompt = decode_at(&mut recovery_session, &PROMPT_TOKENS, 0);
    assert!(max_abs_diff(&gpu_prompt, &recovery_prompt) <= PARITY_GPU_TOLERANCE);
    assert_zero_native_and_budget_residue(&recovery_session, &bridge, "after recovery");
    drop(recovery_session);

    // ---- 4. Stale binding generation is rejected and rolled back cleanly.
    bridge
        .set_injected_stale_binding(Some(0))
        .expect("enable stale binding");
    let stale_before = bridge.stats().stale_binding_rejections;
    let mut stale_session = new_session(&gpu_model, &bridge);
    let stale_result = stale_session.decode_tokens(&PROMPT_TOKENS, 0);
    assert!(
        stale_result.is_err(),
        "stale binding generation must be rejected"
    );
    assert!(bridge.stats().stale_binding_rejections > stale_before);
    assert_zero_native_and_budget_residue(&stale_session, &bridge, "after stale binding rejection");
    drop(stale_session);
    bridge
        .set_injected_stale_binding(None)
        .expect("clear stale binding");

    // ---- 5. Partial external binding yields real native fallback counters.
    bridge
        .set_max_experts_per_tensor(Some(1))
        .expect("enable partial expert binding");
    let mut partial_session = new_session(&gpu_model, &bridge);
    let partial_consumptions_before = partial_session
        .gpu_expert_state()
        .expect("partial state before")
        .total_consumptions;
    let _partial_prompt = decode_at(&mut partial_session, &PROMPT_TOKENS, 0);
    let partial_state = partial_session.gpu_expert_state().expect("partial state");
    let partial_external = partial_state
        .total_consumptions
        .saturating_sub(partial_consumptions_before);
    assert!(
        partial_external > 0,
        "partial binding must still externally consume bound selected experts"
    );
    let partial_fallback = partial_session
        .expert_fallback_observation()
        .expect("partial fallback observation");
    assert_eq!(partial_fallback.tracked_tensors, 6);
    assert_eq!(partial_fallback.total_routed_tensors, 6);
    assert_eq!(partial_fallback.total_experts, 24);
    assert_eq!(partial_fallback.bound_experts, 0);
    assert!(
        partial_fallback.fallback_consumptions > 0,
        "partial binding must increment native fallback consumption counter"
    );
    assert!(partial_fallback.fallback_bytes > 0);
    let mut per_tensor_consumptions = 0u64;
    let mut per_tensor_bytes = 0u64;
    for tensor in &partial_fallback.tensors {
        assert_eq!(
            tensor.fallback_bytes,
            tensor
                .fallback_consumptions
                .saturating_mul(tensor.slice_bytes),
            "per-tensor fallback byte arithmetic for {}",
            tensor.tensor_name
        );
        assert_eq!(tensor.total_experts, 4);
        assert_eq!(tensor.bound_experts, 0);
        per_tensor_consumptions =
            per_tensor_consumptions.saturating_add(tensor.fallback_consumptions);
        per_tensor_bytes = per_tensor_bytes.saturating_add(tensor.fallback_bytes);
    }
    assert_eq!(
        per_tensor_consumptions,
        partial_fallback.fallback_consumptions
    );
    assert_eq!(per_tensor_bytes, partial_fallback.fallback_bytes);
    let partial_window = bridge
        .windows()
        .into_iter()
        .rev()
        .find(|window| window.layer == 1 && window.outcome == "completed")
        .expect("last partial callback window");
    assert!(partial_window.cleanup_ok);
    assert_eq!(partial_window.bound_experts.len(), 1);
    assert!(partial_window.external_consume_total > 0);
    let partial_window_fallback = partial_window
        .fallback
        .as_ref()
        .expect("release callback fallback observation");
    assert!(partial_window_fallback.fallback_consumptions > 0);
    assert_eq!(
        partial_window_fallback.fallback_consumptions,
        partial_fallback.fallback_consumptions
    );
    assert_zero_native_and_budget_residue(&partial_session, &bridge, "after partial decode");

    // Full binding after partial fallback must add external consumption without
    // adding fallback counter increments.
    bridge
        .set_max_experts_per_tensor(None)
        .expect("restore full expert binding");
    partial_session.clear_kv();
    let recovery_full_prompt = decode_at(&mut partial_session, &PROMPT_TOKENS, 0);
    assert!(
        max_abs_diff(&gpu_prompt, &recovery_full_prompt) <= PARITY_GPU_TOLERANCE,
        "full binding after partial fallback must match baseline"
    );
    let full_after_partial_state = partial_session.gpu_expert_state().expect("full state");
    let partial_fallback_after = partial_session
        .expert_fallback_observation()
        .expect("fallback after full recovery");
    assert_eq!(
        partial_fallback_after.fallback_consumptions, partial_fallback.fallback_consumptions,
        "full external binding must not add fallback consumptions"
    );
    assert_eq!(
        partial_fallback_after.fallback_bytes,
        partial_fallback.fallback_bytes
    );
    assert!(
        full_after_partial_state.total_consumptions > partial_state.total_consumptions,
        "full binding must add external native consumptions"
    );
    assert_zero_native_and_budget_residue(&partial_session, &bridge, "after full recovery");
    drop(partial_session);

    // ---- 6. Device-budget admission rejection happens before native work.
    let tiny_budget = Arc::new(
        DeviceMemoryBudget::new(
            format!(
                "cuda:{} {}",
                runtime.device().ordinal,
                runtime.device().name
            ),
            1,
            0,
        )
        .expect("tiny device budget"),
    );
    let tiny_host_budget =
        Arc::new(SharedMemoryBudget::new(64 * 1024 * 1024).expect("tiny host budget"));
    let tiny_bridge = new_bridge(
        &path,
        &runtime,
        Arc::clone(&tiny_host_budget),
        Arc::clone(&tiny_budget),
    );
    let mut tiny_session = new_session(&gpu_model, &tiny_bridge);
    let budget_rejected = tiny_session.decode_tokens(&PROMPT_TOKENS, 0);
    assert!(
        budget_rejected.is_err(),
        "1-byte device budget must reject expert admission"
    );
    let tiny_stats = tiny_bridge.stats();
    assert!(tiny_stats.demand_failures >= 1);
    assert!(tiny_stats.device_budget_rejections >= 1);
    assert_eq!(tiny_stats.callback_resources_registered, 0);
    assert_eq!(tiny_stats.device_bytes_outstanding, 0);
    assert_eq!(tiny_budget.snapshot().expect("budget").used_bytes, 0);
    assert_zero_native_and_budget_residue(&tiny_session, &tiny_bridge, "after budget rejection");
    drop(tiny_session);
    let _ = tiny_bridge.close();
    assert_eq!(
        tiny_host_budget
            .snapshot()
            .expect("tiny host snapshot")
            .used_bytes,
        0
    );
    let budget_rejection_test_passed = true;

    // ---- 7. Cleanup / runtime residue.
    let snapshot_before_close = bridge.snapshot().expect("bridge snapshot before close");
    let host_before = host_budget.snapshot().expect("host snapshot before close");
    let device_before = device_budget
        .snapshot()
        .expect("device snapshot before close");
    assert_eq!(device_before.used_bytes, 0);
    assert_eq!(device_before.reservation_count, 0);
    assert!(
        host_before.used_bytes > 0,
        "cache units should remain resident before close"
    );
    let close = bridge.close().expect("close bridge");
    assert_eq!(close.active_windows_cancelled, 0);
    if let Some(shutdown) = close.async_shutdown.as_ref() {
        assert!(shutdown.shutdown_complete);
        assert_eq!(shutdown.remaining_in_flight, 0);
    }
    let host_after = host_budget.snapshot().expect("host snapshot after close");
    assert_eq!(host_after.used_bytes, 0);
    assert_eq!(
        host_after.categories.iter().map(|c| c.bytes).sum::<u64>(),
        0
    );
    let device_after = device_budget
        .snapshot()
        .expect("device snapshot after close");
    assert_eq!(device_after.used_bytes, 0);
    let runtime_stats = runtime.stats().expect("runtime stats before shutdown");
    assert_eq!(runtime_stats.current_owned_bytes, 0);
    assert_eq!(runtime_stats.current_registered_bytes, 0);
    assert_eq!(runtime_stats.inflight_operations, 0);
    drop(gpu_model);
    drop(runtime);
    let final_stats = bridge.stats();
    let final_windows = bridge.windows();

    let evidence = CudaDynamicEvidence {
        model_architecture: Some(architecture),
        windows: final_windows.len(),
        callback_resources_registered: final_stats.callback_resources_registered,
        callback_uploads: final_stats.callback_uploads,
        upload_bytes_total: final_stats.upload_bytes_total,
        upload_host_staging_bytes_total: final_stats.upload_host_staging_bytes_total,
        upload_stream_wait_ns_total: final_stats.upload_stream_wait_ns_total,
        native_consume_total: final_stats.native_consume_total,
        native_copied_bytes_total: final_stats.native_copied_bytes_total,
        fallback_observation_count: final_stats.fallback_observation_count,
        full_binding_fallback_consumptions: fallback_after_full.fallback_consumptions,
        full_binding_fallback_bytes: fallback_after_full.fallback_bytes,
        full_binding_tracked_tensors: fallback_after_full.tracked_tensors,
        full_binding_total_experts: fallback_after_full.total_experts,
        partial_fallback_consumptions: partial_fallback.fallback_consumptions,
        partial_fallback_bytes: partial_fallback.fallback_bytes,
        partial_external_consume_total: partial_external,
        recovery_external_consume_total: full_after_partial_state.total_consumptions,
        device_bytes_reserved_total: final_stats.device_bytes_reserved_total,
        device_bytes_released_total: final_stats.device_bytes_released_total,
        device_bytes_peak: final_stats.device_bytes_peak,
        device_budget_used_before_close: snapshot_before_close.device_budget.used_bytes,
        host_staging_bytes_reserved_total: final_stats.host_staging_bytes_reserved_total,
        host_staging_bytes_released_total: final_stats.host_staging_bytes_released_total,
        host_staging_bytes_peak: final_stats.host_staging_bytes_peak,
        host_budget_used_before_close: host_before.used_bytes,
        host_budget_used_after_close: host_after.used_bytes,
        device_budget_used_after_close: device_after.used_bytes,
        parity_gpu_prompt_diff: parity_gpu_prompt,
        parity_gpu_next_diff: parity_gpu_next,
        parity_cpu_prompt_diff: parity_cpu_prompt,
        parity_cpu_next_diff: parity_cpu_next,
        corrupt_prompt_logit_diff: corrupt_diff,
        injected_after_bind_demand_failures: stats_after_failure.demand_failures,
        stale_binding_rejections: bridge.stats().stale_binding_rejections,
        budget_rejection_test_passed,
        runtime_owned_bytes_before_shutdown: runtime_stats.current_owned_bytes,
        runtime_registered_bytes_before_shutdown: runtime_stats.current_registered_bytes,
        runtime_inflight_operations_before_shutdown: runtime_stats.inflight_operations,
        elapsed_ms: started.elapsed().as_millis() as u64,
        notes: vec![
            "callback-scoped CUDA demand upload/bind during active decode over public forgeCORE GpuExpertDemandHandler".to_string(),
            "native fallback counters validated: zero on full binding, positive on intentional partial binding, unchanged on subsequent full binding".to_string(),
            "F32 tiny-qwen2moe RTX 3050 fixture evidence only; F16/BF16 and other non-validated dtypes are not claimed by this fixture test (real quantized partial-offload evidence is in real_moe_cuda_execution)".to_string(),
            "no async SSD->RAM->VRAM overlap or performance claim; manual validation NOT TESTED".to_string(),
        ],
    };
    eprintln!(
        "{}",
        serde_json::to_string(&evidence).expect("serialize evidence")
    );
}

#[test]
#[ignore = "requires FORGE_TINY_QWEN2MOE=<tiny-qwen2moe GGUF>, CUDA R12.3/0013 native build and RTX 3050"]
fn cuda_dynamic_expert_service_integration_tiny_qwen2moe() {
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
    let machine = collect_machine_profile(&MachineProfileConfig::default());
    assert!(
        machine
            .devices
            .iter()
            .any(|device| device.kind != "cpu" && device.selectable),
        "no selectable CUDA device for service integration test"
    );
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
            device: Some("auto".to_string()),
            gpu_layers: Some(999),
        },
    )
    .expect("GPU runtime plan");

    let runtime = R12GpuRuntime::open(Some("cuda:0")).expect("R12 GPU runtime");
    let host_budget = Arc::new(SharedMemoryBudget::new(64 * 1024 * 1024).expect("host budget"));
    let device_budget = Arc::new(
        DeviceMemoryBudget::new(
            format!(
                "cuda:{} {}",
                runtime.device().ordinal,
                runtime.device().name
            ),
            64 * 1024 * 1024,
            0,
        )
        .expect("device budget"),
    );
    let bridge = Arc::new(new_bridge(
        &path,
        &runtime,
        Arc::clone(&host_budget),
        Arc::clone(&device_budget),
    ));
    let mut service = InferenceService::new(plan)
        .expect("service")
        .with_cuda_dynamic_expert_boundary(Arc::clone(&bridge));
    service.load().expect("service load GPU model");
    service.create_session().expect("service create session");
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
        .expect("service generate with callback-scoped CUDA dynamic experts");
    assert_eq!(report.token_ids.len(), 1);
    let evidence = service
        .cuda_dynamic_expert_evidence()
        .expect("service evidence")
        .expect("CUDA dynamic boundary attached");
    let stats = bridge.stats();
    assert!(stats.demand_requests >= 2);
    assert_eq!(stats.demand_successes, stats.demand_requests);
    assert_eq!(stats.demand_failures, 0);
    assert_eq!(stats.release_completed, stats.demand_requests);
    assert_eq!(stats.active_windows, 0);
    assert!(stats.callback_resources_registered > 0);
    assert!(stats.native_consume_total > 0);
    assert_eq!(stats.native_copied_bytes_total, 0);
    assert_eq!(stats.device_bytes_outstanding, 0);
    assert_eq!(stats.host_staging_bytes_outstanding, 0);
    assert_eq!(stats.last_fallback_consumptions, 0);
    assert_eq!(stats.last_fallback_bytes, 0);
    assert_eq!(stats.last_fallback_tracked_tensors, 6);
    assert_eq!(stats.last_fallback_total_experts, 24);
    let native_state = evidence
        .native_streaming_state
        .as_ref()
        .expect("native streaming state");
    assert_eq!(native_state.live_resources, 0);
    assert_eq!(native_state.bound_resources, 0);
    assert_eq!(native_state.copied_bytes, 0);
    assert_eq!(evidence.native_live_resources, Some(0));
    assert_eq!(evidence.native_bound_resources, Some(0));
    let fallback = evidence
        .context_fallback
        .as_ref()
        .expect("context fallback observation");
    assert_eq!(fallback.tracked_tensors, 6);
    assert_eq!(fallback.total_experts, 24);
    assert_eq!(fallback.fallback_consumptions, 0);
    assert_eq!(fallback.fallback_bytes, 0);
    assert_eq!(evidence.bridge.stats.demand_requests, stats.demand_requests);
    let pipeline_report = service.status().hybrid_pipeline;
    assert_eq!(
        pipeline_report.backend,
        PipelineResidencyBackend::RamforgeManagedExternalBridge
    );
    assert_eq!(pipeline_report.stage, HybridPipelineStage::Ready);
    assert!(pipeline_report.native_execution_observed);
    assert!(pipeline_report.residency.ramforge_managed_entries >= 1);
    assert!(pipeline_report.cache.telemetry_available);
    assert!(pipeline_report.transfers.provider_async_available);
    assert!(pipeline_report.scheduling.requests_completed >= 1);
    assert!(
        pipeline_report
            .scheduling
            .decisions
            .get("admit")
            .copied()
            .unwrap_or(0)
            >= 1
    );
    assert_eq!(
        service.execution_policy_report().hybrid_pipeline.stage,
        pipeline_report.stage
    );
    let unload = service.unload_with_report();
    assert!(unload.errors.is_empty());
    assert_eq!(
        unload
            .hybrid_pipeline
            .as_ref()
            .expect("unload pipeline")
            .stage,
        HybridPipelineStage::Released
    );
    assert_eq!(
        service.status().hybrid_pipeline.stage,
        HybridPipelineStage::Released
    );
    drop(service);
    let close = bridge.close().expect("close service bridge");
    assert_eq!(close.active_windows_cancelled, 0);
    assert_eq!(host_budget.snapshot().expect("host budget").used_bytes, 0);
    assert_eq!(
        device_budget.snapshot().expect("device budget").used_bytes,
        0
    );
    let runtime_stats = runtime.stats().expect("runtime stats");
    assert_eq!(runtime_stats.current_owned_bytes, 0);
    assert_eq!(runtime_stats.current_registered_bytes, 0);
    assert_eq!(runtime_stats.inflight_operations, 0);
    eprintln!(
        "{}",
        serde_json::to_string(&serde_json::json!({
            "label": "service-callback-scoped-cuda-dynamic-expert",
            "token_ids": report.token_ids,
            "demand_requests": stats.demand_requests,
            "callback_resources_registered": stats.callback_resources_registered,
            "native_consume_total": stats.native_consume_total,
            "native_copied_bytes_total": stats.native_copied_bytes_total,
            "fallback_consumptions": stats.last_fallback_consumptions,
            "fallback_bytes": stats.last_fallback_bytes,
            "device_budget_used_after_close": device_budget.snapshot().expect("device budget").used_bytes,
            "host_budget_used_after_close": host_budget.snapshot().expect("host budget").used_bytes,
        }))
        .expect("serialize service evidence")
    );
}

#[test]
#[ignore = "requires FORGE_TINY_QWEN2MOE=<tiny-qwen2moe GGUF>, CUDA R12.3/0013 native build and RTX 3050"]
fn cuda_dynamic_expert_tiny_qwen2moe_provider_async_progress_drain() {
    let Some(path) = std::env::var_os("FORGE_TINY_QWEN2MOE").map(PathBuf::from) else {
        eprintln!("SKIP: FORGE_TINY_QWEN2MOE not set");
        return;
    };
    if !path.is_file() {
        eprintln!("SKIP: FORGE_TINY_QWEN2MOE fixture missing");
        return;
    }
    forge_core::model::set_log_quiet(true);
    let runtime = R12GpuRuntime::open(Some("cuda:0")).expect("R12 GPU runtime");
    let gpu_model = load_gpu_model(&path, &runtime);
    let host_budget = Arc::new(SharedMemoryBudget::new(64 * 1024 * 1024).expect("host budget"));
    let device_budget = Arc::new(
        DeviceMemoryBudget::new(
            format!(
                "cuda:{} {}",
                runtime.device().ordinal,
                runtime.device().name
            ),
            64 * 1024 * 1024,
            0,
        )
        .expect("device budget"),
    );
    let bridge = new_bridge(
        &path,
        &runtime,
        Arc::clone(&host_budget),
        Arc::clone(&device_budget),
    )
    .with_provider_async_transfers(ProviderExpertTransferPolicy {
        max_pending_jobs: 2,
        max_staging_bytes: 64 * 1024 * 1024,
    })
    .expect("enable provider async expert transfers");
    let pipeline = Arc::new(HybridPipelineCoordinator::new());
    bridge.set_pipeline_coordinator(Some(Arc::clone(&pipeline)));
    let mut session = new_session(&gpu_model, &bridge);
    let prompt = decode_at(&mut session, &PROMPT_TOKENS, 0);
    let next = decode_at(&mut session, &[3], 2);
    assert!(!prompt.is_empty() && !next.is_empty());
    assert_zero_native_and_budget_residue(&session, &bridge, "async progress drain");
    drop(session);
    let stats = bridge.stats();
    assert!(stats.provider_async_transfers_enabled);
    assert!(stats.provider_async_submitted_jobs > 0);
    assert_eq!(
        stats.provider_async_completed_jobs,
        stats.provider_async_submitted_jobs
    );
    assert_eq!(stats.provider_async_failed_jobs, 0);
    assert_eq!(stats.provider_async_publication_failures, 0);
    assert_eq!(stats.provider_async_staging_bytes_outstanding, 0);
    assert_eq!(
        stats.provider_async_submitted_jobs.saturating_sub(
            stats
                .provider_async_completed_jobs
                .saturating_add(stats.provider_async_failed_jobs)
        ),
        0,
        "all provider async jobs must be retired with completion proof"
    );
    assert!(stats.provider_async_max_pending_observed <= 2);
    assert!(!stats.provider_async_adaptive_residency_enabled);
    assert_eq!(stats.provider_async_adaptive_windows, 0);
    assert_eq!(stats.provider_async_effective_pending_limit, 2);
    assert!(stats.provider_async_progress_polls > 0);
    assert!(
        stats
            .provider_async_reaped_completed_jobs
            .saturating_add(stats.provider_async_blocking_drains)
            > 0
    );
    let snapshot = bridge.snapshot().expect("bridge snapshot");
    assert_eq!(snapshot.stats.active_windows, 0);
    let close = bridge.close().expect("close bridge");
    assert_eq!(close.active_windows_cancelled, 0);
    assert_eq!(host_budget.snapshot().expect("host budget").used_bytes, 0);
    assert_eq!(
        device_budget.snapshot().expect("device budget").used_bytes,
        0
    );
    eprintln!(
        "{}",
        serde_json::json!({
            "label": "provider-async-progress-drain",
            "submitted_jobs": stats.provider_async_submitted_jobs,
            "completed_jobs": stats.provider_async_completed_jobs,
            "progress_polls": stats.provider_async_progress_polls,
            "reaped_completed_jobs": stats.provider_async_reaped_completed_jobs,
            "blocking_drains": stats.provider_async_blocking_drains,
            "max_pending_observed": stats.provider_async_max_pending_observed,
        })
    );
}

#[test]
#[ignore = "requires FORGE_TINY_QWEN2MOE=<tiny-qwen2moe GGUF>, CUDA R12.3/0013 native build and RTX 3050"]
fn cuda_dynamic_expert_tiny_qwen2moe_adaptive_provider_async_drain() {
    let Some(path) = std::env::var_os("FORGE_TINY_QWEN2MOE").map(PathBuf::from) else {
        eprintln!("SKIP: FORGE_TINY_QWEN2MOE not set");
        return;
    };
    if !path.is_file() {
        eprintln!("SKIP: FORGE_TINY_QWEN2MOE fixture missing");
        return;
    }
    forge_core::model::set_log_quiet(true);
    let runtime = R12GpuRuntime::open(Some("cuda:0")).expect("R12 GPU runtime");
    let gpu_model = load_gpu_model(&path, &runtime);
    let host_budget = Arc::new(SharedMemoryBudget::new(64 * 1024 * 1024).expect("host budget"));
    let device_budget = Arc::new(
        DeviceMemoryBudget::new(
            format!(
                "cuda:{} {}",
                runtime.device().ordinal,
                runtime.device().name
            ),
            64 * 1024 * 1024,
            0,
        )
        .expect("device budget"),
    );
    let adaptive = AdaptiveResidencyPolicy {
        enabled: true,
        min_pending_expert_transfers: 1,
        max_pending_expert_transfers: 4,
    };
    let bridge = new_bridge(
        &path,
        &runtime,
        Arc::clone(&host_budget),
        Arc::clone(&device_budget),
    )
    .with_provider_async_transfers(ProviderExpertTransferPolicy {
        max_pending_jobs: 2,
        max_staging_bytes: 64 * 1024 * 1024,
    })
    .expect("enable provider async expert transfers")
    .with_adaptive_residency(adaptive)
    .expect("enable adaptive residency policy");
    assert_eq!(bridge.adaptive_residency_policy(), Some(adaptive));
    let pipeline = Arc::new(HybridPipelineCoordinator::new());
    bridge.set_pipeline_coordinator(Some(Arc::clone(&pipeline)));
    let mut session = new_session(&gpu_model, &bridge);
    let prompt = decode_at(&mut session, &PROMPT_TOKENS, 0);
    let next = decode_at(&mut session, &[3], 2);
    let third = decode_at(&mut session, &[4], 3);
    assert!(!prompt.is_empty() && !next.is_empty() && !third.is_empty());
    assert_zero_native_and_budget_residue(&session, &bridge, "adaptive async drain");
    drop(session);
    let stats = bridge.stats();
    assert!(stats.provider_async_transfers_enabled);
    assert!(stats.provider_async_adaptive_residency_enabled);
    assert!(stats.provider_async_submitted_jobs > 0);
    assert_eq!(
        stats.provider_async_completed_jobs,
        stats.provider_async_submitted_jobs
    );
    assert_eq!(stats.provider_async_failed_jobs, 0);
    assert_eq!(stats.provider_async_publication_failures, 0);
    assert_eq!(stats.provider_async_staging_bytes_outstanding, 0);
    assert!(stats.provider_async_adaptive_windows > 0);
    assert!(stats.provider_async_adaptive_min_pending_jobs_limit == 1);
    assert!(stats.provider_async_adaptive_max_pending_jobs_limit == 4);
    assert!(stats.provider_async_effective_pending_limit >= 1);
    assert!(stats.provider_async_effective_pending_limit <= 4);
    assert!(stats.provider_async_effective_pending_limit_max <= 4);
    assert!(stats.provider_async_adaptive_last_decision.is_some());
    let snapshot = bridge.snapshot().expect("bridge snapshot");
    assert_eq!(snapshot.stats.active_windows, 0);
    let close = bridge.close().expect("close bridge");
    assert_eq!(close.active_windows_cancelled, 0);
    assert_eq!(host_budget.snapshot().expect("host budget").used_bytes, 0);
    assert_eq!(
        device_budget.snapshot().expect("device budget").used_bytes,
        0
    );
    eprintln!(
        "{}",
        serde_json::json!({
            "label": "adaptive-provider-async-drain",
            "submitted_jobs": stats.provider_async_submitted_jobs,
            "completed_jobs": stats.provider_async_completed_jobs,
            "progress_polls": stats.provider_async_progress_polls,
            "reaped_completed_jobs": stats.provider_async_reaped_completed_jobs,
            "blocking_drains": stats.provider_async_blocking_drains,
            "max_pending_observed": stats.provider_async_max_pending_observed,
            "adaptive_windows": stats.provider_async_adaptive_windows,
            "adaptive_grow_steps": stats.provider_async_adaptive_grow_steps,
            "adaptive_shrink_steps": stats.provider_async_adaptive_shrink_steps,
            "effective_pending_limit": stats.provider_async_effective_pending_limit,
            "effective_pending_limit_min": stats.provider_async_effective_pending_limit_min,
            "effective_pending_limit_max": stats.provider_async_effective_pending_limit_max,
            "last_decision": stats.provider_async_adaptive_last_decision,
        })
    );
}

fn new_large_bridge(
    path: &Path,
    runtime: &R12GpuRuntime,
    host_budget: Arc<SharedMemoryBudget>,
    device_budget: Arc<DeviceMemoryBudget>,
) -> CudaDynamicExpertBridge {
    CudaDynamicExpertBridge::new_async_with_budgets(
        path,
        ExpertCacheConfig {
            weight: WeightStreamingConfig {
                resident_capacity_bytes: 768 * 1024 * 1024,
                staging_bytes: 256 * 1024 * 1024,
            },
            prefetch: PrefetchConfig::demand_only(),
        },
        AsyncStreamingConfig {
            worker_count: 2,
            queue_capacity: 32,
        },
        host_budget,
        device_budget,
        runtime,
    )
    .expect("build large CUDA dynamic expert bridge")
}

#[test]
#[ignore = "requires FORGE_TINY_QWEN2MOE=<tiny-qwen2moe GGUF>, CUDA build and RTX 3050"]
fn cuda_dynamic_expert_provider_upload_normal_completion_diagnostics_and_shutdown() {
    let Some(path) = std::env::var_os("FORGE_TINY_QWEN2MOE").map(PathBuf::from) else {
        eprintln!("SKIP: FORGE_TINY_QWEN2MOE not set");
        return;
    };
    if !path.is_file() {
        eprintln!("SKIP: FORGE_TINY_QWEN2MOE fixture missing");
        return;
    }
    forge_core::model::set_log_quiet(true);
    let runtime = R12GpuRuntime::open(Some("cuda:0")).expect("R12 GPU runtime");
    let gpu_model = load_gpu_model(&path, &runtime);
    let host_budget = Arc::new(SharedMemoryBudget::new(64 * 1024 * 1024).expect("host budget"));
    let device_budget = Arc::new(
        DeviceMemoryBudget::new(
            format!(
                "cuda:{} {}",
                runtime.device().ordinal,
                runtime.device().name
            ),
            64 * 1024 * 1024,
            0,
        )
        .expect("device budget"),
    );
    let bridge = new_bridge(
        &path,
        &runtime,
        Arc::clone(&host_budget),
        Arc::clone(&device_budget),
    )
    .with_provider_async_transfers(ProviderExpertTransferPolicy {
        max_pending_jobs: 2,
        max_staging_bytes: 64 * 1024 * 1024,
    })
    .expect("enable provider async expert transfers");
    let mut session = new_session(&gpu_model, &bridge);
    let prompt = decode_at(&mut session, &PROMPT_TOKENS, 0);
    let next = decode_at(&mut session, &[3], 2);
    assert!(!prompt.is_empty() && !next.is_empty());
    assert_zero_native_and_budget_residue(&session, &bridge, "provider lifecycle normal");
    let snapshot = bridge.snapshot().expect("snapshot");
    assert!(snapshot.stats.provider_async_submitted_jobs > 0);
    assert_eq!(
        snapshot.stats.provider_async_completed_jobs,
        snapshot.stats.provider_async_submitted_jobs
    );
    assert_eq!(
        snapshot.stats.callback_upload_submitted_total,
        snapshot.stats.provider_async_submitted_jobs
    );
    assert!(snapshot.stats.callback_upload_submission_not_started_total > 0);
    assert!(snapshot.stats.callback_upload_completion_observed_jobs > 0);
    assert!(snapshot.stats.callback_upload_fully_released_terminal_jobs > 0);
    assert!(!snapshot.stats.callback_active);
    assert_eq!(snapshot.stats.callback_upload_pending_uploads, 0);
    assert_eq!(snapshot.stats.callback_upload_abandoned_retained_jobs, 0);
    assert_eq!(
        snapshot
            .stats
            .callback_upload_owner_thread_retirement_pending_jobs,
        0
    );
    assert_eq!(snapshot.stats.callback_upload_failed_retained_jobs, 0);
    assert!(!snapshot.stats.callback_upload_shutdown_blocked);
    assert!(!snapshot.callback_uploads.is_empty());
    for report in &snapshot.callback_uploads {
        assert!(
            report.fully_released_terminal,
            "upload report not terminal: {report:?}"
        );
        assert_eq!(
            report.stage,
            CudaDynamicExpertCallbackUploadStage::FullyReleasedTerminal
        );
        assert!(!report.callback_active);
        assert!(!report.submission_not_started);
        assert!(report.upload_submitted);
        assert!(report.completion_observed);
        assert!(!report.abandoned_retained);
        assert!(!report.owner_thread_retirement_pending);
        assert!(!report.shutdown_blocked);
        assert!(report.provider_job_id.is_some());
    }
    drop(session);
    let shutdown = bridge.try_shutdown().expect("retryable shutdown clean");
    assert_eq!(shutdown.active_windows_cancelled, 0);
    assert_eq!(host_budget.snapshot().expect("host").used_bytes, 0);
    assert_eq!(device_budget.snapshot().expect("device").used_bytes, 0);
    drop(bridge);
    drop(gpu_model);
    let runtime_stats = runtime.runtime().stats().expect("runtime stats");
    assert_eq!(runtime_stats.current_owned_bytes, 0);
    assert_eq!(runtime_stats.current_registered_bytes, 0);
    assert_eq!(runtime_stats.inflight_operations, 0);
    runtime.shutdown().expect("runtime shutdown");
}

#[test]
#[ignore = "requires FORGE_TINY_QWEN2MOE=<tiny-qwen2moe GGUF>, CUDA build and RTX 3050"]
fn cuda_dynamic_expert_provider_upload_cancelled_before_submission_repeats_cleanly() {
    let Some(path) = std::env::var_os("FORGE_TINY_QWEN2MOE").map(PathBuf::from) else {
        eprintln!("SKIP: FORGE_TINY_QWEN2MOE not set");
        return;
    };
    if !path.is_file() {
        eprintln!("SKIP: FORGE_TINY_QWEN2MOE fixture missing");
        return;
    }
    forge_core::model::set_log_quiet(true);
    let runtime = R12GpuRuntime::open(Some("cuda:0")).expect("R12 GPU runtime");
    let gpu_model = load_gpu_model(&path, &runtime);
    let host_budget = Arc::new(SharedMemoryBudget::new(64 * 1024 * 1024).expect("host budget"));
    let device_budget = Arc::new(
        DeviceMemoryBudget::new(
            format!(
                "cuda:{} {}",
                runtime.device().ordinal,
                runtime.device().name
            ),
            64 * 1024 * 1024,
            0,
        )
        .expect("device budget"),
    );
    let bridge = new_bridge(
        &path,
        &runtime,
        Arc::clone(&host_budget),
        Arc::clone(&device_budget),
    )
    .with_provider_async_transfers(ProviderExpertTransferPolicy {
        max_pending_jobs: 2,
        max_staging_bytes: 64 * 1024 * 1024,
    })
    .expect("enable provider async expert transfers");
    let cancellation = bridge.provider_upload_cancellation();
    for cycle in 0..2u64 {
        cancellation.request_cancel();
        let mut session = new_session(&gpu_model, &bridge);
        let error = session
            .decode_tokens(&PROMPT_TOKENS, 0)
            .expect_err("pre-submission cancelled provider upload must abort decode");
        let message = error.to_string();
        assert!(
            message.contains("cancelled before provider submission"),
            "cycle {cycle}: unexpected cancellation error: {message}"
        );
        cancellation.clear();
        let snapshot = bridge.snapshot().expect("snapshot");
        assert_eq!(snapshot.stats.active_windows, 0);
        assert_eq!(snapshot.stats.callback_upload_pending_uploads, 0);
        assert_eq!(snapshot.stats.callback_upload_abandoned_retained_jobs, 0);
        assert_eq!(snapshot.stats.callback_upload_failed_retained_jobs, 0);
        assert!(!snapshot.stats.callback_upload_shutdown_blocked);
        assert_eq!(
            snapshot
                .stats
                .callback_upload_cancelled_before_submission_total,
            cycle + 1
        );
        assert_eq!(snapshot.stats.provider_async_submitted_jobs, 0);
        assert!(snapshot.stats.callback_upload_cancellation_requested_total > cycle);
        assert_eq!(snapshot.stats.host_staging_bytes_outstanding, 0);
        assert_eq!(device_budget.snapshot().expect("device").used_bytes, 0);
        assert!(snapshot.callback_uploads.iter().any(|report| {
            report.cancellation_outcome
                == Some(ramforge_runtime::CudaCancellationOutcome::CancelledResourcesReleased)
                && report.fully_released_terminal
                && report.stage == CudaDynamicExpertCallbackUploadStage::FullyReleasedTerminal
        }));
        drop(session);
        assert!(
            bridge
                .snapshot()
                .expect("snapshot after drop")
                .stats
                .callback_upload_pending_uploads
                == 0
        );
    }
    let shutdown = bridge
        .try_shutdown()
        .expect("shutdown after repeated pre-cancel");
    assert_eq!(shutdown.active_windows_cancelled, 0);
    let stats = bridge.stats();
    assert_eq!(stats.provider_async_submitted_jobs, 0);
    assert!(stats.callback_upload_cancelled_before_submission_total >= 2);
    assert!(stats.callback_upload_fully_released_terminal_jobs >= 2);
    assert_eq!(host_budget.snapshot().expect("host").used_bytes, 0);
    assert_eq!(device_budget.snapshot().expect("device").used_bytes, 0);
    drop(bridge);
    drop(gpu_model);
    runtime.shutdown().expect("runtime shutdown");
}

#[test]
#[ignore = "requires FORGE_DYNAMIC_EXPERT_LARGE_QWEN2MOE=<large-slice qwen2moe fixture>, CUDA build and RTX 3050"]
fn cuda_dynamic_expert_provider_upload_pending_cancel_abandon_drain_and_resources_retained() {
    let Some(path) = std::env::var_os("FORGE_DYNAMIC_EXPERT_LARGE_QWEN2MOE").map(PathBuf::from)
    else {
        eprintln!("SKIP: FORGE_DYNAMIC_EXPERT_LARGE_QWEN2MOE not set");
        return;
    };
    if !path.is_file() {
        eprintln!("SKIP: FORGE_DYNAMIC_EXPERT_LARGE_QWEN2MOE fixture missing");
        return;
    }
    forge_core::model::set_log_quiet(true);
    let runtime = R12GpuRuntime::open(Some("cuda:0")).expect("R12 GPU runtime");
    let gpu_model = load_gpu_model(&path, &runtime);
    let host_budget = Arc::new(SharedMemoryBudget::new(3072 * 1024 * 1024).expect("host budget"));
    let device_budget = Arc::new(
        DeviceMemoryBudget::new(
            format!(
                "cuda:{} {}",
                runtime.device().ordinal,
                runtime.device().name
            ),
            64 * 1024 * 1024,
            0,
        )
        .expect("device budget"),
    );
    let bridge = new_large_bridge(
        &path,
        &runtime,
        Arc::clone(&host_budget),
        Arc::clone(&device_budget),
    )
    .with_provider_async_transfers(ProviderExpertTransferPolicy {
        max_pending_jobs: 1,
        max_staging_bytes: 256 * 1024 * 1024,
    })
    .expect("enable provider async expert transfers");
    let cancellation = bridge.provider_upload_cancellation();
    let cancel_thread = {
        let cancellation = cancellation.clone();
        let runtime_arc = runtime.runtime_arc();
        std::thread::spawn(move || {
            let deadline = Instant::now() + Duration::from_secs(5);
            while Instant::now() < deadline {
                if runtime_arc
                    .expert_transfer_stats()
                    .map(|stats| stats.submitted_jobs > 0)
                    .unwrap_or(false)
                {
                    break;
                }
                std::thread::sleep(Duration::from_micros(200));
            }
            cancellation.request_cancel();
        })
    };
    let mut session = new_session(&gpu_model, &bridge);
    let error = session
        .decode_tokens(&PROMPT_TOKENS, 0)
        .expect_err("cancelled pending provider upload must abort callback/decode");
    cancel_thread.join().expect("cancel thread");
    cancellation.clear();
    assert!(!error.to_string().is_empty());
    let provider_pending_observed = runtime
        .runtime()
        .expert_transfer_stats()
        .map(|stats| stats.inflight_jobs > 0)
        .unwrap_or(false);
    let mut saw_busy = false;
    if provider_pending_observed {
        match bridge.try_shutdown() {
            Err(CudaDynamicExpertError::Busy(message)) => {
                saw_busy = true;
                assert!(
                    message.contains("pending_callback_uploads"),
                    "unexpected busy detail: {message}"
                );
            }
            other => panic!(
                "expected Busy while callback upload is pending owner-thread drain: {other:?}"
            ),
        }
    }

    let pending_snapshot = bridge.snapshot().expect("pending snapshot");
    let pending_stats = pending_snapshot.stats.clone();
    assert!(!pending_stats.callback_active);
    assert!(pending_stats.callback_upload_cancellation_requested_total >= 1);
    assert!(pending_stats.callback_upload_non_interruptible_pending_total >= 1);
    assert!(pending_stats.callback_upload_abandoned_retained_jobs >= 1);
    assert!(pending_stats.callback_upload_owner_thread_retirement_pending_jobs >= 1);
    assert!(pending_stats.callback_upload_returned_pending_total >= 1);
    assert!(pending_stats.callback_upload_shutdown_blocked);
    assert!(pending_stats.callback_upload_pending_uploads >= 1);
    assert_eq!(pending_stats.callback_upload_failed_retained_jobs, 0);
    assert!(!pending_stats.callback_upload_process_restart_required);
    assert!(pending_stats.device_bytes_outstanding > 0);
    assert!(pending_stats.host_staging_bytes_outstanding > 0);
    assert!(pending_stats.provider_async_staging_bytes_outstanding > 0);
    let abandoned_reports: Vec<_> = pending_snapshot
        .callback_uploads
        .iter()
        .filter(|report| report.abandoned_retained)
        .cloned()
        .collect();
    assert!(!abandoned_reports.is_empty());
    for report in &abandoned_reports {
        assert!(report.callback_returned_pending);
        assert!(report.owner_thread_retirement_pending);
        assert!(report.shutdown_blocked);
        assert!(!report.failed_retained_restart_required);
        assert!(!report.fully_released_terminal);
        assert_eq!(
            report.stage,
            CudaDynamicExpertCallbackUploadStage::CallbackReturnedWhilePending
        );
        assert!(report.provider_job_id.is_some());
    }
    // While the abandoned callback upload's destination owner/staging/device
    // budget remain pending owner-thread drain, memory cannot be reused and the
    // bridge is not clean.
    assert_eq!(
        device_budget.snapshot().expect("device").used_bytes,
        pending_stats.device_bytes_outstanding
    );
    assert!(device_budget
        .reserve("reuse-while-callback-upload-pending", 1)
        .is_err());
    assert!(bridge.is_clean_for_new_context().is_err());
    drop(session);
    let deadline = Instant::now() + Duration::from_secs(20);
    let mut shutdown_clean = false;
    while Instant::now() < deadline {
        match bridge.try_shutdown() {
            Ok(_) => {
                shutdown_clean = true;
                break;
            }
            Err(CudaDynamicExpertError::Busy(_)) => {
                saw_busy = true;
                std::thread::sleep(Duration::from_millis(1));
            }
            Err(error) => panic!("unexpected shutdown error after abandon drain: {error}"),
        }
    }
    assert!(
        shutdown_clean,
        "pending callback uploads did not drain in time"
    );
    let final_snapshot = bridge.snapshot().expect("terminal snapshot");
    let final_stats = final_snapshot.stats.clone();
    assert!(!final_stats.callback_active);
    assert_eq!(final_stats.callback_upload_pending_uploads, 0);
    assert_eq!(final_stats.callback_upload_abandoned_retained_jobs, 0);
    assert_eq!(
        final_stats.callback_upload_owner_thread_retirement_pending_jobs,
        0
    );
    assert_eq!(final_stats.callback_upload_failed_retained_jobs, 0);
    assert!(!final_stats.callback_upload_shutdown_blocked);
    assert_eq!(final_stats.device_bytes_outstanding, 0);
    assert_eq!(final_stats.host_staging_bytes_outstanding, 0);
    assert_eq!(final_stats.provider_async_staging_bytes_outstanding, 0);
    assert_eq!(
        final_stats.provider_async_completed_jobs,
        final_stats.provider_async_submitted_jobs
    );
    assert!(final_stats.callback_upload_abandoned_completed_released_total >= 1);
    assert!(
        final_stats.callback_upload_fully_released_terminal_jobs >= abandoned_reports.len() as u64
    );
    assert!(saw_busy || !provider_pending_observed);
    for report in final_snapshot
        .callback_uploads
        .iter()
        .filter(|report| report.abandoned)
    {
        assert!(report.fully_released_terminal, "{report:?}");
        assert_eq!(
            report.stage,
            CudaDynamicExpertCallbackUploadStage::FullyReleasedTerminal
        );
        assert!(!report.abandoned_retained);
        assert!(!report.owner_thread_retirement_pending);
        assert!(!report.callback_returned_pending);
        assert!(!report.shutdown_blocked);
        assert!(report.completion_observed);
    }
    assert_eq!(host_budget.snapshot().expect("host").used_bytes, 0);
    assert_eq!(device_budget.snapshot().expect("device").used_bytes, 0);
    let reuse_reservation = device_budget
        .reserve("reuse-after-callback-upload-drain", 1)
        .expect("device budget reusable only after terminal drain");
    device_budget
        .cancel_reservation(reuse_reservation)
        .expect("cancel reuse probe");
    assert!(bridge.is_clean_for_new_context().is_ok());
    drop(bridge);
    drop(gpu_model);
    let runtime_stats = runtime.runtime().stats().expect("runtime stats");
    assert_eq!(runtime_stats.inflight_operations, 0);
    assert_eq!(runtime_stats.current_registered_bytes, 0);
    runtime.shutdown().expect("runtime shutdown");
    eprintln!(
        "{}",
        serde_json::json!({
            "label": "dynamic-expert-pending-cancel-abandon-drain",
            "abandoned_reports": abandoned_reports.len(),
            "provider_pending_observed": provider_pending_observed,
            "saw_busy": saw_busy,
            "submitted_jobs": final_stats.provider_async_submitted_jobs,
            "completed_jobs": final_stats.provider_async_completed_jobs,
            "non_interruptible_pending_total": final_stats.callback_upload_non_interruptible_pending_total,
            "abandoned_completed_released_total": final_stats.callback_upload_abandoned_completed_released_total,
            "fully_released_terminal_jobs": final_stats.callback_upload_fully_released_terminal_jobs,
        })
    );
}

#[test]
#[ignore = "requires FORGE_TINY_QWEN2MOE=<tiny-qwen2moe GGUF>, CUDA build and RTX 3050"]
fn cuda_dynamic_expert_provider_upload_cancellation_race_reports_honest_outcomes() {
    let Some(path) = std::env::var_os("FORGE_TINY_QWEN2MOE").map(PathBuf::from) else {
        eprintln!("SKIP: FORGE_TINY_QWEN2MOE not set");
        return;
    };
    if !path.is_file() {
        eprintln!("SKIP: FORGE_TINY_QWEN2MOE fixture missing");
        return;
    }
    forge_core::model::set_log_quiet(true);
    let runtime = R12GpuRuntime::open(Some("cuda:0")).expect("R12 GPU runtime");
    let gpu_model = load_gpu_model(&path, &runtime);
    let host_budget = Arc::new(SharedMemoryBudget::new(64 * 1024 * 1024).expect("host budget"));
    let device_budget = Arc::new(
        DeviceMemoryBudget::new(
            format!(
                "cuda:{} {}",
                runtime.device().ordinal,
                runtime.device().name
            ),
            64 * 1024 * 1024,
            0,
        )
        .expect("device budget"),
    );
    let bridge = new_bridge(
        &path,
        &runtime,
        Arc::clone(&host_budget),
        Arc::clone(&device_budget),
    )
    .with_provider_async_transfers(ProviderExpertTransferPolicy {
        max_pending_jobs: 2,
        max_staging_bytes: 64 * 1024 * 1024,
    })
    .expect("enable provider async expert transfers");
    let cancellation = bridge.provider_upload_cancellation();
    let baseline = bridge.stats();
    let baseline_outcomes = baseline.callback_upload_cancellation_requested_total
        + baseline.callback_upload_cancelled_before_submission_total
        + baseline.callback_upload_completed_before_cancellation_total
        + baseline.callback_upload_non_interruptible_pending_total;
    let mut observed_race_outcome = false;
    'attempts: for attempt in 0..24u32 {
        cancellation.clear();
        let baseline_submitted = runtime
            .runtime()
            .expert_transfer_stats()
            .expect("provider stats")
            .submitted_jobs;
        let cancel_thread = {
            let cancellation = cancellation.clone();
            let runtime_arc = runtime.runtime_arc();
            std::thread::spawn(move || {
                let deadline = Instant::now() + Duration::from_secs(2);
                while Instant::now() < deadline {
                    if runtime_arc
                        .expert_transfer_stats()
                        .map(|stats| stats.submitted_jobs > baseline_submitted)
                        .unwrap_or(false)
                    {
                        break;
                    }
                    std::thread::sleep(Duration::from_micros(50));
                }
                if attempt > 0 {
                    std::thread::sleep(Duration::from_micros(u64::from(attempt % 4) * 50));
                }
                cancellation.request_cancel();
            })
        };
        let mut session = new_session(&gpu_model, &bridge);
        let result = session.decode_tokens(&PROMPT_TOKENS, 0);
        cancel_thread.join().expect("cancel thread");
        cancellation.clear();
        if result.is_ok() {
            assert_zero_native_and_budget_residue(&session, &bridge, "completed race outcome");
        }
        drop(session);
        let drain_deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let drain = bridge
                .drain_pending_provider_uploads()
                .expect("drain pending callback uploads");
            if drain.pending_after == 0 {
                break;
            }
            assert!(
                Instant::now() < drain_deadline,
                "race attempt {attempt} pending callback upload did not drain"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        let snapshot = bridge.snapshot().expect("race snapshot");
        assert_eq!(snapshot.stats.callback_upload_pending_uploads, 0);
        assert_eq!(snapshot.stats.callback_upload_abandoned_retained_jobs, 0);
        assert_eq!(snapshot.stats.callback_upload_failed_retained_jobs, 0);
        assert!(!snapshot.stats.callback_upload_process_restart_required);
        assert!(!snapshot.stats.callback_upload_shutdown_blocked);
        assert_eq!(snapshot.stats.device_bytes_outstanding, 0);
        assert_eq!(snapshot.stats.host_staging_bytes_outstanding, 0);
        assert_eq!(snapshot.stats.provider_async_staging_bytes_outstanding, 0);
        assert_eq!(
            snapshot.stats.provider_async_completed_jobs,
            snapshot.stats.provider_async_submitted_jobs
        );
        assert_eq!(device_budget.snapshot().expect("device").used_bytes, 0);
        let total_outcomes = snapshot.stats.callback_upload_cancellation_requested_total
            + snapshot
                .stats
                .callback_upload_cancelled_before_submission_total
            + snapshot
                .stats
                .callback_upload_completed_before_cancellation_total
            + snapshot
                .stats
                .callback_upload_non_interruptible_pending_total;
        if total_outcomes > baseline_outcomes {
            observed_race_outcome = true;
        }
        for report in snapshot
            .callback_uploads
            .iter()
            .filter(|report| report.cancellation_requested || report.cancellation_outcome.is_some())
        {
            let outcome = report.cancellation_outcome.expect("cancellation outcome");
            assert!(
                matches!(
                    outcome,
                    ramforge_runtime::CudaCancellationOutcome::CancelledBeforeSubmission
                        | ramforge_runtime::CudaCancellationOutcome::CancelledResourcesReleased
                        | ramforge_runtime::CudaCancellationOutcome::CancellationRequestedNotInterruptible
                        | ramforge_runtime::CudaCancellationOutcome::CompletedBeforeCancellation
                ),
                "unexpected callback cancellation outcome: {outcome:?}"
            );
            assert!(report.fully_released_terminal, "{report:?}");
        }
        if observed_race_outcome && attempt >= 3 {
            break 'attempts;
        }
    }
    assert!(
        observed_race_outcome,
        "concurrent cancellation never produced an honest observed race outcome"
    );
    let final_stats = bridge.stats();
    assert_eq!(final_stats.callback_upload_failed_retained_jobs, 0);
    assert!(!final_stats.callback_upload_process_restart_required);
    let shutdown = bridge
        .try_shutdown()
        .expect("shutdown after cancellation races");
    assert_eq!(shutdown.active_windows_cancelled, 0);
    assert_eq!(host_budget.snapshot().expect("host").used_bytes, 0);
    assert_eq!(device_budget.snapshot().expect("device").used_bytes, 0);
    drop(bridge);
    drop(gpu_model);
    runtime.shutdown().expect("runtime shutdown");
    eprintln!(
        "{}",
        serde_json::json!({
            "label": "dynamic-expert-provider-upload-cancellation-race",
            "cancellation_requested_total": final_stats.callback_upload_cancellation_requested_total,
            "cancelled_before_submission_total": final_stats.callback_upload_cancelled_before_submission_total,
            "completed_before_cancellation_total": final_stats.callback_upload_completed_before_cancellation_total,
            "non_interruptible_pending_total": final_stats.callback_upload_non_interruptible_pending_total,
            "submitted_jobs": final_stats.provider_async_submitted_jobs,
            "completed_jobs": final_stats.provider_async_completed_jobs,
        })
    );
}
