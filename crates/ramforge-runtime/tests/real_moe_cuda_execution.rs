#![recursion_limit = "256"]

//! Real RTX 3050 validation of callback-scoped CUDA dynamic-expert execution
//! on the existing local non-fixture DeepSeek-Coder-V2-Lite Q4_K_M artifact.
//!
//! Requires `FORGE_REAL_MOE_DEEPSEEK_GGUF=<DeepSeek GGUF>`, the verified
//! CUDA-enabled native toolchain and a physical CUDA device. The test uses a
//! bounded partial GPU offload (`FORGE_REAL_MOE_GPU_LAYERS`, default 4) so the
//! last MoE layers are CUDA-resident while earlier layers stay on native CPU
//! model storage; it never loads or executes the 177B artifact.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use forge_core::DType;
use ramforge_core::GgufDataSource;
use ramforge_runtime::{
    CudaDynamicExpertBridge, CudaDynamicExpertWindowReport, DeviceKind, DeviceMemoryBudget,
    DeviceRegistry, DeviceSelection, ExecutionConfig, ExpertCacheConfig, FlashAttentionMode,
    ForgeCoreContextOptions, ForgeCoreModel, ForgeCoreModelOptions, ForgeCoreSession,
    PrefetchConfig, R12GpuRuntime, SharedMemoryBudget, WeightStreamingConfig,
};
use serde_json::json;

const PROMPT_TOKENS: [u32; 2] = [1, 2];
const PARITY_TOLERANCE: f32 = 1e-4;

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

fn max_abs_diff(left: &[f32], right: &[f32]) -> f32 {
    assert_eq!(left.len(), right.len());
    left.iter()
        .zip(right)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max)
}

fn argmax(values: &[f32]) -> u32 {
    values
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(i, _)| i as u32)
        .expect("non-empty logits")
}

fn tensor_layer(name: &str) -> u32 {
    name.strip_prefix("blk.")
        .and_then(|rest| rest.split('.').next())
        .and_then(|layer| layer.parse::<u32>().ok())
        .expect("routed tensor layer")
}

fn load_gpu_model(path: &Path, runtime: &R12GpuRuntime, gpu_layers: u32) -> ForgeCoreModel {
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
        .expect("selectable CUDA device")
        .clone();
    let execution = ExecutionConfig {
        device: DeviceSelection::by_id(selected.id.clone()),
        cpu_thread_count: 1,
        context_length: Some(64),
        check_tensors: false,
    };
    let options = ForgeCoreModelOptions {
        use_extra_bufts: false,
        gpu_layers,
        gpu_device_index: selected.registry_index,
        load_mode: forge_core::ModelLoadMode::MmapNoPrefetch,
        ..ForgeCoreModelOptions::default()
    };
    ForgeCoreModel::load_for_execution_with_options(path, execution, &registry, options)
        .expect("load partially GPU-offloaded real MoE model")
}

fn new_bridge(
    path: &Path,
    runtime: &R12GpuRuntime,
    host_budget: Arc<SharedMemoryBudget>,
    device_budget: Arc<DeviceMemoryBudget>,
) -> CudaDynamicExpertBridge {
    CudaDynamicExpertBridge::new_with_budgets(
        path,
        ExpertCacheConfig {
            weight: WeightStreamingConfig {
                resident_capacity_bytes: 256 * 1024 * 1024,
                staging_bytes: 64 * 1024 * 1024,
            },
            prefetch: PrefetchConfig::demand_only(),
        },
        host_budget,
        device_budget,
        runtime,
    )
    .expect("construct CUDA dynamic expert bridge for quantized real MoE metadata")
}

fn new_session(model: &ForgeCoreModel, bridge: &CudaDynamicExpertBridge) -> ForgeCoreSession {
    let mut session = model.open_context(context_options()).expect("open context");
    bridge
        .install_on_session(&mut session)
        .expect("install handler");
    session
}

fn decode_prompt(session: &mut ForgeCoreSession) -> Vec<f32> {
    session
        .decode_tokens(&PROMPT_TOKENS, 0)
        .expect("decode prompt")
        .values()
        .to_vec()
}

fn slice_bytes_by_tensor(path: &Path) -> BTreeMap<String, u64> {
    let source = GgufDataSource::open(path).expect("metadata source");
    let mut out = BTreeMap::new();
    for tensor in &source.model().tensors {
        if !tensor.name.ends_with("_exps.weight") {
            continue;
        }
        assert!(tensor.dimensions.len() >= 2);
        let dtype = DType::from_ggml(tensor.ggml_type.as_u32() as i32).expect("mapped dtype");
        let ne0 = tensor.dimensions[0] as usize;
        let ne1 = tensor.dimensions[1] as usize;
        let block_len = dtype.block_len();
        assert!(block_len > 0 && ne0.is_multiple_of(block_len));
        let slice = ((ne0 / block_len) * dtype.type_size()) as u64 * ne1 as u64;
        if tensor.dimensions.len() >= 3 {
            assert_eq!(
                tensor.byte_length,
                Some(slice * tensor.dimensions[2]),
                "GGUF byte length for {}",
                tensor.name
            );
        }
        out.insert(tensor.name.clone(), slice);
    }
    out
}

fn check_fallback_arithmetic(
    fallback: &forge_core::ExpertFallbackObservation,
    slices: &BTreeMap<String, u64>,
) -> (u64, u64, BTreeMap<u32, (u64, u64)>) {
    assert_eq!(fallback.tracked_tensors, 78);
    assert_eq!(fallback.total_routed_tensors, 78);
    assert_eq!(fallback.total_experts, 4992);
    assert_eq!(fallback.tensors.len(), 78);
    let mut total_consumptions = 0u64;
    let mut total_bytes = 0u64;
    let mut by_layer = BTreeMap::<u32, (u64, u64)>::new();
    for tensor in &fallback.tensors {
        let slice = *slices
            .get(&tensor.tensor_name)
            .expect("slice bytes for tensor");
        assert_eq!(tensor.slice_bytes, slice, "{}", tensor.tensor_name);
        assert_eq!(tensor.total_experts, 64, "{}", tensor.tensor_name);
        assert_eq!(
            tensor.fallback_bytes,
            tensor.fallback_consumptions.saturating_mul(slice),
            "fallback byte arithmetic for {}",
            tensor.tensor_name
        );
        assert_eq!(tensor.bound_experts, 0, "{}", tensor.tensor_name);
        let layer = tensor_layer(&tensor.tensor_name);
        let entry = by_layer.entry(layer).or_default();
        entry.0 = entry.0.saturating_add(tensor.fallback_consumptions);
        entry.1 = entry.1.saturating_add(tensor.fallback_bytes);
        total_consumptions = total_consumptions.saturating_add(tensor.fallback_consumptions);
        total_bytes = total_bytes.saturating_add(tensor.fallback_bytes);
    }
    assert_eq!(total_consumptions, fallback.fallback_consumptions);
    assert_eq!(total_bytes, fallback.fallback_bytes);
    (total_consumptions, total_bytes, by_layer)
}

fn gpu_fallback(by_layer: &BTreeMap<u32, (u64, u64)>, gpu_layers: &[u32]) -> (u64, u64) {
    gpu_layers.iter().fold((0, 0), |acc, layer| {
        let item = by_layer.get(layer).copied().unwrap_or((0, 0));
        (acc.0.saturating_add(item.0), acc.1.saturating_add(item.1))
    })
}

fn cpu_fallback(by_layer: &BTreeMap<u32, (u64, u64)>, gpu_layers: &[u32]) -> (u64, u64) {
    by_layer.iter().fold((0, 0), |acc, (layer, item)| {
        if gpu_layers.contains(layer) {
            acc
        } else {
            (acc.0.saturating_add(item.0), acc.1.saturating_add(item.1))
        }
    })
}

fn assert_zero_residue(
    session: &ForgeCoreSession,
    bridge: &CudaDynamicExpertBridge,
    device_budget: &DeviceMemoryBudget,
    label: &str,
) -> (u64, u64) {
    let native = session.gpu_expert_state().expect("native expert state");
    assert_eq!(native.live_resources, 0, "{label}: live native resources");
    assert_eq!(native.bound_resources, 0, "{label}: bound native resources");
    assert_eq!(
        native.inflight_operations, 0,
        "{label}: inflight operations"
    );
    assert_eq!(native.copied_bytes, 0, "{label}: native copied bytes");
    assert!(
        session
            .gpu_expert_resources()
            .expect("native resources")
            .is_empty(),
        "{label}: native resources remained"
    );
    let streaming = session.streaming_state().expect("streaming state");
    assert_eq!(
        streaming.active_windows, 0,
        "{label}: active native windows"
    );
    assert_eq!(
        streaming.registered_expert_resources, 0,
        "{label}: registered expert resources"
    );
    assert_eq!(
        streaming.bound_expert_resources, 0,
        "{label}: bound expert resources"
    );
    assert_eq!(streaming.total_copy_bytes, 0, "{label}: native copy bytes");
    let stats = bridge.stats();
    assert_eq!(stats.active_windows, 0, "{label}: active bridge windows");
    assert_eq!(stats.pending_releases, 0, "{label}: pending releases");
    assert_eq!(
        stats.device_bytes_outstanding, 0,
        "{label}: device bytes outstanding"
    );
    assert_eq!(
        stats.host_staging_bytes_outstanding, 0,
        "{label}: host staging outstanding"
    );
    let snapshot = bridge.snapshot().expect("bridge snapshot");
    assert_eq!(
        snapshot.device_budget.used_bytes, 0,
        "{label}: device budget used"
    );
    assert_eq!(snapshot.device_budget.pending_release_bytes, 0);
    assert_eq!(
        device_budget.snapshot().expect("device budget").used_bytes,
        0
    );
    (native.total_consumptions, native.destroyed_resources)
}

fn window_layers(windows: &[CudaDynamicExpertWindowReport]) -> BTreeMap<u32, usize> {
    let mut layers = BTreeMap::new();
    for window in windows {
        *layers.entry(window.layer).or_default() += 1;
    }
    layers
}

#[test]
#[ignore = "requires FORGE_REAL_MOE_DEEPSEEK_GGUF=<existing local DeepSeek Q4_K_M GGUF>, CUDA native build and RTX 3050"]
fn real_moe_deepseek_partial_cuda_callback_execution() {
    let Some(path) = std::env::var_os("FORGE_REAL_MOE_DEEPSEEK_GGUF").map(PathBuf::from) else {
        eprintln!("SKIP: FORGE_REAL_MOE_DEEPSEEK_GGUF not set");
        return;
    };
    if !path.is_file() {
        eprintln!("SKIP: FORGE_REAL_MOE_DEEPSEEK_GGUF missing");
        return;
    }
    let gpu_layers_requested: u32 = std::env::var("FORGE_REAL_MOE_GPU_LAYERS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(4);
    forge_core::model::set_log_quiet(true);
    let started = Instant::now();
    let slices = slice_bytes_by_tensor(&path);

    let runtime = R12GpuRuntime::open(Some("cuda:0")).expect("R12 GPU runtime");
    let gpu_model = load_gpu_model(&path, &runtime, gpu_layers_requested);
    let metadata = gpu_model.metadata().clone();
    let gpu_layers: Vec<u32> = (0..metadata.layer_count)
        .filter(|layer| {
            gpu_model
                .layer_device_label(*layer)
                .expect("layer label")
                .starts_with("gpu")
        })
        .collect();
    let cpu_layers: Vec<u32> = (0..metadata.layer_count)
        .filter(|layer| !gpu_layers.contains(layer))
        .collect();
    assert!(metadata.effective_gpu_layers > 0);
    assert!(
        !gpu_layers.is_empty() && !cpu_layers.is_empty(),
        "expected partial offload"
    );
    let expected_gpu_moe_layers = gpu_layers.iter().filter(|layer| **layer > 0).count() as u64;
    let expected_cpu_moe_layers: Vec<u32> = cpu_layers.iter().copied().filter(|l| *l > 0).collect();
    let expected_moe_layers = expected_gpu_moe_layers + expected_cpu_moe_layers.len() as u64;
    let target_gpu_layer = *gpu_layers
        .iter()
        .find(|layer| **layer > 0)
        .expect("GPU-resident MoE layer");

    // Normal partially offloaded GPU baseline (same placement, no callback handler).
    let mut baseline_session = gpu_model
        .open_context(context_options())
        .expect("baseline context");
    let baseline_prompt_started = Instant::now();
    let baseline_prompt = baseline_session
        .decode_tokens(&PROMPT_TOKENS, 0)
        .expect("baseline prompt decode")
        .values()
        .to_vec();
    let baseline_prompt_ms = baseline_prompt_started.elapsed().as_millis() as u64;
    let baseline_next_started = Instant::now();
    let baseline_next = baseline_session
        .decode_tokens(&[3], 2)
        .expect("baseline next decode")
        .values()
        .to_vec();
    let baseline_next_ms = baseline_next_started.elapsed().as_millis() as u64;
    drop(baseline_session);

    let host_budget = Arc::new(SharedMemoryBudget::new(1024 * 1024 * 1024).expect("host budget"));
    let device_budget = Arc::new(
        DeviceMemoryBudget::new(
            format!(
                "cuda:{} {}",
                runtime.device().ordinal,
                runtime.device().name
            ),
            512 * 1024 * 1024,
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

    // ---- 1. Full external binding: normal callback demand + exact parity + budgets.
    let mut session = new_session(&gpu_model, &bridge);
    let full_prompt_started = Instant::now();
    let dynamic_prompt = decode_prompt(&mut session);
    let full_prompt_ms = full_prompt_started.elapsed().as_millis() as u64;
    let full_next_started = Instant::now();
    let dynamic_next = session
        .decode_tokens(&[3], 2)
        .expect("dynamic next decode")
        .values()
        .to_vec();
    let full_next_ms = full_next_started.elapsed().as_millis() as u64;
    let parity_prompt = max_abs_diff(&baseline_prompt, &dynamic_prompt);
    let parity_next = max_abs_diff(&baseline_next, &dynamic_next);
    assert!(
        parity_prompt <= PARITY_TOLERANCE,
        "prompt parity {parity_prompt}"
    );
    assert!(parity_next <= PARITY_TOLERANCE, "next parity {parity_next}");
    assert_eq!(argmax(&baseline_prompt), argmax(&dynamic_prompt));
    assert_eq!(argmax(&baseline_next), argmax(&dynamic_next));

    let stats_full = bridge.stats();
    let windows_full = bridge.windows();
    assert_eq!(stats_full.demand_requests, expected_moe_layers * 2);
    assert_eq!(stats_full.demand_successes, stats_full.demand_requests);
    assert_eq!(stats_full.demand_failures, 0);
    assert_eq!(
        stats_full.cpu_fallback_windows,
        expected_cpu_moe_layers.len() as u64 * 2
    );
    assert_eq!(windows_full.len() as u64, expected_gpu_moe_layers * 2);
    assert_eq!(
        window_layers(&windows_full).len() as u64,
        expected_gpu_moe_layers
    );
    for window in &windows_full {
        assert!(
            gpu_layers.contains(&window.layer),
            "unexpected GPU layer {}",
            window.layer
        );
        assert_eq!(
            window.outcome, "completed",
            "window error {:?}",
            window.error
        );
        assert!(window.cleanup_ok);
        assert!(!window.resources.is_empty());
        assert!(window.external_consume_total > 0);
        assert_eq!(window.native_copied_bytes_total, 0);
        for resource in &window.resources {
            assert_eq!(resource.placement, "external_device");
            assert!(resource.immutable);
            assert!(resource.direct_pointer_binding_verified);
            assert!(resource.consume_count > 0);
            assert_eq!(resource.copied_bytes, 0);
            assert!(resource.released);
        }
    }
    assert!(stats_full.native_consume_total > 0);
    assert_eq!(stats_full.native_copied_bytes_total, 0);
    assert_eq!(
        stats_full.native_consume_total,
        windows_full
            .iter()
            .map(|window| window.external_consume_total)
            .sum::<u64>()
    );
    assert_eq!(
        stats_full.callback_resources_registered,
        windows_full
            .iter()
            .map(|window| window.resources.len() as u64)
            .sum::<u64>()
    );
    assert_eq!(
        stats_full.upload_bytes_total,
        stats_full.device_bytes_reserved_total
    );
    assert_eq!(
        stats_full.device_bytes_reserved_total,
        stats_full.device_bytes_released_total
    );
    assert_eq!(
        stats_full.host_staging_bytes_reserved_total,
        stats_full.host_staging_bytes_released_total
    );
    assert!(stats_full.device_bytes_peak > 0);
    assert!(stats_full.host_staging_bytes_peak > 0);
    let fallback_full = session
        .expert_fallback_observation()
        .expect("fallback observation after full binding");
    let (fallback_full_total, fallback_full_bytes, fallback_full_by_layer) =
        check_fallback_arithmetic(&fallback_full, &slices);
    let (full_gpu_fallback_cons, full_gpu_fallback_bytes) =
        gpu_fallback(&fallback_full_by_layer, &gpu_layers);
    let (full_cpu_fallback_cons, full_cpu_fallback_bytes) =
        cpu_fallback(&fallback_full_by_layer, &gpu_layers);
    assert_eq!(
        full_gpu_fallback_cons, 0,
        "full external GPU binding must not report GPU model-storage fallback"
    );
    assert_eq!(full_gpu_fallback_bytes, 0);
    assert!(full_cpu_fallback_cons > 0);
    assert!(fallback_full_total >= full_cpu_fallback_cons);
    let (full_native_total, full_native_destroyed) =
        assert_zero_residue(&session, &bridge, &device_budget, "full binding");
    assert_eq!(full_native_total, stats_full.native_consume_total);
    assert!(full_native_destroyed > 0);
    drop(session);
    let full_windows_summary: Vec<_> = windows_full
        .iter()
        .map(|window| {
            json!({
                "window_id": window.window_id,
                "layer": window.layer,
                "outcome": window.outcome,
                "bound_experts": window.bound_experts.len(),
                "callback_resource_count": window.callback_resource_count,
                "upload_count": window.upload_count,
                "upload_bytes_total": window.upload_bytes_total,
                "external_consume_total": window.external_consume_total,
                "native_copied_bytes_total": window.native_copied_bytes_total,
                "cleanup_ok": window.cleanup_ok,
            })
        })
        .collect();

    // ---- 2. Controlled external-data corruption on a GPU-resident MoE layer.
    bridge.clear_windows();
    bridge
        .set_corrupt_layer(Some(target_gpu_layer))
        .expect("enable corruption on GPU-resident MoE layer");
    let mut corrupt_session = new_session(&gpu_model, &bridge);
    let corrupt_prompt = decode_prompt(&mut corrupt_session);
    assert!(
        corrupt_prompt.iter().all(|value| value.is_finite()),
        "corrupted real quantized expert upload produced non-finite logits"
    );
    let corrupt_diff = max_abs_diff(&baseline_prompt, &corrupt_prompt);
    assert!(
        corrupt_diff > 1e-3,
        "corrupted external quantized expert data did not change logits: {corrupt_diff}"
    );
    let corrupt_windows = bridge.windows();
    assert!(!corrupt_windows.is_empty());
    for window in &corrupt_windows {
        assert_eq!(
            window.outcome, "completed",
            "corrupt window error {:?}",
            window.error
        );
        assert!(window.cleanup_ok);
        assert!(window.external_consume_total > 0);
        assert_eq!(window.native_copied_bytes_total, 0);
    }
    assert_zero_residue(
        &corrupt_session,
        &bridge,
        &device_budget,
        "after corrupted external upload",
    );
    drop(corrupt_session);
    bridge.set_corrupt_layer(None).expect("clear corruption");

    // ---- 3. Partial binding: genuine GPU fallback + external consumption together.
    let stats_before_partial = bridge.stats();
    bridge.clear_windows();
    bridge
        .set_max_experts_per_tensor(Some(1))
        .expect("partial binding");
    let mut partial_session = new_session(&gpu_model, &bridge);
    let fallback_before_partial = partial_session
        .expert_fallback_observation()
        .expect("fallback before partial");
    let partial_prompt = decode_prompt(&mut partial_session);
    let partial_parity = max_abs_diff(&baseline_prompt, &partial_prompt);
    assert!(
        partial_parity <= PARITY_TOLERANCE,
        "partial external binding parity {partial_parity}"
    );
    let stats_partial = bridge.stats();
    let windows_partial = bridge.windows();
    let partial_external = stats_partial
        .native_consume_total
        .saturating_sub(stats_before_partial.native_consume_total);
    assert!(
        partial_external > 0,
        "partial binding must still consume external slices"
    );
    assert!(!windows_partial.is_empty());
    for window in &windows_partial {
        assert!(window.cleanup_ok, "partial window error {:?}", window.error);
        assert_eq!(window.bound_experts.len(), 1);
        assert!(window.external_consume_total > 0);
        assert_eq!(window.native_copied_bytes_total, 0);
    }
    let fallback_partial = partial_session
        .expert_fallback_observation()
        .expect("fallback after partial");
    let (partial_total, partial_bytes, partial_by_layer) =
        check_fallback_arithmetic(&fallback_partial, &slices);
    let (partial_gpu_cons, partial_gpu_bytes) = gpu_fallback(&partial_by_layer, &gpu_layers);
    let (partial_cpu_cons, partial_cpu_bytes) = cpu_fallback(&partial_by_layer, &gpu_layers);
    let before_partial_by_layer = {
        let mut by_layer = BTreeMap::new();
        for tensor in &fallback_before_partial.tensors {
            let layer = tensor_layer(&tensor.tensor_name);
            let entry = by_layer.entry(layer).or_insert((0u64, 0u64));
            entry.0 = entry.0.saturating_add(tensor.fallback_consumptions);
            entry.1 = entry.1.saturating_add(tensor.fallback_bytes);
        }
        by_layer
    };
    let (before_gpu_cons, before_gpu_bytes) = gpu_fallback(&before_partial_by_layer, &gpu_layers);
    let (before_cpu_cons, before_cpu_bytes) = cpu_fallback(&before_partial_by_layer, &gpu_layers);
    let partial_gpu_delta = (
        partial_gpu_cons.saturating_sub(before_gpu_cons),
        partial_gpu_bytes.saturating_sub(before_gpu_bytes),
    );
    let partial_cpu_delta = (
        partial_cpu_cons.saturating_sub(before_cpu_cons),
        partial_cpu_bytes.saturating_sub(before_cpu_bytes),
    );
    assert!(
        partial_gpu_delta.0 > 0,
        "partial GPU binding must produce native GPU model-storage fallback"
    );
    assert!(partial_cpu_delta.0 > 0);
    assert!(partial_total > fallback_before_partial.fallback_consumptions);
    assert!(partial_bytes > fallback_before_partial.fallback_bytes);
    assert_eq!(partial_bytes, fallback_partial.fallback_bytes);
    assert_zero_residue(
        &partial_session,
        &bridge,
        &device_budget,
        "after partial binding",
    );
    drop(partial_session);

    // Full binding recovery: GPU fallback stops increasing, external consumption
    // increases, and CPU-layer model-storage fallback continues to be counted.
    bridge
        .set_max_experts_per_tensor(None)
        .expect("restore full binding");
    bridge.clear_windows();
    let mut recovery_session = new_session(&gpu_model, &bridge);
    let fallback_before_recovery = recovery_session
        .expert_fallback_observation()
        .expect("fallback before recovery");
    let recovery_prompt = decode_prompt(&mut recovery_session);
    let recovery_parity = max_abs_diff(&baseline_prompt, &recovery_prompt);
    assert!(
        recovery_parity <= PARITY_TOLERANCE,
        "recovery parity {recovery_parity}"
    );
    let stats_recovery = bridge.stats();
    let windows_recovery = bridge.windows();
    let recovery_external = stats_recovery
        .native_consume_total
        .saturating_sub(stats_partial.native_consume_total);
    assert!(recovery_external > 0);
    assert!(!windows_recovery.is_empty());
    let fallback_recovery = recovery_session
        .expert_fallback_observation()
        .expect("fallback after recovery");
    check_fallback_arithmetic(&fallback_recovery, &slices);
    let mut before_recovery_by_layer = BTreeMap::new();
    for tensor in &fallback_before_recovery.tensors {
        let layer = tensor_layer(&tensor.tensor_name);
        let entry = before_recovery_by_layer
            .entry(layer)
            .or_insert((0u64, 0u64));
        entry.0 = entry.0.saturating_add(tensor.fallback_consumptions);
        entry.1 = entry.1.saturating_add(tensor.fallback_bytes);
    }
    let mut after_recovery_by_layer = BTreeMap::new();
    for tensor in &fallback_recovery.tensors {
        let layer = tensor_layer(&tensor.tensor_name);
        let entry = after_recovery_by_layer.entry(layer).or_insert((0u64, 0u64));
        entry.0 = entry.0.saturating_add(tensor.fallback_consumptions);
        entry.1 = entry.1.saturating_add(tensor.fallback_bytes);
    }
    let (before_rec_gpu_cons, before_rec_gpu_bytes) =
        gpu_fallback(&before_recovery_by_layer, &gpu_layers);
    let (after_rec_gpu_cons, after_rec_gpu_bytes) =
        gpu_fallback(&after_recovery_by_layer, &gpu_layers);
    let (before_rec_cpu_cons, before_rec_cpu_bytes) =
        cpu_fallback(&before_recovery_by_layer, &gpu_layers);
    let (after_rec_cpu_cons, after_rec_cpu_bytes) =
        cpu_fallback(&after_recovery_by_layer, &gpu_layers);
    assert_eq!(
        after_rec_gpu_cons, before_rec_gpu_cons,
        "full GPU binding must not increment GPU fallback"
    );
    assert_eq!(after_rec_gpu_bytes, before_rec_gpu_bytes);
    assert!(after_rec_cpu_cons > before_rec_cpu_cons);
    assert!(after_rec_cpu_bytes > before_rec_cpu_bytes);
    assert_zero_residue(&recovery_session, &bridge, &device_budget, "after recovery");
    drop(recovery_session);

    // ---- 4. Injected post-bind failure, stale generation and budget rejection.
    bridge
        .set_injected_failure_after_bind(Some(target_gpu_layer))
        .expect("enable post-bind failure");
    let failures_before = bridge.stats().demand_failures;
    let mut failed_session = new_session(&gpu_model, &bridge);
    assert!(
        failed_session.decode_tokens(&PROMPT_TOKENS, 0).is_err(),
        "post-bind failure must abort decode"
    );
    let stats_failure = bridge.stats();
    assert!(stats_failure.demand_failures > failures_before);
    assert!(stats_failure.last_error.as_deref().is_some_and(
        |error| error.contains("injected RAMforge CUDA dynamic expert failure after binding")
    ));
    assert_zero_residue(
        &failed_session,
        &bridge,
        &device_budget,
        "after post-bind failure",
    );
    drop(failed_session);
    bridge
        .set_injected_failure_after_bind(None)
        .expect("clear post-bind failure");

    bridge
        .set_injected_stale_binding(Some(target_gpu_layer))
        .expect("enable stale binding");
    let stale_before = bridge.stats().stale_binding_rejections;
    let mut stale_session = new_session(&gpu_model, &bridge);
    assert!(
        stale_session.decode_tokens(&PROMPT_TOKENS, 0).is_err(),
        "stale binding generation must be rejected"
    );
    assert!(bridge.stats().stale_binding_rejections > stale_before);
    assert_zero_residue(
        &stale_session,
        &bridge,
        &device_budget,
        "after stale binding rejection",
    );
    drop(stale_session);
    bridge
        .set_injected_stale_binding(None)
        .expect("clear stale binding");

    // Recovery after failure/stale rejection: the same handler and native
    // context must continue to execute real quantized external experts.
    bridge.clear_windows();
    let external_before_post_failure = bridge.stats().native_consume_total;
    let mut post_failure_session = new_session(&gpu_model, &bridge);
    let post_failure_prompt = decode_prompt(&mut post_failure_session);
    let post_failure_parity = max_abs_diff(&baseline_prompt, &post_failure_prompt);
    assert!(
        post_failure_parity <= PARITY_TOLERANCE,
        "post-failure recovery parity {post_failure_parity}"
    );
    let post_failure_windows = bridge.windows();
    assert_eq!(post_failure_windows.len() as u64, expected_gpu_moe_layers);
    let post_failure_external: u64 = post_failure_windows
        .iter()
        .map(|window| window.external_consume_total)
        .sum();
    assert!(post_failure_external > 0);
    assert_eq!(
        post_failure_external,
        bridge
            .stats()
            .native_consume_total
            .saturating_sub(external_before_post_failure)
    );
    assert_zero_residue(
        &post_failure_session,
        &bridge,
        &device_budget,
        "after post-failure recovery",
    );
    drop(post_failure_session);

    let tiny_device_budget = Arc::new(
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
        Arc::new(SharedMemoryBudget::new(512 * 1024 * 1024).expect("tiny host budget"));
    let tiny_bridge = new_bridge(
        &path,
        &runtime,
        Arc::clone(&tiny_host_budget),
        Arc::clone(&tiny_device_budget),
    );
    let mut tiny_session = new_session(&gpu_model, &tiny_bridge);
    assert!(
        tiny_session.decode_tokens(&PROMPT_TOKENS, 0).is_err(),
        "1-byte device budget must reject external GPU expert admission"
    );
    let tiny_stats = tiny_bridge.stats();
    assert!(tiny_stats.device_budget_rejections >= 1);
    assert!(tiny_stats.demand_failures >= 1);
    assert_eq!(tiny_stats.callback_resources_registered, 0);
    assert_eq!(tiny_stats.callback_uploads, 0);
    assert_eq!(tiny_stats.device_bytes_outstanding, 0);
    assert_eq!(
        tiny_device_budget
            .snapshot()
            .expect("tiny device snapshot")
            .used_bytes,
        0
    );
    assert_zero_residue(
        &tiny_session,
        &tiny_bridge,
        &tiny_device_budget,
        "after device-budget rejection",
    );
    drop(tiny_session);
    let tiny_host_before_close = tiny_host_budget.snapshot().expect("tiny host before close");
    let tiny_close = tiny_bridge.close().expect("close tiny bridge");
    assert_eq!(tiny_close.active_windows_cancelled, 0);
    assert_eq!(
        tiny_host_budget
            .snapshot()
            .expect("tiny host after close")
            .used_bytes,
        0
    );
    assert_eq!(
        tiny_device_budget
            .snapshot()
            .expect("tiny device after close")
            .used_bytes,
        0
    );

    // ---- 5. Final cleanup / runtime residue.
    let final_stats = bridge.stats();
    let windows_before_close = bridge.windows().len();
    let host_before_close = host_budget.snapshot().expect("host before close");
    let device_before_close = device_budget.snapshot().expect("device before close");
    let close = bridge.close().expect("close bridge");
    assert_eq!(close.active_windows_cancelled, 0);
    let host_after_close = host_budget.snapshot().expect("host after close");
    let device_after_close = device_budget.snapshot().expect("device after close");
    assert_eq!(host_after_close.used_bytes, 0);
    assert_eq!(
        host_after_close
            .categories
            .iter()
            .map(|c| c.bytes)
            .sum::<u64>(),
        0
    );
    assert_eq!(device_after_close.used_bytes, 0);
    assert_eq!(device_after_close.reservation_count, 0);
    let runtime_stats = runtime.stats().expect("runtime stats before shutdown");
    assert_eq!(runtime_stats.current_owned_bytes, 0);
    assert_eq!(runtime_stats.current_registered_bytes, 0);
    assert_eq!(runtime_stats.inflight_operations, 0);
    assert_eq!(runtime_stats.active_leases, 0);
    assert_eq!(runtime_stats.active_bindings, 0);

    let evidence = json!({
        "label": "real-moe-deepseek-coder-v2-lite-partial-offload-cuda",
        "classification": "real non-fixture model CUDA callback-scoped external expert execution",
        "architecture": metadata.description,
        "gpu_layers_requested": gpu_layers_requested,
        "effective_gpu_layers": metadata.effective_gpu_layers,
        "gpu_transformer_layers": metadata.gpu_transformer_layers,
        "cpu_transformer_layers": metadata.cpu_transformer_layers,
        "gpu_moe_layers": gpu_layers,
        "cpu_moe_layers": expected_cpu_moe_layers,
        "baseline_parity_prompt_diff": parity_prompt,
        "baseline_parity_next_diff": parity_next,
        "argmax_prompt_match": argmax(&baseline_prompt) == argmax(&dynamic_prompt),
        "argmax_next_match": argmax(&baseline_next) == argmax(&dynamic_next),
        "full_binding": {
            "decode_tokens": 3,
            "baseline_prompt_decode_ms": baseline_prompt_ms,
            "baseline_next_decode_ms": baseline_next_ms,
            "callback_prompt_decode_ms": full_prompt_ms,
            "callback_next_decode_ms": full_next_ms,
            "demand_requests": stats_full.demand_requests,
            "demand_successes": stats_full.demand_successes,
            "cpu_fallback_windows": stats_full.cpu_fallback_windows,
            "experts_requested": stats_full.experts_requested,
            "cache_hits": stats_full.cache_hits,
            "cache_misses": stats_full.cache_misses,
            "cache_bytes_requested": stats_full.cache_bytes_requested,
            "cache_bytes_loaded": stats_full.cache_bytes_loaded,
            "cache_physical_bytes_read": stats_full.cache_physical_bytes_read,
            "gpu_windows": windows_full.len(),
            "window_summary": full_windows_summary,
            "callback_resources_registered": stats_full.callback_resources_registered,
            "callback_uploads": stats_full.callback_uploads,
            "upload_bytes_total": stats_full.upload_bytes_total,
            "upload_host_staging_bytes_total": stats_full.upload_host_staging_bytes_total,
            "upload_stream_wait_ns_total": stats_full.upload_stream_wait_ns_total,
            "upload_validation_failures": stats_full.upload_validation_failures,
            "binding_operations": stats_full.binding_operations,
            "unbind_operations": stats_full.unbind_operations,
            "releases_deferred": stats_full.releases_deferred,
            "releases_finalized_total": stats_full.releases_finalized_total,
            "native_consume_total": stats_full.native_consume_total,
            "native_copied_bytes_total": stats_full.native_copied_bytes_total,
            "fallback_consumptions": fallback_full_total,
            "fallback_bytes": fallback_full_bytes,
            "fallback_tracked_tensors": fallback_full.tracked_tensors,
            "fallback_total_experts": fallback_full.total_experts,
            "gpu_layer_fallback_consumptions": full_gpu_fallback_cons,
            "gpu_layer_fallback_bytes": full_gpu_fallback_bytes,
            "cpu_layer_fallback_consumptions": full_cpu_fallback_cons,
            "cpu_layer_fallback_bytes": full_cpu_fallback_bytes,
            "device_bytes_committed_total": stats_full.device_bytes_committed_total,
            "device_bytes_reserved_total": stats_full.device_bytes_reserved_total,
            "device_bytes_released_total": stats_full.device_bytes_released_total,
            "device_bytes_peak": stats_full.device_bytes_peak,
            "device_bytes_outstanding": stats_full.device_bytes_outstanding,
            "host_staging_bytes_reserved_total": stats_full.host_staging_bytes_reserved_total,
            "host_staging_bytes_released_total": stats_full.host_staging_bytes_released_total,
            "host_staging_bytes_peak": stats_full.host_staging_bytes_peak,
            "host_staging_bytes_outstanding": stats_full.host_staging_bytes_outstanding,
            "pending_releases": stats_full.pending_releases,
        },
        "corruption": {
            "layer": target_gpu_layer,
            "prompt_diff": corrupt_diff,
            "finite_logits": true,
            "windows": corrupt_windows.len(),
            "external_consume_total": corrupt_windows.iter().map(|w| w.external_consume_total).sum::<u64>(),
            "native_copied_bytes_total": corrupt_windows.iter().map(|w| w.native_copied_bytes_total).sum::<u64>(),
        },
        "partial_binding": {
            "max_experts_per_tensor": 1,
            "parity_prompt_diff": partial_parity,
            "external_consume_delta": partial_external,
            "gpu_windows": windows_partial.len(),
            "gpu_layer_fallback_delta_consumptions": partial_gpu_delta.0,
            "gpu_layer_fallback_delta_bytes": partial_gpu_delta.1,
            "cpu_layer_fallback_delta_consumptions": partial_cpu_delta.0,
            "cpu_layer_fallback_delta_bytes": partial_cpu_delta.1,
            "cumulative_fallback_consumptions": partial_total,
            "cumulative_fallback_bytes": partial_bytes,
        },
        "full_binding_recovery": {
            "parity_prompt_diff": recovery_parity,
            "external_consume_delta": recovery_external,
            "gpu_windows": windows_recovery.len(),
            "gpu_layer_fallback_delta_consumptions": after_rec_gpu_cons.saturating_sub(before_rec_gpu_cons),
            "gpu_layer_fallback_delta_bytes": after_rec_gpu_bytes.saturating_sub(before_rec_gpu_bytes),
            "cpu_layer_fallback_delta_consumptions": after_rec_cpu_cons.saturating_sub(before_rec_cpu_cons),
            "cpu_layer_fallback_delta_bytes": after_rec_cpu_bytes.saturating_sub(before_rec_cpu_bytes),
        },
        "failure_and_cleanup": {
            "injected_after_bind_failure_aborted": true,
            "injected_after_bind_demand_failures": stats_failure.demand_failures,
            "stale_binding_rejections": bridge.stats().stale_binding_rejections,
            "post_failure_recovery_parity_diff": post_failure_parity,
            "post_failure_recovery_windows": post_failure_windows.len(),
            "post_failure_recovery_external_consume_total": post_failure_external,
            "tiny_device_budget_rejections": tiny_stats.device_budget_rejections,
            "tiny_device_budget_callback_resources": tiny_stats.callback_resources_registered,
            "tiny_host_budget_used_before_close": tiny_host_before_close.used_bytes,
            "tiny_host_budget_used_after_close": tiny_host_budget.snapshot().expect("tiny host").used_bytes,
            "tiny_device_budget_used_after_close": tiny_device_budget.snapshot().expect("tiny device").used_bytes,
            "all_residue_checks_zero": true,
        },
        "final_cleanup": {
            "demand_requests": final_stats.demand_requests,
            "demand_failures": final_stats.demand_failures,
            "release_completed": final_stats.release_completed,
            "release_failures": final_stats.release_failures,
            "cpu_fallback_windows": final_stats.cpu_fallback_windows,
            "native_consume_total": final_stats.native_consume_total,
            "native_copied_bytes_total": final_stats.native_copied_bytes_total,
            "windows_reported": windows_before_close,
            "host_budget_used_before_close": host_before_close.used_bytes,
            "host_budget_peak_used": host_before_close.peak_used_bytes,
            "host_budget_used_after_close": host_after_close.used_bytes,
            "device_budget_used_before_close": device_before_close.used_bytes,
            "device_budget_used_after_close": device_after_close.used_bytes,
            "device_budget_peak_used": device_after_close.peak_used_bytes,
            "device_budget_committed_count": device_after_close.committed_count,
            "device_budget_reservation_count": device_after_close.reservation_count,
            "runtime_current_owned_bytes": runtime_stats.current_owned_bytes,
            "runtime_current_registered_bytes": runtime_stats.current_registered_bytes,
            "runtime_inflight_operations": runtime_stats.inflight_operations,
            "runtime_active_leases": runtime_stats.active_leases,
            "runtime_active_bindings": runtime_stats.active_bindings,
            "runtime_high_water_owned_bytes": runtime_stats.high_water_owned_bytes,
            "runtime_high_water_registered_bytes": runtime_stats.high_water_registered_bytes,
        },
        "elapsed_ms": started.elapsed().as_millis() as u64,
        "notes": [
            "real local DeepSeek-Coder-V2-Lite Q4_K_M with partial GPU offload (last three MoE layers on RTX 3050; earlier layers native CPU model storage)",
            "callback-scoped external CUDA demand/upload/bind/native consumption validated on real quantized routed experts; no tiny-fixture substitution",
            "fallback counters distinguish CPU model-storage layers and intentional partial GPU binding from external consumption; per-tensor byte arithmetic verified",
            "raw measurements only; no performance improvement claim; manual validation NOT TESTED"
        ],
    });
    eprintln!(
        "{}",
        serde_json::to_string(&evidence).expect("serialize evidence")
    );
    drop(gpu_model);
    drop(runtime);
}
