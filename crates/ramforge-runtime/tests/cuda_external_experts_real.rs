//! Opt-in real-model validation for RAMforge NIGHT-DYNAMIC-EXPERT Priority B:
//! R12.3 CUDA external routed-expert buffers and explicit quiescent-boundary
//! group binding on the tiny-qwen2moe F32 fixture.
//!
//! This is quiescent-boundary external group binding, not callback-scoped CUDA
//! demand-time loading during active decode.
//!
//! Requires an existing tiny-qwen2moe F32 GGUF, the pinned CUDA-enabled native
//! build and a physical CUDA GPU:
//! `FORGE_TINY_QWEN2MOE=<tiny-qwen2moe.gguf>`

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use ramforge_runtime::{
    CudaExternalExpertError, CudaExternalExpertManager, CudaExternalExpertSlice, DeviceKind,
    DeviceMemoryBudget, DeviceRegistry, DeviceSelection, ExecutionConfig, FlashAttentionMode,
    ForgeCoreContextOptions, ForgeCoreModel, ForgeCoreModelOptions, ForgeCoreSession,
    R12GpuRuntime,
};
use serde::Serialize;

const TOKENS: [u32; 2] = [1, 2];
const LOGIT_PARITY_GPU_TOLERANCE: f32 = 1e-4;
const LOGIT_PARITY_CPU_TOLERANCE: f32 = 1e-3;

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

fn load_gpu_model(path: &Path, runtime: &R12GpuRuntime) -> (ForgeCoreModel, DeviceSelection) {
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
    let device_id = selected.id.clone();
    let execution = ExecutionConfig {
        device: DeviceSelection::by_id(device_id.clone()),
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
    let model =
        ForgeCoreModel::load_for_execution_with_options(path, execution, &registry, options)
            .expect("load GPU-offloaded model");
    (model, DeviceSelection::by_id(device_id))
}

fn decode(session: &mut ForgeCoreSession) -> Vec<f32> {
    session
        .decode_tokens(&TOKENS, 0)
        .expect("decode token batch")
        .values()
        .to_vec()
}

#[derive(Debug, Serialize)]
struct CudaExpertEvidence {
    model_architecture: String,
    routed_tensors: usize,
    resources_registered: usize,
    native_consume_total: u64,
    consumed_resources: usize,
    native_copied_bytes: u64,
    baseline_gpu_token_argmax: u32,
    baseline_cpu_token_argmax: u32,
    streamed_token_argmax: u32,
    parity_gpu_max_logit_diff: f32,
    parity_cpu_max_logit_diff: f32,
    corrupt_max_logit_diff: f32,
    consumed_resources_after_corrupt: usize,
    replaced_bound_experts: Vec<u32>,
    budget_used_bytes_registered: u64,
    budget_used_bytes_after_release: u64,
    resources_after_release: u32,
    release_finalized: u64,
    cleanup_complete: bool,
    budget_used_bytes_after_cleanup: u64,
    native_state_after_cleanup: String,
    elapsed_ms: u64,
    notes: Vec<String>,
}

#[test]
#[ignore = "requires FORGE_TINY_QWEN2MOE=<tiny-qwen2moe GGUF>, CUDA R12.3 native build and RTX 3050"]
fn cuda_external_experts_tiny_qwen2moe_quiescent_boundary_consumption() {
    let Some(path) = std::env::var_os("FORGE_TINY_QWEN2MOE").map(PathBuf::from) else {
        eprintln!("SKIP: FORGE_TINY_QWEN2MOE not set");
        return;
    };
    if !path.is_file() {
        eprintln!("SKIP: FORGE_TINY_QWEN2MOE fixture missing");
        return;
    }
    forge_core::model::set_log_quiet(true);
    let started = Instant::now();

    // CPU baseline and normal GPU baseline, then streamed external CUDA expert
    // verification on the same tiny-qwen2moe F32 fixture.
    let cpu_model = load_cpu_model(&path);
    let mut cpu_context = cpu_model
        .open_context(context_options())
        .expect("CPU context");
    let cpu_logits = decode(&mut cpu_context);
    let cpu_argmax = argmax(&cpu_logits);
    drop(cpu_context);

    let runtime = R12GpuRuntime::open(Some("cuda:0")).expect("R12 GPU runtime");
    let (gpu_model, _selection) = load_gpu_model(&path, &runtime);
    assert!(
        gpu_model.metadata().effective_gpu_layers > 0,
        "model must be GPU-offloaded for R12.3 CUDA external expert streaming"
    );
    let architecture = gpu_model.metadata().description.clone();
    let mut normal_context = gpu_model
        .open_context(context_options())
        .expect("normal GPU context");
    let normal_logits = decode(&mut normal_context);
    let normal_argmax = argmax(&normal_logits);
    drop(normal_context);

    let mut session = gpu_model
        .open_context(context_options())
        .expect("streaming GPU context");
    let observed = runtime.device_memory().expect("device memory snapshot");
    let budget = Arc::new(
        DeviceMemoryBudget::new(
            format!(
                "cuda:{} {}",
                runtime.device().ordinal,
                runtime.device().name
            ),
            observed.free_bytes,
            0,
        )
        .expect("device budget"),
    );
    let mut manager = CudaExternalExpertManager::from_r12_runtime(&runtime, Arc::clone(&budget));
    manager
        .open_on_session(&mut session)
        .expect("open R12.3 model GPU expert streaming");

    let expert_tensors: Vec<_> = gpu_model
        .expert_tensors()
        .expect("expert tensors")
        .into_iter()
        .filter(|tensor| tensor.kind == forge_core::ExpertTensorKind::Routed)
        .collect();
    assert_eq!(
        expert_tensors.len(),
        6,
        "two MoE layers x three routed tensors"
    );

    struct RegisteredTensor {
        name: String,
        layer: u32,
        n_expert: u32,
        shape: [usize; 2],
        slice_bytes: u64,
        resources: Vec<(u32, u64, u64)>, // (expert, resource_id, resource_generation)
    }
    let mut registered = Vec::new();
    for tensor in &expert_tensors {
        let layer = tensor.layer.expect("routed expert layer");
        assert_eq!(tensor.n_expert, 4);
        let dtype = forge_core::DType::from_ggml(tensor.tensor_type).expect("dtype");
        assert_eq!(dtype, forge_core::DType::F32);
        let shape = [tensor.ne[0] as usize, tensor.ne[1] as usize];
        let slice_bytes = tensor.slice_bytes as usize;
        assert_eq!(slice_bytes, shape[0] * shape[1] * 4);
        assert_eq!(
            tensor.tensor_bytes as usize,
            slice_bytes * tensor.n_expert as usize
        );
        let mut full_bytes = vec![0u8; tensor.tensor_bytes as usize];
        gpu_model
            .read_tensor_bytes(&tensor.name, 0, &mut full_bytes)
            .expect("read model expert tensor");
        let mut resources = Vec::new();
        for expert in 0..tensor.n_expert {
            let start = expert as usize * slice_bytes;
            let report = manager
                .register_expert_slice(
                    &mut session,
                    CudaExternalExpertSlice {
                        tensor_name: &tensor.name,
                        layer,
                        expert,
                        n_expert: tensor.n_expert,
                        dtype,
                        shape,
                        bytes: &full_bytes[start..start + slice_bytes],
                    },
                )
                .expect("register external CUDA expert slice");
            assert_eq!(report.placement, "external_device");
            assert!(report.direct_pointer_binding_verified);
            assert_eq!(report.copied_bytes, 0);
            assert_eq!(report.byte_size, slice_bytes as u64);
            resources.push((expert, report.resource_id, report.resource_generation));
        }
        registered.push(RegisteredTensor {
            name: tensor.name.clone(),
            layer,
            n_expert: tensor.n_expert,
            shape,
            slice_bytes: slice_bytes as u64,
            resources,
        });
    }
    let total_resources: usize = registered.iter().map(|t| t.resources.len()).sum();
    assert_eq!(total_resources, 24);
    let total_expected_bytes: u64 = registered
        .iter()
        .map(|tensor| tensor.slice_bytes * tensor.n_expert as u64)
        .sum();
    let budget_after_register = budget.snapshot().expect("budget after register");
    assert_eq!(budget_after_register.used_bytes, total_expected_bytes);
    assert_eq!(budget_after_register.reservation_count, 24);
    let accounting = budget.verify_accounting().expect("budget accounting");
    assert!(
        accounting.ok,
        "budget accounting issues: {:?}",
        accounting.issues
    );

    // Explicit quiescent-boundary bind of all four experts for every routed
    // tensor; duplicate registration of a live slice must be rejected.
    let duplicate = manager.register_expert_slice(
        &mut session,
        CudaExternalExpertSlice {
            tensor_name: &registered[0].name,
            layer: registered[0].layer,
            expert: 0,
            n_expert: registered[0].n_expert,
            dtype: forge_core::DType::F32,
            shape: registered[0].shape,
            bytes: vec![0u8; registered[0].slice_bytes as usize].as_slice(),
        },
    );
    assert!(matches!(
        duplicate,
        Err(CudaExternalExpertError::Duplicate(_))
    ));
    let wrong_dtype = manager.register_expert_slice(
        &mut session,
        CudaExternalExpertSlice {
            tensor_name: "blk.9.ffn_up_exps.weight",
            layer: 9,
            expert: 0,
            n_expert: 4,
            dtype: forge_core::DType::F16,
            shape: [1, 1],
            bytes: &[0u8; 4],
        },
    );
    assert!(matches!(
        wrong_dtype,
        Err(CudaExternalExpertError::Unsupported(_))
    ));

    for tensor in &registered {
        let experts: Vec<u32> = tensor
            .resources
            .iter()
            .map(|(expert, _, _)| *expert)
            .collect();
        let bind = manager
            .bind_expert_group(&mut session, &tensor.name, &experts, None)
            .expect("bind external CUDA expert group");
        assert_eq!(bind.bound_count, 4);
        assert_eq!(bind.removed_count, 0);
        assert!(!bind.replaced_previous_group);
        assert_eq!(bind.copied_bytes, 0);
        assert_eq!(
            session
                .gpu_expert_bound_ids(&tensor.name)
                .expect("bound ids"),
            vec![0, 1, 2, 3]
        );
    }

    let pre_decode = manager
        .snapshot(Some(&session))
        .expect("pre-decode snapshot");
    assert_eq!(pre_decode.resources.len(), 24);
    assert_eq!(pre_decode.stats.resources_bound, 24);
    assert_eq!(pre_decode.stats.bound_tensors, 6);
    assert_eq!(pre_decode.stats.bind_operations, 6);
    assert!(pre_decode.resources.iter().all(|resource| resource.bound
        && resource.state == "registered"
        && resource.placement.as_deref() == Some("external_device")
        && resource.direct_pointer_binding_verified
        && resource.consume_count == 0
        && resource.copied_bytes == 0));
    let native_pre = pre_decode.native_state.as_ref().expect("native state");
    assert_eq!(native_pre.live_resources, 24);
    assert_eq!(native_pre.bound_resources, 24);
    assert_eq!(native_pre.total_consumptions, 0);
    assert_eq!(native_pre.copied_bytes, 0);

    // Native consumption: decode through external device buffers and compare
    // against both normal GPU and CPU baselines.
    let streamed_logits = decode(&mut session);
    let diff_gpu = max_abs_diff(&streamed_logits, &normal_logits);
    let diff_cpu = max_abs_diff(&streamed_logits, &cpu_logits);
    assert!(
        diff_gpu <= LOGIT_PARITY_GPU_TOLERANCE,
        "external CUDA expert logits differ from normal GPU baseline: {diff_gpu}"
    );
    assert!(
        diff_cpu <= LOGIT_PARITY_CPU_TOLERANCE,
        "external CUDA expert logits differ from CPU baseline: {diff_cpu}"
    );
    let streamed_argmax = argmax(&streamed_logits);
    assert_eq!(streamed_argmax, normal_argmax);
    session.synchronize();

    let post_decode = manager
        .snapshot(Some(&session))
        .expect("post-decode snapshot");
    let consumed_resources = post_decode
        .resources
        .iter()
        .filter(|resource| resource.consume_count > 0)
        .count();
    let total_consumed: u64 = post_decode
        .resources
        .iter()
        .map(|resource| resource.consume_count)
        .sum();
    assert!(
        consumed_resources > 0,
        "no external CUDA expert was consumed"
    );
    assert!(total_consumed > 0);
    assert!(post_decode
        .resources
        .iter()
        .all(|resource| resource.copied_bytes == 0));
    let native_post = post_decode.native_state.as_ref().expect("native state");
    assert_eq!(native_post.total_consumptions, total_consumed);
    assert_eq!(native_post.copied_bytes, 0);
    assert_eq!(post_decode.stats.bytes_reserved_total, total_expected_bytes);

    // Overwrite every external allocation in place at a quiescent boundary.
    // Changed logits prove native CUDA MUL_MAT_ID read the external owners and
    // did not silently fall back to model-owned weights.
    let pattern = 0.5f32.to_ne_bytes();
    for tensor in &registered {
        let mut bytes = Vec::with_capacity(tensor.slice_bytes as usize);
        while bytes.len() < tensor.slice_bytes as usize {
            bytes.extend_from_slice(&pattern);
        }
        bytes.truncate(tensor.slice_bytes as usize);
        for (_, resource_id, _) in &tensor.resources {
            let report = manager
                .write_resource_bytes(&mut session, *resource_id, &bytes)
                .expect("quiescent in-place external expert overwrite");
            assert_eq!(report.copied_bytes, 0);
        }
    }
    session.clear_kv();
    session.synchronize();
    let corrupted_logits = decode(&mut session);
    let corrupt_diff = max_abs_diff(&corrupted_logits, &normal_logits);
    assert!(
        corrupt_diff > 1e-2,
        "overwriting external CUDA experts did not change logits: {corrupt_diff}"
    );
    session.synchronize();
    let post_corrupt = manager
        .snapshot(Some(&session))
        .expect("post-corrupt snapshot");
    let total_consumed_corrupt: u64 = post_corrupt
        .resources
        .iter()
        .map(|resource| resource.consume_count)
        .sum();
    assert!(total_consumed_corrupt > total_consumed);
    assert!(post_corrupt
        .resources
        .iter()
        .all(|resource| resource.copied_bytes == 0));
    assert_eq!(post_corrupt.stats.overwrite_operations, 24);
    assert_eq!(
        post_corrupt.stats.overwrite_bytes_total,
        total_expected_bytes
    );

    // Atomic bounded replacement of one tensor group to experts [0,1]; the
    // omitted resources become unbound and releasable.
    let replaced_index = 0usize;
    let replaced = &registered[replaced_index];
    let replacement = manager
        .bind_expert_group(&mut session, &replaced.name, &[0, 1], None)
        .expect("bounded replacement");
    assert_eq!(replacement.bound_count, 2);
    assert_eq!(replacement.removed_count, 2);
    assert!(replacement.replaced_previous_group);
    assert_eq!(replacement.copied_bytes, 0);
    assert_eq!(
        session
            .gpu_expert_bound_ids(&replaced.name)
            .expect("bound ids after replacement"),
        vec![0, 1]
    );
    let replacement_generation = replacement.binding_generation;
    let before_stale = manager
        .snapshot(Some(&session))
        .expect("snapshot before stale bind");
    let stale = manager.bind_expert_group(
        &mut session,
        &replaced.name,
        &[2, 3],
        Some(replacement_generation + 100),
    );
    assert!(stale.is_err(), "stale binding generation must be rejected");
    let after_stale = manager
        .snapshot(Some(&session))
        .expect("snapshot after stale bind");
    assert_eq!(after_stale.tensor_bindings, before_stale.tensor_bindings);
    assert_eq!(
        session
            .gpu_expert_bound_ids(&replaced.name)
            .expect("bound ids after stale bind"),
        vec![0, 1]
    );

    let replaced_snapshot = manager
        .snapshot(Some(&session))
        .expect("snapshot after replacement");
    assert_eq!(replaced_snapshot.stats.resources_bound, 22);
    assert_eq!(replaced_snapshot.stats.replace_operations, 1);
    assert_eq!(
        replaced_snapshot
            .resources
            .iter()
            .filter(|resource| resource.tensor_name == replaced.name && resource.bound)
            .map(|resource| resource.expert)
            .collect::<BTreeSet<_>>(),
        BTreeSet::from([0, 1])
    );

    // A bound resource cannot be released directly.
    let first_resource_id = replaced.resources[0].1;
    let bound_release = manager.release_expert_resource(&mut session, first_resource_id);
    assert!(matches!(
        bound_release,
        Err(CudaExternalExpertError::InvalidState(_))
    ));
    assert_eq!(
        budget
            .snapshot()
            .expect("budget after rejected release")
            .used_bytes,
        total_expected_bytes
    );

    // Unbind and release the second tensor group explicitly; accounting drops
    // by exactly the four released slices and the owners reach zero views.
    let released_tensor = &registered[1];
    let unbind = manager
        .unbind_expert_group(&mut session, &released_tensor.name, None)
        .expect("unbind external expert group");
    assert_eq!(unbind.removed_count, 4);
    assert_eq!(unbind.unbound_experts, vec![0, 1, 2, 3]);
    for (_, resource_id, _) in &released_tensor.resources {
        let release = manager
            .release_expert_resource(&mut session, *resource_id)
            .expect("release unbound external expert resource");
        assert!(!release.was_bound);
        assert_eq!(release.resource_id, *resource_id);
    }
    let drained = manager
        .wait_pending_releases(Duration::from_secs(5))
        .expect("drain external expert releases");
    assert_eq!(drained.pending, 0);
    assert!(!drained.timed_out);
    let used_before_double_release = budget
        .snapshot()
        .expect("budget before double release")
        .used_bytes;
    let duplicate_release = manager.release_expert_resource(
        &mut session,
        released_tensor.resources[0].1,
    );
    assert!(matches!(
        duplicate_release,
        Err(CudaExternalExpertError::NotFound(_))
    ));
    assert_eq!(
        budget
            .snapshot()
            .expect("budget after double release")
            .used_bytes,
        used_before_double_release
    );
    let duplicate_unbind = manager.unbind_expert_group(&mut session, &released_tensor.name, None);
    assert!(matches!(
        duplicate_unbind,
        Err(CudaExternalExpertError::InvalidState(_))
    ));
    let budget_after_release = budget.snapshot().expect("budget after release");
    assert_eq!(
        budget_after_release.used_bytes,
        total_expected_bytes - released_tensor.slice_bytes * released_tensor.n_expert as u64
    );
    let after_release = manager
        .snapshot(Some(&session))
        .expect("snapshot after release");
    assert_eq!(after_release.resources.len(), 20);
    assert_eq!(after_release.stats.resources_live, 20);
    assert_eq!(after_release.stats.release_requests, 4);
    assert_eq!(after_release.stats.releases_finalized, 4);
    assert_eq!(
        after_release.stats.bytes_released_total,
        released_tensor.slice_bytes * released_tensor.n_expert as u64
    );
    assert_eq!(
        session
            .gpu_expert_bound_ids(&released_tensor.name)
            .expect("native bound ids after unbind"),
        Vec::<u32>::new()
    );

    // Remaining bindings and resources are cleaned up with zero budget residue
    // and no leaked native resources.
    let cleanup = manager.cleanup(&mut session).expect("manager cleanup");
    assert!(cleanup.complete, "cleanup incomplete: {:?}", cleanup.errors);
    assert_eq!(cleanup.resources_remaining, 0);
    assert_eq!(cleanup.bound_tensors_remaining, 0);
    assert_eq!(cleanup.pending_releases_remaining, 0);
    assert_eq!(cleanup.budget_after.used_bytes, 0);
    assert_eq!(cleanup.budget_after.reservation_count, 0);
    assert!(cleanup.errors.is_empty());
    let second_cleanup = manager.cleanup(&mut session).expect("idempotent cleanup");
    assert!(second_cleanup.complete);
    assert_eq!(second_cleanup.resources_remaining, 0);
    assert_eq!(second_cleanup.budget_after.used_bytes, 0);
    let final_snapshot = manager.snapshot(Some(&session)).expect("final snapshot");
    assert!(final_snapshot.resources.is_empty());
    assert!(final_snapshot.tensor_bindings.is_empty());
    assert_eq!(final_snapshot.stats.resources_live, 0);
    assert_eq!(final_snapshot.stats.resources_bound, 0);
    assert_eq!(final_snapshot.stats.bound_tensors, 0);
    assert_eq!(final_snapshot.stats.pending_releases, 0);
    assert_eq!(final_snapshot.budget.used_bytes, 0);
    let final_native = final_snapshot
        .native_state
        .as_ref()
        .expect("final native state");
    assert_eq!(final_native.live_resources, 0);
    assert_eq!(final_native.bound_resources, 0);
    assert_eq!(final_native.total_consumptions, total_consumed_corrupt);
    assert_eq!(final_native.copied_bytes, 0);
    assert_eq!(final_native.destroyed_resources, 24);
    assert!(session
        .gpu_expert_resources()
        .expect("native resources after cleanup")
        .is_empty());
    drop(session);
    drop(runtime);

    let evidence = CudaExpertEvidence {
        model_architecture: architecture,
        routed_tensors: expert_tensors.len(),
        resources_registered: total_resources,
        native_consume_total: total_consumed_corrupt,
        consumed_resources,
        native_copied_bytes: final_native.copied_bytes,
        baseline_gpu_token_argmax: normal_argmax,
        baseline_cpu_token_argmax: cpu_argmax,
        streamed_token_argmax: streamed_argmax,
        parity_gpu_max_logit_diff: diff_gpu,
        parity_cpu_max_logit_diff: diff_cpu,
        corrupt_max_logit_diff: corrupt_diff,
        consumed_resources_after_corrupt: post_corrupt
            .resources
            .iter()
            .filter(|resource| resource.consume_count > 0)
            .count(),
        replaced_bound_experts: vec![0, 1],
        budget_used_bytes_registered: budget_after_register.used_bytes,
        budget_used_bytes_after_release: budget_after_release.used_bytes,
        resources_after_release: after_release.stats.resources_live,
        release_finalized: after_release.stats.releases_finalized,
        cleanup_complete: cleanup.complete,
        budget_used_bytes_after_cleanup: cleanup.budget_after.used_bytes,
        native_state_after_cleanup: format!(
            "live={} bound={} consumed={} copied={} destroyed={}",
            final_native.live_resources,
            final_native.bound_resources,
            final_native.total_consumptions,
            final_native.copied_bytes,
            final_native.destroyed_resources
        ),
        elapsed_ms: started.elapsed().as_millis() as u64,
        notes: vec![
            "R12.3 CUDA external device expert buffers with explicit quiescent-boundary group binding; not callback-scoped demand-time CUDA loading".to_string(),
            "hardware-validated scope is tiny-qwen2moe F32 routed experts only; quantized/F16/BF16 CUDA external experts are not claimed".to_string(),
            "RAMforge owns device-budget admission/accounting, resource mapping, binding replacement policy, unbind/release orchestration and bounded diagnostics; forgeCORE owns native CUDA allocation/views/consumption/release completion".to_string(),
            "not a performance claim; manual validation NOT TESTED".to_string(),
        ],
    };
    eprintln!(
        "{}",
        serde_json::to_string(&evidence).expect("serialize evidence")
    );
}

#[test]
#[ignore = "requires FORGE_TINY_QWEN2MOE=<tiny-qwen2moe GGUF>, CUDA R12.3 native build and RTX 3050"]
fn cuda_external_experts_budget_rejection_and_validation_rollback() {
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
    let (gpu_model, _selection) = load_gpu_model(&path, &runtime);
    let mut session = gpu_model
        .open_context(context_options())
        .expect("streaming GPU context");
    let tensor = gpu_model
        .expert_tensors()
        .expect("expert tensors")
        .into_iter()
        .find(|tensor| {
            tensor.kind == forge_core::ExpertTensorKind::Routed
                && tensor.layer.is_some()
                && tensor.n_expert > 1
        })
        .expect("routed expert tensor");
    let layer = tensor.layer.expect("routed tensor layer");
    let dtype = forge_core::DType::from_ggml(tensor.tensor_type).expect("dtype");
    assert_eq!(dtype, forge_core::DType::F32);
    let shape = [tensor.ne[0] as usize, tensor.ne[1] as usize];
    let slice_bytes_usize = tensor.slice_bytes as usize;
    assert!(slice_bytes_usize > 0);
    let mut slice = vec![0u8; slice_bytes_usize];
    gpu_model
        .read_tensor_bytes(&tensor.name, 0, &mut slice)
        .expect("read routed expert slice");

    // Capacity is exactly one slice: the first valid admission must survive
    // a subsequent admission rejection, and cleanup must release only it.
    let budget = Arc::new(
        DeviceMemoryBudget::new(
            format!(
                "cuda:{} {}",
                runtime.device().ordinal,
                runtime.device().name
            ),
            slice_bytes_usize as u64,
            0,
        )
        .expect("device budget"),
    );
    let mut manager = CudaExternalExpertManager::from_r12_runtime(&runtime, Arc::clone(&budget));
    manager
        .open_on_session(&mut session)
        .expect("open R12.3 model GPU expert streaming");

    // Admission validation must reject before any budget reservation,
    // allocation, upload or native registration occurs.
    let wrong_layer = manager.register_expert_slice(
        &mut session,
        CudaExternalExpertSlice {
            tensor_name: &tensor.name,
            layer: layer + 1,
            expert: 0,
            n_expert: tensor.n_expert,
            dtype,
            shape,
            bytes: &slice,
        },
    );
    assert!(matches!(
        wrong_layer,
        Err(CudaExternalExpertError::InvalidConfiguration(_))
    ));
    let wrong_dtype = manager.register_expert_slice(
        &mut session,
        CudaExternalExpertSlice {
            tensor_name: &tensor.name,
            layer,
            expert: 0,
            n_expert: tensor.n_expert,
            dtype: forge_core::DType::F16,
            shape,
            bytes: &slice,
        },
    );
    assert!(matches!(
        wrong_dtype,
        Err(CudaExternalExpertError::Unsupported(_))
    ));
    let wrong_tensor_suffix = format!("blk.{layer}.ffn_gate.weight");
    let bad_suffix = manager.register_expert_slice(
        &mut session,
        CudaExternalExpertSlice {
            tensor_name: &wrong_tensor_suffix,
            layer,
            expert: 0,
            n_expert: tensor.n_expert,
            dtype,
            shape,
            bytes: &slice,
        },
    );
    assert!(matches!(
        bad_suffix,
        Err(CudaExternalExpertError::InvalidConfiguration(_))
    ));
    let zero_shape = manager.register_expert_slice(
        &mut session,
        CudaExternalExpertSlice {
            tensor_name: &tensor.name,
            layer,
            expert: 0,
            n_expert: tensor.n_expert,
            dtype,
            shape: [0, shape[1]],
            bytes: &[],
        },
    );
    assert!(matches!(
        zero_shape,
        Err(CudaExternalExpertError::InvalidConfiguration(_))
    ));
    let bad_expert = manager.register_expert_slice(
        &mut session,
        CudaExternalExpertSlice {
            tensor_name: &tensor.name,
            layer,
            expert: tensor.n_expert,
            n_expert: tensor.n_expert,
            dtype,
            shape,
            bytes: &slice,
        },
    );
    assert!(matches!(
        bad_expert,
        Err(CudaExternalExpertError::InvalidConfiguration(_))
    ));
    let short_bytes = manager.register_expert_slice(
        &mut session,
        CudaExternalExpertSlice {
            tensor_name: &tensor.name,
            layer,
            expert: 0,
            n_expert: tensor.n_expert,
            dtype,
            shape,
            bytes: &slice[..slice.len() - 1],
        },
    );
    assert!(matches!(
        short_bytes,
        Err(CudaExternalExpertError::InvalidConfiguration(_))
    ));

    let untouched = budget.snapshot().expect("budget after validation rejects");
    assert_eq!(untouched.allocation_count, 0);
    assert_eq!(untouched.reservation_count, 0);
    assert_eq!(untouched.rejection_count, 0);
    assert_eq!(untouched.used_bytes, 0);
    let validation_stats = manager.stats();
    assert_eq!(validation_stats.resources_registered_total, 0);
    assert_eq!(validation_stats.budget_rejections, 0);

    let first = manager
        .register_expert_slice(
            &mut session,
            CudaExternalExpertSlice {
                tensor_name: &tensor.name,
                layer,
                expert: 0,
                n_expert: tensor.n_expert,
                dtype,
                shape,
                bytes: &slice,
            },
        )
        .expect("first valid expert admission");
    assert_eq!(first.placement, "external_device");
    assert_eq!(first.byte_size, slice_bytes_usize as u64);
    let committed = budget.snapshot().expect("budget after first admission");
    assert_eq!(committed.used_bytes, slice_bytes_usize as u64);
    assert_eq!(committed.reservation_count, 1);
    assert_eq!(committed.committed_count, 1);
    assert_eq!(committed.allocation_count, 1);
    assert_eq!(committed.rejection_count, 0);
    assert_eq!(
        session
            .gpu_expert_state()
            .expect("native state after first admission")
            .live_resources,
        1
    );

    // Second slice needs another full slice; reservation rejects before any
    // device allocation/upload/native registration and leaves first intact.
    let second = manager.register_expert_slice(
        &mut session,
        CudaExternalExpertSlice {
            tensor_name: &tensor.name,
            layer,
            expert: 1,
            n_expert: tensor.n_expert,
            dtype,
            shape,
            bytes: &slice,
        },
    );
    assert!(matches!(
        second,
        Err(CudaExternalExpertError::Budget(
            ramforge_runtime::DeviceBudgetError::InsufficientCapacity { .. }
        ))
    ));
    let rejected = budget.snapshot().expect("budget after rejected admission");
    assert_eq!(rejected.used_bytes, slice_bytes_usize as u64);
    assert_eq!(rejected.reservation_count, 1);
    assert_eq!(rejected.committed_count, 1);
    assert_eq!(rejected.allocation_count, 1);
    assert_eq!(rejected.rejection_count, 1);
    let rejection_stats = manager.stats();
    assert_eq!(rejection_stats.resources_registered_total, 1);
    assert_eq!(rejection_stats.resources_live, 1);
    assert_eq!(rejection_stats.budget_rejections, 1);
    assert!(rejection_stats.last_error.is_some());
    assert_eq!(
        session
            .gpu_expert_state()
            .expect("native state after rejected admission")
            .live_resources,
        1
    );
    assert_eq!(
        session
            .gpu_expert_resources()
            .expect("native resources after rejected admission")
            .len(),
        1
    );

    let cleanup = manager.cleanup(&mut session).expect("manager cleanup");
    assert!(cleanup.complete);
    assert_eq!(cleanup.resources_remaining, 0);
    assert_eq!(cleanup.budget_after.used_bytes, 0);
    assert_eq!(cleanup.budget_after.reservation_count, 0);
    assert_eq!(cleanup.budget_after.release_count, 1);
    let final_native = session.gpu_expert_state().expect("final native state");
    assert_eq!(final_native.live_resources, 0);
    assert_eq!(final_native.bound_resources, 0);
    assert!(session
        .gpu_expert_resources()
        .expect("final native resources")
        .is_empty());
    assert!(budget
        .verify_accounting()
        .expect("final budget accounting")
        .ok);
    eprintln!(
        "{}",
        serde_json::to_string(&serde_json::json!({
            "label": "cuda-external-expert-budget-rejection",
            "tensor_name": tensor.name,
            "layer": layer,
            "n_expert": tensor.n_expert,
            "slice_bytes": slice_bytes_usize,
            "budget_capacity_bytes": slice_bytes_usize,
            "validation_requests_rejected": 6,
            "budget_rejections": rejection_stats.budget_rejections,
            "first_resource_registered_total": rejection_stats.resources_registered_total,
            "first_resource_live": rejection_stats.resources_live,
            "rejected_budget_used_bytes": rejected.used_bytes,
            "rejected_budget_peak_used_bytes": rejected.peak_used_bytes,
            "rejected_budget_reservation_count": rejected.reservation_count,
            "rejected_budget_commit_count": rejected.commit_count,
            "rejected_budget_rejection_count": rejected.rejection_count,
            "cleanup_complete": cleanup.complete,
            "cleanup_budget_used_bytes": cleanup.budget_after.used_bytes,
            "cleanup_budget_release_count": cleanup.budget_after.release_count,
            "final_native_live_resources": final_native.live_resources,
            "final_native_bound_resources": final_native.bound_resources,
            "notes": [
                "real RTX 3050 tiny-qwen2moe F32 quiescent-boundary admission test",
                "validation rejects occur before budget/device/native mutation",
                "second valid slice is rejected by DeviceMemoryBudget before allocation/upload/registration while first live slice remains intact",
                "cleanup releases the only admitted slice and returns native/budget residue to zero",
                "not callback-scoped CUDA demand-time loading; manual validation NOT TESTED"
            ]
        }))
        .expect("serialize budget evidence")
    );
}
