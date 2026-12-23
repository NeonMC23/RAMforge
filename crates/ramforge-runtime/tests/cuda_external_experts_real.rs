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
    let duplicate_release =
        manager.release_expert_resource(&mut session, released_tensor.resources[0].1);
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
    assert!(
        budget
            .verify_accounting()
            .expect("final budget accounting")
            .ok
    );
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

#[test]
#[ignore = "requires FORGE_TINY_QWEN2MOE=<tiny-qwen2moe GGUF>, CUDA R12.3 native build and RTX 3050"]
fn cuda_async_expert_transfer_tiny_qwen2moe_upload_lifecycle() {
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
    let runtime = R12GpuRuntime::open(Some("cuda:0")).expect("R12 GPU runtime");
    let (gpu_model, _selection) = load_gpu_model(&path, &runtime);
    let mut normal_context = gpu_model
        .open_context(context_options())
        .expect("normal GPU context");
    let normal_logits = decode(&mut normal_context);
    let normal_argmax = argmax(&normal_logits);
    drop(normal_context);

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
    let slice_bytes = slice_bytes_usize as u64;
    let mut slice = vec![0u8; slice_bytes_usize];
    gpu_model
        .read_tensor_bytes(&tensor.name, 0, &mut slice)
        .expect("read routed expert slice");

    let observed = runtime.device_memory().expect("device memory snapshot");
    let budget = Arc::new(
        DeviceMemoryBudget::new(
            format!(
                "cuda:{} {}",
                runtime.device().ordinal,
                runtime.device().name
            ),
            observed.free_bytes.min(slice_bytes.saturating_mul(16)),
            0,
        )
        .expect("device budget"),
    );
    let mut manager = CudaExternalExpertManager::from_r12_runtime(&runtime, Arc::clone(&budget));
    manager
        .configure_async_expert_transfer_limits(2, slice_bytes.saturating_mul(2))
        .expect("configure async limits");
    manager
        .open_on_session(&mut session)
        .expect("open R12.3 model GPU expert streaming");

    let baseline_accounting = manager
        .async_transfer_snapshot()
        .expect("baseline async snapshot")
        .provider_accounting;

    // Request validation must reject before any budget, allocation or provider
    // job mutation.
    let invalid = manager.begin_async_register_expert_slice(CudaExternalExpertSlice {
        tensor_name: &tensor.name,
        layer: layer + 1,
        expert: 0,
        n_expert: tensor.n_expert,
        dtype,
        shape,
        bytes: &slice,
    });
    assert!(matches!(
        invalid,
        Err(CudaExternalExpertError::InvalidConfiguration(_))
    ));
    let untouched = manager
        .async_transfer_snapshot()
        .expect("snapshot after validation reject");
    assert_eq!(untouched.stats.submitted_jobs, 0);
    assert_eq!(untouched.stats.admission_rejections, 0);
    assert_eq!(untouched.stats.staging_bytes_outstanding, 0);
    assert_eq!(untouched.device_budget.used_bytes, 0);
    assert_eq!(untouched.device_budget.reservation_count, 0);

    let submission = manager
        .begin_async_register_expert_slice(CudaExternalExpertSlice {
            tensor_name: &tensor.name,
            layer,
            expert: 0,
            n_expert: tensor.n_expert,
            dtype,
            shape,
            bytes: &slice,
        })
        .expect("submit async expert upload");
    assert_eq!(submission.schema_version, 1);
    assert_eq!(submission.policy_job_id, 1);
    assert_eq!(submission.pending_jobs, 1);
    assert_eq!(submission.staging_bytes_outstanding, slice_bytes);
    assert_eq!(submission.device_budget_used_bytes, slice_bytes);
    let pending_report = &submission.report;
    assert_eq!(
        pending_report.state,
        ramforge_runtime::CudaAsyncExpertTransferState::Pending
    );
    assert_eq!(
        pending_report.provider_contract_version,
        forge_core::GPU_EXPERT_TRANSFER_CONTRACT_VERSION
    );
    assert_eq!(pending_report.provider_job_id, 1);
    assert!(pending_report.provider_job_generation > 0);
    assert_ne!(pending_report.provider_stream_id, 0);
    assert_ne!(pending_report.provider_completion_event_id, 0);
    assert!(pending_report.submitted_ns > 1_600_000_000_000_000_000);
    assert_eq!(pending_report.terminal_ns, None);
    assert_eq!(pending_report.byte_size, slice_bytes);
    assert_eq!(pending_report.submitted_bytes, slice_bytes);
    assert_eq!(pending_report.completed_bytes, 0);
    assert_eq!(pending_report.failed_bytes, 0);
    assert_eq!(pending_report.unknown_bytes, 0);
    assert_eq!(pending_report.inflight_bytes, slice_bytes);
    assert!(pending_report.provider_source_retained);
    assert!(pending_report.provider_destination_retained);
    assert!(!pending_report.provider_retentions_released);
    assert!(!pending_report.staging_released);
    assert!(pending_report.device_budget_committed);
    assert_eq!(pending_report.failure, None);

    let pending_snapshot = manager
        .async_transfer_snapshot()
        .expect("pending async snapshot");
    assert_eq!(pending_snapshot.stats.submitted_jobs, 1);
    assert_eq!(pending_snapshot.stats.completed_jobs, 0);
    assert_eq!(pending_snapshot.stats.pending_jobs, 1);
    assert_eq!(
        pending_snapshot.stats.staging_bytes_outstanding,
        slice_bytes
    );
    assert_eq!(pending_snapshot.stats.staging_bytes_peak, slice_bytes);
    assert_eq!(pending_snapshot.pending.len(), 1);
    assert!(pending_snapshot.history.is_empty());
    assert_eq!(
        pending_snapshot.provider_accounting.submitted_operations
            - baseline_accounting.submitted_operations,
        1
    );
    assert_eq!(
        pending_snapshot.provider_accounting.submitted_bytes - baseline_accounting.submitted_bytes,
        slice_bytes
    );
    assert_eq!(
        pending_snapshot.provider_accounting.inflight_operations
            - baseline_accounting.inflight_operations,
        1
    );
    assert_eq!(
        pending_snapshot.provider_accounting.completed_operations,
        baseline_accounting.completed_operations
    );

    let duplicate = manager.begin_async_register_expert_slice(CudaExternalExpertSlice {
        tensor_name: &tensor.name,
        layer,
        expert: 0,
        n_expert: tensor.n_expert,
        dtype,
        shape,
        bytes: &slice,
    });
    assert!(matches!(
        duplicate,
        Err(CudaExternalExpertError::Duplicate(_))
    ));

    // Cleanup must refuse while the upload is unresolved and must not bypass
    // the device-budget charge.
    let blocked_cleanup = manager.cleanup(&mut session).expect("cleanup refusal");
    assert!(!blocked_cleanup.complete);
    assert!(blocked_cleanup
        .errors
        .iter()
        .any(|error| error.contains("asynchronous expert transfer job")));
    assert_eq!(blocked_cleanup.resources_remaining, 0);
    assert_eq!(blocked_cleanup.budget_after.used_bytes, slice_bytes);
    assert_eq!(blocked_cleanup.budget_after.reservation_count, 1);

    let cancellation = manager
        .request_async_expert_transfer_cancellation(1)
        .expect("cancellation report");
    assert_eq!(cancellation.policy_job_id, 1);
    assert!(!cancellation.in_flight_cancellation_supported);
    assert!(cancellation.state_unchanged);
    assert_eq!(
        cancellation.state,
        ramforge_runtime::CudaAsyncExpertTransferState::Pending
    );
    assert_eq!(cancellation.staging_bytes_outstanding, slice_bytes);
    assert_eq!(cancellation.device_budget_used_bytes, slice_bytes);

    let drain = manager
        .wait_async_expert_transfers(&mut session, Duration::from_secs(10))
        .expect("wait async expert upload");
    assert_eq!(drain.pending_jobs, 0);
    assert_eq!(drain.completed_now, 1);
    assert_eq!(drain.failed_now, 0);
    assert!(!drain.timed_out);
    assert!(!drain.failed_closed);
    assert_eq!(drain.staging_bytes_outstanding, 0);
    assert_eq!(drain.device_budget_used_bytes, slice_bytes);
    assert_eq!(drain.history_entries, 1);
    assert_eq!(drain.history_evictions, 0);
    assert_eq!(drain.last_error, None);

    let completed_snapshot = manager
        .async_transfer_snapshot()
        .expect("completed async snapshot");
    assert_eq!(completed_snapshot.stats.submitted_jobs, 1);
    assert_eq!(completed_snapshot.stats.completed_jobs, 1);
    assert_eq!(completed_snapshot.stats.failed_jobs, 0);
    assert_eq!(completed_snapshot.stats.pending_jobs, 0);
    assert_eq!(completed_snapshot.stats.retained_failed_jobs, 0);
    assert_eq!(completed_snapshot.stats.submitted_bytes, slice_bytes);
    assert_eq!(completed_snapshot.stats.completed_bytes, slice_bytes);
    assert_eq!(completed_snapshot.stats.failed_bytes, 0);
    assert_eq!(completed_snapshot.stats.unknown_bytes, 0);
    assert_eq!(completed_snapshot.stats.staging_bytes_outstanding, 0);
    assert_eq!(completed_snapshot.stats.staging_bytes_peak, slice_bytes);
    assert_eq!(completed_snapshot.stats.cancellation_requests, 1);
    assert_eq!(completed_snapshot.stats.cancellation_unsupported, 1);
    assert_eq!(completed_snapshot.stats.admission_rejections, 0);
    assert_eq!(completed_snapshot.stats.completed_resource_registrations, 1);
    assert_eq!(completed_snapshot.failed_closed_reason, None);
    assert!(completed_snapshot.pending.is_empty());
    assert_eq!(completed_snapshot.history.len(), 1);
    let report = completed_snapshot.history[0].clone();
    assert_eq!(report.policy_job_id, 1);
    assert_eq!(
        report.state,
        ramforge_runtime::CudaAsyncExpertTransferState::Completed
    );
    assert_eq!(report.resource_id, pending_report.resource_id);
    assert_eq!(report.tensor_name, tensor.name);
    assert_eq!(report.layer, layer);
    assert_eq!(report.expert, 0);
    assert_eq!(report.byte_size, slice_bytes);
    assert_eq!(report.submitted_bytes, slice_bytes);
    assert_eq!(report.completed_bytes, slice_bytes);
    assert_eq!(report.failed_bytes, 0);
    assert_eq!(report.unknown_bytes, 0);
    assert_eq!(report.inflight_bytes, 0);
    assert!(report.provider_retentions_released);
    assert!(!report.provider_source_retained);
    assert!(!report.provider_destination_retained);
    assert!(report.staging_released);
    assert!(report.device_budget_committed);
    assert_eq!(report.failure, None);
    let terminal_ns = report.terminal_ns.expect("terminal timestamp");
    assert!(terminal_ns >= report.submitted_ns);
    assert_eq!(
        completed_snapshot.provider_accounting.submitted_operations
            - baseline_accounting.submitted_operations,
        1
    );
    assert_eq!(
        completed_snapshot.provider_accounting.submitted_bytes
            - baseline_accounting.submitted_bytes,
        slice_bytes
    );
    assert_eq!(
        completed_snapshot.provider_accounting.completed_operations
            - baseline_accounting.completed_operations,
        1
    );
    assert_eq!(
        completed_snapshot.provider_accounting.completed_bytes
            - baseline_accounting.completed_bytes,
        slice_bytes
    );
    assert_eq!(
        completed_snapshot.provider_accounting.inflight_operations,
        baseline_accounting.inflight_operations
    );
    assert_eq!(
        completed_snapshot.provider_accounting.failed_operations,
        baseline_accounting.failed_operations
    );
    assert_eq!(
        completed_snapshot.provider_accounting.unknown_bytes,
        baseline_accounting.unknown_bytes
    );
    assert_eq!(completed_snapshot.device_budget.used_bytes, slice_bytes);
    assert_eq!(completed_snapshot.device_budget.reservation_count, 1);
    assert_eq!(completed_snapshot.device_budget.committed_count, 1);
    assert!(
        budget
            .verify_accounting()
            .expect("async budget accounting")
            .ok
    );

    // Successful async upload is registered as ordinary native external expert
    // state with no copy at registration/binding time.
    let registered = manager
        .snapshot(Some(&session))
        .expect("snapshot after async registration");
    assert_eq!(registered.resources.len(), 1);
    let resource = &registered.resources[0];
    assert_eq!(resource.resource_id, report.resource_id);
    assert_eq!(resource.resource_generation, report.resource_generation);
    assert_eq!(resource.state, "registered");
    assert!(!resource.bound);
    assert_eq!(resource.placement.as_deref(), Some("external_device"));
    assert!(resource.direct_pointer_binding_verified);
    assert_eq!(resource.copied_bytes, 0);
    assert_eq!(registered.stats.resources_registered_total, 1);
    let native = registered.native_state.as_ref().expect("native state");
    assert_eq!(native.live_resources, 1);
    assert_eq!(native.bound_resources, 0);
    assert_eq!(native.copied_bytes, 0);

    let bind = manager
        .bind_expert_group(&mut session, &tensor.name, &[0], None)
        .expect("bind asynchronously uploaded expert");
    assert_eq!(bind.bound_count, 1);
    assert!(bind.bound_experts.contains(&0));
    assert_eq!(bind.copied_bytes, 0);
    let streamed_logits = decode(&mut session);
    let parity_diff = max_abs_diff(&streamed_logits, &normal_logits);
    assert!(
        parity_diff <= LOGIT_PARITY_GPU_TOLERANCE,
        "async uploaded external expert logits differ from normal GPU baseline: {parity_diff}"
    );
    assert_eq!(argmax(&streamed_logits), normal_argmax);
    session.synchronize();

    let cleanup = manager.cleanup(&mut session).expect("async cleanup");
    assert!(cleanup.complete, "cleanup incomplete: {:?}", cleanup.errors);
    assert_eq!(cleanup.resources_remaining, 0);
    assert_eq!(cleanup.bound_tensors_remaining, 0);
    assert_eq!(cleanup.pending_releases_remaining, 0);
    assert_eq!(cleanup.budget_after.used_bytes, 0);
    assert_eq!(cleanup.budget_after.reservation_count, 0);
    assert!(
        budget
            .verify_accounting()
            .expect("cleanup budget accounting")
            .ok
    );
    let final_async = manager
        .async_transfer_snapshot()
        .expect("final async snapshot");
    assert_eq!(final_async.stats.completed_jobs, 1);
    assert_eq!(final_async.stats.pending_jobs, 0);
    assert_eq!(final_async.stats.history_entries, 1);
    assert!(final_async.pending.is_empty());
    assert_eq!(final_async.history.len(), 1);
    assert_eq!(final_async.device_budget.used_bytes, 0);
    assert_eq!(
        final_async.provider_accounting.inflight_operations,
        baseline_accounting.inflight_operations
    );
    let final_native = manager
        .snapshot(Some(&session))
        .expect("final native snapshot");
    assert!(final_native.resources.is_empty());
    assert_eq!(final_native.budget.used_bytes, 0);
    assert_eq!(final_native.native_state.expect("native").live_resources, 0);
    drop(session);
    drop(runtime);

    eprintln!(
        "{}",
        serde_json::to_string(&serde_json::json!({
            "schema": "ramforge.fc_async_02.rtx3050.lifecycle.v1",
            "model_architecture": gpu_model.metadata().description,
            "tensor": tensor.name,
            "expert": 0,
            "slice_bytes": slice_bytes,
            "policy_job_id": report.policy_job_id,
            "provider_runtime_epoch": report.provider_runtime_epoch,
            "provider_job_id": report.provider_job_id,
            "provider_job_generation": report.provider_job_generation,
            "provider_contract_version": report.provider_contract_version,
            "provider_stream_id": report.provider_stream_id,
            "provider_completion_event_id": report.provider_completion_event_id,
            "submitted_ns": report.submitted_ns,
            "terminal_ns": report.terminal_ns,
            "completed_bytes": report.completed_bytes,
            "parity_gpu_max_logit_diff": parity_diff,
            "token_argmax": normal_argmax,
            "cleanup_complete": cleanup.complete,
            "elapsed_ms": started.elapsed().as_millis() as u64,
            "notes": [
                "FC-ASYNC-02 RAMforge async H2D expert-upload lifecycle on RTX 3050 tiny-qwen2moe F32 fixture",
                "one runtime/device/owner thread; provider-owned stream/fence; explicit native retention and completion-time accounting",
                "no in-flight cancellation (request is explicitly unsupported and leaves state unchanged)",
                "no pipeline overlap/scheduler/performance claim; manual validation NOT TESTED"
            ]
        }))
        .expect("serialize async evidence")
    );
}

#[test]
#[ignore = "requires FORGE_TINY_QWEN2MOE=<tiny-qwen2moe GGUF>, CUDA R12.3 native build and RTX 3050"]
fn cuda_async_expert_transfer_admission_and_budget_rejections() {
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
    let slice_bytes = slice_bytes_usize as u64;
    let mut slice0 = vec![0u8; slice_bytes_usize];
    let mut slice1 = vec![0u8; slice_bytes_usize];
    gpu_model
        .read_tensor_bytes(&tensor.name, 0, &mut slice0)
        .expect("read expert 0 slice");
    gpu_model
        .read_tensor_bytes(&tensor.name, slice_bytes, &mut slice1)
        .expect("read expert 1 slice");

    // Exact one-slice device budget. Admission-limit and staging-limit checks
    // must reject before touching the budget; the third request reaches budget
    // reservation and is rejected there.
    let budget = Arc::new(
        DeviceMemoryBudget::new(
            format!(
                "cuda:{} {}",
                runtime.device().ordinal,
                runtime.device().name
            ),
            slice_bytes,
            0,
        )
        .expect("device budget"),
    );
    let mut manager = CudaExternalExpertManager::from_r12_runtime(&runtime, Arc::clone(&budget));
    manager
        .open_on_session(&mut session)
        .expect("open R12.3 model GPU expert streaming");
    manager
        .configure_async_expert_transfer_limits(1, slice_bytes.saturating_mul(4))
        .expect("configure pending limit");
    let invalid_limit = manager.configure_async_expert_transfer_limits(0, slice_bytes);
    assert!(matches!(
        invalid_limit,
        Err(CudaExternalExpertError::InvalidConfiguration(_))
    ));
    let invalid_staging_limit = manager.configure_async_expert_transfer_limits(1, 0);
    assert!(matches!(
        invalid_staging_limit,
        Err(CudaExternalExpertError::InvalidConfiguration(_))
    ));

    let first = manager
        .begin_async_register_expert_slice(CudaExternalExpertSlice {
            tensor_name: &tensor.name,
            layer,
            expert: 0,
            n_expert: tensor.n_expert,
            dtype,
            shape,
            bytes: &slice0,
        })
        .expect("first async admission");
    assert_eq!(first.pending_jobs, 1);
    assert_eq!(first.device_budget_used_bytes, slice_bytes);

    let pending_limit = manager.begin_async_register_expert_slice(CudaExternalExpertSlice {
        tensor_name: &tensor.name,
        layer,
        expert: 1,
        n_expert: tensor.n_expert,
        dtype,
        shape,
        bytes: &slice1,
    });
    assert!(matches!(
        pending_limit,
        Err(CudaExternalExpertError::Busy(_))
    ));
    let after_pending_limit = manager
        .async_transfer_snapshot()
        .expect("snapshot after pending-limit rejection");
    assert_eq!(after_pending_limit.stats.admission_rejections, 1);
    assert_eq!(after_pending_limit.stats.staging_admission_rejections, 0);
    assert_eq!(after_pending_limit.stats.device_budget_rejections, 0);
    assert_eq!(after_pending_limit.stats.pending_jobs, 1);
    assert_eq!(
        after_pending_limit.stats.staging_bytes_outstanding,
        slice_bytes
    );
    assert_eq!(after_pending_limit.device_budget.used_bytes, slice_bytes);
    assert_eq!(after_pending_limit.device_budget.reservation_count, 1);

    manager
        .configure_async_expert_transfer_limits(4, slice_bytes)
        .expect("configure exact staging limit");
    let staging_limit = manager.begin_async_register_expert_slice(CudaExternalExpertSlice {
        tensor_name: &tensor.name,
        layer,
        expert: 1,
        n_expert: tensor.n_expert,
        dtype,
        shape,
        bytes: &slice1,
    });
    assert!(matches!(
        staging_limit,
        Err(CudaExternalExpertError::Busy(_))
    ));
    let after_staging_limit = manager
        .async_transfer_snapshot()
        .expect("snapshot after staging-limit rejection");
    assert_eq!(after_staging_limit.stats.admission_rejections, 2);
    assert_eq!(after_staging_limit.stats.staging_admission_rejections, 1);
    assert_eq!(after_staging_limit.stats.device_budget_rejections, 0);
    assert_eq!(after_staging_limit.stats.pending_jobs, 1);
    assert_eq!(after_staging_limit.device_budget.used_bytes, slice_bytes);

    manager
        .configure_async_expert_transfer_limits(4, slice_bytes.saturating_mul(4))
        .expect("configure generous staging limit");
    let budget_limit = manager.begin_async_register_expert_slice(CudaExternalExpertSlice {
        tensor_name: &tensor.name,
        layer,
        expert: 1,
        n_expert: tensor.n_expert,
        dtype,
        shape,
        bytes: &slice1,
    });
    assert!(matches!(
        budget_limit,
        Err(CudaExternalExpertError::Budget(_))
    ));
    let after_budget_limit = manager
        .async_transfer_snapshot()
        .expect("snapshot after budget rejection");
    assert_eq!(after_budget_limit.stats.admission_rejections, 2);
    assert_eq!(after_budget_limit.stats.staging_admission_rejections, 1);
    assert_eq!(after_budget_limit.stats.device_budget_rejections, 1);
    assert_eq!(after_budget_limit.stats.submitted_jobs, 1);
    assert_eq!(after_budget_limit.stats.submitted_bytes, slice_bytes);
    assert_eq!(after_budget_limit.stats.pending_jobs, 1);
    assert_eq!(
        after_budget_limit.stats.staging_bytes_outstanding,
        slice_bytes
    );
    assert_eq!(after_budget_limit.pending.len(), 1);
    assert_eq!(after_budget_limit.pending[0].policy_job_id, 1);
    assert_eq!(after_budget_limit.device_budget.used_bytes, slice_bytes);
    assert_eq!(after_budget_limit.device_budget.reservation_count, 1);
    assert_eq!(after_budget_limit.device_budget.allocation_count, 1);
    assert_eq!(after_budget_limit.device_budget.rejection_count, 1);
    assert!(
        budget
            .verify_accounting()
            .expect("rejected admission budget accounting")
            .ok
    );
    let stats = manager.stats();
    assert_eq!(stats.budget_rejections, 1);
    assert_eq!(stats.resources_registered_total, 0);

    let drain = manager
        .wait_async_expert_transfers(&mut session, Duration::from_secs(10))
        .expect("wait first async upload");
    assert_eq!(drain.pending_jobs, 0);
    assert_eq!(drain.completed_now, 1);
    assert_eq!(drain.failed_now, 0);
    assert!(!drain.failed_closed);
    assert_eq!(drain.staging_bytes_outstanding, 0);
    assert_eq!(drain.device_budget_used_bytes, slice_bytes);
    let cleanup = manager
        .cleanup(&mut session)
        .expect("cleanup after rejected admissions");
    assert!(cleanup.complete, "cleanup incomplete: {:?}", cleanup.errors);
    assert_eq!(cleanup.resources_remaining, 0);
    assert_eq!(cleanup.budget_after.used_bytes, 0);
    assert_eq!(cleanup.budget_after.reservation_count, 0);
    assert!(
        budget
            .verify_accounting()
            .expect("cleanup budget accounting")
            .ok
    );
    drop(session);
    drop(runtime);

    eprintln!(
        "{}",
        serde_json::to_string(&serde_json::json!({
            "schema": "ramforge.fc_async_02.rtx3050.admission_rejections.v1",
            "slice_bytes": slice_bytes,
            "pending_limit_rejections": 1,
            "staging_limit_rejections": 1,
            "device_budget_rejections": 1,
            "budget_after_rejections": slice_bytes,
            "first_job_completed": true,
            "cleanup_complete": true,
            "budget_after_cleanup": cleanup.budget_after.used_bytes,
            "elapsed_ms": started.elapsed().as_millis() as u64,
            "notes": [
                "RAMforge-owned bounded pending/staging/device-budget admission policy over forgeCORE async H2D transfer contract",
                "rejections leave the surviving admitted job and budget accounting intact",
                "manual validation NOT TESTED"
            ]
        }))
        .expect("serialize admission evidence")
    );
}

#[test]
#[ignore = "requires FORGE_TINY_QWEN2MOE=<tiny-qwen2moe GGUF>, CUDA R12.3 native build and RTX 3050"]
fn cuda_async_expert_transfer_group_lifecycle_publication_parity_and_discard() {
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
    let runtime = R12GpuRuntime::open(Some("cuda:0")).expect("R12 GPU runtime");
    let (gpu_model, _selection) = load_gpu_model(&path, &runtime);
    let mut normal_context = gpu_model
        .open_context(context_options())
        .expect("normal GPU context");
    let normal_logits = decode(&mut normal_context);
    let normal_argmax = argmax(&normal_logits);
    drop(normal_context);

    let mut session = gpu_model
        .open_context(context_options())
        .expect("streaming GPU context");
    let routed: Vec<_> = gpu_model
        .expert_tensors()
        .expect("expert tensors")
        .into_iter()
        .filter(|tensor| {
            tensor.kind == forge_core::ExpertTensorKind::Routed
                && tensor.layer.is_some()
                && tensor.n_expert > 1
        })
        .collect();
    assert!(
        routed.len() >= 2,
        "tiny fixture needs at least two routed tensors"
    );
    let tensor = &routed[0];
    let other_tensor = routed
        .iter()
        .find(|candidate| candidate.name != tensor.name)
        .expect("second routed tensor");
    let layer = tensor.layer.expect("routed layer");
    let dtype = forge_core::DType::from_ggml(tensor.tensor_type).expect("dtype");
    assert_eq!(dtype, forge_core::DType::F32);
    assert_eq!(tensor.n_expert, 4);
    let shape = [tensor.ne[0] as usize, tensor.ne[1] as usize];
    let slice_bytes_usize = tensor.slice_bytes as usize;
    let slice_bytes = slice_bytes_usize as u64;
    let mut slices = Vec::new();
    for expert in 0..tensor.n_expert {
        let mut slice = vec![0u8; slice_bytes_usize];
        gpu_model
            .read_tensor_bytes(&tensor.name, expert as u64 * slice_bytes, &mut slice)
            .expect("read routed expert slice");
        slices.push(slice);
    }
    let other_layer = other_tensor.layer.expect("second routed layer");
    let other_dtype = forge_core::DType::from_ggml(other_tensor.tensor_type).expect("dtype");
    assert_eq!(other_dtype, forge_core::DType::F32);
    let other_shape = [other_tensor.ne[0] as usize, other_tensor.ne[1] as usize];
    let other_slice_bytes_usize = other_tensor.slice_bytes as usize;
    assert_eq!(other_slice_bytes_usize, slice_bytes_usize);
    let mut other_slice = vec![0u8; other_slice_bytes_usize];
    gpu_model
        .read_tensor_bytes(&other_tensor.name, 0, &mut other_slice)
        .expect("read second tensor expert slice");

    let observed = runtime.device_memory().expect("device memory snapshot");
    let budget = Arc::new(
        DeviceMemoryBudget::new(
            format!(
                "cuda:{} {}",
                runtime.device().ordinal,
                runtime.device().name
            ),
            observed.free_bytes.min(slice_bytes.saturating_mul(16)),
            0,
        )
        .expect("device budget"),
    );
    let mut manager = CudaExternalExpertManager::from_r12_runtime(&runtime, Arc::clone(&budget));
    manager
        .configure_async_expert_transfer_limits(2, slice_bytes.saturating_mul(4))
        .expect("configure async limits");
    manager
        .configure_async_expert_transfer_group_limit(1)
        .expect("configure group limit");
    manager
        .open_on_session(&mut session)
        .expect("open R12.3 model GPU expert streaming");
    let baseline_accounting = manager
        .async_transfer_snapshot()
        .expect("baseline async snapshot")
        .provider_accounting;

    let expected_experts = [0u32, 1, 2, 3];
    let group = manager
        .begin_async_expert_transfer_group(ramforge_runtime::CudaAsyncExpertTransferGroupSpec {
            tensor_name: &tensor.name,
            layer,
            n_expert: tensor.n_expert,
            dtype,
            shape,
            expected_experts: &expected_experts,
        })
        .expect("create async publication group");
    let group_id = group.group_id;
    assert_eq!(group_id, 1);
    assert_eq!(
        group.state,
        ramforge_runtime::CudaAsyncExpertTransferGroupState::Pending
    );
    assert_eq!(group.members.len(), 4);
    assert_eq!(group.submitted_jobs, 0);
    assert_eq!(group.registered_unpublished_jobs, 0);
    assert_eq!(group.byte_size, slice_bytes);
    assert!(group.members.iter().all(|member| member.state
        == ramforge_runtime::CudaAsyncExpertTransferGroupMemberState::NotSubmitted));

    let group_limit = manager.begin_async_expert_transfer_group(
        ramforge_runtime::CudaAsyncExpertTransferGroupSpec {
            tensor_name: &other_tensor.name,
            layer: other_layer,
            n_expert: other_tensor.n_expert,
            dtype: other_dtype,
            shape: other_shape,
            expected_experts: &[0, 1],
        },
    );
    assert!(matches!(group_limit, Err(CudaExternalExpertError::Busy(_))));
    assert_eq!(
        manager
            .async_expert_transfer_group_report(group_id)
            .expect("group report after cap reject")
            .submitted_jobs,
        0
    );

    // Admit two members, then prove the bounded pending limit rejects the third
    // before any budget/provider mutation while leaving the group retryable.
    let submit0 = manager
        .begin_async_register_expert_slice_in_group(
            group_id,
            CudaExternalExpertSlice {
                tensor_name: &tensor.name,
                layer,
                expert: 0,
                n_expert: tensor.n_expert,
                dtype,
                shape,
                bytes: &slices[0],
            },
        )
        .expect("submit group member 0");
    let submit1 = manager
        .begin_async_register_expert_slice_in_group(
            group_id,
            CudaExternalExpertSlice {
                tensor_name: &tensor.name,
                layer,
                expert: 1,
                n_expert: tensor.n_expert,
                dtype,
                shape,
                bytes: &slices[1],
            },
        )
        .expect("submit group member 1");
    assert_eq!(submit0.pending_jobs, 1);
    assert_eq!(submit1.pending_jobs, 2);
    assert_ne!(submit0.report.resource_id, submit1.report.resource_id);
    let after_two = manager
        .async_expert_transfer_group_report(group_id)
        .expect("group after two submits");
    assert_eq!(after_two.submitted_jobs, 2);
    assert_eq!(after_two.pending_jobs, 2);
    assert_eq!(after_two.registered_unpublished_jobs, 0);
    assert_eq!(
        after_two.state,
        ramforge_runtime::CudaAsyncExpertTransferGroupState::Pending
    );
    let lifecycle_pending = manager
        .async_expert_transfer_lifecycle(submit0.policy_job_id)
        .expect("pending lifecycle");
    assert_eq!(
        lifecycle_pending.stage,
        ramforge_runtime::CudaAsyncExpertTransferLifecycleStage::PendingProvider
    );
    assert!(!lifecycle_pending.publication_visible);
    assert!(!lifecycle_pending.cancellation_supported);
    assert_eq!(
        lifecycle_pending.cancellation_disposition,
        ramforge_runtime::CudaAsyncExpertTransferCancellationDisposition::UnsupportedPendingProviderWork
    );
    let budget_before_reject = budget.snapshot().expect("budget before reject");
    let pending_limit = manager.begin_async_register_expert_slice_in_group(
        group_id,
        CudaExternalExpertSlice {
            tensor_name: &tensor.name,
            layer,
            expert: 2,
            n_expert: tensor.n_expert,
            dtype,
            shape,
            bytes: &slices[2],
        },
    );
    assert!(matches!(
        pending_limit,
        Err(CudaExternalExpertError::Busy(_))
    ));
    let after_reject = manager
        .async_expert_transfer_group_report(group_id)
        .expect("group after pending-limit reject");
    assert_eq!(after_reject.submitted_jobs, 2);
    assert_eq!(
        after_reject.members[2].state,
        ramforge_runtime::CudaAsyncExpertTransferGroupMemberState::NotSubmitted
    );
    assert_eq!(
        budget.snapshot().expect("budget after reject").used_bytes,
        budget_before_reject.used_bytes
    );
    let duplicate_submit = manager.begin_async_register_expert_slice_in_group(
        group_id,
        CudaExternalExpertSlice {
            tensor_name: &tensor.name,
            layer,
            expert: 0,
            n_expert: tensor.n_expert,
            dtype,
            shape,
            bytes: &slices[0],
        },
    );
    assert!(matches!(
        duplicate_submit,
        Err(CudaExternalExpertError::Duplicate(_))
    ));
    let premature = manager.publish_async_expert_group(&mut session, group_id, None);
    assert!(matches!(
        premature,
        Err(CudaExternalExpertError::InvalidState(_))
    ));

    let drain_first = manager
        .wait_async_expert_transfers(&mut session, Duration::from_secs(10))
        .expect("wait first two group jobs");
    assert_eq!(drain_first.pending_jobs, 0);
    assert_eq!(drain_first.completed_now, 2);
    assert_eq!(drain_first.failed_now, 0);
    assert!(!drain_first.timed_out);
    assert!(!drain_first.failed_closed);
    assert_eq!(drain_first.staging_bytes_outstanding, 0);
    assert_eq!(drain_first.device_budget_used_bytes, slice_bytes * 2);
    let partial_group = manager
        .async_expert_transfer_group_report(group_id)
        .expect("partial group report");
    assert_eq!(
        partial_group.state,
        ramforge_runtime::CudaAsyncExpertTransferGroupState::Pending
    );
    assert_eq!(partial_group.submitted_jobs, 2);
    assert_eq!(partial_group.pending_jobs, 0);
    assert_eq!(partial_group.registered_unpublished_jobs, 2);
    assert_eq!(partial_group.failed_jobs, 0);
    assert_eq!(
        partial_group.members[0].state,
        ramforge_runtime::CudaAsyncExpertTransferGroupMemberState::RegisteredUnpublished
    );
    assert_eq!(
        partial_group.members[1].state,
        ramforge_runtime::CudaAsyncExpertTransferGroupMemberState::RegisteredUnpublished
    );
    assert_eq!(
        partial_group.members[2].state,
        ramforge_runtime::CudaAsyncExpertTransferGroupMemberState::NotSubmitted
    );
    let lifecycle_unpublished = manager
        .async_expert_transfer_lifecycle(submit0.policy_job_id)
        .expect("unpublished lifecycle");
    assert_eq!(
        lifecycle_unpublished.stage,
        ramforge_runtime::CudaAsyncExpertTransferLifecycleStage::RegisteredUnpublished
    );
    assert!(!lifecycle_unpublished.publication_visible);
    assert_eq!(
        lifecycle_unpublished.cancellation_disposition,
        ramforge_runtime::CudaAsyncExpertTransferCancellationDisposition::DiscardUnpublishedOnly
    );
    // Registered group members are not visible/publishable through the generic
    // binding API, and cleanup refuses while the group is unresolved.
    let generic_bind = manager.bind_expert_group(&mut session, &tensor.name, &[0], None);
    assert!(matches!(
        generic_bind,
        Err(CudaExternalExpertError::InvalidState(_))
    ));
    assert_eq!(
        manager
            .snapshot(Some(&session))
            .expect("snapshot partial")
            .stats
            .resources_bound,
        0
    );
    let blocked_cleanup = manager
        .cleanup(&mut session)
        .expect("cleanup barrier report");
    assert!(!blocked_cleanup.complete);
    assert!(blocked_cleanup
        .errors
        .iter()
        .any(|error| error.contains("async expert transfer group")));
    assert_eq!(blocked_cleanup.resources_remaining, 2);
    assert_eq!(blocked_cleanup.budget_after.used_bytes, slice_bytes * 2);
    assert!(matches!(
        manager.publish_async_expert_group(&mut session, group_id, None),
        Err(CudaExternalExpertError::InvalidState(_))
    ));

    // Submit remaining members after capacity becomes available again.
    let _submit2 = manager
        .begin_async_register_expert_slice_in_group(
            group_id,
            CudaExternalExpertSlice {
                tensor_name: &tensor.name,
                layer,
                expert: 2,
                n_expert: tensor.n_expert,
                dtype,
                shape,
                bytes: &slices[2],
            },
        )
        .expect("submit group member 2");
    let _submit3 = manager
        .begin_async_register_expert_slice_in_group(
            group_id,
            CudaExternalExpertSlice {
                tensor_name: &tensor.name,
                layer,
                expert: 3,
                n_expert: tensor.n_expert,
                dtype,
                shape,
                bytes: &slices[3],
            },
        )
        .expect("submit group member 3");
    let drain_second = manager
        .wait_async_expert_transfers(&mut session, Duration::from_secs(10))
        .expect("wait remaining group jobs");
    assert_eq!(drain_second.pending_jobs, 0);
    assert_eq!(drain_second.completed_now, 2);
    assert_eq!(drain_second.failed_now, 0);
    assert!(!drain_second.failed_closed);
    assert_eq!(drain_second.staging_bytes_outstanding, 0);
    assert_eq!(drain_second.device_budget_used_bytes, slice_bytes * 4);
    let ready_group = manager
        .async_expert_transfer_group_report(group_id)
        .expect("ready group report");
    assert_eq!(
        ready_group.state,
        ramforge_runtime::CudaAsyncExpertTransferGroupState::ReadyForPublication
    );
    assert_eq!(ready_group.submitted_jobs, 4);
    assert_eq!(ready_group.registered_unpublished_jobs, 4);
    assert_eq!(ready_group.pending_jobs, 0);
    assert_eq!(ready_group.failed_jobs, 0);

    let publication = manager
        .publish_async_expert_group(&mut session, group_id, None)
        .expect("publish complete group");
    assert!(!publication.already_published);
    assert_eq!(publication.group_id, group_id);
    assert_eq!(publication.bound_experts, expected_experts);
    assert_eq!(publication.bound_count, 4);
    assert_eq!(publication.copied_bytes, 0);
    let binding_generation = publication.binding_generation;
    let published_group = manager
        .async_expert_transfer_group_report(group_id)
        .expect("published group report");
    assert_eq!(
        published_group.state,
        ramforge_runtime::CudaAsyncExpertTransferGroupState::Published
    );
    assert_eq!(published_group.published_jobs, 4);
    assert_eq!(published_group.binding_generation, Some(binding_generation));
    assert_eq!(
        publication.group.state,
        ramforge_runtime::CudaAsyncExpertTransferGroupState::Published
    );
    let repeat_publish = manager
        .publish_async_expert_group(&mut session, group_id, Some(binding_generation))
        .expect("idempotent group publication");
    assert!(repeat_publish.already_published);
    assert_eq!(repeat_publish.binding_generation, binding_generation);
    assert_eq!(repeat_publish.bound_experts, expected_experts);
    let stale_publish =
        manager.publish_async_expert_group(&mut session, group_id, Some(binding_generation + 99));
    assert!(matches!(
        stale_publish,
        Err(CudaExternalExpertError::StaleGeneration(_))
    ));
    let lifecycle_published = manager
        .async_expert_transfer_lifecycle(submit0.policy_job_id)
        .expect("published lifecycle");
    assert_eq!(
        lifecycle_published.stage,
        ramforge_runtime::CudaAsyncExpertTransferLifecycleStage::PublishedBound
    );
    assert!(lifecycle_published.publication_visible);
    assert_eq!(
        lifecycle_published.cancellation_disposition,
        ramforge_runtime::CudaAsyncExpertTransferCancellationDisposition::UnbindThenRelease
    );
    let groups_after_publish = manager
        .async_expert_transfer_groups_snapshot()
        .expect("groups snapshot after publish");
    assert_eq!(groups_after_publish.active.len(), 0);
    assert_eq!(groups_after_publish.history.len(), 1);
    assert_eq!(groups_after_publish.stats.published_groups, 1);
    assert_eq!(groups_after_publish.stats.active_groups, 0);
    assert_eq!(groups_after_publish.stats.group_admission_rejections, 1);

    let streamed_logits = decode(&mut session);
    let parity_diff = max_abs_diff(&streamed_logits, &normal_logits);
    assert!(
        parity_diff <= LOGIT_PARITY_GPU_TOLERANCE,
        "published async group logits differ from normal GPU baseline: {parity_diff}"
    );
    assert_eq!(argmax(&streamed_logits), normal_argmax);
    session.synchronize();

    // A second single-expert group demonstrates explicit discard (no automatic
    // publication) and the cleanup barrier before discard.
    let discard_group = manager
        .begin_async_expert_transfer_group(ramforge_runtime::CudaAsyncExpertTransferGroupSpec {
            tensor_name: &other_tensor.name,
            layer: other_layer,
            n_expert: other_tensor.n_expert,
            dtype: other_dtype,
            shape: other_shape,
            expected_experts: &[0],
        })
        .expect("create discard group");
    let discard_group_id = discard_group.group_id;
    let discard_submission = manager
        .begin_async_register_expert_slice_in_group(
            discard_group_id,
            CudaExternalExpertSlice {
                tensor_name: &other_tensor.name,
                layer: other_layer,
                expert: 0,
                n_expert: other_tensor.n_expert,
                dtype: other_dtype,
                shape: other_shape,
                bytes: &other_slice,
            },
        )
        .expect("submit discard group member");
    let discard_job_id = discard_submission.policy_job_id;
    let drain_discard = manager
        .wait_async_expert_transfers(&mut session, Duration::from_secs(10))
        .expect("wait discard group job");
    assert_eq!(drain_discard.pending_jobs, 0);
    assert_eq!(drain_discard.completed_now, 1);
    assert_eq!(drain_discard.failed_now, 0);
    assert_eq!(
        manager
            .async_expert_transfer_group_report(discard_group_id)
            .expect("discard group ready report")
            .state,
        ramforge_runtime::CudaAsyncExpertTransferGroupState::ReadyForPublication
    );
    let cleanup_before_discard = manager
        .cleanup(&mut session)
        .expect("cleanup refused for unpublished ready group");
    assert!(!cleanup_before_discard.complete);
    assert!(cleanup_before_discard
        .errors
        .iter()
        .any(|error| error.contains("async expert transfer group")));
    // Cleanup safely releases the previously published/bound group, but must
    // leave the active unpublished group's resource untouched pending decision.
    assert_eq!(cleanup_before_discard.resources_remaining, 1);
    assert_eq!(cleanup_before_discard.bound_tensors_remaining, 0);
    assert_eq!(cleanup_before_discard.budget_after.used_bytes, slice_bytes);
    let discarded = manager
        .discard_async_expert_group(&mut session, discard_group_id)
        .expect("discard ready group");
    assert_eq!(
        discarded.state,
        ramforge_runtime::CudaAsyncExpertTransferGroupState::Discarded
    );
    assert_eq!(discarded.discarded_jobs, 1);
    assert_eq!(discarded.published_jobs, 0);
    let repeat_discard = manager
        .discard_async_expert_group(&mut session, discard_group_id)
        .expect("idempotent discard");
    assert_eq!(repeat_discard.state, discarded.state);
    let lifecycle_discarded = manager
        .async_expert_transfer_lifecycle(discard_job_id)
        .expect("discarded lifecycle");
    assert_eq!(
        lifecycle_discarded.stage,
        ramforge_runtime::CudaAsyncExpertTransferLifecycleStage::ReleasedOrDiscarded
    );
    assert!(!lifecycle_discarded.publication_visible);
    assert_eq!(
        lifecycle_discarded.cancellation_disposition,
        ramforge_runtime::CudaAsyncExpertTransferCancellationDisposition::NoActionAlreadyReleased
    );
    assert!(matches!(
        manager.publish_async_expert_group(&mut session, discard_group_id, None),
        Err(CudaExternalExpertError::InvalidState(_))
    ));
    let pending_drain = manager
        .wait_pending_releases(Duration::from_secs(5))
        .expect("drain discarded release");
    assert_eq!(pending_drain.pending, 0);
    assert_eq!(
        budget.snapshot().expect("budget after discard").used_bytes,
        0
    );

    let cleanup = manager
        .cleanup(&mut session)
        .expect("cleanup after group publication/discard");
    assert!(cleanup.complete, "cleanup incomplete: {:?}", cleanup.errors);
    assert_eq!(cleanup.resources_remaining, 0);
    assert_eq!(cleanup.bound_tensors_remaining, 0);
    assert_eq!(cleanup.pending_releases_remaining, 0);
    assert_eq!(cleanup.budget_after.used_bytes, 0);
    assert_eq!(cleanup.budget_after.reservation_count, 0);
    assert!(
        budget
            .verify_accounting()
            .expect("final budget accounting")
            .ok
    );
    let final_groups = manager
        .async_expert_transfer_groups_snapshot()
        .expect("final groups snapshot");
    assert_eq!(final_groups.active.len(), 0);
    assert_eq!(final_groups.history.len(), 2);
    assert_eq!(final_groups.stats.published_groups, 1);
    assert_eq!(final_groups.stats.discarded_groups, 1);
    assert_eq!(final_groups.stats.failed_groups, 0);
    let final_provider_accounting = manager
        .async_transfer_snapshot()
        .expect("final async snapshot")
        .provider_accounting;
    assert_eq!(
        final_provider_accounting.submitted_operations - baseline_accounting.submitted_operations,
        5
    );
    assert_eq!(
        final_provider_accounting.submitted_bytes - baseline_accounting.submitted_bytes,
        slice_bytes * 5
    );
    assert_eq!(
        final_provider_accounting.completed_operations - baseline_accounting.completed_operations,
        5
    );
    assert_eq!(
        final_provider_accounting.completed_bytes - baseline_accounting.completed_bytes,
        slice_bytes * 5
    );
    assert_eq!(
        final_provider_accounting.failed_operations,
        baseline_accounting.failed_operations
    );
    let final_snapshot = manager
        .snapshot(Some(&session))
        .expect("final native snapshot");
    assert!(final_snapshot.resources.is_empty());
    assert_eq!(final_snapshot.budget.used_bytes, 0);
    assert_eq!(
        final_snapshot.native_state.expect("native").live_resources,
        0
    );
    drop(session);
    drop(runtime);

    eprintln!(
        "{}",
        serde_json::to_string(&serde_json::json!({
            "schema": "ramforge.fc_async_03.rtx3050.group_lifecycle.v1",
            "model_architecture": gpu_model.metadata().description,
            "tensor": tensor.name,
            "group_id": group_id,
            "expected_experts": expected_experts,
            "members": 4,
            "slice_bytes": slice_bytes,
            "binding_generation": binding_generation,
            "parity_gpu_max_logit_diff": parity_diff,
            "token_argmax": normal_argmax,
            "published_groups": final_groups.stats.published_groups,
            "discarded_groups": final_groups.stats.discarded_groups,
            "failed_groups": final_groups.stats.failed_groups,
            "cleanup_complete": cleanup.complete,
            "elapsed_ms": started.elapsed().as_millis() as u64,
            "notes": [
                "FC-ASYNC-03 bounded multi-transfer publication group on RTX 3050 tiny-qwen2moe F32 fixture",
                "four provider jobs coexist; pending limit retryable; completion -> registration -> explicit group publication separated",
                "partial/unpublished group rejected by generic binding and cleanup barrier; explicit discard releases unpublished resources",
                "not overlap/prefetch/scheduler/performance work; manual validation NOT TESTED"
            ]
        }))
        .expect("serialize group evidence")
    );
}

#[test]
#[ignore = "requires FORGE_TINY_QWEN2MOE=<tiny-qwen2moe GGUF>, CUDA R12.3 native build and RTX 3050"]
fn cuda_async_expert_group_post_submit_registration_failure_retains_and_blocks_publication_in_child(
) {
    if std::env::var_os("FORGE_ASYNC_RAMFORGE_REG_FAILURE_CHILD").is_none() {
        let exe = std::env::current_exe().expect("test exe");
        let status = std::process::Command::new(exe)
            .args([
                "--exact",
                "cuda_async_expert_group_post_submit_registration_failure_retains_and_blocks_publication_in_child",
                "--ignored",
                "--nocapture",
                "--test-threads=1",
            ])
            .env("FORGE_ASYNC_RAMFORGE_REG_FAILURE_CHILD", "1")
            .status()
            .expect("spawn failure-injection child");
        assert!(
            status.success(),
            "child post-submit registration failure test failed: {status}"
        );
        return;
    }
    let Some(path) = std::env::var_os("FORGE_TINY_QWEN2MOE").map(PathBuf::from) else {
        panic!("child requires FORGE_TINY_QWEN2MOE");
    };
    if !path.is_file() {
        panic!("child fixture missing");
    }
    forge_core::model::set_log_quiet(true);
    let started = Instant::now();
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
    let slice_bytes = slice_bytes_usize as u64;
    let mut slice0 = vec![0u8; slice_bytes_usize];
    let mut slice1 = vec![0u8; slice_bytes_usize];
    gpu_model
        .read_tensor_bytes(&tensor.name, 0, &mut slice0)
        .expect("read expert 0 slice");
    gpu_model
        .read_tensor_bytes(&tensor.name, slice_bytes, &mut slice1)
        .expect("read expert 1 slice");

    let observed = runtime.device_memory().expect("device memory snapshot");
    let budget = Arc::new(
        DeviceMemoryBudget::new(
            format!(
                "cuda:{} {}",
                runtime.device().ordinal,
                runtime.device().name
            ),
            observed.free_bytes.min(slice_bytes.saturating_mul(4)),
            0,
        )
        .expect("device budget"),
    );
    let mut manager = CudaExternalExpertManager::from_r12_runtime(&runtime, Arc::clone(&budget));
    manager
        .configure_async_expert_transfer_limits(4, slice_bytes.saturating_mul(4))
        .expect("configure async limits");
    manager
        .open_on_session(&mut session)
        .expect("open R12.3 model GPU expert streaming");

    let group = manager
        .begin_async_expert_transfer_group(ramforge_runtime::CudaAsyncExpertTransferGroupSpec {
            tensor_name: &tensor.name,
            layer,
            n_expert: tensor.n_expert,
            dtype,
            shape,
            expected_experts: &[0, 1],
        })
        .expect("create failure-test group");
    let group_id = group.group_id;
    let submit0 = manager
        .begin_async_register_expert_slice_in_group(
            group_id,
            CudaExternalExpertSlice {
                tensor_name: &tensor.name,
                layer,
                expert: 0,
                n_expert: tensor.n_expert,
                dtype,
                shape,
                bytes: &slice0,
            },
        )
        .expect("submit job 0");
    let submit1 = manager
        .begin_async_register_expert_slice_in_group(
            group_id,
            CudaExternalExpertSlice {
                tensor_name: &tensor.name,
                layer,
                expert: 1,
                n_expert: tensor.n_expert,
                dtype,
                shape,
                bytes: &slice1,
            },
        )
        .expect("submit job 1");
    assert_eq!(submit0.policy_job_id, 1);
    assert_eq!(submit1.policy_job_id, 2);
    assert_eq!(submit0.report.resource_id, 1);
    assert_eq!(submit1.report.resource_id, 2);

    // Real RAMforge-side post-submit failure injection: occupy native resource
    // id 2 with an independent registered external device buffer after both
    // provider jobs were accepted. Job 0 registers resource 1; job 1's native
    // registration fails duplicate id after provider completion.
    let dummy_owner = runtime
        .runtime()
        .allocate_device(runtime.device_id(), slice_bytes)
        .expect("dummy device buffer for id conflict");
    let dummy_view = dummy_owner
        .device_view(0, slice_bytes, forge_core::GpuMemoryAccess::ReadOnly)
        .expect("dummy readonly view");
    let dummy_descriptor = forge_core::GpuExpertBufferDescriptor::new(
        2,
        1,
        &tensor.name,
        layer,
        1,
        tensor.n_expert,
        dtype,
        shape,
    );
    let dummy_observation = session
        .gpu_expert_register_buffer(dummy_view, dummy_descriptor)
        .expect("register conflicting dummy native resource id 2");
    assert!(dummy_observation.direct_pointer_binding_verified);
    std::mem::forget(dummy_owner);

    let drain = manager
        .wait_async_expert_transfers(&mut session, Duration::from_secs(10))
        .expect("drain jobs with injected registration failure");
    assert_eq!(drain.pending_jobs, 0);
    assert_eq!(drain.completed_now, 1);
    assert_eq!(drain.failed_now, 1);
    assert!(!drain.timed_out);
    assert!(drain.failed_closed);
    assert_eq!(drain.staging_bytes_outstanding, 0);
    assert_eq!(drain.device_budget_used_bytes, slice_bytes * 2);
    assert_eq!(drain.history_entries, 2);
    assert!(drain.last_error.is_some());

    let failed_group = manager
        .async_expert_transfer_group_report(group_id)
        .expect("failed group report");
    assert_eq!(
        failed_group.state,
        ramforge_runtime::CudaAsyncExpertTransferGroupState::FailedRetained
    );
    assert_eq!(failed_group.submitted_jobs, 2);
    assert_eq!(failed_group.pending_jobs, 0);
    assert_eq!(failed_group.registered_unpublished_jobs, 1);
    assert_eq!(failed_group.failed_jobs, 1);
    assert_eq!(
        failed_group.members[0].state,
        ramforge_runtime::CudaAsyncExpertTransferGroupMemberState::RegisteredUnpublished
    );
    assert_eq!(
        failed_group.members[1].state,
        ramforge_runtime::CudaAsyncExpertTransferGroupMemberState::FailedRetained
    );
    assert!(failed_group.failure.is_some());
    let job0_lifecycle = manager
        .async_expert_transfer_lifecycle(1)
        .expect("job 0 lifecycle");
    assert_eq!(
        job0_lifecycle.stage,
        ramforge_runtime::CudaAsyncExpertTransferLifecycleStage::RegisteredUnpublished
    );
    assert!(!job0_lifecycle.publication_visible);
    let job1_lifecycle = manager
        .async_expert_transfer_lifecycle(2)
        .expect("job 1 lifecycle");
    assert_eq!(
        job1_lifecycle.stage,
        ramforge_runtime::CudaAsyncExpertTransferLifecycleStage::FailedRetained
    );
    assert!(!job1_lifecycle.publication_visible);
    assert_eq!(
        job1_lifecycle.cancellation_disposition,
        ramforge_runtime::CudaAsyncExpertTransferCancellationDisposition::RestartRequired
    );
    let groups_failure = manager
        .async_expert_transfer_groups_snapshot()
        .expect("groups snapshot failure");
    assert_eq!(groups_failure.stats.failed_groups, 1);
    assert_eq!(groups_failure.stats.published_groups, 0);
    assert_eq!(groups_failure.active.len(), 1);
    let failed_closed_snapshot = manager
        .async_transfer_snapshot()
        .expect("async snapshot failure");
    assert!(failed_closed_snapshot.failed_closed_reason.is_some());
    assert_eq!(failed_closed_snapshot.stats.completed_jobs, 1);
    assert_eq!(failed_closed_snapshot.stats.failed_jobs, 1);
    assert_eq!(failed_closed_snapshot.stats.retained_failed_jobs, 1);
    assert_eq!(
        failed_closed_snapshot
            .stats
            .completed_resource_registrations,
        1
    );

    // Failure closes admission/publication/synchronous registration; the
    // successful member stays unpublished and cannot be bound generically.
    let publish_failed = manager.publish_async_expert_group(&mut session, group_id, None);
    assert!(matches!(
        publish_failed,
        Err(CudaExternalExpertError::InvalidState(_))
    ));
    let bind_failed = manager.bind_expert_group(&mut session, &tensor.name, &[0], None);
    assert!(matches!(
        bind_failed,
        Err(CudaExternalExpertError::InvalidState(_))
    ));
    let sync_reg_failed = manager.register_expert_slice(
        &mut session,
        CudaExternalExpertSlice {
            tensor_name: &tensor.name,
            layer,
            expert: 2,
            n_expert: tensor.n_expert,
            dtype,
            shape,
            bytes: &slice0,
        },
    );
    assert!(matches!(
        sync_reg_failed,
        Err(CudaExternalExpertError::InvalidState(_))
    ));
    let async_reg_failed = manager.begin_async_register_expert_slice(CudaExternalExpertSlice {
        tensor_name: &tensor.name,
        layer,
        expert: 2,
        n_expert: tensor.n_expert,
        dtype,
        shape,
        bytes: &slice0,
    });
    assert!(matches!(
        async_reg_failed,
        Err(CudaExternalExpertError::InvalidState(_))
    ));
    let group_reg_failed = manager.begin_async_expert_transfer_group(
        ramforge_runtime::CudaAsyncExpertTransferGroupSpec {
            tensor_name: &tensor.name,
            layer,
            n_expert: tensor.n_expert,
            dtype,
            shape,
            expected_experts: &[2],
        },
    );
    assert!(matches!(
        group_reg_failed,
        Err(CudaExternalExpertError::InvalidState(_))
    ));

    // Discard releases only the safe unpublished member; the failed-retained
    // member's reservation/ownership remains charged and fail-closed.
    let discarded = manager
        .discard_async_expert_group(&mut session, group_id)
        .expect("discard safe partial group members");
    assert_eq!(
        discarded.state,
        ramforge_runtime::CudaAsyncExpertTransferGroupState::FailedRetained
    );
    assert_eq!(discarded.discarded_jobs, 1);
    assert_eq!(discarded.failed_jobs, 1);
    assert_eq!(
        discarded.members[0].state,
        ramforge_runtime::CudaAsyncExpertTransferGroupMemberState::Discarded
    );
    assert_eq!(
        discarded.members[1].state,
        ramforge_runtime::CudaAsyncExpertTransferGroupMemberState::FailedRetained
    );
    let pending_drain = manager
        .wait_pending_releases(Duration::from_secs(5))
        .expect("drain discarded member release");
    assert_eq!(pending_drain.pending, 0);
    assert_eq!(
        budget
            .snapshot()
            .expect("budget after partial discard")
            .used_bytes,
        slice_bytes
    );
    assert!(
        budget
            .verify_accounting()
            .expect("budget accounting after partial discard")
            .ok
    );
    let job0_after_discard = manager
        .async_expert_transfer_lifecycle(1)
        .expect("job 0 after discard");
    assert_eq!(
        job0_after_discard.stage,
        ramforge_runtime::CudaAsyncExpertTransferLifecycleStage::ReleasedOrDiscarded
    );
    assert_eq!(
        job0_after_discard.cancellation_disposition,
        ramforge_runtime::CudaAsyncExpertTransferCancellationDisposition::NoActionAlreadyReleased
    );
    let cleanup = manager
        .cleanup(&mut session)
        .expect("failed-closed cleanup report");
    assert!(!cleanup.complete);
    assert_eq!(cleanup.resources_remaining, 0);
    assert_eq!(cleanup.bound_tensors_remaining, 0);
    assert_eq!(cleanup.budget_after.used_bytes, slice_bytes);
    assert_eq!(cleanup.budget_after.reservation_count, 1);
    assert!(cleanup
        .errors
        .iter()
        .any(|error| error.contains("failed closed")));
    assert!(cleanup
        .errors
        .iter()
        .any(|error| error.contains("async expert transfer group")));
    drop(session);
    drop(runtime);

    eprintln!(
        "{}",
        serde_json::to_string(&serde_json::json!({
            "schema": "ramforge.fc_async_03.rtx3050.post_submit_registration_failure.v1",
            "model_architecture": gpu_model.metadata().description,
            "tensor": tensor.name,
            "group_id": group_id,
            "slice_bytes": slice_bytes,
            "completed_jobs": 1,
            "failed_jobs": 1,
            "registered_unpublished_jobs": 1,
            "failed_retained_jobs": 1,
            "discarded_safe_jobs": 1,
            "budget_after_failure": slice_bytes * 2,
            "budget_after_partial_discard": slice_bytes,
            "cleanup_complete": cleanup.complete,
            "elapsed_ms": started.elapsed().as_millis() as u64,
            "notes": [
                "FC-ASYNC-03 real RAMforge-side post-submit registration failure injection (conflicting native resource id 2)",
                "completed sibling stays unpublished and unbindable; failed member retains owner/budget; admission/publication/registration fail closed",
                "discard releases only safe unpublished member; failed reservation remains charged and cleanup reports incomplete; child exits for OS cleanup",
                "manual validation NOT TESTED"
            ]
        }))
        .expect("serialize failure evidence")
    );
}
