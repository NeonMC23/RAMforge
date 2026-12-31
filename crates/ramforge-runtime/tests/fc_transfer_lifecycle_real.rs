//! RTX 3050 validation for FC-TRANSFER-LIFECYCLE / cancellation / owner-thread
//! retirement / session retirement adoption on real forgeCORE paths.
//!
//! Requires the pinned CUDA build and a physical CUDA GPU. The external-expert
//! cancellation/abandonment test additionally requires the committed tiny
//! Qwen2-MoE F32 fixture via `FORGE_TINY_QWEN2MOE`.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use forge_core::{
    DType, GpuCancellationOutcome, GpuMemoryAccess, GpuOwnerRetirementOutcome,
    GpuOwnerRetirementQueue, GpuPagedKv, GpuPagedKvBlockDescriptor, GpuPagedKvCopyState,
    GpuPagedKvLayout, GpuStreamKind, NativeStreamingReleaseState,
    GPU_CANCELLATION_CONTRACT_VERSION, GPU_OWNER_RETIREMENT_CONTRACT_VERSION,
    GPU_SESSION_RETIREMENT_CONTRACT_VERSION,
};
use ramforge_runtime::cuda_external_experts::CudaCancellationOutcome as MirrorCancellationOutcome;
use ramforge_runtime::{
    CudaAsyncExpertLifecycleDiagnostics, CudaAsyncExpertTransferLifecycleStage,
    CudaAsyncExpertTransferState, CudaAsyncExpertTransferSubmissionResult,
    CudaExternalExpertManager, CudaExternalExpertSlice, DeviceKind, DeviceMemoryBudget,
    DeviceRegistry, DeviceSelection, ExecutionConfig, FlashAttentionMode, ForgeCoreContextOptions,
    ForgeCoreModel, ForgeCoreModelOptions, R12GpuRuntime,
};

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
        .expect("selectable CUDA device")
        .clone();
    let device_id = selected.id.clone();
    let execution = ExecutionConfig {
        device: DeviceSelection::by_id(device_id),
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

#[test]
#[ignore = "requires FORGE_TINY_QWEN2MOE fixture, CUDA native build and RTX 3050"]
fn cuda_async_expert_cancellation_and_abandonment_lifecycle() {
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
    let model = load_gpu_model(&path, &runtime);
    let mut session = model
        .open_context(context_options())
        .expect("streaming GPU context");
    let tensor = model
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
    let dtype = DType::from_ggml(tensor.tensor_type).expect("dtype");
    assert_eq!(dtype, DType::F32);
    let small_shape = [tensor.ne[0] as usize, tensor.ne[1] as usize];
    let small_bytes = tensor.slice_bytes as usize;
    let mut small_slice = vec![0u8; small_bytes];
    model
        .read_tensor_bytes(&tensor.name, 0, &mut small_slice)
        .expect("read routed expert slice");

    let observed = runtime.device_memory().expect("device memory snapshot");
    let budget = Arc::new(
        DeviceMemoryBudget::new(
            format!(
                "cuda:{} {}",
                runtime.device().ordinal,
                runtime.device().name
            ),
            observed.free_bytes.min(256 * 1024 * 1024),
            0,
        )
        .expect("device budget"),
    );
    let mut manager = CudaExternalExpertManager::from_r12_runtime(&runtime, Arc::clone(&budget));
    manager
        .configure_async_expert_transfer_limits(4, 192 * 1024 * 1024)
        .expect("configure async limits");
    manager
        .open_on_session(&mut session)
        .expect("open CUDA expert streaming");
    let baseline_accounting = manager
        .async_transfer_snapshot()
        .expect("initial snapshot")
        .provider_accounting;

    // 1. Pre-submission cancellation rejects without a provider job or any
    // lingering staging/device/budget charge.
    let token = forge_core::GpuCancellationRequest::new();
    assert_eq!(
        token.request_cancel(),
        GpuCancellationOutcome::CancelledBeforeSubmission
    );
    let cancelled = manager
        .begin_async_register_expert_slice_cancellable(
            CudaExternalExpertSlice {
                tensor_name: &tensor.name,
                layer,
                expert: 0,
                n_expert: tensor.n_expert,
                dtype,
                shape: small_shape,
                bytes: &small_slice,
            },
            &token,
        )
        .expect("pre-submission cancellation result");
    match cancelled {
        CudaAsyncExpertTransferSubmissionResult::Cancelled {
            cancellation_contract_version,
            cancellation_outcome,
            provider_submission_committed,
            resources_released,
            pending_jobs,
            staging_bytes_outstanding,
            device_budget_used_bytes,
            ..
        } => {
            assert_eq!(
                cancellation_contract_version,
                GPU_CANCELLATION_CONTRACT_VERSION
            );
            assert!(matches!(
                cancellation_outcome,
                MirrorCancellationOutcome::CancelledResourcesReleased
                    | MirrorCancellationOutcome::CancelledBeforeSubmission
            ));
            assert!(!provider_submission_committed);
            assert!(resources_released);
            assert_eq!(pending_jobs, 0);
            assert_eq!(staging_bytes_outstanding, 0);
            assert_eq!(device_budget_used_bytes, 0);
        }
        other => panic!("expected pre-submission cancellation, got {other:?}"),
    }
    let after_cancel = manager.async_transfer_snapshot().expect("snapshot");
    assert!(after_cancel.pending.is_empty());
    assert_eq!(after_cancel.stats.cancelled_before_submission, 1);
    assert_eq!(after_cancel.stats.submitted_jobs, 0);
    assert_eq!(after_cancel.device_budget.used_bytes, 0);
    assert_eq!(after_cancel.device_budget.reservation_count, 0);
    assert_eq!(
        after_cancel.provider_accounting.submitted_operations,
        baseline_accounting.submitted_operations
    );
    let diagnostics = after_cancel
        .lifecycle
        .clone()
        .expect("lifecycle diagnostics");
    assert_eq!(diagnostics.cancelled_before_submission, 1);
    assert_eq!(diagnostics.running_jobs, 0);
    assert!(!diagnostics.session_shutdown_blocked);
    assert!(!diagnostics.process_restart_required);

    // 2. Pending cancellation request reports an honest provider outcome and
    // signals non-interruptible pending work without fabricating cancellation.
    let submission = manager
        .begin_async_register_expert_slice(CudaExternalExpertSlice {
            tensor_name: &tensor.name,
            layer,
            expert: 0,
            n_expert: tensor.n_expert,
            dtype,
            shape: small_shape,
            bytes: &small_slice,
        })
        .expect("submit small async upload");
    let job_id = submission.policy_job_id;
    let cancellation = manager
        .request_async_expert_transfer_cancellation(job_id)
        .expect("cancellation report");
    assert_eq!(
        cancellation.cancellation_contract_version,
        GPU_CANCELLATION_CONTRACT_VERSION
    );
    assert!(!cancellation.in_flight_cancellation_supported);
    assert!(cancellation.provider_submission_committed);
    assert!(cancellation.state_unchanged);
    let outcome = cancellation.cancellation_outcome.expect("outcome");
    assert!(matches!(
        outcome,
        MirrorCancellationOutcome::CancellationRequestedNotInterruptible
            | MirrorCancellationOutcome::CompletedBeforeCancellation
    ));
    if outcome == MirrorCancellationOutcome::CancellationRequestedNotInterruptible {
        assert_eq!(cancellation.state, CudaAsyncExpertTransferState::Pending);
        let snapshot = manager.async_transfer_snapshot().expect("pending snapshot");
        assert_eq!(snapshot.stats.cancellation_requests, 1);
        assert_eq!(snapshot.stats.cancellation_unsupported, 1);
        assert_eq!(snapshot.stats.cancellation_requested_not_interruptible, 1);
        assert!(snapshot.pending[0].cancellation_requested);
        assert_eq!(
            snapshot.pending[0].last_cancellation_outcome,
            Some(MirrorCancellationOutcome::CancellationRequestedNotInterruptible)
        );
    }
    let drained = manager
        .wait_async_expert_transfers(&mut session, Duration::from_secs(5))
        .expect("wait small upload");
    assert_eq!(drained.pending_jobs, 0);
    assert_eq!(drained.abandoned_pending_jobs, 0);
    let completed_snapshot = manager.async_transfer_snapshot().expect("snapshot");
    assert_eq!(completed_snapshot.stats.completed_jobs, 1);
    assert_eq!(completed_snapshot.stats.failed_jobs, 0);
    let first_cleanup = manager.cleanup(&mut session).expect("cleanup small upload");
    assert!(first_cleanup.complete, "{:?}", first_cleanup.errors);
    assert_eq!(first_cleanup.budget_after.used_bytes, 0);

    // 3. Abandon a pending 64 MiB H2D provider job. No resource, staging or
    // budget may be released before the provider terminal record is drained.
    let large_shape = [4096usize, 4096usize];
    let large_bytes = 64 * 1024 * 1024usize;
    assert_eq!(large_shape[0] * large_shape[1] * 4, large_bytes);
    let large_slice = vec![0x5au8; large_bytes];
    let large_submission = manager
        .begin_async_register_expert_slice(CudaExternalExpertSlice {
            tensor_name: &tensor.name,
            layer,
            expert: 0,
            n_expert: tensor.n_expert,
            dtype,
            shape: large_shape,
            bytes: &large_slice,
        })
        .expect("submit 64 MiB async upload");
    let large_job_id = large_submission.policy_job_id;
    let abandon_report = manager
        .abandon_async_expert_transfer(large_job_id)
        .expect("abandon pending upload");
    if abandon_report.cancellation_outcome == MirrorCancellationOutcome::CompletedBeforeCancellation
    {
        // Honest completion race: the provider job was already terminal before
        // abandonment; the manager released staging/owner/budget safely.
        assert!(abandon_report.terminal_released);
        assert_eq!(abandon_report.abandoned_pending_jobs, 0);
        assert_eq!(abandon_report.staging_bytes_outstanding, 0);
        assert_eq!(abandon_report.device_budget_used_bytes, 0);
    } else {
        assert_eq!(
            abandon_report.cancellation_outcome,
            MirrorCancellationOutcome::AbandonedPendingCompletion
        );
        assert_eq!(abandon_report.abandoned_pending_jobs, 1);
        assert_eq!(
            abandon_report.abandoned_bytes_outstanding,
            large_bytes as u64
        );
        assert_eq!(abandon_report.staging_bytes_outstanding, large_bytes as u64);
        assert_eq!(abandon_report.device_budget_used_bytes, large_bytes as u64);
        assert!(!abandon_report.terminal_released);
        assert!(!abandon_report.failed_retained);
        let pending_snapshot = manager
            .async_transfer_snapshot()
            .expect("abandoned snapshot");
        assert_eq!(pending_snapshot.abandoned.len(), 1);
        assert!(pending_snapshot.abandoned[0].abandoned);
        assert_eq!(pending_snapshot.stats.abandoned_jobs, 1);
        assert_eq!(
            pending_snapshot.stats.abandoned_bytes_outstanding,
            large_bytes as u64
        );
        let lifecycle = pending_snapshot.lifecycle.expect("lifecycle");
        assert_eq!(lifecycle.abandoned_retained_jobs, 1);
        assert!(lifecycle.session_shutdown_blocked);
        assert!(!lifecycle.process_restart_required);
        let job_lifecycle = manager
            .async_expert_transfer_lifecycle(large_job_id)
            .expect("abandoned job lifecycle");
        assert_eq!(
            job_lifecycle.stage,
            CudaAsyncExpertTransferLifecycleStage::AbandonedPendingCompletion
        );
        assert!(job_lifecycle.abandoned);
        assert!(job_lifecycle.session_shutdown_blocked);
        let blocked_cleanup = manager.cleanup(&mut session).expect("blocked cleanup");
        assert!(!blocked_cleanup.complete);
        assert!(blocked_cleanup
            .errors
            .iter()
            .any(|error| error.contains("abandoned")));
        assert_eq!(blocked_cleanup.budget_after.used_bytes, large_bytes as u64);
        assert_eq!(
            blocked_cleanup.budget_after.reservation_count, 1,
            "abandoned job retains device budget until terminal proof"
        );

        let deadline = Instant::now() + Duration::from_secs(15);
        let mut released_now = 0;
        loop {
            let drain = manager
                .poll_async_expert_transfers(&mut session)
                .expect("poll abandoned upload");
            released_now += drain.abandoned_released_now;
            if drain.abandoned_pending_jobs == 0 {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "abandoned upload did not complete"
            );
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(released_now >= 1);
        let terminal_snapshot = manager
            .async_transfer_snapshot()
            .expect("terminal snapshot");
        assert!(terminal_snapshot.abandoned.is_empty());
        assert_eq!(terminal_snapshot.stats.abandoned_jobs, 0);
        assert_eq!(terminal_snapshot.stats.abandoned_bytes_outstanding, 0);
        assert_eq!(terminal_snapshot.stats.abandoned_completed_and_released, 1);
        assert_eq!(terminal_snapshot.stats.staging_bytes_outstanding, 0);
        assert_eq!(terminal_snapshot.device_budget.used_bytes, 0);
        assert_eq!(terminal_snapshot.device_budget.reservation_count, 0);
        let history = terminal_snapshot
            .history
            .iter()
            .find(|report| report.policy_job_id == large_job_id)
            .expect("abandoned terminal history");
        assert_eq!(history.state, CudaAsyncExpertTransferState::Completed);
        assert!(history.abandoned);
        assert!(history.provider_retentions_released);
        assert!(history.staging_released);
        let terminal_lifecycle = manager
            .async_expert_transfer_lifecycle(large_job_id)
            .expect("terminal lifecycle");
        assert_eq!(
            terminal_lifecycle.stage,
            CudaAsyncExpertTransferLifecycleStage::ReleasedOrDiscarded
        );
        assert!(terminal_lifecycle.fully_released_terminal);
        let diagnostics: CudaAsyncExpertLifecycleDiagnostics = terminal_snapshot
            .lifecycle
            .expect("terminal lifecycle diagnostics");
        assert_eq!(diagnostics.abandoned_retained_jobs, 0);
        assert!(!diagnostics.session_shutdown_blocked);
        assert!(!diagnostics.process_restart_required);
        assert!(diagnostics.fully_released_terminal_jobs >= 2);
    }
    let final_cleanup = manager.cleanup(&mut session).expect("final cleanup");
    assert!(final_cleanup.complete, "{:?}", final_cleanup.errors);
    assert_eq!(final_cleanup.budget_after.used_bytes, 0);
    let final_stats = runtime.runtime().stats().expect("runtime stats");
    assert_eq!(final_stats.current_owned_bytes, 0);
    assert_eq!(final_stats.inflight_operations, 0);
    let final_accounting = manager
        .async_transfer_snapshot()
        .expect("final snapshot")
        .provider_accounting;
    assert_eq!(final_accounting.inflight_operations, 0);
    drop(session);
    drop(model);
    drop(runtime);
}

#[test]
#[ignore = "requires CUDA native build, CUDA runtime libs and a physical GPU"]
fn cuda_paged_session_owner_thread_retirement_busy_retry_and_base_buffer_lifetime() {
    assert_eq!(GPU_OWNER_RETIREMENT_CONTRACT_VERSION, 1);
    assert_eq!(GPU_SESSION_RETIREMENT_CONTRACT_VERSION, 1);
    assert_eq!(GPU_CANCELLATION_CONTRACT_VERSION, 1);
    let runtime = R12GpuRuntime::open(Some("cuda:0")).expect("R12 GPU runtime");
    let device = runtime.device_id();
    // 128 MiB K + 128 MiB V per block: large enough that immediate owner-thread
    // retirement deterministically sees the native D2D copy still pending.
    let layout = GpuPagedKvLayout {
        n_layer: 1,
        n_head: 64,
        n_head_kv: 64,
        head_dim_k: 256,
        head_dim_v: 256,
        block_tokens: 2048,
        dtype_k: DType::F32,
        dtype_v: DType::F32,
    };
    let derived = layout.validate().expect("valid layout");
    let mut paged =
        GpuPagedKv::open(runtime.runtime(), device, layout).expect("open paged session");
    let initial = paged.retirement_observation().expect("initial retirement");
    assert_eq!(
        initial.contract_version,
        GPU_SESSION_RETIREMENT_CONTRACT_VERSION
    );
    assert!(initial.is_clear());

    let stream = runtime
        .runtime()
        .create_stream(device, GpuStreamKind::Transfer)
        .expect("transfer stream");
    let mut owners = Vec::new();
    for (block_id, resource_id) in [(70u64, 3001u64), (71u64, 3002u64)] {
        let owner_k = runtime
            .runtime()
            .allocate_device(device, derived.block_bytes_k)
            .expect("owner k");
        let owner_v = runtime
            .runtime()
            .allocate_device(device, derived.block_bytes_v)
            .expect("owner v");
        let view_k = owner_k
            .device_view(0, derived.block_bytes_k, GpuMemoryAccess::ReadWrite)
            .expect("view k");
        let view_v = owner_v
            .device_view(0, derived.block_bytes_v, GpuMemoryAccess::ReadWrite)
            .expect("view v");
        paged
            .register_block(
                view_k,
                view_v,
                GpuPagedKvBlockDescriptor::new(resource_id, 1, block_id, 1, false),
            )
            .expect("register paged block");
        // Keep base owner buffers alive on the owner thread; their views are
        // owned by the provider paged-KV store until resource release/drain.
        owners.push((owner_k, owner_v));
    }

    let copy = paged
        .copy_block(3001, 1, 3002, 1, &stream)
        .expect("submit large paged D2D copy");
    assert_eq!(copy.state(), GpuPagedKvCopyState::Pending);

    let mut retirement = GpuOwnerRetirementQueue::new();
    assert_eq!(
        retirement
            .retire_paged_kv_copy(copy)
            .expect("retire pending paged copy"),
        GpuOwnerRetirementOutcome::PendingOwnerThreadDrain
    );
    assert_eq!(
        retirement.observation().expect("queue observation").pending,
        1
    );
    let pending_session = paged
        .retirement_observation()
        .expect("session retirement observation");
    assert_eq!(
        pending_session.contract_version,
        GPU_SESSION_RETIREMENT_CONTRACT_VERSION
    );
    assert_eq!(pending_session.pending, 1);
    assert!(!pending_session.is_clear());
    assert!(!paged.safety_observation().can_shutdown);
    assert_eq!(paged.scratch_pool_observation().active_leases, 2);

    // Releasing provider blocks defers; base owner GpuBuffers must stay alive
    // with live views until the owner-thread queue drains the operation.
    let (src_release, src_completion) = paged
        .release_block_with_completion(3001, 1)
        .expect("deferred release source");
    let (dst_release, dst_completion) = paged
        .release_block_with_completion(3002, 1)
        .expect("deferred release destination");
    assert!(src_release.deferred);
    assert!(dst_release.deferred);
    assert_eq!(
        src_completion.query().state,
        NativeStreamingReleaseState::ReleaseRequested
    );
    assert!(!src_completion.is_destroyed());
    assert!(!dst_completion.is_destroyed());
    assert_eq!(owners[0].0.info().expect("owner k").view_count, 1);
    assert_eq!(owners[0].1.info().expect("owner v").view_count, 1);
    assert_eq!(owners[1].0.info().expect("owner k").view_count, 1);
    assert_eq!(owners[1].1.info().expect("owner v").view_count, 1);

    // Repeated drains while pending keep every resource retained; retryable
    // try_shutdown returns Busy without mutating or releasing the session.
    for _ in 0..3 {
        assert_eq!(retirement.drain().expect("pending drain").pending, 1);
        assert!(matches!(
            paged.try_shutdown(),
            Err(forge_core::GpuError::Busy(_))
        ));
        assert_eq!(paged.retirement_observation().expect("obs").pending, 1);
        assert!(!src_completion.is_destroyed());
        assert!(!dst_completion.is_destroyed());
    }
    assert!(matches!(
        retirement.try_shutdown(),
        Err(forge_core::GpuError::Busy(_))
    ));

    // Completing the stream does not retire the queued handle by itself.
    stream.synchronize().expect("synchronize stream");
    assert!(!src_completion.is_destroyed());
    assert!(!dst_completion.is_destroyed());
    assert!(matches!(
        paged.try_shutdown(),
        Err(forge_core::GpuError::Busy(_))
    ));

    let drained = retirement.drain().expect("owner-thread drain");
    assert_eq!(drained.pending, 0);
    assert_eq!(drained.completed_and_released, 1);
    assert!(src_completion.is_destroyed());
    assert!(dst_completion.is_destroyed());
    let clear_session = paged.retirement_observation().expect("clear obs");
    assert_eq!(clear_session.pending, 0);
    assert_eq!(clear_session.completed_and_released, 1);
    assert!(clear_session.is_clear());
    assert!(paged.safety_observation().can_shutdown);
    let shutdown = paged.try_shutdown().expect("retryable shutdown succeeds");
    assert_eq!(shutdown.registry.live_resources, 0);
    assert_eq!(shutdown.registry.destroyed_resources, 2);
    assert_eq!(shutdown.registry.inflight_operations, 0);
    assert!(shutdown.registry.shutdown);
    assert_eq!(
        retirement
            .try_shutdown()
            .expect("queue shutdown")
            .total_retired,
        1
    );

    for (mut k, mut v) in owners {
        assert_eq!(k.info().expect("owner k").view_count, 0);
        assert_eq!(v.info().expect("owner v").view_count, 0);
        k.release()
            .expect("release base K owner after terminal proof");
        v.release()
            .expect("release base V owner after terminal proof");
    }
    let mut stream = stream;
    stream.release().expect("release transfer stream");
    let stats = runtime.runtime().stats().expect("runtime stats");
    assert_eq!(stats.current_owned_bytes, 0);
    assert_eq!(stats.current_registered_bytes, 0);
    assert_eq!(stats.inflight_operations, 0);
    runtime.shutdown().expect("runtime shutdown");
}
