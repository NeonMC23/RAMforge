//! Real RTX 3050 validation for RAMforge M3 integration of forgeCORE R14
//! paged-KV ownership and deferred-release completion APIs.

use std::path::PathBuf;
use std::sync::Arc;

use forge_core::{GpuPagedKvCowDestination, GpuStreamKind};
use ramforge_runtime::{
    cuda_paged_kv_benchmark_plan, cuda_paged_kv_benchmark_plan_with_sequence_max,
    layout_for_model, CudaPagedKvBenchmarkInput, CudaPagedKvConfig, CudaPagedKvError,
    CudaPagedKvEvictionPolicy, CudaPagedKvManager, DeviceMemoryBudget, DeviceRegistry,
    DeviceSelection, ExecutionConfig, FlashAttentionMode, ForgeCoreContextOptions,
    ForgeCoreModel, ForgeCoreModelOptions, GpuAdmissionRejectionCode, GpuPagedKvAdmissionRequest,
    InferenceService, KvCacheType, R12GpuRuntime, ServiceError, SharedMemoryBudget,
};

fn model_path() -> Option<PathBuf> {
    let value = std::env::var_os("FORGE_PAGED_KV_MODEL")
        .or_else(|| std::env::var_os("FORGE_M3_MODEL"))
        .or_else(|| std::env::var_os("FORGE_TEST_MODEL"))?;
    let path = PathBuf::from(value);
    path.is_file().then_some(path)
}

fn benchmark_input(path: &std::path::Path) -> CudaPagedKvBenchmarkInput {
    CudaPagedKvBenchmarkInput {
        model_path: path.to_string_lossy().into_owned(),
        prompt: "The capital of France is".to_string(),
        context: 64,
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

fn paged_block_bytes(path: &std::path::Path, input: &CudaPagedKvBenchmarkInput) -> u64 {
    let plan = cuda_paged_kv_benchmark_plan(path, input, FlashAttentionMode::Disabled, true)
        .expect("plan");
    let arch = plan.architecture.as_ref().expect("architecture");
    let layers = arch.layer_count.expect("layers") as u32;
    let heads = arch.head_count.expect("heads") as u32;
    let heads_kv = arch.head_count_kv.expect("kv heads") as u32;
    let embd = arch.embedding_length.expect("embedding") as u32;
    let head_dim = embd / heads;
    let layout = forge_core::GpuPagedKvLayout {
        n_layer: layers,
        n_head: heads,
        n_head_kv: heads_kv,
        head_dim_k: head_dim,
        head_dim_v: head_dim,
        block_tokens: input.block_tokens,
        dtype_k: forge_core::DType::F16,
        dtype_v: forge_core::DType::F16,
    };
    let derived = layout.validate().expect("layout");
    derived.block_bytes_k + derived.block_bytes_v
}

fn build_direct_session_and_manager(
    path: &std::path::Path,
    input: &CudaPagedKvBenchmarkInput,
    n_seq_max: u32,
    budget_bytes: Option<u64>,
) -> (
    ForgeCoreModel,
    ramforge_runtime::ForgeCoreSession,
    R12GpuRuntime,
    CudaPagedKvManager,
) {
    let plan = cuda_paged_kv_benchmark_plan(path, input, FlashAttentionMode::Disabled, true)
        .expect("plan");
    let registry = DeviceRegistry::discover();
    let selected = registry
        .select(&DeviceSelection::by_id(plan.effective.device_id.clone()))
        .expect("selected GPU");
    let execution = ExecutionConfig {
        device: DeviceSelection::by_id(plan.effective.device_id.clone()),
        cpu_thread_count: input.threads.max(1) as usize,
        context_length: Some(input.context),
        check_tensors: false,
    };
    let options = ForgeCoreModelOptions {
        use_extra_bufts: false,
        gpu_layers: plan.effective.gpu_layers,
        gpu_device_index: selected.info().registry_index,
        ..ForgeCoreModelOptions::default()
    }
    .with_no_prefetch();
    let model = ForgeCoreModel::load_for_execution_with_options(path, execution, &registry, options)
        .expect("load GPU model");
    let mut session = model
        .open_context(ForgeCoreContextOptions {
            n_ctx: Some(input.context),
            n_threads: input.threads.max(1) as usize,
            n_threads_batch: Some(input.threads.max(1) as usize),
            n_batch: Some(input.batch_tokens),
            n_ubatch: Some(input.batch_tokens),
            n_seq_max: Some(n_seq_max),
            kv_unified: Some(false),
            n_outputs_max: None,
            n_outputs_max_per_seq: None,
            kv_type_k: input.kv_type,
            kv_type_v: input.kv_type,
            flash_attn: FlashAttentionMode::Disabled,
            offload_kqv: Some(true),
            op_offload: Some(true),
            trace_max_events: None,
            routing: None,
            paged_kv: true,
            moe_cache_size: 0,
            moe_cache_cpu_share: 0.0,
        })
        .expect("open paged context");
    let config = CudaPagedKvConfig {
        block_tokens: input.block_tokens,
        kv_type_k: input.kv_type,
        kv_type_v: input.kv_type,
        vram_budget_bytes: None,
        vram_headroom_bytes: 128 * 1024 * 1024,
        device_selector: input.device_selector.clone(),
        ..CudaPagedKvConfig::default()
    };
    let layout = layout_for_model(model.metadata(), &config).expect("layout");
    let runtime = R12GpuRuntime::open(input.device_selector.as_deref()).expect("R12 runtime");
    session
        .gpu_paged_kv_open(runtime.runtime(), runtime.device_id(), layout)
        .expect("open model paged KV");
    let observed = runtime.device_memory().expect("device memory");
    let capacity = budget_bytes.unwrap_or(observed.free_bytes);
    let budget = Arc::new(
        DeviceMemoryBudget::new(
            format!("cuda:{} {}", runtime.device().ordinal, runtime.device().name),
            capacity,
            if budget_bytes.is_some() { 0 } else { config.vram_headroom_bytes },
        )
        .expect("device budget"),
    );
    let manager = CudaPagedKvManager::new(
        runtime.runtime_arc(),
        runtime.device_id(),
        runtime.device_snapshot(),
        layout,
        budget,
    )
    .expect("manager");
    (model, session, runtime, manager)
}

fn argmax(values: &[f32]) -> u32 {
    values
        .iter()
        .enumerate()
        .max_by(|(left_index, left), (right_index, right)| {
            left.total_cmp(right).then_with(|| right_index.cmp(left_index))
        })
        .map(|(index, _)| index as u32)
        .expect("non-empty logits")
}

#[test]
#[ignore = "requires FORGE_PAGED_KV_MODEL/FORGE_TEST_MODEL, CUDA R14 native build and RTX 3050"]
fn cuda_paged_kv_m3_release_completion_and_d2d_copy() {
    let Some(path) = model_path() else {
        eprintln!("SKIP: model not set");
        return;
    };
    let input = benchmark_input(&path);
    let block_bytes = paged_block_bytes(&path, &input);
    let (_model, mut session, runtime, mut manager) =
        build_direct_session_and_manager(&path, &input, 2, Some(block_bytes * 4));
    manager = manager.with_policy(2, CudaPagedKvEvictionPolicy::EvictFreeLru);
    let seq = manager
        .create_sequence(&mut session, 0, 3, 0)
        .expect("create seq0");
    let source_block = seq.managed_block_ids[0];
    let logits = session
        .decode_sequence_tokens(&[1, 2], 0, 0)
        .expect("decode prompt");
    assert!(!logits.values().is_empty());
    session.synchronize();
    manager.note_committed_tokens(0, 2).expect("note tokens");

    // Release request vs physical destruction, polling and timeout.
    let lease_block = manager.allocate_block(&mut session).expect("lease block");
    let lease = manager
        .acquire_operation_lease(&session, &[lease_block])
        .expect("operation lease");
    let outcome = manager
        .release_block(&mut session, lease_block)
        .expect("deferred release request");
    assert!(outcome.deferred, "operation lease must defer destruction");
    let snapshot = manager.snapshot(Some(&session)).expect("pending snapshot");
    let pending = snapshot
        .blocks
        .iter()
        .find(|block| block.block_id == lease_block)
        .expect("pending block present");
    assert_eq!(pending.state, "pending-release");
    let completion = pending
        .release_completion
        .as_ref()
        .expect("per-resource release completion snapshot");
    assert!(completion.release_requested && !completion.destroyed);
    assert_eq!(completion.state, "release_requested");
    assert!(completion.outstanding_operations >= 1);
    assert_eq!(completion.resource_id, pending.resource_id);
    assert_eq!(completion.resource_generation, pending.resource_generation);
    assert!(snapshot.budget.used_bytes >= block_bytes * 2);
    // A second release while the exact completion is pending is rejected and
    // the pending allocation cannot be reused for a new reservation.
    assert!(matches!(
        manager.release_block(&mut session, lease_block),
        Err(CudaPagedKvError::BlockInUse(_))
    ));
    let temporary = manager.allocate_block(&mut session).expect("temporary block");
    assert_ne!(temporary, lease_block);
    assert!(manager.snapshot(Some(&session)).expect("temp snapshot")
        .blocks
        .iter()
        .any(|block| block.block_id == lease_block && block.state == "pending-release"));
    let temp_outcome = manager
        .release_block(&mut session, temporary)
        .expect("temporary immediate release");
    assert!(!temp_outcome.deferred);
    let timeout_error = manager
        .wait_pending_releases(&mut session, std::time::Duration::from_millis(5))
        .expect_err("pending lease must time out");
    assert!(matches!(timeout_error, CudaPagedKvError::PendingReleaseTimeout(_)));
    assert!(manager.counters().release_completion_timeouts_total >= 1);
    let report = manager.pending_release_report(0);
    assert_eq!(report.pending, 1);
    assert!(report.completions.iter().any(|c| !c.destroyed));
    drop(lease);
    let before_drain = manager.snapshot(Some(&session)).expect("after lease drop");
    let pending_after = before_drain
        .blocks
        .iter()
        .find(|block| block.block_id == lease_block)
        .expect("pending block still recorded before drain");
    assert!(
        pending_after
            .release_completion
            .as_ref()
            .is_some_and(|c| c.destroyed),
        "completion must report Destroyed after lease drop"
    );
    let done = manager
        .wait_pending_releases(&mut session, std::time::Duration::from_secs(5))
        .expect("wait pending release");
    assert_eq!(done.pending, 0);
    assert!(done.finalized >= 1);
    let after_release = manager.snapshot(Some(&session)).expect("after release");
    assert!(after_release
        .blocks
        .iter()
        .all(|block| block.block_id != lease_block));
    assert_eq!(after_release.budget.used_bytes, block_bytes);
    assert!(after_release.consistency.as_ref().is_some_and(|c| c.ok));
    assert!(manager.counters().release_completions_destroyed_total >= 1);

    // Native D2D block copy with zero host staging and precise accounting.
    let destination = manager.allocate_block(&mut session).expect("copy destination");
    let stats_before = runtime.runtime().stats().expect("stats before copy");
    let copy = manager
        .copy_block(&mut session, source_block, destination)
        .expect("native D2D copy");
    assert!(copy.completed && copy.async_d2d);
    assert_eq!(copy.host_staging_bytes, 0);
    assert_eq!(copy.k_direction, "device_to_device");
    assert_eq!(copy.v_direction, "device_to_device");
    assert_eq!(copy.total_bytes, block_bytes);
    assert_eq!(copy.operation_safety.provider_state, "completed");
    assert!(!copy.operation_safety.failed_rolled_back);
    assert!(!copy.operation_safety.failed_retained);
    let stats_after = runtime.runtime().stats().expect("stats after copy");
    assert_eq!(stats_after.h2d_bytes, stats_before.h2d_bytes);
    assert_eq!(stats_after.d2h_bytes, stats_before.d2h_bytes);
    // D08 byte transactions stage a destination pre-image before the payload
    // copy: successful direct copy accounts 2x payload D2D traffic while
    // payload copy accounting remains 1x.
    assert_eq!(stats_after.d2d_bytes - stats_before.d2d_bytes, block_bytes * 2);
    let counters = manager.counters();
    assert_eq!(counters.blocks_copied_total, 1);
    assert_eq!(counters.copy_bytes_total, block_bytes);
    assert!(matches!(
        manager.copy_block(&mut session, source_block, source_block),
        Err(CudaPagedKvError::InvalidConfiguration(_))
    ));
    // Copy into a mapped destination block is rejected before native launch.
    assert!(matches!(
        manager.copy_block(&mut session, destination, source_block),
        Err(CudaPagedKvError::BlockInUse(_))
    ));
    let released = manager
        .release_block(&mut session, destination)
        .expect("release destination");
    let _ = released;
    let done = manager
        .wait_pending_releases(&mut session, std::time::Duration::from_secs(5))
        .expect("drain destination");
    assert_eq!(done.pending, 0);

    let cleanup = manager.cleanup(&mut session).expect("cleanup");
    assert!(cleanup.complete, "{:?}", cleanup.errors);
    assert_eq!(cleanup.budget_after.used_bytes, 0);
    drop(session);
    drop(_model);
    let stats = runtime.runtime().stats().expect("runtime stats");
    assert_eq!(stats.current_owned_bytes, 0);
    assert_eq!(stats.inflight_operations, 0);
    runtime.shutdown().expect("runtime shutdown");
}

#[test]
#[ignore = "requires FORGE_PAGED_KV_MODEL/FORGE_TEST_MODEL, CUDA R14 native build and RTX 3050"]
fn cuda_paged_kv_m3_fork_cow_rollback_and_ownership_lifecycle() {
    let Some(path) = model_path() else {
        eprintln!("SKIP: model not set");
        return;
    };
    let input = benchmark_input(&path);
    let block_bytes = paged_block_bytes(&path, &input);
    let (_model, mut session, runtime, mut manager) =
        build_direct_session_and_manager(&path, &input, 4, Some(block_bytes * 4));
    manager = manager.with_policy(2, CudaPagedKvEvictionPolicy::EvictFreeLru);
    let seq0 = manager
        .create_sequence(&mut session, 0, 5, 0)
        .expect("create seq0");
    let seq0_blocks = seq0.managed_block_ids.clone();
    assert_eq!(seq0_blocks.len(), 2);
    let logits = session
        .decode_sequence_tokens(&[1, 2, 3], 0, 0)
        .expect("decode initial seq0");
    assert!(!logits.values().is_empty());
    session.synchronize();
    manager.note_committed_tokens(0, 3).expect("note seq0 tokens");

    // Fork shares block ownership and keeps independent sequence metadata.
    let seq1 = manager
        .fork_sequence(&mut session, 0, 1)
        .expect("fork seq0 -> seq1");
    assert_eq!(seq1.managed_block_ids, seq0_blocks);
    assert_eq!(seq1.managed_committed_tokens, 3);
    let snapshot = manager.snapshot(Some(&session)).expect("fork snapshot");
    for block in &snapshot.blocks {
        if seq0_blocks.contains(&block.block_id) {
            assert_eq!(block.owners, vec![0, 1]);
            assert!(block.shared);
        }
    }
    let shared = manager
        .native_shared_blocks(&session)
        .expect("native shared blocks");
    assert_eq!(shared.len(), 2);
    assert!(manager.verify_consistency(&session).expect("consistency").ok);
    assert!(matches!(
        manager.release_block(&mut session, seq0_blocks[0]),
        Err(CudaPagedKvError::Busy(_))
    ));
    assert!(matches!(
        manager.fork_sequence(&mut session, 0, 1),
        Err(CudaPagedKvError::InvalidSequence(_))
    ));
    assert!(matches!(
        manager.fork_sequence(&mut session, 9, 2),
        Err(CudaPagedKvError::InvalidSequence(_))
    ));

    // Adapter-level invalid COW destinations roll back without manager or
    // native mapping changes (stale generation, missing and mapped target).
    let source_snapshot = snapshot
        .blocks
        .iter()
        .find(|block| block.block_id == seq0_blocks[0])
        .expect("source block snapshot");
    let mut stream = runtime
        .runtime()
        .create_stream(runtime.device_id(), GpuStreamKind::Transfer)
        .expect("transfer stream");
    let seq1_generation = manager.sequence_snapshot(1).unwrap().managed_generation;
    let stale = session.gpu_paged_kv_cow_prepare_write(
        1,
        &[0],
        &[GpuPagedKvCowDestination::new(
            source_snapshot.block_id,
            source_snapshot.resource_id,
            source_snapshot.resource_generation,
        )],
        seq1_generation + 10,
        &stream,
    );
    assert!(stale.is_err());
    let missing = session.gpu_paged_kv_cow_prepare_write(
        1,
        &[0],
        &[GpuPagedKvCowDestination::new(
            source_snapshot.block_id,
            999_999,
            1,
        )],
        seq1_generation,
        &stream,
    );
    assert!(missing.is_err());
    let mapped_snapshot = snapshot
        .blocks
        .iter()
        .find(|block| block.block_id == seq0_blocks[1])
        .expect("mapped destination snapshot");
    let mapped = session.gpu_paged_kv_cow_prepare_write(
        1,
        &[0],
        &[GpuPagedKvCowDestination::new(
            source_snapshot.block_id,
            mapped_snapshot.resource_id,
            mapped_snapshot.resource_generation,
        )],
        seq1_generation,
        &stream,
    );
    assert!(mapped.is_err());
    assert_eq!(
        manager.sequence_snapshot(1).unwrap().managed_block_ids,
        seq0_blocks
    );
    assert!(manager.verify_consistency(&session).expect("post-rollback").ok);
    let _ = stream.release();

    // Manager-level COW allocation failure rolls back before native sync or
    // mapping mutation: budget is exhausted by two reserved blocks, so COW
    // cannot allocate a spare destination and must leave sequence 1 intact.
    let reserved_a = manager.allocate_block(&mut session).expect("reserved a");
    let reserved_b = manager.allocate_block(&mut session).expect("reserved b");
    let before_failed_cow = manager.sequence_snapshot(1).expect("seq1 before failed COW");
    let budget_before_failed_cow = manager.budget().snapshot().unwrap().used_bytes;
    assert!(matches!(
        manager.prepare_cow_write(&mut session, 1, &[0]),
        Err(CudaPagedKvError::Budget(_))
    ));
    assert_eq!(
        manager.sequence_snapshot(1).expect("seq1 after failed COW"),
        before_failed_cow
    );
    assert_eq!(manager.native_shared_blocks(&session).unwrap().len(), 2);
    assert_eq!(manager.budget().snapshot().unwrap().used_bytes, budget_before_failed_cow);
    assert!(manager.verify_consistency(&session).expect("post-budget-rollback").ok);
    for block_id in [reserved_a, reserved_b] {
        let outcome = manager
            .release_block(&mut session, block_id)
            .expect("release reserved block");
        assert!(!outcome.deferred);
    }
    let drained = manager
        .wait_pending_releases(&mut session, std::time::Duration::from_secs(5))
        .expect("drain reserved blocks");
    assert_eq!(drained.pending, 0);

    // Successful transactional COW of shared block 0 for sequence 1.
    let stats_before = runtime.runtime().stats().expect("stats before cow");
    let budget_before = manager.budget().snapshot().expect("budget before cow").used_bytes;
    let cow = manager
        .prepare_cow_write(&mut session, 1, &[0])
        .expect("COW shared block");
    assert!(cow.changed);
    assert_eq!(cow.copied_blocks.len(), 1);
    assert_eq!(cow.bytes_copied, block_bytes);
    assert_eq!(cow.host_staging_bytes, 0);
    assert_ne!(cow.sequence.managed_block_ids, seq0_blocks);
    // Provider COW validates native/mirror coherence and reconciles committed
    // tokens internally; no RAMforge source-generation rebind is performed, so
    // the transactional COW remap advances the generation exactly once.
    assert_eq!(cow.sequence.managed_generation, seq1_generation + 1);
    assert_eq!(cow.operation_safety.provider_state, "completed");
    assert!(!cow.operation_safety.failed_retained);
    let seq0_after = manager.sequence_snapshot(0).expect("seq0 unchanged");
    assert_eq!(seq0_after.managed_block_ids, seq0_blocks);
    let stats_after = runtime.runtime().stats().expect("stats after cow");
    assert_eq!(stats_after.h2d_bytes, stats_before.h2d_bytes);
    assert_eq!(stats_after.d2h_bytes, stats_before.d2h_bytes);
    // Destination pre-image staging plus payload copy (D08 byte transaction).
    assert_eq!(stats_after.d2d_bytes - stats_before.d2d_bytes, block_bytes * 2);
    assert_eq!(
        manager.budget().snapshot().unwrap().used_bytes,
        budget_before + block_bytes
    );
    let counters = manager.counters();
    assert_eq!(counters.cow_preparations_total, 1);
    assert_eq!(counters.cow_blocks_copied_total, 1);
    assert_eq!(counters.cow_bytes_copied_total, block_bytes);
    assert_eq!(counters.blocks_copied_total, 1);
    let mirror = manager
        .mirror_integrity(&session)
        .expect("provider mirror integrity after COW");
    assert!(mirror.is_coherent(), "{mirror:?}");
    let mutation = session.memory_mutation_integrity();
    assert!(mutation.provider_owned_mutations_required);
    assert_eq!(
        mutation.rejected_generic_mutation_attempts, 0,
        "RAMforge paged-KV flows must not invoke generic Memory mutations rejected by forgeCORE"
    );
    let after_cow = manager.snapshot(Some(&session)).expect("after COW snapshot");
    let seq1_blocks = after_cow
        .sequences
        .iter()
        .find(|sequence| sequence.sequence == 1)
        .unwrap()
        .managed_block_ids
        .clone();
    assert_eq!(seq1_blocks, cow.sequence.managed_block_ids);
    assert_eq!(
        after_cow
            .blocks
            .iter()
            .filter(|block| block.shared)
            .map(|block| block.block_id)
            .collect::<Vec<_>>(),
        vec![seq0_blocks[1]]
    );
    assert_eq!(manager.native_shared_blocks(&session).unwrap().len(), 1);
    assert!(manager.verify_consistency(&session).expect("post-Cow consistency").ok);

    // Private block requires no further copy.
    let noop = manager
        .prepare_cow_write(&mut session, 1, &[0])
        .expect("private block no-op");
    assert!(!noop.changed);
    assert!(noop.copied_blocks.is_empty());
    assert_eq!(noop.bytes_copied, 0);
    assert_eq!(noop.host_staging_bytes, 0);
    assert_eq!(manager.counters().cow_preparations_total, 1);

    // Second shared block (position 3) requires another COW before writing.
    let cow2 = manager
        .prepare_cow_write(&mut session, 1, &[3])
        .expect("COW second shared block");
    assert!(cow2.changed);
    assert_eq!(cow2.copied_blocks.len(), 1);
    assert_eq!(cow2.bytes_copied, block_bytes);
    assert!(manager.native_shared_blocks(&session).unwrap().is_empty());
    let logits = session
        .decode_sequence_tokens(&[4], 3, 1)
        .expect("decode private seq1 block");
    assert!(!logits.values().is_empty());
    session.synchronize();
    manager.note_committed_tokens(1, 4).expect("note seq1 tokens");
    assert!(manager.verify_consistency(&session).expect("after decode").ok);

    // Fork while source stays alive; finishing one sequence retains shared blocks.
    let seq2 = manager
        .fork_sequence(&mut session, 0, 2)
        .expect("fork seq0 -> seq2");
    assert_eq!(seq2.managed_block_ids, seq0_blocks);
    let finish0 = manager
        .unbind_sequence_to_pool(&mut session, 0)
        .expect("finish seq0");
    assert!(
        finish0.shared_blocks_retained >= 2,
        "forked sequence 2 still owns shared blocks: {finish0:?}"
    );
    let after_finish = manager.snapshot(Some(&session)).expect("after finish0");
    assert_eq!(after_finish.pool_counts.active_sequences, 2);
    assert!(after_finish
        .blocks
        .iter()
        .filter(|block| seq0_blocks.contains(&block.block_id))
        .all(|block| block.owners == vec![2] && !block.shared));
    assert!(manager.verify_consistency(&session).expect("after finish").ok);
    let finish1 = manager
        .unbind_sequence_to_pool(&mut session, 1)
        .expect("finish seq1");
    assert_eq!(finish1.shared_blocks_retained, 0);
    let finish2 = manager
        .unbind_sequence_to_pool(&mut session, 2)
        .expect("finish seq2");
    assert_eq!(finish2.shared_blocks_retained, 0);
    assert!(manager.verify_consistency(&session).expect("after all finish").ok);

    let cleanup = manager.cleanup(&mut session).expect("cleanup");
    assert!(cleanup.complete, "{:?}", cleanup.errors);
    assert_eq!(cleanup.budget_after.used_bytes, 0);
    assert_eq!(cleanup.blocks_remaining, 0);
    drop(session);
    drop(_model);
    let stats = runtime.runtime().stats().expect("runtime stats");
    assert_eq!(stats.current_owned_bytes, 0);
    assert_eq!(stats.inflight_operations, 0);
    runtime.shutdown().expect("runtime shutdown");
}

#[test]
#[ignore = "requires FORGE_PAGED_KV_MODEL/FORGE_TEST_MODEL, CUDA R14 native build and RTX 3050"]
fn cuda_paged_kv_m3_service_fork_auto_cow_copy_and_release() {
    let Some(path) = model_path() else {
        eprintln!("SKIP: model not set");
        return;
    };
    let input = benchmark_input(&path);
    let block_bytes = paged_block_bytes(&path, &input);
    let plan = cuda_paged_kv_benchmark_plan_with_sequence_max(
        &path,
        &input,
        FlashAttentionMode::Disabled,
        true,
        2,
    )
    .expect("paged plan");
    let config = CudaPagedKvConfig {
        block_tokens: input.block_tokens,
        kv_type_k: input.kv_type,
        kv_type_v: input.kv_type,
        vram_budget_bytes: None,
        vram_headroom_bytes: input.vram_headroom_bytes,
        device_selector: input.device_selector.clone(),
        max_free_blocks: 2,
        eviction_policy: CudaPagedKvEvictionPolicy::EvictFreeLru,
    };
    let host_budget = Arc::new(SharedMemoryBudget::new(4096).expect("host budget"));
    let mut service = InferenceService::new(plan)
        .expect("service")
        .with_cuda_paged_kv(config)
        .expect("attach paged KV")
        .with_cuda_paged_kv_host_budget(host_budget);
    service.load().expect("load");
    service.create_session().expect("session");
    let reply0 = service
        .cuda_paged_kv_begin_sequence(&[1, 2], Some(0), None)
        .expect("begin seq0");
    let seq0_blocks = reply0.block_ids.clone();
    assert_eq!(seq0_blocks.len(), 1);
    let fork = service
        .cuda_paged_kv_fork_sequence(0, Some(1))
        .expect("service fork");
    assert_eq!(fork.managed_block_ids, seq0_blocks);
    let snapshot = service
        .cuda_paged_kv_snapshot()
        .expect("snapshot")
        .expect("attached");
    assert!(snapshot
        .blocks
        .iter()
        .find(|block| block.block_id == seq0_blocks[0])
        .is_some_and(|block| block.shared && block.owners == vec![0, 1]));
    let diagnostics = service
        .cuda_paged_kv_diagnostics()
        .expect("diagnostics")
        .expect("attached");
    assert_eq!(
        diagnostics
            .shared_block_resources
            .as_ref()
            .map(Vec::len),
        Some(1)
    );

    // Decoding on the forked sequence automatically prepares COW before write.
    let budget_before = snapshot.budget.used_bytes;
    let token = argmax(&reply0.last_logits);
    let decoded = service
        .cuda_paged_kv_decode_sequence(1, &[token])
        .expect("auto COW decode on fork");
    assert_ne!(decoded.block_ids, seq0_blocks);
    let after_decode = service
        .cuda_paged_kv_snapshot()
        .expect("snapshot")
        .expect("attached");
    assert_eq!(after_decode.budget.used_bytes, budget_before + block_bytes);
    assert_eq!(
        after_decode
            .sequences
            .iter()
            .find(|sequence| sequence.sequence == 1)
            .unwrap()
            .managed_generation,
        // begin seq0=1, provider fork seq1=2, provider COW remap=3; no
        // source-generation rebind or generic Memory mutation occurs.
        3
    );
    assert_eq!(
        after_decode
            .sequences
            .iter()
            .find(|sequence| sequence.sequence == 0)
            .unwrap()
            .managed_block_ids,
        seq0_blocks
    );
    assert!(after_decode.blocks.iter().all(|block| !block.shared));
    assert!(after_decode.counters.cow_preparations_total >= 1);
    assert!(after_decode.counters.cow_blocks_copied_total >= 1);
    assert!(after_decode.counters.cow_bytes_copied_total >= block_bytes);
    assert!(after_decode.consistency.as_ref().is_some_and(|c| c.ok));

    // The COW copy preserved the shared prefix: decoding the same token on
    // the untouched source sequence yields matching logits.
    let source_decoded = service
        .cuda_paged_kv_decode_sequence(0, &[token])
        .expect("source decode after fork COW");
    let max_logit_diff = decoded
        .last_logits
        .iter()
        .zip(source_decoded.last_logits.iter())
        .map(|(left, right)| (left - right).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_logit_diff <= 1e-3,
        "fork/COW prefix parity mismatch: max |logit diff| = {max_logit_diff}"
    );

    // Explicit COW on the now-private block is a deterministic no-op.
    let noop = service
        .cuda_paged_kv_prepare_cow_write(1, &[2])
        .expect("private COW no-op");
    assert!(!noop.changed);
    assert_eq!(noop.host_staging_bytes, 0);

    // Service-level direct native D2D copy into a reserved block.
    let spare = service
        .cuda_paged_kv_reserve_block()
        .expect("reserve copy destination");
    let copy = service
        .cuda_paged_kv_copy_block(seq0_blocks[0], spare)
        .expect("service D2D copy");
    assert!(copy.completed && copy.async_d2d);
    assert_eq!(copy.host_staging_bytes, 0);
    assert_eq!(copy.total_bytes, block_bytes);
    assert_eq!(copy.k_direction, "device_to_device");
    let outcome = service
        .cuda_paged_kv_release_block(spare)
        .expect("release spare");
    assert!(!outcome.deferred, "no lease should keep spare alive");
    let pending = service
        .cuda_paged_kv_wait_pending_releases(std::time::Duration::from_secs(5))
        .expect("wait pending releases");
    assert_eq!(pending.pending, 0);
    let diagnostics = service
        .cuda_paged_kv_diagnostics()
        .expect("diagnostics after")
        .expect("attached");
    assert!(diagnostics
        .pending_release_report
        .as_ref()
        .is_some_and(|report| report.pending == 0));
    assert!(diagnostics
        .shared_block_resources
        .as_ref()
        .is_some_and(Vec::is_empty));
    assert!(diagnostics
        .cow_capability
        .as_ref()
        .is_some_and(|cow| cow.supported));

    let finish0 = service.cuda_paged_kv_finish_sequence(0).expect("finish seq0");
    let finish1 = service.cuda_paged_kv_finish_sequence(1).expect("finish seq1");
    assert_eq!(finish0.shared_blocks_retained, 0);
    assert_eq!(finish1.shared_blocks_retained, 0);
    let cleanup = service
        .cuda_paged_kv_cleanup()
        .expect("cleanup")
        .expect("cleanup report");
    assert!(cleanup.complete, "{:?}", cleanup.errors);
    assert_eq!(cleanup.budget_after.used_bytes, 0);
    service.unload();
    drop(service);
}

#[test]
#[ignore = "requires FORGE_PAGED_KV_MODEL/FORGE_TEST_MODEL, CUDA R14 native build and RTX 3050"]
fn cuda_paged_kv_m3_fork_and_cow_failure_rollback_without_manager_mutation() {
    let Some(path) = model_path() else {
        eprintln!("SKIP: model not set");
        return;
    };
    let input = benchmark_input(&path);
    let block_bytes = paged_block_bytes(&path, &input);
    let (_model, mut session, runtime, mut manager) =
        build_direct_session_and_manager(&path, &input, 4, Some(block_bytes * 6));
    let seq0 = manager
        .create_sequence(&mut session, 0, 5, 0)
        .expect("create seq0");
    let seq0_blocks = seq0.managed_block_ids.clone();
    assert_eq!(seq0_blocks.len(), 2);
    let logits = session
        .decode_sequence_tokens(&[1, 2, 3], 0, 0)
        .expect("decode seq0 prefix");
    assert!(!logits.values().is_empty());
    session.synchronize();
    manager.note_committed_tokens(0, 3).expect("note seq0 tokens");
    let seq1 = manager
        .fork_sequence(&mut session, 0, 1)
        .expect("fork seq0 -> seq1");
    assert_eq!(seq1.managed_block_ids, seq0_blocks);
    assert_eq!(seq1.managed_committed_tokens, 3);
    assert_eq!(manager.native_shared_blocks(&session).unwrap().len(), 2);
    let baseline_usage = manager.budget().snapshot().unwrap().used_bytes;
    assert_eq!(baseline_usage, block_bytes * 2);

    let mirror_before = manager
        .mirror_integrity(&session)
        .expect("mirror coherence before provider mutation");
    assert!(mirror_before.is_coherent(), "{mirror_before:?}");
    let mutation_before = session.memory_mutation_integrity();
    assert!(mutation_before.provider_owned_mutations_required);
    assert_eq!(mutation_before.rejected_generic_mutation_attempts, 0);

    // Deterministic stale destination rejection through the provider atomic
    // fork transaction: create an unmanaged provider-owned destination
    // sequence on slot 3 via the safe provider API, then ask the manager to
    // fork onto that slot. The provider rejects with a typed stale-generation
    // error without mutating the source or manager state; no placeholder bind,
    // Memory::copy_seq or generic cell-range removal is used.
    let source_before_stale_fork = manager.sequence_snapshot(0).expect("seq0 source");
    session
        .gpu_paged_kv_bind_sequence(3, 1, 0, &seq0_blocks, 0)
        .expect("create unmanaged provider destination sequence for stale fork injection");
    let stale = manager
        .fork_sequence(&mut session, 0, 3)
        .expect_err("existing provider destination sequence must reject atomic fork");
    assert!(
        matches!(
            stale,
            CudaPagedKvError::StaleGeneration(_) | CudaPagedKvError::Native(_)
        ),
        "stale destination fork must stay typed, got: {stale:?}"
    );
    assert_eq!(
        manager.sequence_snapshot(0).expect("seq0 after stale fork"),
        source_before_stale_fork
    );
    assert!(manager.sequence_snapshot(3).is_none());
    assert_eq!(manager.sequence_count(), 2);
    assert_eq!(manager.budget().snapshot().unwrap().used_bytes, baseline_usage);
    let mirror_after_stale = manager
        .mirror_integrity(&session)
        .expect("provider mirror coherence after stale fork injection");
    assert!(mirror_after_stale.is_coherent(), "{mirror_after_stale:?}");
    let mutation_after = session.memory_mutation_integrity();
    assert_eq!(
        mutation_after.rejected_generic_mutation_attempts, 0,
        "stale fork rejection must not invoke generic Memory mutations"
    );

    // The injected unmanaged provider sequence is intentionally left for
    // context teardown in this negative test; drop manager/context and verify
    // the R12 runtime returns to zero live operations/owned bytes via public
    // teardown.
    drop(manager);
    drop(session);
    drop(_model);
    let stats = runtime.runtime().stats().expect("runtime stats after drop");
    assert_eq!(stats.current_owned_bytes, 0);
    assert_eq!(stats.inflight_operations, 0);
    assert_eq!(stats.active_leases, 0);
    runtime.shutdown().expect("runtime shutdown");
}

#[test]
#[ignore = "requires FORGE_PAGED_KV_MODEL/FORGE_TEST_MODEL, CUDA R14 native build and RTX 3050"]
fn cuda_paged_kv_m3_finalize_after_context_drop_waits_for_destroyed_completion() {
    let Some(path) = model_path() else {
        eprintln!("SKIP: model not set");
        return;
    };
    let input = benchmark_input(&path);
    let block_bytes = paged_block_bytes(&path, &input);
    let (_model, mut session, runtime, mut manager) =
        build_direct_session_and_manager(&path, &input, 1, Some(block_bytes * 2));
    let block_id = manager.allocate_block(&mut session).expect("allocate block");
    let lease = manager
        .acquire_operation_lease(&session, &[block_id])
        .expect("operation lease");
    let outcome = manager
        .release_block(&mut session, block_id)
        .expect("request deferred release");
    assert!(outcome.deferred);
    let pending = manager.snapshot(Some(&session)).expect("pending snapshot");
    assert_eq!(pending.pool_counts.pending_release_blocks, 1);
    assert_eq!(pending.budget.pending_release_bytes, block_bytes);
    assert!(pending
        .blocks
        .iter()
        .find(|block| block.block_id == block_id)
        .and_then(|block| block.release_completion.as_ref())
        .is_some_and(|completion| !completion.destroyed));

    // Dropping the context while the operation lease is still alive cannot
    // prove physical destruction: finalize_after_context_drop must retain the
    // pending record and keep its reservation charged.
    drop(session);
    manager.finalize_after_context_drop();
    assert_eq!(manager.block_count(), 1);
    let retained = manager.snapshot(None).expect("retained snapshot");
    assert_eq!(retained.budget.used_bytes, block_bytes);
    assert_eq!(retained.budget.pending_release_bytes, block_bytes);
    assert_eq!(retained.blocks.len(), 1);
    assert_eq!(retained.blocks[0].state, "pending-release");
    assert!(!retained.clean);

    // Releasing the last native operation retention lets forgeCORE destroy the
    // payload and report exact-generation completion Destroyed; only now can
    // finalize_after_context_drop drop owners and finalize the VRAM ledger.
    drop(lease);
    manager.finalize_after_context_drop();
    assert_eq!(manager.block_count(), 0);
    let finalized = manager.snapshot(None).expect("finalized snapshot");
    assert_eq!(finalized.budget.used_bytes, 0);
    assert_eq!(finalized.budget.pending_release_bytes, 0);
    assert!(finalized.blocks.is_empty());
    assert!(finalized.clean);
    assert_eq!(manager.counters().blocks_released_physical_total, 1);
    drop(_model);
    let stats = runtime.runtime().stats().expect("runtime stats after finalize");
    assert_eq!(stats.current_owned_bytes, 0);
    assert_eq!(stats.inflight_operations, 0);
    assert_eq!(stats.active_leases, 0);
    runtime.shutdown().expect("runtime shutdown");
}

#[test]
#[ignore = "requires FORGE_PAGED_KV_MODEL/FORGE_TEST_MODEL, CUDA R14 native build and RTX 3050"]
fn cuda_paged_kv_m31_cow_aware_admission_and_manager_boundary_enforcement() {
    let Some(path) = model_path() else {
        eprintln!("SKIP: model not set");
        return;
    };
    let input = benchmark_input(&path);
    let block_bytes = paged_block_bytes(&path, &input);
    let plan = cuda_paged_kv_benchmark_plan_with_sequence_max(
        &path,
        &input,
        FlashAttentionMode::Disabled,
        true,
        2,
    )
    .expect("paged plan");
    let config = CudaPagedKvConfig {
        block_tokens: input.block_tokens,
        kv_type_k: input.kv_type,
        kv_type_v: input.kv_type,
        vram_budget_bytes: Some(block_bytes * 3),
        vram_headroom_bytes: 0,
        device_selector: Some("cuda:0".to_string()),
        max_free_blocks: 0,
        eviction_policy: CudaPagedKvEvictionPolicy::EvictFreeLru,
    };
    let mut service = InferenceService::new(plan)
        .expect("service")
        .with_cuda_paged_kv(config)
        .expect("attach paged KV");
    service.load().expect("load");
    service.create_session().expect("session");
    let reply0 = service
        .cuda_paged_kv_begin_sequence(&[1, 2], Some(0), None)
        .expect("begin seq0");
    let seq0_blocks = reply0.block_ids.clone();
    assert_eq!(seq0_blocks.len(), 1);
    // Before fork, seq0's planned write is fully private: zero logical growth
    // and zero COW demand, so it is accepted even with only spare capacity.
    let pre_fork = service.cuda_paged_kv_preflight(
        &GpuPagedKvAdmissionRequest::DecodeSequence {
            sequence: 0,
            continuation_tokens: 1,
            device_selector: None,
        },
    );
    assert!(pre_fork.accepted, "{pre_fork:?}");
    assert_eq!(pre_fork.logical_new_blocks, 0);
    assert_eq!(pre_fork.cow_blocks_required, 0);
    assert_eq!(pre_fork.planned_physical_new_blocks, 0);
    assert_eq!(pre_fork.new_blocks_required, 0);
    assert_eq!(pre_fork.new_bytes_required, 0);
    let fork = service
        .cuda_paged_kv_fork_sequence(0, Some(1))
        .expect("fork seq1 sharing seq0 prefix block");
    assert_eq!(fork.managed_block_ids, seq0_blocks);
    assert_eq!(fork.managed_committed_tokens, 2);
    let token = reply0.argmax;

    let before = service
        .cuda_paged_kv_snapshot()
        .expect("snapshot")
        .expect("attached");
    assert_eq!(before.budget.used_bytes, block_bytes);
    assert_eq!(before.budget.available_bytes, block_bytes * 2);
    assert!(before
        .blocks
        .iter()
        .find(|block| block.block_id == seq0_blocks[0])
        .is_some_and(|block| block.shared && block.owners == vec![0, 1]));
    let seq0_before = before
        .sequences
        .iter()
        .find(|sequence| sequence.sequence == 0)
        .expect("seq0 snapshot")
        .clone();
    let seq1_before = before
        .sequences
        .iter()
        .find(|sequence| sequence.sequence == 1)
        .expect("seq1 snapshot")
        .clone();
    assert_eq!(
        service.cuda_paged_kv_admission_snapshot().requests_total,
        1
    );

    // Live admission context builder derives the COW-required shared page from
    // the manager snapshot: committed 2 + continuation 1 stays in the existing
    // page (no logical growth) but needs one private COW destination.
    let accepted = service.cuda_paged_kv_preflight(
        &GpuPagedKvAdmissionRequest::DecodeSequence {
            sequence: 1,
            continuation_tokens: 1,
            device_selector: None,
        },
    );
    assert!(accepted.accepted, "{accepted:?}");
    assert_eq!(accepted.logical_blocks_required, 1);
    assert_eq!(accepted.logical_new_blocks, 0);
    assert_eq!(accepted.cow_blocks_required, 1);
    assert_eq!(accepted.planned_physical_new_blocks, 1);
    assert_eq!(accepted.planned_physical_blocks_total, 2);
    assert_eq!(accepted.reusable_free_blocks_applied, 0);
    assert_eq!(accepted.new_blocks_required, 1);
    assert_eq!(accepted.new_bytes_required, block_bytes);
    assert_eq!(accepted.available_bytes_at_evaluation, block_bytes * 2);
    assert_eq!(accepted.reusable_free_blocks_available, 0);
    assert_eq!(accepted.pending_release_blocks_at_evaluation, 0);
    assert_eq!(accepted.blocked_free_blocks_at_evaluation, 0);
    // Read-only preflight and accepted planning acquire no reservations.
    assert_eq!(
        service.cuda_paged_kv_admission_snapshot().requests_total,
        1
    );
    let after_preflight = service
        .cuda_paged_kv_snapshot()
        .expect("snapshot")
        .expect("attached");
    assert_eq!(after_preflight.budget.used_bytes, block_bytes);
    assert_eq!(
        after_preflight
            .sequences
            .iter()
            .find(|sequence| sequence.sequence == 1)
            .expect("seq1"),
        &seq1_before
    );

    // The accepted pre-fork seq0 decision had cow_blocks_required=0; fork
    // changed actual COW demand to 1. After filling the spare slots, the
    // manager's allocation boundary must revalidate that demand, reject the
    // COW spare allocation and preserve mappings/generations/budget.
    let spare_a = service
        .cuda_paged_kv_reserve_block()
        .expect("reserve spare a");
    let spare_b = service
        .cuda_paged_kv_reserve_block()
        .expect("reserve spare b");
    let full = service
        .cuda_paged_kv_snapshot()
        .expect("snapshot")
        .expect("attached");
    assert_eq!(full.budget.used_bytes, block_bytes * 3);
    assert_eq!(full.budget.available_bytes, 0);
    let boundary_error = service
        .cuda_paged_kv_prepare_cow_write(0, &[2])
        .expect_err("allocation boundary must reject COW without spare capacity");
    let boundary_text = boundary_error.to_string().to_ascii_lowercase();
    assert!(
        boundary_text.contains("budget")
            || boundary_text.contains("insufficient")
            || boundary_text.contains("capacity"),
        "unexpected boundary error: {boundary_error}"
    );
    let after_boundary = service
        .cuda_paged_kv_snapshot()
        .expect("snapshot")
        .expect("attached");
    assert_eq!(after_boundary.budget.used_bytes, block_bytes * 3);
    assert_eq!(
        after_boundary
            .sequences
            .iter()
            .find(|sequence| sequence.sequence == 0)
            .expect("seq0"),
        &seq0_before
    );
    assert_eq!(
        after_boundary
            .sequences
            .iter()
            .find(|sequence| sequence.sequence == 1)
            .expect("seq1"),
        &seq1_before
    );
    assert!(after_boundary
        .consistency
        .as_ref()
        .is_some_and(|check| check.ok));
    assert!(after_boundary
        .blocks
        .iter()
        .find(|block| block.block_id == seq0_blocks[0])
        .is_some_and(|block| block.shared && block.owners == vec![0, 1]));

    // With capacity full, COW-aware admission rejects with a COW-specific
    // reason and planning diagnostics before any native write/allocation.
    let rejected = service.cuda_paged_kv_preflight(
        &GpuPagedKvAdmissionRequest::DecodeSequence {
            sequence: 1,
            continuation_tokens: 1,
            device_selector: None,
        },
    );
    assert!(!rejected.accepted);
    let rejection = rejected.rejection.as_ref().expect("rejection");
    assert_eq!(
        rejection.code,
        GpuAdmissionRejectionCode::CowSpareCapacityInsufficient
    );
    assert_eq!(rejected.logical_blocks_required, 1);
    assert_eq!(rejected.logical_new_blocks, 0);
    assert_eq!(rejected.cow_blocks_required, 1);
    assert_eq!(rejected.planned_physical_new_blocks, 1);
    assert_eq!(rejected.planned_physical_blocks_total, 2);
    assert_eq!(rejected.new_blocks_required, 1);
    assert_eq!(rejected.new_bytes_required, block_bytes);
    assert_eq!(rejected.available_bytes_at_evaluation, 0);
    assert_eq!(rejected.reusable_free_blocks_available, 0);
    assert_eq!(rejected.pending_release_blocks_at_evaluation, 0);
    assert_eq!(rejection.required_new_blocks, 1);
    assert_eq!(rejection.logical_blocks_required, 1);
    assert_eq!(rejection.logical_new_blocks, 0);
    assert_eq!(rejection.cow_blocks_required, 1);
    assert_eq!(rejection.planned_physical_new_blocks, 1);
    assert_eq!(rejection.planned_physical_blocks_total, 2);
    assert_eq!(rejection.available_bytes, Some(0));
    assert_eq!(rejection.reusable_free_blocks_available, Some(0));
    assert!(rejection
        .message
        .contains("cow_spare_capacity_insufficient"));

    let admission_error = service
        .cuda_paged_kv_decode_sequence(1, &[token])
        .expect_err("COW-aware admission must reject without spare capacity");
    assert!(
        matches!(admission_error, ServiceError::AdmissionRejected(_)),
        "{admission_error:?}"
    );
    let admission = service.cuda_paged_kv_admission_snapshot();
    assert_eq!(admission.requests_total, 2);
    assert_eq!(admission.accepted_total, 1);
    assert_eq!(admission.rejected_total, 1);
    assert_eq!(admission.boundary_rejections_total, 0);
    assert_eq!(
        admission
            .rejection_counts
            .get("cow_spare_capacity_insufficient"),
        Some(&1)
    );
    let after_rejected_decode = service
        .cuda_paged_kv_snapshot()
        .expect("snapshot")
        .expect("attached");
    assert_eq!(after_rejected_decode.budget.used_bytes, block_bytes * 3);
    assert_eq!(
        after_rejected_decode
            .sequences
            .iter()
            .find(|sequence| sequence.sequence == 1)
            .expect("seq1"),
        &seq1_before
    );
    assert!(after_rejected_decode
        .consistency
        .as_ref()
        .is_some_and(|check| check.ok));

    // Releasing the temporary reservations restores spare capacity (no pending
    // release remains), so the same request is admitted and the subsequent
    // decode executes COW through the real manager/native path.
    assert!(!service
        .cuda_paged_kv_release_block(spare_a)
        .expect("release spare a")
        .deferred);
    assert!(!service
        .cuda_paged_kv_release_block(spare_b)
        .expect("release spare b")
        .deferred);
    let drained = service
        .cuda_paged_kv_wait_pending_releases(std::time::Duration::from_secs(5))
        .expect("wait pending releases");
    assert_eq!(drained.pending, 0);
    let restored = service
        .cuda_paged_kv_snapshot()
        .expect("snapshot")
        .expect("attached");
    assert_eq!(restored.budget.used_bytes, block_bytes);
    assert_eq!(restored.budget.available_bytes, block_bytes * 2);

    let reaccepted = service.cuda_paged_kv_preflight(
        &GpuPagedKvAdmissionRequest::DecodeSequence {
            sequence: 1,
            continuation_tokens: 1,
            device_selector: None,
        },
    );
    assert!(reaccepted.accepted, "{reaccepted:?}");
    assert_eq!(reaccepted.cow_blocks_required, 1);
    assert_eq!(reaccepted.new_blocks_required, 1);
    let decoded = service
        .cuda_paged_kv_decode_sequence(1, &[token])
        .expect("COW-aware admitted decode must succeed");
    assert!(!decoded.last_logits.is_empty());
    assert_ne!(decoded.block_ids, seq0_blocks);
    let after_decode = service
        .cuda_paged_kv_snapshot()
        .expect("snapshot")
        .expect("attached");
    assert_eq!(after_decode.budget.used_bytes, block_bytes * 2);
    assert!(after_decode
        .consistency
        .as_ref()
        .is_some_and(|check| check.ok));
    assert!(after_decode.blocks.iter().all(|block| !block.shared));
    assert_eq!(
        after_decode
            .sequences
            .iter()
            .find(|sequence| sequence.sequence == 0)
            .expect("seq0")
            .managed_block_ids,
        seq0_blocks
    );
    assert_eq!(
        after_decode
            .sequences
            .iter()
            .find(|sequence| sequence.sequence == 1)
            .expect("seq1")
            .managed_block_ids,
        decoded.block_ids
    );
    assert!(after_decode.counters.cow_preparations_total >= 1);
    assert!(after_decode.counters.cow_blocks_copied_total >= 1);
    assert!(after_decode.counters.cow_bytes_copied_total >= block_bytes);
    let admission = service.cuda_paged_kv_admission_snapshot();
    assert_eq!(admission.requests_total, 3);
    assert_eq!(admission.accepted_total, 2);
    assert_eq!(admission.rejected_total, 1);
    assert_eq!(admission.boundary_rejections_total, 0);

    let finish0 = service
        .cuda_paged_kv_finish_sequence(0)
        .expect("finish seq0");
    let finish1 = service
        .cuda_paged_kv_finish_sequence(1)
        .expect("finish seq1");
    assert_eq!(finish0.shared_blocks_retained, 0);
    assert_eq!(finish1.shared_blocks_retained, 0);
    let cleanup = service
        .cuda_paged_kv_cleanup()
        .expect("cleanup")
        .expect("cleanup report");
    assert!(cleanup.complete, "{:?}", cleanup.errors);
    assert_eq!(cleanup.budget_after.used_bytes, 0);
    service.unload();
    drop(service);
}
