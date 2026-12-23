//! Real CUDA paged-KV integration, negative, lifecycle and fixture validation.
//!
//! Opt-in GPU tests:
//!   FORGE_TEST_MODEL=/path/to/qwen2.5-1.5b-instruct-q4_0.gguf \
//!     cargo test -p ramforge-runtime --test cuda_paged_kv_real -- --ignored --nocapture --test-threads=1
//! Optional tiny fixture:
//!   FORGE_TINY_QWEN2MOE=/path/to/tiny-qwen2moe.gguf ...

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use forge_core::{GpuMemoryAccess, GpuPagedKvBlockDescriptor, GpuPagedKvLayout};
use ramforge_runtime::{
    cuda_paged_kv_benchmark_plan, cuda_paged_kv_benchmark_plan_with_sequence_max,
    evaluate_gpu_paged_kv_admission, inspect_cuda_paged_kv_readiness, layout_for_model,
    orchestrate_paged_kv_cleanup, run_cuda_paged_kv_benchmark, run_cuda_paged_kv_m2_benchmark,
    CudaPagedKvAttachment, CudaPagedKvBenchmarkInput, CudaPagedKvConfig, CudaPagedKvError,
    CudaPagedKvEvictionPolicy, CudaPagedKvManager, DeviceMemoryBudget, DeviceRegistry,
    DeviceSelection, ExecutionConfig, FlashAttentionMode, ForgeCoreContextOptions,
    ForgeCoreModel, ForgeCoreModelOptions, GenerationOptions, GpuAdmissionContext,
    GpuAdmissionRejectionCode, GpuCapabilityAssessment, GpuCleanupStage, GpuOperationalState,
    GpuOperationalTracker, GpuPagedKvAdmissionRequest, InferenceService, KvCacheType,
    R12CapabilityState, R12GpuRuntime, ServiceError, SharedMemoryBudget,
};

fn model_path() -> Option<PathBuf> {
    let value = std::env::var_os("FORGE_PAGED_KV_MODEL")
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
        .expect("plan for block bytes");
    let arch = plan.architecture.as_ref().expect("architecture");
    let layers = arch.layer_count.expect("layers") as u32;
    let heads = arch.head_count.expect("heads") as u32;
    let heads_kv = arch.head_count_kv.expect("kv heads") as u32;
    let embd = arch.embedding_length.expect("embedding") as u32;
    let head_dim = embd / heads;
    let layout = GpuPagedKvLayout {
        n_layer: layers,
        n_head: heads,
        n_head_kv: heads_kv,
        head_dim_k: head_dim,
        head_dim_v: head_dim,
        block_tokens: input.block_tokens,
        dtype_k: forge_core::DType::F16,
        dtype_v: forge_core::DType::F16,
    };
    let derived = layout.validate().expect("layout validate");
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
        .expect("paged plan");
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
    let model =
        ForgeCoreModel::load_for_execution_with_options(path, execution, &registry, options)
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
            format!(
                "cuda:{} {}",
                runtime.device().ordinal,
                runtime.device().name
            ),
            capacity,
            if budget_bytes.is_some() {
                0
            } else {
                config.vram_headroom_bytes
            },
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

#[test]
#[ignore = "requires FORGE_TEST_MODEL=<Qwen2.5-1.5B Q4_0 GGUF>, CUDA R12.4 native build and RTX 3050"]
fn cuda_paged_kv_qwen_real_benchmark_passes() {
    let Some(path) = model_path() else {
        eprintln!("SKIP: FORGE_TEST_MODEL/FORGE_PAGED_KV_MODEL not set");
        return;
    };
    let input = benchmark_input(&path);
    let report = run_cuda_paged_kv_benchmark(&input).expect("benchmark");
    assert!(
        report.verification_passed,
        "verification failures: {:?}",
        report.failure_events
    );
    assert!(report.generated_tokens_equal);
    assert!(report.remap.within_1e_5, "{:?}", report.remap);
    assert!(report.corruption.above_1e_2, "{:?}", report.corruption);
    let native = report
        .native_counters_before_cleanup
        .as_ref()
        .expect("native counters");
    assert!(native.native_attention_paged);
    assert!(native.total_block_reads > 0);
    assert!(native.total_token_writes > 0);
    assert!(native.metadata_transfer_bytes > 0);
    assert_eq!(native.registry_copied_bytes, 0);
    let cleanup = report.final_cleanup.as_ref().expect("cleanup");
    assert!(cleanup.complete);
    assert_eq!(cleanup.budget_after.used_bytes, 0);
    assert_eq!(cleanup.blocks_remaining, 0);
    assert_eq!(cleanup.sequences_remaining, 0);
    let runtime = report.runtime_after_probes.as_ref().expect("runtime stats");
    assert_eq!(runtime.stats.current_owned_bytes, 0);
    assert_eq!(runtime.stats.current_registered_bytes, 0);
    assert_eq!(runtime.stats.inflight_operations, 0);
    let probe = report.probe_result.as_ref().expect("probe");
    assert_eq!(probe.state.label(), "supported");
    eprintln!(
        "cuda paged KV Qwen OK: tokens={:?} steps={} remap={:.9} corruption={:.6} reads={} writes={} metadata={} cleanup={} budget_after={}",
        report.paged_generation.token_ids,
        report.step_parity.len(),
        report.remap.max_abs_diff,
        report.corruption.max_abs_diff,
        native.total_block_reads,
        native.total_token_writes,
        native.metadata_transfer_bytes,
        cleanup.complete,
        cleanup.budget_after.used_bytes
    );
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL=<Qwen2.5-1.5B Q4_0 GGUF>, CUDA R12.4 native build and RTX 3050"]
fn cuda_paged_kv_m2_qwen_benchmark_passes() {
    let Some(path) = model_path() else {
        eprintln!("SKIP: FORGE_TEST_MODEL/FORGE_PAGED_KV_MODEL not set");
        return;
    };
    let input = benchmark_input(&path);
    let report = run_cuda_paged_kv_m2_benchmark(
        &input,
        "The capital of Germany is",
        8,
        CudaPagedKvEvictionPolicy::EvictFreeLru,
    )
    .expect("M2 benchmark");
    assert!(
        report.verification_passed,
        "M2 verification failures: {:?}",
        report.failure_events
    );
    assert!(report.multi_sequence.initial_blocks_disjoint);
    assert!(report.multi_sequence.tokens_match_baseline_a);
    assert!(report.multi_sequence.tokens_match_baseline_b);
    assert!(report.multi_sequence.active_consistency_ok);
    assert!(report.completion_and_reuse.reuse_matches_finished_blocks);
    assert!(report.completion_and_reuse.blocks_reused_counter > 0);
    assert!(report.completion_and_reuse.reused_assignment_generations.iter().all(|g| *g >= 2));
    assert_eq!(report.eviction.explicit_eviction.evicted_blocks.len(), 1);
    assert!(report.eviction.consistency_ok);
    assert!(report.cow.capability.supported);
    assert!(report.cow.copy_supported);
    assert!(!report.cow.copy_rejected);
    assert!(report.budget_failure.second_sequence_rejected);
    assert!(report.budget_failure.consistency_after_failure_ok);
    assert!(report.budget_failure.first_sequence_next_token_matches_baseline_a);
    assert!(report.budget_failure.snapshot_after_cancel.clean);
    assert!(report.budget_failure.cleanup_complete);
    let cleanup = report.final_cleanup.as_ref().expect("final cleanup");
    assert!(cleanup.complete, "{:?}", cleanup.errors);
    assert_eq!(cleanup.budget_after.used_bytes, 0);
    assert_eq!(cleanup.blocks_remaining, 0);
    assert_eq!(cleanup.sequences_remaining, 0);
    let native_after = cleanup.native_state_after.as_ref().expect("native after");
    assert_eq!(native_after.registry.copied_bytes, 0);
    assert_eq!(native_after.registry.live_resources, 0);
    assert_eq!(native_after.active_sequences, 0);
    assert!(report.host_budget_attached_empty);
    assert_eq!(report.host_budget_bytes_used, 0);
    assert!(report.device_budget_bytes_used > 0);
    eprintln!(
        "cuda paged KV M2 Qwen OK: tokens_a={:?} tokens_b={:?} reused={:?} reused_counter={} evicted={:?} failure_rejected={} cleanup={}",
        report.multi_sequence.interleaved_tokens_a,
        report.multi_sequence.interleaved_tokens_b,
        report.completion_and_reuse.reused_blocks_a,
        report.completion_and_reuse.blocks_reused_counter,
        report.eviction.explicit_eviction.evicted_blocks,
        report.budget_failure.second_sequence_rejected,
        cleanup.complete
    );
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL=<Qwen2.5-1.5B Q4_0 GGUF>, CUDA R12.4 native build and RTX 3050"]
fn cuda_paged_kv_service_cancellation_failure_and_repeated_lifecycle() {
    let Some(path) = model_path() else {
        eprintln!("SKIP: model not set");
        return;
    };
    let input = benchmark_input(&path);
    let plan = cuda_paged_kv_benchmark_plan(&path, &input, FlashAttentionMode::Disabled, true)
        .expect("paged plan");
    let arch = plan.architecture.as_ref().expect("architecture");
    let layers = arch.layer_count.expect("layers") as u64;
    let heads_kv = arch.head_count_kv.expect("kv heads");
    let heads = arch.head_count.expect("heads");
    let embd = arch.embedding_length.expect("embedding");
    let head_dim = embd / heads;
    let layout = GpuPagedKvLayout {
        n_layer: layers as u32,
        n_head: heads as u32,
        n_head_kv: heads_kv as u32,
        head_dim_k: head_dim as u32,
        head_dim_v: head_dim as u32,
        block_tokens: 3,
        dtype_k: forge_core::DType::F16,
        dtype_v: forge_core::DType::F16,
    };
    let derived = layout.validate().expect("layout");
    let block_bytes = derived.block_bytes_k + derived.block_bytes_v;
    // Budget for exactly two blocks with no headroom: prompt prefill fits, but
    // extending across the page boundary requires a third block and must fail
    // cleanly with zero residual budget/mappings.
    let low_budget_config = CudaPagedKvConfig {
        block_tokens: 3,
        kv_type_k: KvCacheType::F16,
        kv_type_v: KvCacheType::F16,
        vram_budget_bytes: Some(block_bytes * 2),
        vram_headroom_bytes: 0,
        device_selector: Some("cuda:0".to_string()),
            ..CudaPagedKvConfig::default()
    };
    let mut service = InferenceService::new(plan)
        .expect("service")
        .with_cuda_paged_kv(low_budget_config)
        .expect("attach paged KV");
    service.load().expect("load");
    service.create_session().expect("session");
    let error = service
        .generate(
            &GenerationOptions {
                prompt: "The capital of France is".to_string(),
                max_tokens: 4,
                temperature: 0.0,
                top_k: None,
                top_p: None,
            },
            &AtomicBool::new(false),
            |_| Ok(()),
        )
        .expect_err("page extension must fail under two-block budget");
    let message = error.to_string();
    assert!(
        message.contains("budget") || message.contains("Insufficient"),
        "unexpected error: {message}"
    );
    assert_eq!(
        service.status().cuda_paged_kv_last_cleanup_complete,
        Some(true)
    );
    let snapshot = service
        .cuda_paged_kv_snapshot()
        .expect("snapshot")
        .expect("attached");
    assert_eq!(snapshot.budget.used_bytes, 0);
    assert!(snapshot.blocks.is_empty());
    assert!(snapshot.sequences.is_empty());
    assert_eq!(
        snapshot
            .native_state
            .as_ref()
            .map(|state| state.registry.copied_bytes),
        Some(0)
    );
    assert_eq!(
        snapshot
            .native_state
            .as_ref()
            .map(|state| state.registry.live_resources),
        Some(0)
    );

    // Cooperative cancellation between decode steps (after first token) must
    // also clean the sequence and leave the service ready for another run.
    let cancel = AtomicBool::new(false);
    let error = service
        .generate(
            &GenerationOptions {
                prompt: "The capital of France is".to_string(),
                max_tokens: 4,
                temperature: 0.0,
                top_k: None,
                top_p: None,
            },
            &cancel,
            |_piece| {
                cancel.store(true, Ordering::Relaxed);
                Ok(())
            },
        )
        .expect_err("cancellation");
    assert!(matches!(error, ServiceError::Cancelled));
    assert_eq!(
        service.status().cuda_paged_kv_last_cleanup_complete,
        Some(true)
    );
    let status = service.status();
    assert_eq!(status.cuda_paged_kv_budget.expect("budget").used_bytes, 0);
    assert_eq!(service.state(), ramforge_runtime::ServiceState::Ready);

    // One-token paged generation leaves the context usable.
    let report = service
        .generate(
            &GenerationOptions {
                prompt: "The capital of France is".to_string(),
                max_tokens: 1,
                temperature: 0.0,
                top_k: None,
                top_p: None,
            },
            &AtomicBool::new(false),
            |_| Ok(()),
        )
        .expect("one-token paged generation");
    assert_eq!(report.token_ids.len(), 1);
    let runtime_report = service
        .cuda_paged_kv_runtime_report()
        .expect("runtime report")
        .expect("attached runtime");
    assert_eq!(runtime_report.stats.current_owned_bytes, 0);
    assert_eq!(runtime_report.stats.current_registered_bytes, 0);
    assert_eq!(runtime_report.stats.inflight_operations, 0);
    let cleanup = service
        .cuda_paged_kv_cleanup()
        .expect("cleanup")
        .expect("report");
    assert!(cleanup.complete);
    assert_eq!(cleanup.budget_after.used_bytes, 0);
    service.unload();

    // Repeated open/close with a fresh service.
    let mut repeated = InferenceService::new(
        cuda_paged_kv_benchmark_plan(&path, &input, FlashAttentionMode::Disabled, true)
            .expect("plan"),
    )
    .expect("service")
    .with_cuda_paged_kv(CudaPagedKvConfig {
        device_selector: Some("cuda:0".to_string()),
        ..CudaPagedKvConfig::default()
    })
    .expect("config");
    repeated.load().expect("reload");
    repeated.create_session().expect("recreate");
    let report = repeated
        .generate(
            &GenerationOptions {
                prompt: "The capital of France is".to_string(),
                max_tokens: 1,
                temperature: 0.0,
                top_k: None,
                top_p: None,
            },
            &AtomicBool::new(false),
            |_| Ok(()),
        )
        .expect("repeated generation");
    assert_eq!(report.token_ids.len(), 1);
    let cleanup = repeated
        .cuda_paged_kv_cleanup()
        .expect("cleanup")
        .expect("cleanup report");
    assert!(cleanup.complete);
    repeated.unload();
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL=<Qwen2.5-1.5B Q4_0 GGUF>, CUDA R12.4 native build and RTX 3050"]
fn cuda_paged_kv_manager_negative_tables_leases_and_cleanup() {
    let Some(path) = model_path() else {
        eprintln!("SKIP: model not set");
        return;
    };
    let input = benchmark_input(&path);
    let (_model, mut session, runtime, mut manager) =
        build_direct_session_and_manager(&path, &input, 4, None);
    let derived = manager.derived();

    // Allocate and bind a normal sequence.
    let block = manager
        .allocate_block(&mut session)
        .expect("allocate block");
    manager
        .bind_new_sequence(&mut session, 0, &[block], 0)
        .expect("bind sequence 0");

    // Stale generation rejection (native).
    let stale = session
        .gpu_paged_kv_bind_sequence(0, 2, 0, &[block], 0)
        .expect_err("stale expected generation must fail");
    let stale_text = stale.to_string().to_ascii_lowercase();
    assert!(
        stale_text.contains("stale") || stale_text.contains("generation"),
        "unexpected stale error: {stale_text}"
    );

    // Missing block rejection.
    assert!(session
        .gpu_paged_kv_bind_sequence(1, 1, 0, &[999_999], 0)
        .is_err());

    // Duplicate block rejection.
    let block2 = manager
        .allocate_block(&mut session)
        .expect("allocate block 2");
    assert!(session
        .gpu_paged_kv_bind_sequence(1, 1, 0, &[block2, block2], 0)
        .is_err());

    // Overflow/committed-token rejection.
    let overflow = manager
        .bind_new_sequence(&mut session, 2, &[block2], 4)
        .expect_err("committed tokens above capacity must fail");
    assert!(matches!(overflow, CudaPagedKvError::InvalidSequence(_)));

    // Mapped-block release returns Busy (manager policy and native Busy).
    let mapped_error = manager
        .release_block(&mut session, block)
        .expect_err("mapped release must fail");
    assert!(matches!(mapped_error, CudaPagedKvError::Busy(_)));
    let observation = manager
        .native_block_observation(&session, block)
        .expect("block observation");
    let native_busy = session
        .gpu_paged_kv_release_block(observation.resource_id, observation.resource_generation)
        .expect_err("native mapped release must be busy");
    assert!(
        native_busy
            .to_string()
            .to_ascii_lowercase()
            .contains("busy"),
        "unexpected native mapped release error: {native_busy}"
    );

    // Shared mutable block write rejection: bind a second sequence directly to
    // the same physical block and try to decode (native COW rejection).
    session
        .gpu_paged_kv_bind_sequence(1, 1, 0, &[block], 0)
        .expect("bind shared block to sequence 1");
    let shared_error = session
        .decode_sequence_tokens(&[1], 0, 1)
        .expect_err("shared mutable block decode must require COW");
    let shared_text = shared_error.to_string().to_ascii_lowercase();
    assert!(
        !shared_text.is_empty(),
        "shared mutable block write must be rejected with a non-empty error"
    );
    // Native may report the COW/shared rejection as a memory-slot rejection
    // (the public contract in forgeCORE R12.4 tests only requires rejection).
    assert!(
        shared_text.contains("cow")
            || shared_text.contains("copy-on-write")
            || shared_text.contains("shared")
            || shared_text.contains("kv slot")
            || shared_text.contains("decode"),
        "unexpected shared block error: {shared_text}"
    );
    session
        .gpu_paged_kv_unbind_sequence(1, 1)
        .expect("unbind shared sequence");

    // Immutable block write rejection via a directly registered block.
    let owner_k = runtime
        .runtime()
        .allocate_device(runtime.device_id(), derived.block_bytes_k)
        .expect("immutable K owner");
    let owner_v = runtime
        .runtime()
        .allocate_device(runtime.device_id(), derived.block_bytes_v)
        .expect("immutable V owner");
    let view_k = owner_k
        .device_view(0, derived.block_bytes_k, GpuMemoryAccess::ReadWrite)
        .expect("K view");
    let view_v = owner_v
        .device_view(0, derived.block_bytes_v, GpuMemoryAccess::ReadWrite)
        .expect("V view");
    session
        .gpu_paged_kv_register_block(
            view_k,
            view_v,
            GpuPagedKvBlockDescriptor::new(9001, 1, 9001, 1, true),
        )
        .expect("register immutable block");
    session
        .gpu_paged_kv_bind_sequence(1, 1, 0, &[9001], 0)
        .expect("bind immutable sequence");
    let immutable_error = session
        .decode_sequence_tokens(&[1], 0, 1)
        .expect_err("immutable block decode must be rejected");
    let immutable_text = immutable_error.to_string().to_ascii_lowercase();
    assert!(
        immutable_text.contains("immutable")
            || immutable_text.contains("copy-on-write")
            || immutable_text.contains("kv slot")
            || immutable_text.contains("decode"),
        "unexpected immutable block error: {immutable_text}"
    );
    session
        .gpu_paged_kv_unbind_sequence(1, 1)
        .expect("unbind immutable");
    session
        .gpu_paged_kv_release_block(9001, 1)
        .expect("release immutable block");
    drop(owner_k);
    drop(owner_v);

    // Operation lease defers physical release and keeps VRAM charged until the
    // native resource is actually gone.
    let lease_block = manager
        .allocate_block(&mut session)
        .expect("allocate lease block");
    let read_lease = manager
        .acquire_read_lease(&session, lease_block)
        .expect("read lease");
    let second_read_lease = manager
        .acquire_read_lease(&session, lease_block)
        .expect("second shared read lease");
    let write_conflict = manager
        .acquire_write_lease(&session, lease_block)
        .expect_err("exclusive write lease must conflict with active readers");
    assert!(matches!(write_conflict, CudaPagedKvError::Busy(_)));
    drop(read_lease);
    drop(second_read_lease);
    let write_lease = manager
        .acquire_write_lease(&session, lease_block)
        .expect("write lease after readers dropped");
    drop(write_lease);
    let operation_lease = manager
        .acquire_operation_lease(&session, &[lease_block])
        .expect("operation lease");
    let release = manager
        .release_block(&mut session, lease_block)
        .expect("release under lease");
    assert!(release.deferred, "release under operation lease must defer");
    let pending_budget = manager.budget().snapshot().expect("budget");
    assert!(pending_budget.pending_release_bytes > 0);
    assert!(pending_budget.used_bytes > 0);
    drop(operation_lease);
    let drained = manager
        .drain_pending_releases(&mut session)
        .expect("drain.");
    assert_eq!(drained, 1);
    let after_drain = manager.budget().snapshot().expect("budget");
    assert_eq!(after_drain.pending_release_bytes, 0);

    // Final cleanup releases all remaining blocks/sequences and zeroes budget.
    let cleanup = manager.cleanup(&mut session).expect("cleanup");
    assert!(cleanup.complete, "cleanup incomplete: {:?}", cleanup.errors);
    assert_eq!(cleanup.blocks_remaining, 0);
    assert_eq!(cleanup.sequences_remaining, 0);
    assert_eq!(cleanup.budget_after.used_bytes, 0);
    assert!(cleanup.budget_accounting_ok);
    let state = session.gpu_paged_kv_state().expect("native state");
    assert_eq!(state.registered_blocks, 0);
    assert_eq!(state.mapped_blocks, 0);
    assert_eq!(state.active_sequences, 0);
    assert_eq!(state.registry.copied_bytes, 0);
    assert_eq!(state.registry.live_resources, 0);
    drop(session);
    drop(_model);
    let stats = runtime.runtime().stats().expect("runtime stats");
    assert_eq!(stats.current_owned_bytes, 0);
    assert_eq!(stats.current_registered_bytes, 0);
    assert_eq!(stats.inflight_operations, 0);
    runtime.shutdown().expect("runtime shutdown");
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL=<Qwen2.5-1.5B Q4_0 GGUF>, CUDA R12.4 native build and RTX 3050"]
fn cuda_paged_kv_manager_reuse_lru_quiescence_and_deferred_release() {
    let Some(path) = model_path() else {
        eprintln!("SKIP: model not set");
        return;
    };
    let input = benchmark_input(&path);
    let (_model, mut session, runtime, manager) =
        build_direct_session_and_manager(&path, &input, 4, None);
    let mut manager = manager.with_policy(2, CudaPagedKvEvictionPolicy::EvictFreeLru);
    let block_bytes = manager
        .derived()
        .block_bytes_k
        .saturating_add(manager.derived().block_bytes_v);

    // Three concurrent independent sequences own distinct blocks.
    let seq0 = manager.create_sequence(&mut session, 0, 1, 0).expect("seq0");
    let seq1 = manager.create_sequence(&mut session, 1, 1, 0).expect("seq1");
    let seq2 = manager.create_sequence(&mut session, 2, 1, 0).expect("seq2");
    let b0 = seq0.managed_block_ids[0];
    let b1 = seq1.managed_block_ids[0];
    let b2 = seq2.managed_block_ids[0];
    assert_eq!(BTreeSet::from([b0, b1, b2]).len(), 3, "blocks must be unique");
    let snapshot = manager.snapshot(Some(&session)).expect("active snapshot");
    assert_eq!(snapshot.pool_counts.active_sequences, 3);
    assert_eq!(snapshot.pool_counts.mapped_blocks, 3);
    assert_eq!(snapshot.blocks.len(), 3);
    for block in &snapshot.blocks {
        assert_eq!(block.state, "mapped");
        assert_eq!(block.owner_k_view_count, Some(1));
        assert_eq!(block.owner_v_view_count, Some(1));
    }

    // Finishing seq0 and seq1 populates the bounded free pool (2 blocks).
    let r0 = manager
        .unbind_sequence_to_pool(&mut session, 0)
        .expect("finish seq0");
    assert_eq!(r0.free_blocks_after, 1);
    let r1 = manager
        .unbind_sequence_to_pool(&mut session, 1)
        .expect("finish seq1");
    assert_eq!(r1.free_blocks_after, 2);
    assert_eq!(r1.blocks_evicted, 0);

    // Finishing seq2 exceeds max_free_blocks=2: deterministic LRU trim must
    // physically evict the oldest free block (b0, unbound first).
    let r2 = manager
        .unbind_sequence_to_pool(&mut session, 2)
        .expect("finish seq2");
    assert_eq!(r2.blocks_evicted, 1);
    assert_eq!(r2.pending_releases, 0);
    assert_eq!(r2.free_blocks_after, 2);
    let snapshot = manager.snapshot(Some(&session)).expect("trim snapshot");
    assert!(snapshot.blocks.iter().all(|block| block.block_id != b0));
    let free_ids = snapshot
        .blocks
        .iter()
        .filter(|block| block.state == "free")
        .map(|block| block.block_id)
        .collect::<Vec<_>>();
    assert_eq!(free_ids, vec![b1, b2]);
    assert!(snapshot.blocks.iter().all(|block| block.reusable));
    assert_eq!(snapshot.counters.blocks_evicted_total, 1);
    assert_eq!(snapshot.budget.used_bytes, block_bytes * 2);
    assert!(snapshot.consistency.as_ref().is_some_and(|check| check.ok));

    // Explicit LRU eviction picks b1 next and leaves b2.
    let eviction = manager
        .evict_free_blocks(&mut session, Some(1))
        .expect("explicit eviction");
    assert_eq!(eviction.evicted_blocks, vec![b1]);
    assert_eq!(eviction.free_blocks_after, 1);
    assert_eq!(eviction.bytes_finalized, block_bytes);
    assert!(eviction.pending_releases.is_empty());
    let snapshot = manager.snapshot(Some(&session)).expect("post-evict");
    assert_eq!(snapshot.blocks.len(), 1);
    assert_eq!(snapshot.blocks[0].block_id, b2);
    assert_eq!(snapshot.budget.used_bytes, block_bytes);

    // Reuse of b2 increments assignment generation (ABA guard) and does not
    // allocate new VRAM.
    let seq3 = manager.create_sequence(&mut session, 0, 1, 0).expect("seq3 reuse");
    assert_eq!(seq3.managed_block_ids, vec![b2]);
    let snapshot = manager.snapshot(Some(&session)).expect("reuse snapshot");
    let reused = snapshot
        .blocks
        .iter()
        .find(|block| block.block_id == b2)
        .expect("reused block");
    assert_eq!(reused.state, "mapped");
    assert_eq!(reused.sequence, Some(0));
    assert_eq!(reused.assignment_generation, 2);
    assert!(reused.ever_mapped);
    assert_eq!(snapshot.counters.blocks_reused_total, 1);
    assert_eq!(snapshot.budget.used_bytes, block_bytes);
    assert!(snapshot.consistency.as_ref().is_some_and(|check| check.ok));
    manager
        .unbind_sequence_to_pool(&mut session, 0)
        .expect("finish seq3");

    // A free block under a native read lease must not be reused or evicted.
    let read_lease = manager
        .acquire_read_lease(&session, b2)
        .expect("read lease on free block");
    let fresh = manager
        .allocate_block(&mut session)
        .expect("allocation skips leased free block");
    assert_ne!(fresh, b2);
    let snapshot = manager.snapshot(Some(&session)).expect("blocked reuse");
    assert!(snapshot.counters.reuse_rejections_total >= 1);
    assert!(snapshot
        .counters
        .last_reuse_rejection
        .as_ref()
        .is_some_and(|reason| reason.contains("lease")));
    manager
        .release_block(&mut session, fresh)
        .expect("release fresh block");
    drop(read_lease);
    let reused = manager
        .allocate_block(&mut session)
        .expect("reuse after lease release");
    assert_eq!(reused, b2);

    // Deferred release stays charged until the native operation lease drops
    // and the owner view_count reaches zero; drain never frees early.
    let operation_lease = manager
        .acquire_operation_lease(&session, &[b2])
        .expect("operation lease");
    let deferred = manager
        .release_block(&mut session, b2)
        .expect("deferred release");
    assert!(deferred.deferred);
    let pending_snapshot = manager.snapshot(Some(&session)).expect("pending snapshot");
    let pending = pending_snapshot
        .blocks
        .iter()
        .find(|block| block.block_id == b2)
        .expect("pending block");
    assert_eq!(pending.state, "pending-release");
    assert!(!pending.reusable);
    assert_eq!(pending.owner_k_view_count, Some(1));
    assert_eq!(pending.owner_v_view_count, Some(1));
    assert_eq!(pending_snapshot.budget.pending_release_bytes, block_bytes);
    assert_eq!(pending_snapshot.budget.used_bytes, block_bytes);
    assert_eq!(
        manager
            .drain_pending_releases(&mut session)
            .expect("drain under lease"),
        0,
        "pending release must not finalize while lease is alive"
    );
    assert_eq!(
        manager.snapshot(Some(&session)).expect("still pending").budget.used_bytes,
        block_bytes
    );
    // Dropping the lease removes the native payload views but the manager
    // still holds the pending record/budget until drain finalizes it.
    drop(operation_lease);
    let after_lease = manager.snapshot(Some(&session)).expect("after lease drop");
    let pending = after_lease
        .blocks
        .iter()
        .find(|block| block.block_id == b2)
        .expect("pending remains");
    assert_eq!(pending.owner_k_view_count, Some(0));
    assert_eq!(pending.owner_v_view_count, Some(0));
    assert_eq!(after_lease.budget.used_bytes, block_bytes);
    assert_eq!(
        manager
            .drain_pending_releases(&mut session)
            .expect("drain after lease drop"),
        1
    );
    let drained = manager.snapshot(Some(&session)).expect("drained snapshot");
    assert!(drained.blocks.is_empty());
    assert_eq!(drained.budget.used_bytes, 0);
    assert_eq!(drained.budget.pending_release_bytes, 0);
    assert!(drained.clean);

    // forgeCORE R14 advertises native D2D copy/COW support; dedicated M3
    // tests exercise the actual copy/fork/COW paths.
    let capability = manager.cow_capability();
    assert!(capability.supported);
    assert!(capability.reason.contains("D2D"));

    let cleanup = manager.cleanup(&mut session).expect("cleanup");
    assert!(cleanup.complete, "{:?}", cleanup.errors);
    assert_eq!(cleanup.budget_after.used_bytes, 0);
    assert!(cleanup.budget_accounting_ok);
    let state = session.gpu_paged_kv_state().expect("native state");
    assert_eq!(state.registered_blocks, 0);
    assert_eq!(state.active_sequences, 0);
    assert_eq!(state.registry.live_resources, 0);
    drop(session);
    drop(_model);
    let stats = runtime.runtime().stats().expect("runtime stats");
    assert_eq!(stats.current_owned_bytes, 0);
    assert_eq!(stats.current_registered_bytes, 0);
    runtime.shutdown().expect("runtime shutdown");
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL=<Qwen2.5-1.5B Q4_0 GGUF>, CUDA R12.4 native build and RTX 3050"]
fn cuda_paged_kv_manager_partial_failure_and_low_budget_rollback() {
    let Some(path) = model_path() else {
        eprintln!("SKIP: model not set");
        return;
    };
    let input = benchmark_input(&path);
    let block_bytes = paged_block_bytes(&path, &input);
    let (_model, mut session, runtime, manager) = build_direct_session_and_manager(
        &path,
        &input,
        3,
        Some(block_bytes * 2),
    );
    let mut manager = manager.with_policy(1, CudaPagedKvEvictionPolicy::EvictFreeLru);
    let seq0 = manager.create_sequence(&mut session, 0, 1, 0).expect("seq0");
    let b0 = seq0.managed_block_ids[0];
    assert_eq!(manager.budget().snapshot().unwrap().used_bytes, block_bytes);

    // Mutable ownership is exclusive: a second sequence cannot bind a block
    // already owned by sequence 0, duplicate tables are rejected, and an
    // out-of-range native sequence slot is rejected before allocation.
    assert!(matches!(
        manager.bind_new_sequence(&mut session, 1, &[b0], 0),
        Err(CudaPagedKvError::BlockInUse(_))
    ));
    let reserved = manager
        .allocate_block(&mut session)
        .expect("reserved block for duplicate-table rejection");
    assert!(matches!(
        manager.bind_new_sequence(&mut session, 1, &[reserved, reserved], 0),
        Err(CudaPagedKvError::InvalidSequence(_))
    ));
    manager
        .release_block(&mut session, reserved)
        .expect("release reserved block");
    assert_eq!(manager.budget().snapshot().unwrap().used_bytes, block_bytes);
    assert!(matches!(
        manager.create_sequence(&mut session, 9, 1, 0),
        Err(CudaPagedKvError::InvalidSequence(_))
    ));

    // Sequence 1 needs two blocks but only one block of capacity remains.
    // Partial allocation must roll back cleanly and leave sequence 0 valid.
    let error = manager
        .create_sequence(&mut session, 1, 4, 0)
        .expect_err("second sequence must fail under two-block budget");
    assert!(matches!(error, CudaPagedKvError::Budget(_)), "{error}");
    let snapshot = manager.snapshot(Some(&session)).expect("rollback snapshot");
    assert_eq!(snapshot.sequences.len(), 1);
    assert_eq!(snapshot.sequences[0].sequence, 0);
    assert_eq!(snapshot.blocks.len(), 1);
    assert_eq!(snapshot.blocks[0].block_id, b0);
    assert_eq!(snapshot.blocks[0].sequence, Some(0));
    assert_eq!(snapshot.budget.used_bytes, block_bytes);
    assert_eq!(snapshot.budget.reserved_bytes, 0);
    assert_eq!(snapshot.budget.pending_release_bytes, 0);
    assert!(snapshot.counters.budget_rejections_total >= 1);
    assert!(snapshot.counters.last_allocation_rejection.is_some());
    assert!(snapshot.consistency.as_ref().is_some_and(|check| check.ok));
    // Sequence 0 remains decodable after the failed sibling allocation.
    let logits = session
        .decode_sequence_tokens(&[1], 0, 0)
        .expect("seq0 still decodes");
    assert!(!logits.values().is_empty());
    session.synchronize();
    manager
        .note_committed_tokens(0, 1)
        .expect("note seq0 token");
    let consistency = manager.verify_consistency(&session).expect("consistency");
    assert!(consistency.ok, "{:?}", consistency.issues);

    // Invalid same-block copy request is rejected explicitly.
    assert!(matches!(
        manager.copy_block_for_cow(&mut session, b0, b0),
        Err(CudaPagedKvError::InvalidConfiguration(_))
    ));

    let cleanup = manager.cleanup(&mut session).expect("cleanup");
    assert!(cleanup.complete, "{:?}", cleanup.errors);
    assert_eq!(cleanup.budget_after.used_bytes, 0);
    drop(session);
    drop(_model);
    let stats = runtime.runtime().stats().expect("runtime stats");
    assert_eq!(stats.current_owned_bytes, 0);
    assert_eq!(stats.current_registered_bytes, 0);
    assert_eq!(stats.inflight_operations, 0);
    runtime.shutdown().expect("runtime shutdown");
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL=<Qwen2.5-1.5B Q4_0 GGUF>, CUDA R12.4 native build and RTX 3050"]
fn cuda_paged_kv_service_multisequence_reuse_cancel_and_budget_failure() {
    let Some(path) = model_path() else {
        eprintln!("SKIP: model not set");
        return;
    };
    let input = benchmark_input(&path);
    let prompt_a = "The capital of France is";
    let prompt_b = "The capital of Germany is";
    let max_tokens = 4;

    // Contiguous single-sequence baselines for both prompts (real service).
    let baseline_plan =
        cuda_paged_kv_benchmark_plan(&path, &input, FlashAttentionMode::Disabled, false)
            .expect("baseline plan");
    let mut baseline = InferenceService::new(baseline_plan).expect("baseline service");
    baseline.load().expect("baseline load");
    baseline.create_session().expect("baseline session");
    let baseline_a = baseline
        .generate(
            &GenerationOptions {
                prompt: prompt_a.to_string(),
                max_tokens: max_tokens + 1,
                temperature: 0.0,
                top_k: None,
                top_p: None,
            },
            &AtomicBool::new(false),
            |_| Ok(()),
        )
        .expect("baseline A")
        .token_ids;
    let baseline_b = baseline
        .generate(
            &GenerationOptions {
                prompt: prompt_b.to_string(),
                max_tokens: max_tokens + 1,
                temperature: 0.0,
                top_k: None,
                top_p: None,
            },
            &AtomicBool::new(false),
            |_| Ok(()),
        )
        .expect("baseline B")
        .token_ids;
    assert_eq!(baseline_a.len(), max_tokens as usize + 1, "A={baseline_a:?}");
    assert_eq!(baseline_b.len(), max_tokens as usize + 1, "B={baseline_b:?}");
    baseline.unload();
    drop(baseline);

    let plan = cuda_paged_kv_benchmark_plan_with_sequence_max(
        &path,
        &input,
        FlashAttentionMode::Disabled,
        true,
        2,
    )
    .expect("multi-sequence paged plan");
    let config = CudaPagedKvConfig {
        block_tokens: input.block_tokens,
        kv_type_k: input.kv_type,
        kv_type_v: input.kv_type,
        vram_budget_bytes: None,
        vram_headroom_bytes: input.vram_headroom_bytes,
        device_selector: input.device_selector.clone(),
        max_free_blocks: 6,
        eviction_policy: CudaPagedKvEvictionPolicy::EvictFreeLru,
    };
    let host_budget = Arc::new(SharedMemoryBudget::new(4096).expect("host budget"));
    host_budget
        .allocate("kv:host:evidence", 1024)
        .expect("host charge");
    let mut service = InferenceService::new(plan)
        .expect("service")
        .with_cuda_paged_kv(config)
        .expect("attach paged KV")
        .with_cuda_paged_kv_host_budget(host_budget.clone());
    service.load().expect("load");
    service.create_session().expect("session");

    let reply0 = service
        .cuda_paged_kv_begin_sequence_prompt(prompt_a, None, None)
        .expect("begin seq0");
    let reply1 = service
        .cuda_paged_kv_begin_sequence_prompt(prompt_b, None, None)
        .expect("begin seq1");
    assert_eq!(reply0.sequence, 0);
    assert_eq!(reply1.sequence, 1);
    let a_blocks = reply0.block_ids.clone();
    let b_blocks = reply1.block_ids.clone();
    assert!(!a_blocks.is_empty() && !b_blocks.is_empty());
    let a_set = a_blocks.iter().copied().collect::<BTreeSet<_>>();
    let b_set = b_blocks.iter().copied().collect::<BTreeSet<_>>();
    assert!(a_set.is_disjoint(&b_set), "sequences must not share blocks");

    let snapshot = service
        .cuda_paged_kv_snapshot()
        .expect("snapshot")
        .expect("attached");
    assert_eq!(snapshot.pool_counts.active_sequences, 2);
    assert_eq!(
        snapshot.pool_counts.mapped_blocks,
        (a_blocks.len() + b_blocks.len()) as u32
    );
    assert_eq!(snapshot.pool_counts.free_blocks, 0);
    assert_eq!(snapshot.budget.used_bytes, snapshot.budget.committed_bytes);
    assert!(snapshot.consistency.as_ref().is_some_and(|check| check.ok));
    let native_sequences = snapshot
        .sequences
        .iter()
        .map(|sequence| sequence.sequence)
        .collect::<Vec<_>>();
    assert_eq!(native_sequences, vec![0, 1]);
    for sequence in &snapshot.sequences {
        assert!(!sequence.logical_mapping.is_empty());
        assert!(sequence
            .logical_mapping
            .iter()
            .all(|binding| binding.assignment_generation >= 1));
        assert_eq!(sequence.native_generation, Some(1));
    }
    let combined = service
        .cuda_paged_kv_combined_budget()
        .expect("combined")
        .expect("combined budget");
    assert!(combined.host.attached);
    assert_eq!(combined.host.snapshot.as_ref().unwrap().used_bytes, 1024);
    assert_eq!(combined.devices.len(), 1);
    assert_eq!(
        combined.devices[0].snapshot.used_bytes,
        snapshot.budget.used_bytes
    );
    assert!(!combined.native_model_context_allocations_included);
    let status = service.status();
    assert_eq!(
        status
            .cuda_paged_kv_pool_counts
            .as_ref()
            .map(|counts| counts.active_sequences),
        Some(2)
    );
    assert_eq!(status.cuda_paged_kv_pending_release_bytes, 0);
    assert_eq!(status.cuda_paged_kv_clean, Some(false));
    let diagnostics = service
        .cuda_paged_kv_diagnostics()
        .expect("diagnostics")
        .expect("diagnostics attachment");
    assert!(diagnostics.paged_kv.is_some());
    assert!(diagnostics.combined_budget.is_some());
    assert!(diagnostics.cow_capability.is_some_and(|cow| cow.supported));

    // Interleave independent greedy decodes for the two sequences.
    let mut logits_a = reply0.last_logits.clone();
    let mut logits_b = reply1.last_logits.clone();
    let mut tokens_a = Vec::new();
    let mut tokens_b = Vec::new();
    for step in 0..max_tokens as usize {
        let token_a = argmax_u32(&logits_a);
        let token_b = argmax_u32(&logits_b);
        tokens_a.push(token_a);
        tokens_b.push(token_b);
        if step + 1 < max_tokens as usize {
            let next_a = service
                .cuda_paged_kv_decode_sequence(0, &[token_a])
                .expect("decode seq0");
            let next_b = service
                .cuda_paged_kv_decode_sequence(1, &[token_b])
                .expect("decode seq1");
            logits_a = next_a.last_logits;
            logits_b = next_b.last_logits;
        }
    }
    assert_eq!(tokens_a, baseline_a[..max_tokens as usize], "sequence 0 must be isolated and exact");
    assert_eq!(tokens_b, baseline_b[..max_tokens as usize], "sequence 1 must be isolated and exact");
    let snapshot = service
        .cuda_paged_kv_snapshot()
        .expect("snapshot")
        .expect("attached");
    assert_eq!(snapshot.pool_counts.active_sequences, 2);
    assert!(snapshot.consistency.as_ref().is_some_and(|check| check.ok));
    let a_final_blocks = snapshot
        .sequences
        .iter()
        .find(|sequence| sequence.sequence == 0)
        .expect("seq0 snapshot")
        .managed_block_ids
        .clone();
    let b_final_blocks = snapshot
        .sequences
        .iter()
        .find(|sequence| sequence.sequence == 1)
        .expect("seq1 snapshot")
        .managed_block_ids
        .clone();
    let a_final_set = a_final_blocks.iter().copied().collect::<BTreeSet<_>>();
    let b_final_set = b_final_blocks.iter().copied().collect::<BTreeSet<_>>();
    assert!(!a_final_set.is_empty() && a_final_set.is_disjoint(&b_final_set));
    let total_blocks_before_finish = (a_final_blocks.len() + b_final_blocks.len()) as u64;

    // Finish seq0 into the reuse pool; seq1 remains mapped and untouched.
    let release0 = service
        .cuda_paged_kv_finish_sequence(0)
        .expect("finish seq0");
    assert_eq!(release0.sequence, 0);
    assert_eq!(release0.pending_releases, 0);
    assert_eq!(release0.free_blocks_after as usize, a_final_blocks.len());
    let snapshot = service
        .cuda_paged_kv_snapshot()
        .expect("snapshot")
        .expect("attached");
    assert_eq!(snapshot.pool_counts.active_sequences, 1);
    assert_eq!(snapshot.sequences[0].sequence, 1);
    let mut still_b = BTreeSet::new();
    for block in &snapshot.blocks {
        if block.sequence == Some(1) {
            still_b.insert(block.block_id);
        }
    }
    assert_eq!(still_b, b_final_set);
    for block in snapshot
        .blocks
        .iter()
        .filter(|block| a_final_set.contains(&block.block_id))
    {
        assert_eq!(block.state, "free");
        assert!(block.reusable);
    }
    assert_eq!(
        snapshot.budget.used_bytes,
        total_blocks_before_finish * snapshot.layout.total_block_bytes
    );
    assert!(snapshot.consistency.as_ref().is_some_and(|check| check.ok));

    // A new independent sequence reuses seq0's freed physical blocks. The
    // expected capacity requests the same number of blocks as seq0 grew to.
    let expected_reuse_tokens = (a_final_blocks.len() as u32) * input.block_tokens;
    let reply2 = service
        .cuda_paged_kv_begin_sequence_prompt(prompt_a, None, Some(expected_reuse_tokens))
        .expect("begin seq2 reusing blocks");
    assert_eq!(reply2.sequence, 0, "lowest free native sequence slot");
    let reused_set = reply2.block_ids.iter().copied().collect::<BTreeSet<_>>();
    assert_eq!(reused_set, a_final_set, "free pool should provide seq0 blocks");
    assert!(reused_set.is_disjoint(&b_final_set));
    let snapshot = service
        .cuda_paged_kv_snapshot()
        .expect("snapshot")
        .expect("attached");
    assert!(snapshot.counters.blocks_reused_total >= a_final_blocks.len() as u64);
    assert_eq!(snapshot.pool_counts.free_blocks, 0);
    for sequence in &snapshot.sequences {
        if sequence.sequence == 0 {
            assert!(sequence
                .logical_mapping
                .iter()
                .all(|binding| binding.assignment_generation >= 2));
        }
    }
    let next_a = service
        .cuda_paged_kv_decode_sequence(0, &[argmax_u32(&reply2.last_logits)])
        .expect("reused seq decodes");
    assert_eq!(argmax_u32(&next_a.last_logits), baseline_a[1]);
    let next_b = service
        .cuda_paged_kv_decode_sequence(1, &[argmax_u32(&logits_b)])
        .expect("seq1 still decodes after sibling reuse");
    assert_eq!(argmax_u32(&next_b.last_logits), baseline_b[max_tokens as usize]);

    // Cancel seq1: its blocks are physically released; reused seq0 remains.
    let cancel1 = service
        .cuda_paged_kv_cancel_sequence(1)
        .expect("cancel seq1");
    assert!(cancel1.blocks_released > 0);
    let snapshot = service
        .cuda_paged_kv_snapshot()
        .expect("snapshot")
        .expect("attached");
    assert_eq!(snapshot.pool_counts.active_sequences, 1);
    assert_eq!(snapshot.sequences[0].sequence, 0);
    assert!(snapshot.consistency.as_ref().is_some_and(|check| check.ok));
    assert!(snapshot
        .blocks
        .iter()
        .filter(|block| reused_set.contains(&block.block_id))
        .all(|block| block.sequence == Some(0) && block.state == "mapped"));
    let cancel0 = service
        .cuda_paged_kv_cancel_sequence(0)
        .expect("cancel seq0");
    assert!(cancel0.blocks_released > 0);
    let snapshot = service
        .cuda_paged_kv_snapshot()
        .expect("snapshot")
        .expect("attached");
    assert_eq!(snapshot.pool_counts.active_sequences, 0);
    assert_eq!(snapshot.budget.used_bytes, 0);
    assert!(snapshot.clean);
    assert!(snapshot.counters.sequences_cancelled_total >= 2);

    // After cancel/unbind the block ids are not live; a stale copy request is
    // rejected explicitly rather than silently succeeding.
    assert!(service.cuda_paged_kv_copy_block(1, 2).is_err());

    let cleanup = service
        .cuda_paged_kv_cleanup()
        .expect("cleanup")
        .expect("cleanup report");
    assert!(cleanup.complete);
    assert_eq!(cleanup.budget_after.used_bytes, 0);
    service.unload();
    drop(service);

    // Low-budget two-sequence failure: seq0 remains valid when seq1 allocation
    // fails, and cleanup still returns the runtime/budget to zero.
    let block_bytes = paged_block_bytes(&path, &input);
    let low_plan = cuda_paged_kv_benchmark_plan_with_sequence_max(
        &path,
        &input,
        FlashAttentionMode::Disabled,
        true,
        2,
    )
    .expect("low budget plan");
    let low_config = CudaPagedKvConfig {
        block_tokens: input.block_tokens,
        kv_type_k: input.kv_type,
        kv_type_v: input.kv_type,
        vram_budget_bytes: Some(block_bytes * (reply0.block_ids.len() as u64)),
        vram_headroom_bytes: 0,
        device_selector: input.device_selector.clone(),
        max_free_blocks: 0,
        eviction_policy: CudaPagedKvEvictionPolicy::EvictFreeLru,
    };
    let mut low = InferenceService::new(low_plan)
        .expect("low service")
        .with_cuda_paged_kv(low_config)
        .expect("low attach");
    low.load().expect("low load");
    low.create_session().expect("low session");
    let low0 = low
        .cuda_paged_kv_begin_sequence_prompt(prompt_a, None, None)
        .expect("low seq0 fits");
    assert_eq!(low0.block_ids.len(), reply0.block_ids.len());
    let low_error = low
        .cuda_paged_kv_begin_sequence_prompt(prompt_b, None, None)
        .expect_err("second sequence must be rejected under budget");
    let low_message = low_error.to_string();
    assert!(
        low_message.to_ascii_lowercase().contains("budget")
            || low_message.to_ascii_lowercase().contains("insufficient"),
        "unexpected low budget error: {low_message}"
    );
    let low_snapshot = low
        .cuda_paged_kv_snapshot()
        .expect("low snapshot")
        .expect("attached");
    assert_eq!(low_snapshot.pool_counts.active_sequences, 1);
    assert_eq!(low_snapshot.sequences[0].sequence, 0);
    assert_eq!(
        low_snapshot.budget.used_bytes,
        low0.block_ids.len() as u64 * block_bytes
    );
    assert!(low_snapshot.consistency.as_ref().is_some_and(|check| check.ok));
    let low_next = low
        .cuda_paged_kv_decode_sequence(0, &[argmax_u32(&low0.last_logits)])
        .expect("low seq0 still decodes after rejected sibling");
    assert_eq!(argmax_u32(&low_next.last_logits), baseline_a[1]);
    // Unload while the surviving sequence is still active: cleanup must
    // unbind/release it, zero budget/native state, then shut down the runtime.
    low.unload();
    let low_status = low.status();
    assert_eq!(low.state(), ramforge_runtime::ServiceState::Terminated);
    assert!(!low_status.cuda_paged_kv_attached);
    assert_eq!(low_status.cuda_paged_kv_last_cleanup_complete, Some(true));
    assert!(low_status.errors.is_empty(), "{:?}", low_status.errors);
}

fn argmax_u32(values: &[f32]) -> u32 {
    let mut best = 0usize;
    for (index, value) in values.iter().enumerate() {
        if *value > values[best] {
            best = index;
        }
    }
    best as u32
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL=<Qwen2.5-1.5B Q4_0 GGUF>, CUDA R12.4 native build and RTX 3050"]
fn cuda_paged_kv_r15_service_operational_admission_and_repeated_cleanup() {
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
    .expect("plan");
    let config = CudaPagedKvConfig {
        block_tokens: input.block_tokens,
        kv_type_k: input.kv_type,
        kv_type_v: input.kv_type,
        vram_budget_bytes: Some(block_bytes * 2),
        vram_headroom_bytes: 0,
        device_selector: Some("cuda:0".to_string()),
        max_free_blocks: 2,
        eviction_policy: CudaPagedKvEvictionPolicy::EvictFreeLru,
    };
    let mut service = InferenceService::new(plan)
        .expect("service")
        .with_cuda_paged_kv(config)
        .expect("attach paged KV");
    service.load().expect("load");
    service.create_session().expect("session");

    let status = service.status();
    assert_eq!(
        status.cuda_paged_kv_operational_state,
        Some(GpuOperationalState::Ready)
    );
    assert_eq!(status.cuda_paged_kv_operational_generation, Some(1));
    let operational = service.cuda_paged_kv_operational_snapshot();
    assert_eq!(operational.state, GpuOperationalState::Ready);
    assert_eq!(operational.initialization_attempts, 1);
    assert_eq!(operational.initialization_failures, 0);
    assert_eq!(operational.transitions_total, 2);
    let assessment = service
        .cuda_paged_kv_capability_assessment()
        .expect("capability assessment");
    assert!(assessment.device_identity_valid);
    assert!(assessment.readiness.runtime_initialized);
    assert!(assessment.readiness.execution_usable);
    assert_eq!(
        assessment.native_paged_kv_capability,
        R12CapabilityState::Supported
    );
    assert!(assessment.native_paged_kv_probe_performed);
    assert!(assessment.native_paged_kv_context_open_verified);
    assert!(service.cuda_paged_kv_probe().is_some());

    // Read-only preflight: device mismatch is rejected without counters or
    // allocations, and live preflight does not mutate admission counters.
    let wrong_device = service.cuda_paged_kv_preflight(&GpuPagedKvAdmissionRequest::BeginSequence {
        sequence: None,
        required_tokens: 3,
        device_selector: Some("GPU-WRONG".to_string()),
    });
    assert!(!wrong_device.accepted);
    assert_eq!(
        wrong_device.rejection.as_ref().unwrap().code,
        GpuAdmissionRejectionCode::DeviceMismatch
    );
    assert_eq!(service.cuda_paged_kv_admission_snapshot().requests_total, 0);

    let reply0 = service
        .cuda_paged_kv_begin_sequence_prompt("The capital of France is", None, None)
        .expect("begin seq0 budget fits");
    assert_eq!(reply0.block_ids.len(), 2);
    let admission = service.cuda_paged_kv_admission_snapshot();
    assert_eq!(admission.requests_total, 1);
    assert_eq!(admission.accepted_total, 1);
    assert_eq!(admission.rejected_total, 0);
    assert_eq!(admission.boundary_rejections_total, 0);

    // Under a full two-block budget a sibling sequence is rejected in RAMforge
    // admission before the manager/ledger attempts any avoidable allocation.
    let rejected = service
        .cuda_paged_kv_begin_sequence_prompt("The capital of Germany is", None, None)
        .expect_err("sibling must be rejected under full budget");
    assert!(matches!(rejected, ServiceError::AdmissionRejected(_)), "{rejected}");

    let admission = service.cuda_paged_kv_admission_snapshot();
    assert_eq!(admission.rejected_total, 1);
    assert_eq!(admission.boundary_rejections_total, 0);
    assert_eq!(
        admission
            .last_rejection
            .as_ref()
            .map(|rejection| rejection.code),
        Some(GpuAdmissionRejectionCode::BudgetInsufficient)
    );
    let snapshot = service
        .cuda_paged_kv_snapshot()
        .expect("snapshot")
        .expect("attached");
    assert_eq!(snapshot.pool_counts.active_sequences, 1);
    assert_eq!(snapshot.pool_counts.mapped_blocks, 2);
    assert_eq!(snapshot.blocks.len(), 2);
    assert_eq!(snapshot.counters.blocks_allocated_total, 2);
    assert_eq!(snapshot.counters.budget_rejections_total, 0);
    assert!(snapshot.consistency.as_ref().is_some_and(|check| check.ok));

    // The admitted surviving sequence remains valid after sibling rejection.
    let next0 = service
        .cuda_paged_kv_decode_sequence(0, &[reply0.argmax])
        .expect("seq0 remains decodable");
    assert!(!next0.last_logits.is_empty());

    // Finish seq0: two blocks are retained free/reusable but still charged.
    let finish0 = service
        .cuda_paged_kv_finish_sequence(0)
        .expect("finish seq0");
    assert_eq!(finish0.free_blocks_after, 2);
    let finish_snapshot = service
        .cuda_paged_kv_snapshot()
        .expect("snapshot")
        .expect("attached");
    assert_eq!(finish_snapshot.budget.used_bytes, block_bytes * 2);
    assert_eq!(finish_snapshot.pool_counts.reusable_blocks, 2);

    // With no available budget headroom, admission accounts reusable free
    // blocks and admits a new sequence without allocating new blocks.
    let reply1 = service
        .cuda_paged_kv_begin_sequence_prompt("The capital of Germany is", None, None)
        .expect("begin seq1 reusing free blocks under full budget");
    assert_eq!(reply1.block_ids.len(), 2);
    let admission = service.cuda_paged_kv_admission_snapshot();
    assert_eq!(admission.requests_total, 4);
    assert_eq!(admission.accepted_total, 3);
    assert_eq!(admission.rejected_total, 1);
    let last_decision = admission.last_decision.as_ref().expect("last decision");
    assert!(last_decision.accepted);
    assert_eq!(last_decision.reusable_free_blocks_applied, 2);
    assert_eq!(last_decision.new_blocks_required, 0);
    let reuse_snapshot = service
        .cuda_paged_kv_snapshot()
        .expect("snapshot")
        .expect("attached");
    assert_eq!(reuse_snapshot.counters.blocks_allocated_total, 2);
    assert_eq!(reuse_snapshot.counters.blocks_reused_total, 2);
    assert_eq!(reuse_snapshot.counters.budget_rejections_total, 0);
    assert_eq!(reuse_snapshot.pool_counts.free_blocks, 0);
    assert!(reuse_snapshot.consistency.as_ref().is_some_and(|check| check.ok));

    assert_eq!(reply1.sequence, 0, "lowest free native slot is reused");
    let cancel1 = service
        .cuda_paged_kv_cancel_sequence(reply1.sequence)
        .expect("cancel seq1");
    assert!(cancel1.blocks_released > 0);
    let clean_snapshot = service
        .cuda_paged_kv_snapshot()
        .expect("snapshot")
        .expect("attached");
    assert_eq!(clean_snapshot.pool_counts.active_sequences, 0);
    assert_eq!(clean_snapshot.budget.used_bytes, 0);
    assert!(clean_snapshot.clean);

    // Deterministic shutdown: Draining -> CleaningUp -> Shutdown, repeated
    // cleanup is idempotent, diagnostics remain available after shutdown.
    let cleanup = service
        .cuda_paged_kv_cleanup()
        .expect("cleanup")
        .expect("cleanup report");
    assert!(cleanup.complete);
    assert_eq!(cleanup.budget_after.used_bytes, 0);
    let shutdown_ops = service.cuda_paged_kv_operational_snapshot();
    assert_eq!(shutdown_ops.state, GpuOperationalState::Shutdown);
    assert_eq!(shutdown_ops.cleanup_attempts, 1);
    assert_eq!(shutdown_ops.cleanup_successes, 1);
    assert_eq!(shutdown_ops.shutdown_successes, 1);
    let transitions_at_shutdown = shutdown_ops.transitions_total;
    let diagnostics = service
        .cuda_paged_kv_diagnostics()
        .expect("diagnostics")
        .expect("diagnostics after shutdown");
    assert!(diagnostics.paged_kv.is_none());
    assert!(diagnostics.operational.is_some());
    assert!(diagnostics.capability.is_some());
    assert!(diagnostics.admission.is_some());
    assert!(diagnostics
        .last_cleanup
        .as_ref()
        .is_some_and(|report| report.complete));

    let idempotent_before = shutdown_ops.idempotent_cleanup_requests;
    let repeated = service
        .cuda_paged_kv_cleanup()
        .expect("repeated cleanup deterministic");
    assert!(repeated.is_none());
    let shutdown_ops = service.cuda_paged_kv_operational_snapshot();
    assert_eq!(shutdown_ops.state, GpuOperationalState::Shutdown);
    assert_eq!(shutdown_ops.transitions_total, transitions_at_shutdown);
    assert_eq!(
        shutdown_ops.idempotent_cleanup_requests,
        idempotent_before + 1
    );

    let admission_before = service.cuda_paged_kv_admission_snapshot();
    let post_shutdown = service.cuda_paged_kv_preflight(&GpuPagedKvAdmissionRequest::BeginSequence {
        sequence: None,
        required_tokens: 3,
        device_selector: None,
    });
    assert!(!post_shutdown.accepted);
    assert_eq!(
        post_shutdown.rejection.as_ref().unwrap().code,
        GpuAdmissionRejectionCode::RuntimeNotReady
    );
    assert_eq!(
        service.cuda_paged_kv_admission_snapshot().requests_total,
        admission_before.requests_total
    );

    let recovery = service
        .cuda_paged_kv_recover()
        .expect("recovery not required after clean shutdown");
    assert_eq!(recovery.outcome.attempt_id, 0);
    assert!(recovery.outcome.success);
    assert!(recovery.cleanup_report.is_none());
    assert_eq!(
        service.cuda_paged_kv_operational_snapshot().recovery_attempts,
        0
    );

    service.unload();
    assert_eq!(service.status().state, ramforge_runtime::ServiceState::Terminated);
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL=<Qwen2.5-1.5B Q4_0 GGUF>, CUDA R12.4 native build and RTX 3050"]
fn cuda_paged_kv_r15_initialization_failure_and_explicit_recovery() {
    let Some(path) = model_path() else {
        eprintln!("SKIP: model not set");
        return;
    };
    let input = benchmark_input(&path);
    let plan = cuda_paged_kv_benchmark_plan_with_sequence_max(
        &path,
        &input,
        FlashAttentionMode::Disabled,
        true,
        1,
    )
    .expect("plan");
    let config = CudaPagedKvConfig {
        block_tokens: input.block_tokens,
        kv_type_k: input.kv_type,
        kv_type_v: input.kv_type,
        vram_budget_bytes: None,
        vram_headroom_bytes: input.vram_headroom_bytes,
        device_selector: Some("cuda:99".to_string()),
        max_free_blocks: 0,
        eviction_policy: CudaPagedKvEvictionPolicy::EvictFreeLru,
    };
    let mut service = InferenceService::new(plan)
        .expect("service")
        .with_cuda_paged_kv(config)
        .expect("attach paged KV");
    service.load().expect("load");
    let error = service
        .create_session()
        .expect_err("invalid device selector must fail initialization");
    assert!(
        matches!(error, ServiceError::UnsupportedExecution(_)),
        "unexpected init error: {error}"
    );
    assert_eq!(service.state(), ramforge_runtime::ServiceState::ModelLoaded);
    let status = service.status();
    assert_eq!(status.cuda_paged_kv_operational_state, Some(GpuOperationalState::Failed));
    assert!(!status.cuda_paged_kv_attached);
    assert!(status.cuda_paged_kv_budget.is_none());
    assert!(status.cuda_paged_kv_pool_counts.is_none());
    assert!(status.cuda_paged_kv_capability.is_none());
    assert!(status
        .cuda_paged_kv_operational_fault
        .as_ref()
        .is_some_and(|fault| fault.code == "initialization_failed"));
    let ops = service.cuda_paged_kv_operational_snapshot();
    assert_eq!(ops.state, GpuOperationalState::Failed);
    assert_eq!(ops.lifecycle_generation, 1);
    assert_eq!(ops.initialization_attempts, 1);
    assert_eq!(ops.initialization_failures, 1);
    assert!(ops
        .last_fault
        .as_ref()
        .is_some_and(|fault| fault.message.contains("cuda:99") || fault.message.contains("selector")));

    let preflight = service.cuda_paged_kv_preflight(&GpuPagedKvAdmissionRequest::BeginSequence {
        sequence: None,
        required_tokens: 3,
        device_selector: None,
    });
    assert!(!preflight.accepted);
    assert_eq!(
        preflight.rejection.as_ref().unwrap().code,
        GpuAdmissionRejectionCode::RuntimeNotReady
    );
    assert_eq!(preflight.evaluated_state, GpuOperationalState::Failed);
    assert_eq!(service.cuda_paged_kv_admission_snapshot().requests_total, 0);

    // Explicit recovery clears the failed init without inventing native reset.
    let recovered = service
        .cuda_paged_kv_recover()
        .expect("explicit recovery clears failed initialization");
    assert!(recovered.outcome.success);
    assert_eq!(recovered.outcome.from_state, GpuOperationalState::Failed);
    assert_eq!(recovered.outcome.to_state, GpuOperationalState::Shutdown);
    assert!(recovered.cleanup_report.is_none());
    let ops = service.cuda_paged_kv_operational_snapshot();
    assert_eq!(ops.state, GpuOperationalState::Shutdown);
    assert_eq!(ops.recovery_attempts, 1);
    assert_eq!(ops.recovery_successes, 1);
    assert_eq!(ops.recovery_failures, 0);
    assert!(ops.last_fault.is_some(), "fault history remains observable");

    let repeated = service.cuda_paged_kv_recover().expect("repeated recovery");
    assert_eq!(repeated.outcome.attempt_id, 0);
    assert_eq!(
        service.cuda_paged_kv_operational_snapshot().recovery_attempts,
        1
    );
    assert!(service.cuda_paged_kv_cleanup().expect("cleanup").is_none());

    // Explicit reinitialization retry is deterministic and records a second
    // failed initialization generation without leaking an attachment/budget.
    let retry = service
        .create_session()
        .expect_err("explicit retry with same invalid selector must fail");
    assert!(matches!(retry, ServiceError::UnsupportedExecution(_)));
    let ops = service.cuda_paged_kv_operational_snapshot();
    assert_eq!(ops.state, GpuOperationalState::Failed);
    assert_eq!(ops.lifecycle_generation, 2);
    assert_eq!(ops.initialization_attempts, 2);
    assert_eq!(ops.initialization_failures, 2);
    assert!(service.status().cuda_paged_kv_budget.is_none());
    service.unload();
    let status = service.status();
    assert_eq!(status.state, ramforge_runtime::ServiceState::Terminated);
    assert_eq!(status.cuda_paged_kv_operational_state, Some(GpuOperationalState::Shutdown));
    assert!(status.errors.is_empty(), "{:?}", status.errors);
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL=<Qwen2.5-1.5B Q4_0 GGUF>, CUDA R12.4 native build and RTX 3050"]
fn cuda_paged_kv_r15_degraded_cleanup_with_lease_and_recovery() {
    let Some(path) = model_path() else {
        eprintln!("SKIP: model not set");
        return;
    };
    let input = benchmark_input(&path);
    let (_model, mut session, runtime, manager) =
        build_direct_session_and_manager(&path, &input, 2, None);
    let device = runtime.device_snapshot();
    let probe = runtime.probe_cuda_paged_kv();
    assert_eq!(probe.state, R12CapabilityState::Supported);
    let runtime_report = runtime.report().expect("runtime report");
    let assessment = GpuCapabilityAssessment::from_probe(
        Some("cuda:0"),
        &device,
        runtime_report.runtime_contract_version,
        &probe,
        true,
    );
    assert_eq!(
        assessment.native_paged_kv_capability,
        R12CapabilityState::Supported
    );
    let mut tracker = GpuOperationalTracker::new();
    tracker.request_initialization(false).expect("init");
    tracker
        .initialization_succeeded("direct GPU test ready".to_string())
        .expect("ready");
    let mut attachment = Some(CudaPagedKvAttachment { runtime, manager });
    let sequence = attachment
        .as_mut()
        .unwrap()
        .manager
        .create_sequence(&mut session, 0, 1, 0)
        .expect("sequence");
    let block_id = sequence.managed_block_ids[0];
    let lease = attachment
        .as_mut()
        .unwrap()
        .manager
        .acquire_operation_lease(&session, &[block_id])
        .expect("operation lease");

    let first = orchestrate_paged_kv_cleanup(
        &mut tracker,
        &mut attachment,
        Some(&mut session),
    )
    .expect_err("lease must defer block destruction and make cleanup incomplete");
    assert_eq!(first.stage, GpuCleanupStage::ManagerCleanup);
    let first_report = first.report.as_ref().expect("incomplete cleanup report");
    assert!(!first_report.complete);
    assert!(first_report.blocks_remaining > 0);
    assert!(first_report.budget_after.pending_release_bytes > 0);
    assert!(attachment.is_some(), "unverified cleanup keeps attachment");
    let ops = tracker.snapshot();
    assert_eq!(ops.state, GpuOperationalState::Degraded);
    assert_eq!(ops.cleanup_attempts, 1);
    assert_eq!(ops.cleanup_incomplete_total, 1);
    assert_eq!(ops.cleanup_failures, 0);
    assert_eq!(
        ops.last_cleanup_failure.as_ref().map(|fault| fault.code.as_str()),
        Some("cleanup_incomplete")
    );

    // Runtime-wide degraded state blocks new admission; pending-release blocks
    // remain counted/charged and no capacity is assumed from them.
    let att = attachment.as_ref().expect("attachment retained");
    let snapshot = att.manager.snapshot(Some(&session)).expect("snapshot");
    assert!(snapshot.budget.pending_release_bytes > 0);
    assert_eq!(snapshot.pool_counts.active_sequences, 0);
    assert_eq!(snapshot.pool_counts.pending_release_blocks, 1);
    assert!(!snapshot.clean);
    let derived = att.manager.derived();
    let context = GpuAdmissionContext {
        operational_state: tracker.state(),
        operational_generation: tracker.lifecycle_generation(),
        operational_reason: tracker
            .last_fault()
            .map(|fault| format!("{}: {}", fault.code, fault.message)),
        runtime_initialized: true,
        execution_usable: true,
        native_paged_kv_capability: assessment.native_paged_kv_capability,
        native_paged_kv_reason: assessment.native_paged_kv_reason.clone(),
        runtime_device: Some(att.runtime.device_snapshot()),
        configured_device_selector: Some("cuda:0".to_string()),
        manager_device_matches_runtime: att.manager.device_id() == att.runtime.device_id(),
        managed_state_consistent: snapshot
            .consistency
            .as_ref()
            .is_none_or(|check| check.ok),
        block_tokens: att.manager.layout().block_tokens,
        block_bytes: derived.block_bytes_k + derived.block_bytes_v,
        context_per_sequence: session.context_length_per_sequence(),
        sequence_max: session.effective_sequence_max(),
        active_sequences: Vec::new(),
        next_free_sequence_slot: att.manager.allocate_sequence_slot(&session).ok(),
        reusable_free_blocks: snapshot.pool_counts.reusable_blocks,
        free_blocks: snapshot.pool_counts.free_blocks,
        blocked_free_blocks: snapshot.pool_counts.blocked_free_blocks,
        pending_release_blocks: snapshot.pool_counts.pending_release_blocks,
        budget: snapshot.budget.clone(),
        eviction_policy: att.manager.eviction_policy(),
    };
    let rejected = evaluate_gpu_paged_kv_admission(
        &context,
        &GpuPagedKvAdmissionRequest::AllocateBlocks {
            blocks: 1,
            device_selector: Some("cuda:0".to_string()),
        },
    );
    assert!(!rejected.accepted);
    assert_eq!(
        rejected.rejection.as_ref().unwrap().code,
        GpuAdmissionRejectionCode::RuntimeNotReady
    );
    assert_eq!(rejected.evaluated_state, GpuOperationalState::Degraded);
    assert!(rejected.pending_release_bytes_reserved > 0);

    // Explicit recovery while the native lease is still held attempts cleanup,
    // fails, records the failed recovery outcome and stays Degraded.
    let failed_attempt = tracker.begin_recovery_attempt().expect("recovery attempt");
    let retry = orchestrate_paged_kv_cleanup(
        &mut tracker,
        &mut attachment,
        Some(&mut session),
    )
    .expect_err("recovery cannot finalize while native lease is alive");
    assert_eq!(retry.stage, GpuCleanupStage::ManagerCleanup);
    tracker.finish_recovery_attempt(
        failed_attempt,
        GpuOperationalState::Degraded,
        false,
        "lease still retained native owner views".to_string(),
    );
    let ops = tracker.snapshot();
    assert_eq!(ops.state, GpuOperationalState::Degraded);
    assert_eq!(ops.cleanup_attempts, 2);
    assert_eq!(ops.cleanup_incomplete_total, 2);
    assert_eq!(ops.recovery_attempts, 1);
    assert_eq!(ops.recovery_successes, 0);
    assert_eq!(ops.recovery_failures, 1);
    assert!(ops
        .last_recovery_outcome
        .as_ref()
        .is_some_and(|outcome| !outcome.success));

    // After the native lease drops, explicit recovery drains and verifies
    // budget/native/runtime state, shuts down deterministically and records
    // success while preserving prior fault/cleanup diagnostics.
    drop(lease);
    let attempt = tracker.begin_recovery_attempt().expect("second attempt");
    assert_eq!(attempt, 2);
    let report = orchestrate_paged_kv_cleanup(
        &mut tracker,
        &mut attachment,
        Some(&mut session),
    )
    .expect("recovery cleanup succeeds after lease drop")
    .expect("cleanup report");
    assert!(report.complete);
    assert_eq!(report.blocks_remaining, 0);
    assert_eq!(report.sequences_remaining, 0);
    assert_eq!(report.budget_after.used_bytes, 0);
    assert_eq!(report.budget_after.pending_release_bytes, 0);
    let native_after = report.native_state_after.as_ref().expect("native state");
    assert_eq!(native_after.registered_blocks, 0);
    assert_eq!(native_after.active_sequences, 0);
    assert_eq!(native_after.registry.live_resources, 0);
    assert_eq!(native_after.registry.copied_bytes, 0);
    assert!(attachment.is_none(), "verified cleanup consumes attachment");
    tracker.finish_recovery_attempt(
        attempt,
        GpuOperationalState::Degraded,
        true,
        "native lease released; verified cleanup/shutdown".to_string(),
    );
    let ops = tracker.snapshot();
    assert_eq!(ops.state, GpuOperationalState::Shutdown);
    assert_eq!(ops.cleanup_attempts, 3);
    assert_eq!(ops.cleanup_successes, 1);
    assert_eq!(ops.cleanup_incomplete_total, 2);
    assert_eq!(ops.recovery_attempts, 2);
    assert_eq!(ops.recovery_successes, 1);
    assert_eq!(ops.recovery_failures, 1);
    assert_eq!(ops.shutdown_successes, 1);
    assert!(ops.last_recovery_outcome.as_ref().is_some_and(|outcome| outcome.success));
    assert!(ops.last_cleanup_failure.is_some());

    // Repeated cleanup after Shutdown is idempotent.
    let events = ops.transitions_total;
    let idempotent = orchestrate_paged_kv_cleanup(
        &mut tracker,
        &mut attachment,
        Some(&mut session),
    )
    .expect("idempotent cleanup");
    assert!(idempotent.is_none());
    let after = tracker.snapshot();
    assert_eq!(after.state, GpuOperationalState::Shutdown);
    assert_eq!(after.transitions_total, events);
    assert_eq!(after.idempotent_cleanup_requests, 1);
    assert_eq!(after.cleanup_attempts, 3);
    drop(session);
    drop(_model);
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL=<Qwen2.5-1.5B Q4_0 GGUF>, CUDA R12.4 native build and RTX 3050"]
fn cuda_paged_kv_r15_sequence_local_failure_isolated_and_sibling_preserved() {
    let Some(path) = model_path() else {
        eprintln!("SKIP: model not set");
        return;
    };
    let input = benchmark_input(&path);
    let plan = cuda_paged_kv_benchmark_plan_with_sequence_max(
        &path,
        &input,
        FlashAttentionMode::Disabled,
        true,
        2,
    )
    .expect("plan");
    let config = CudaPagedKvConfig {
        block_tokens: input.block_tokens,
        kv_type_k: input.kv_type,
        kv_type_v: input.kv_type,
        vram_budget_bytes: None,
        vram_headroom_bytes: input.vram_headroom_bytes,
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
        .cuda_paged_kv_begin_sequence_prompt("The capital of France is", None, None)
        .expect("begin seq0");
    let reply1 = service
        .cuda_paged_kv_begin_sequence_prompt("The capital of Germany is", None, None)
        .expect("begin seq1");
    assert_ne!(reply0.block_ids, reply1.block_ids);

    // Out-of-vocabulary token reaches adapter batch validation after admission
    // and native capacity setup; it fails only sequence 1, which is cancelled
    // and verified while the healthy sibling remains mapped/decodable.
    let error = service
        .cuda_paged_kv_decode_sequence(1, &[u32::MAX])
        .expect_err("invalid token decode must fail");
    let message = error.to_string();
    assert!(message.contains("isolated sequence 1"), "{message}");
    assert!(message.contains("sibling sequences preserved"), "{message}");
    assert!(matches!(error, ServiceError::Execution(_)), "{error:?}");

    let ops = service.cuda_paged_kv_operational_snapshot();
    assert_eq!(ops.state, GpuOperationalState::Ready);
    assert!(ops.last_fault.is_none());
    assert!(ops
        .last_operation_error
        .as_ref()
        .is_some_and(|text| text.contains("isolated sequence 1")));
    let snapshot = service
        .cuda_paged_kv_snapshot()
        .expect("snapshot")
        .expect("attached");
    assert_eq!(snapshot.pool_counts.active_sequences, 1);
    assert_eq!(snapshot.sequences.len(), 1);
    assert_eq!(snapshot.sequences[0].sequence, 0);
    assert!(snapshot.consistency.as_ref().is_some_and(|check| check.ok));
    let sibling = service
        .cuda_paged_kv_decode_sequence(0, &[reply0.argmax])
        .expect("healthy sibling still decodes");
    assert!(!sibling.last_logits.is_empty());
    let admission = service.cuda_paged_kv_admission_snapshot();
    assert_eq!(admission.accepted_total, 4);
    assert_eq!(admission.rejected_total, 0);
    assert_eq!(admission.boundary_rejections_total, 0);

    service
        .cuda_paged_kv_cancel_sequence(0)
        .expect("cancel sibling");
    let cleanup = service
        .cuda_paged_kv_cleanup()
        .expect("cleanup")
        .expect("cleanup report");
    assert!(cleanup.complete);
    assert_eq!(cleanup.budget_after.used_bytes, 0);
    service.unload();
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL=<Qwen2.5-1.5B Q4_0 GGUF>, CUDA R12.4 native build and RTX 3050"]
fn cuda_paged_kv_r15_read_only_readiness_inspection_reports_uninitialized() {
    let Some(path) = model_path() else {
        eprintln!("SKIP: model not set");
        return;
    };
    let input = benchmark_input(&path);
    let config = CudaPagedKvConfig {
        block_tokens: input.block_tokens,
        kv_type_k: input.kv_type,
        kv_type_v: input.kv_type,
        vram_budget_bytes: None,
        vram_headroom_bytes: input.vram_headroom_bytes,
        device_selector: Some("cuda:0".to_string()),
        max_free_blocks: 0,
        eviction_policy: CudaPagedKvEvictionPolicy::EvictFreeLru,
    };
    let report = inspect_cuda_paged_kv_readiness(&path, &config, Some("cuda:0"))
        .expect("read-only readiness inspection");
    assert_eq!(report.operational_state, GpuOperationalState::Uninitialized);
    assert!(!report.runtime_initialized);
    assert!(!report.execution_usable);
    assert_eq!(
        report.model_configuration_capability,
        R12CapabilityState::Supported
    );
    assert!(report.layout.is_some());
    assert_eq!(
        report.native_paged_kv_capability,
        R12CapabilityState::RequiresProbe
    );
    assert!(!report.admission_evaluated);
    assert!(report.admission_preflight.is_none());
    assert!(report.device_discovery.is_some());
    let discovery = report.device_discovery.as_ref().expect("discovery");
    assert!(!discovery.runtime_initialized);
    assert!(!discovery.execution_usable);
    assert!(discovery.selected_device.is_some());
    assert_eq!(
        discovery.native_paged_kv_capability,
        R12CapabilityState::RequiresProbe
    );
    assert!(report
        .notes
        .iter()
        .any(|note| note.contains("does not initialize")));
}

#[test]
#[ignore = "requires FORGE_TINY_QWEN2MOE fixture, CUDA R12.4 native build and RTX 3050"]
fn cuda_paged_kv_tiny_qwen2moe_fixture_lifecycle() {
    let Some(path) = std::env::var_os("FORGE_TINY_QWEN2MOE").map(PathBuf::from) else {
        eprintln!("SKIP: FORGE_TINY_QWEN2MOE not set");
        return;
    };
    if !path.is_file() {
        eprintln!("SKIP: fixture not found at {}", path.display());
        return;
    }
    let input = CudaPagedKvBenchmarkInput {
        model_path: path.to_string_lossy().into_owned(),
        prompt: String::new(),
        context: 64,
        batch_tokens: 16,
        threads: 2,
        max_tokens: 1,
        block_tokens: 2,
        kv_type: KvCacheType::F32,
        device_selector: Some("cuda:0".to_string()),
        vram_budget_bytes: None,
        vram_headroom_bytes: 64 * 1024 * 1024,
        no_repack: true,
        no_prefetch: true,
    };
    let (model, mut session, runtime, mut manager) =
        build_direct_session_and_manager(&path, &input, 1, None);
    let sequence = manager
        .create_sequence(&mut session, 0, 2, 0)
        .expect("create fixture sequence");
    assert_eq!(sequence.managed_block_ids.len(), 1);
    let logits = session.decode_tokens(&[1, 2], 0).expect("fixture decode");
    assert!(!logits.values().is_empty());
    session.synchronize();
    manager
        .note_committed_tokens(0, 2)
        .expect("commit fixture tokens");
    let snapshot = manager.snapshot(Some(&session)).expect("fixture snapshot");
    assert!(snapshot
        .native_state
        .as_ref()
        .is_some_and(|state| state.native_attention_paged
            && state.total_block_reads > 0
            && state.total_token_writes > 0
            && state.registry.copied_bytes == 0));
    let cleanup = manager.cleanup(&mut session).expect("fixture cleanup");
    assert!(cleanup.complete, "{:?}", cleanup.errors);
    assert_eq!(cleanup.budget_after.used_bytes, 0);
    let state = session.gpu_paged_kv_state().expect("fixture state");
    assert_eq!(state.registered_blocks, 0);
    assert_eq!(state.active_sequences, 0);
    assert_eq!(state.registry.live_resources, 0);
    drop(session);
    drop(model);
    let stats = runtime.runtime().stats().expect("fixture runtime stats");
    assert_eq!(stats.current_owned_bytes, 0);
    assert_eq!(stats.current_registered_bytes, 0);
    assert_eq!(stats.inflight_operations, 0);
    runtime.shutdown().expect("fixture runtime shutdown");
    eprintln!("tiny-qwen2moe CUDA paged KV fixture lifecycle OK");
}
