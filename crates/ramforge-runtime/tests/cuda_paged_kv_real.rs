//! Real CUDA paged-KV integration, negative, lifecycle and fixture validation.
//!
//! Opt-in GPU tests:
//!   FORGE_TEST_MODEL=/path/to/qwen2.5-1.5b-instruct-q4_0.gguf \
//!     cargo test -p ramforge-runtime --test cuda_paged_kv_real -- --ignored --nocapture --test-threads=1
//! Optional tiny fixture:
//!   FORGE_TINY_QWEN2MOE=/path/to/tiny-qwen2moe.gguf ...

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use forge_core::{GpuMemoryAccess, GpuPagedKvBlockDescriptor, GpuPagedKvLayout};
use ramforge_runtime::{
    cuda_paged_kv_benchmark_plan, layout_for_model, run_cuda_paged_kv_benchmark,
    CudaPagedKvBenchmarkInput, CudaPagedKvConfig, CudaPagedKvError, CudaPagedKvManager,
    DeviceMemoryBudget, DeviceRegistry, DeviceSelection, ExecutionConfig, FlashAttentionMode,
    ForgeCoreContextOptions, ForgeCoreModel, ForgeCoreModelOptions, GenerationOptions,
    InferenceService, KvCacheType, R12GpuRuntime, ServiceError,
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
        })
        .expect("open paged context");
    let config = CudaPagedKvConfig {
        block_tokens: input.block_tokens,
        kv_type_k: input.kv_type,
        kv_type_v: input.kv_type,
        vram_budget_bytes: None,
        vram_headroom_bytes: 128 * 1024 * 1024,
        device_selector: input.device_selector.clone(),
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
