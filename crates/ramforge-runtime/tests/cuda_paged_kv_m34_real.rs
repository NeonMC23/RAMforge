//! Real RTX 3050 validation for RAMforge M3.4 paged-KV dtype, block-geometry
//! and operational boundary hardening.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use forge_core::{DType, GpuPagedKvLayout};
use ramforge_runtime::{
    cuda_paged_kv_benchmark_plan_with_sequence_max, inspect_cuda_paged_kv_readiness,
    kv_cache_type_to_dtype, layout_for_model, CudaPagedKvBenchmarkInput, CudaPagedKvCapacityCode,
    CudaPagedKvCapacityInformation, CudaPagedKvConfig, CudaPagedKvError,
    CudaPagedKvEvictionPolicy, CudaPagedKvManager, CudaPagedKvSequenceReply, CudaPagedKvSnapshot,
    DeviceMemoryBudget, DeviceRegistry, DeviceSelection, ExecutionConfig, FlashAttentionMode,
    ForgeCoreContextOptions, ForgeCoreModel, ForgeCoreModelOptions, GpuAdmissionRejectionCode,
    GpuPagedKvAdmissionRequest, InferenceService, KvCacheType, R12GpuRuntime, ServiceError,
};

const REAL_FAST_TOLERANCE: f32 = 1e-3;
const REAL_REDUCED_PRECISION_TOLERANCE: f32 = 5e-3;

fn path_from_env(names: &[&str]) -> Option<PathBuf> {
    for name in names {
        if let Some(value) = std::env::var_os(name) {
            let path = PathBuf::from(value);
            if path.is_file() {
                return Some(path);
            }
        }
    }
    None
}

fn input_for(
    path: &Path,
    context: u32,
    block_tokens: u32,
    kv_type: KvCacheType,
) -> CudaPagedKvBenchmarkInput {
    CudaPagedKvBenchmarkInput {
        model_path: path.to_string_lossy().into_owned(),
        prompt: "The capital of France is".to_string(),
        context,
        batch_tokens: 16,
        threads: 4,
        max_tokens: 4,
        block_tokens,
        kv_type,
        device_selector: Some("cuda:0".to_string()),
        vram_budget_bytes: None,
        vram_headroom_bytes: 128 * 1024 * 1024,
        no_repack: true,
        no_prefetch: true,
    }
}

fn paged_config(
    input: &CudaPagedKvBenchmarkInput,
    vram_budget_bytes: Option<u64>,
    max_free_blocks: u32,
) -> CudaPagedKvConfig {
    CudaPagedKvConfig {
        block_tokens: input.block_tokens,
        kv_type_k: input.kv_type,
        kv_type_v: input.kv_type,
        vram_budget_bytes,
        vram_headroom_bytes: if vram_budget_bytes.is_some() {
            0
        } else {
            input.vram_headroom_bytes
        },
        device_selector: Some("cuda:0".to_string()),
        max_free_blocks,
        eviction_policy: CudaPagedKvEvictionPolicy::EvictFreeLru,
    }
}

fn build_service(
    path: &Path,
    input: &CudaPagedKvBenchmarkInput,
    flash: FlashAttentionMode,
    paged: bool,
    sequence_max: u32,
    config: Option<CudaPagedKvConfig>,
) -> InferenceService {
    let plan =
        cuda_paged_kv_benchmark_plan_with_sequence_max(path, input, flash, paged, sequence_max)
            .expect("compatibility plan");
    let service = InferenceService::new(plan).expect("service");
    let mut service = match config {
        Some(config) => service.with_cuda_paged_kv(config).expect("attach paged KV"),
        None => service,
    };
    service.load().expect("load model");
    service.create_session().expect("create session");
    service
}

fn layout_block_bytes(
    path: &Path,
    input: &CudaPagedKvBenchmarkInput,
    kv_type: KvCacheType,
) -> u64 {
    let plan = cuda_paged_kv_benchmark_plan_with_sequence_max(
        path,
        input,
        FlashAttentionMode::Disabled,
        true,
        1,
    )
    .expect("plan");
    let arch = plan.architecture.as_ref().expect("architecture");
    let layers = arch.layer_count.expect("layers") as u32;
    let heads = arch.head_count.expect("heads") as u32;
    let heads_kv = arch.head_count_kv.expect("kv heads") as u32;
    let embd = arch.embedding_length.expect("embedding") as u32;
    let head_dim = embd / heads;
    let dtype = kv_cache_type_to_dtype(kv_type).expect("supported dtype");
    let layout = GpuPagedKvLayout {
        n_layer: layers,
        n_head: heads,
        n_head_kv: heads_kv,
        head_dim_k: head_dim,
        head_dim_v: head_dim,
        block_tokens: input.block_tokens,
        dtype_k: dtype,
        dtype_v: dtype,
    };
    let derived = layout.validate().expect("layout");
    derived.block_bytes_k + derived.block_bytes_v
}

fn build_direct_session_and_manager(
    path: &Path,
    input: &CudaPagedKvBenchmarkInput,
    n_seq_max: u32,
    budget_bytes: Option<u64>,
) -> (
    ForgeCoreModel,
    ramforge_runtime::ForgeCoreSession,
    R12GpuRuntime,
    CudaPagedKvManager,
) {
    let plan = cuda_paged_kv_benchmark_plan_with_sequence_max(
        path,
        input,
        FlashAttentionMode::Disabled,
        true,
        1,
    )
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

fn top_k(values: &[f32], k: usize) -> Vec<u32> {
    let mut indexed = values
        .iter()
        .enumerate()
        .map(|(index, value)| (index as u32, *value))
        .collect::<Vec<_>>();
    indexed.sort_by(|(left_index, left), (right_index, right)| {
        right
            .total_cmp(left)
            .then_with(|| left_index.cmp(right_index))
    });
    indexed
        .into_iter()
        .take(k)
        .map(|(index, _)| index)
        .collect()
}

fn max_abs_diff(left: &[f32], right: &[f32]) -> f32 {
    assert_eq!(left.len(), right.len(), "logit vector lengths differ");
    left.iter()
        .zip(right.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max)
}

fn snapshot_sequence(
    snapshot: &CudaPagedKvSnapshot,
    sequence: u32,
) -> &ramforge_runtime::CudaPagedKvSequenceSnapshot {
    snapshot
        .sequences
        .iter()
        .find(|candidate| candidate.sequence == sequence)
        .expect("sequence snapshot")
}

fn block_snapshot(
    snapshot: &CudaPagedKvSnapshot,
    block_id: u64,
) -> &ramforge_runtime::CudaPagedKvBlockSnapshot {
    snapshot
        .blocks
        .iter()
        .find(|block| block.block_id == block_id)
        .expect("block snapshot")
}

#[allow(clippy::too_many_arguments)]
fn decode_verified(
    service: &mut InferenceService,
    sequence: u32,
    tokens: &[u32],
    committed: &mut u32,
    block_tokens: u32,
    block_bytes: u64,
) -> CudaPagedKvSequenceReply {
    let before = service
        .cuda_paged_kv_snapshot()
        .expect("snapshot")
        .expect("attached");
    let seq_before = snapshot_sequence(&before, sequence).clone();
    let old_blocks = seq_before.managed_block_ids.clone();
    let total_tokens = *committed + tokens.len() as u32;
    let expected_cow_logical = (*committed..total_tokens)
        .filter_map(|position| {
            let index = (position / block_tokens) as usize;
            let block_id = *old_blocks.get(index)?;
            let block = block_snapshot(&before, block_id);
            let natively_immutable = block
                .native_observation
                .as_ref()
                .is_some_and(|observation| observation.observation.immutable);
            (block.shared || natively_immutable).then_some(index)
        })
        .collect::<BTreeSet<_>>();
    let before_counters = before.counters.clone();
    let before_used = before.budget.used_bytes;

    let reply = service
        .cuda_paged_kv_decode_sequence(sequence, tokens)
        .expect("verified decode");
    assert_eq!(reply.committed_tokens, total_tokens);
    *committed = total_tokens;

    let after = service
        .cuda_paged_kv_snapshot()
        .expect("snapshot")
        .expect("attached");
    let seq_after = snapshot_sequence(&after, sequence);
    assert_eq!(seq_after.managed_block_ids, reply.block_ids);
    assert_eq!(seq_after.shared_block_count, reply.shared_block_count);
    assert_eq!(seq_after.private_block_count, reply.private_block_count);
    assert_eq!(
        reply.shared_block_count + reply.private_block_count,
        reply.block_ids.len() as u32
    );
    assert!(after.consistency.as_ref().is_some_and(|check| check.ok));

    let new_logical_blocks = reply.block_ids.len().saturating_sub(old_blocks.len());
    let expected_copied = expected_cow_logical.len() as u64;
    assert_eq!(
        after.counters.cow_preparations_total - before_counters.cow_preparations_total,
        u64::from(expected_copied > 0)
    );
    assert_eq!(
        after.counters.cow_blocks_copied_total - before_counters.cow_blocks_copied_total,
        expected_copied
    );
    assert_eq!(
        after.counters.cow_bytes_copied_total - before_counters.cow_bytes_copied_total,
        expected_copied * block_bytes
    );
    assert_eq!(
        after.budget.used_bytes,
        before_used + (new_logical_blocks as u64 + expected_copied) * block_bytes
    );

    for (index, old_block_id) in old_blocks.iter().copied().enumerate() {
        if expected_cow_logical.contains(&index) {
            let new_block_id = reply.block_ids[index];
            assert_ne!(new_block_id, old_block_id);
            let old_before = block_snapshot(&before, old_block_id);
            let old_after = block_snapshot(&after, old_block_id);
            let mut expected_old_owners = old_before.owners.clone();
            expected_old_owners.retain(|owner| *owner != sequence);
            assert_eq!(old_after.owners, expected_old_owners);
            let new_after = block_snapshot(&after, new_block_id);
            assert_eq!(new_after.owners, vec![sequence]);
            assert!(!new_after.shared);
            assert_eq!(new_after.state, "mapped");
        } else {
            assert_eq!(reply.block_ids[index], old_block_id);
        }
    }

    let shared_mapped = after
        .blocks
        .iter()
        .filter(|block| block.state == "mapped" && block.shared)
        .count() as u32;
    let private_mapped = after
        .blocks
        .iter()
        .filter(|block| block.state == "mapped" && !block.shared)
        .count() as u32;
    assert_eq!(after.pool_counts.shared_mapped_blocks, shared_mapped);
    assert_eq!(after.pool_counts.private_mapped_blocks, private_mapped);
    assert_eq!(
        after.pool_counts.mapped_blocks,
        shared_mapped + private_mapped
    );
    let native_shared = service
        .cuda_paged_kv_shared_blocks()
        .expect("native shared blocks");
    assert_eq!(native_shared.len() as u32, shared_mapped);
    reply
}

fn expect_cleanup(service: &mut InferenceService) {
    let cleanup = service
        .cuda_paged_kv_cleanup()
        .expect("cleanup call")
        .expect("cleanup report");
    assert!(cleanup.complete, "{:?}", cleanup.errors);
    assert_eq!(cleanup.budget_after.used_bytes, 0);
    assert_eq!(cleanup.blocks_remaining, 0);
    assert_eq!(cleanup.sequences_remaining, 0);
}

fn effective_context_per_sequence(service: &InferenceService, required_tokens: u32) -> u32 {
    let decision = service.cuda_paged_kv_preflight(&GpuPagedKvAdmissionRequest::BeginSequence {
        sequence: Some(0),
        required_tokens,
        device_selector: None,
    });
    assert!(
        decision.accepted || decision.rejection.is_some(),
        "preflight decision must carry geometry"
    );
    decision.context_per_sequence
}

fn probe_tokens(path: &Path, context: u32) -> (Vec<u32>, Vec<u32>) {
    let input = input_for(path, context, 3, KvCacheType::F16);
    let mut service = build_service(
        path,
        &input,
        FlashAttentionMode::Disabled,
        false,
        1,
        None,
    );
    let probe = service
        .contiguous_logit_probe(&input.prompt, &[])
        .expect("prompt probe");
    let prompt_tokens = probe.prompt_tokens.clone();
    let top = top_k(&probe.steps[0].logits, 16);
    service.unload();
    drop(service);
    (prompt_tokens, top)
}

fn assert_dtype_layout(snapshot: &CudaPagedKvSnapshot, kv_type: KvCacheType, block_bytes: u64) {
    let expected_dtype = kv_cache_type_to_dtype(kv_type).expect("supported dtype");
    assert_eq!(snapshot.layout.dtype_k, expected_dtype.name());
    assert_eq!(snapshot.layout.dtype_v, expected_dtype.name());
    assert_eq!(snapshot.layout.total_block_bytes, block_bytes);
}

fn run_dtype_case(
    model_label: &str,
    path: &Path,
    prompt_tokens: &[u32],
    top: &[u32],
    kv_type: KvCacheType,
    standalone_tolerance: f32,
) {
    let prompt_len = prompt_tokens.len() as u32;
    let prefix_len = match (2 + 3 - (prompt_len as usize % 3)) % 3 {
        0 => 3,
        1 => 4,
        len => len,
    };
    let prefix_extra = top[..prefix_len].to_vec();
    let token_at = |offset: usize| top[prefix_len + offset];
    let source_cont: Vec<u32> = (0..8).map(token_at).collect();
    let fork1_cont: Vec<u32> = (0..8).rev().map(token_at).collect();
    let fork2_cont: Vec<u32> = [7usize, 0, 2, 6, 1, 3]
        .into_iter()
        .map(token_at)
        .collect::<Vec<_>>();
    let committed_after_prefix = prompt_len + prefix_len as u32;
    assert_eq!(committed_after_prefix % 3, 2);
    let initial_capacity = (committed_after_prefix / 3 + 2) * 3;
    assert!(initial_capacity <= 64 && committed_after_prefix + 8 <= 64);

    let input = input_for(path, 64, 3, kv_type);
    let block_bytes = layout_block_bytes(path, &input, kv_type);
    let mut service = build_service(
        path,
        &input,
        FlashAttentionMode::Disabled,
        true,
        4,
        Some(paged_config(&input, None, 2)),
    );
    let reply0 = service
        .cuda_paged_kv_begin_sequence(prompt_tokens, Some(0), Some(initial_capacity))
        .expect("begin sequence");
    assert_eq!(reply0.committed_tokens, prompt_len);
    assert_eq!(
        reply0.block_ids.len() as u32,
        initial_capacity.div_ceil(input.block_tokens)
    );
    let initial_snapshot = service
        .cuda_paged_kv_snapshot()
        .expect("snapshot")
        .expect("attached");
    assert_dtype_layout(&initial_snapshot, kv_type, block_bytes);
    assert_eq!(initial_snapshot.layout.block_tokens, input.block_tokens);

    let mut committed0 = prompt_len;
    let prefix_reply = decode_verified(
        &mut service,
        0,
        &prefix_extra,
        &mut committed0,
        input.block_tokens,
        block_bytes,
    );
    assert_eq!(committed0, committed_after_prefix);

    let fork1 = service
        .cuda_paged_kv_fork_sequence(0, Some(1))
        .expect("fork seq1");
    let fork2 = service
        .cuda_paged_kv_fork_sequence(0, Some(2))
        .expect("fork seq2");
    assert_eq!(fork1.managed_block_ids, reply0.block_ids);
    assert_eq!(fork2.managed_block_ids, reply0.block_ids);
    let forked = service
        .cuda_paged_kv_snapshot()
        .expect("snapshot")
        .expect("attached");
    for block_id in &reply0.block_ids {
        let block = block_snapshot(&forked, *block_id);
        assert_eq!(block.owners, vec![0, 1, 2]);
        assert!(block.shared);
    }
    assert_eq!(
        forked.pool_counts.shared_mapped_blocks as usize,
        reply0.block_ids.len()
    );
    assert_eq!(forked.pool_counts.private_mapped_blocks, 0);

    let source_chunks: [&[u32]; 4] = [
        &source_cont[0..2],
        &source_cont[2..4],
        &source_cont[4..6],
        &source_cont[6..8],
    ];
    let fork1_chunks: [&[u32]; 4] = [
        &fork1_cont[0..1],
        &fork1_cont[1..4],
        &fork1_cont[4..6],
        &fork1_cont[6..8],
    ];
    let fork2_chunks: [&[u32]; 2] = [
        &fork2_cont[0..3],
        &fork2_cont[3..6],
    ];

    let initial_committed = committed_after_prefix;
    let mut committed = [committed0, initial_committed, initial_committed];
    let mut main_outputs: [Vec<Vec<f32>>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for (sequence, chunk) in [
        (1usize, fork1_chunks[0]),
        (2usize, fork2_chunks[0]),
        (0usize, source_chunks[0]),
        (1usize, fork1_chunks[1]),
        (0usize, source_chunks[1]),
        (2usize, fork2_chunks[1]),
        (0usize, source_chunks[2]),
        (1usize, fork1_chunks[2]),
        (1usize, fork1_chunks[3]),
        (0usize, source_chunks[3]),
    ] {
        let reply = decode_verified(
            &mut service,
            sequence as u32,
            chunk,
            &mut committed[sequence],
            input.block_tokens,
            block_bytes,
        );
        main_outputs[sequence].push(reply.last_logits);
    }
    assert_eq!(
        committed,
        [initial_committed + 8, initial_committed + 8, initial_committed + 6]
    );
    assert_eq!(main_outputs[0].len(), 4);
    assert_eq!(main_outputs[1].len(), 4);
    assert_eq!(main_outputs[2].len(), 2);
    let divergence = max_abs_diff(&main_outputs[0][3], &main_outputs[1][3]);
    assert!(
        divergence > 1e-2,
        "{model_label} {kv_type:?}: continuations did not diverge: {divergence}"
    );

    let final_snapshot = service
        .cuda_paged_kv_snapshot()
        .expect("snapshot")
        .expect("attached");
    assert_eq!(final_snapshot.counters.sequences_forked_total, 2);
    let cow_blocks = final_snapshot.counters.cow_blocks_copied_total;
    let cow_bytes = final_snapshot.counters.cow_bytes_copied_total;
    assert!(cow_blocks >= 3, "{model_label} {kv_type:?}: {cow_blocks}");
    assert_eq!(cow_bytes, cow_blocks * block_bytes);
    assert!(final_snapshot
        .native_state
        .as_ref()
        .is_some_and(|state| state.native_attention_paged));

    let finish1 = service
        .cuda_paged_kv_finish_sequence(1)
        .expect("finish fork1");
    assert!(finish1.shared_blocks_retained >= 1);
    let finish0 = service
        .cuda_paged_kv_finish_sequence(0)
        .expect("finish source");
    assert!(finish0.shared_blocks_retained >= 1);
    let finish2 = service
        .cuda_paged_kv_finish_sequence(2)
        .expect("finish fork2");
    assert_eq!(finish2.shared_blocks_retained, 0);
    expect_cleanup(&mut service);
    service.unload();
    drop(service);

    // Standalone paged same-kernel baseline for the exact same chunks. F32/F16
    // use 1e-3; BF16 uses the documented reduced-precision 5e-3 tolerance.
    let mut standalone = build_service(
        path,
        &input,
        FlashAttentionMode::Disabled,
        true,
        1,
        Some(paged_config(&input, None, 0)),
    );
    for (path_index, (chunks, outputs)) in [
        (&source_chunks[..], &main_outputs[0]),
        (&fork1_chunks[..], &main_outputs[1]),
        (&fork2_chunks[..], &main_outputs[2]),
    ]
    .into_iter()
    .enumerate()
    {
        let begin = standalone
            .cuda_paged_kv_begin_sequence(prompt_tokens, Some(0), Some(initial_capacity))
            .expect("standalone begin");
        let begin_diff = max_abs_diff(&begin.last_logits, &reply0.last_logits);
        assert!(
            begin_diff <= standalone_tolerance,
            "{model_label} {kv_type:?} path {path_index} prompt diff {begin_diff} tolerance {standalone_tolerance}"
        );
        let mut standalone_committed = prompt_len;
        let prefix = decode_verified(
            &mut standalone,
            0,
            &prefix_extra,
            &mut standalone_committed,
            input.block_tokens,
            block_bytes,
        );
        let prefix_diff = max_abs_diff(&prefix.last_logits, &prefix_reply.last_logits);
        assert!(
            prefix_diff <= standalone_tolerance,
            "{model_label} {kv_type:?} path {path_index} prefix diff {prefix_diff} tolerance {standalone_tolerance}"
        );
        let mut final_block_count = begin.block_ids.len() as u32;
        for (chunk_index, chunk) in chunks.iter().enumerate() {
            let reply = decode_verified(
                &mut standalone,
                0,
                chunk,
                &mut standalone_committed,
                input.block_tokens,
                block_bytes,
            );
            final_block_count = reply.block_ids.len() as u32;
            let diff = max_abs_diff(&reply.last_logits, &outputs[chunk_index]);
            assert!(
                diff <= standalone_tolerance,
                "{model_label} {kv_type:?} path {path_index} chunk {chunk_index} diff {diff} tolerance {standalone_tolerance}"
            );
        }
        let unload = standalone
            .cuda_paged_kv_unload_sequence(0)
            .expect("standalone unload");
        assert_eq!(unload.blocks_released, final_block_count);
        let after_unload = standalone
            .cuda_paged_kv_snapshot()
            .expect("snapshot")
            .expect("attached");
        assert!(after_unload.sequences.is_empty());
        assert_eq!(after_unload.budget.used_bytes, 0);
        assert!(after_unload
            .consistency
            .as_ref()
            .is_some_and(|check| check.ok));
    }
    expect_cleanup(&mut standalone);
    standalone.unload();
    drop(standalone);

    eprintln!(
        "M34 dtype OK: model={model_label} dtype={} block_bytes={block_bytes} cow_blocks={cow_blocks} cow_bytes={cow_bytes} standalone_tolerance={standalone_tolerance} cleanup=complete",
        kv_type.label()
    );
}

fn run_dtype_matrix(model_label: &str, path: &Path) {
    let (prompt_tokens, top) = probe_tokens(path, 64);
    assert!(prompt_tokens.len() >= 4, "prompt too short");
    for kv_type in [KvCacheType::F16, KvCacheType::F32, KvCacheType::BF16] {
        let tolerance = if kv_type == KvCacheType::BF16 {
            REAL_REDUCED_PRECISION_TOLERANCE
        } else {
            REAL_FAST_TOLERANCE
        };
        run_dtype_case(model_label, path, &prompt_tokens, &top, kv_type, tolerance);
    }
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL/FORGE_PAGED_KV_MODEL (Qwen2.5-1.5B), CUDA R14 native build and RTX 3050"]
fn cuda_paged_kv_m34_qwen2_real_f16_f32_bf16_fork_cow_matrix() {
    let Some(path) = path_from_env(&["FORGE_TEST_MODEL", "FORGE_PAGED_KV_MODEL"]) else {
        eprintln!("SKIP: FORGE_TEST_MODEL/FORGE_PAGED_KV_MODEL not set");
        return;
    };
    run_dtype_matrix("qwen2", &path);
}

#[test]
#[ignore = "requires FORGE_M33_LLAMA_MODEL/FORGE_PAGED_KV_LLAMA_MODEL (SmolLM2), CUDA R14 native build and RTX 3050"]
fn cuda_paged_kv_m34_llama_real_f16_f32_bf16_fork_cow_matrix() {
    let Some(path) = path_from_env(&[
        "FORGE_M33_LLAMA_MODEL",
        "FORGE_PAGED_KV_LLAMA_MODEL",
    ]) else {
        eprintln!("SKIP: FORGE_M33_LLAMA_MODEL not set");
        return;
    };
    run_dtype_matrix("llama", &path);
}

#[test]
#[ignore = "requires FORGE_M33_LLAMA_MODEL/FORGE_PAGED_KV_LLAMA_MODEL (SmolLM2), CUDA R14 native build and RTX 3050"]
fn cuda_paged_kv_m34_real_block_geometry_partial_blocks_and_context_limits() {
    let Some(path) = path_from_env(&[
        "FORGE_M33_LLAMA_MODEL",
        "FORGE_PAGED_KV_LLAMA_MODEL",
    ]) else {
        eprintln!("SKIP: FORGE_M33_LLAMA_MODEL not set");
        return;
    };
    let requested_context = 64u32;
    let (prompt_tokens, top) = probe_tokens(&path, requested_context);
    let prompt_len = prompt_tokens.len() as u32;
    assert!(prompt_len >= 2);

    for block_tokens in [1u32, 3, 8] {
        let input = input_for(&path, requested_context, block_tokens, KvCacheType::F16);
        let block_bytes = layout_block_bytes(&path, &input, KvCacheType::F16);
        let mut service = build_service(
            &path,
            &input,
            FlashAttentionMode::Disabled,
            true,
            2,
            Some(paged_config(&input, None, 0)),
        );
        let context = effective_context_per_sequence(&service, prompt_len);
        assert!(
            prompt_len + 16 <= context,
            "effective context {context} too small for geometry scenario"
        );
        let reply0 = service
            .cuda_paged_kv_begin_sequence(&prompt_tokens, Some(0), Some(prompt_len))
            .expect("begin geometry sequence");
        let initial_blocks = prompt_len.div_ceil(block_tokens);
        assert_eq!(reply0.block_ids.len() as u32, initial_blocks);
        assert_eq!(reply0.capacity_tokens, initial_blocks * block_tokens);
        let snap = service
            .cuda_paged_kv_snapshot()
            .expect("snapshot")
            .expect("attached");
        assert_dtype_layout(&snap, KvCacheType::F16, block_bytes);
        assert_eq!(snap.layout.block_tokens, block_tokens);

        let mut committed = prompt_len;
        let next_boundary = (prompt_len / block_tokens + 1) * block_tokens;
        let chunk_lens = [next_boundary - prompt_len, 1, block_tokens];
        let total_after = prompt_len + chunk_lens.iter().sum::<u32>();
        assert!(total_after <= context, "geometry scenario exceeds context");
        for len in chunk_lens {
            let tokens = (0..len)
                .map(|offset| top[((committed as usize) + offset as usize) % top.len()])
                .collect::<Vec<_>>();
            let expected_total = committed + len;
            let expected_blocks = expected_total.div_ceil(block_tokens);
            let preflight = service.cuda_paged_kv_preflight(
                &GpuPagedKvAdmissionRequest::DecodeSequence {
                    sequence: 0,
                    continuation_tokens: len,
                    device_selector: None,
                },
            );
            assert!(preflight.accepted, "block_tokens={block_tokens}: {preflight:?}");
            assert_eq!(preflight.block_tokens, block_tokens);
            assert_eq!(preflight.block_bytes, block_bytes);
            assert_eq!(preflight.context_per_sequence, context);
            assert_eq!(preflight.logical_blocks_required, expected_blocks);
            let reply = decode_verified(
                &mut service,
                0,
                &tokens,
                &mut committed,
                block_tokens,
                block_bytes,
            );
            assert_eq!(committed, expected_total);
            assert_eq!(reply.block_ids.len() as u32, expected_blocks);
            assert_eq!(reply.capacity_tokens, expected_blocks * block_tokens);
        }

        let source_before_fork = service
            .cuda_paged_kv_snapshot()
            .expect("snapshot")
            .expect("attached");
        let source_blocks = snapshot_sequence(&source_before_fork, 0)
            .managed_block_ids
            .clone();
        let fork = service
            .cuda_paged_kv_fork_sequence(0, Some(1))
            .expect("fork geometry sequence");
        assert_eq!(fork.managed_block_ids, source_blocks);
        let forked = service
            .cuda_paged_kv_snapshot()
            .expect("snapshot")
            .expect("attached");
        for block_id in &source_blocks {
            let block = block_snapshot(&forked, *block_id);
            assert_eq!(block.owners, vec![0, 1]);
            assert!(block.shared);
        }
        let cow_before = forked.counters.cow_blocks_copied_total;
        let fork_token = [top[0]];
        let fork_reply = decode_verified(
            &mut service,
            1,
            &fork_token,
            &mut committed,
            block_tokens,
            block_bytes,
        );
        let after_fork_write = service
            .cuda_paged_kv_snapshot()
            .expect("snapshot")
            .expect("attached");
        let cow_delta = after_fork_write.counters.cow_blocks_copied_total - cow_before;
        if block_tokens > 1 {
            assert_eq!(cow_delta, 1);
            assert_ne!(
                fork_reply.block_ids[source_blocks.len() - 1],
                source_blocks[source_blocks.len() - 1]
            );
        } else {
            assert_eq!(cow_delta, 0);
            assert_eq!(fork_reply.block_ids.len(), source_blocks.len() + 1);
        }
        assert_eq!(
            snapshot_sequence(&after_fork_write, 0).managed_block_ids,
            source_blocks
        );
        let finish = service
            .cuda_paged_kv_finish_sequence(0)
            .expect("finish geometry source");
        assert!(finish.shared_blocks_retained >= 1);
        let unload = service
            .cuda_paged_kv_unload_sequence(1)
            .expect("unload geometry fork");
        assert_eq!(unload.shared_blocks_retained, 0);

        // Context limit: context+1 is rejected before allocation/mutation.
        let err = service
            .cuda_paged_kv_begin_sequence(&prompt_tokens, Some(0), Some(context + 1))
            .expect_err("context+1 must be rejected");
        assert!(matches!(err, ServiceError::Configuration(_)), "{err:?}");
        let clean = service
            .cuda_paged_kv_snapshot()
            .expect("snapshot")
            .expect("attached");
        assert!(clean.sequences.is_empty());
        assert!(clean.blocks.is_empty());
        assert_eq!(clean.budget.used_bytes, 0);
        assert!(clean.consistency.as_ref().is_some_and(|check| check.ok));

        // Context boundary itself is accepted with exact block geometry.
        let boundary_reply = service
            .cuda_paged_kv_begin_sequence(&prompt_tokens, Some(0), Some(context))
            .expect("context boundary accepted");
        let context_blocks = context.div_ceil(block_tokens);
        assert_eq!(boundary_reply.block_ids.len() as u32, context_blocks);
        assert_eq!(boundary_reply.capacity_tokens, context_blocks * block_tokens);
        service
            .cuda_paged_kv_cancel_sequence(0)
            .expect("cancel boundary sequence");
        expect_cleanup(&mut service);
        service.unload();
        drop(service);
        eprintln!(
            "M34 geometry OK: block_tokens={block_tokens} block_bytes={block_bytes} final_partial_committed={committed} context={context} context_blocks={context_blocks} cow_copied_delta={cow_delta} cleanup=complete"
        );
    }
}

#[test]
#[ignore = "requires FORGE_M33_LLAMA_MODEL/FORGE_PAGED_KV_LLAMA_MODEL (SmolLM2), CUDA R14 native build and RTX 3050"]
fn cuda_paged_kv_m34_capacity_budget_geometry_and_allocation_rollback() {
    let Some(path) = path_from_env(&[
        "FORGE_M33_LLAMA_MODEL",
        "FORGE_PAGED_KV_LLAMA_MODEL",
    ]) else {
        eprintln!("SKIP: FORGE_M33_LLAMA_MODEL not set");
        return;
    };
    let context = 256u32;
    let prompt = [1u32, 2, 3, 4];
    let block_tokens = 64u32;
    let base_input = input_for(&path, context, block_tokens, KvCacheType::F16);
    let block_bytes = layout_block_bytes(&path, &base_input, KvCacheType::F16);
    let exact_blocks = context.div_ceil(block_tokens);
    assert_eq!(exact_blocks, 4);
    let exact_budget = block_bytes * u64::from(exact_blocks);

    // Exact geometry budget admits the complete 16-token / 4-block sequence.
    let mut exact = build_service(
        &path,
        &base_input,
        FlashAttentionMode::Disabled,
        true,
        2,
        Some(paged_config(&base_input, Some(exact_budget), 0)),
    );
    let preflight = exact.cuda_paged_kv_preflight(&GpuPagedKvAdmissionRequest::BeginSequence {
        sequence: Some(0),
        required_tokens: context,
        device_selector: None,
    });
    assert!(preflight.accepted, "{preflight:?}");
    assert_eq!(preflight.block_tokens, block_tokens);
    assert_eq!(preflight.block_bytes, block_bytes);
    assert_eq!(preflight.context_per_sequence, context);
    assert_eq!(preflight.logical_blocks_required, exact_blocks);
    assert_eq!(preflight.new_blocks_required, exact_blocks);
    assert_eq!(preflight.new_bytes_required, exact_budget);
    assert_eq!(preflight.available_bytes_at_evaluation, exact_budget);
    let begin = exact
        .cuda_paged_kv_begin_sequence(&prompt, Some(0), Some(context))
        .expect("exact budget begin");
    assert_eq!(begin.block_ids.len() as u32, exact_blocks);
    assert_eq!(begin.capacity_tokens, exact_blocks * block_tokens);
    let mut committed = prompt.len() as u32;
    for chunk in [&[5u32, 6, 7, 8][..], &[9, 10, 11, 12][..]] {
        let reply = decode_verified(
            &mut exact,
            0,
            chunk,
            &mut committed,
            block_tokens,
            block_bytes,
        );
        assert_eq!(reply.committed_tokens, committed);
    }
    assert_eq!(committed, 12);
    let full = exact
        .cuda_paged_kv_snapshot()
        .expect("snapshot")
        .expect("attached");
    assert_eq!(full.budget.used_bytes, exact_budget);
    assert_eq!(full.budget.available_bytes, 0);
    assert_eq!(full.layout.total_block_bytes, block_bytes);
    assert!(full.consistency.as_ref().is_some_and(|check| check.ok));
    let overflow_len = (context - committed + 1) as usize;
    let decode_over = exact
        .cuda_paged_kv_decode_sequence(0, &vec![17u32; overflow_len])
        .expect_err("decode beyond effective context must reject");
    match decode_over {
        ServiceError::AdmissionRejected(decision) => {
            assert_eq!(
                decision.rejection.expect("rejection").code,
                GpuAdmissionRejectionCode::ContextLimitExceeded
            );
            assert_eq!(decision.block_tokens, block_tokens);
            assert_eq!(decision.block_bytes, block_bytes);
            assert_eq!(decision.context_per_sequence, context);
        }
        other => panic!("unexpected context rejection: {other:?}"),
    }
    let after_over = exact
        .cuda_paged_kv_snapshot()
        .expect("snapshot")
        .expect("attached");
    assert_eq!(
        snapshot_sequence(&after_over, 0).managed_committed_tokens,
        committed
    );
    assert_eq!(after_over.budget.used_bytes, exact_budget);
    exact
        .cuda_paged_kv_finish_sequence(0)
        .expect("finish exact sequence");
    expect_cleanup(&mut exact);
    exact.unload();
    drop(exact);

    // One byte below the exact geometry budget rejects before allocation,
    // leaves clean state, and still admits a smaller 3-block sequence.
    let short_budget = exact_budget - 1;
    let mut short = build_service(
        &path,
        &base_input,
        FlashAttentionMode::Disabled,
        true,
        2,
        Some(paged_config(&base_input, Some(short_budget), 0)),
    );
    let rejected = short.cuda_paged_kv_preflight(&GpuPagedKvAdmissionRequest::BeginSequence {
        sequence: Some(0),
        required_tokens: context,
        device_selector: None,
    });
    assert!(!rejected.accepted);
    let rejection = rejected.rejection.as_ref().expect("rejection");
    assert_eq!(rejection.code, GpuAdmissionRejectionCode::BudgetInsufficient);
    assert_eq!(rejected.logical_blocks_required, exact_blocks);
    assert_eq!(rejected.new_bytes_required, exact_budget);
    assert_eq!(rejected.available_bytes_at_evaluation, short_budget);
    assert_eq!(rejection.block_tokens, block_tokens);
    assert_eq!(rejection.block_bytes, block_bytes);
    assert_eq!(rejection.context_per_sequence, context);
    let err = short
        .cuda_paged_kv_begin_sequence(&prompt, Some(0), Some(context))
        .expect_err("short budget must reject");
    assert!(matches!(err, ServiceError::AdmissionRejected(_)));
    let clean = short
        .cuda_paged_kv_snapshot()
        .expect("snapshot")
        .expect("attached");
    assert!(clean.sequences.is_empty());
    assert!(clean.blocks.is_empty());
    assert_eq!(clean.budget.used_bytes, 0);
    assert!(clean.consistency.as_ref().is_some_and(|check| check.ok));
    let recovered = short
        .cuda_paged_kv_begin_sequence(&prompt, Some(0), Some(192))
        .expect("smaller 3-block sequence admitted");
    assert_eq!(recovered.block_ids.len(), 3);
    assert_eq!(recovered.capacity_tokens, 192);
    short
        .cuda_paged_kv_finish_sequence(0)
        .expect("finish recovered sequence");
    expect_cleanup(&mut short);
    short.unload();
    drop(short);

    // Larger block geometry doubles per-block bytes for the same context and
    // cannot fit the smaller geometry's one-block budget.
    let geom_small = input_for(&path, context, 256, KvCacheType::F16);
    let geom_large = input_for(&path, context, 512, KvCacheType::F16);
    let block_bytes_small = layout_block_bytes(&path, &geom_small, KvCacheType::F16);
    let block_bytes_large = layout_block_bytes(&path, &geom_large, KvCacheType::F16);
    assert_eq!(block_bytes_large, block_bytes_small * 2);
    let geom_budget = block_bytes_small;
    let mut oversized = build_service(
        &path,
        &geom_large,
        FlashAttentionMode::Disabled,
        true,
        1,
        Some(paged_config(&geom_large, Some(geom_budget), 0)),
    );
    let geometry_rejection =
        oversized.cuda_paged_kv_preflight(&GpuPagedKvAdmissionRequest::BeginSequence {
            sequence: Some(0),
            required_tokens: context,
            device_selector: None,
        });
    assert!(!geometry_rejection.accepted);
    let rejection = geometry_rejection.rejection.as_ref().expect("rejection");
    assert_eq!(rejection.code, GpuAdmissionRejectionCode::BudgetInsufficient);
    assert_eq!(rejection.block_tokens, 512);
    assert_eq!(rejection.block_bytes, block_bytes_large);
    assert_eq!(geometry_rejection.new_bytes_required, block_bytes_large);
    assert_eq!(geometry_rejection.available_bytes_at_evaluation, geom_budget);
    let geom_err = oversized
        .cuda_paged_kv_begin_sequence(&prompt, Some(0), Some(context))
        .expect_err("oversized geometry budget must reject");
    assert!(matches!(geom_err, ServiceError::AdmissionRejected(_)));
    let geom_clean = oversized
        .cuda_paged_kv_snapshot()
        .expect("snapshot")
        .expect("attached");
    assert!(geom_clean.sequences.is_empty());
    assert!(geom_clean.blocks.is_empty());
    assert_eq!(geom_clean.budget.used_bytes, 0);
    expect_cleanup(&mut oversized);
    oversized.unload();
    drop(oversized);

    // Read-only capacity diagnostics expose the same geometry/ledger boundary
    // without initializing a runtime.
    let geom_config = paged_config(&geom_large, Some(geom_budget), 0);
    let report = inspect_cuda_paged_kv_readiness(&path, &geom_config, Some("cuda:0"))
        .expect("readiness report");
    assert_eq!(
        report.model_configuration_capability.label(),
        "supported"
    );
    let capacity = report.capacity_assessment.expect("capacity assessment");
    assert_eq!(
        capacity.code,
        CudaPagedKvCapacityCode::VramLedgerInsufficientForContextGeometry
    );
    assert_eq!(capacity.kv_type_k, "f16");
    assert_eq!(capacity.kv_type_v, "f16");
    assert_eq!(capacity.block_tokens, 512);
    assert_eq!(capacity.block_bytes, Some(block_bytes_large));
    let context_max = report
        .architecture
        .as_ref()
        .and_then(|arch| arch.context_max)
        .expect("context max");
    assert_eq!(capacity.context_max_tokens, Some(context_max));
    assert_eq!(
        capacity.blocks_required_for_context_max,
        Some(context_max.div_ceil(512))
    );
    assert_eq!(capacity.effective_ledger_capacity_bytes, Some(geom_budget));
    assert_eq!(
        capacity.effective_ledger_blocks,
        Some(geom_budget / block_bytes_large)
    );
    assert_eq!(capacity.geometry_fits_effective_ledger, Some(false));
    assert!(capacity.detail.contains("block_tokens 512"));
    match (capacity.device_free_bytes, capacity.capacity_information) {
        (Some(_), CudaPagedKvCapacityInformation::DeviceTotalAndFreeKnown) => {}
        (None, CudaPagedKvCapacityInformation::DeviceTotalKnownFreeUnknown) => {}
        other => panic!("unexpected capacity information: {other:?}"),
    }
    eprintln!(
        "M34 capacity diagnostics OK: block_bytes={block_bytes_large} budget={geom_budget} context_max={context_max} required_blocks={} ledger_blocks={:?} code={} information={}",
        context_max.div_ceil(512),
        capacity.effective_ledger_blocks,
        capacity.code.label(),
        capacity.capacity_information.label()
    );

    // Direct manager allocation failure after a partial reservation rolls back
    // the first block and budget cleanly; mismatched manager layouts fail fast.
    let direct_input = input_for(&path, context, 4, KvCacheType::F16);
    let direct_block_bytes = layout_block_bytes(&path, &direct_input, KvCacheType::F16);
    let (model, mut session, runtime, mut manager) =
        build_direct_session_and_manager(&path, &direct_input, 2, Some(direct_block_bytes));
    let allocation_error = manager
        .allocate_blocks(&mut session, 2)
        .expect_err("second block exceeds one-block ledger");
    assert!(matches!(allocation_error, CudaPagedKvError::Budget(_)), "{allocation_error:?}");
    let rollback = manager.snapshot(Some(&session)).expect("snapshot");
    assert!(rollback.blocks.is_empty());
    assert!(rollback.sequences.is_empty());
    assert_eq!(rollback.budget.used_bytes, 0);
    assert_eq!(rollback.budget.reserved_bytes, 0);
    assert!(rollback.consistency.as_ref().is_some_and(|check| check.ok));
    let cleanup = manager.cleanup(&mut session).expect("cleanup");
    assert!(cleanup.complete, "{:?}", cleanup.errors);
    assert_eq!(cleanup.budget_after.used_bytes, 0);
    assert_eq!(cleanup.blocks_remaining, 0);
    let mut mismatched = manager.layout();
    mismatched.dtype_v = DType::BF16;
    let mismatch_error = match CudaPagedKvManager::new(
        runtime.runtime_arc(),
        runtime.device_id(),
        runtime.device_snapshot(),
        mismatched,
        manager.budget().clone(),
    ) {
        Ok(_) => panic!("mismatched K/V manager layout must fail"),
        Err(error) => error,
    };
    assert!(matches!(mismatch_error, CudaPagedKvError::Unsupported(_)));
    assert!(mismatch_error.to_string().contains("equal K/V dtypes"));
    let stats = runtime.runtime().stats().expect("runtime stats");
    assert_eq!(stats.current_owned_bytes, 0);
    assert_eq!(stats.inflight_operations, 0);
    drop(manager);
    drop(session);
    drop(model);
    runtime.shutdown().expect("runtime shutdown");
    eprintln!(
        "M34 allocation rollback OK: budget={direct_block_bytes} rollback_used=0 mismatch_rejected=true runtime_owned=0"
    );
}
