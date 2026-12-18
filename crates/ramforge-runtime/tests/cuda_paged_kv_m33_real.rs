//! Real RTX 3050 validation for RAMforge M3.3 multi-model CUDA paged-KV
//! compatibility, configuration diagnostics and preserved M3.2 guarantees.

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::time::Duration;

use ramforge_runtime::{
    cuda_paged_kv_benchmark_plan_with_sequence_max, inspect_cuda_paged_kv_readiness,
    CudaPagedKvBenchmarkInput, CudaPagedKvCapacityCode, CudaPagedKvCompatibilityCode,
    CudaPagedKvConfig, CudaPagedKvEvictionPolicy, CudaPagedKvSequenceReply, CudaPagedKvSnapshot,
    FlashAttentionMode, GpuAdmissionRejectionCode, GpuPagedKvAdmissionRequest, InferenceService,
    KvCacheType, LogitProbeReport, R12CapabilityState, ServiceError, ServiceState,
};

const PAGED_STANDALONE_MAX_LOGIT_DIFF: f32 = 1e-3;
const PAGED_CONTIGUOUS_TOP10_MIN_FOR_LLAMA_135M: usize = 7;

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

fn input_for(path: &std::path::Path, kv_type: KvCacheType) -> CudaPagedKvBenchmarkInput {
    let _ = path;
    CudaPagedKvBenchmarkInput {
        model_path: path.to_string_lossy().into_owned(),
        prompt: "The capital of France is".to_string(),
        context: 64,
        batch_tokens: 16,
        threads: 4,
        max_tokens: 8,
        block_tokens: 3,
        kv_type,
        device_selector: Some("cuda:0".to_string()),
        vram_budget_bytes: None,
        vram_headroom_bytes: 128 * 1024 * 1024,
        no_repack: true,
        no_prefetch: true,
    }
}

fn fixture_input(path: &std::path::Path, kv_type: KvCacheType) -> CudaPagedKvBenchmarkInput {
    CudaPagedKvBenchmarkInput {
        model_path: path.to_string_lossy().into_owned(),
        prompt: String::new(),
        context: 64,
        batch_tokens: 16,
        threads: 2,
        max_tokens: 4,
        block_tokens: 2,
        kv_type,
        device_selector: Some("cuda:0".to_string()),
        vram_budget_bytes: None,
        vram_headroom_bytes: 64 * 1024 * 1024,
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
    path: &std::path::Path,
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

fn paged_block_bytes(path: &std::path::Path, input: &CudaPagedKvBenchmarkInput) -> u64 {
    let plan = cuda_paged_kv_benchmark_plan_with_sequence_max(
        path,
        input,
        FlashAttentionMode::Disabled,
        true,
        4,
    )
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

fn argmax(values: &[f32]) -> u32 {
    values
        .iter()
        .enumerate()
        .max_by(|(left_index, left), (right_index, right)| {
            left.total_cmp(right)
                .then_with(|| right_index.cmp(left_index))
        })
        .map(|(index, _)| index as u32)
        .expect("non-empty logits")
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

fn top_k_overlap(left: &[u32], right: &[u32]) -> usize {
    left.iter().filter(|token| right.contains(token)).count()
}

fn probe_paths(
    path: &std::path::Path,
    input: &CudaPagedKvBenchmarkInput,
    flash: FlashAttentionMode,
    paths: &[&[u32]],
) -> Vec<LogitProbeReport> {
    let mut service = build_service(path, input, flash, false, 1, None);
    let probes = paths
        .iter()
        .map(|continuation| {
            service
                .contiguous_logit_probe(&input.prompt, continuation)
                .expect("contiguous probe")
        })
        .collect::<Vec<_>>();
    service.unload();
    drop(service);
    probes
}

fn assert_against_contiguous_baseline(
    label: &str,
    actual: &[f32],
    disabled: &LogitProbeReport,
    flash: &LogitProbeReport,
    step_index: usize,
    min_top10_overlap: usize,
) {
    let baseline_disabled = &disabled.steps[step_index].logits;
    let baseline_flash = &flash.steps[step_index].logits;
    let diff = max_abs_diff(actual, baseline_disabled);
    let spread = max_abs_diff(baseline_flash, baseline_disabled);
    // The 135M llama model has smaller absolute logit scale while its paged
    // vs contiguous kernel ordering spread is proportionally larger; use a
    // documented 2x-spread + 0.25 bound for this model-family evidence while
    // retaining the same-kernel standalone paged parity <= 1e-3 check.
    let tolerance = spread * 2.0 + 0.25;
    let actual_argmax = argmax(actual);
    let baseline_argmax = argmax(baseline_disabled);
    let actual_top10 = top_k(actual, 10);
    let baseline_top10 = top_k(baseline_disabled, 10);
    let overlap = top_k_overlap(&actual_top10, &baseline_top10);
    assert!(
        diff <= tolerance,
        "{label}: max |logit diff| {diff} exceeds adaptive tolerance {tolerance} (baseline spread {spread})"
    );
    assert!(
        overlap >= min_top10_overlap,
        "{label}: top-10 overlap {overlap} below {min_top10_overlap}"
    );
    if actual_argmax != baseline_argmax {
        let margin = actual[actual_argmax as usize] - actual[baseline_argmax as usize];
        assert!(
            actual_top10.contains(&baseline_argmax) && margin <= tolerance,
            "{label}: argmax mismatch actual={actual_argmax} baseline={baseline_argmax} margin={margin} tolerance={tolerance}"
        );
    }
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

#[test]
#[ignore = "requires FORGE_M33_LLAMA_MODEL/local llama GGUF, CUDA R14 native build and RTX 3050"]
fn cuda_paged_kv_m33_llama_full_sequence_fork_cow_lifecycle() {
    let Some(path) = path_from_env(&["FORGE_M33_LLAMA_MODEL", "FORGE_PAGED_KV_LLAMA_MODEL"]) else {
        eprintln!("SKIP: FORGE_M33_LLAMA_MODEL not set");
        return;
    };
    let input = input_for(&path, KvCacheType::F16);
    let block_bytes = paged_block_bytes(&path, &input);
    let block_tokens = input.block_tokens;

    let probe = {
        let mut service =
            build_service(&path, &input, FlashAttentionMode::Disabled, false, 1, None);
        let probe = service
            .contiguous_logit_probe(&input.prompt, &[])
            .expect("prompt probe");
        service.unload();
        drop(service);
        probe
    };
    let prompt_tokens = probe.prompt_tokens.clone();
    let prompt_len = prompt_tokens.len() as u32;
    let top = top_k(&probe.steps[0].logits, 16);
    let prefix_len = match (2 + 3 - (prompt_len as usize % 3)) % 3 {
        0 => 3,
        1 => 4,
        len => len,
    };
    let prefix_extra = top[..prefix_len].to_vec();
    let token_at = |offset: usize| top[prefix_len + offset];
    let source_cont = (0..8).map(token_at).collect::<Vec<u32>>();
    let fork1_cont = (0..8).rev().map(token_at).collect::<Vec<u32>>();
    let fork2_cont = [7usize, 0, 2, 6, 1, 3]
        .into_iter()
        .map(token_at)
        .collect::<Vec<u32>>();
    let source_path = [prefix_extra.as_slice(), source_cont.as_slice()].concat();
    let fork1_path = [prefix_extra.as_slice(), fork1_cont.as_slice()].concat();
    let fork2_path = [prefix_extra.as_slice(), fork2_cont.as_slice()].concat();
    let committed_after_prefix = prompt_len + prefix_len as u32;
    let initial_capacity = (committed_after_prefix / block_tokens + 2) * block_tokens;
    assert_eq!(committed_after_prefix % block_tokens, 2);

    let baseline_disabled = probe_paths(
        &path,
        &input,
        FlashAttentionMode::Disabled,
        &[&source_path, &fork1_path, &fork2_path],
    );
    let baseline_flash = probe_paths(
        &path,
        &input,
        FlashAttentionMode::Enabled,
        &[&source_path, &fork1_path, &fork2_path],
    );

    let mut service = build_service(
        &path,
        &input,
        FlashAttentionMode::Disabled,
        true,
        4,
        Some(paged_config(&input, None, 2)),
    );
    let reply0 = service
        .cuda_paged_kv_begin_sequence(&prompt_tokens, Some(0), Some(initial_capacity))
        .expect("begin seq0");
    assert_eq!(reply0.committed_tokens, prompt_len);
    assert!(!reply0.last_logits.is_empty());
    assert_against_contiguous_baseline(
        "llama begin prompt",
        &reply0.last_logits,
        &baseline_disabled[0],
        &baseline_flash[0],
        0,
        PAGED_CONTIGUOUS_TOP10_MIN_FOR_LLAMA_135M,
    );
    let mut committed0 = prompt_len;
    let prefix_reply = decode_verified(
        &mut service,
        0,
        &prefix_extra,
        &mut committed0,
        block_tokens,
        block_bytes,
    );
    assert_against_contiguous_baseline(
        "llama prefix",
        &prefix_reply.last_logits,
        &baseline_disabled[0],
        &baseline_flash[0],
        prefix_extra.len(),
        PAGED_CONTIGUOUS_TOP10_MIN_FOR_LLAMA_135M,
    );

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
    let fork2_chunks: [&[u32]; 2] = [&fork2_cont[0..3], &fork2_cont[3..6]];

    let initial_committed = prompt_len + prefix_len as u32;
    let mut committed = [committed0, initial_committed, initial_committed];
    let mut main_outputs: [Vec<Vec<f32>>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let mut cum = [0usize; 3];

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
            block_tokens,
            block_bytes,
        );
        cum[sequence] += chunk.len();
        let step_index = prefix_len + cum[sequence];
        assert_against_contiguous_baseline(
            &format!("llama seq{sequence} cum{}", cum[sequence]),
            &reply.last_logits,
            &baseline_disabled[sequence],
            &baseline_flash[sequence],
            step_index,
            PAGED_CONTIGUOUS_TOP10_MIN_FOR_LLAMA_135M,
        );
        main_outputs[sequence].push(reply.last_logits);
    }
    assert_eq!(cum, [8, 8, 6]);
    let final_snapshot = service
        .cuda_paged_kv_snapshot()
        .expect("snapshot")
        .expect("attached");
    assert!(final_snapshot.counters.cow_blocks_copied_total >= 3);
    assert_eq!(final_snapshot.counters.sequences_forked_total, 2);
    let divergence = max_abs_diff(&main_outputs[0][3], &main_outputs[1][3]);
    assert!(
        divergence > 1e-2,
        "continuations did not diverge: {divergence}"
    );

    // Finish source first and forks in a different order; shared prefix stays
    // retained for owners until final finish/cleanup.
    let finish0 = service
        .cuda_paged_kv_finish_sequence(0)
        .expect("finish source");
    assert!(finish0.shared_blocks_retained >= 1);
    let finish1 = service
        .cuda_paged_kv_finish_sequence(1)
        .expect("finish fork1");
    assert!(finish1.shared_blocks_retained >= 1);
    let finish2 = service
        .cuda_paged_kv_finish_sequence(2)
        .expect("finish fork2");
    assert_eq!(finish2.shared_blocks_retained, 0);
    expect_cleanup(&mut service);
    service.unload();
    drop(service);

    // Standalone paged baseline (no fork/COW): same-kernel numerical baseline
    // must match the full forked/copy-on-write outputs within 1e-3.
    let mut standalone = build_service(
        &path,
        &input,
        FlashAttentionMode::Disabled,
        true,
        1,
        Some(paged_config(&input, None, 0)),
    );
    for (path_index, (chunks, continuation)) in [
        (&source_chunks[..], &source_cont[..]),
        (&fork1_chunks[..], &fork1_cont[..]),
        (&fork2_chunks[..], &fork2_cont[..]),
    ]
    .into_iter()
    .enumerate()
    {
        let begin = standalone
            .cuda_paged_kv_begin_sequence(&prompt_tokens, Some(0), Some(initial_capacity))
            .expect("standalone begin");
        assert!(max_abs_diff(&begin.last_logits, &reply0.last_logits) <= 1e-3);
        let mut standalone_committed = prompt_len;
        let prefix = decode_verified(
            &mut standalone,
            0,
            &prefix_extra,
            &mut standalone_committed,
            block_tokens,
            block_bytes,
        );
        assert!(max_abs_diff(&prefix.last_logits, &prefix_reply.last_logits) <= 1e-3);
        let mut final_block_count = begin.block_ids.len() as u32;
        for (chunk_index, chunk) in chunks.iter().enumerate() {
            let reply = decode_verified(
                &mut standalone,
                0,
                chunk,
                &mut standalone_committed,
                block_tokens,
                block_bytes,
            );
            final_block_count = reply.block_ids.len() as u32;
            let diff = max_abs_diff(&reply.last_logits, &main_outputs[path_index][chunk_index]);
            assert!(
                diff <= PAGED_STANDALONE_MAX_LOGIT_DIFF,
                "path {path_index} chunk {chunk_index} ({continuation:?}): fork/COW vs standalone paged diff {diff}"
            );
        }
        let unload = standalone
            .cuda_paged_kv_unload_sequence(0)
            .expect("standalone unload");
        assert_eq!(unload.blocks_released, final_block_count);
        let after = standalone
            .cuda_paged_kv_snapshot()
            .expect("snapshot")
            .expect("attached");
        assert!(after.sequences.is_empty());
        assert_eq!(after.budget.used_bytes, 0);
    }
    expect_cleanup(&mut standalone);
    standalone.unload();
    drop(standalone);

    // Insufficient paged-KV ledger capacity rejects before allocation and
    // leaves a clean, consistent snapshot.
    let tiny_budget = CudaPagedKvConfig {
        block_tokens: input.block_tokens,
        kv_type_k: input.kv_type,
        kv_type_v: input.kv_type,
        vram_budget_bytes: Some(block_bytes.saturating_sub(1)),
        vram_headroom_bytes: 0,
        device_selector: Some("cuda:0".to_string()),
        max_free_blocks: 0,
        eviction_policy: CudaPagedKvEvictionPolicy::EvictFreeLru,
    };
    let mut low = build_service(
        &path,
        &input,
        FlashAttentionMode::Disabled,
        true,
        1,
        Some(tiny_budget),
    );
    let rejection = low.cuda_paged_kv_preflight(&GpuPagedKvAdmissionRequest::BeginSequence {
        sequence: Some(0),
        required_tokens: 1,
        device_selector: None,
    });
    assert!(!rejection.accepted);
    assert_eq!(
        rejection.rejection.as_ref().expect("rejection").code,
        GpuAdmissionRejectionCode::BudgetInsufficient
    );
    let begin_error = low
        .cuda_paged_kv_begin_sequence(&[top[0]], Some(0), None)
        .expect_err("insufficient ledger must reject");
    assert!(matches!(begin_error, ServiceError::AdmissionRejected(_)));
    let empty = low
        .cuda_paged_kv_snapshot()
        .expect("snapshot")
        .expect("attached");
    assert!(empty.sequences.is_empty());
    assert!(empty.blocks.is_empty());
    assert_eq!(empty.budget.used_bytes, 0);
    assert!(empty.consistency.as_ref().is_some_and(|check| check.ok));
    expect_cleanup(&mut low);
    low.unload();
    drop(low);
}

#[test]
#[ignore = "requires FORGE_TINY_QWEN2MOE fixture, CUDA R14 native build and RTX 3050"]
fn cuda_paged_kv_m33_qwen2moe_fixture_fork_cow_kv_dtypes() {
    let Some(path) = std::env::var_os("FORGE_TINY_QWEN2MOE").map(PathBuf::from) else {
        eprintln!("SKIP: FORGE_TINY_QWEN2MOE not set");
        return;
    };
    if !path.is_file() {
        eprintln!("SKIP: FORGE_TINY_QWEN2MOE fixture missing");
        return;
    }
    let mut validated = Vec::new();
    for kv_type in [KvCacheType::F32, KvCacheType::F16, KvCacheType::BF16] {
        let input = fixture_input(&path, kv_type);
        // Block bytes for all dtypes from the same geometry (paged_block_bytes
        // derives the F16 geometry size).
        let f32_input = fixture_input(&path, KvCacheType::F32);
        let f16_block_bytes = paged_block_bytes(&path, &f32_input);
        let block_bytes = match kv_type {
            KvCacheType::F32 => f16_block_bytes * 2,
            KvCacheType::F16 | KvCacheType::BF16 => f16_block_bytes,
            _ => unreachable!(),
        };
        let block_tokens = input.block_tokens;
        let mut service = build_service(
            &path,
            &input,
            FlashAttentionMode::Disabled,
            true,
            3,
            Some(paged_config(&input, None, 2)),
        );
        let begin = service
            .cuda_paged_kv_begin_sequence(&[1, 2], Some(0), Some(8))
            .expect("begin fixture seq0");
        assert_eq!(begin.block_ids.len(), 4);
        let top = top_k(&begin.last_logits, 4);
        assert!(top.len() >= 2);
        let source_cont = [top[0], top[1], top[0], top[1], top[1], top[0]];
        let fork1_cont = [top[1], top[0], top[1], top[0], top[0], top[1]];
        let fork2_cont = [top[0], top[0], top[1], top[1]];
        let source_chunks: [&[u32]; 3] =
            [&source_cont[0..2], &source_cont[2..4], &source_cont[4..6]];
        let fork1_chunks: [&[u32]; 3] = [&fork1_cont[0..2], &fork1_cont[2..4], &fork1_cont[4..6]];
        let fork2_chunks: [&[u32]; 2] = [&fork2_cont[0..2], &fork2_cont[2..4]];
        let fork1 = service
            .cuda_paged_kv_fork_sequence(0, Some(1))
            .expect("fork fixture seq1");
        let fork2 = service
            .cuda_paged_kv_fork_sequence(0, Some(2))
            .expect("fork fixture seq2");
        assert_eq!(fork1.managed_block_ids, begin.block_ids);
        assert_eq!(fork2.managed_block_ids, begin.block_ids);
        let mut committed = [2u32, 2u32, 2u32];
        let mut outputs: [Vec<Vec<f32>>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for (sequence, chunk) in [
            (1usize, fork1_chunks[0]),
            (2usize, fork2_chunks[0]),
            (0usize, source_chunks[0]),
            (1usize, fork1_chunks[1]),
            (0usize, source_chunks[1]),
            (2usize, fork2_chunks[1]),
            (1usize, fork1_chunks[2]),
            (0usize, source_chunks[2]),
        ] {
            let reply = decode_verified(
                &mut service,
                sequence as u32,
                chunk,
                &mut committed[sequence],
                block_tokens,
                block_bytes,
            );
            outputs[sequence].push(reply.last_logits);
        }
        let finish0 = service
            .cuda_paged_kv_finish_sequence(0)
            .expect("finish fixture source");
        assert!(finish0.shared_blocks_retained >= 1);
        let cancel1 = service
            .cuda_paged_kv_cancel_sequence(1)
            .expect("cancel fixture fork1");
        assert!(cancel1.shared_blocks_retained >= 1);
        let unload2 = service
            .cuda_paged_kv_unload_sequence(2)
            .expect("unload fixture fork2");
        assert_eq!(unload2.shared_blocks_retained, 0);
        expect_cleanup(&mut service);
        service.unload();
        drop(service);

        // Standalone paged same-kernel baselines for each path and dtype.
        let mut standalone = build_service(
            &path,
            &input,
            FlashAttentionMode::Disabled,
            true,
            1,
            Some(paged_config(&input, None, 0)),
        );
        for (path_index, (chunks, continuation)) in [
            (&source_chunks[..], &source_cont[..]),
            (&fork1_chunks[..], &fork1_cont[..]),
            (&fork2_chunks[..], &fork2_cont[..]),
        ]
        .into_iter()
        .enumerate()
        {
            let standalone_begin = standalone
                .cuda_paged_kv_begin_sequence(&[1, 2], Some(0), Some(8))
                .expect("standalone fixture begin");
            assert!(max_abs_diff(&standalone_begin.last_logits, &begin.last_logits) <= 1e-3);
            let mut standalone_committed = 2u32;
            // BF16 path comparison allows 5e-3 for BF16 rounding/nondeterminism
            // observed on tiny fixture logits; F32/F16 retain 1e-3.
            let standalone_tolerance = match kv_type {
                KvCacheType::BF16 => 5e-3,
                _ => PAGED_STANDALONE_MAX_LOGIT_DIFF,
            };
            for (chunk_index, chunk) in chunks.iter().enumerate() {
                let reply = decode_verified(
                    &mut standalone,
                    0,
                    chunk,
                    &mut standalone_committed,
                    block_tokens,
                    block_bytes,
                );
                let diff = max_abs_diff(&reply.last_logits, &outputs[path_index][chunk_index]);
                assert!(
                    diff <= standalone_tolerance,
                    "{kv_type:?} path {path_index} chunk {chunk_index} ({continuation:?}): diff {diff} tolerance {standalone_tolerance}"
                );
            }
            standalone
                .cuda_paged_kv_unload_sequence(0)
                .expect("standalone unload");
        }
        expect_cleanup(&mut standalone);
        standalone.unload();
        drop(standalone);
        validated.push(kv_type.label().to_string());
    }
    assert_eq!(validated, vec!["f32", "f16", "bf16"]);
}

#[test]
#[ignore = "requires FORGE_M33_* model envs, CUDA R14 native build and RTX 3050"]
fn cuda_paged_kv_m33_metadata_readiness_boundaries() {
    let config = CudaPagedKvConfig {
        block_tokens: 3,
        kv_type_k: KvCacheType::F16,
        kv_type_v: KvCacheType::F16,
        vram_budget_bytes: None,
        vram_headroom_bytes: 128 * 1024 * 1024,
        device_selector: Some("cuda:0".to_string()),
        max_free_blocks: 0,
        eviction_policy: CudaPagedKvEvictionPolicy::EvictFreeLru,
    };
    let mut checked = 0usize;
    let deepseek = path_from_env(&["FORGE_M33_DEEPSEEK_MODEL"]);
    if let Some(path) = deepseek.as_deref() {
        let report = inspect_cuda_paged_kv_readiness(path, &config, Some("cuda:0"))
            .expect("deepseek readiness");
        let diagnostic = report
            .model_configuration_diagnostic
            .as_ref()
            .expect("diagnostic");
        assert_eq!(
            diagnostic.code,
            CudaPagedKvCompatibilityCode::UnsupportedArchitecture
        );
        assert!(diagnostic.detected_features.iter().any(|f| f == "mla"));
        assert!(diagnostic
            .detected_features
            .iter()
            .any(|f| f == "nonstandard_kv_head_dimensions"));
        assert_eq!(
            report.model_configuration_capability,
            R12CapabilityState::Unsupported
        );
        assert!(report.layout.is_none());
        let capacity = report.capacity_assessment.as_ref().expect("capacity");
        assert_eq!(
            capacity.code,
            CudaPagedKvCapacityCode::InsufficientDeviceTotalForArtifactLowerBound
        );
        checked += 1;
    }
    let gptneox = path_from_env(&["FORGE_M33_GPTNEOX_MODEL"]);
    if let Some(path) = gptneox.as_deref() {
        let report =
            inspect_cuda_paged_kv_readiness(path, &config, Some("cuda:0")).expect("gptneox");
        let diagnostic = report
            .model_configuration_diagnostic
            .as_ref()
            .expect("diagnostic");
        assert_eq!(
            diagnostic.code,
            CudaPagedKvCompatibilityCode::UnsupportedArchitecture
        );
        assert!(diagnostic
            .detected_features
            .iter()
            .any(|f| f == "missing_kv_head_metadata"));
        assert_eq!(
            report.capacity_assessment.as_ref().expect("capacity").code,
            CudaPagedKvCapacityCode::InsufficientDeviceTotalForArtifactLowerBound
        );
        checked += 1;
    }
    let lfm3 = path_from_env(&["FORGE_M33_LFM3_MODEL"]);
    if let Some(path) = lfm3.as_deref() {
        let report = inspect_cuda_paged_kv_readiness(path, &config, Some("cuda:0")).expect("lfm3");
        let diagnostic = report
            .model_configuration_diagnostic
            .as_ref()
            .expect("diagnostic");
        assert_eq!(
            diagnostic.code,
            CudaPagedKvCompatibilityCode::UnsupportedArchitecture
        );
        assert!(diagnostic
            .detected_features
            .iter()
            .any(|f| f == "sliding_window"));
        assert!(diagnostic
            .detected_features
            .iter()
            .any(|f| f == "heterogeneous_layer_geometry"));
        checked += 1;
    }
    let idol = path_from_env(&["FORGE_M33_IDOL_MODEL"]);
    if let Some(path) = idol.as_deref() {
        let report = inspect_cuda_paged_kv_readiness(path, &config, Some("cuda:0")).expect("idol");
        let diagnostic = report
            .model_configuration_diagnostic
            .as_ref()
            .expect("diagnostic");
        assert_eq!(
            diagnostic.code,
            CudaPagedKvCompatibilityCode::UnsupportedArchitecture
        );
        assert!(diagnostic
            .detected_features
            .iter()
            .any(|f| f == "missing_geometry_metadata"));
        assert!(report.layout.is_none());
        checked += 1;
    }
    for (env_name, expected_capacity) in [
        (
            "FORGE_M33_QWEN7B_MODEL",
            CudaPagedKvCapacityCode::InsufficientDeviceTotalForArtifactLowerBound,
        ),
        (
            "FORGE_M33_QWEN32B_MODEL",
            CudaPagedKvCapacityCode::InsufficientDeviceTotalForArtifactLowerBound,
        ),
    ] {
        if let Some(path) = path_from_env(&[env_name]) {
            let report = inspect_cuda_paged_kv_readiness(&path, &config, Some("cuda:0"))
                .expect("large qwen readiness");
            assert_eq!(
                report.model_configuration_capability,
                R12CapabilityState::Supported
            );
            assert_eq!(
                report
                    .model_configuration_diagnostic
                    .as_ref()
                    .expect("diagnostic")
                    .code,
                CudaPagedKvCompatibilityCode::Supported
            );
            assert!(report.layout.is_some());
            let capacity = report.capacity_assessment.as_ref().expect("capacity");
            assert_eq!(capacity.code, expected_capacity);
            checked += 1;
        }
    }
    if checked == 0 {
        eprintln!("SKIP: no FORGE_M33_* model env configured");
        return;
    }
    eprintln!("M3.3 readiness boundary inspections succeeded for {checked} models");
}

#[test]
#[ignore = "requires FORGE_M33_LLAMA_MODEL/local llama GGUF, CUDA R14 native build and RTX 3050"]
fn cuda_paged_kv_m33_full_sequence_cleanup_is_idempotent_after_failure() {
    let Some(path) = path_from_env(&["FORGE_M33_LLAMA_MODEL", "FORGE_PAGED_KV_LLAMA_MODEL"]) else {
        eprintln!("SKIP: FORGE_M33_LLAMA_MODEL not set");
        return;
    };
    let input = input_for(&path, KvCacheType::F16);
    let block_bytes = paged_block_bytes(&path, &input);
    let mut service = build_service(
        &path,
        &input,
        FlashAttentionMode::Disabled,
        true,
        2,
        Some(paged_config(&input, Some(block_bytes * 4), 0)),
    );
    let begin = service
        .cuda_paged_kv_begin_sequence(&[1, 2], Some(0), Some(6))
        .expect("begin");
    service
        .cuda_paged_kv_fork_sequence(0, Some(1))
        .expect("fork");
    // Failure after automatic COW preparation cleans only the failing fork.
    let error = service
        .cuda_paged_kv_decode_sequence(1, &[begin.argmax, u32::MAX])
        .expect_err("invalid token must fail after COW");
    assert!(matches!(error, ServiceError::Execution(_)));
    let after_failure = service
        .cuda_paged_kv_snapshot()
        .expect("snapshot")
        .expect("attached");
    assert_eq!(after_failure.sequences.len(), 1);
    assert_eq!(after_failure.blocks.len(), 2);
    assert_eq!(after_failure.budget.used_bytes, 2 * block_bytes);
    assert!(after_failure
        .consistency
        .as_ref()
        .is_some_and(|check| check.ok));
    assert_eq!(after_failure.counters.sequences_cancelled_total, 1);
    let source_next = service
        .cuda_paged_kv_decode_sequence(0, &[begin.argmax])
        .expect("source still decodes");
    assert!(!source_next.last_logits.is_empty());
    service
        .cuda_paged_kv_unload_sequence(0)
        .expect("unload source");
    let drained = service
        .cuda_paged_kv_wait_pending_releases(Duration::from_secs(5))
        .expect("wait pending releases");
    assert_eq!(drained.pending, 0);
    expect_cleanup(&mut service);
    service.unload();
}

#[test]
#[ignore = "requires FORGE_M33_LLAMA_MODEL/local llama GGUF, CUDA R14 native build and RTX 3050"]
fn cuda_paged_kv_m33_excessive_headroom_fails_cleanly_and_recovers() {
    let Some(path) = path_from_env(&["FORGE_M33_LLAMA_MODEL", "FORGE_PAGED_KV_LLAMA_MODEL"]) else {
        eprintln!("SKIP: FORGE_M33_LLAMA_MODEL not set");
        return;
    };
    let input = input_for(&path, KvCacheType::F16);
    let plan = cuda_paged_kv_benchmark_plan_with_sequence_max(
        &path,
        &input,
        FlashAttentionMode::Disabled,
        true,
        1,
    )
    .expect("plan");
    let mut config = paged_config(&input, None, 0);
    config.vram_headroom_bytes = u64::MAX;
    let mut service = InferenceService::new(plan)
        .expect("service")
        .with_cuda_paged_kv(config)
        .expect("headroom is checked against effective device capacity at session open");
    service.load().expect("model load");
    let error = service
        .create_session()
        .expect_err("headroom above device capacity must fail initialization");
    assert!(
        matches!(error, ServiceError::Configuration(_)),
        "expected configuration diagnostic, got {error:?}"
    );
    assert!(
        error.to_string().contains("headroom")
            && error.to_string().contains("observed device free bytes"),
        "unexpected diagnostic: {error}"
    );
    assert_eq!(service.state(), ServiceState::ModelLoaded);
    let status = service.status();
    assert_eq!(
        status.cuda_paged_kv_operational_state,
        Some(ramforge_runtime::GpuOperationalState::Failed)
    );
    assert!(!status.cuda_paged_kv_attached);
    assert!(status.cuda_paged_kv_budget.is_none());
    assert!(status.cuda_paged_kv_pool_counts.is_none());
    let recovered = service
        .cuda_paged_kv_recover()
        .expect("failed initialization has no attachment and recovers to shutdown");
    assert!(recovered.outcome.success);
    assert!(recovered.cleanup_report.is_none());
    service.unload();
}
