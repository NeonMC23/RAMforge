//! Real RTX 3050 validation for RAMforge M3.2 full-sequence GPU paged-KV
//! COW execution, multi-fork ownership transitions and lifecycle behavior.
//!
//! Evidence scope is the local Qwen2.5-1.5B-Instruct Q4_0 F16 model on the
//! RTX 3050 Laptop GPU with forgeCORE R14 `52dd15a...` and `native-r1211`.
//! All GPU paths use real forgeCORE public paged-KV APIs through RAMforge's
//! safe adapter; no host-staged fallback or direct native calls exist.

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use forge_core::GpuStreamKind;
use ramforge_runtime::{
    cuda_paged_kv_benchmark_plan_with_sequence_max, layout_for_model, CudaPagedKvBenchmarkInput,
    CudaPagedKvCleanupReport, CudaPagedKvConfig, CudaPagedKvCowReport, CudaPagedKvError,
    CudaPagedKvEvictionPolicy, CudaPagedKvManager, CudaPagedKvSequenceReply, CudaPagedKvSnapshot,
    DeviceMemoryBudget, DeviceRegistry, DeviceSelection, ExecutionConfig, FlashAttentionMode,
    ForgeCoreContextOptions, ForgeCoreModel, ForgeCoreModelOptions, ForgeCoreSession,
    GpuAdmissionRejectionCode, GpuPagedKvAdmissionRequest, InferenceService, KvCacheType,
    LogitProbeReport, R12GpuRuntime, ServiceError,
};

const PAGED_STANDALONE_MAX_LOGIT_DIFF: f32 = 1e-3;
const TOP_K_OVERLAP_MIN: usize = 8;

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
        max_tokens: 8,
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

#[allow(clippy::too_many_arguments)]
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
            .expect("plan");
    let service = InferenceService::new(plan).expect("service");
    let mut service = match config {
        Some(config) => service.with_cuda_paged_kv(config).expect("attach paged KV"),
        None => service,
    };
    service.load().expect("load");
    service.create_session().expect("create session");
    service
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

#[allow(clippy::too_many_arguments)]
fn build_direct_session_and_manager(
    path: &std::path::Path,
    input: &CudaPagedKvBenchmarkInput,
    sequence_max: u32,
    budget_bytes: u64,
) -> (
    ForgeCoreModel,
    ForgeCoreSession,
    R12GpuRuntime,
    CudaPagedKvManager,
) {
    let plan = cuda_paged_kv_benchmark_plan_with_sequence_max(
        path,
        input,
        FlashAttentionMode::Disabled,
        true,
        sequence_max,
    )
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
            n_seq_max: Some(sequence_max),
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
    let budget = Arc::new(
        DeviceMemoryBudget::new(
            format!(
                "cuda:{} {}",
                runtime.device().ordinal,
                runtime.device().name
            ),
            budget_bytes,
            0,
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
) {
    let baseline_disabled = &disabled.steps[step_index].logits;
    let baseline_flash = &flash.steps[step_index].logits;
    let diff = max_abs_diff(actual, baseline_disabled);
    let spread = max_abs_diff(baseline_flash, baseline_disabled);
    let tolerance = spread * 1.5 + 0.25;
    let actual_argmax = argmax(actual);
    let baseline_argmax = argmax(baseline_disabled);
    let actual_top10 = top_k(actual, 10);
    let baseline_top10 = top_k(baseline_disabled, 10);
    let overlap = top_k_overlap(&actual_top10, &baseline_top10);
    assert!(
        overlap >= TOP_K_OVERLAP_MIN,
        "{label}: top-10 overlap {overlap} below {TOP_K_OVERLAP_MIN}"
    );
    assert!(
        diff <= tolerance,
        "{label}: max |logit diff| {diff} exceeds adaptive tolerance {tolerance} (baseline flash/direct spread {spread})"
    );
    if actual_argmax != baseline_argmax {
        // A paged-vs-contiguous kernel reorder is acceptable only inside the
        // documented tolerance (near-tie): the baseline choice must remain in
        // the actual top-10 and within the same logit tolerance.
        let margin = actual[actual_argmax as usize] - actual[baseline_argmax as usize];
        assert!(
            actual_top10.contains(&baseline_argmax) && margin <= tolerance,
            "{label}: argmax mismatch actual={actual_argmax} baseline={baseline_argmax} margin={margin} tolerance={tolerance}"
        );
    }
}

fn logical_index(block_tokens: u32, position: u32) -> usize {
    (position / block_tokens) as usize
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

/// Decode a token chunk through the service and verify the complete ownership,
/// COW, budget and consistency transition against the live pre-decode snapshot.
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
            let index = logical_index(block_tokens, position);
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
    assert_eq!(
        reply.private_block_count,
        reply
            .block_ids
            .iter()
            .filter(|block_id| !block_snapshot(&after, **block_id).shared)
            .count() as u32
    );
    assert_eq!(
        reply.shared_block_count,
        reply
            .block_ids
            .iter()
            .filter(|block_id| block_snapshot(&after, **block_id).shared)
            .count() as u32
    );
    assert!(
        after.consistency.as_ref().is_some_and(|check| check.ok),
        "consistency failed: {:?}",
        after.consistency
    );

    let new_logical_blocks = reply.block_ids.len().saturating_sub(old_blocks.len());
    let expected_copied = expected_cow_logical.len() as u64;
    assert_eq!(
        after.counters.cow_preparations_total - before_counters.cow_preparations_total,
        u64::from(expected_copied > 0),
        "sequence {sequence}: unexpected COW preparation count"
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
        after.counters.blocks_copied_total - before_counters.blocks_copied_total,
        expected_copied
    );
    assert_eq!(
        after.counters.copy_bytes_total - before_counters.copy_bytes_total,
        expected_copied * block_bytes
    );
    assert_eq!(
        after.budget.used_bytes,
        before_used + (new_logical_blocks as u64 + expected_copied) * block_bytes,
        "sequence {sequence}: budget delta mismatch"
    );

    for (index, old_block_id) in old_blocks.iter().copied().enumerate() {
        if expected_cow_logical.contains(&index) {
            let new_block_id = reply.block_ids[index];
            assert_ne!(new_block_id, old_block_id);
            let old_before = block_snapshot(&before, old_block_id);
            let old_after = block_snapshot(&after, old_block_id);
            assert!(!old_after.owners.contains(&sequence));
            let mut expected_old_owners = old_before.owners.clone();
            expected_old_owners.retain(|owner| *owner != sequence);
            assert_eq!(old_after.owners, expected_old_owners);
            let new_after = block_snapshot(&after, new_block_id);
            assert_eq!(new_after.owners, vec![sequence]);
            assert!(!new_after.shared);
            assert_eq!(new_after.state, "mapped");
            assert!(new_after.assignment_generation > 0);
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
    for block in after
        .blocks
        .iter()
        .filter(|block| block.state == "mapped" && block.shared)
    {
        let observed = native_shared
            .iter()
            .find(|observation| {
                observation.observation.resource_id == block.resource_id
                    && observation.observation.resource_generation == block.resource_generation
            })
            .expect("native shared block observation");
        assert_eq!(observed.sequence_refs as usize, block.owners.len());
    }
    reply
}

fn expect_finish_sequence(
    service: &mut InferenceService,
    sequence: u32,
) -> ramforge_runtime::CudaPagedKvSequenceReleaseReport {
    service
        .cuda_paged_kv_finish_sequence(sequence)
        .expect("finish sequence")
}

fn expect_cleanup(service: &mut InferenceService) -> CudaPagedKvCleanupReport {
    let cleanup = service
        .cuda_paged_kv_cleanup()
        .expect("cleanup call")
        .expect("cleanup report");
    assert!(cleanup.complete, "{:?}", cleanup.errors);
    assert_eq!(cleanup.budget_after.used_bytes, 0);
    assert_eq!(cleanup.pending_releases, 0);
    assert_eq!(cleanup.blocks_remaining, 0);
    assert_eq!(cleanup.sequences_remaining, 0);
    cleanup
}

#[test]
#[ignore = "requires FORGE_PAGED_KV_MODEL/FORGE_TEST_MODEL, CUDA R14 native build and RTX 3050"]
fn cuda_paged_kv_m32_full_sequence_fork_decode_isolation_and_baselines() {
    let Some(path) = model_path() else {
        eprintln!("SKIP: model not set");
        return;
    };
    let input = benchmark_input(&path);
    let block_bytes = paged_block_bytes(&path, &input);
    let block_tokens = input.block_tokens;

    // Independent contiguous baselines (same tokenization/prompt): disabled
    // flash is the direct comparison; enabled flash provides the documented
    // baseline spread used for the adaptive logit tolerance.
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
    // Choose the extra committed prefix length so that decoding starts in
    // slot 2 of a shared block: a 3-token chunk then spans two shared blocks.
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
    // Capacity covers exactly the committed block and the next block, so the
    // continuation crosses page/capacity boundaries during decode.
    let initial_capacity = (committed_after_prefix / block_tokens + 2) * block_tokens;
    assert_eq!(committed_after_prefix % block_tokens, 2);
    assert!(
        initial_capacity <= input.context && committed_after_prefix + 8 <= input.context,
        "test scenario exceeds context"
    );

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

    // Paged service: begin source, commit a shared prefix extension, fork twice.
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
    let initial_blocks = reply0.block_ids.clone();
    assert!(initial_blocks.len() >= 2);
    assert_eq!(reply0.shared_block_count, 0);
    assert_eq!(reply0.private_block_count, initial_blocks.len() as u32);
    assert_against_contiguous_baseline(
        "begin prompt",
        &reply0.last_logits,
        &baseline_disabled[0],
        &baseline_flash[0],
        0,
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
        "prefix extension",
        &prefix_reply.last_logits,
        &baseline_disabled[0],
        &baseline_flash[0],
        prefix_extra.len(),
    );

    let fork1 = service
        .cuda_paged_kv_fork_sequence(0, Some(1))
        .expect("fork seq1");
    let fork2 = service
        .cuda_paged_kv_fork_sequence(0, Some(2))
        .expect("fork seq2");
    assert_eq!(fork1.managed_block_ids, initial_blocks);
    assert_eq!(fork2.managed_block_ids, initial_blocks);
    assert_eq!(fork1.shared_block_count, initial_blocks.len() as u32);
    assert_eq!(fork2.shared_block_count, initial_blocks.len() as u32);
    let forked = service
        .cuda_paged_kv_snapshot()
        .expect("snapshot")
        .expect("attached");
    for block_id in &initial_blocks {
        let block = block_snapshot(&forked, *block_id);
        assert_eq!(block.owners, vec![0, 1, 2]);
        assert!(block.shared);
        assert_eq!(block.state, "mapped");
    }
    assert_eq!(
        forked.pool_counts.shared_mapped_blocks,
        initial_blocks.len() as u32
    );
    assert_eq!(forked.pool_counts.private_mapped_blocks, 0);
    assert_eq!(
        forked.budget.used_bytes,
        initial_blocks.len() as u64 * block_bytes
    );
    let diagnostics = service
        .cuda_paged_kv_diagnostics()
        .expect("diagnostics")
        .expect("attached");
    assert_eq!(
        diagnostics.shared_block_resources.as_ref().map(Vec::len),
        Some(initial_blocks.len())
    );
    assert!(diagnostics
        .pending_release_report
        .as_ref()
        .is_some_and(|report| report.pending == 0));

    // Multi-token chunks and multiple decode iterations across page boundaries
    // on source and both forks, interleaved so writes of one sequence would
    // corrupt a sibling baseline if COW/isolation failed.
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

    let initial_committed = prompt_len + prefix_extra.len() as u32;
    let mut committed = [committed0, initial_committed, initial_committed];
    let mut main_outputs: [Vec<Vec<f32>>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let mut decode_one = |service: &mut InferenceService,
                          sequence: usize,
                          chunk: &[u32],
                          cumulative: &mut usize,
                          main_outputs: &mut [Vec<Vec<f32>>; 3]| {
        let reply = decode_verified(
            service,
            sequence as u32,
            chunk,
            &mut committed[sequence],
            block_tokens,
            block_bytes,
        );
        *cumulative += chunk.len();
        let step_index = prefix_extra.len() + *cumulative;
        assert_against_contiguous_baseline(
            &format!("sequence {sequence} chunk cumulative {}", *cumulative),
            &reply.last_logits,
            &baseline_disabled[sequence],
            &baseline_flash[sequence],
            step_index,
        );
        main_outputs[sequence].push(reply.last_logits.clone());
        reply
    };

    // Interleave: fork1 writes shared tail; fork2 then source write shared
    // blocks still owned by others; remaining chunks write mixed shared and
    // already-private blocks and cross capacity growth boundaries.
    let mut cum0 = 0usize;
    let mut cum1 = 0usize;
    let mut cum2 = 0usize;

    decode_one(
        &mut service,
        1,
        fork1_chunks[0],
        &mut cum1,
        &mut main_outputs,
    );
    let after_fork1_first = service
        .cuda_paged_kv_snapshot()
        .expect("snapshot")
        .expect("attached");
    assert_eq!(
        snapshot_sequence(&after_fork1_first, 1).private_block_count,
        1
    );
    assert!(after_fork1_first.pool_counts.shared_mapped_blocks >= 1);

    decode_one(
        &mut service,
        2,
        fork2_chunks[0],
        &mut cum2,
        &mut main_outputs,
    );
    decode_one(
        &mut service,
        0,
        source_chunks[0],
        &mut cum0,
        &mut main_outputs,
    );
    decode_one(
        &mut service,
        1,
        fork1_chunks[1],
        &mut cum1,
        &mut main_outputs,
    );
    decode_one(
        &mut service,
        0,
        source_chunks[1],
        &mut cum0,
        &mut main_outputs,
    );
    decode_one(
        &mut service,
        2,
        fork2_chunks[1],
        &mut cum2,
        &mut main_outputs,
    );
    let source_reply_before_last = decode_one(
        &mut service,
        0,
        source_chunks[2],
        &mut cum0,
        &mut main_outputs,
    );
    let _ = source_reply_before_last;
    let fork1_reply = decode_one(
        &mut service,
        1,
        fork1_chunks[2],
        &mut cum1,
        &mut main_outputs,
    );
    let _ = fork1_reply;
    decode_one(
        &mut service,
        1,
        fork1_chunks[3],
        &mut cum1,
        &mut main_outputs,
    );
    let source_final = decode_one(
        &mut service,
        0,
        source_chunks[3],
        &mut cum0,
        &mut main_outputs,
    );
    assert_eq!(cum0, source_cont.len());
    assert_eq!(cum1, fork1_cont.len());
    assert_eq!(cum2, fork2_cont.len());

    let final_snapshot = service
        .cuda_paged_kv_snapshot()
        .expect("snapshot")
        .expect("attached");
    assert!(final_snapshot
        .consistency
        .as_ref()
        .is_some_and(|check| check.ok));
    // The immutable committed prefix blocks remain shared by all forks; every
    // written shared block transitioned to private ownership.
    let seq0_snapshot = snapshot_sequence(&final_snapshot, 0);
    let seq1_snapshot = snapshot_sequence(&final_snapshot, 1);
    let seq2_snapshot = snapshot_sequence(&final_snapshot, 2);
    assert_eq!(
        seq0_snapshot.shared_block_count,
        seq1_snapshot.shared_block_count
    );
    assert_eq!(
        seq1_snapshot.shared_block_count,
        seq2_snapshot.shared_block_count
    );
    assert!(seq0_snapshot.shared_block_count >= 1);
    assert!(seq0_snapshot.private_block_count >= 1);
    assert!(seq1_snapshot.private_block_count >= 1);
    assert!(seq2_snapshot.private_block_count >= 1);
    let final_counters = &final_snapshot.counters;
    assert_eq!(final_counters.sequences_forked_total, 2);
    assert_eq!(final_counters.cow_blocks_copied_total, 4);
    assert_eq!(final_counters.cow_bytes_copied_total, 4 * block_bytes);
    assert_eq!(final_counters.cow_preparations_total, 3);
    assert_eq!(
        final_counters.sequences_created_total, 3,
        "begin + two forks create three managed sequences"
    );
    assert!(final_snapshot
        .native_state
        .as_ref()
        .is_some_and(|state| state.native_attention_paged));
    assert!(final_snapshot.pool_counts.shared_mapped_blocks >= 1);
    assert_eq!(
        final_snapshot.pool_counts.shared_mapped_blocks
            + final_snapshot.pool_counts.private_mapped_blocks,
        final_snapshot.pool_counts.mapped_blocks
    );

    // Separation of the final logits between different continuations confirms
    // independent logical state (not a shared/corrupted prefix path).
    let divergence = max_abs_diff(&source_final.last_logits, &main_outputs[1][3]);
    assert!(
        divergence > 1e-2,
        "different source/fork continuations produced indistinguishable final logits: {divergence}"
    );

    // Lifecycle completion in a non-creation order; shared prefix blocks stay
    // retained for remaining owners until the final owner finishes.
    let finish1 = expect_finish_sequence(&mut service, 1);
    assert!(finish1.shared_blocks_retained >= 1);
    let finish0 = expect_finish_sequence(&mut service, 0);
    assert!(finish0.shared_blocks_retained >= 1);
    let finish2 = expect_finish_sequence(&mut service, 2);
    assert_eq!(finish2.shared_blocks_retained, 0);
    assert_eq!(
        service
            .cuda_paged_kv_admission_snapshot()
            .boundary_rejections_total,
        0
    );
    let cleanup = expect_cleanup(&mut service);
    service.unload();
    drop(service);
    assert_eq!(cleanup.budget_after.used_bytes, 0);

    // Standalone paged-KV baselines (no forks/COW) with identical chunking.
    // This is a same-kernel numerical baseline for the COW path; matching
    // within 1e-3 checks the native COW copy preserves full-sequence values.
    let mut standalone = build_service(
        &path,
        &input,
        FlashAttentionMode::Disabled,
        true,
        1,
        Some(paged_config(&input, None, 0)),
    );
    for (path_index, (path_chunks, continuation)) in [
        (&source_chunks[..], &source_cont[..]),
        (&fork1_chunks[..], &fork1_cont[..]),
        (&fork2_chunks[..], &fork2_cont[..]),
    ]
    .into_iter()
    .enumerate()
    {
        // One standalone sequence per path, reusing slot 0 after unloading.
        let standalone_begin = standalone
            .cuda_paged_kv_begin_sequence(&prompt_tokens, Some(0), Some(initial_capacity))
            .expect("standalone begin");
        let begin_diff = max_abs_diff(&standalone_begin.last_logits, &reply0.last_logits);
        assert!(
            begin_diff <= PAGED_STANDALONE_MAX_LOGIT_DIFF,
            "standalone prompt logits differ: {begin_diff}"
        );
        let mut standalone_committed = prompt_len;
        let prefix = decode_verified(
            &mut standalone,
            0,
            &prefix_extra,
            &mut standalone_committed,
            block_tokens,
            block_bytes,
        );
        assert!(
            max_abs_diff(&prefix.last_logits, &prefix_reply.last_logits)
                <= PAGED_STANDALONE_MAX_LOGIT_DIFF
        );
        for (chunk_index, chunk) in path_chunks.iter().enumerate() {
            let reply = decode_verified(
                &mut standalone,
                0,
                chunk,
                &mut standalone_committed,
                block_tokens,
                block_bytes,
            );
            let diff = max_abs_diff(&reply.last_logits, &main_outputs[path_index][chunk_index]);
            assert!(
                diff <= PAGED_STANDALONE_MAX_LOGIT_DIFF,
                "path {path_index} chunk {chunk_index}: fork COW output differs from standalone paged baseline by {diff} (continuation tokens={continuation:?})"
            );
        }
        let unload = standalone
            .cuda_paged_kv_unload_sequence(0)
            .expect("standalone unload");
        assert_eq!(unload.sequence, 0);
        assert!(unload.shared_blocks_retained == 0);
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
    assert_eq!(
        standalone
            .cuda_paged_kv_snapshot()
            .expect("snapshot")
            .expect("attached")
            .counters
            .sequences_unloaded_total,
        3
    );
    expect_cleanup(&mut standalone);
    standalone.unload();
    drop(standalone);
}

#[test]
#[ignore = "requires FORGE_PAGED_KV_MODEL/FORGE_TEST_MODEL, CUDA R14 native build and RTX 3050"]
fn cuda_paged_kv_m32_multiple_forks_unload_and_repeated_lifecycle() {
    let Some(path) = model_path() else {
        eprintln!("SKIP: model not set");
        return;
    };
    let input = benchmark_input(&path);
    let block_bytes = paged_block_bytes(&path, &input);
    let block_tokens = input.block_tokens;
    let budget = block_bytes * 8;
    let mut service = build_service(
        &path,
        &input,
        FlashAttentionMode::Disabled,
        true,
        4,
        Some(paged_config(&input, Some(budget), 2)),
    );

    // Begin one sequence with two preallocated blocks, then fork multiple
    // siblings (including a fork of a mixed private/shared fork).
    let reply0 = service
        .cuda_paged_kv_begin_sequence(&[1, 2], Some(0), Some(6))
        .expect("begin seq0");
    assert_eq!(reply0.block_ids.len(), 2);
    let initial_blocks = reply0.block_ids.clone();
    let token = reply0.argmax;
    assert!(service.cuda_paged_kv_fork_sequence(0, Some(1)).is_ok());
    assert!(service.cuda_paged_kv_fork_sequence(0, Some(2)).is_ok());
    let shared_snapshot = service
        .cuda_paged_kv_snapshot()
        .expect("snapshot")
        .expect("attached");
    for block_id in &initial_blocks {
        let block = block_snapshot(&shared_snapshot, *block_id);
        assert_eq!(block.owners, vec![0, 1, 2]);
        assert!(block.shared);
    }
    assert_eq!(shared_snapshot.pool_counts.shared_mapped_blocks, 2);
    assert_eq!(shared_snapshot.pool_counts.private_mapped_blocks, 0);
    assert_eq!(shared_snapshot.budget.used_bytes, 2 * block_bytes);
    let diagnostics = service
        .cuda_paged_kv_diagnostics()
        .expect("diagnostics")
        .expect("attached");
    assert_eq!(
        diagnostics.shared_block_resources.as_ref().map(Vec::len),
        Some(2)
    );

    // Independent write on seq1: automatic COW of the shared touched block.
    let mut committed1 = 2u32;
    let reply1 = decode_verified(
        &mut service,
        1,
        &[token],
        &mut committed1,
        block_tokens,
        block_bytes,
    );
    assert_eq!(reply1.shared_block_count, 1);
    assert_eq!(reply1.private_block_count, 1);
    let seq1_blocks = reply1.block_ids.clone();
    assert_ne!(seq1_blocks[0], initial_blocks[0]);
    assert_eq!(seq1_blocks[1], initial_blocks[1]);

    // Fork seq3 from the mixed private/shared fork seq1.
    let fork3 = service
        .cuda_paged_kv_fork_sequence(1, Some(3))
        .expect("fork seq1 -> seq3");
    assert_eq!(fork3.managed_block_ids, seq1_blocks);
    assert_eq!(fork3.managed_committed_tokens, 3);
    let after_fork3 = service
        .cuda_paged_kv_snapshot()
        .expect("snapshot")
        .expect("attached");
    assert_eq!(
        after_fork3.pool_counts.shared_mapped_blocks, 3,
        "all three physical blocks are now shared across active sequences"
    );
    assert_eq!(after_fork3.pool_counts.private_mapped_blocks, 0);
    for sequence in [1u32, 3] {
        let snapshot = snapshot_sequence(&after_fork3, sequence);
        assert_eq!(snapshot.shared_block_count, 2);
        assert_eq!(snapshot.private_block_count, 0);
    }

    // Finish source first: shared blocks stay mapped/charged for siblings.
    let finish0 = expect_finish_sequence(&mut service, 0);
    assert_eq!(finish0.shared_blocks_retained, 2);
    let after_finish0 = service
        .cuda_paged_kv_snapshot()
        .expect("snapshot")
        .expect("attached");
    assert_eq!(after_finish0.sequences.len(), 3);
    assert_eq!(after_finish0.budget.used_bytes, 3 * block_bytes);
    assert_eq!(after_finish0.pool_counts.shared_mapped_blocks, 2);
    assert_eq!(after_finish0.pool_counts.private_mapped_blocks, 1);
    assert!(snapshot_sequence(&after_finish0, 2).shared_block_count == 1);
    assert!(snapshot_sequence(&after_finish0, 2).private_block_count == 1);

    // Cancel a fork while siblings remain active.
    let cancel1 = service
        .cuda_paged_kv_cancel_sequence(1)
        .expect("cancel seq1");
    assert_eq!(cancel1.shared_blocks_retained, 2);
    let after_cancel1 = service
        .cuda_paged_kv_snapshot()
        .expect("snapshot")
        .expect("attached");
    assert_eq!(after_cancel1.sequences.len(), 2);
    assert_eq!(after_cancel1.budget.used_bytes, 3 * block_bytes);
    assert_eq!(
        after_cancel1.counters.sequences_cancelled_total, 1,
        "unload must not increment cancelled counter"
    );
    assert_eq!(after_cancel1.counters.sequences_unloaded_total, 0);

    // Explicit unload seq2: its unique block is released physically while the
    // shared block remains retained for seq3.
    let unload2 = service
        .cuda_paged_kv_unload_sequence(2)
        .expect("unload seq2");
    assert_eq!(unload2.shared_blocks_retained, 1);
    assert_eq!(unload2.blocks_released, 1);
    let after_unload2 = service
        .cuda_paged_kv_snapshot()
        .expect("snapshot")
        .expect("attached");
    assert_eq!(after_unload2.sequences.len(), 1);
    assert_eq!(after_unload2.counters.sequences_unloaded_total, 1);
    assert_eq!(after_unload2.budget.used_bytes, 2 * block_bytes);
    assert_eq!(after_unload2.pool_counts.shared_mapped_blocks, 0);
    assert_eq!(after_unload2.pool_counts.private_mapped_blocks, 2);
    let seq3_after = snapshot_sequence(&after_unload2, 3);
    assert_eq!(seq3_after.shared_block_count, 0);
    assert_eq!(seq3_after.private_block_count, 2);
    assert_eq!(seq3_after.managed_committed_tokens, 3);
    assert!(after_unload2
        .consistency
        .as_ref()
        .is_some_and(|check| check.ok));

    // Seq3 remains fully valid and decodes with its now-private blocks (no
    // further COW required).
    let mut committed3 = 3u32;
    let reply3 = decode_verified(
        &mut service,
        3,
        &[token],
        &mut committed3,
        block_tokens,
        block_bytes,
    );
    assert!(!reply3.last_logits.is_empty());
    assert_eq!(reply3.shared_block_count, 0);
    assert_eq!(reply3.private_block_count, 2);
    assert_eq!(
        service
            .cuda_paged_kv_snapshot()
            .expect("snapshot")
            .expect("attached")
            .budget
            .used_bytes,
        2 * block_bytes
    );

    // Finish seq3 into the bounded free pool, then reuse its blocks for a new
    // sequence; unload releases them physically and restores zero budget.
    let seq3_blocks_before_finish = reply3.block_ids.clone();
    let finish3 = expect_finish_sequence(&mut service, 3);
    assert_eq!(finish3.shared_blocks_retained, 0);
    assert!(finish3.blocks_released <= 2);
    let after_finish3 = service
        .cuda_paged_kv_snapshot()
        .expect("snapshot")
        .expect("attached");
    assert!(after_finish3.sequences.is_empty());
    assert_eq!(after_finish3.pool_counts.free_blocks, 2);
    assert_eq!(after_finish3.budget.used_bytes, 2 * block_bytes);
    let reused = service
        .cuda_paged_kv_begin_sequence(&[1, 2], Some(2), Some(6))
        .expect("reuse slot seq2");
    let mut reused_blocks = reused.block_ids.clone();
    reused_blocks.sort_unstable();
    let mut expected_reused = seq3_blocks_before_finish.clone();
    expected_reused.sort_unstable();
    assert_eq!(reused_blocks, expected_reused);
    let snapshot_after_reuse = service
        .cuda_paged_kv_snapshot()
        .expect("snapshot")
        .expect("attached");
    assert!(snapshot_after_reuse.counters.blocks_reused_total >= 2);
    let mut committed_reused = 2u32;
    let reused_decode = decode_verified(
        &mut service,
        2,
        &[reused.argmax],
        &mut committed_reused,
        block_tokens,
        block_bytes,
    );
    assert!(!reused_decode.last_logits.is_empty());
    let unload_reused = service
        .cuda_paged_kv_unload_sequence(2)
        .expect("unload reused seq2");
    assert_eq!(unload_reused.blocks_released, 2);
    assert_eq!(unload_reused.pending_releases, 0);
    let empty = service
        .cuda_paged_kv_snapshot()
        .expect("snapshot")
        .expect("attached");
    assert!(empty.sequences.is_empty());
    assert!(empty.blocks.is_empty());
    assert_eq!(empty.budget.used_bytes, 0);
    assert_eq!(empty.counters.sequences_unloaded_total, 2);
    assert!(empty.consistency.as_ref().is_some_and(|check| check.ok));
    expect_cleanup(&mut service);
    service.unload();
    drop(service);
}

#[test]
#[ignore = "requires FORGE_PAGED_KV_MODEL/FORGE_TEST_MODEL, CUDA R14 native build and RTX 3050"]
fn cuda_paged_kv_m32_multiblock_admission_failure_cleanup_isolation() {
    let Some(path) = model_path() else {
        eprintln!("SKIP: model not set");
        return;
    };
    let input = benchmark_input(&path);
    let block_bytes = paged_block_bytes(&path, &input);
    let block_tokens = input.block_tokens;
    let budget = block_bytes * 4;
    let mut service = build_service(
        &path,
        &input,
        FlashAttentionMode::Disabled,
        true,
        3,
        Some(paged_config(&input, Some(budget), 0)),
    );
    let reply0 = service
        .cuda_paged_kv_begin_sequence(&[1, 2], Some(0), Some(6))
        .expect("begin seq0");
    let initial_blocks = reply0.block_ids.clone();
    assert_eq!(initial_blocks.len(), 2);
    service
        .cuda_paged_kv_fork_sequence(0, Some(1))
        .expect("fork seq1");
    service
        .cuda_paged_kv_fork_sequence(0, Some(2))
        .expect("fork seq2");
    let valid_token = reply0.argmax;

    // Planned 4-token continuation spans both shared blocks (positions 2..5):
    // admission accounts for both COW destinations without allocating.
    let planned = service.cuda_paged_kv_preflight(&GpuPagedKvAdmissionRequest::DecodeSequence {
        sequence: 1,
        continuation_tokens: 4,
        device_selector: None,
    });
    assert!(planned.accepted, "{planned:?}");
    assert_eq!(planned.logical_blocks_required, 2);
    assert_eq!(planned.logical_new_blocks, 0);
    assert_eq!(planned.cow_blocks_required, 2);
    assert_eq!(planned.planned_physical_new_blocks, 2);
    assert_eq!(planned.planned_physical_blocks_total, 4);
    assert_eq!(planned.new_blocks_required, 2);
    assert_eq!(planned.new_bytes_required, 2 * block_bytes);
    assert_eq!(planned.available_bytes_at_evaluation, 2 * block_bytes);
    let before_reserve = service
        .cuda_paged_kv_snapshot()
        .expect("snapshot")
        .expect("attached");
    assert_eq!(before_reserve.budget.used_bytes, 2 * block_bytes);

    // Fill one spare slot: two COW destinations no longer fit, classification
    // is COW-specific and no reservation is fabricated.
    let spare = service
        .cuda_paged_kv_reserve_block()
        .expect("reserve spare");
    let rejected = service.cuda_paged_kv_preflight(&GpuPagedKvAdmissionRequest::DecodeSequence {
        sequence: 1,
        continuation_tokens: 4,
        device_selector: None,
    });
    assert!(!rejected.accepted);
    let rejection = rejected.rejection.as_ref().expect("rejection");
    assert_eq!(
        rejection.code,
        GpuAdmissionRejectionCode::CowSpareCapacityInsufficient
    );
    assert_eq!(rejected.cow_blocks_required, 2);
    assert_eq!(rejected.new_blocks_required, 2);
    assert_eq!(rejected.available_bytes_at_evaluation, block_bytes);
    assert!(
        !service
            .cuda_paged_kv_release_block(spare)
            .expect("release spare")
            .deferred
    );
    assert_eq!(
        service
            .cuda_paged_kv_wait_pending_releases(Duration::from_secs(5))
            .expect("drain spare")
            .pending,
        0
    );

    // Decode failure after automatic COW preparation: two shared blocks are
    // COW'd for seq1, then the batch builder rejects the invalid token. The
    // failing sequence is cancelled/isolated, its COW destinations are released
    // and siblings/source keep intact shared ownership and budget.
    let error = service
        .cuda_paged_kv_decode_sequence(1, &[valid_token, u32::MAX])
        .expect_err("invalid token decode must fail after COW preparation");
    let message = error.to_string();
    assert!(
        message.contains("isolated sequence 1") && message.contains("sibling sequences preserved"),
        "{message}"
    );
    assert!(matches!(error, ServiceError::Execution(_)), "{error:?}");
    let after_failure = service
        .cuda_paged_kv_snapshot()
        .expect("snapshot")
        .expect("attached");
    assert!(after_failure.sequences.iter().all(|seq| seq.sequence != 1));
    assert_eq!(after_failure.sequences.len(), 2);
    assert_eq!(after_failure.blocks.len(), 2);
    assert_eq!(after_failure.budget.used_bytes, 2 * block_bytes);
    assert_eq!(after_failure.pool_counts.pending_release_blocks, 0);
    assert_eq!(after_failure.pool_counts.shared_mapped_blocks, 2);
    assert_eq!(after_failure.pool_counts.private_mapped_blocks, 0);
    for block_id in &initial_blocks {
        let block = block_snapshot(&after_failure, *block_id);
        assert_eq!(block.owners, vec![0, 2]);
        assert!(block.shared);
    }
    assert!(after_failure
        .consistency
        .as_ref()
        .is_some_and(|check| check.ok));
    assert_eq!(
        after_failure.counters.sequences_cancelled_total, 1,
        "decode failure cancels only the failing sequence"
    );
    assert!(after_failure.counters.cow_blocks_copied_total >= 2);
    assert_eq!(
        service
            .cuda_paged_kv_admission_snapshot()
            .boundary_rejections_total,
        0
    );
    assert_eq!(
        service.cuda_paged_kv_operational_snapshot().state,
        ramforge_runtime::GpuOperationalState::Ready
    );

    // Healthy source still decodes and COWs its touched shared block cleanly;
    // seq2 remains shared owner of both original blocks.
    let mut committed0 = 2u32;
    let reply_source = decode_verified(
        &mut service,
        0,
        &[valid_token],
        &mut committed0,
        block_tokens,
        block_bytes,
    );
    assert_eq!(reply_source.shared_block_count, 1);
    assert_eq!(reply_source.private_block_count, 1);
    let after_source = service
        .cuda_paged_kv_snapshot()
        .expect("snapshot")
        .expect("attached");
    assert_eq!(after_source.blocks.len(), 3);
    assert_eq!(after_source.budget.used_bytes, 3 * block_bytes);
    assert_eq!(snapshot_sequence(&after_source, 2).shared_block_count, 1);
    assert_eq!(snapshot_sequence(&after_source, 2).private_block_count, 1);
    assert_eq!(snapshot_sequence(&after_source, 0).shared_block_count, 1);
    assert_eq!(snapshot_sequence(&after_source, 0).private_block_count, 1);
    let diagnostics = service
        .cuda_paged_kv_diagnostics()
        .expect("diagnostics")
        .expect("attached");
    assert_eq!(
        diagnostics.shared_block_resources.as_ref().map(Vec::len),
        Some(1)
    );
    assert!(diagnostics
        .pending_release_report
        .as_ref()
        .is_some_and(|report| report.pending == 0));

    let finish0 = service
        .cuda_paged_kv_finish_sequence(0)
        .expect("finish seq0");
    assert_eq!(finish0.shared_blocks_retained, 1);
    let cancel2 = service
        .cuda_paged_kv_cancel_sequence(2)
        .expect("cancel seq2");
    assert_eq!(cancel2.shared_blocks_retained, 0);
    expect_cleanup(&mut service);
    service.unload();
    drop(service);
}

#[test]
#[ignore = "requires FORGE_PAGED_KV_MODEL/FORGE_TEST_MODEL, CUDA R14 native build and RTX 3050"]
fn cuda_paged_kv_m32_shared_fork_deferred_release_and_lease_quiescence() {
    let Some(path) = model_path() else {
        eprintln!("SKIP: model not set");
        return;
    };
    let input = benchmark_input(&path);
    let block_bytes = paged_block_bytes(&path, &input);
    let (_model, mut session, runtime, mut manager) =
        build_direct_session_and_manager(&path, &input, 3, block_bytes * 5);
    manager = manager.with_policy(0, CudaPagedKvEvictionPolicy::EvictFreeLru);
    let seq0 = manager
        .create_sequence(&mut session, 0, 6, 0)
        .expect("create seq0");
    let seq0_blocks = seq0.managed_block_ids.clone();
    let logits = session
        .decode_sequence_tokens(&[1, 2, 3], 0, 0)
        .expect("decode initial seq0");
    assert!(!logits.values().is_empty());
    session.synchronize();
    manager
        .note_committed_tokens(0, 3)
        .expect("note seq0 tokens");

    let seq1 = manager
        .fork_sequence(&mut session, 0, 1)
        .expect("fork seq1");
    let seq2 = manager
        .fork_sequence(&mut session, 0, 2)
        .expect("fork seq2");
    assert_eq!(seq1.managed_block_ids, seq0_blocks);
    assert_eq!(seq2.managed_block_ids, seq0_blocks);
    let initial = manager.snapshot(Some(&session)).expect("snapshot");
    assert_eq!(initial.pool_counts.shared_mapped_blocks, 2);
    assert_eq!(initial.pool_counts.private_mapped_blocks, 0);
    assert_eq!(initial.budget.used_bytes, 2 * block_bytes);

    // Hold native operation leases over both shared blocks while destroying
    // the source and one fork, then the last owner.
    let lease = manager
        .acquire_operation_lease(&session, &seq0_blocks)
        .expect("operation lease over shared blocks");
    let finish0 = manager
        .unbind_sequence_to_pool(&mut session, 0)
        .expect("finish source first");
    assert_eq!(finish0.shared_blocks_retained, 2);
    let cancel1 = manager
        .cancel_sequence(&mut session, 1)
        .expect("cancel fork1");
    assert_eq!(cancel1.shared_blocks_retained, 2);
    let unload2 = manager
        .unload_sequence(&mut session, 2)
        .expect("unload last owner");
    assert_eq!(unload2.pending_releases, 2);
    assert_eq!(unload2.blocks_released, 2);
    assert_eq!(manager.counters().sequences_unloaded_total, 1);

    let pending = manager.snapshot(Some(&session)).expect("pending snapshot");
    assert_eq!(pending.pool_counts.pending_release_blocks, 2);
    assert_eq!(pending.pool_counts.shared_mapped_blocks, 0);
    assert_eq!(pending.pending_release_bytes, 2 * block_bytes);
    assert_eq!(pending.budget.used_bytes, 2 * block_bytes);
    assert_eq!(pending.budget.pending_release_bytes, 2 * block_bytes);
    assert_eq!(pending.budget.available_bytes, 3 * block_bytes);
    for block_id in &seq0_blocks {
        let block = pending
            .blocks
            .iter()
            .find(|block| block.block_id == *block_id)
            .expect("pending block");
        assert_eq!(block.state, "pending-release");
        assert_eq!(block.reservation_state, "pending-release");
        assert!(block.deferred_release);
        let completion = block
            .release_completion
            .as_ref()
            .expect("completion snapshot");
        assert!(completion.release_requested && !completion.destroyed);
        assert!(completion.outstanding_operations >= 1);
    }
    assert!(matches!(
        manager.release_block(&mut session, seq0_blocks[0]),
        Err(CudaPagedKvError::BlockInUse(_))
    ));
    assert!(matches!(
        manager.wait_pending_releases(&mut session, Duration::from_millis(5)),
        Err(CudaPagedKvError::PendingReleaseTimeout(_))
    ));
    // Pending blocks are not reusable; a fresh reserve gets a distinct block
    // and its cleanup does not touch the pending reservations.
    let temporary = manager
        .allocate_block(&mut session)
        .expect("temporary block");
    assert!(!seq0_blocks.contains(&temporary));
    assert!(
        !manager
            .release_block(&mut session, temporary)
            .expect("release temporary")
            .deferred
    );
    let still_pending = manager.snapshot(Some(&session)).expect("snapshot");
    assert_eq!(still_pending.pool_counts.pending_release_blocks, 2);
    assert_eq!(still_pending.budget.used_bytes, 2 * block_bytes);

    drop(lease);
    let drained = manager
        .wait_pending_releases(&mut session, Duration::from_secs(5))
        .expect("lease drop allows exact completion drain");
    assert_eq!(drained.pending, 0);
    assert_eq!(drained.finalized, 2);
    let final_snapshot = manager.snapshot(Some(&session)).expect("final snapshot");
    assert!(final_snapshot.blocks.is_empty());
    assert!(final_snapshot.sequences.is_empty());
    assert_eq!(final_snapshot.budget.used_bytes, 0);
    assert_eq!(final_snapshot.budget.pending_release_bytes, 0);
    assert!(final_snapshot
        .consistency
        .as_ref()
        .is_some_and(|check| check.ok));
    let cleanup = manager.cleanup(&mut session).expect("final cleanup");
    assert!(cleanup.complete, "{:?}", cleanup.errors);
    assert_eq!(cleanup.budget_after.used_bytes, 0);
    drop(session);
    drop(_model);
    let stats = runtime.runtime().stats().expect("runtime stats");
    assert_eq!(stats.current_owned_bytes, 0);
    assert_eq!(stats.inflight_operations, 0);
    runtime.shutdown().expect("runtime shutdown");
}

// Keep helper types referenced in all compile configurations.
#[allow(dead_code)]
fn _type_anchors(cow: Option<CudaPagedKvCowReport>, error: Option<ServiceError>) {
    let _ = (cow, error, GpuStreamKind::Transfer);
}
