//! Real-model validation for the bounded native KV state cache.
//!
//! This benchmark uses forgeCORE's public sequence-state snapshot API on a
//! real local GGUF model: it prefills a prompt in one context, exports the
//! sequence state into the budgeted cache, restores it into a fresh context,
//! and compares the resulting logits/greedy tokens with a baseline decode.
//! It is a native integration smoke/benchmark, not a sustained inference
//! throughput benchmark.

use std::sync::Arc;
use std::time::Instant;

use ramforge_core::discover_model_set;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::forgecore::{
    ForgeCoreAdapterError, ForgeCoreContextOptions, ForgeCoreLogits, ForgeCoreModel,
    ForgeCoreModelOptions,
};
use crate::native_kv_state::{
    NativeKvStateAccountingCheck, NativeKvStateCache, NativeKvStateConfig, NativeKvStateError,
    NativeKvStateRestoreReport, NativeKvStateShutdownReport, NativeKvStateSnapshot,
    NativeKvStateStats, NativeKvStateStoreReport,
};
use crate::shared_budget::{SharedBudgetError, SharedBudgetSnapshot, SharedMemoryBudget};

pub const NATIVE_KV_STATE_BENCH_SCHEMA_VERSION: u32 = 1;
const LOGIT_TOLERANCE: f32 = 1e-5;

#[derive(Debug, Error)]
pub enum NativeKvStateBenchError {
    #[error(transparent)]
    ForgeCore(#[from] ForgeCoreAdapterError),
    #[error(transparent)]
    State(#[from] NativeKvStateError),
    #[error(transparent)]
    Budget(#[from] SharedBudgetError),
    #[error("model/tokenizer error: {0}")]
    Model(String),
    #[error("invalid native KV state benchmark input: {0}")]
    InvalidInput(String),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeKvStateBenchmarkInput {
    pub model_path: String,
    pub prompt: String,
    pub context: u32,
    pub threads: u32,
    pub max_tokens: u32,
    /// Timed warm trials per path (1..=10); one untimed warmup precedes them.
    pub trials: u32,
    pub no_repack: bool,
    pub no_prefetch: bool,
    pub cache: NativeKvStateConfig,
}

impl Default for NativeKvStateBenchmarkInput {
    fn default() -> Self {
        Self {
            model_path: String::new(),
            prompt: "The capital of France is".to_string(),
            context: 256,
            threads: 4,
            max_tokens: 4,
            trials: 3,
            no_repack: false,
            no_prefetch: false,
            cache: NativeKvStateConfig {
                max_bytes: 64 * 1024 * 1024,
                max_entries: 8,
                max_snapshot_bytes: 32 * 1024 * 1024,
                min_prefix_tokens: 1,
                ..NativeKvStateConfig::default()
            },
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NativeKvStateComparison {
    pub prompt_tokens: u64,
    pub prefix_tokens_reused: u32,
    pub state_bytes: u64,
    pub trials: u32,
    pub baseline_full_prompt_ns: u64,
    pub baseline_full_prompt_ns_samples: Vec<u64>,
    pub baseline_full_greedy_ns: u64,
    pub baseline_full_greedy_tokens: Vec<u32>,
    pub baseline_split_prefix_ns: u64,
    pub baseline_split_last_token_ns: u64,
    pub baseline_split_prompt_ns: u64,
    pub baseline_split_prompt_ns_samples: Vec<u64>,
    pub baseline_split_greedy_ns: u64,
    pub baseline_split_greedy_tokens: Vec<u32>,
    pub restore_import_ns: u64,
    pub restore_import_ns_samples: Vec<u64>,
    pub cached_last_token_decode_ns: u64,
    pub cached_prompt_path_ns: u64,
    pub cached_prompt_path_ns_samples: Vec<u64>,
    pub cached_greedy_ns: u64,
    pub cached_greedy_tokens: Vec<u32>,
    pub max_abs_logit_diff_vs_full_prompt: f32,
    pub max_abs_logit_diff_vs_split_baseline: f32,
    pub greedy_tokens_equal_full_baseline: bool,
    pub greedy_tokens_equal_split_baseline: bool,
    pub observed_restore_speedup_vs_split_baseline: Option<f64>,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NativeKvStateBenchmarkReport {
    pub schema_version: u32,
    pub input: NativeKvStateBenchmarkInput,
    pub prompt_tokens: Vec<u32>,
    pub context_key: crate::native_kv_state::NativeKvContextKey,
    pub store: NativeKvStateStoreReport,
    pub restore: NativeKvStateRestoreReport,
    pub comparison: NativeKvStateComparison,
    pub cache_stats_before_shutdown: NativeKvStateStats,
    pub cache_snapshot_before_shutdown: NativeKvStateSnapshot,
    pub accounting_before_shutdown: NativeKvStateAccountingCheck,
    pub shutdown: NativeKvStateShutdownReport,
    pub accounting_after_shutdown: NativeKvStateAccountingCheck,
    pub budget_before_cleanup: SharedBudgetSnapshot,
    pub budget_after_shutdown: SharedBudgetSnapshot,
    pub verification_passed: bool,
    pub verification_notes: Vec<String>,
    pub failure_events: Vec<String>,
    pub wall_ns: u64,
    pub notes: Vec<String>,
}

fn elapsed_ns(started: Instant) -> u64 {
    started.elapsed().as_nanos().min(u64::MAX as u128) as u64
}

fn median_ns(samples: &[u64]) -> u64 {
    if samples.is_empty() {
        return 0;
    }
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    sorted[sorted.len() / 2]
}

fn context_options(input: &NativeKvStateBenchmarkInput) -> ForgeCoreContextOptions {
    ForgeCoreContextOptions {
        n_ctx: Some(input.context),
        n_threads: input.threads.max(1) as usize,
        n_threads_batch: Some(input.threads.max(1) as usize),
        n_seq_max: Some(1),
        ..ForgeCoreContextOptions::default()
    }
}

fn argmax(values: &[f32]) -> u32 {
    values
        .iter()
        .enumerate()
        .max_by(|left, right| left.1.total_cmp(right.1))
        .map(|(index, _)| index as u32)
        .unwrap_or(0)
}

fn max_abs_diff(left: &[f32], right: &[f32]) -> f32 {
    left.iter()
        .zip(right)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max)
}

fn greedy_tokens(
    session: &mut crate::forgecore::ForgeCoreSession,
    prompt_len: usize,
    first_logits: &ForgeCoreLogits,
    max_tokens: u32,
) -> Result<Vec<u32>, ForgeCoreAdapterError> {
    let mut logits = first_logits.clone();
    let mut tokens = Vec::with_capacity(max_tokens as usize);
    for step in 0..max_tokens {
        let next = argmax(logits.values());
        tokens.push(next);
        if step + 1 == max_tokens {
            break;
        }
        let position = u32::try_from(prompt_len + step as usize)
            .map_err(|_| ForgeCoreAdapterError::Batch("token position overflow".to_string()))?;
        logits = session.decode_tokens(&[next], position)?;
        session.synchronize();
    }
    Ok(tokens)
}

pub fn run_native_kv_state_benchmark(
    input: &NativeKvStateBenchmarkInput,
) -> Result<NativeKvStateBenchmarkReport, NativeKvStateBenchError> {
    if input.model_path.trim().is_empty() {
        return Err(NativeKvStateBenchError::InvalidInput(
            "model_path is required".to_string(),
        ));
    }
    if input.prompt.trim().is_empty() {
        return Err(NativeKvStateBenchError::InvalidInput(
            "prompt is empty".to_string(),
        ));
    }
    if input.context == 0 {
        return Err(NativeKvStateBenchError::InvalidInput(
            "context must be positive".to_string(),
        ));
    }
    if input.threads == 0 {
        return Err(NativeKvStateBenchError::InvalidInput(
            "threads must be positive".to_string(),
        ));
    }
    if input.trials == 0 || input.trials > 10 {
        return Err(NativeKvStateBenchError::InvalidInput(
            "trials must be in 1..=10".to_string(),
        ));
    }
    input.cache.validate()?;

    let path = std::path::PathBuf::from(&input.model_path);
    let model_set = discover_model_set(&path)
        .map_err(|error| NativeKvStateBenchError::Model(error.to_string()))?;
    let gguf = model_set.merged_model();
    if let Some(architecture) = gguf.info().architecture.as_deref() {
        crate::support::ensure_forgecore_inference_supported(architecture)
            .map_err(NativeKvStateBenchError::Model)?;
    }

    let wall_started = Instant::now();
    forge_core::model::set_log_quiet(true);
    let mut model_options = ForgeCoreModelOptions {
        use_extra_bufts: !input.no_repack,
        ..ForgeCoreModelOptions::default()
    };
    if input.no_prefetch {
        model_options = model_options.with_no_prefetch();
    }
    let model = ForgeCoreModel::load_with_options(model_set.primary_path(), model_options)?;
    let tokenizer_contract = crate::tokenizer_contract::TokenizerContract::new(&model)
        .map_err(|error| NativeKvStateBenchError::Model(format!("tokenizer: {error}")))?;
    let prompt_tokens = tokenizer_contract
        .encode_prompt(&input.prompt)
        .map_err(|error| NativeKvStateBenchError::Model(format!("tokenizer: {error}")))?;
    if prompt_tokens.len() < 2 {
        return Err(NativeKvStateBenchError::InvalidInput(
            "prompt must tokenize to at least 2 tokens so a prefix can be cached".to_string(),
        ));
    }
    let prefix_len = prompt_tokens.len() - 1;
    if prefix_len < input.cache.min_prefix_tokens as usize {
        return Err(NativeKvStateBenchError::InvalidInput(format!(
            "prompt prefix has {prefix_len} token(s), below min_prefix_tokens {}",
            input.cache.min_prefix_tokens
        )));
    }
    drop(tokenizer_contract);
    let metadata = model.metadata().clone();
    let budget = Arc::new(SharedMemoryBudget::new(input.cache.max_bytes)?);
    let cache = NativeKvStateCache::new(input.cache.clone(), Arc::clone(&budget))?;

    // Untimed warmup: open a throwaway context and decode the full prompt so
    // graph reservation, allocator state and OS page cache are exercised
    // before timed trials. Page cache is never dropped.
    {
        let mut warmup_session = model.open_context(context_options(input))?;
        warmup_session.decode_tokens(&prompt_tokens, 0)?;
        warmup_session.synchronize();
    }

    // Store one native prefix snapshot outside the timed prompt-path trials.
    let prefix = &prompt_tokens[..prefix_len];
    let store = {
        let mut store_session = model.open_context(context_options(input))?;
        store_session.decode_tokens(prefix, 0)?;
        store_session.synchronize();
        let report = cache.store_from_session(&mut store_session, 0, prefix)?;
        drop(store_session);
        report
    };

    let mut full_times = Vec::with_capacity(input.trials as usize);
    let mut split_prefix_times = Vec::with_capacity(input.trials as usize);
    let mut split_last_times = Vec::with_capacity(input.trials as usize);
    let mut split_prompt_times = Vec::with_capacity(input.trials as usize);
    let mut restore_times = Vec::with_capacity(input.trials as usize);
    let mut cached_last_times = Vec::with_capacity(input.trials as usize);
    let mut cached_prompt_times = Vec::with_capacity(input.trials as usize);
    let mut full_greedy_times = Vec::with_capacity(input.trials as usize);
    let mut split_greedy_times = Vec::with_capacity(input.trials as usize);
    let mut cached_greedy_times = Vec::with_capacity(input.trials as usize);
    let mut full_greedy_tokens: Option<Vec<u32>> = None;
    let mut split_greedy_tokens: Option<Vec<u32>> = None;
    let mut cached_greedy_tokens: Option<Vec<u32>> = None;
    let mut greedy_all_trials_equal = true;
    let mut max_logit_diff_full = 0.0f32;
    let mut max_logit_diff_split = 0.0f32;
    let mut logits_comparable = true;
    let mut restore_report: Option<crate::native_kv_state::NativeKvStateRestoreReport> = None;

    for trial_index in 0..input.trials {
        // Full-prompt single-batch baseline (reference; not the strict split
        // kernel/batch equivalence baseline).
        let mut baseline_session = model.open_context(context_options(input))?;
        let started = Instant::now();
        let baseline_logits = baseline_session.decode_tokens(&prompt_tokens, 0)?;
        baseline_session.synchronize();
        full_times.push(elapsed_ns(started));
        let greedy_started = Instant::now();
        let tokens = greedy_tokens(
            &mut baseline_session,
            prompt_tokens.len(),
            &baseline_logits,
            input.max_tokens,
        )?;
        full_greedy_times.push(elapsed_ns(greedy_started));
        match &full_greedy_tokens {
            Some(reference) if *reference != tokens => greedy_all_trials_equal = false,
            None => full_greedy_tokens = Some(tokens),
            _ => {}
        }
        drop(baseline_session);

        // Split-prefill baseline: decode prefix then last token without cache.
        let mut split_session = model.open_context(context_options(input))?;
        let split_started = Instant::now();
        let prefix_started = Instant::now();
        split_session.decode_tokens(prefix, 0)?;
        split_session.synchronize();
        split_prefix_times.push(elapsed_ns(prefix_started));
        let last_started = Instant::now();
        let split_logits =
            split_session.decode_tokens(&prompt_tokens[prefix_len..], prefix_len as u32)?;
        split_session.synchronize();
        split_last_times.push(elapsed_ns(last_started));
        split_prompt_times.push(elapsed_ns(split_started));
        let greedy_started = Instant::now();
        let tokens = greedy_tokens(
            &mut split_session,
            prompt_tokens.len(),
            &split_logits,
            input.max_tokens,
        )?;
        split_greedy_times.push(elapsed_ns(greedy_started));
        match &split_greedy_tokens {
            Some(reference) if *reference != tokens => greedy_all_trials_equal = false,
            None => split_greedy_tokens = Some(tokens),
            _ => {}
        }
        drop(split_session);

        // Cached restore path: fresh context imports snapshot then decodes last.
        let mut restore_session = model.open_context(context_options(input))?;
        let restore_started = Instant::now();
        let restore = cache
            .restore_to_session(&mut restore_session, 0, &prompt_tokens)?
            .ok_or_else(|| {
                NativeKvStateBenchError::InvalidInput(
                    "native KV state was not found for the restored prompt prefix".to_string(),
                )
            })?;
        let restore_ns = elapsed_ns(restore_started);
        if trial_index == 0 {
            restore_report = Some(restore);
        }
        let last_started = Instant::now();
        let cached_logits =
            restore_session.decode_tokens(&prompt_tokens[prefix_len..], prefix_len as u32)?;
        restore_session.synchronize();
        let cached_last_ns = elapsed_ns(last_started);
        restore_times.push(restore_ns);
        cached_last_times.push(cached_last_ns);
        cached_prompt_times.push(restore_ns.saturating_add(cached_last_ns));
        let greedy_started = Instant::now();
        let tokens = greedy_tokens(
            &mut restore_session,
            prompt_tokens.len(),
            &cached_logits,
            input.max_tokens,
        )?;
        cached_greedy_times.push(elapsed_ns(greedy_started));
        match &cached_greedy_tokens {
            Some(reference) if *reference != tokens => greedy_all_trials_equal = false,
            None => cached_greedy_tokens = Some(tokens),
            _ => {}
        }
        if baseline_logits.values().len() != cached_logits.values().len()
            || split_logits.values().len() != cached_logits.values().len()
        {
            logits_comparable = false;
        } else {
            max_logit_diff_full = max_logit_diff_full.max(max_abs_diff(
                baseline_logits.values(),
                cached_logits.values(),
            ));
            max_logit_diff_split = max_logit_diff_split
                .max(max_abs_diff(split_logits.values(), cached_logits.values()));
        }
        drop(restore_session);
    }

    let restore = restore_report.ok_or_else(|| {
        NativeKvStateBenchError::InvalidInput(
            "native KV state restore produced no report".to_string(),
        )
    })?;

    let baseline_full_prompt_ns = median_ns(&full_times);
    let baseline_split_prefix_ns = median_ns(&split_prefix_times);
    let baseline_split_last_token_ns = median_ns(&split_last_times);
    let baseline_split_prompt_ns = median_ns(&split_prompt_times);
    let baseline_full_greedy_ns = median_ns(&full_greedy_times);
    let baseline_split_greedy_ns = median_ns(&split_greedy_times);
    let restore_import_ns = median_ns(&restore_times);
    let cached_last_token_decode_ns = median_ns(&cached_last_times);
    let cached_prompt_path_ns = median_ns(&cached_prompt_times);
    let cached_greedy_ns = median_ns(&cached_greedy_times);
    let baseline_full_greedy_tokens = full_greedy_tokens.unwrap_or_default();
    let baseline_split_greedy_tokens = split_greedy_tokens.unwrap_or_default();
    let cached_greedy_tokens = cached_greedy_tokens.unwrap_or_default();
    let greedy_tokens_equal_full_baseline =
        greedy_all_trials_equal && baseline_full_greedy_tokens == cached_greedy_tokens;
    let greedy_tokens_equal_split_baseline =
        greedy_all_trials_equal && baseline_split_greedy_tokens == cached_greedy_tokens;
    let logits_finite =
        max_logit_diff_full.is_finite() && max_logit_diff_split.is_finite() && logits_comparable;
    let observed_restore_speedup_vs_split_baseline = if cached_prompt_path_ns > 0 {
        Some(baseline_split_prompt_ns as f64 / cached_prompt_path_ns as f64)
    } else {
        None
    };

    let cache_stats_before_shutdown = cache.stats()?;
    let cache_snapshot_before_shutdown = cache.snapshot()?;
    let accounting_before_shutdown = cache.verify_accounting()?;
    let budget_before_cleanup = cache.budget_snapshot()?;
    let shutdown = cache.shutdown()?;
    let accounting_after_shutdown = cache.verify_accounting()?;
    let budget_after_shutdown = cache.budget_snapshot()?;

    let mut failure_events = Vec::new();
    if restore.context_key != store.context_key {
        failure_events
            .push("store and restore native context compatibility keys differ".to_string());
    }
    if restore.entry_id != store.entry_id {
        failure_events.push(format!(
            "restore used entry {}, expected {}",
            restore.entry_id, store.entry_id
        ));
    }
    if restore.restored_tokens as usize != prefix_len {
        failure_events.push(format!(
            "restored {} tokens, expected {prefix_len}",
            restore.restored_tokens
        ));
    }
    if restore.imported_bytes != store.bytes {
        failure_events.push(format!(
            "imported {} bytes, stored {} bytes",
            restore.imported_bytes, store.bytes
        ));
    }
    if !logits_finite || max_logit_diff_split > LOGIT_TOLERANCE {
        failure_events.push(format!(
            "restored logits differ from split-prefill baseline by {max_logit_diff_split:e} (tolerance {LOGIT_TOLERANCE:e})"
        ));
    }
    if !greedy_tokens_equal_full_baseline {
        failure_events.push(format!(
            "greedy tokens differ from full-prompt baseline: baseline={baseline_full_greedy_tokens:?} restored={cached_greedy_tokens:?}"
        ));
    }
    if !greedy_tokens_equal_split_baseline {
        failure_events.push(format!(
            "greedy tokens differ from split-prefill baseline: baseline={baseline_split_greedy_tokens:?} restored={cached_greedy_tokens:?}"
        ));
    }
    if !accounting_before_shutdown.ok {
        failure_events.push(format!(
            "pre-shutdown accounting issues: {:?}",
            accounting_before_shutdown.issues
        ));
    }
    if !accounting_after_shutdown.ok {
        failure_events.push(format!(
            "post-shutdown accounting issues: {:?}",
            accounting_after_shutdown.issues
        ));
    }
    if budget_after_shutdown.used_bytes != 0 {
        failure_events.push(format!(
            "budget after shutdown is {} bytes, expected 0",
            budget_after_shutdown.used_bytes
        ));
    }
    if cache_snapshot_before_shutdown.stats.restores_succeeded != u64::from(input.trials)
        || cache_snapshot_before_shutdown.stats.restores_failed != 0
    {
        failure_events.push(format!(
            "cache restore stats recorded succeeded={} failed={}, expected {} successes and 0 failures",
            cache_snapshot_before_shutdown.stats.restores_succeeded,
            cache_snapshot_before_shutdown.stats.restores_failed,
            input.trials
        ));
    }
    let verification_passed = failure_events.is_empty();
    let comparison = NativeKvStateComparison {
        prompt_tokens: prompt_tokens.len() as u64,
        prefix_tokens_reused: prefix_len as u32,
        state_bytes: store.bytes,
        trials: input.trials,
        baseline_full_prompt_ns,
        baseline_full_prompt_ns_samples: full_times,
        baseline_full_greedy_ns,
        baseline_full_greedy_tokens,
        baseline_split_prefix_ns,
        baseline_split_last_token_ns,
        baseline_split_prompt_ns,
        baseline_split_prompt_ns_samples: split_prompt_times,
        baseline_split_greedy_ns,
        baseline_split_greedy_tokens,
        restore_import_ns,
        restore_import_ns_samples: restore_times,
        cached_last_token_decode_ns,
        cached_prompt_path_ns,
        cached_prompt_path_ns_samples: cached_prompt_times,
        cached_greedy_ns,
        cached_greedy_tokens,
        max_abs_logit_diff_vs_full_prompt: max_logit_diff_full,
        max_abs_logit_diff_vs_split_baseline: max_logit_diff_split,
        greedy_tokens_equal_full_baseline,
        greedy_tokens_equal_split_baseline,
        observed_restore_speedup_vs_split_baseline,
        notes: vec![
            "one untimed warmup decode precedes timed trials; reported values are medians of the configured trials with per-trial samples retained"
                .to_string(),
            "strict equivalence baseline decodes the same prefix then final prompt token without caching; the cached path imports the native KV snapshot and decodes only the final prompt token"
                .to_string(),
            "full-prompt single-batch baseline logits are reported separately because native batch/kernel ordering can produce numeric differences from split prefill on some architectures"
                .to_string(),
            "host observation only; snapshot export and model load are excluded from cached prompt path timing and OS page cache is uncontrolled"
                .to_string(),
            "not a sustained throughput benchmark or a claim of long-context/native-attention paging".to_string(),
        ],
    };
    let report = NativeKvStateBenchmarkReport {
        schema_version: NATIVE_KV_STATE_BENCH_SCHEMA_VERSION,
        input: input.clone(),
        prompt_tokens,
        context_key: store.context_key.clone(),
        store,
        restore,
        comparison,
        cache_stats_before_shutdown,
        cache_snapshot_before_shutdown,
        accounting_before_shutdown,
        shutdown,
        accounting_after_shutdown,
        budget_before_cleanup,
        budget_after_shutdown,
        verification_passed,
        verification_notes: vec![
            format!(
                "forgeCORE model metadata: layers={} kv_heads={} vocab={} params={} size={} bytes",
                metadata.layer_count,
                metadata.kv_head_count,
                metadata.vocab_size,
                metadata.n_params,
                metadata.size_bytes
            ),
            "native sequence state was exported by forgeCORE, charged to SharedMemoryBudget (kv:native_state:*), restored into a fresh context, and released on shutdown"
                .to_string(),
            "cached greedy continuation must match both baselines exactly and cached last-token logits must match the split-prefill baseline within 1e-5".to_string(),
        ],
        failure_events,
        wall_ns: elapsed_ns(wall_started),
        notes: vec![
            "native KV state snapshot cache validation; snapshots are native serialized KV cells, not R11.5 paged KV blocks"
                .to_string(),
            "RAMforge MemoryBudget tracks cache snapshot bytes only; native context/model/KV allocations remain native-owned"
                .to_string(),
            "no GPU/VRAM KV transfer, native paged attention, or long-context inference claim is made".to_string(),
        ],
    };
    Ok(report)
}
