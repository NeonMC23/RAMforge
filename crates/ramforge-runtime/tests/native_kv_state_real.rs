//! Opt-in real-model validation for bounded native KV state snapshots.
//!
//! Requires `FORGE_TEST_MODEL=<local GGUF>` and the pinned native build.

use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use ramforge_runtime::{
    collect_machine_profile, model_requirements, run_native_kv_state_benchmark,
    CustomRuntimeRequest, ForgeCoreContextOptions, ForgeCoreModel, ForgeCoreModelOptions,
    GenerationOptions, InferenceService, KvEvictionPolicy, MachineProfileConfig,
    ModelRequirementConfig, NativeKvContextKey, NativeKvStateBenchmarkInput, NativeKvStateCache,
    NativeKvStateConfig, RuntimePlan, RuntimeProfileKind, SeqState, SharedMemoryBudget,
};

fn fixture() -> Option<PathBuf> {
    let path = PathBuf::from(std::env::var_os("FORGE_TEST_MODEL")?);
    path.is_file().then_some(path)
}

fn service_for(
    path: &Path,
    context: u32,
    cache: Option<Arc<NativeKvStateCache>>,
) -> InferenceService {
    let model_set = ramforge_core::discover_model_set(path).expect("model set");
    let gguf = model_set.merged_model();
    let requirements = model_requirements(
        &gguf,
        ModelRequirementConfig {
            context_tokens: context,
            batch_tokens: 1,
            kv_bytes_per_element: 2,
        },
    );
    let machine = collect_machine_profile(&MachineProfileConfig {
        model_path: Some(path.to_path_buf()),
        ram_budget_bytes: Some(2 * 1024 * 1024 * 1024),
        ..MachineProfileConfig::default()
    });
    let plan = RuntimePlan::resolve(
        &machine,
        &requirements,
        path.to_string_lossy().as_ref(),
        RuntimeProfileKind::Custom,
        &CustomRuntimeRequest {
            context_tokens: Some(context),
            batch_tokens: Some(1),
            threads: Some(4),
            load_mode: Some("mmap".to_string()),
            no_repack: Some(true),
            device: Some("cpu".to_string()),
            gpu_layers: Some(0),
        },
    )
    .expect("plan");
    let mut service = InferenceService::new(plan).expect("service");
    if let Some(cache) = cache {
        service = service.with_native_kv_state_cache(cache);
    }
    service.load().expect("load");
    service.create_session().expect("session");
    service
}

fn generate_ids(service: &mut InferenceService, prompt: &str, max_tokens: u32) -> (Vec<u32>, u64) {
    let cancel = AtomicBool::new(false);
    let report = service
        .generate(
            &GenerationOptions {
                prompt: prompt.to_string(),
                max_tokens,
                temperature: 0.0,
                top_k: None,
                top_p: None,
            },
            &cancel,
            |_| Ok(()),
        )
        .expect("generation");
    (report.token_ids, report.stats.prompt_reused_tokens)
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL and a native build"]
fn native_sequence_snapshot_restore_matches_baseline_and_cleans_up() {
    let Some(path) = fixture() else {
        eprintln!("SKIP: FORGE_TEST_MODEL not set");
        return;
    };
    let input = NativeKvStateBenchmarkInput {
        model_path: path.to_string_lossy().into_owned(),
        prompt: "The capital of France is".to_string(),
        context: 256,
        threads: 4,
        max_tokens: 4,
        trials: 2,
        no_repack: true,
        no_prefetch: true,
        cache: NativeKvStateConfig {
            max_bytes: 32 * 1024 * 1024,
            max_entries: 4,
            max_snapshot_bytes: 16 * 1024 * 1024,
            min_prefix_tokens: 1,
            eviction_policy: KvEvictionPolicy::EvictUnreferencedLru,
        },
    };
    let report = run_native_kv_state_benchmark(&input).expect("benchmark");
    assert!(
        report.verification_passed,
        "failures: {:?}",
        report.failure_events
    );
    assert!(report.comparison.max_abs_logit_diff_vs_split_baseline <= 1e-5);
    assert!(report.comparison.greedy_tokens_equal_full_baseline);
    assert!(report.comparison.greedy_tokens_equal_split_baseline);
    assert_eq!(report.budget_after_shutdown.used_bytes, 0);
    assert!(report.accounting_after_shutdown.ok);
    eprintln!(
        "native_kv_state: state_bytes={} split_prompt_ns={} restore_ns={} cached_last_ns={} logit_diff_split={:e} greedy_equal_split={}",
        report.comparison.state_bytes,
        report.comparison.baseline_split_prompt_ns,
        report.comparison.restore_import_ns,
        report.comparison.cached_last_token_decode_ns,
        report.comparison.max_abs_logit_diff_vs_split_baseline,
        report.comparison.greedy_tokens_equal_split_baseline
    );
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL and a native build"]
fn inference_service_restores_native_kv_state_across_context_lifecycle() {
    let Some(path) = fixture() else {
        eprintln!("SKIP: FORGE_TEST_MODEL not set");
        return;
    };
    let budget = Arc::new(SharedMemoryBudget::new(32 * 1024 * 1024).expect("budget"));
    let cache = Arc::new(
        NativeKvStateCache::new(
            NativeKvStateConfig {
                max_bytes: 32 * 1024 * 1024,
                max_entries: 4,
                max_snapshot_bytes: 16 * 1024 * 1024,
                min_prefix_tokens: 1,
                eviction_policy: KvEvictionPolicy::EvictUnreferencedLru,
            },
            budget,
        )
        .expect("cache"),
    );
    let prompt = "The capital of France is";
    let mut first = service_for(&path, 256, Some(Arc::clone(&cache)));
    let (baseline_ids, baseline_reused) = generate_ids(&mut first, prompt, 4);
    assert_eq!(baseline_reused, 0);
    first.unload();
    drop(first);
    let stats_after_first = cache.stats().expect("stats");
    assert_eq!(stats_after_first.stores_succeeded, 1);
    assert!(stats_after_first.resident_bytes > 0);

    // Fresh service, model load and context restore from the cached snapshot.
    let mut second = service_for(&path, 256, Some(Arc::clone(&cache)));
    let (restored_ids, restored_reused) = generate_ids(&mut second, prompt, 4);
    assert!(
        restored_reused > 0,
        "native snapshot prefix should be reused"
    );
    assert_eq!(restored_ids, baseline_ids);
    let stats_after_second = cache.stats().expect("stats");
    assert_eq!(stats_after_second.restores_succeeded, 1);
    assert_eq!(stats_after_second.restores_failed, 0);
    assert_eq!(stats_after_second.active_leases, 0);
    assert!(cache.verify_accounting().expect("accounting").ok);
    second.unload();
    drop(second);
    let shutdown = cache.shutdown().expect("shutdown");
    assert!(shutdown.shutdown_complete);
    assert_eq!(cache.budget_snapshot().expect("budget").used_bytes, 0);
    assert!(cache.verify_accounting().expect("accounting").ok);
    eprintln!(
        "inference_service_native_kv: restored_prefix_tokens={} stores={} hits={} restores={} shutdown_bytes={}",
        restored_reused,
        stats_after_second.stores_succeeded,
        stats_after_second.lookup_hits,
        stats_after_second.restores_succeeded,
        shutdown.bytes_released
    );
}
#[test]
#[ignore = "requires FORGE_TEST_MODEL and a native build"]
fn corrupt_cached_snapshot_falls_back_to_full_prefill_without_changing_output() {
    let Some(path) = fixture() else {
        eprintln!("SKIP: FORGE_TEST_MODEL not set");
        return;
    };
    let prompt = "The capital of France is";
    let model_set = ramforge_core::discover_model_set(&path).expect("model set");
    let tokenizer =
        ramforge_core::Tokenizer::from_gguf(&model_set.merged_model()).expect("tokenizer");
    let prompt_tokens = tokenizer.encode(prompt, true);
    assert!(prompt_tokens.len() >= 2);
    let prefix = &prompt_tokens[..prompt_tokens.len() - 1];

    let budget = Arc::new(SharedMemoryBudget::new(32 * 1024 * 1024).expect("budget"));
    let cache = Arc::new(
        NativeKvStateCache::new(
            NativeKvStateConfig {
                max_bytes: 32 * 1024 * 1024,
                max_entries: 4,
                max_snapshot_bytes: 16 * 1024 * 1024,
                min_prefix_tokens: 1,
                eviction_policy: KvEvictionPolicy::EvictUnreferencedLru,
            },
            Arc::clone(&budget),
        )
        .expect("cache"),
    );
    // Build a compatible context key from a model load matching the service plan.
    let model = ForgeCoreModel::load_with_options(
        &path,
        ForgeCoreModelOptions {
            use_extra_bufts: false,
            ..ForgeCoreModelOptions::default()
        },
    )
    .expect("model");
    let session = model
        .open_context(ForgeCoreContextOptions {
            n_ctx: Some(256),
            n_threads: 4,
            n_threads_batch: Some(4),
            n_batch: Some(1),
            n_ubatch: Some(1),
            n_seq_max: Some(1),
            kv_type_k: ramforge_runtime::KvCacheType::F16,
            kv_type_v: ramforge_runtime::KvCacheType::F16,
            flash_attn: ramforge_runtime::FlashAttentionMode::Auto,
            offload_kqv: Some(true),
            op_offload: None,
            ..ForgeCoreContextOptions::default()
        })
        .expect("session");
    let context_key = NativeKvContextKey::from_session(&session);
    drop(session);
    // Commit structurally corrupt snapshot bytes under a matching prefix key.
    let corrupt_bytes = 8u64;
    let reservation = cache
        .reserve_export(&context_key, prefix, corrupt_bytes)
        .expect("reserve");
    reservation
        .commit(SeqState::from_bytes(vec![0u8; corrupt_bytes as usize]))
        .expect("commit corrupt state");
    assert_eq!(budget.used_bytes().expect("budget"), corrupt_bytes);

    let mut service = service_for(&path, 256, Some(Arc::clone(&cache)));
    let (ids, reused) = generate_ids(&mut service, prompt, 4);
    // Baseline reference from a fresh service without cache.
    let mut baseline = service_for(&path, 256, None);
    let (baseline_ids, _) = generate_ids(&mut baseline, prompt, 4);
    assert_eq!(reused, 0, "failed restore must fall back to full prefill");
    assert_eq!(ids, baseline_ids);
    let stats = cache.stats().expect("stats");
    assert_eq!(stats.restores_failed, 1);
    assert_eq!(stats.restores_succeeded, 0);
    assert_eq!(stats.active_leases, 0);
    assert!(cache.verify_accounting().expect("accounting").ok);
    service.unload();
    drop(service);
    baseline.unload();
    drop(baseline);
    cache.shutdown().expect("shutdown");
    assert_eq!(budget.used_bytes().expect("budget"), 0);
    assert!(cache.verify_accounting().expect("accounting").ok);
}
