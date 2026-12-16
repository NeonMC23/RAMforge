//! Opt-in real-model validation for R11.7 native streaming execution integration.
//!
//! Requires `FORGE_TEST_MODEL=<MoE GGUF>` (DeepSeek-Coder-V2-Lite used for
//! evidence) and the pinned native build.

use std::path::PathBuf;

use ramforge_runtime::{
    run_native_execution_benchmark, AsyncStreamingConfig, ExpertCacheConfig,
    NativeExecutionBenchmarkInput, NativeKvStateConfig, PrefetchConfig, WeightStreamingConfig,
};

fn fixture() -> Option<PathBuf> {
    let path = PathBuf::from(std::env::var_os("FORGE_TEST_MODEL")?);
    path.is_file().then_some(path)
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL=<MoE GGUF> and a native build"]
fn native_streaming_execution_benchmark_verifies_real_moe_integration() {
    let Some(path) = fixture() else {
        eprintln!("SKIP: FORGE_TEST_MODEL not set");
        return;
    };
    let input = NativeExecutionBenchmarkInput {
        model_path: path.to_string_lossy().into_owned(),
        prompt: "The capital of France is".to_string(),
        context: 256,
        batch_tokens: 64,
        threads: 4,
        max_tokens: 1,
        budget_bytes: 1024 * 1024 * 1024,
        expert_cache: ExpertCacheConfig {
            weight: WeightStreamingConfig {
                resident_capacity_bytes: 256 * 1024 * 1024,
                staging_bytes: 8 * 1024 * 1024,
            },
            prefetch: PrefetchConfig::demand_only(),
        },
        async_config: AsyncStreamingConfig {
            worker_count: 2,
            queue_capacity: 64,
        },
        kv_cache: NativeKvStateConfig {
            max_bytes: 32 * 1024 * 1024,
            max_entries: 4,
            max_snapshot_bytes: 16 * 1024 * 1024,
            min_prefix_tokens: 1,
            eviction_policy: ramforge_runtime::KvEvictionPolicy::EvictUnreferencedLru,
        },
        static_experts_per_layer: 2,
        failure_layer: Some(2),
        no_repack: true,
        no_prefetch: true,
    };
    let report = run_native_execution_benchmark(&input).expect("native execution benchmark");
    assert!(
        report.verification_passed,
        "failures: {:?}",
        report.failure_events
    );
    assert_eq!(
        report.baseline_generation.token_ids,
        report.first_run.generation.token_ids
    );
    assert_eq!(
        report.baseline_generation.token_ids,
        report.second_run.generation.token_ids
    );
    assert!(report.second_run.generation.prompt_reused_tokens > 0);
    assert!(report.first_run.boundary_stats.demand_requests > 0);
    assert!(report.first_run.boundary_stats.active_windows == 0);
    assert!(report.first_run.async_stats.as_ref().is_some_and(|stats| {
        stats.completed_loads > 0 && stats.failed == 0 && stats.worker_panics == 0
    }));
    assert!(report
        .first_run
        .bindings
        .iter()
        .all(|binding| binding.consume_count > 0));
    assert!(report.cancellation.returned_cancelled);
    assert_eq!(report.cancellation.boundary_stats.active_windows, 0);
    assert!(report.failure.is_some());
    assert_eq!(
        report
            .failure
            .as_ref()
            .unwrap()
            .boundary_stats
            .active_windows,
        0
    );
    assert!(report.kv_accounting_before_shutdown.ok);
    assert!(report.kv_accounting_after_shutdown.ok);
    assert_eq!(report.budget_after_cleanup.used_bytes, 0);
    eprintln!(
        "native_streaming_execution: baseline={:?} first={:?} second={:?} reused={} demand_windows={} async_loads={} bytes_loaded={} static_consumed={}/{} budget_before={} budget_after={}",
        report.baseline_generation.token_ids,
        report.first_run.generation.token_ids,
        report.second_run.generation.token_ids,
        report.second_run.generation.prompt_reused_tokens,
        report.second_run.boundary_stats.demand_requests,
        report
            .second_run
            .async_stats
            .as_ref()
            .map(|stats| stats.completed_loads)
            .unwrap_or(0),
        report.second_run.boundary_stats.bytes_loaded,
        report
            .first_run
            .bindings
            .iter()
            .filter(|binding| binding.consume_count > 0)
            .count(),
        report.first_run.bindings.len(),
        report.budget_before_cleanup.used_bytes,
        report.budget_after_cleanup.used_bytes
    );
}
