//! Opt-in real-model R11.3 validation for the forgeCORE expert boundary and
//! RAMforge resident-expert static placement.
//!
//! Requires `FORGE_TEST_MODEL=<DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf>`
//! (or another MoE model with the same 64 experts / 6 used, 26 MoE layers
//! layout) and the patched pinned native build.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::time::Instant;

use ramforge_runtime::{
    ExpertBoundaryBridge, ExpertCacheConfig, ExpertRoutingOptions, ExpertTensorKind,
    ExpertWindowOutcome, ForgeCoreContextOptions, ForgeCoreModel, ForgeCoreModelOptions,
    PrefetchConfig, PrefetchPolicy, SharedBudgetSnapshot, WeightStreamingConfig,
};
use serde::Serialize;

const PROMPT_TOKENS: [u32; 2] = [1, 2];
const MAX_LOGIT_DIFF_TOLERANCE: f32 = 1e-5;

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

fn env_u32(name: &str, default: u32) -> u32 {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

fn max_abs_diff(left: &[f32], right: &[f32]) -> f32 {
    assert_eq!(left.len(), right.len());
    left.iter()
        .zip(right.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max)
}

fn argmax(values: &[f32]) -> u32 {
    values
        .iter()
        .enumerate()
        .max_by(|left, right| left.1.total_cmp(right.1))
        .map(|(index, _)| index as u32)
        .expect("non-empty logits")
}

fn routing_by_layer(
    observations: &[ramforge_runtime::ExpertRoutingObservation],
) -> BTreeMap<u32, BTreeSet<u32>> {
    let mut map = BTreeMap::new();
    for observation in observations {
        if let Some(layer) = observation
            .layer
            .and_then(|layer| u32::try_from(layer).ok())
        {
            let entry: &mut BTreeSet<u32> = map.entry(layer).or_default();
            entry.extend(observation.selected_experts.iter().copied());
        }
    }
    map
}

fn session_options(threads: u32, routing: bool) -> ForgeCoreContextOptions {
    ForgeCoreContextOptions {
        n_ctx: Some(256),
        n_threads: threads as usize,
        n_threads_batch: Some(threads as usize),
        n_batch: Some(16),
        n_ubatch: Some(16),
        n_seq_max: Some(1),
        routing: routing.then_some(ExpertRoutingOptions {
            max_observations: 4096,
            expert_count: 64,
            expert_used_count: 6,
        }),
        ..ForgeCoreContextOptions::default()
    }
}

fn demand_events_by_token(
    events: &[ramforge_runtime::ExpertBoundaryEvent],
    layers_per_token: usize,
) -> Vec<BTreeMap<u32, BTreeSet<u32>>> {
    let demands: Vec<_> = events
        .iter()
        .filter(|event| {
            event.kind == ramforge_runtime::ExpertBoundaryEventKind::Demand && event.success
        })
        .collect();
    assert_eq!(demands.len() % layers_per_token, 0);
    demands
        .chunks(layers_per_token)
        .map(|chunk| {
            let mut map = BTreeMap::new();
            for event in chunk {
                map.insert(
                    event.layer,
                    event
                        .unique_experts
                        .iter()
                        .copied()
                        .collect::<BTreeSet<_>>(),
                );
            }
            map
        })
        .collect()
}

#[derive(Debug, Serialize)]
struct LifecycleEvidence {
    observer_installed: bool,
    active_windows: u32,
    context_id: u64,
    execution_generation: u64,
    demand_windows: u64,
    completed_windows: u64,
    failed_windows: u64,
    cancelled_windows: u64,
    aborted_executions: u64,
    last_layer: Option<u32>,
    last_status: i32,
    last_window_id: u64,
}

impl From<&ramforge_runtime::ExpertLifecycleState> for LifecycleEvidence {
    fn from(state: &ramforge_runtime::ExpertLifecycleState) -> Self {
        Self {
            observer_installed: state.observer_installed,
            active_windows: state.active_windows,
            context_id: state.context_id,
            execution_generation: state.execution_generation,
            demand_windows: state.demand_windows,
            completed_windows: state.completed_windows,
            failed_windows: state.failed_windows,
            cancelled_windows: state.cancelled_windows,
            aborted_executions: state.aborted_executions,
            last_layer: state.last_layer,
            last_status: state.last_status,
            last_window_id: state.last_window_id,
        }
    }
}

#[derive(Debug, Serialize)]
struct EvidenceReport {
    schema_version: u32,
    model_path: String,
    model_id: String,
    n_expert: u32,
    n_expert_used: u32,
    routed_tensor_count: u32,
    shared_tensor_count: u32,
    moe_layers: Vec<u32>,
    layer1_routed_tensor_names: Vec<String>,
    selected_static_experts: Vec<u32>,
    native_copied_bytes: u64,
    native_slab_bytes: u64,
    static_window_misses: u64,
    static_window_hits: u64,
    static_bindings: Vec<ramforge_runtime::StaticExpertBinding>,
    token0_max_abs_logit_diff: f32,
    token1_max_abs_logit_diff: f32,
    token0_baseline_greedy: u32,
    token0_bound_greedy: u32,
    token1_baseline_greedy: u32,
    token1_bound_greedy: u32,
    routing_layers_per_token: usize,
    routing_order_layers: Vec<u32>,
    first_run_boundary_stats: ramforge_runtime::ExpertBoundaryStats,
    second_token_boundary_stats: ramforge_runtime::ExpertBoundaryStats,
    repeated_request_boundary_stats: ramforge_runtime::ExpertBoundaryStats,
    first_run_lifecycle: LifecycleEvidence,
    repeated_request_max_abs_logit_diff: f32,
    failure_error: String,
    failure_boundary_stats: ramforge_runtime::ExpertBoundaryStats,
    failure_lifecycle: LifecycleEvidence,
    recovery_max_abs_logit_diff: f32,
    recovery_boundary_stats: ramforge_runtime::ExpertBoundaryStats,
    recovered_active_windows: u64,
    close_report: serde_json::Value,
    budget_before_close: SharedBudgetSnapshot,
    budget_after_close: SharedBudgetSnapshot,
    elapsed_ms: u64,
    notes: Vec<String>,
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL=<DeepSeek-Coder-V2-Lite GGUF>; opt-in real-model R11.3 expert boundary validation"]
fn deepseek_expert_boundary_static_placement_and_ramforge_residency() {
    let Some(path) = std::env::var_os("FORGE_TEST_MODEL").map(PathBuf::from) else {
        eprintln!("SKIP: FORGE_TEST_MODEL not set");
        return;
    };
    assert!(
        path.is_file(),
        "missing FORGE_TEST_MODEL at {}",
        path.display()
    );
    forge_core::model::set_log_quiet(true);
    let started = Instant::now();
    let threads = env_u32("FORGE_TEST_THREADS", 4);
    let cache_mb = env_u64("FORGE_TEST_EXPERT_CACHE_MB", 1_024);
    let budget_mb = env_u64("FORGE_TEST_EXPERT_BUDGET_MB", 1_536);

    let model = ForgeCoreModel::load_with_options(
        &path,
        ForgeCoreModelOptions {
            use_extra_bufts: false,
            load_mode: forge_core::ModelLoadMode::MmapNoPrefetch,
            ..ForgeCoreModelOptions::default()
        },
    )
    .expect("load DeepSeek model");
    let info = model.expert_info().expect("expert info");
    assert!(info.is_moe);
    assert_eq!(info.n_expert, 64);
    assert_eq!(info.n_expert_used, 6);
    assert_eq!(info.n_layer, 27);
    assert_eq!(info.routed_tensor_count, 78);
    assert_eq!(info.shared_tensor_count, 78);
    assert_eq!(info.binding_generation, 0);

    let tensors = model.expert_tensors().expect("expert tensors");
    let routed: Vec<_> = tensors
        .iter()
        .filter(|tensor| tensor.kind == ExpertTensorKind::Routed)
        .collect();
    let shared: Vec<_> = tensors
        .iter()
        .filter(|tensor| tensor.kind == ExpertTensorKind::Shared)
        .collect();
    assert_eq!(routed.len(), 78);
    assert_eq!(shared.len(), 78);
    assert!(routed.iter().all(|tensor| {
        tensor.bindable
            && tensor.n_expert == 64
            && tensor.host_buffer
            && !tensor.repacked
            && tensor.slice_bytes * 64 == tensor.tensor_bytes
    }));
    assert!(shared
        .iter()
        .all(|tensor| !tensor.bindable && tensor.n_expert == 1));
    let moe_layers: BTreeSet<u32> = routed.iter().filter_map(|tensor| tensor.layer).collect();
    assert_eq!(moe_layers.len(), 26);
    assert!(!moe_layers.contains(&0));
    assert!(moe_layers.contains(&1));
    assert!(moe_layers.contains(&26));

    // Baseline CPU decode: prefills token 1 at position 0 then token 2 at
    // position 1, capturing actual per-layer routing order and logits.
    let mut baseline = model
        .open_context(session_options(threads, true))
        .expect("baseline context");
    let baseline_logits_0 = baseline
        .decode_tokens(&[PROMPT_TOKENS[0]], 0)
        .expect("baseline token 0")
        .values()
        .to_vec();
    let baseline_routing_0 = routing_by_layer(&baseline.routing_observations());
    baseline.clear_routing_observations();
    baseline
        .decode_tokens(&[PROMPT_TOKENS[1]], 1)
        .expect("baseline token 1");
    let baseline_logits_1 = baseline
        .logits(0)
        .expect("baseline logits 1")
        .values()
        .to_vec();
    let baseline_routing_1 = routing_by_layer(&baseline.routing_observations());

    assert_eq!(baseline_routing_0.len(), 26);
    assert_eq!(baseline_routing_1.len(), 26);
    let layers_in_order: Vec<u32> = baseline_routing_0.keys().copied().collect();
    assert_eq!(
        layers_in_order,
        moe_layers.iter().copied().collect::<Vec<_>>()
    );
    assert!(baseline_routing_0
        .values()
        .all(|experts| experts.len() == 6));
    let static_experts: Vec<u32> = baseline_routing_0
        .get(&1)
        .expect("layer 1 routing")
        .iter()
        .copied()
        .take(2)
        .collect();
    assert_eq!(static_experts.len(), 2);
    let layer1_routed: Vec<_> = routed
        .iter()
        .filter(|tensor| tensor.layer == Some(1))
        .collect();
    assert_eq!(layer1_routed.len(), 3);
    let layer1_tensor_names: Vec<String> = layer1_routed
        .iter()
        .map(|tensor| tensor.name.clone())
        .collect();
    let expected_slab_bytes: u64 = layer1_routed
        .iter()
        .map(|tensor| tensor.slice_bytes)
        .sum::<u64>()
        * static_experts.len() as u64;

    let bridge = ExpertBoundaryBridge::new(
        &path,
        ExpertCacheConfig {
            weight: WeightStreamingConfig {
                resident_capacity_bytes: cache_mb * 1024 * 1024,
                staging_bytes: 16 * 1024 * 1024,
            },
            prefetch: PrefetchConfig {
                policy: PrefetchPolicy::DemandOnly,
                ..PrefetchConfig::default()
            },
        },
        budget_mb * 1024 * 1024,
    )
    .expect("bridge");
    assert_eq!(bridge.manager().catalog().moe_layer_count, 26);

    let mut bound = model
        .open_context(session_options(threads, true))
        .expect("bound context");
    let static_report = bridge
        .bind_static_experts(&bound, 1, &static_experts)
        .expect("static bind");
    assert_eq!(static_report.schema_version, 1);
    assert_eq!(static_report.layer, 1);
    assert_eq!(static_report.experts, static_experts);
    assert_eq!(static_report.window.layer, 1);
    assert_eq!(static_report.window.experts.len(), static_experts.len());
    assert_eq!(static_report.window.misses, static_experts.len() as u64);
    assert_eq!(static_report.window.hits, 0);
    assert_eq!(static_report.window.bytes_loaded, expected_slab_bytes);
    assert_eq!(
        static_report.completion.released_pins,
        static_experts.len() as u64
    );
    assert_eq!(static_report.native_binding_generation, 1);
    assert_eq!(static_report.native_copied_bytes, expected_slab_bytes);
    assert_eq!(static_report.native_slab_bytes, expected_slab_bytes);
    assert_eq!(
        static_report.bindings.len(),
        layer1_routed.len() * static_experts.len()
    );
    assert!(static_report
        .bindings
        .iter()
        .all(|binding| binding.effective_placement == "host-bound-slab"));
    assert!(static_report.budget_after.used_bytes >= expected_slab_bytes);

    bound
        .set_expert_demand_handler(bridge.handler())
        .expect("install bridge handler");
    let bound_logits_0 = bound
        .decode_tokens(&[PROMPT_TOKENS[0]], 0)
        .expect("bound token 0")
        .values()
        .to_vec();
    let diff_0 = max_abs_diff(&baseline_logits_0, &bound_logits_0);
    assert!(
        diff_0 <= MAX_LOGIT_DIFF_TOLERANCE,
        "token 0 logits diverged by {diff_0}"
    );
    let greedy_base_0 = argmax(&baseline_logits_0);
    let greedy_bound_0 = argmax(&bound_logits_0);
    assert_eq!(greedy_base_0, greedy_bound_0);

    let events_0 = bound.expert_boundary_events();
    assert_eq!(events_0.len(), 52);
    let token_maps = demand_events_by_token(&events_0, 26);
    assert_eq!(token_maps.len(), 1);
    assert_eq!(token_maps[0], baseline_routing_0);
    let demand_layers: Vec<u32> = events_0
        .iter()
        .filter(|event| event.kind == ramforge_runtime::ExpertBoundaryEventKind::Demand)
        .map(|event| event.layer)
        .collect();
    assert_eq!(demand_layers, layers_in_order);
    assert!(events_0
        .iter()
        .all(|event| event.success && event.error.is_none()));
    let release_outcomes: Vec<_> = events_0.iter().filter_map(|event| event.outcome).collect();
    assert_eq!(release_outcomes.len(), 26);
    assert!(release_outcomes
        .iter()
        .all(|outcome| *outcome == ExpertWindowOutcome::Completed));
    let first_stats = bridge.stats();
    assert_eq!(first_stats.demand_requests, 26);
    assert_eq!(first_stats.demand_successes, 26);
    assert_eq!(first_stats.demand_failures, 0);
    assert_eq!(first_stats.release_completed, 26);
    assert_eq!(first_stats.active_windows, 0);
    // The two statically loaded layer-1 experts were still cache-resident and
    // were reused by the actual layer-1 demand window.
    assert_eq!(first_stats.hits, 2);
    assert_eq!(first_stats.misses, 26 * 6 - 2);
    assert!(first_stats.bytes_loaded > expected_slab_bytes);
    assert_eq!(
        first_stats.bytes_requested,
        first_stats.bytes_loaded + expected_slab_bytes
    );
    let lifecycle_0 = bound.expert_lifecycle_state().expect("lifecycle");
    assert!(lifecycle_0.observer_installed);
    assert_eq!(lifecycle_0.active_windows, 0);
    assert_eq!(lifecycle_0.demand_windows, 26);
    assert_eq!(lifecycle_0.completed_windows, 26);
    assert_eq!(lifecycle_0.failed_windows, 0);
    assert_eq!(lifecycle_0.aborted_executions, 0);
    let bindings_after_0 = bound.expert_bindings().expect("bindings after token 0");
    assert_eq!(bindings_after_0.len(), 6);
    assert!(bindings_after_0
        .iter()
        .all(|binding| binding.bound && binding.consume_count > 0));
    assert!(bindings_after_0
        .iter()
        .all(|binding| binding.effective_placement == forge_core::ExpertPlacement::HostBoundSlab));

    let bound_logits_1 = bound
        .decode_tokens(&[PROMPT_TOKENS[1]], 1)
        .expect("bound token 1")
        .values()
        .to_vec();
    let diff_1 = max_abs_diff(&baseline_logits_1, &bound_logits_1);
    assert!(
        diff_1 <= MAX_LOGIT_DIFF_TOLERANCE,
        "token 1 logits diverged by {diff_1}"
    );
    let greedy_base_1 = argmax(&baseline_logits_1);
    let greedy_bound_1 = argmax(&bound_logits_1);
    assert_eq!(greedy_base_1, greedy_bound_1);
    let events_1 = bound.expert_boundary_events();
    assert_eq!(events_1.len(), 104);
    let token_maps = demand_events_by_token(&events_1, 26);
    assert_eq!(token_maps.len(), 2);
    assert_eq!(token_maps[1], baseline_routing_1);
    let second_stats = bridge.stats();
    assert_eq!(second_stats.demand_requests, 52);
    assert_eq!(second_stats.demand_successes, 52);
    assert_eq!(second_stats.release_completed, 52);
    assert_eq!(second_stats.release_failures, 0);
    assert_eq!(second_stats.active_windows, 0);

    // Repeated request: reset KV and request the same first token again on the
    // same context. The actual selected layer/work order is unchanged and the
    // RAMforge cache now serves observed reuse hits instead of re-reading.
    bound.clear_kv();
    let repeated_logits = bound
        .decode_tokens(&[PROMPT_TOKENS[0]], 0)
        .expect("repeated bound token 0")
        .values()
        .to_vec();
    let repeated_diff = max_abs_diff(&baseline_logits_0, &repeated_logits);
    assert!(
        repeated_diff <= MAX_LOGIT_DIFF_TOLERANCE,
        "repeated request logits diverged by {repeated_diff}"
    );
    let repeated_stats = bridge.stats();
    assert_eq!(repeated_stats.demand_requests, 78);
    assert_eq!(repeated_stats.demand_successes, 26 * 3);
    assert_eq!(repeated_stats.release_completed, 78);
    assert_eq!(repeated_stats.active_windows, 0);
    assert!(
        repeated_stats.hits > second_stats.hits,
        "expected observed cache reuse to increase hits ({} -> {})",
        second_stats.hits,
        repeated_stats.hits
    );

    // Failure injection: abort at layer 2 demand; verify clean lifecycle and
    // zero active RAMforge/native windows, then recover in a fresh session.
    bridge
        .set_injected_demand_failure(Some(2))
        .expect("inject failure");
    let mut failed = model
        .open_context(session_options(threads, true))
        .expect("failed context");
    failed
        .set_expert_demand_handler(bridge.handler())
        .expect("install failing handler");
    let failure_error = failed
        .decode_tokens(&[PROMPT_TOKENS[0]], 0)
        .expect_err("injected layer-2 demand failure must abort decode")
        .to_string();
    assert!(
        failure_error.contains("injected RAMforge expert boundary failure at layer 2"),
        "unexpected failure error: {failure_error}"
    );
    let failure_stats = bridge.stats();
    assert!(failure_stats.demand_failures >= 1);
    assert_eq!(failure_stats.active_windows, 0);
    // Three prior successful decodes released 26 windows each; layer 1 of the
    // aborted decode also completed before its layer-2 demand failed.
    assert_eq!(failure_stats.release_completed, 26 * 3 + 1);
    assert_eq!(bridge.manager().stats().expect("stats").active_windows, 0);
    let failure_lifecycle = failed.expert_lifecycle_state().expect("failure lifecycle");
    assert_eq!(failure_lifecycle.active_windows, 0);
    assert_eq!(failure_lifecycle.aborted_executions, 1);
    assert!(failure_lifecycle.failed_windows >= 1);
    let failed_bindings = failed.expert_bindings().expect("failed bindings");
    assert!(failed_bindings.iter().all(|binding| binding.bound));
    drop(failed);

    bridge
        .set_injected_demand_failure(None)
        .expect("clear injection");
    let mut recovered = model
        .open_context(session_options(threads, true))
        .expect("recovered context");
    recovered
        .set_expert_demand_handler(bridge.handler())
        .expect("install recovery handler");
    let recovered_logits = recovered
        .decode_tokens(&[PROMPT_TOKENS[0]], 0)
        .expect("recovered decode")
        .values()
        .to_vec();
    let recovery_diff = max_abs_diff(&baseline_logits_0, &recovered_logits);
    assert!(
        recovery_diff <= MAX_LOGIT_DIFF_TOLERANCE,
        "recovered logits diverged by {recovery_diff}"
    );
    let recovery_stats = bridge.stats();
    let recovery_lifecycle = recovered
        .expert_lifecycle_state()
        .expect("recovery lifecycle");
    assert_eq!(recovery_lifecycle.active_windows, 0);
    assert_eq!(bridge.manager().stats().expect("stats").active_windows, 0);

    // Clean unload and budget cleanup.
    let generation_before = model.expert_info().expect("info").binding_generation;
    let unbound = bound
        .unbind_all_experts(generation_before)
        .expect("unbind all static experts");
    assert_eq!(unbound.removed_count, 6);
    assert_eq!(unbound.binding_generation, generation_before + 1);
    assert!(bound.expert_bindings().expect("bindings").is_empty());
    assert_eq!(
        model.expert_info().expect("info").binding_generation,
        generation_before + 1
    );
    let budget_before_close = bridge.budget().snapshot().expect("budget before close");
    assert!(budget_before_close.used_bytes > 0);
    drop(bound);
    drop(recovered);
    drop(baseline);
    let close_report = bridge.close().expect("close bridge");
    let budget_after_close = bridge.budget().snapshot().expect("budget after close");
    assert_eq!(budget_after_close.used_bytes, 0);
    let close_report_json = serde_json::to_value(&close_report).expect("serialize close report");
    assert_eq!(close_report.active_windows_cancelled, 0);

    let report = EvidenceReport {
        schema_version: 1,
        model_path: path.to_string_lossy().to_string(),
        model_id: bridge.manager().catalog().model_id.clone(),
        n_expert: info.n_expert,
        n_expert_used: info.n_expert_used,
        routed_tensor_count: info.routed_tensor_count,
        shared_tensor_count: info.shared_tensor_count,
        moe_layers: moe_layers.iter().copied().collect(),
        layer1_routed_tensor_names: layer1_tensor_names,
        selected_static_experts: static_experts,
        native_copied_bytes: static_report.native_copied_bytes,
        native_slab_bytes: static_report.native_slab_bytes,
        static_window_misses: static_report.window.misses,
        static_window_hits: static_report.window.hits,
        static_bindings: static_report.bindings,
        token0_max_abs_logit_diff: diff_0,
        token1_max_abs_logit_diff: diff_1,
        token0_baseline_greedy: greedy_base_0,
        token0_bound_greedy: greedy_bound_0,
        token1_baseline_greedy: greedy_base_1,
        token1_bound_greedy: greedy_bound_1,
        routing_layers_per_token: 26,
        routing_order_layers: demand_layers,
        first_run_boundary_stats: first_stats,
        second_token_boundary_stats: second_stats,
        repeated_request_boundary_stats: repeated_stats,
        first_run_lifecycle: LifecycleEvidence::from(&lifecycle_0),
        repeated_request_max_abs_logit_diff: repeated_diff,
        failure_error,
        failure_boundary_stats: failure_stats,
        failure_lifecycle: LifecycleEvidence::from(&failure_lifecycle),
        recovery_max_abs_logit_diff: recovery_diff,
        recovery_boundary_stats: recovery_stats,
        recovered_active_windows: recovery_lifecycle.active_windows as u64,
        close_report: close_report_json,
        budget_before_close,
        budget_after_close,
        elapsed_ms: started.elapsed().as_millis().min(u64::MAX as u128) as u64,
        notes: vec![
            "baseline and bound runs use the same CPU model and identical expert slice bytes".to_string(),
            "bound expert slices were copied from RAMforge ExpertCacheManager resident segments into native host slabs".to_string(),
            "max logit tolerance 1e-5 is justified by identical CPU kernels/weights; observed diff is recorded".to_string(),
            "native slab bytes are separate from RAMforge SharedMemoryBudget; budget_after_close is RAMforge-managed only".to_string(),
            "no GPU/VRAM residency, device transfer, or within-layer prefetch benefit is claimed".to_string(),
        ],
    };
    if let Some(output) = std::env::var_os("FORGE_EVIDENCE_OUT") {
        std::fs::write(&output, serde_json::to_string_pretty(&report).unwrap())
            .expect("write evidence report");
    }
    println!(
        "R11.3 expert boundary evidence: logits diff token0={diff_0:e} token1={diff_1:e} repeated={repeated_diff:e} recovery={recovery_diff:e}; stats={:?}",
        report.repeated_request_boundary_stats
    );
}
