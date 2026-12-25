#!/usr/bin/env python3
"""Analyze N3.5 GPU campaign summary.json into per-strategy medians and checks."""
import json
import statistics
import sys
from pathlib import Path


def med(vals):
    vals = [v for v in vals if v is not None]
    return statistics.median(vals) if vals else None


def get(d, *keys, default=None):
    cur = d
    for key in keys:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur



def compact_pipeline(report):
    if not isinstance(report, dict):
        return report
    def get(d, *keys, default=None):
        cur = d
        for key in keys:
            if not isinstance(cur, dict) or key not in cur:
                return default
            cur = cur[key]
        return cur
    residency = report.get('residency') or {}
    cache = report.get('cache') or {}
    transfers = report.get('transfers') or {}
    staged = transfers.get('staged_layers') or {}
    pae = transfers.get('provider_async_experts') or {}
    coord = report.get('coordinator') or {}
    return {
        'schema_version': report.get('schema_version'),
        'stage': report.get('stage'),
        'backend': report.get('backend'),
        'backend_owner': report.get('backend_owner'),
        'strategy': report.get('strategy'),
        'service_state': report.get('service_state'),
        'context_id': report.get('context_id'),
        'model_instance_id': report.get('model_instance_id'),
        'context_generation': report.get('context_generation'),
        'native_execution_observed': report.get('native_execution_observed'),
        'native_execution_successful_batches': report.get('native_execution_successful_batches'),
        'native_execution_failed_batches': report.get('native_execution_failed_batches'),
        'provider_safety_ok': report.get('provider_safety_ok'),
        'provider_safety_requires_recovery': report.get('provider_safety_requires_recovery'),
        'residency': {
            'backend': residency.get('backend'),
            'strategy': residency.get('strategy'),
            'entries_total': residency.get('entries_total'),
            'entries_reported': residency.get('entries_reported'),
            'entries_truncated': residency.get('entries_truncated'),
            'verified_native_entries': residency.get('verified_native_entries'),
            'ramforge_managed_entries': residency.get('ramforge_managed_entries'),
            'logical_intent_entries': residency.get('logical_intent_entries'),
            'unavailable_entries': residency.get('unavailable_entries'),
            'state_counts': residency.get('state_counts'),
            'entries': (residency.get('entries') or [])[:24],
            'notes': residency.get('notes'),
        },
        'cache': cache,
        'transfers': {
            'backend': transfers.get('backend'),
            'backend_owner': transfers.get('backend_owner'),
            'provider_async_available': transfers.get('provider_async_available'),
            'provider_async_unavailable_reason': transfers.get('provider_async_unavailable_reason'),
            'provider_async_experts': {
                k: pae.get(k)
                for k in (
                    'bridge_attached', 'provider_async_transfers_enabled', 'demand_requests',
                    'demand_successes', 'demand_failures', 'cache_hits', 'cache_misses',
                    'provider_async_submitted_jobs', 'provider_async_completed_jobs',
                    'provider_async_failed_jobs', 'provider_async_submitted_bytes',
                    'provider_async_completed_bytes', 'provider_async_staging_bytes_outstanding',
                    'provider_async_staging_bytes_peak', 'provider_async_max_pending_observed',
                    'provider_async_publication_groups_completed',
                    'provider_async_publication_failures', 'provider_async_max_pending_jobs_limit',
                    'provider_async_max_staging_bytes_limit', 'retained_window_reports',
                    'provider_wait_ns_total_in_retained_windows',
                    'provider_runtime_transfer_stats_available',
                    'provider_runtime_transfer_contract_version',
                    'provider_transfer_submitted_jobs', 'provider_transfer_submitted_bytes',
                    'provider_transfer_completed_jobs', 'provider_transfer_completed_bytes',
                    'provider_transfer_failed_jobs', 'provider_transfer_failed_bytes',
                    'provider_transfer_unknown_bytes', 'provider_transfer_inflight_jobs',
                    'provider_transfer_unresolved_jobs', 'provider_transfer_retained_failed_jobs',
                    'provider_transfer_history_capacity', 'provider_transfer_history_entries',
                    'provider_transfer_history_evictions', 'provider_transfer_history_samples',
                    'provider_transfer_history_wait_ns_total',
                    'provider_transfer_history_duration_ns_total',
                    'provider_transfer_history_earliest_submitted_ns',
                    'provider_transfer_history_latest_terminal_ns',
                    'provider_transfer_history_retained_failed_samples',
                    'provider_transfer_unavailable_reason', 'notes',
                )
            } if pae else None,
            'staged_layers': {
                k: staged.get(k)
                for k in (
                    'active_pending_pipeline', 'prepare_operations', 'prepare_failures',
                    'commit_operations', 'commit_failures', 'abort_operations',
                    'transfer_bytes_total', 'transfer_wait_ns_total',
                    'transfer_in_flight_at_commit_count', 'last_error', 'notes',
                )
            },
            'notes': transfers.get('notes'),
        },
        'scheduling': report.get('scheduling'),
        'lifecycle': report.get('lifecycle'),
        'events_capacity': coord.get('events_capacity'),
        'events_total': coord.get('events_total'),
        'events_evicted': coord.get('events_evicted'),
        'events_tail': (coord.get('events') or [])[-12:],
        'last_error': coord.get('last_error'),
        'notes': report.get('notes'),
    }


def summarize_run(r):
    w = r.get('wrapper') or {}
    pol = r.get('execution_policy_open') or {}
    adm = r.get('admission_full') or {}
    res = r.get('residency_full') or {}
    cfg = get(pol, 'requested_configuration', default={})
    gens = []
    for g in r.get('generations', []):
        req = g.get('request') or {}
        temperature = req.get('temperature')
        greedy = (temperature is None or temperature == 0.0)
        if not g.get('done'):
            err = g.get('error') or {}
            err_msg = err.get('error') if isinstance(err, dict) else str(err)
            err_kind = err.get('kind') if isinstance(err, dict) else None
            expected_rejection = (not greedy) and isinstance(err_msg, str) and 'greedy-only' in err_msg
            gens.append({
                'id': g.get('id'),
                'greedy': greedy,
                'error': True,
                'expected_configuration_rejection': expected_rejection,
                'error_kind': err_kind,
                'error_message': err_msg,
                'raw_error': g.get('error') or g.get('sample_event'),
            })
            continue
        done = g['done']
        st = done.get('stats') or {}
        gens.append({
            'id': g['id'],
            'greedy': greedy,
            'error': False,
            'token_ids': done.get('token_ids'),
            'text': done.get('text'),
            'stop_reason': st.get('stop_reason'),
            'generated_tokens': st.get('generated_tokens'),
            'prompt_tokens': st.get('prompt_tokens'),
            'prompt_processing_ns': st.get('prompt_processing_ns'),
            'time_to_first_token_ns': st.get('time_to_first_token_ns'),
            'decode_ns': st.get('decode_ns'),
            'total_generation_ns': st.get('total_generation_ns'),
            'generation_tokens_per_second': st.get('generation_tokens_per_second'),
            'decode_tokens_per_second': st.get('decode_tokens_per_second'),
            'prompt_tokens_per_second': st.get('prompt_tokens_per_second'),
            'storage_read_bytes': st.get('storage_read_bytes'),
            'major_faults': st.get('major_faults'),
            'minor_faults': st.get('minor_faults'),
            'anonymous_bytes': st.get('anonymous_bytes'),
            'rss_after_bytes': st.get('rss_after_bytes'),
        })
    unload = r.get('unload') or {}
    unload_report = unload if isinstance(unload, dict) else {}
    return {
        'run_dir': r.get('run_dir'),
        'strategy': r.get('strategy'),
        'mode': r.get('mode'),
        'trial': r.get('trial'),
        'exit_code': w.get('exit_code'),
        'breach': w.get('breach'),
        'elapsed_s': w.get('elapsed_seconds'),
        'admitted_anonymous_bytes_guard': w.get('admitted_anonymous_bytes'),
        'gpu_max_used_bytes': w.get('gpu_max_used_bytes'),
        'gpu_min_free_bytes': w.get('gpu_min_free_bytes'),
        'min_host_available_bytes': w.get('min_host_available_bytes'),
        'peak_anon_footprint_bytes': get(w, 'peaks', 'anon_footprint_bytes'),
        'peak_rss_file_bytes': get(w, 'peaks', 'rss_file_bytes'),
        'peak_vm_rss_bytes': get(w, 'peaks', 'vm_rss_bytes'),
        'admission_outcome': adm.get('outcome'),
        'admission_rejection': adm.get('rejection'),
        'device_id': adm.get('device_id'),
        'device_total_bytes': adm.get('device_total_bytes'),
        'device_free_bytes': adm.get('device_free_bytes'),
        'projected_total_device_bytes': adm.get('projected_total_device_bytes'),
        'host_required_bytes': adm.get('host_required_bytes'),
        'host_resident_routed_expert_bytes': adm.get('host_resident_routed_expert_bytes'),
        'offloaded_layers': adm.get('offloaded_layers'),
        'offloaded_transformer_layers': adm.get('offloaded_transformer_layers'),
        'requested_gpu_layers': adm.get('requested_gpu_layers'),
        'host_resident_routed_layer_count': adm.get('host_resident_routed_layer_count'),
        'routed_layer_count': adm.get('routed_layer_count'),
        'projected_moe_cache_bytes': adm.get('projected_moe_cache_bytes'),
        'moe_cache_required_bytes': adm.get('moe_cache_required_bytes'),
        'expert_residency_strategy': adm.get('expert_residency_strategy'),
        'native_effective_gpu_layers': res.get('effective_gpu_layers'),
        'native_gpu_transformer_layers': res.get('gpu_transformer_layers'),
        'native_cpu_transformer_layers': res.get('cpu_transformer_layers'),
        'output_device_type': res.get('output_device_type'),
        'native_moe_cache_configured_bytes': res.get('native_moe_cache_configured_bytes'),
        'residency_within_admission': res.get('within_admission'),
        'configured_requested_gpu_layers': cfg.get('requested_gpu_layers'),
        'configured_effective_gpu_layers': cfg.get('effective_gpu_layers'),
        'configured_strategy': cfg.get('expert_residency_strategy'),
        'configured_moe_cache_bytes': cfg.get('moe_cache_configured_bytes'),
        'configured_native_moe_cache_bytes': cfg.get('native_moe_cache_configured_bytes'),
        'configured_within_admission': cfg.get('gpu_within_admission'),
        'execution_policy': {
            'requested_strategy': pol.get('requested_strategy'),
            'admitted_strategy': pol.get('admitted_strategy'),
            'native_effective_strategy': pol.get('native_effective_strategy'),
            'effective_strategy': pol.get('effective_strategy'),
            'native_execution': pol.get('native_execution'),
            'placement': {
                k: get(pol, 'placement', k)
                for k in (
                    'selection_mode', 'requested_gpu_layers', 'admitted_gpu_layers',
                    'admitted_offloaded_transformer_layers', 'admitted_output_layer_on_gpu',
                    'native_effective_gpu_layers', 'native_gpu_transformer_layers',
                    'native_cpu_transformer_layers', 'native_output_device_type',
                    'native_layer_devices', 'native_placement_verified',
                    'expert_residency_strategy', 'native_expert_residency_strategy',
                    'native_moe_cache_configured_bytes', 'host_resident_routed_layers',
                    'host_resident_routed_layer_count', 'host_resident_routed_expert_bytes',
                    'host_resident_experts_verified', 'observed_gpu_model_bytes',
                    'observed_gpu_context_bytes', 'observed_gpu_compute_bytes',
                    'observed_gpu_total_bytes', 'observed_gpu_host_context_bytes',
                    'observed_gpu_host_compute_bytes', 'admitted_projected_device_bytes',
                    'projected_model_bytes', 'projected_model_bytes_before_host_residency',
                    'projected_context_state_bytes', 'projected_device_context_state_bytes',
                    'projected_host_context_state_bytes', 'projected_compute_bytes',
                    'projected_moe_cache_bytes', 'moe_cache_required_bytes',
                    'moe_cache_cpu_share', 'expert_device_budget_bytes',
                    'safety_headroom_bytes', 'host_expert_cache_bytes',
                    'host_expert_staging_bytes', 'host_cache_workspace_bytes',
                    'host_runtime_allowance_bytes', 'max_prefill_ubatch_tokens',
                    'context_state_placement', 'device_id', 'device_total_bytes',
                    'device_free_bytes', 'device_remaining_after_admission_bytes',
                    'host_available_bytes', 'host_required_bytes',
                    'host_remaining_after_admission_bytes', 'within_admission',
                    'residency_sampled_at_unix_ms', 'notes',
                )
            },
            'provider_async_experts': get(pol, 'placement', 'provider_async_experts'),
            'fallback_policy': pol.get('fallback_policy'),
            'automatic_strategy_switching': pol.get('automatic_strategy_switching'),
            'automatic_strategy_selection_enabled': get(pol, 'performance_policy', 'automatic_strategy_selection_enabled'),
            'automatic_thread_selection_enabled': get(pol, 'performance_policy', 'automatic_thread_selection_enabled'),
            'cpu_bounded_fallback_available': pol.get('cpu_bounded_fallback_available'),
            'model_requirements': pol.get('model_requirements'),
            'provider_capabilities': pol.get('provider_capabilities'),
            'hardware_observations': pol.get('hardware_observations'),
            'candidates': [
                {
                    'kind': c.get('kind'),
                    'state': c.get('state'),
                    'supported': c.get('supported'),
                    'selected': c.get('selected'),
                    'policy_attached': c.get('policy_attached'),
                    'admitted': c.get('admitted'),
                    'native_effective': c.get('native_effective'),
                    'effective': c.get('effective'),
                    'admission_outcome': get(c, 'admission', 'outcome'),
                    'admission_admitted': get(c, 'admission', 'admitted'),
                    'notes': c.get('notes'),
                }
                for c in pol.get('strategy_candidates', [])
            ],
        },
        'configuration': {
            k: cfg.get(k)
            for k in (
                'effective_threads_match_requested', 'effective_threads_batch_match_requested',
                'effective_configuration_verified', 'verification_issues',
                'requested_layer_selection_mode', 'gpu_placement_verified',
                'gpu_strategy_native_verified', 'gpu_residency_verified',
                'host_resident_experts_verified', 'dynamic_expert_stats_present',
                'gpu_admitted_context_state_placement', 'gpu_admitted_total_device_bytes',
                'gpu_admitted_model_bytes', 'gpu_admitted_model_bytes_before_host_residency',
                'gpu_admitted_context_state_bytes', 'gpu_admitted_device_context_state_bytes',
                'gpu_admitted_host_context_state_bytes', 'gpu_admitted_compute_bytes',
                'gpu_admitted_moe_cache_bytes', 'gpu_admitted_moe_cache_required_bytes',
                'gpu_admitted_host_required_bytes', 'gpu_admitted_host_available_bytes',
                'gpu_admitted_host_remaining_bytes', 'gpu_admitted_expert_host_cache_bytes',
                'gpu_admitted_expert_host_staging_bytes',
                'gpu_admitted_host_cache_workspace_bytes',
                'gpu_admitted_expert_device_budget_bytes', 'gpu_admitted_safety_headroom_bytes',
                'observed_gpu_model_bytes', 'observed_gpu_context_bytes',
                'observed_gpu_compute_bytes', 'observed_gpu_total_bytes',
                'observed_gpu_host_context_bytes', 'observed_gpu_host_compute_bytes',
            )
        },
        'provider_safety_open': r.get('provider_safety_open'),
        'provider_safety_after_unload': r.get('provider_safety_after_unload'),
        'cuda_dynamic_expert_residual_state': r.get('cuda_dynamic_expert_residual_state'),
        'hybrid_pipeline_reports': {
            str(k): compact_pipeline(v)
            for k, v in (r.get('hybrid_pipeline_reports') or {}).items()
            if isinstance(v, dict)
        },
        'unload_state_after': unload_report.get('state_after'),
        'unload_model_present_after': unload_report.get('model_present_after'),
        'unload_mappings_after': get(unload_report, 'mapping_after', 'mapping_count'),
        'unload_errors': unload_report.get('errors'),
        'unload_provider_safety_before': unload_report.get('provider_safety_before_unload'),
        'unload_provider_safety_after': unload_report.get('provider_safety_after_unload'),
        'unload_cuda_dynamic_expert_residual_state': unload_report.get('cuda_dynamic_expert_residual_state'),
        'unload_present': bool(unload_report),
        'stderr_facts': r.get('stderr_facts'),
        'generations': gens,
    }


def main():
    summary_path = Path(sys.argv[1])
    out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else summary_path.with_name('analysis.json')
    raw = json.loads(summary_path.read_text())
    runs = [summarize_run(r) for r in raw]
    by_strategy = {}
    for run in runs:
        by_strategy.setdefault(run['strategy'], []).append(run)

    strategies = {}
    all_ok = True
    for strategy, items in sorted(by_strategy.items()):
        def generation_ok(g):
            return (not g.get('error')) or bool(g.get('expected_configuration_rejection'))

        ok = all(
            item['exit_code'] == 0 and item['breach'] is None
            and item['admission_outcome'] == 'admitted'
            and all(generation_ok(g) for g in item['generations'])
            for item in items
        )
        all_ok = all_ok and ok
        all_gens = [g for item in items for g in item['generations']]
        gens = [g for g in all_gens if not g.get('error') and g.get('greedy', True)]
        non_greedy = [g for g in all_gens if not g.get('greedy', True)]
        first_item = items[0]
        strategies[strategy] = {
            'trials': len(items),
            'all_runs_ok': ok,
            'elapsed_s': [i['elapsed_s'] for i in items],
            'elapsed_s_median': med([i['elapsed_s'] for i in items]),
            'gpu_max_used_bytes': [i['gpu_max_used_bytes'] for i in items],
            'gpu_max_used_bytes_median': med([i['gpu_max_used_bytes'] for i in items]),
            'gpu_min_free_bytes': [i['gpu_min_free_bytes'] for i in items],
            'min_host_available_bytes': [i['min_host_available_bytes'] for i in items],
            'peak_anon_footprint_bytes_median': med([i['peak_anon_footprint_bytes'] for i in items]),
            'peak_rss_file_bytes_median': med([i['peak_rss_file_bytes'] for i in items]),
            'peak_vm_rss_bytes_median': med([i['peak_vm_rss_bytes'] for i in items]),
            'requested_layers_config': first_item['configured_requested_gpu_layers'],
            'admission_requested_gpu_layers': [i['requested_gpu_layers'] for i in items],
            'offloaded_layers': [i['offloaded_layers'] for i in items],
            'offloaded_transformer_layers': [i['offloaded_transformer_layers'] for i in items],
            'native_effective_gpu_layers': [i['native_effective_gpu_layers'] for i in items],
            'native_gpu_transformer_layers': [i['native_gpu_transformer_layers'] for i in items],
            'native_cpu_transformer_layers': [i['native_cpu_transformer_layers'] for i in items],
            'output_device_type': [i['output_device_type'] for i in items],
            'expert_residency_strategy_admission': [i['expert_residency_strategy'] for i in items],
            'expert_residency_strategy_config': [i['configured_strategy'] for i in items],
            'host_resident_routed_expert_bytes': [i['host_resident_routed_expert_bytes'] for i in items],
            'host_resident_routed_layer_count': [i['host_resident_routed_layer_count'] for i in items],
            'routed_layer_count': [i['routed_layer_count'] for i in items],
            'projected_total_device_bytes': [i['projected_total_device_bytes'] for i in items],
            'host_required_bytes': [i['host_required_bytes'] for i in items],
            'projected_moe_cache_bytes_admission': [i['projected_moe_cache_bytes'] for i in items],
            'moe_cache_required_bytes_admission': [i['moe_cache_required_bytes'] for i in items],
            'configured_moe_cache_bytes': [i['configured_moe_cache_bytes'] for i in items],
            'native_moe_cache_configured_bytes': [i['native_moe_cache_configured_bytes'] for i in items],
            'residency_within_admission': [i['residency_within_admission'] for i in items],
            'execution_policy': first_item['execution_policy'],
            'hybrid_pipeline_reports': first_item.get('hybrid_pipeline_reports'),
            'configuration': first_item.get('configuration'),
            'requested_strategy': first_item['execution_policy'].get('requested_strategy'),
            'admitted_strategy': first_item['execution_policy'].get('admitted_strategy'),
            'native_effective_strategy': first_item['execution_policy'].get('native_effective_strategy'),
            'effective_strategy': first_item['execution_policy'].get('effective_strategy'),
            'provider_safety_healthy_open': all(
                (i.get('provider_safety_open') or {}).get('context_health') == 'healthy'
                and (i.get('provider_safety_open') or {}).get('context_can_decode') is True
                and (i.get('provider_safety_open') or {}).get('context_can_destroy_cleanly') is True
                and (i.get('provider_safety_open') or {}).get('model_can_open_context') is True
                and not (i.get('provider_safety_open') or {}).get('process_restart_required')
                for i in items
            ),
            'provider_safety_after_unload_clean': all(
                (i.get('provider_safety_after_unload') or {}).get('context_health') is None
                and (i.get('provider_safety_after_unload') or {}).get('model_health') is None
                and not (i.get('provider_safety_after_unload') or {}).get('process_restart_required')
                for i in items
            ),
            'unload_clean': all(
                i['unload_state_after'] == 'terminated'
                and i['unload_model_present_after'] is False
                and i['unload_mappings_after'] == 0
                and not i['unload_errors']
                and (i.get('unload_cuda_dynamic_expert_residual_state') is None or
                     (i['unload_cuda_dynamic_expert_residual_state'].get('active_windows') == 0
                      and i['unload_cuda_dynamic_expert_residual_state'].get('device_bytes_outstanding') == 0
                      and i['unload_cuda_dynamic_expert_residual_state'].get('host_staging_bytes_outstanding') == 0
                      and i['unload_cuda_dynamic_expert_residual_state'].get('provider_async_staging_bytes_outstanding') == 0
                      and i['unload_cuda_dynamic_expert_residual_state'].get('provider_async_pending_jobs') == 0))
                for i in items
            ),
            'admission_outcomes': [i['admission_outcome'] for i in items],
            'admission_rejections': [i['admission_rejection'] for i in items if i['admission_rejection']],
            'stderr_facts': [i['stderr_facts'] for i in items],
            'generations': gens,
            'generation_tokens_per_second_median': med([g['generation_tokens_per_second'] for g in gens]),
            'generation_tokens_per_second_range': [
                min([g['generation_tokens_per_second'] for g in gens if g['generation_tokens_per_second'] is not None], default=None),
                max([g['generation_tokens_per_second'] for g in gens if g['generation_tokens_per_second'] is not None], default=None),
            ],
            'decode_tokens_per_second_median': med([g['decode_tokens_per_second'] for g in gens]),
            'total_generation_ns_median': med([g['total_generation_ns'] for g in gens]),
            'time_to_first_token_ns_median': med([g['time_to_first_token_ns'] for g in gens]),
            'prompt_processing_ns_median': med([g['prompt_processing_ns'] for g in gens]),
            'decode_ns_median': med([g['decode_ns'] for g in gens]),
            'storage_read_bytes_total_per_trial': [
                sum(g['storage_read_bytes'] or 0 for g in item['generations'] if not g.get('error'))
                for item in items
            ],
            'anonymous_bytes_median': med([g['anonymous_bytes'] for g in gens]),
            'rss_after_bytes_median': med([g['rss_after_bytes'] for g in gens]),
            'all_generations_stop_max_tokens': all(g['stop_reason'] == 'max_tokens' for g in gens),
            'non_greedy_outcomes': [
                {
                    'id': g.get('id'),
                    'greedy': g.get('greedy'),
                    'error': g.get('error'),
                    'expected_configuration_rejection': g.get('expected_configuration_rejection'),
                    'sampled_generation_succeeded': not g.get('error'),
                    'token_ids': g.get('token_ids'),
                    'text': g.get('text'),
                    'error_kind': g.get('error_kind'),
                    'error_message': g.get('error_message'),
                }
                for g in non_greedy
            ],
            'configuration_rejection_consistent': all(
                (bool(g.get('expected_configuration_rejection')) if 'cpu' in strategy else not g.get('error'))
                for g in non_greedy
            ),
        }

    # Greedy output equality across admitted strategies for matching request IDs.
    greedy_ids = [gid for gid in sorted({
        g['id'] for item in runs for g in item['generations']
        if not g.get('error') and g.get('greedy', True)
    })]
    reference = {}
    output_comparison = {}
    for gid in greedy_ids:
        variants = {}
        for strategy, items in sorted(by_strategy.items()):
            if not items or not strategy_items_admitted(items):
                continue
            pairs = []
            for item in items:
                for g in item['generations']:
                    if g.get('id') == gid and not g.get('error'):
                        pairs.append((g.get('token_ids'), g.get('text')))
            variants[strategy] = pairs
        if variants:
            base = next(iter(variants.values()))
            output_comparison[str(gid)] = {
                'strategies': {k: v for k, v in variants.items()},
                'all_equal': all(v == base for v in variants.values()),
                'reference_token_ids': base[0][0] if base else None,
                'reference_text': base[0][1] if base else None,
            }
    result = {
        'all_runs_ok': all_ok,
        'strategies': strategies,
        'greedy_output_comparison_by_request': output_comparison,
    }
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print('all_runs_ok', all_ok)
    for s, d in strategies.items():
        print(
            f"{s:<44} trials={d['trials']} ok={d['all_runs_ok']} elapsed_med={d['elapsed_s_median']}s "
            f"gpu_peak_med={round((d['gpu_max_used_bytes_median'] or 0)/2**20,1)}MiB "
            f"layers={d['native_effective_gpu_layers']} routed={d['host_resident_routed_expert_bytes']} "
            f"gen_tps_med={round(d['generation_tokens_per_second_median'] or 0,3)} "
            f"storage_GB={[round(x/2**30,2) for x in d['storage_read_bytes_total_per_trial']]} "
            f"unload_clean={d['unload_clean']}"
        )
    for gid, c in output_comparison.items():
        print('request', gid, 'all_equal', c['all_equal'], 'tokens', c['reference_token_ids'], 'text', repr(c['reference_text']))
    print('written', out_path)


def strategy_items_admitted(items):
    return all(i['admission_outcome'] == 'admitted' for i in items)


if __name__ == '__main__':
    main()
