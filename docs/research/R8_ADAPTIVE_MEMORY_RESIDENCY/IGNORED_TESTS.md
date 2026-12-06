# R8 Ignored-Test Classification

Final workspace suite: 56 ignored tests.

## R8-relevant ignored tests

| Test group | Category | Status |
|---|---|---|
| `staging_lifecycle` (11 tests) | CUDA hardware-gated | not run in R8 correction; R9 staging scope |
| `inference_service_real` CUDA tests | CUDA hardware-gated | not run in R8 correction |
| `expert_routing_real` | MoE model/native-gated | not run; DeepSeek model is ~10 GiB and available RAM headroom was insufficient for safe load |
| `cgroup_enforcement` | environment-gated | not run |
| `resource_profile_bench` | expensive measurement | not run |
| `speculative_real` | model-gated | not R8 |

## R8 deterministic coverage added

- host capacity infeasibility;
- unknown-capacity infeasibility;
- min-memory vs min-latency objective distinction;
- max-feasibility eviction to fit capacity;
- active/pinned/unsupported transition protection;
- non-resident transition rejection;
- capability-aware dynamic-movement rejection;
- plan round-trip and validation;
- legacy store defaulting and corruption quarantine;
- UnifiedPlanner infeasible-residency batch block.

## Why hardware tests were not run

The R8 correction used the CPU native build for unit/integration tests and the
CUDA build for real transfer measurements. The ignored `staging_lifecycle` suite
belongs to R9 staging behavior and was not re-run in this R8-only campaign.
`expert_routing_real` requires loading DeepSeek-Coder-V2-Lite (~10 GiB), which
was not safe within available RAM headroom while other campaign tools were
running.

No `#[ignore]` marker was added to hide a failure.
