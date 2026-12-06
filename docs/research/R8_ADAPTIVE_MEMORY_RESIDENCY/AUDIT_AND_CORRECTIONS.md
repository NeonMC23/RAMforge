# R8 Source Audit and Corrections

This is the adversarial audit record for the first R8 implementation.

## Defect register

| # | Severity | Subsystem | Defect | Correction | Evidence |
|---:|---|---|---|---|---|
| 1 | P0/high | planner budgets | `residency plan` accepted `--ram/--vram` but built tiers from hardware total capacity, so plans ignored the user budgets. | Tiers now use the selected host/VRAM budgets as free capacity; actual pressure remains separate. | Infeasible 1 GiB host plan rejected with an explicit over-capacity reason. |
| 2 | P0/high | planner feasibility | Plans had no feasibility result; over-capacity projections were reported as successful. | Added `feasible` and `infeasible_reasons`; unknown-tier capacity with used resources is also infeasible. | Planner unit tests; CLI exits non-zero for infeasible plans. |
| 3 | P0/high | capabilities/ledger | The transition ledger did not check capability support. A dynamic KV/weight transition could be started through the generic API. | `begin` now requires an operation and capability matrix; only `supported` operations are accepted. | Unsupported dynamic KV transition test. |
| 4 | P0/high | transition lifecycle | A non-resident/failed resource could start a transition. | `begin` requires `Resident` state, not active or pinned. | Non-resident transition test. |
| 5 | P0/high | transfer verification | A failed byte-equality verification still returned CLI success. | Verification failure now marks the transition failed and exits non-zero. | Code path; transfer verification. |
| 6 | P0/high | R7 integration | `UnifiedPlanner` could select a batch even when the residency projection was infeasible. | Infeasible residency now returns no batch with an explicit explanation. | `infeasible_residency_blocks_batch`. |
| 7 | Medium | planner objectives | Min-memory/min-transfer/feasibility used the same prefetch rule as latency/throughput. Objectives were effectively labels. | Prefetch is gated by objective; min-memory/min-transfer do not prefetch; pressure thresholds differ. | Objective tests. |
| 8 | Medium | eviction | Eviction candidate selection had a hard-coded 8500-bps pressure filter despite objective-specific thresholds. | Removed duplicate filter; eviction uses objective threshold or over-capacity detection. | Max-feasibility eviction test. |
| 9 | Medium | eviction | Eviction could keep evicting after projection fit capacity. | Stop when projection reaches capacity/headroom according to objective. | Code review; feasibility tests. |
| 10 | Medium | confidence | Analytical transfer/reload estimates were labelled `Measured` when an estimate existed. | Confidence is `Analytical` unless a real native observation exists. | Code review. |
| 11 | Medium | CLI | `--gpu-layers` was ignored by `residency plan`. | Layer resources receive offload priority/access from `--gpu-layers`. | Plan output shows selected layer prefetch decisions. |
| 12 | Medium | persistence | Plans were not persisted. | Added bounded `runtime.residency_plans` with model/hardware identity and plan provenance. | Plan round-trip test; CLI history shows plan count. |
| 13 | Medium | transfer failures | Early submission/allocation failures could leave the ledger transition without a failed record. | Transfer loop extracted into a helper; loop/read errors mark the transition failed. | Code path. |
| 14 | Low | plan schema | `ResidencyPlan` had no validation. | Added schema/feasibility validation. | Plan round-trip test. |
| 15 | Low | docs/CLI | Objective semantics and plan-vs-execution distinction were unclear. | Documentation and CLI output now state feasibility, heuristic status and non-execution. | R8 dossier. |
| 16 | Low | eviction/reclaim | No evidence that a recommended eviction actually released memory. | Documented as a remaining limitation; no reclaim claim. | Roadmap R8-005/008. |
| 17 | Low | native reconciliation | Planner sizes are metadata-analytical, not reconciled with native allocations. | Added matching KV-allocation comparison in `residency plan`; full host/device reconciliation remains R8-008. | Qwen2.5-1.5B context 512 F16: 0 bps KV error. |
| 18 | Medium | transfer benchmark | No warmup. The GPU starts in P8/210 MHz; first transfers measured 1.6–3.8 GB/s instead of steady-state 12.7 GB/s. | Added 3 warmup iterations by default and recorded `warmup_iterations`. | Pinned 12.73 GB/s, pageable 8.94 GB/s after warmup. |

## Confirmed correct behavior

- Active KV is never eviction-eligible.
- Weights, layers and experts are not presented as dynamically movable.
- Pinned resources are protected.
- In-flight transitions are unique per resource.
- Transfer buffers remain alive through explicit waits and verification.
- Pinned/pageable H2D/D2H transfers verify byte equality.
- MoE movement remains non-executable at the pin.
- Transfer results are not used as inference-performance evidence.

## Residual limitations

- Eviction plans are advisory and do not prove native reclaim.
- Staging/pinned overhead is not fully included in every planner projection.
- No native allocation reconciliation.
- No multi-GPU residency validation.
- No end-to-end residency policy comparison.
- No expert movement.
- No dynamic weight/KV movement.
