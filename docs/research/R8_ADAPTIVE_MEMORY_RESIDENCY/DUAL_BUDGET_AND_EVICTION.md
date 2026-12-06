# R8 Dual Budget, Planner and Eviction

## Dual budget after correction

`residency plan` uses:

- `--ram` or observed available host RAM as the host free budget;
- `--vram` or observed GPU free VRAM as the device free budget;
- or an explicit headroom/budget set by the caller.

The planner no longer substitutes hardware total capacity for the selected
budget. Actual hardware pressure is reported separately from the budget.

Both tiers are projected:

```
projected_host = sum(resident resources on host) - evictions + host prefetch removals
projected_vram = sum(resident resources on VRAM) + prefetch additions
```

Feasibility fails when either projection exceeds capacity, or when capacity is
unknown but resources are assumed resident there.

Arithmetic uses checked/saturating operations. Exact boundaries are tested.

## Objective semantics

| Objective | Prefetch | Eviction threshold | Notes |
|---|---|---|---|
| MinLatency | high-priority layers, access ≥2, priority ≥160 | 8500 bps | heuristic |
| MaxThroughput | layers, access ≥2, priority ≥100 | 8500 bps | heuristic |
| Balanced | layers, access ≥2, priority ≥128 | 8500 bps | heuristic |
| MinMemoryPressure | never | 5000 bps | no prefetch |
| MinTransfer | never | 9000 bps | no prefetch |
| MaxFeasibility | never | 0 bps / over capacity | fits the budget |

These are heuristics, not proven optimizers. A plan records its objective,
feasibility, decisions, reasons and limitations.

## Eviction eligibility

Only resources satisfying all of the following are candidates:

- current tier host RAM;
- state resident;
- not active (`active_requests == 0`);
- not pinned;
- reconstructable;
- not immutable;
- kind scratch, staging, I/O buffer or prefix state.

Weights, layers, KV, experts and in-flight/non-resident resources are not
eviction candidates. Eviction is a recommendation; no memory is claimed
reclaimed until a native release is observed.

## Measured planner checks

- Qwen2.5-1.5B, 8 GiB host / 2 GiB VRAM, 10 GPU layers, balanced:
  feasible, 10 layer prefetch decisions.
- Same budgets, min-memory: feasible, no prefetch.
- 1 GiB host / 512 MiB VRAM, max-feasibility: infeasible; projected host
  1,074,956,800 B exceeds 1,073,741,824 B; CLI exits non-zero.

## Remaining budget gaps

- Staging and pinned buffer peaks are represented only when supplied as
  resources.
- Native allocation is not reconciled.
- GPU and host projections are simultaneous in the planner, but transfer
  staging peak during a transition is not a separate tier reservation.
