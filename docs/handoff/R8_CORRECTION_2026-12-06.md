# R8 Correction and Stabilization Handoff

Date: 2026-12-06
Repository: RAMforge
Campaign: first R8 correction/stabilization pass
Starting HEAD: `327828c`
Correction commits: `9529d6d`, `38f895f`
Documentation commit: this commit

## Status

R8 was audited adversarially, corrected and validated for its supported scope.
The campaign found and fixed defects in budget enforcement, plan feasibility,
objective semantics, transition safety, transfer verification, persistence and
R7 integration.

R8 remains explicitly limited:

- no dynamic weight/layer/KV/expert movement;
- no native eviction/reclaim proof;
- no native allocation reconciliation;
- no multi-GPU residency validation;
- no end-to-end residency-policy performance comparison;
- no expert movement.

## Defects corrected

1. `residency plan` ignored supplied host/VRAM budgets.
2. Plans had no feasibility result and could report over-budget success.
3. Objectives were effectively identical despite distinct names.
4. Eviction pressure filtering ignored objective thresholds.
5. Eviction could continue after fitting capacity.
6. Analytical estimates were labelled `Measured`.
7. Transition ledger accepted unsupported dynamic operations.
8. Non-resident resources could begin transitions.
9. Transfer verification failure returned success.
10. Transfer loop/read failures could leave unmarked transitions.
11. `--gpu-layers` was ignored by the planner.
12. Plans were not persisted.
13. UnifiedPlanner admitted batches despite infeasible residency.

Detailed register:
`docs/research/R8_ADAPTIVE_MEMORY_RESIDENCY/AUDIT_AND_CORRECTIONS.md`.

## Corrected planner semantics

| Objective | Prefetch | Eviction threshold |
|---|---|---|
| MinLatency | priority≥160, access≥2 | 8500 bps |
| MaxThroughput | priority≥100, access≥2 | 8500 bps |
| Balanced | priority≥128, access≥2 | 8500 bps |
| MinMemoryPressure | never | 5000 bps |
| MinTransfer | never | 9000 bps |
| MaxFeasibility | never | over capacity / 0 |

Heuristics, not proven optimizers. Every plan reports feasibility and reasons.

## Dual budget evidence

- 8 GiB host / 2 GiB VRAM, 10 layers → feasible, 10 layer prefetch decisions.
- min-memory → no prefetch.
- 1 GiB host / 512 MiB VRAM, max-feasibility → infeasible:
  projected host 1,074,956,800 B exceeds 1,073,741,824 B; CLI exits non-zero.

## Eviction safety

Only resident, inactive, unpinned, reconstructable, mutable scratch/staging/
I/O/prefix resources are candidates. Active KV, weights, layers, experts,
in-flight or non-resident resources are protected. Eviction is a recommendation;
no native reclaim is claimed.

## Transition ledger

`begin` now requires:

- supported capability operation;
- resident state;
- not active;
- not pinned;
- destination allowed;
- no duplicate in-flight transition.

`complete/fail/cancel` require an in-flight transition. The CLI transfer
verifies bytes before completing.

## Transfer correctness

RTX 3050, 64 MiB × 3 measured, 3 warmup, both directions:

| Host memory | Bandwidth | Verified |
|---|---:|---|
| pinned | 12.73 GB/s | yes |
| pageable | 8.94 GB/s | yes |

The GPU starts at P8/210 MHz; without warmup the first transfers measured
1.6–3.8 GB/s. Three warmup transfers stabilize clocks. Explicit waits and byte
equality are required. Buffers remain alive through completion.

## Persistence

- `runtime.residency_runs` stores measured transfers.
- `runtime.residency_plans` stores bounded plan records with model/hardware
  identity and provenance.
- History is not current residency state.
- Legacy stores load with empty residency plan collection.
- Corrupt store quarantine remains covered.

## R7 integration

- Active KV is marked active and cannot be evicted.
- UnifiedPlanner returns no batch when residency projection is infeasible.
- R7 lifecycle/reservation/quality tests remain passing.
- No duplicate reservation ledger is introduced; R7 reservations remain
  authoritative for request admission.

## MoE

DeepSeek-Coder-V2-Lite metadata: 64 experts, 6 used/token. `residency moe`
reports advisory evidence and `executable=false`; native expert movement is
unsupported. No synthetic routing result is presented as real transfer.

## Test results

```text
cargo test --workspace
952 passed; 0 failed; 56 ignored
```

Real transfer measurements were executed on the available RTX 3050. R8-relevant
ignored tests and remaining classifications are in
`IGNORED_TESTS.md`.

## Gate assessment

| Gate | Status |
|---|---|
| A — Resource model | Passed for known resources; shared/native reconciliation limited |
| B — Dual budget | Passed in planner/CLI; staging peak and native reconciliation limited |
| C — Residency lifecycle | Passed for capability-checked ledger and transfer path |
| D — Eviction safety | Passed as advisory eligibility; native reclaim unproven |
| E — Transfer correctness | Passed for pinned/pageable verified transfers |
| F — Planner correctness | Passed for explicit heuristic objectives and feasibility |
| G — R7 integration | Passed for tested scheduler/admission paths |
| H — Public contract | Passed with explicit advisory/executable distinctions |

## Remaining limitations

- No dynamic movement.
- No native eviction/reclaim proof.
- No native allocation reconciliation.
- No end-to-end policy performance proof.
- No multi-GPU validation.
- No expert execution.
- Staging/pinned peak during transitions is not a separate reservation tier.

## Roadmap

Canonical roadmap created at `docs/roadmap/DEVELOPMENT_ROADMAP.md`.

It preserves the required distinct R7 phases:

- R7 — Core Stabilization (`validated`);
- R7.x — Scheduler Hardening (`planned`);
- R7.next — Advanced Dynamic Scheduler (`planned`).

R8 objectives are recorded with stable IDs, statuses, priorities, dependencies,
acceptance criteria, blockers and links. R9 findings are recorded as deferred
for their own correction campaign. R10 remains deferred/out of scope.

## Repository state

- RAMforge starting HEAD: `327828c`
- Correction commits: `9529d6d`, `38f895f`
- Documentation commit: this commit
- Native pin/protected files unchanged.
- forgeCORE unchanged.
- Push only to the existing RAMforge branch.
