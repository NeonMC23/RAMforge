# R8 Transfer, Lifecycle and R7 Integration

## Transfer lifecycle

`ramforge residency transfer`:

1. allocates source host buffer (pinned or pageable);
2. allocates host destination;
3. allocates device buffer;
4. writes a deterministic pattern;
5. opens a capability-checked ledger transition;
6. submits H2D and/or D2H, waits each time;
7. reads back the host destination and verifies byte equality;
8. completes the transition only on verification;
9. marks failed and exits non-zero on loop/read/verification failure;
10. persists a measured record if requested.

Buffers stay alive until the command ends. No host buffer is reused or mutated
while a transfer is in flight. A successful submission alone is never treated as
completion.

## Measured transfer

RTX 3050 Laptop, 64 MiB, 3 iterations, both directions:

| Host memory | Effective bandwidth | Verified |
|---|---:|---|
| pinned | 12.77 GB/s | yes |
| pageable | 9.85 GB/s | yes |

Historical result reproduced under explicit waits. Small 1 MiB transfers have
much lower effective bandwidth; size is reported so results are not conflated.

## Transition ledger

`TransitionRecord` now records the capability operation. `begin` requires:

- `Supported` capability;
- resident state;
- not active;
- not pinned;
- destination allowed;
- no duplicate in-flight transition.

`complete`, `fail` and `cancel` require an in-flight transition. `complete`
does not itself prove native placement; the caller must verify it. The CLI
verification is the proof for transfer.

## Persistence

`runtime.residency_runs` stores measured transfers.
`runtime.residency_plans` stores bounded planner records with:

- model/hardware identity;
- full plan (objective, feasibility, decisions, explanations, limitations);
- timestamp;
- explicit note that a plan is not execution.

Historical plans do not imply current residency. No resource is restored from
history.

## R7 integration

- R7 admission remains authoritative for request reservations.
- R8 resources mark active KV as active; it cannot be evicted.
- `UnifiedPlanner` now refuses to select a batch when the residency projection
  is infeasible.
- R7 tests remain passing.
- R8 does not reinterpret R7 reservations; it consumes the same KV/model
  working-set values.

Remaining integration gap: there is no shared native reservation ledger tying a
specific R7 request to a specific native allocation. R7 reservations remain
analytical and R8 projections are analytical.

## MoE

`residency moe` reports metadata-derived expert counts and advisory hit-rate
fields. DeepSeek-Coder-V2-Lite exposes 64 experts and 6 used per token. The
pinned substrate has no expert load/unload API, so advice remains
non-executable with `blocked`/`executable=false`. No synthetic routing result is
presented as real expert transfer.
