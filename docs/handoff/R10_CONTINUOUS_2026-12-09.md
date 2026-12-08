# R10.4 — Continuous Adaptive Execution & Closed-Loop Orchestration

Date: 2026-12-09
Campaign baseline: RAMforge `0e5c5cc`
Native pin: `7fe450e19305b828c199d602c23a8337aaa1f03b`
Native diff hash: `d8708f96fda9b0c77f8af5f8e53008481bc5de012ecdba9822a7e06ec5c71d7d`

## 1. Executive summary

R10.4 implements a genuine iteration-level continuous inference loop on the
legacy/forgeCORE context:

- a running set is rebuilt at every decode boundary;
- new requests are admitted while other sequences are already decoding;
- completed and cancelled sequences are removed individually through native KV
  sequence operations;
- each request keeps its own sampler, seeded RNG, stop tokens, output and
  terminal status;
- admission is bounded by sequence slots, token budgets, `DualAdmission` and a
  real `ReservationLedger`;
- the session is gated by a real GEP plan and executed through the controller
  audit boundary;
- the prefill budget adapts from measured per-decode-token cost and backlog,
  with hard bounds and recorded rationale;
- observations, reconciliation and a bounded soak close the loop.

The central acceptance scenario is real: request 1 was decoding, request 2
arrived at iteration 2, was admitted at that boundary, both continued, request 2
completed at iteration 9, request 1 continued and completed at iteration 15.
Outputs matched the corresponding greedy standalone/batched outputs.

Verdict: **complete with limitations**. The continuous runtime is real and
validated for the legacy CPU/forgeCORE context. Arbitrary in-flight native
interruption, GPU/ForgeCore continuous validation, physical page reclamation and
multi-axis adaptive optimization remain outside this campaign.

## 2. Initial repository and native baseline

| Repository | Initial HEAD | State |
| --- | --- | --- |
| root `forge` | `1ff9cdac069e4f77f102cda996f8867256e66dc5` | dirty (pre-existing/nested work preserved) |
| `forgeCORE` | `a58f8d73481cde3aff0ea6e000ee1df695db17f5` | clean |
| `RAMforge` | `0e5c5cc372263201bd9ca4b5da3815f96aac765c` | clean |

Native pin and diff hash were re-verified before and after the campaign and are
unchanged. No native file was modified, staged, committed or reformatted.

## 3. Source and architecture audit

Execution entry points inspected:

- `InferenceService::batched_generate` — fixed active set, runs a whole batch to
  completion; not continuous.
- `InferenceService::sequence_generation_probe` — per-sequence stepping over a
  fixed sequence set; the closest existing primitive.
- `ForgeCoreSession::decode_multi_sequence` / `decode_sequence_tokens` — native
  batch decode with per-sequence logits.
- `ForgeCoreSession::remove_kv_range` — safe Rust adapter over ForgeCore
  `Memory::remove_range`, the sequence KV removal primitive.
- `Scheduler` — request lifecycle, policy ordering, aging, dual admission and
  reservation accounting.
- `ExecutionController` — authorization, reservation, observation,
  reconciliation, evaluation, release.
- `ShadowPlanner` / `UnifiedPlanner` — global feasibility, conflicts,
  capability checks, deterministic selection.
- `ReservationLedger` and `DualAdmission` — logical host/VRAM/sequence budgets.

Ownership and safe boundaries:

- Request and sequence state are RAMforge-owned.
- The native context/KV object is owned by the `ForgeCoreSession`.
- A sequence may be decoded or removed only between `decode` calls (no active
  native graph).
- KV sequence removal is logical native cell removal; physical page reclamation
  is not observable at this boundary.
- New sequences can join a batch because `llama_batch` supports multiple
  sequence ids and per-token positions.

Architecture map:

```text
GEP feasibility gate
        ↓
Controller session audit
        ↓
Continuous session (request lifecycle, scheduler, admission, ledger)
        ↓
Native step: prefill chunks + one decode token per active sequence
        ↓
forgeCORE Batch -> Context::decode -> logits
        ↓
Per-request sampling/stop
        ↓
Completion/cancellation -> remove_kv_range + slot return + ledger release
        ↓
Observation -> reconciliation -> adaptation -> report
```

## 4. Research and source dossier

Primary sources inspected at the pin:

- `native/src/include/llama.h` and `src/llama-context.cpp`: batch, sequence,
  position, KV cache and decode semantics.
- `forgeCORE/crates/forge-core/src/batch.rs`: `BatchBuilder::push_on_sequences`
  and per-token `want_logits`.
- `forgeCORE/crates/forge-core/src/context.rs`: `Context::decode`, `logits`,
  `n_batch`, `n_seq_max`, `memory`.
- `forgeCORE/crates/forge-core/src/memory.rs`: `remove_range`, `copy_seq`,
  `keep_seq`, sequence-id bounds and native refusal behavior.
- RAMforge `scheduler.rs`, `inference_service.rs`, `forgecore.rs`,
  `runtime_intel::continuous`.

Adopted ideas:

- Iteration-level running set (Orca/vLLM-style continuous batching).
- Mixed prefill/decode in one native batch.
- Per-sequence KV removal at boundaries.
- Fair-share prefill budget across prefilling requests.
- Bounded admission and explicit deferral.

Rejected ideas:

- Mid-graph batch mutation: not supported/safe.
- Claiming physical reclamation from `remove_range`.
- Preemption/interruption without a forgeCORE abort contract.
- Synthetic consumers as proof of model overlap.
- New native callbacks or modifying the native pin.

No third-party implementation code was copied. llama.cpp is MIT; RAMforge and
forgeCORE are MIT-licensed in this repository.

## 5. Continuous batching architecture

New native primitive:
`ForgeCoreSession::decode_continuous_steps(&[ForgeCoreContinuousStep])` builds
one `llama_batch` from independent sequence contributions:

- a prefilling request contributes its next prompt chunk;
- a decoding request contributes its last sampled token;
- `want_logits` is set only for the last token of a step that needs a sample;
- logits are returned aligned with steps.

New runtime module: `runtime_intel/continuous.rs`:

- `ContinuousRequest`, lifecycle states, bounded `ContinuousConfig`.
- `ContinuousEngine` trait (native step, sequence release, EOS, context length).
- `run_continuous_session` loop.
- `ContinuousIteration`, `AdaptationRecord`, `ContinuousSessionReport`.

The loop at each iteration:

1. Move due arrivals into the scheduler queue.
2. Sync scheduler terminal states into outcomes.
3. Cancel active requests whose boundary was reached.
4. Admit into free sequence slots with `form_continuous_admission`.
5. Build one mixed batch: decode tokens plus fair-shared prefill chunks.
6. Decode once through forgeCORE.
7. Sample independently per request with its own sampler/RNG.
8. Remove terminal sequences, release reservations and return slots.
9. Record the iteration and adapt the prefill budget if evidence warrants.

### Central acceptance scenario (real run)

Config: SmolLM2-135M, 512 MiB host budget, `max_active=2`, GEP-feasible,
release build. Request 2 was scheduled to arrive at iteration 2.

```text
request 1  seq=0  admitted_iter=0  first_iter=0   completed_iter=15
           state=completed  stop=length  tokens=16
           text=" Paris. Paris is a city that is known for its historical landmarks, art museums"

request 2  seq=1  admitted_iter=2  first_iter=2   completed_iter=9
           state=completed  stop=length  tokens=8
           text=" red, blue, and green.\n"

iteration 0  admitted=[1]  decoding=1
iteration 2  admitted=[2]  decoding=2   <- arrival joined while request 1 decoded
iteration 9  completed=[2] decoding=1   <- request 1 continued after sibling removal
iteration 15 completed=[1]
reconciliation=reconciled, ledger_active_bytes=0, sequences_remaining=0
```

The token sequences matched the corresponding greedy batched/standalone
outputs. This is the required "one request already decoding, another arrives,
both continue, one completes independently, the other continues" proof.

## 6. Request and sequence lifecycle

Request states:

```text
pending -> queued -> admitted -> prefilling -> decoding -> completed
                                            -> cancelled
                                            -> failed
                                            -> expired
                                            -> rejected
                                            -> recovery-required
```

Terminal states are immutable. Duplicate completion cannot overwrite a committed
terminal result. Every outcome carries request id, optional sequence id,
admission iteration/time, first-token iteration/time, completion
iteration/time, queue wait, generated tokens, text, stop reason and error.

Sequence ownership is exclusive: one active request owns one sequence slot; a
slot is returned only after successful native KV removal. A failed removal keeps
the slot out of the free list and marks the request recovery-required.

## 7. Scheduler and fairness model

The existing R7 scheduler remains the admission/ordering authority:

- FIFO, priority, fair-share, shortest-first, deadline, throughput, latency and
  balanced policies are preserved;
- priority aging is preserved;
- `form_continuous_admission` limits admissions to free slots and a token
  budget;
- `complete_request`, `cancel_active` and `fail_active` provide per-request
  terminal transitions without touching siblings.

Fairness correction: the prefill budget is now divided across all prefilling
requests (ceiling share per remaining request). Before this, the first request
in map order could consume the whole budget and starve later arrivals. A unit
test proves a short prompt reaches its first token before a long prompt that
started in the same iteration.

Known limitation: no weighted cost-based share or starvation proof yet. The
implementation is priority/aging plus fair prefill sharing.

## 8. Resource admission and reservation semantics

- `DualAdmission` enforces host/VRAM/sequence limits with explicit headroom.
- Each admitted request acquires one host reservation and, when relevant, one
  device reservation in a real `ReservationLedger`.
- Reservations are released exactly once on completion, cancellation, failure,
  rejection, or session teardown.
- The ledger records logical admission accounting, not native allocation.
- Shared model weights are not double-counted per request; per-request estimates
  cover sequence-owned KV/context budgets.
- Unknown values are not silently coerced to zero; zero-byte reservations are
  not created.
- Admission contention defers the second request until the first reservation is
  released; the hard budget is never exceeded.

The report exposes `ledger_active_bytes`, peak host/VRAM logical reservations,
admission/deferral outcomes and reconciliation checks.

## 9. Controller and GEP integration

GEP:

- The CLI builds a real `WorkloadDescriptor`/`PlanningSnapshot` and runs the
  existing `ShadowPlanner`.
- The selected feasible candidate becomes a `ContinuousGepGate` (plan id,
  workload id, candidate id, abstention/explanation).
- The continuous session refuses to start without a feasible gate.
- This is a session-level global feasibility gate. The GEP is not re-arbitrated
  on every decode iteration; per-iteration admission is delegated to the
  scheduler/admission planner.

Controller:

- `InferenceService::continuous_generate` calls
  `ExecutionController::execute_continuous`.
- The session records controller states
  `received → validated → authorized → reserved → prepared → executing →
  observed → reconciled → evaluated → completed/failed`.
- The controller merges the session reservation ledger into its audit ledger.
- Autonomy policy and explicit confirmation are required; class C/D operations
  are not auto-authorized.

## 10. Runtime observation and predictive feedback

Every session records:

- per-iteration active/prefilling/decoding counts, admissions, completions,
  cancellations, failures, batch sequences/tokens, prefill/decode tokens, wall
  time, logical host/VRAM reservations and the effective prefill budget;
- per-request queue wait, first-token and completion iteration/time, tokens,
  stop reason, text and terminal state;
- session peaks (active, queue, batch tokens, logical reservations, sequence
  slots) and wall time;
- reconciliation of submitted/completed/failed/cancelled/rejected, ledger
  active bytes and remaining sequence slots;
- adaptation records with trigger, before/after, measured EWMAs, backlog and
  rationale.

Predictive feedback (R10-F) is **not** implemented in this campaign. The
continuous workload has no validated predictor; the report does not fabricate a
prediction comparison. This is an explicit planned dependency.

## 11. Controlled adaptation

Adaptation is deliberately narrow and reversible:

- Target: `max_prefill_tokens_per_iteration`, bounded to `1..=configured_max`.
- Evidence: measured per-decode-token iteration cost on iterations that also
  prefilled vs decode-only iterations, plus backlog.
- Rule:
  - decrease by 25% when mixed cost exceeds decode-only cost by more than 1.5x
    on an iteration that actually did prefill;
  - increase by 25% up to the configured maximum when backlog exists and mixed
    cost stays within 1.25x of decode-only (or evidence is insufficient).
- Adaptation occurs only at odd iteration boundaries; stale evidence cannot
  drive repeated decreases.
- Every change is recorded with observed values and rationale.
- No model/device/KV-format/quality-policy change is automatic.

Real evidence: a long-prompt real run recorded a decrease from 16 to 12 after
mixed cost measured 20.3 ms vs 3.33 ms decode-only, with current prefill work
present. A 24-request soak recorded 7 bounded adaptations.

## 12. R9-C overlap results

Release build, Qwen2.5-1.5B Q4_0, 512 MiB, one token, three trials:

| Trial | Serial ms | Overlapped ms | Prefetched | Windows | Overlap ms | Match |
| --- | --- | --- | --- | --- | --- | --- |
| 1 (cold) | 518.73 | 315.51 | 27 | 27 | 217.71 | yes |
| 2 | 374.45 | 341.69 | 27 | 27 | 227.05 | yes |
| 3 | 366.61 | 332.34 | 27 | 27 | 218.99 | yes |

Median serial 374.45 ms, median overlapped 332.34 ms (11.3% lower warm wall
time), median measured overlap 219.0 ms, 93.0% temporal overlap, identical
hidden state (`max_abs_diff = 0`). Reads were 737.6 MB per run.

Limitations: legacy CPU only; two layer representations; cache bypass; no
cancellation token; not ForgeCore/GPU overlap evidence.

## 13. Native and forgeCORE capability boundaries

Available and used:

- multi-sequence batch with per-token positions and logits flags;
- per-sequence decode and logits;
- native sequence KV removal (`Memory::remove_range`);
- `n_seq_max`, `n_batch`, per-sequence context length;
- controlled completion/cancellation at decode boundaries.

Not available / not claimed:

- arbitrary in-flight interruption (forgeCORE does not expose a safe abort
  contract; CUDA interruption is unavailable);
- physical page reclamation from sequence removal;
- paged KV or KV tier migration;
- preemption of a sequence in the middle of a native graph;
- GPU continuous-batching validation.

## 14. Failure and recovery semantics

Covered:

- invalid/duplicate request: rejected before execution;
- reservation contention: explicit deferral, no overcommit;
- deadline expiry: scheduler Expired mirrored to the outcome;
- cancellation: boundary-only, removes only that sequence;
- sampling failure: that request fails; siblings continue;
- native `decode` failure: context-level; all active requests fail, sequences
  and reservations are released, session reports `failed` with `session_error`;
- iteration-budget exhaustion: active requests fail explicitly and release;
- queue exhaustion: explicit deferral/failure, never silent overcommit;
- duplicate completion: terminal result is not overwritten;
- reservation-release failure: request becomes `recovery-required`, slot is not
  reused.

No claim is made that a native context can be reconstructed after process death.

## 15. Benchmark methodology and raw results

Conditions:

- release build (`cargo build --release -p ramforge-cli`);
- same local models; no downloads;
- greedy sampling (temperature 0), same prompts and token limits;
- warm page cache after the first trial;
- continuous vs bounded batch vs sequential batch on SmolLM2-135M;
- R9-C overlap on Qwen2.5-1.5B Q4_0.

Results (medians of 3, raw data in
`docs/handoff/R10_CONTINUOUS_BENCHMARKS_2026-12-09.json`):

| Configuration | Wall/decode | Tokens/s |
| --- | --- | --- |
| Continuous (arrival at iter 2) | 74.84 ms wall | 320.68 |
| Bounded batch (both at start) | 50.72 ms decode | 473.14 |
| Sequential batch | 68.57 ms decode | 349.99 |

The continuous path is **slower** than the bounded batch in this short-request
benchmark because it pays per-iteration scheduler, ledger, observation and
single-token batch overhead. It is faster than the sequential two-run baseline
in this sample, but that is not a general claim. Its value is arrival semantics,
not small-batch throughput. The bounded batch and continuous runs are not
strictly comparable because request 2 starts at different times.

24-request bounded soak (SmolLM2, release):

```text
24/24 completed, 0 failed, 23 iterations
max active 3, max queued 12, max batch tokens 11
peak logical host reservation 17.7 MB
ledger active bytes 0, sequences remaining 0, 7 adaptations
```

## 16. Test evidence

```text
cargo test --workspace
1027 passed; 0 failed; 67 ignored
```

Ignored real tests explicitly executed with Qwen2.5-1.5B Q4_0:

- all 15 `ramforge-cli --test runtime_real` tests passed;
- `ramforge-cli --test kv_sequences_real` passed.

Continuous tests:

- 8 runtime-unit tests: arrival-during-decode, mixed completion, cancellation,
  admission contention, duplicate ids, fair prefill sharing, native-step
  failure, adaptive bounds;
- 3 ignored real CLI tests: arrival during decode, cancellation with sibling,
  confirmation required.

Clippy was run on `ramforge-runtime` and `ramforge-cli`; touched code is clean.
The only remaining warning in the touched line range is the pre-existing
`residency_transfer_loop` too-many-arguments warning.

## 17. Known limitations

Native substrate:

- no arbitrary in-flight abort/interruption;
- no physical reclamation observation for KV sequence removal;
- no paged KV or KV tier migration;
- no preemption inside a native graph.

forgeCORE:

- no high-level continuous-session API; RAMforge composes the batch primitives;
- native decode failure is context-level, not per-sequence.

RAMforge implementation:

- GEP gates the session/workload, not each iteration;
- prediction feedback and quality-gated promotion for continuous adaptations are
  not implemented;
- fairness has no weighted cost/starvation proof;
- prefill adaptation is a single-axis controller, not multi-axis optimization;
- continuous execution is validated on the legacy CPU/forgeCORE path only;
- no long-duration multi-hour soak or production daemon.

Hardware/unvalidated:

- GPU continuous batching, multi-GPU placement, MoE expert movement and
  177B execution are not validation targets.

## 18. Next dependencies and recommendations

1. **Prediction feedback**: record a workload/config-scoped prediction before a
   continuous session, compare with observed tokens/s and latency, and gate
   future adaptations on valid evidence.
2. **GEP iteration hooks**: define safe replanning triggers (arrival,
   completion, pressure, deviation) that re-run the global planner without
   mutating committed native work.
3. **Native interruption**: pursue a forgeCORE abort contract for CPU first;
   keep CUDA interruption blocked until a native contract exists.
4. **Quality-gated continuous adaptation**: bind adaptation experiments to
   token-identity/quality evidence before promotion.
5. **Load-aware overlap**: test whether the R9-C prefetch path can coexist with
   continuous decode without starving active sequences.
6. **Soak and formal fairness**: longer arrival streams with p95 latency,
   deadline misses and weighted cost shares.
7. **GPU validation** only when a second suitable device and a safe device
   batch/KV contract are available.
