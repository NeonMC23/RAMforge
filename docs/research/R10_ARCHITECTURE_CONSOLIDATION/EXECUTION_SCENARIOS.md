# R10 End-to-End Execution Scenarios

These scenarios are architectural acceptance fixtures. They are not claims that
R10 exists. Numbers are illustrative unless marked as recorded evidence.

## Scenario 1 — Out-of-core inference under pressure

### Context

A 7B Q4_K_M model (4.68 GB) runs on the legacy CPU out-of-core path under a
2 GiB managed budget. Recorded R9 evidence: 1.99 GiB peak, 21.92 GiB logical
reads for two tokens, output equal to the 6 GiB resident baseline. This is a
slow but valid baseline.

A new request arrives while the first is decoding. The scheduler, KV planner,
residency planner, I/O planner and predictor produce competing requirements.

### Actors

- Workload Intelligence: two requests, different deadlines and output limits.
- Scheduler Planner: wants to admit request B to avoid starvation.
- KV Planner: needs another sequence's KV and context capacity.
- Residency Planner: reports host pressure near the managed ceiling.
- I/O Planner: predicts another full layer-read stream and storage contention.
- Prediction Planner: predicts latency inflation and low confidence under the
  combined workload.
- Global Execution Planner: must accept, defer, reject or choose another
  validated strategy.
- Autonomy Policy Engine: classifies admission, prefetch and KV growth.
- Execution Controller: reserves, applies, observes and reconciles.

### State transitions

```text
Request A: Decoding
Request B: Queued
GEP: Collecting → Filtering → ConflictDetected → CandidateEvaluation
  → Deferred (B) or AdmittedWithConstraints (B)
Controller: Reserved → Applied → Observing → Reconciled
```

### Candidate strategies

| Candidate | Actions | Feasibility | Reason |
|---|---|---|---|
| C1 Admit B with reduced prefetch | admit B, KV reserve, prefetch=1 | feasible if KV+buffers fit | lowest latency risk, higher read contention |
| C2 Defer B | keep A only | feasible | protects A deadline, increases B wait |
| C3 Admit B after evicting prefix/scratch | admit, evict inactive scratch/prefix | feasible only if reconstructable and inactive | frees memory, adds recompute/read cost |
| C4 Raise memory budget | expand host budget | **rejected** | policy cannot expand user budget |
| C5 Migrate layers to VRAM | dynamic movement | **unsupported (D)** | no native migration API |

### Accounting

- Request A reservation: persistent + largest layer + KV + scratch + read
  buffers.
- Request B admission adds: KV sequence, context slice, scheduler slot,
  activation workspace, read-buffer share.
- The global check uses the **transition peak**, not steady state. If B's KV
  grows while A's layer is staged, both coexist.
- If C3 is chosen, eviction must prove the resource is inactive, unpinned,
  owned and reconstructable; reclaimed bytes must be observed.

### Failure cases

- KV reservation fails → C1 rejected, C2 selected, B remains queued.
- Read-buffer reservation fails → reduce prefetch window, never exceed budget.
- Admission succeeds but native decode returns no KV slot → release B's
  reservation, mark reconciliation mismatch, retry C2.
- Prediction says feasible but observation exceeds budget → stop admission of
  new work, keep A safe, record prediction error.
- Storage stalls → deadline risk; GEP may defer B, not silently cancel A.
- A request is cancelled → release its KV/sequence/slot; do not disturb A.

### Authorization

- C2 deferral: class A.
- C1 admission and KV growth within configured caps: class A/B.
- C3 eviction of inactive scratch: A; prefix/shared: B/C depending on ownership.
- C4 budget expansion: forbidden (D without new user policy).
- C5 migration: D at pin.

### Evidence

- reservation granted/released per tier;
- observed managed peak and process RSS;
- KV sequence bytes;
- logical/physical read bytes;
- per-request queue wait, TTFT, decode rate;
- output equality against a resident baseline;
- prediction error and abstention reason;
- conflict table and chosen candidate.

### Acceptance tests

1. A single-request baseline is unchanged when no pressure exists.
2. With B admitted, both requests reach terminal state and release reservations.
3. Output for A is identical to the single-request baseline for the same
   deterministic settings.
4. No tier exceeds its configured ceiling at any sampled point.
5. When admission is infeasible, B is deferred with a reason, not dropped.
6. When migration is proposed, the plan is rejected as unsupported.
7. A forced reservation failure leaves no leaked reservation.

## Scenario 2 — Dynamic workload adaptation

### Context

Multiple requests arrive and finish during active decode. The target is
iteration-level continuous batching: at each decode iteration, the scheduler
recomputes the active set, admits waiting requests within token/KV budgets,
removes completed sequences, and rebuilds the batch.

This is feasible at the `Context::decode` boundary without native changes.
Mid-graph mutation remains blocked.

### Actors

- Scheduler Planner: running set, arrivals, token budget, fairness/deadlines.
- KV Planner: sequence allocation, removal, growth.
- Execution Controller: builds one `Batch` per iteration, decodes, samples,
  records stop reasons.
- Quality/Policy: verifies per-request output isolation.
- Observation: per-iteration timing and KV state.

### State transitions

```text
Iteration t:
  Running = {A, B, C}
  Completed = {B}
  Waiting = {D, E}

Controller:
  remove B (KV seq_rm, release slot)
  admit D (KV reserve, context capacity)
  build batch for {A, C, D} at their next positions
  decode
  sample per sequence
  record outcomes
```

### Batch construction rules

- Each token carries its sequence id and absolute position.
- Positions must be consecutive per sequence; the native layer validates.
- The batch must fit `n_batch` and, for non-causal attention, `n_ubatch`.
- Sequence ids must be within `n_seq_max` (or the unified-KV native bound).
- A completed sequence is removed only after its final sampled token is
  recorded and its KV is no longer referenced.
- A cancelled sequence follows the same removal path plus failure reporting.
- New sequences start at position 0 with their prompt chunk; decode-only
  iteration may mix prefill and decode only if the native batch accepts it.

### Accounting

- KV per sequence grows with context; removal returns capacity only after
  native `seq_rm` succeeds.
- Admission uses the next-iteration peak: new sequence KV + prompt chunk +
  existing KV + workspace.
- The scheduler token budget is separate from the KV byte budget.
- A batch that fits tokens may still be infeasible due to KV.

### Failure cases

- `seq_rm` refused (recurrent/DSV4 tail) → do not reuse the slot; mark sequence
  terminal with retained KV, report partial cleanup.
- Batch exceeds `n_batch` → split/trim, never send an invalid batch.
- Native decode returns “no KV slot” → remove the newly admitted sequence,
  restore the prior batch, record mismatch.
- One sequence hits EOS/stop → remove it without affecting others.
- One sequence errors → fail it, keep others, release its resources.
- Cancellation arrives mid-iteration → honor at the next boundary; do not
  mutate the in-flight batch.
- Abort callback (future forgeCORE contract, CPU-only at the pin) → native
  rolls back the aborted ubatch from the affected position; controller
  reconciles KV and reports partial output. CUDA in-flight interruption remains
  blocked.

### Authorization

- Admit/defer/remove completed sequences: A within caps.
- Cancel an active request: C unless the user already authorized the deadline
  policy.
- Change KV format mid-run: C, and only between contexts.
- Evict another request's KV to admit: C.

### Evidence

- per-iteration batch membership and token counts;
- per-sequence position and KV bytes;
- admission/deferral/removal events;
- native decode return codes;
- per-request output tokens and stop reason;
- deterministic comparison against sequential execution;
- reservation balance at terminal state;
- fairness and tail latency.

### Acceptance tests

1. Batched and sequential greedy outputs match per request (existing R7 test
   extended to arrivals/removals).
2. Completed sequences do not consume slots in later iterations.
3. New sequences do not see other sequences' KV.
4. Removing a sequence frees exactly its KV, as observed natively.
5. A failing sequence does not change other outputs.
6. No batch exceeds native limits.
7. Cancellation at a boundary releases all reservations.
8. A 30-minute arrival stream has bounded queue, memory and evidence.

## Scenario 3 — Controlled resource migration

### Context

A resource (for example a layer or a weight fragment) becomes a candidate for
movement between storage, host RAM and device VRAM. This scenario defines both
the required protocol and the current refusal.

### Current substrate

- ForgeCore exposes static staged-layer pending/commit/evict operations and
  explicit H2D/D2H transfers.
- It does not expose dynamic weight/tensor/KV-block/expert relocation during
  execution.
- The native pin has no such API.
- Therefore **the only valid R10 action at the pin is refusal/abstention**, not
  a simulated migration.

### Future protocol (if a native contract is added)

```text
1. Identify resource and owner.
2. Prove capability for this direction/model/device.
3. Check active_refs == 0 or a safe quiescence point.
4. Check destination capacity and transition peak.
5. Reserve source, destination and temporary buffers.
6. Quiesce or synchronize the relevant execution boundary.
7. Transfer/copy with explicit completion and byte verification.
8. Publish the new location; update ownership and lifetime.
9. Release the old location only after verification.
10. Reconcile native before/after state.
11. On any failure: restore source, release destination, mark partial,
    and do not publish the new location.
```

### State transitions

```text
Candidate
  → CapabilityChecked
  → Refused (no native contract)         // current pin
  → Reserved
  → Quiesced
  → Transferred
  → Verified
  → Published
  → SourceReleased
  → Reconciled
```

### Failure cases

- Capability absent → Refused, no reservation.
- Active reference → Defer until boundary; never force.
- Destination full → Reject candidate; keep source.
- Transfer short/error → release destination, keep source, mark failed.
- Verification mismatch → do not publish; quarantine the destination.
- Source release fails → keep both, mark leak/unknown, require reconciliation.
- Native reports success but observation disagrees → treat as partial, not
  success.
- Process crash mid-migration → recovery must detect orphaned destination and
  incomplete source release.

### Authorization

- Weight/layer/tensor/expert migration: C in a future contract; D now.
- KV block migration: C future; D now.
- Staging-buffer allocation/transfer of already-authorized data: B.
- Source release of a persistent resource: C.

### Evidence

- capability contract id/version;
- owner and active reference count;
- reservation ids and transition peak;
- native transfer report, bytes and completion;
- verification result (byte compare/checksum/handle/memory delta);
- before/after native memory breakdown;
- source release result;
- reconciliation status and time;
- end-to-end latency/throughput/quality comparison.

### Acceptance tests

1. At the current pin, a migration request is refused with a specific blocker
   and no reservation is created.
2. No ledger state is changed to “resident” without native evidence.
3. A simulated successful API return with no observation is not accepted.
4. When a future test double supports movement, partial transfer and source
   release failure are handled and reconciled.
5. End-to-end benefit is demonstrated against a no-migration baseline before
   promotion.
