# R7 Correction and Stabilization Handoff

Date: 2026-12-06
Repository: RAMforge
Campaign: first R7 correction/stabilization pass
Starting HEAD: `8c49639`
Correction commit: `8ef30b8`
Documentation commit: this commit

## Status

R7 was audited adversarially, corrected and stress-tested. The campaign found
and fixed defects that the original R7 tests did not cover.

The R7 gates are satisfied for the implemented synchronous scheduler with the
explicit limitations below. R7 is not a production daemon, continuous batching
engine or preemptive runtime, and this campaign does not claim otherwise.

## Defects corrected

1. Early EOS/stop-token requests could continue generating in a mixed batch.
2. Cancelling an admitted request could leak its admission reservation.
3. `schedule run` double-counted base KV and per-request KV in admission.
4. A prompt larger than the batch token limit could be admitted alone.
5. Duplicate completion could overwrite a terminal request.
6. Native generation panics could leave reservations and pending requests.
7. Invalid requests aborted valid requests in the same run.
8. Batch formation jumped directly to Prefilling with no safe cancellation
   boundary.
9. The 64-batch safety cap could leave queued requests non-terminal.
10. Deadline misses were not recorded.
11. Fairness/throughput policy naming implied stronger guarantees than the
    heuristics provide.

The detailed register is
`docs/research/R7_MULTI_SEQUENCE_CONTEXT_ORCHESTRATION/AUDIT_AND_CORRECTIONS.md`.

## Lifecycle after correction

```
Created → Validated → Queued → Selected → Preparing → Prefilling → Decoding
        → Completed
```

Terminal: Cancelled, Failed, Expired.

- `form_batch` ends in Preparing.
- `start_batch` commits the batch to Prefilling; cancellation is safe before
  this boundary.
- `schedule run` marks Decoding before the synchronous native generation phase.
- Cancellation is refused once Prefilling/Decoding starts.
- Terminal states are immutable.
- Duplicate completion cannot overwrite output.
- Reservations are released on completion, failure, cancellation and panic
  recovery.

## Scheduling semantics

- FIFO: submission order.
- Priority: aged priority.
- Fair-share: served count per priority class, then aged priority.
- Shortest-first / latency: shortest total token budget.
- Deadline: earliest deadline, then aged priority.
- Throughput: shortest prompt first (heuristic, not an optimizer).
- Balanced: aged priority then total budget.

Aging prevents indefinite starvation. Tests cover equal-priority tie-breaking,
fair-share alternation, deadline order, aging and queue/batch limits.

## Admission

Host and VRAM are checked independently with headroom:

```
reserved + request <= limit - headroom
active_sequences + 1 <= max_active_sequences
```

Corrections:

- base estimate uses one sequence and removes its KV before admission;
- per-request reservations account for the actual KV share;
- overflow is rejected;
- admitted cancellation releases the reservation;
- peak reservations and active sequences are recorded.

Measured CUDA 4-request reservation peak: 29,360,128 B VRAM.
A 1 MiB VRAM budget rejected admission.

## Multi-sequence correctness

- Batched and sequential greedy outputs matched per request.
- Mixed stop-token/long request: stopped request produced 2 tokens, the other
  produced its full 8 tokens.
- Mixed valid/invalid: invalid failed, valid completed.
- Oversized prompt failed explicitly, sibling completed.
- Early completion no longer truncates or samples other sequences.
- Per-request temperature/top-k/top-p/seed/EOS/stop/max/context are independent.

## Stress and endurance

- 32 consecutive batches in one process: 32/32 completed, 32 batches,
  reservations released, 3.87 s.
- 20 repeated scheduler runs: 20 records, 30,884-byte store, no stale records.
- 8 requests / 16 tokens CPU: 2 batches, 8/8 completed.
- 8 requests / 16 tokens CUDA: 2 batches, 8/8 completed.
- Host low-memory and CUDA low-VRAM rejection tested.
- Deadline expiration and invalid-request isolation tested.

Bounded campaign endurance only; not a soak test.

## Performance

Four requests, eight tokens, Qwen2.5-1.5B:

| Mode | Prefill | Decode | Total |
|---|---:|---:|---:|
| sequential | 149.8 ms | 693.2 ms | 843.0 ms |
| one batch | 124.1 ms | 247.6 ms | 371.7 ms |

About 2.3× end-to-end. CUDA 4 requests: prefill 67.8 ms, decode 120.8 ms.

## Test results

```text
cargo test --workspace
945 passed; 0 failed; 56 ignored
```

R7-relevant ignored tests executed explicitly and passed:

- scheduler independent request batches;
- early stop does not truncate others;
- batched/sequential greedy equivalence;
- multi-sequence batched/sequential/reverse agreement;
- inference-service CPU tests including cancellation/prefix reuse.

CUDA-gated staging lifecycle tests remain hardware-gated and were not part of
this R7 campaign.

## CLI contract

- Synchronous bounded runner, not a daemon.
- No continuous batching.
- No in-flight cancellation; safe cancellation only before `start_batch`.
- No request preemption.
- Exit 0 only when all requests complete; failed/expired requests exit non-zero
  after writing the report.
- Invalid requests are recorded as failed and do not abort valid siblings.
- Staged layers remain static staging, not dynamic migration.

## Gate assessment

| Gate | Status |
|---|---|
| A — Lifecycle correctness | passed with no preemption |
| B — Admission correctness | passed for analytical reservations |
| C — Execution correctness | passed for real CPU/CUDA workloads |
| D — Scheduling correctness | passed for implemented heuristics |
| E — Stability | passed for bounded stress/endurance; no production soak |
| F — Public contract | passed with explicit limitations |

## Remaining limitations

- No in-flight native interruption/preemption.
- No continuous batching from arrivals during execution.
- No production daemon.
- Fair-share is selection fairness, not weighted historical fairness.
- No min-p/repetition penalties.
- Admission is analytical; native allocation remains authoritative.
- Queue wait includes model-load time in the CLI because submission occurs
  before load.
- CUDA staging lifecycle/R9 coverage not re-run in this R7-only campaign.

## Deferred R8/R9 findings

No R8/R9 functionality was expanded or corrected. Shared accounting was
inspected only to fix R7 admission and scheduler integration. R8/R9 retain their
previous limitations and dedicated correction backlog.

## Repository state

- RAMforge starting HEAD: `8c49639`
- Correction commit: `8ef30b8`
- Documentation commit: this commit
- Native pin/protected files unchanged.
- forgeCORE unchanged.
- Pushes to the existing RAMforge branch only.
