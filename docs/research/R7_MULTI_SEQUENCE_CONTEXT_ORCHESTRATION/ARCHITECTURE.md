# R7 Architecture

## Components

`runtime_intel::scheduler` is pure, deterministic scheduling and admission
logic. `InferenceService::batched_generate` executes a batch natively through
forgeCORE. `runtime_intel::unified` combines the scheduler with residency and
I/O planning. `runtime_intel::registry` persists bounded evidence.

## Request lifecycle

```
Created → Validated → Queued → Selected → Preparing → Prefilling
        → Decoding → Completed
```

Terminal alternatives:

- `Cancelled`: caller cancellation before/after admission.
- `Failed`: validation, execution, admission or configuration failure.
- `Expired`: deadline elapsed before admission.

Every transition is checked. Repeating `Decoding` is allowed; other invalid
transitions are rejected. Each request retains its complete state history.

## Request specification

Each request carries:

- id, prompt, prompt-token count;
- max output tokens and priority;
- deadline;
- sampling: temperature, top-k, top-p, seed;
- stop tokens;
- host and VRAM admission estimates.

The prompt is tokenized before submission so batch and context limits use the
same token counts as execution.

## Policy ordering

| Policy | Primary ordering |
|---|---|
| FIFO | submission time + id |
| Priority | aged priority descending |
| Fair-share | served count per priority, then aged priority |
| Shortest-first | prompt + output budget |
| Deadline | earliest deadline, then aged priority |
| Throughput | shortest prompt first |
| Latency | smallest total token budget first |
| Balanced | aged priority then total budget |

Aging is `min(max_aging_bonus, waited_ms / aging_ms)`. It is deterministic for a
fixed clock and request set.

## Admission

`DualAdmission` tracks host bytes, VRAM bytes and active sequences. Admission
requires:

```
host_reserved + request_host <= host_limit - host_headroom
vram_reserved + request_vram <= vram_limit - vram_headroom
active_sequences + 1 <= max_active_sequences
```

Unknown capacity is rejected by default. Reservation and release are explicit.
Peak reservations and peak concurrency are retained in the snapshot.

`schedule run` subtracts the base model/KV estimate from available memory before
creating admission limits, then reserves a per-request KV share.

## Real execution

`InferenceService::batched_generate`:

1. tokenizes all prompts;
2. validates per-sequence context;
3. performs one batched prefill when total prompt tokens fit `n_batch`, else
   sequential per-sequence prefill;
4. samples each active request with its own seeded RNG and sampler;
5. checks EOS and per-request stop tokens independently;
6. decodes one token per active request in a single native batch;
7. returns per-request tokens, text, stop reason, first-token and completion
   timestamps.

A prompt that fills the per-sequence context is rejected before admission by the
CLI; context exhaustion during generation is reported as `context`.

## Partial failure

`Scheduler::complete_batch` accepts one outcome per request. Missing outcomes
fail only that request. A batch-level native failure is mapped to failures for
the requests in that batch; other queued batches can still proceed.

## Unified decision

`UnifiedPlanner` calls the scheduler, computes a residency plan and an I/O
pipeline plan. A quality-gate failure returns no batch. `schedule run` uses this
path, then executes the selected batch.

## Persistence

`SchedulerRunRecord` stores:

- model/hardware/backend/device;
- policy, request count, batches and batch membership;
- completed/failed/cancelled/expired counts;
- admission totals and peak reservations;
- generated tokens, prefill/decode time;
- per-request queue, first-token and completion latency;
- staged layers and staging state where applicable.

Collections are bounded. The store schema remains 4 with a serde-defaulted
`runtime` domain.
