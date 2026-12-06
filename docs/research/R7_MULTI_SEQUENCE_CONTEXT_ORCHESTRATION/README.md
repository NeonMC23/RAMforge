# R7 — Adaptive Multi-Sequence and Context Orchestration

R7 turns R6.1's bounded multi-sequence probe into a real request scheduler with
independent generation, admission, fairness, dual memory budgets and
observability.

## Implemented

- Explicit request state machine:
  `created → validated → queued → selected → preparing → prefilling →
  decoding → completed`, plus cancelled, failed and expired.
- Independent per-request sampling state: temperature, top-k, top-p, seed,
  stop tokens, EOS, output budget and context limit.
- Real batched generation through forgeCORE:
  - one batched prefill when prompts fit `n_batch`;
  - sequential prefill fallback with batched decode when they do not;
  - one native decode per step containing every active sequence.
- Scheduler policies:
  - FIFO, priority, fair-share, shortest-first, deadline, throughput, latency,
    balanced.
- Aging for priority/fair-share so low-priority work is not starved forever.
- Bounded queue and batch limits.
- Dual host/VRAM admission with headroom and per-request KV estimates.
- Per-request and aggregate observability.
- Partial-failure isolation: one request can fail without failing its batch.
- Deadline expiration, cancellation API and queue backpressure.
- Persistence in the existing store under `runtime.scheduler_runs`.
- CLI `schedule run` with heterogeneous JSON requests.

## Measured CPU result

Four requests, eight generated tokens each, Qwen2.5-1.5B, context 512:

| Mode | Prefill median | Decode median | Total |
|---|---:|---:|---:|
| sequential batches (`max-batch-requests=1`) | 152.8 ms | 704.3 ms | 857.1 ms |
| one batch (`max-batch-requests=4`) | 124.7 ms | 251.2 ms | 375.9 ms |

The batched path was about 2.3× faster end-to-end in this bounded workload.
The gain is decode-heavy, not a universal throughput claim.

Correction-pass re-run (two trials each): sequential 149.8 ms prefill /
693.2 ms decode; batched 124.1 ms / 247.6 ms. The result is stable.

CUDA, four requests, eight tokens: one batch, prefill 68.7 ms, decode 116.3 ms.

## Independent semantics observed

- Priority batches selected request ids `[2,3]`, then `[4,1]`, then `[5]` for
  priorities 10/5/1/0/0.
- Per-request max lengths were honored (4, 6, 3, 4, 5 tokens).
- Stop-token requests stopped with `stop` after emitting the stop token.
- A 401-token prompt was rejected for a 256-token per-sequence context while
  the other request completed.
- A zero-deadline request expired while the other completed.
- A 1 MiB host budget rejected admission instead of overcommitting memory.

## Correction pass

The first R7 audit found and corrected:

- early EOS/stop requests continuing in mixed batches (per-request active
  flags);
- admission double-counting base and per-request KV;
- reservation leaks when an admitted request was cancelled;
- oversized prompts exceeding the configured batch limit;
- duplicate completion overwriting terminal output;
- panics leaving reservations and pending requests unaccounted;
- invalid requests aborting valid siblings;
- incomplete lifecycle transitions between selection and execution;
- batch-cap exits leaving queued requests non-terminal;
- missing deadline-miss observability.

Full record: [AUDIT_AND_CORRECTIONS.md](AUDIT_AND_CORRECTIONS.md).

## Validation

Final correction suite:

```text
cargo test --workspace
945 passed; 0 failed; 56 ignored
```

R7-relevant ignored tests were executed explicitly and passed. See
`IGNORED_TESTS.md`, `STRESS_AND_ENDURANCE.md` and `AUDIT_AND_CORRECTIONS.md`.

## Raw evidence

Selected JSON is in `results/`:
`scheduler_batch_run_*`, `scheduler_sequential_run_*`,
`scheduler_cuda_batch.json`, `scheduler_priority_batches.json`,
`scheduler_partial_failure.json`, `scheduler_deadline_expiration.json`,
`scheduler_admission_rejection.json`, `scheduler_stop_tokens.json`.

## Limitations

- Requests are scheduled in bounded campaign runs, not a production daemon.
- No pause/resume or preemption. The native substrate does not expose a safe
  request-level preemption contract.
- Cancellation is supported in the scheduler API; the synchronous CLI cannot
  cancel an in-flight native decode.
- Continuous batching is not claimed. Batches are formed from the current queue.
- Fair-share uses served-count plus aging, not a full historical share model.
- Admission estimates are analytical; native allocation remains authoritative.
- Sampling uses one greedy/temperature/top-k/top-p implementation; min-p and
  repetition penalties are not implemented.
- Quality gating reuses the R6.1 gate; a reduced-precision batch is refused
  before execution without matching evidence.

## CLI

```bash
ramforge schedule run MODEL --context 512 --batch 512 --ubatch 512   --request "The capital of France is" --request "2 + 2 ="   --max-tokens 8 --policy priority --max-batch-requests 4   --performance-profile STORE.json --json
```

Heterogeneous requests:

```bash
ramforge schedule run MODEL --requests-json requests.json   --context 1024 --batch 1024 --ubatch 1024 --json
```

JSON entries support `prompt`, `max_tokens`, `priority`, `deadline_ms`,
`temperature`, `top_k`, `top_p`, `seed`, and `stop_tokens`.

Admission controls: `--host-budget`, `--vram-budget`, `--headroom`,
`--max-queue`. Staged layers: `--staged-layers`, `--staged-budget`,
`--staged-auto`.
