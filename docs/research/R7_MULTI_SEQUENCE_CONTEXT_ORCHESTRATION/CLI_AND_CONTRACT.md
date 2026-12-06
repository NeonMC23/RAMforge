# R7 CLI and Public Contract

## `schedule run`

```bash
ramforge schedule run MODEL \
  --context 512 --batch 512 --ubatch 512 \
  --request "prompt one" --request "prompt two" \
  --max-tokens 8 --policy balanced --max-batch-requests 4 \
  --json
```

Heterogeneous JSON:

```bash
ramforge schedule run MODEL --requests-json requests.json --json
```

Supported JSON fields:

- `prompt` (required, non-empty);
- `max_tokens`;
- `priority` (0–255);
- `deadline_ms` (relative to submission);
- `temperature`, `top_k`, `top_p`, `seed`;
- `stop_tokens`.

CLI options include:

- `--host-budget`, `--vram-budget`, `--headroom`;
- `--max-queue`, `--max-batch-requests`;
- `--policy`;
- `--staged-layers`, `--staged-budget`, `--staged-auto`;
- `--performance-profile`.

## Contract semantics

- Requests are executed synchronously; the command returns after all batches.
- It is **not** a daemon and does not accept new requests during execution.
- It is **not** continuous batching.
- It does **not** claim request preemption or pause/resume.
- Cancellation is a scheduler API at safe boundaries, not an in-flight native
  interruption and not currently exposed as a CLI flag.
- Quality gating is enforced before execution; reduced-precision configurations
  without matching R6.1 evidence are refused.
- Admission is analytical. Native allocation failure still fails execution.
- Exit status is 0 only when every request completed; failed or expired
  requests produce a non-zero exit after the report is emitted.
- Partial failures are reported per request; successful sibling requests are
  preserved.
- Invalid requests are recorded as failed; they do not abort valid requests.

## Lifecycle reporting

- `queue_wait_ms` is submission → selection.
- `first_token_ms` is submission → first generated token; it includes queue and
  model-load time in the CLI path.
- `completion_ms` is submission → terminal state.
- `deadline_ms` is the relative deadline.
- `deadline_missed` is true when completion occurred after the deadline.
- `batch_request_ids` records the exact requests in each batch.
- `staged_layers` and `staging_status` describe the actual staged-layer path.

## Persistence

`--performance-profile` writes a bounded `runtime.scheduler_runs` record. The
store is history, not resumable execution state. A restarted process does not
resume a request.

## Unsupported/advisory behavior

- Fair-share is served-count plus aging, not full historical weighted fairness.
- Throughput/latency policies are ordering heuristics.
- No min-p or repetition penalty.
- No in-flight cancellation.
- No continuous batching.
- No request preemption.
- No asynchronous execution.
