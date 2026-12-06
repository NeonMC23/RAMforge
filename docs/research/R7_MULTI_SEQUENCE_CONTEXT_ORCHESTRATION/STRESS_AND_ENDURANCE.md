# R7 Stress, Fairness and Endurance Validation

All tests used `Qwen2.5-1.5B-Instruct Q4_0` unless stated otherwise. CPU runs
used the local ForgeCore CPU build; CUDA runs used the RTX 3050 build.

## Workload matrix exercised

| Workload | Requests | Tokens/request | Context | Result |
|---|---:|---:|---:|---|
| single request | 1 | 4 | 512 | completed |
| repeated batches | 32 | 2 | 1024 | 32/32 completed, 32 batches |
| four-request batch | 4 | 8 | 512 | 4/4 completed |
| four-request sequential | 4 | 8 | 512 | 4/4 completed |
| eight-request batch | 8 | 16 | 2048 | 8/8 completed, 2 batches |
| heterogeneous JSON | 5 | 3–6 | 1024 | 5/5 completed, 3 priority batches |
| mixed valid/invalid | 2 | 4 | 512 | 1 failed validation, 1 completed |
| oversized prompt | 2 | 4 | 512 | 401-token prompt failed; other completed |
| stop-token + long | 2 | 8 | 512 | early stop 2 tokens; other 8 tokens |
| deadline | 2 | 4 | 512 | one expired, one completed |
| low host budget | 1 | 4 | 512 | admission rejected |
| low CUDA VRAM budget | 1 | 4 | 512 | admission rejected |

## CPU scheduler comparison

Four requests, eight generated tokens, context 512, three trials:

| Mode | Prefill median | Decode median | Total median |
|---|---:|---:|---:|
| sequential batches | 152.8 ms | 704.3 ms | 857.1 ms |
| one batch | 124.7 ms | 251.2 ms | 375.9 ms |

About 2.3× end-to-end in this bounded workload. The improvement is mainly
decode.

Correction-pass re-run (two trials each): sequential median 149.8 ms prefill /
693.2 ms decode; one batch median 124.1 ms / 247.6 ms. The result is stable
within run-to-run variation.

## CUDA scheduler

- 4 requests, 8 tokens: one batch, prefill 67.8 ms, decode 120.8 ms.
- 8 requests, 16 tokens: two batches, prefill 101.3 ms, decode 447.7 ms.
- VRAM reservation peak at 4 requests: 29,360,128 bytes.

## Fairness and scheduling policies

Deterministic unit tests cover:

- FIFO and priority ordering/tie-breaking;
- priority aging preventing starvation;
- fair-share alternation (`1,4,2,5,3,6` for three high and three low priority);
- deadline ordering;
- shortest-first for throughput/latency heuristics;
- queue and batch boundaries;
- admission overflow.

Real priority run selected `[2,3]`, `[4,1]`, `[5]` for priorities 10/5/1/0/0.

## Endurance

### 32 consecutive batches in one process

- 32 requests, `max-batch-requests=1`, 2 tokens each.
- 32/32 completed, 0 failed.
- Wall time 3.87 s.
- Host reservation peak 7,340,032 B.
- Final active sequences 0; released count 32.
- Store 17,389 bytes.

### 20 repeated scheduler runs

- 20 runs, one request each.
- Runtime registry contained 20 scheduler records.
- Store 30,884 bytes.
- No stale reservation or non-terminal record was observed.

This is bounded campaign endurance, not production-grade soak testing.

## CLI exit status

`schedule run` exits 0 only when all requests complete. Failed or expired
requests produce a non-zero exit after writing the report, so automation does
not mistake a partial failure for success.

## Ignored tests

The R7-relevant ignored tests were executed:

- `runtime_real::scheduler_runs_independent_requests_in_batches` — passed.
- `runtime_real::early_stop_does_not_truncate_other_sequences` — passed.
- `runtime_real::batched_and_sequential_greedy_outputs_match` — passed.
- `runtime_real::bounded_io_pipeline_reads_requested_bytes` — passed (I/O
  integration, not R7 scheduler correctness).
- `kv_sequences_real` — passed.
- `inference_service_real` CPU tests (7) — passed, including cancellation and
  prefix reuse behavior.

CUDA-gated staging lifecycle tests were not executed in this R7 campaign; they
are R9 staging coverage and require a CUDA test build. They remain classified as
hardware-gated.

## Measurement limitations

- Single machine, one model family.
- Short generation budgets.
- Coldstart/model-load time is excluded from batch prefill/decode medians.
- Queue wait includes model load in the CLI because requests are submitted
  before the model is loaded.
- No production daemon, continuous batching or preemption.
