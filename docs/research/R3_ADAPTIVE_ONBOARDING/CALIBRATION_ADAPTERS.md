# Calibration Adapters and Budgets

## Progressive levels

| Level | Number | Execution | Workload |
|---|---:|---|---|
| Structural | 0 | none | metadata and analytical resources only |
| Smoke | 1 | one run, no warmup | 8 generated tokens |
| Microbenchmark | 2 | three runs, one warmup | 16 generated tokens |
| Extended | 3 | three runs, one warmup | 32 generated tokens |

Levels are upper bounds. The policy may choose structural reuse even when a
higher level is allowed, if fresh evidence already exists. Extended calibration
is never required before normal execution.

## Adapter registry

`select_adapter(model, level, context)` returns:

- `Selected` with a valid workload;
- `UnsupportedRuntime` when the architecture is not executable;
- `NotSupported` when an adapter is registered but not implemented;
- `NotApplicable` when no adapter matches the task;
- `InsufficientInputs` when the model is unknown or the workload is invalid;
- `Skipped` for structural-only or disabled execution.

### Text generation (implemented)

Adapter id: `llm.text-generation.v1`.

Prompt:

> What is the capital of France? Answer with the city name only.

Greedy decoding. The smoke check records whether the output contains "Paris"
but does not treat a short answer as a quality certification.

Measured outputs:

- model load time (inside the benchmark report);
- TTFT;
- prefill throughput;
- decode throughput;
- generation throughput;
- peak/steady PSS and attributed VRAM;
- stop reason and generated token count;
- output token IDs and text.

The adapter does not change sampling parameters.

### Speech recognition (registered, not executed)

Adapter id: `stt.whisper.v1`. Requires audio input and a supported native STT
path. The current runtime reports Whisper as unsupported, so onboarding returns
`unsupported-runtime` and writes no measurement. No WER/CER claim is made.

### Image generation (registered, not executed)

Adapter id: `image.generation.v1`. Requires an image fixture, resolution, step
count and a supported native path. Idol is classified as image/3D generation but
is not executable; onboarding skips it explicitly.

### Embedding (registered, not implemented)

Adapter id: `embedding.text.v1`. Needs batch/latency and output-validity
definitions. The adapter is registered as not implemented.

## Status semantics

| Status | Meaning |
|---|---|
| `selected` | adapter/workload chosen, not yet run |
| `completed` | bounded measurement persisted |
| `failed` | execution or measurement validation failed |
| `skipped` | policy or budget prevented execution |
| `not-supported` | adapter exists but is not implemented |
| `not-applicable` | no adapter matches the task |
| `insufficient-inputs` | model/task/input is too ambiguous |
| `unsupported-runtime` | architecture cannot execute here |

A skipped or unsupported calibration is not a model load failure. A failed
calibration is not proof that the model cannot execute; it is a failed attempt
that preserves older evidence.

## Budget

`OnboardingBudget`:

- `max_level`;
- `max_experiments` (1–8);
- `max_runs_per_experiment` (1–10);
- `max_minutes`;
- `max_context_tokens`;
- `allow_calibration`;
- `min_measurement_quality_bps`;
- `freshness_ms`;
- `min_reuse_confidence_bps` (default 6,000).

The current CLI executes one experiment per invocation. The policy and budget
shape already support a wider sweep; the lifecycle records one calibration run
per attempt.

## Timing and cost

Observed onboarding durations:

| Scenario | Duration |
|---|---:|
| Qwen2.5-1.5B, CPU, microbenchmark | 3.19 s |
| Qwen2.5-1.5B, CPU, context 512 | 3.13 s |
| Qwen2.5-7B, CPU, smoke | 5.98 s |
| Qwen2.5-1.5B, CUDA, microbenchmark | 1.71 s |
| Exact reuse (no model load) | 0.15–0.38 s |
| Structural inspection | 0.10–0.15 s |
| Failed SmolLM2 microbenchmark | 0.36–0.39 s |

These include hardware collection, model inspection, plan resolution and the
benchmark; they are not isolated kernel times.

## Limitations

- Only the text adapter executes.
- One prompt per invocation.
- No semantic/task quality metric.
- Extended level does not yet sweep multiple contexts or output lengths.
- No audio/image fixture was used.
- The expected "Paris" check is a smoke signal, not a gate that rejects a model.
