# Plan Compilation

## Inputs

- `ModelProfile` and `ModelRequirements`;
- `HardwareProfile` and current pressure;
- R4 memory estimate;
- R2 predictor evidence;
- R3.1 quality status;
- user objective and RAM/VRAM constraints;
- output token budget.

## Candidate generation

The compiler generates CPU and, when a GPU is available/requested:

- requested GPU layer count;
- half placement;
- full placement including the output layer.

Each candidate is resolved through `RuntimePlan::resolve_with_context`, then
converted to `ExecutableConfiguration` and `MemoryEstimate`. Predictions are
requested from R2 for decode, prefill, generation, TTFT, peak RAM, peak VRAM and
generation latency.

## Selection

Objective scoring:

- throughput: predicted decode;
- TTFT: negative predicted TTFT;
- memory: negative estimated host+VRAM;
- context: context length;
- balanced: predicted throughput minus memory penalty, else memory;
- constrained: predicted throughput when available, else memory.

Candidates violating max RAM/VRAM are excluded before selection. If no candidate
passes, planning returns an error rather than selecting an invalid configuration.

If no measured decode prediction exists, the plan explains that selection is
memory/feasibility based and does not claim a speed improvement. The plan records
a calibration recommendation when evidence is missing.

## Output

`CompiledExecutionPlan`:

- plan id;
- model path/identity;
- selected config;
- alternatives;
- memory estimate;
- prediction map;
- quality status;
- preflight (after apply preflight);
- explanations;
- unsupported operations;
- creation time and limitations.

## Compilation result

CPU-only plan, no performance evidence:

```text
selected ... by min-memory
no compatible measured decode prediction; selection is memory/feasibility based
```

CUDA plan with R2 evidence:

```text
selected gpu-29l by max-throughput
predicted decode 126.75 tokens/s
```

CUDA plan with `--max-vram 1G`: GPU candidates rejected; CPU selected.

Compilation is ~0.15 s on the validation machine, with no model load.
