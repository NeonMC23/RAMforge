# Quality and Gating

## What changed from R6

R6 compared a single prompt and treated BF16 as a reference-class format.
R6.1 found that this was unsafe:

- BF16 is reduced precision: fewer mantissa bits than F16.
- Q8_0 and BF16 can be exact on one prompt and diverge on another.
- Divergence can occur after a correct retrieval answer.
- CUDA and CPU can disagree for the same format and prompt.

The gate now requires measured evidence for every reduced-precision format,
including BF16.

## Evidence scope

Version-2 `KvQualityComparison` records and matches:

- model fingerprint;
- hardware fingerprint;
- backend class (`cpu`, `gpu`, `hybrid`);
- exact native device id (`cpu`, `forgecore/gpu/0/cuda0`, …);
- reference K and V formats;
- candidate K and V formats;
- context tokens;
- sequence count and split/unified mode;
- logical batch and micro-batch;
- flash-attention mode;
- generation budget (measured tokens);
- exact prompt texts;
- gate configuration and whether similarity was explicitly allowed;
- per-sample comparisons, including common prefix and first divergence.

Admission requires at least two distinct prompts and a complete scope.
Version-1 R6 evidence remains readable but never authorizes selection,
application or promotion.

Generation budget rule: measured evidence may cover a shorter planned output
(`evidence.max_tokens >= plan.max_tokens`). It cannot cover a longer one.

## Status semantics

| Status | Admission |
|---|---|
| `exact_validated` | accepted |
| `quality_validated` | accepted only when `allow_similar` was explicitly recorded |
| `regression_detected` | blocked |
| `insufficient_evidence` | blocked |
| `not_evaluated` | blocked |

The gate does not silently lower thresholds. Similarity-only evidence requires
an explicit `kv quality --allow-similar` run.

## Multi-prompt determinism

R6's `evaluate_quality` computed determinism across the whole sample vector.
Different prompts therefore looked non-deterministic. R6.1 adds
`evaluate_quality_groups`: repeated runs are compared within each prompt group,
then groups are aggregated. Mixed exact/similar groups produce
`quality_validated`, not false `insufficient_evidence`.

## CPU four-prompt suite

Reference F16, context 256, 2 runs, 32 tokens. Prompts: capital of France,
primary colors, simple arithmetic, red fruit.

| Candidate | Status | Exact samples | Agreement | First divergences |
|---|---|---:|---:|---|
| BF16 | regression detected | 2/8 | 6,328 bps | 32, 32, 25, 25, 11, 11, 2, 2 |
| Q8_0 | regression detected | 2/8 | 6,562 bps | 32, 32, 15, 15, 8, 8, 27, 27 |

The first prompt was exact for both formats. Other prompts diverged. This
directly invalidates a universal "BF16/Q8_0 exact" claim.

## Retrieval suite at context 1024

Two prompts place an access code near the beginning and near the end of a long
context. Expected substring: `7391`.

| Candidate | Status | Expected answers | Exact samples | First divergences |
|---|---|---:|---:|---|
| BF16 | regression detected | 2/2 | 0/4 | 0, 0, 7, 7 |
| Q8_0 | regression detected | 2/2 | 2/4 | 24, 24, 7, 7 |
| Q4_0 | regression detected | 0/2 | 0/4 | 0, 0, 0, 0 |

Observed late-context answers:

```text
f16   ' 7391.The history of computing is a long story about abstraction, machines, and the people who'
bf16  ' 7391.Human: Can you provide a summary of the key points covered in the chapter on the'
q8_0  ' 7391.Human: Can you provide a summary of the key points covered in the chapter on computing'
q4_0  ' is the. the is, the simplest, the the,,, the the the the the, the,,,'
```

BF16 and Q8_0 retrieved the code but changed the continuation. Q4_0 failed the
retrieval answer. Expected-substring evidence is stored separately from the
lexical gate; it does not bypass the conservative status.

## CUDA suite

Reference F16, context 256, 2 prompts, 32 tokens, 99 GPU layers:

| Candidate | Status | Exact samples | Agreement | First divergences |
|---|---|---:|---:|---|
| Q8_0 | regression detected | 2/4 | 6,250 bps | 8, 8, 32, 32 |

The CUDA result is prompt- and backend-specific. It is not generalized to other
GPUs, models or contexts.

## Gate behavior

- Plan selection skips a reduced-precision candidate without matching evidence.
- Apply authorization refuses a plan with reduced-precision KV and no matching
  passing evidence.
- Promotion is rejected if the gate fails, even when R5 measurement and
  reconciliation pass.
- Fallback alternatives are filtered by the same gate.
- R6 evidence is rejected after upgrade rather than being treated as a
  wildcard.

## Format admission versus native support

Native support and quality admission are distinct:

- `f32`, `f16`: reference-class, no reduced-precision gate.
- `bf16`: native support measured; reduced-precision gate required.
- `q8_0`, `q5_1`, `q5_0`, `q4_1`, `q4_0`: native support measured; gate
  required.
- Mixed K/V: native support measured; gate supports explicit K/V sides.
- Quantized K without flash: native support measured; gate still requires
  quality evidence.
- Quantized V without flash: native rejects before execution.

## Raw data

See `results/quality_cpu_four_prompts.json`,
`results/quality_retrieval_1024.json`, and
`results/quality_cuda_two_prompts.json`.
