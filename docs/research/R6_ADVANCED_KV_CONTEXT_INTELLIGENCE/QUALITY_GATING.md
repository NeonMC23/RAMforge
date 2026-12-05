# Quality Gating for KV Formats

> **R6.1 correction (2026-12-06).** The tables below are single-prompt R6
> observations. Multi-prompt R6.1 runs found BF16/Q8_0 divergence on other
> prompts, added exact device/batch/flash/generation scope, and stopped
> accepting R6 version-1 evidence. See
> `docs/research/R6_1_KV_INTELLIGENCE_HARDENING/QUALITY_AND_GATING.md`.

## Why a KV-specific gate is necessary

A KV dtype changes the numbers attention reads. A format can allocate
successfully, run faster and still produce different output. R6 therefore does
not treat successful context creation as quality evidence.

The gate uses measured greedy-output comparison between a reference format
(usually F16) and a candidate, with the same model, hardware, backend, context,
sequence count and prompt.

## Evidence model

`KvQualityComparison` stores:

- model and hardware fingerprints;
- backend class (for example `cpu` or `forgecore/gpu/0/cuda0`);
- reference and candidate formats;
- context and sequences;
- prompt;
- status (`exact_validated`, `quality_validated`, `regression_detected`,
  `insufficient_evidence`, `not_evaluated`);
- exact matches, prompt count, token agreement, token edit similarity and text
  similarity;
- timestamp and limitations.

`KvRegistry::format_allowed` requires a match on all of:

1. model fingerprint;
2. hardware fingerprint;
3. candidate format;
4. requested context;
5. backend class: `cpu` only for 0 GPU layers, non-CPU for offload.

Only `exact_validated` and `quality_validated` pass. `quality_validated` is
allowed because the comparison itself uses the configured similarity gate; R6
does not silently convert lexical similarity into a semantic claim.

## Gate points

### Plan selection

`execution plan --kv-types ...` skips a quantized candidate when evidence is
missing, regressed or insufficient. The skip reason is written into the plan
explanations. Unquantized candidates remain eligible as reference-class.

### Apply authorization

`execution apply` re-checks the selected configuration before authorization.
A plan with quantized KV and no matching passing evidence is refused. Bounded
R5 fallback candidates are also filtered by the same check.

### Promotion

After a real run, R6 records the measured KV allocation and re-checks the gate.
If it fails, `PromotionResult` is forced to `Rejected` with an explicit reason,
even when R5 measurement, preflight and reconciliation otherwise passed. No
performance evidence is written for a blocked KV configuration.

### Prefix reuse

Prefix-reuse measurements are recorded separately. They do not bypass quality
evidence for a format.

## Measured results

### CPU — Qwen2.5-1.5B Q4_0

Reference F16, context 256, 32 greedy tokens, 3 measured runs, 1 warmup.

| Candidate | Status | Token agreement | Edit similarity | Exact runs |
|---|---|---:|---:|---:|
| bf16 | exact validated | 10,000 bps | 10,000 bps | 3/3 |
| q8_0 | exact validated | 10,000 bps | 10,000 bps | 3/3 |
| q5_1 | regression detected | 2,500 bps | 2,500 bps | 0/3 |
| q5_0 | regression detected | 313 bps | 1,250 bps | 0/3 |
| q4_1 | regression detected | 938 bps | 1,563 bps | 0/3 |
| q4_0 | regression detected | 1,875 bps | 2,813 bps | 0/3 |

Longer context check: at context 1024 with a longer prompt, CPU `q8_0` remained
exact validated (10,000 bps, 2/2 runs), while `q5_0` was regression detected
(0 bps agreement). This is bounded evidence for one model and prompt family,
not a universal rule.

Flash-attention check on CPU: `q8_0` with flash explicitly on was exact
validated. `q8_0` with flash explicitly off was rejected before execution
because a quantized V cache requires flash attention.

### CUDA — RTX 3050

Reference F16, context 256, 32 greedy tokens, 3 measured runs, 1 warmup,
`--gpu-layers 99`.

| Candidate | Flash | Status | Token agreement | Edit similarity |
|---|---|---|---|---:|---:|
| q8_0 | on | regression detected | 2,500 bps | 3,125 bps |
| q8_0 | auto | regression detected | 2,500 bps | 3,125 bps |
| q5_0 | auto | regression detected | 0 bps | 1,250 bps |

The CUDA Q8_0 result is the most important negative result in R6. The same
format was exact on CPU and regressed on CUDA. Format support is therefore a
property of the model + backend + kernel + execution settings, not of the dtype
label alone. R6 blocks CUDA Q8_0 promotion on this hardware/model/context until
different evidence is measured.

## What the comparison does not establish

- It does not prove semantic correctness or task accuracy.
- It does not cover all prompts, languages, temperatures or sampling modes.
- It uses greedy decoding and a fixed short output budget.
- Text similarity is lexical; R6 does not infer meaning from it.
- A passing result at one context or backend does not generalize to another.

The gate is intentionally conservative. Missing evidence blocks selection and
promotion rather than assuming safety.
