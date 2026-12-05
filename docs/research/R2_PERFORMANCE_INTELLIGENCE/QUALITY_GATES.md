# Free-Output Quality Gates

## Why free output

Teacher-forced replay times a fixed continuation; it can miss a model that
degrades when it chooses its own next token. R2 compares free-running outputs
from identical prompts and greedy settings.

`BenchmarkRun` now retains:
- `output_token_ids` (already present);
- `output_text` (new in benchmark schema 22).

The evaluator does not call generation again.

## Metrics

`OutputComparison::compare` reports:

- exact token identity;
- common token prefix length;
- positional token agreement (shorter length as denominator);
- token-level normalised Levenshtein similarity;
- character-level text similarity when text is retained;
- stop-reason match;
- length delta.

`QualityReport` aggregates:

- exact matches / prompts;
- mean token agreement and edit similarity;
- mean text similarity;
- worst edit similarity;
- stop-reason matches;
- maximum absolute length delta;
- baseline and candidate determinism (all repeated runs identical);
- reasons and limitations.

## Determinism

Determinism is measured, not assumed. If repeated greedy runs differ on either
side, the gate returns `insufficient-evidence`; it does not certify a moving
target. A non-deterministic backend must first be stabilised or evaluated with a
different protocol.

## Classifications

| Status | Meaning | Acceptable when |
|---|---|---|
| `exact-validated` | identical tokens for every compared run | always |
| `quality-validated` | thresholds passed but tokens differ | `--allow-similar` or `SimilarAllowed` |
| `regression-detected` | a threshold failed | never |
| `insufficient-evidence` | too few prompts, or nondeterministic | never |
| `not-evaluated` | no quality run | never unless requirement is `none` |

Default thresholds:

- token agreement ≥8,500 bps;
- token edit similarity ≥8,500 bps;
- text similarity ≥8,500 bps when available;
- length delta ≤20% of baseline;
- determinism required;
- stop-reason match optional;
- exact identity optional.

`QualityGateConfig::strict()` requires exact identity.

## What "validated" does not mean

- Exact token identity is strong evidence for one prompt set, not general
  behavioural equivalence.
- Similarity is lexical. It does not measure reasoning, factuality, instruction
  adherence, safety or semantic equivalence.
- A short 16-token generation is a narrow sample.
- Cross-backend divergence can be numerically legitimate; the gate detects it,
  it does not by itself prove one backend is "wrong".

## Measured examples

Model: Qwen2.5-1.5B-Instruct Q4_0, prompt `The capital of France is`, 16 greedy
tokens, three runs each.

| Baseline | Candidate | Status | Token agreement | Edit similarity | Text similarity |
|---|---|---|---|---:|---:|---:|
| CPU 4 threads | CPU 8 threads | exact-validated | 10,000 | 10,000 | 10,000 |
| CPU | Vulkan full offload | exact-validated | 10,000 | 10,000 | 10,000 |
| CPU | CUDA full offload | regression-detected | 5,000 | 6,250 | 6,622 |
| CUDA | Vulkan full offload | regression-detected | 5,000 | 6,250 | 6,622 |

The CUDA output shares an 8-token prefix with CPU/Vulkan, then diverges. This is a
real cross-backend numerical divergence, not a harness artifact: each backend was
deterministic across its own three runs. It is exactly why an optimization cannot
be assumed quality-preserving merely because it is faster.

## Integration with planning and calibration

- `PlanCandidateRequest` accepts an optional `QualityReport`.
- `intelligence-plan --quality similar|exact --quality-report map.json` rejects a
  candidate whose gate failed.
- `adaptive-calibrate` compares each candidate against the baseline free output
  and marks a regression as a rejected experiment; the candidate cannot win
  selection.
- Persisted `PerformanceRecord.quality` carries the status and counts.

## Limitations

- One prompt per benchmark invocation; multi-prompt categories are not yet a
  first-class evaluation set.
- No logprob/perplexity capture; the sampler discards the distribution.
- No semantic or task metric; adding one requires a local dataset and an explicit
  evaluator identity.
- Stochastic sampling is not seeded. Comparisons are greedy by construction;
  stochastic quality evaluation is out of scope for this milestone.
- Text similarity is capped at 4,096 characters per output.
