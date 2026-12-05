# Quality Evidence

## Statuses

- `not-requested` — no quality test was requested.
- `not-evaluated` — requested but no attempt ran (for example budget exhausted).
- `passed` — objective check passed for the listed scenario/configuration.
- `failed` — objective check or length constraint failed.
- `inconclusive` — execution succeeded but no objective criterion, fallback
  situation, non-determinism or runtime uncertainty.
- `prompt-incompatible` — immediate EOS or incompatible prompt.
- `unsupported` — model/task/runtime cannot execute the scenario.

These are not collapsed into a boolean.

## R2 integration

The validation layer reuses R2's `evaluate_quality` for repeated-run comparisons
(exact token identity, common prefix, token/text similarity, stop reason,
determinism). It does not duplicate the evaluator.

Scenario-specific objective checks are applied first. A non-empty manual output
without an expected answer is `inconclusive`, not `passed`.

## Scope

A `QualityRunRecord` stores:

- model fingerprint;
- hardware fingerprint;
- runtime key and context;
- suite id/version and mode;
- start/finish timestamps;
- aggregate status;
- scenario results with prompt, expected check, token budget, runs,
  temperature, attempts, outcomes, stop reasons, output metadata, evaluation
  method, checks and limitations.

A result is not a certification of another prompt, context, task or model.

## Separation from performance

- Quality runs are stored in `ValidationRegistry`, not `PerformanceRecord`.
- A quality-only run creates zero measurement records (demonstrated).
- A calibration-only run creates no quality claim; a fresh store reports
  `not-requested` (demonstrated).
- Full mode stores both independently.
- The planner's quality policy still treats unknown quality as unknown.

## Limits

- Lexical checks do not prove factual or semantic correctness.
- The smoke prompt is short and bounded.
- One prompt/suite is not a general benchmark.
- Timeout metadata is not preemptive.
- No semantic embedding or judge model is used.
