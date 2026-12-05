# User Control and Validation Modes

## Four explicit modes

| Mode | Quality test | Performance calibration |
|---|---|---|
| `none` (default) | no | no |
| `quality-only` | yes | no |
| `calibration-only` | no | yes |
| `full` | yes | yes |

`ValidationMode` is a single enum. The code does not use scattered booleans.

## Default onboarding

`ramforge onboard MODEL.gguf` performs:

1. machine profile collection;
2. hardware validation;
3. model inspection and task/modality classification;
4. shard-aware fast identity;
5. runtime target identity;
6. registry lookup and model/hardware registration;
7. reuse/skip decision;
8. report of existing performance and quality evidence.

It does **not**:

- generate text;
- run a benchmark;
- create a performance record;
- create a quality claim.

Measured default overhead on the validation machine: **0.157 s**, versus ~2.8 s
for a quality suite and ~1.2 s for a smoke calibration.

## Independence

- `onboard --mode quality-only` never calls the calibration executor.
- `onboard --mode calibration-only` never selects or executes a quality scenario.
- `test` never calibrates.
- A calibration-only fresh store reports `quality: not-requested`.
- A quality-only fresh store reports zero performance records.
- `full` runs both, and its report carries both outcomes.

## Existing evidence

Default onboarding may report existing performance/quality evidence and reuse it
for informational/planning purposes. It does not execute because of that
evidence.

`ramforge evidence MODEL.gguf --performance-profile PATH` is the explicit,
zero-execution inspection command. `ramforge run ... --evidence
--performance-profile PATH` prints the same evidence before an ordinary run,
then proceeds. Without `--evidence`, ordinary run behavior is unchanged.

## Recommendations

- `evidence` prints explicit recommendations for missing evidence
  (`onboard --mode calibration-only`, `test --automatic`).
- No recommendation is executed automatically.
- No automatic calibration or testing is enabled by default.

## Budgets

- test: max scenarios, attempts per scenario, total generated tokens, minutes;
- calibration: mode, level, max experiments, max contexts, max minutes;
- scenario: token budget, timeout metadata, run count, output length bounds;
- store: bounded scenarios, suites, quality runs, records and file size.

A timeout is recorded in scenarios but is not currently enforced by preempting a
running synchronous generation. This is documented in the quality-run
limitations.

## Explicit non-behavior

- No implicit benchmark after importing a model.
- No implicit prompt after onboarding.
- No silent prompt rewrite after immediate EOS.
- No unbounded fallback loop.
- No expansion of a requested budget.
- No automatic plan application.
