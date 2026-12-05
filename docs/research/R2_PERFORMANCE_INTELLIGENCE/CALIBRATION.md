# Calibration and Active Experiment Selection

## Principle

Calibration buys information. It is not a full matrix sweep. R2 provides a
bounded, deterministic selection over candidate configurations and refuses to
start an unbounded campaign.

## Workflow

1. Inspect model metadata and machine profile.
2. Load the persistent store.
3. Build candidate identities (CPU, requested GPU placement, half placement).
4. Predict each candidate's decisive metric.
5. Rank by uncertainty and missing evidence.
6. Enforce experiment, run, and time budgets.
7. Execute through the existing benchmark path.
8. Validate the measurement (provenance, interruption, plausibility).
9. Compare free output against the baseline; reject a quality regression.
10. Persist the record, hardware profile, conditions and quality evidence.
11. Re-run prediction validation on the updated store.

## Selection score

`propose_experiments` computes:

```text
priority = 10000 − confidence_bps
         + 2000 if no compatible observation
         + 1000 if fewer than three observations
         + 500  if similarity < 8000
         + 500  if extrapolation is not none
```

This is a heuristic, not a value-of-information optimum. It is deterministic and
inspectable. Candidates below `min_priority_bps` are skipped.

Deduplication is by exact identity key. The same configuration is never proposed
twice.

## Budgets

`CalibrationBudget`:

- `max_experiments` (1–32, default 3);
- `max_runs_per_experiment` (1–10, default 3);
- `max_total_minutes` (default 20);
- `max_contexts_per_target` (default 2);
- `min_priority_bps` (default 2,000).

Estimated minutes use a conservative model (load + run count + context factor).
These are planning values, not measurements. A proposal that would exceed the
time or count budget is skipped with an explicit reason.

## CLI

```sh
ramforge calibration-advise MODEL.gguf \
  --context 512 --threads 4 \
  --performance-profile profiles.json \
  --objective throughput \
  --max-experiments 3 --max-minutes 15
```

Output includes priority, predicted confidence, estimated minutes, context,
thread count and reasons.

## What calibration does not do

- It does not explore every thread count or every GPU layer; it ranks a supplied
  candidate set.
- It does not use a Gaussian process or expected-improvement calculation yet.
- It does not automatically execute experiments; `adaptive-calibrate` remains the
  execution command.
- It does not download models or datasets.
- It does not silently relax a quality gate to fill the budget.

## Observed example

On the merged CPU/CUDA/Vulkan store, a CPU candidate at context 512 with four
available CPU observations received `priority=2200`, `confidence=7800`, two
estimated minutes. The exact 256-token configuration was already observed; the
unseen 512-token context was more informative. With only one candidate and a
minimum priority of 2,000, the proposal was retained. This is a small example,
not a claim of optimal experiment design.
