# Independent Performance Calibration

## Command paths

Calibration is selected by onboarding mode, not by a quality test:

```sh
# Quick, one context
ramforge onboard MODEL.gguf --mode calibration-only --level quick

# Extended, bounded contexts
ramforge onboard MODEL.gguf --mode calibration-only --level extended --max-contexts 2

# Both quality and calibration
ramforge onboard MODEL.gguf --mode full
```

`--level smoke` (8 tokens, one run) is the cheapest path; `quick`/`microbenchmark`
uses three runs and one warmup; `extended` uses three runs and up to four contexts.

## Quick calibration

- one model load/benchmark path;
- bounded prompt and generated tokens;
- records exact model/hardware/runtime/workload identity;
- provenance and conditions preserved;
- one observation is low confidence, never a complete profile.

## Extended calibration

Current implementation:

- starts at the requested context;
- doubles up to `--max-contexts` (maximum 4), the model maximum, and 8192;
- performs a bounded onboarding/calibration per context;
- respects `--max-minutes` between contexts;
- persists each successful context as a separate record;
- reuses existing evidence where exact/fresh.

This is a meaningful multi-context sweep, not a Cartesian product.

Observed: Qwen2.5-1.5B CPU extended at 256 and 512 contexts produced two records
in about 11 s.

## Failure history

`CalibrationRunRecord` stores completed, failed, skipped, unsupported and
insufficient attempts separately from `PerformanceRecord`. A failed attempt:

- does not insert a measurement;
- does not erase previous measurements;
- remains visible in registry history.

## Quality independence

Calibration does not create a quality claim. A fresh calibration-only store
reports `quality: not-requested` and zero quality runs. The planner must still
treat quality as unknown unless the user supplied a quality requirement that
allows unknown quality.

## Budgets

- max experiments;
- max runs per experiment;
- max minutes;
- max contexts;
- model-load attempts (one per context);
- token budget per scenario.

No unrestricted Cartesian product is attempted. Calibration does not claim to
find a globally optimal configuration.
