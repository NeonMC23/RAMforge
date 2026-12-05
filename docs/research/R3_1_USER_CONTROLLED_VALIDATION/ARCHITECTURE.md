# Architecture

## New module

`crates/ramforge-runtime/src/validation/`

| File | Responsibility |
|---|---|
| `mode.rs` | `ValidationMode`: none, quality-only, calibration-only, full |
| `generation.rs` | generation outcome classification |
| `scenario.rs` | scenario definitions, built-ins, manual scenarios, automatic selection |
| `quality_run.rs` | per-attempt/per-scenario/aggregate quality evidence |
| `runner.rs` | bounded suite execution and fallback |
| `registry.rs` | persistent scenarios, suites and quality runs |

R3 onboarding remains in `crates/ramforge-runtime/src/onboarding/` and now
carries a validation mode and quality-status summary.

## Data flow

```text
ModelIntelligence + HardwareState + PerformanceIdentity
                         │
                         ▼
                ValidationMode policy
          none / quality-only / calibration-only / full
             │                              │
             ▼                              ▼
      quality scenarios              onboarding policy
      (built-in/manual/suite)        (reuse/calibrate/skip)
             │                              │
             ▼                              ▼
      QualityExecutor               CalibrationExecutor
      (run_benchmark)               (run_benchmark)
             │                              │
             ▼                              ▼
      QualityRunRecord              PerformanceRecord + CalibrationRunRecord
             │                              │
             └──────────────┬───────────────┘
                            ▼
                 PerformanceProfileStore
        records | hardware | models | calibration runs | validation
```

## Domain separation

- **Scenario definition** is not evidence.
- **Quality attempt** is one generation execution and its objective checks.
- **Scenario result** aggregates attempts, including fallback.
- **Quality run** aggregates scenarios and is scoped to model/runtime/suite.
- **Calibration run** records an attempt, including failure/skip.
- **Performance record** is a valid measurement.
- **Quality status** is never inferred from a performance record.
- **Performance prediction** never implies quality validation.

## Execution

`QualityExecutor` and `CalibrationExecutor` are traits. The CLI implements both
with the existing `RuntimePlan` + `run_benchmark` path through forgeCORE. Mock
executors exercise deterministic lifecycle tests without native inference.

`run_benchmark` creates a fresh context per invocation, uses greedy sampling for
tests, and returns output tokens/text plus resource telemetry.

## Policy integration

`OnboardingBudget` now contains `mode: ValidationMode` (default `None`).

- If the mode does not include calibration, the onboarding policy returns a
  reuse/skip decision and never executes a benchmark.
- If the mode includes calibration, the existing reuse-or-calibrate policy runs.
- Quality execution is orchestrated independently by the CLI and persisted in
  the validation domain.

This keeps quality and performance failure handling separate.

## Persistence

`PerformanceProfileStore` gains:

```rust
#[serde(default)]
pub validation: ValidationRegistry,
```

`ValidationRegistry` is versioned and owns:

- user scenarios;
- user suites;
- quality runs.

Built-in scenarios and suites are code, not stored duplicates. The same JSON
file remains the export/import unit.

## Boundaries

- No direct llama.cpp/forge-sys FFI in RAMforge.
- All generation/benchmarking uses the existing forgeCORE-backed execution.
- No model, dataset, package or driver is downloaded or installed.
- No prompt is executable code.
- No scenario can request an unbounded budget.
- No plan is applied automatically.
