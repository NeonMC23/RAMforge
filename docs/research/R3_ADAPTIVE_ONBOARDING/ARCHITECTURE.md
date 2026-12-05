# R3 Architecture

## End-to-end lifecycle

```text
MachineProfile / HardwareProfile
          │
          ▼
  HardwareState validation
  static | software | dynamic | measured
          │
          ▼
  ModelIntelligence
  artifact identity + structure + tasks + modalities
          │
          ▼
  Runtime target (PerformanceIdentity)
  backend/device/threads/layers/context/KV/workload
          │
          ▼
  OnboardingRegistry / PerformanceProfileStore
  records + hardware profiles + model profiles + calibration runs
          │
          ▼
  OnboardingPolicy
  reuse-exact | reuse-compatible | calibrate | skip | abstain
          │
          ▼
  CalibrationAdapter + bounded workload
          │
          ▼
  CalibrationExecutor (CLI: existing benchmark path)
          │
          ▼
  PerformanceRecord + quality/provenance + CalibrationRunRecord
          │
          ▼
  R2 Predictor / quality gates / planner
```

## Component boundaries

### `intelligence/` (R2, extended)

Owns performance identity, compatibility, envelopes, prediction, quality and
planning. R3 adds only a default policy that prevents cross-model evidence from
being used silently.

### `onboarding/hardware.rs`

Classifies hardware facts and validates freshness. It does not probe hardware;
the CLI supplies a freshly collected `HardwareProfile`.

### `onboarding/model.rs`

Reads GGUF metadata through `ramforge_core::GgufModel`. It does not execute the
model and does not infer support from a filename. Task classification is
separate from architecture classification.

### `onboarding/adapter.rs`

Describes calibration procedures and their availability. The text adapter is
executable. Speech, image and embedding adapters are registered descriptors with
explicit unsupported/not-implemented status.

### `onboarding/policy.rs`

Chooses the smallest useful action. Exact fresh evidence wins; compatible
evidence may be reused above a confidence threshold; otherwise a bounded
calibration is selected if an adapter exists and the budget permits. Unsupported
models are skipped, ambiguous models abstain.

### `onboarding/lifecycle.rs`

Orchestrates registration, decision, optional execution, persistence and
prediction. It accepts a `CalibrationExecutor` trait so tests can inject
deterministic outcomes without running native inference.

### `onboarding/registry.rs`

A view over `PerformanceProfileStore`. It does not create a second database. It
summarizes models, records, calibration runs and stale evidence, explains
compatibility, and merges stores for import.

### CLI

`CliCalibrationExecutor` implements the trait using the existing
`RuntimePlan` + `run_benchmark` path. It builds the same identity the planner
will use, so a persisted calibration can be reused exactly.

## Data contracts

### Model identity

`ArtifactIdentity`:

- fingerprint: bounded GGUF header sample + exact file size (FNV-1a);
- method string stating it is non-cryptographic;
- file bytes, architecture, quantization;
- completeness flag.

A missing fingerprint prevents exact onboarding. The model remains inspectable.

### Calibration run

`CalibrationRunRecord` records completed, skipped, unsupported, insufficient and
failed attempts. A failed or skipped run has no measurement reference and is not
a performance record.

### Reuse

The policy counts compatible records only for the same model fingerprint. It
uses `assess_compatibility_with_hardware` so a similar machine profile can
reduce confidence rather than discard history. Exact reuse additionally requires
freshness and measurement quality.

## Relationship to R2

- R2 `PerformanceProfileStore` remains the measurement database.
- R2 `PerformanceRecord` remains the measurement type.
- R2 `Predictor` remains the estimator.
- R2 `QualityReport` remains the free-output gate.
- R3 adds model profiles, calibration attempts, onboarding policy and CLI
  lifecycle; it does not replace R2 records or prediction.

## Safety

- No direct llama.cpp/forge-sys FFI in RAMforge.
- Calibration runs through the existing execution path and forgeCORE.
- No model is applied automatically.
- Structural-only onboarding and `--no-calibrate` never load the model.
- A failed calibration leaves previous records untouched.
- A skipped calibration is distinguishable from a failed load.
- Dynamic RAM/VRAM is always marked for refresh before planning.
