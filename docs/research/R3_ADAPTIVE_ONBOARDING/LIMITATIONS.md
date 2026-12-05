# Known Limitations

## Implemented and validated

- Hardware state validation with static/software/dynamic classes.
- Exact model fingerprint and structural inspection.
- Task/modality classification for Qwen, Llama, Whisper, Idol and unknown models.
- Text onboarding on CPU and CUDA.
- Exact reuse without model load.
- Different-model isolation.
- Explicit skip for unsupported/unknown models.
- Calibration-failure preservation.
- Persistent model profiles, calibration history and pruning/import/export.
- R2 store backward compatibility.

## Implemented but insufficiently validated

- **Partial hardware transfer.** The similarity logic and unit test exist, but no
  second physical machine was available. The real cross-hardware result is CPU
  vs CUDA on the same machine, which is an execution-environment mismatch, not a
  different host.
- **Calibration quality for non-text tasks.** Adapters are registered, but none
  executed because the runtime does not support Whisper/Idol and no embedding
  model was run.
- **Smoke prompt universality.** SmolLM2 failed the fixed "capital of France"
  prompt (EOS before any token). The failure is handled correctly, but the
  adapter has no prompt-selection policy per model family.
- **Prediction after one calibration.** Confidence is low by design; the system
  does not claim accuracy from one measurement.
- **Registry pruning policy.** The command works, but no long-term retention
  experiment was run.

## Partially implemented

- **Shard count.** `ArtifactIdentity.shard_count` is always 1 because
  `GgufModel` does not expose the model-set shard count. The 7B model is
  multi-shard in the filesystem but reported as one merged artifact.
- **Extended level.** Level 3 uses more tokens but does not yet sweep contexts,
  batch sizes or output lengths.
- **Non-text adapters.** Descriptors and explicit statuses exist; execution does
  not.
- **Quality.** Onboarding records a smoke output check, not a quality gate.
  Free-output comparison remains the separate R2 `quality-compare` path.
- **Runtime identity.** It reuses `PerformanceIdentity`; there is no separate
  human-facing runtime-identity object beyond the workload/plan fields.
- **Hardware freshness.** The CLI collects fresh data each invocation, but there
  is no incremental refresh API that updates only dynamic fields.

## Designed but deferred

- Multi-prompt quality suite and semantic/task metrics.
- Audio/image fixtures and adapters.
- Automatic onboarding during `run`/`benchmark`.
- Active calibration across several contexts in one command.
- Calibrated probabilistic confidence.
- Continuous online telemetry updates.
- NUMA/PCIe topology and cross-vendor GPU transfer.

## Unsupported

- Executing Whisper, Idol, or other non-text architectures in the current runtime.
- Claiming semantic equivalence from lexical/token similarity.
- Treating a model with an unknown architecture as text generation.
- Cryptographic artifact verification (the fingerprint is bounded and
  non-cryptographic).
- Applying an unconfirmed execution plan automatically.
- Downloading models, datasets, or missing runtime dependencies.

## Explicit non-claims

- No cross-model performance reuse without an explicit opt-in.
- No claim that one CPU/CUDA measurement predicts all Qwen models.
- No claim that the fixed smoke prompt is a task benchmark.
- No claim that a skipped calibration means the model cannot run.
- No claim that the current registry is complete for a machine after one model.
