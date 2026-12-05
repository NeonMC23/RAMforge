# Execution Integration

## Onboarding before execution

`ramforge onboard` performs:

1. collect a fresh machine profile;
2. validate hardware state (static/software/dynamic);
3. inspect the exact GGUF artifact;
4. classify tasks and modalities;
5. resolve a target `PerformanceIdentity` from the requested device, GPU layers,
   threads, context, batch, KV types and runtime plan;
6. load the persistent registry;
7. decide reuse / calibrate / skip / abstain;
8. execute a bounded calibration if selected;
9. persist the measurement and calibration run;
10. produce R2 predictions for the target.

## Prediction

The onboarding report contains predictions for:

- feasibility;
- peak RAM;
- peak VRAM;
- decode throughput;
- TTFT;
- generation latency.

The predictor is the R2 `Predictor`. It now refuses cross-model evidence by
default, so a new model's prediction cannot be silently borrowed from an
unrelated benchmark model. Same-model partial hardware evidence is still usable
with reduced confidence.

A first calibration produces a low-confidence prediction (one observation). A
second encounter with exact evidence reports the measured value and a narrower
interval. The system does not pretend that one run is high confidence.

## Execution planning

The CLI `intelligence-plan` remains the objective-aware planner. Onboarding and
planning share the same persistence and predictor:

- onboarding creates records;
- `forecast` reads them;
- `intelligence-plan` ranks candidate identities;
- `quality-compare` evaluates free output;
- `adaptive-calibrate` can still run broader candidate sweeps.

The onboarding command does not apply a plan or change execution defaults. The
existing adaptive-plan confirmation semantics are preserved.

## Reuse path

When a target identity matches a fresh record exactly, `onboard`:

- does not load the model;
- does not run a benchmark;
- records a `completed` calibration run with the existing measurement key;
- returns the measured prediction.

Observed on the RTX 3050 system: 3.19 s first encounter, 0.15 s exact reuse for
Qwen2.5-1.5B CPU microbenchmark.

## Failure and skip path

- **Unsupported runtime** (Whisper, Idol): skip, no model load, no record,
  `unsupported-runtime` history entry.
- **Unknown task** (phonon): abstain, `insufficient-inputs`.
- **Calibration failure** (SmolLM2 produced zero tokens before EOS): failed
  history entry, no record, existing records untouched.
- **Calibration disabled**: reuse compatible evidence if available, otherwise
  skip.
- **Structural budget**: inspect only, no execution.

In every case the model profile is inspectable and the registry remains valid.

## Quality

The onboarding executor currently records a smoke output check ("Paris" present
or not) in notes. It does not claim semantic quality. Full free-output quality
comparison remains the R2 `quality-compare` / adaptive-calibration path.

## What is not integrated

- Automatic execution using an unconfirmed plan.
- Automatic calibration during normal `run`/`benchmark`; onboarding is explicit.
- Multi-context extended sweep.
- Non-text execution adapters.
- Online telemetry-driven registry updates.
