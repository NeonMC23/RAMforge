# R3 — Adaptive Hardware and Model Onboarding

> **R3.1 update:** default onboarding no longer calibrates. Validation modes
> (`none`, `quality-only`, `calibration-only`, `full`) and independent quality
> testing are documented in `docs/research/R3_1_USER_CONTROLLED_VALIDATION/`.
> The R3 material remains useful for inspection, registration and evidence
> reuse; its automatic-calibration examples require an explicit mode now.

## Mission

R3 turns RAMforge from a system that can measure one benchmark model into a
system that can onboard an arbitrary local model:

1. validate the current hardware state;
2. inspect the exact model artifact;
3. classify its task and modalities;
4. identify a viable runtime configuration and calibration adapter;
5. query the persistent registry;
6. reuse valid evidence or perform a bounded calibration;
7. persist the measurement with full provenance;
8. feed the result into prediction and execution planning;
9. reuse it on the next encounter.

The onboarding lifecycle is implemented as `ramforge_runtime::onboarding` and
exposed through `ramforge onboard` and `ramforge profiles`.

## Scope and status

Implemented:

- hardware-state validation with static/software/dynamic/measured categories;
- model intelligence: bounded artifact identity, structure, task and modality
  classification from GGUF metadata;
- runtime identity through the existing `PerformanceIdentity`;
- modality-aware adapter registry with explicit unsupported/not-applicable/
  insufficient-input states;
- progressive calibration levels 0–3;
- bounded calibration policy and budget;
- persistent model profiles and calibration-run history in the existing R2
  store;
- registry summary, compatibility explanations, export/import/prune;
- orchestration lifecycle with reuse, calibration, failure and skip paths;
- CLI `onboard` and `profiles`;
- real CPU and CUDA validation with Qwen2.5 models, plus explicit Whisper,
  Idol, phonon and failed-calibration cases;
- tests for the lifecycle, compatibility, registry and backward compatibility.

Not implemented:

- executing non-text adapters (Whisper/Idol/embedding) in the current runtime;
- multi-prompt or semantic quality suites;
- shard-count capture in `ModelIntelligence` (the loaded `GgufModel` does not
  carry it);
- NUMA/PCIe topology;
- automatic unconfirmed execution-plan application.

## Navigation

| Document | Contents |
|---|---|
| [ARCHITECTURE.md](ARCHITECTURE.md) | End-to-end pipeline and component boundaries |
| [HARDWARE_DISCOVERY.md](HARDWARE_DISCOVERY.md) | Inventories, freshness, dynamic refresh |
| [MODEL_INTELLIGENCE.md](MODEL_INTELLIGENCE.md) | Identity, structure, task/modality classification |
| [CALIBRATION_ADAPTERS.md](CALIBRATION_ADAPTERS.md) | Levels, adapters, budgets, skip states |
| [REGISTRY.md](REGISTRY.md) | Persistence, reuse, invalidation, management |
| [EXECUTION_INTEGRATION.md](EXECUTION_INTEGRATION.md) | Prediction, planning and failure fallback |
| [REAL_VALIDATION.md](REAL_VALIDATION.md) | Actual models, commands, measurements, reuse |
| [TESTING.md](TESTING.md) | Test commands and coverage |
| [LIMITATIONS.md](LIMITATIONS.md) | Gaps and unvalidated assumptions |
| [R3_FINAL_REPORT.md](R3_FINAL_REPORT.md) | Completion report |

## Quick start

```sh
export FORGE_LLAMA_DIR=/path/to/native
export LD_LIBRARY_PATH="$FORGE_LLAMA_DIR/build/bin:${LD_LIBRARY_PATH:-}"
cargo build -p ramforge-cli

# Structural inspection only
ramforge onboard MODEL.gguf --level structural --performance-profile profiles.json

# First encounter: bounded calibration and persistence
ramforge onboard MODEL.gguf --device cpu --context 256 --threads 4 \
  --level microbenchmark --performance-profile profiles.json

# Second encounter: expected exact reuse without model execution
ramforge onboard MODEL.gguf --device cpu --context 256 --threads 4 \
  --level microbenchmark --performance-profile profiles.json

# Registry inspection and lifecycle
ramforge profiles --performance-profile profiles.json
ramforge profiles --performance-profile profiles.json --export exported.json
ramforge profiles --performance-profile profiles.json --import other.json
ramforge profiles --performance-profile profiles.json --prune --max-age-days 180
```

Predictions are estimates. A skipped calibration is not a failed model. A failed
calibration does not invalidate a valid model profile or older records.
