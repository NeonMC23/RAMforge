# R2 — Performance Intelligence and Predictive Runtime Planning

## Mission

R1 established that RAMforge should not become a benchmark runner with a lookup
table. R2 builds the foundation of a persistent performance intelligence system:
it records *what was measured and how*, represents the observed performance
envelope, predicts configurations that were not measured, states how much the
prediction should be trusted, refuses to guess when evidence is missing, gates
optimizations on free-generated output, and selects an execution strategy for an
explicit objective and constraints.

The implementation is Rust-first, deterministic, and integrated with the
existing profiling, benchmark, adaptive-planning, and forgeCORE/llama.cpp
execution boundaries.

## Scope of this milestone

Implemented:

- Measurement provenance, dynamic conditions, quality evidence, bounded
  persistence, corruption quarantine, and pruning.
- Hardware-profile retention for partial compatibility across similar machines.
- Compatibility classification (exact, same configuration, same model/hardware,
  same architecture/hardware, same hardware, incompatible).
- Multidimensional empirical envelopes with distributions and reliability.
- Analytical resource/feasibility estimates plus weighted empirical prediction.
- Metric-specific confidence, extrapolation detection, and explicit abstention.
- Leave-one-out validation with absolute/relative error, bias, interval
  coverage and a simple global-median baseline.
- Free-output quality evaluation and gate classifications.
- Objective-aware planning over predictions, constraints, quality and
  confidence, with explanations and calibration recommendations.
- Bounded, deterministic experiment selection.
- CLI commands `forecast`, `quality-compare`, `intelligence-plan`,
  `calibration-advise`.
- Real CPU, CUDA and Vulkan measurements on the available RTX 3050 Laptop.

Not claimed:

- A learned model replaces interpolation only after enough data exists; R2 uses
  weighted empirical interpolation, not a neural predictor.
- Quality similarity is lexical. Semantic equivalence and task accuracy are not
  measured.
- Cross-machine transfer is limited to stored hardware profiles; it is not a
  universal performance model.
- No model, dataset, driver, package, or system setting was downloaded or
  changed.

## Navigation

| Document | Contents |
|---|---|
| [ARCHITECTURE.md](ARCHITECTURE.md) | Components, data flow, integration points |
| [PERFORMANCE_IDENTITY.md](PERFORMANCE_IDENTITY.md) | Identity, provenance, compatibility |
| [PERFORMANCE_ENVELOPES.md](PERFORMANCE_ENVELOPES.md) | Distributions and resource envelopes |
| [PREDICTION_ENGINE.md](PREDICTION_ENGINE.md) | Analytical/empirical prediction, confidence, abstention, validation |
| [QUALITY_GATES.md](QUALITY_GATES.md) | Free-output evaluation and classifications |
| [CALIBRATION.md](CALIBRATION.md) | Workflow, experiment selection, budgets |
| [ADAPTIVE_PLANNING.md](ADAPTIVE_PLANNING.md) | Objectives, constraints, selection, explanations |
| [BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md) | Actual measurements and methodology |
| [OPEN_QUESTIONS.md](OPEN_QUESTIONS.md) | Remaining scientific and engineering questions |
| [R2_FINAL_REPORT.md](R2_FINAL_REPORT.md) | Completion report |

## Code map

- `crates/ramforge-runtime/src/intelligence/identity.rs`
- `.../envelope.rs`
- `.../predict.rs`
- `.../quality.rs`
- `.../planner.rs`
- `.../active_calibration.rs`
- `crates/ramforge-runtime/src/profiling.rs` (extended store)
- `crates/ramforge-runtime/src/benchmark_runner.rs` (free-output retention)
- `crates/ramforge-cli/src/main.rs` (four new commands)
- `crates/ramforge-runtime/tests/intelligence_pipeline.rs`

## Quick start

```sh
export FORGE_LLAMA_DIR=/path/to/native
export LD_LIBRARY_PATH="$FORGE_LLAMA_DIR/build/bin:${LD_LIBRARY_PATH:-}"
cargo build -p ramforge-cli

# Measure and persist evidence
ramforge benchmark MODEL.gguf --device cpu --context 256 --max-tokens 16 \
  --runs 3 --performance-profile ~/.ramforge/profiles.json --json

# Predict an unmeasured context
ramforge forecast MODEL.gguf --context 512 --threads 4 \
  --performance-profile ~/.ramforge/profiles.json

# Compare free output from two measured configurations
ramforge quality-compare baseline.json candidate.json --allow-similar

# Objective-aware plan and calibration advice
ramforge intelligence-plan MODEL.gguf --context 256 --threads 4 \
  --performance-profile ~/.ramforge/profiles.json --objective throughput
ramforge calibration-advise MODEL.gguf --context 512 --threads 4 \
  --performance-profile ~/.ramforge/profiles.json --objective throughput
```

Predictions are estimates, never measurements. When the engine cannot support a
prediction it returns an abstention reason and recommends calibration.
