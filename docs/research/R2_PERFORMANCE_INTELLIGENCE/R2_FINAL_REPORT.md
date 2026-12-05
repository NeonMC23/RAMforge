# R2 Final Report — Performance Intelligence and Predictive Runtime Planning

## A. Executive summary

R2 delivers a working vertical performance-intelligence pipeline:

- measurements carry provenance, method, aggregation, raw runs, dynamic
  conditions and optional quality evidence;
- a bounded, versioned, corruption-aware profile store persists knowledge and
  retains hardware profiles for partial compatibility;
- compatibility is classified in six tiers instead of a single opaque hash;
- multidimensional envelopes expose distributions and reliability;
- a predictor combines analytical resource accounting with weighted empirical
  interpolation and refuses to guess without evidence;
- confidence is metric-specific and includes sample count, variance, staleness,
  compatibility and extrapolation;
- leave-one-out validation reports MAE, MAPE, bias, interval coverage and a
  global-median baseline;
- free-output quality gates compare exact tokens, similarity and determinism,
  and can reject a faster candidate;
- an objective-aware planner consumes predictions, constraints, confidence and
  quality, explains its choice and recommends calibration;
- bounded active calibration ranks the most uncertain useful configurations;
- four CLI commands expose prediction, quality comparison, planning and
  calibration advice;
- real CPU, CUDA and Vulkan measurements were collected on the available
  RTX 3050 laptop, including a genuine cross-backend output divergence.

What is complete versus partial is listed in section L. The main scientific
result is not a speed number: it is that RAMforge can state what it measured,
what it predicts, how reliable the prediction is, and when it should refuse.

## B. Repository state

Initial state at campaign start:

| Repository | HEAD | Branch | Status |
|---|---|---|---|
| Root `forge` | `1ff9cdac069e4f77f102cda996f8867256e66dc5` | `main` | one intentionally untracked `RAMforge/docs/research/` |
| RAMforge | `99d6b103e478ce3946cffda41eb91823d4a8dee8` | `main` | clean |
| forgeCORE | `a58f8d73481cde3aff0ea6e000ee1df695db17f5` | `main` | clean |
| Native llama.cpp | `7fe450e19305b828c199d602c23a8337aaa1f03b` | protected checkout | 12 pre-existing modified files; not touched |

R2 commits (RAMforge only):

- `50a885f` — performance-intelligence implementation, tests, CLI and handoff
  documentation;
- this research dossier — committed separately;
- the final pushed HEAD is reported in the delivery response.

No force-push, history rewrite, branch deletion, remote change or destructive
reset was performed. No commit was made to root `forge` or forgeCORE. The native
pin and protected checkout were not modified.

## C. Architecture

New runtime module: `crates/ramforge-runtime/src/intelligence/`

| File | Responsibility |
|---|---|
| `identity.rs` | compatibility tiers, identity similarity, hardware-profile similarity |
| `envelope.rs` | grouping, distributions, resource envelopes |
| `predict.rs` | analytical/empirical prediction, confidence, abstention, validation |
| `quality.rs` | free-output comparison and gate classification |
| `planner.rs` | objectives, constraints, candidate evaluation, explanations |
| `active_calibration.rs` | bounded experiment ranking |
| `mod.rs` | public exports |

Extended existing files:

- `profiling.rs`: provenance, conditions, raw runs, quality evidence, measurement
  quality score, bounded store, hardware-profile registry, prune, corruption
  quarantine, stronger validation, key includes max tokens/RAM budget.
- `benchmark_runner.rs`: retains `output_text`; benchmark schema 22.
- `lib.rs`: exports.
- `adaptive/{capability,environment}.rs`: test fixtures updated for new record
  fields.
- `crates/ramforge-cli/src/main.rs`: `forecast`, `quality-compare`,
  `intelligence-plan`, `calibration-advise`; adaptive calibration quality gate.

Data flow:

```text
benchmark → BenchmarkReport (output tokens/text, metrics, telemetry)
          → PerformanceIdentity + PerformanceRecord (provenance/conditions/quality)
          → PerformanceProfileStore (JSON, bounded)
          → EnvelopeIndex / Predictor
          → QualityReport → IntelligencePlan → existing adaptive execution
```

## D. Performance intelligence

### Identity and compatibility

Six tiers: exact, same-configuration, same-model-hardware,
same-architecture-hardware, same-hardware, incompatible. Similarity is weighted
and explicit. Retained hardware profiles allow partial reuse after RAM/driver
changes, but never promote evidence to exact. Stale records are retained,
down-weighted and confidence-capped.

### Envelopes

Grouped by model, hardware, backend, device, quantization, residency and context
bucket. Reports count, min, max, mean, median, standard deviation, p25/p75/p90/p95,
range-ratio variability and a reliability label. Fewer than three observations is
never high reliability.

### Prediction

Analytical layer: weights + KV estimate + 512 MiB headroom for RAM/VRAM and
feasibility. It does not fabricate effective bandwidth.

Empirical layer: weighted median over compatible observations. CPU/GPU pooling is
forbidden; distant GPU layer placements are excluded. Intervals start at weighted
p10/p90 and widen with tier, sample count and extrapolation.

Confidence: metric-specific, from tier ceiling, sample count, variance,
extrapolation, staleness and a count cap. Abstention covers insufficient
evidence, unknown model, incompatible backend, unsupported architecture,
excessive extrapolation, stale and non-measured evidence.

Validation: leave-one-out with MAE, RMSE, MAPE, bias, interval coverage, grouped
error and a global-median baseline.

## E. Quality gates

`quality.rs` compares free-running outputs from benchmark reports. It measures
exact token identity, common prefix, positional agreement, token edit similarity,
text edit similarity, stop reason, length delta and repeated-run determinism.

Classifications: exact-validated, quality-validated, regression-detected,
insufficient-evidence, not-evaluated.

The gate influences eligibility in the new planner and in adaptive calibration.
A candidate with a regression is rejected and cannot win selection.

Limitation: similarity is lexical, not semantic. Exact identity is strong but
narrow evidence for one prompt set.

## F. Persistence and calibration

Store format: pretty JSON with schema version, records and hardware profiles.
Bounds: 64 MiB and 20,000 records. Atomic save with `sync_all` and rename.
Missing file is an empty store; corrupt file can be quarantined by
`load_recovering`; legacy schemas 1–3 are readable and migrate on save; `prune`
removes stale/surplus records; hardware profiles are capped at 64.

Export/import is the documented JSON file. No database dependency.

Calibration is bounded by experiment count, runs per experiment, total minutes
and context count. `propose_experiments` ranks by inverse confidence and missing
evidence, deduplicates exact identities and skips proposals over budget.

## G. Adaptive planner

Objectives: max throughput, min TTFT, min generation latency, min memory,
max feasible model, balanced, quality-constrained.

Constraints: max RAM/VRAM, max context, max TTFT, min decode, required quality,
unknown-quality policy, minimum confidence, strict confidence.

The planner rejects infeasible or unverifiable hard constraints, applies quality,
scores the objective, selects the best with confidence as tie-break, emits
rejection reasons and trade-offs, and recommends calibration for low-confidence
or empty results. It is advisory and does not apply plans.

## H. Real benchmark results

Environment: i5-11400H (6C/12T), 15 GiB RAM, RTX 3050 Laptop 4 GiB, driver
620.85.02, Linux 7.3.7-2-cachyos, llama.cpp pin unchanged.

Model: Qwen2.5-1.5B-Instruct Q4_0, 1,066,227,232 bytes, 28 layers. Prompt:
`The capital of France is`, 16 greedy tokens, 1 warmup, 3 measured runs.

| Configuration | Gen tok/s | Decode tok/s | Prefill tok/s | TTFT ms | Peak RAM MiB | Peak VRAM MiB |
|---|---:|---:|---:|---:|---:|---:|
| CPU ctx256, 4T | 32.59 | 33.71 | 112.02 | 45.95 | 1930 | not attributed |
| CPU ctx256, 8T | 33.45 | 34.37 | 131.91 | 39.64 | 1924 | not attributed |
| CPU ctx1024, 4T | 31.71 | 32.81 | 111.59 | 46.04 | 1946 | not attributed |
| CPU ctx1024, 8T | 33.97 | 34.60 | 140.97 | 37.21 | 1944 | not attributed |
| CUDA full ctx256 | 124.15 | 126.75 | 536.56 | 10.50 | 658 | 1546 |
| CUDA full ctx1024 | 124.41 | 127.01 | 537.09 | 10.51 | 663 | 1716 |
| CUDA 14L ctx256 | 50.38 | 54.21 | 126.31 | 40.84 | 1363 | 1162 |
| CUDA 14L ctx1024 | 50.74 | 54.60 | 127.92 | 40.49 | 1379 | 1322 |
| Vulkan full ctx256 | 117.01 | 123.44 | 356.38 | 15.24 | 473 | 1477 |
| Vulkan full ctx1024 | 114.27 | 120.68 | 347.03 | 15.73 | 416 | 1650 |
| Vulkan 14L ctx256 | 48.15 | 52.10 | 116.02 | 44.42 | 1120 | 1095 |

All three runs per configuration produced identical tokens. Full CUDA was ~3.7×
CPU on this model; hybrid placement was ~1.5× CPU, not better than full offload.
The historical 142.1 CUDA tokens/s was not reproduced; the measured value here is
124.15 under this build, context and thermal state.

Quality:

| Baseline | Candidate | Status | Token agreement | Edit similarity |
|---|---|---|---:|---:|
| CPU t4 | CPU t8 | exact-validated | 10000 | 10000 |
| CPU | Vulkan full | exact-validated | 10000 | 10000 |
| CPU | CUDA full | regression-detected | 5000 | 6250 |
| CUDA | Vulkan full | regression-detected | 5000 | 6250 |

CUDA shares an 8-token prefix then diverges. Each backend is deterministic on its
own. This is a real numerical divergence, not a flaky harness.

## I. Prediction accuracy

Merged store: 11 records (4 CPU, 4 full GPU, 3 hybrid), one model, one machine.

Decode leave-one-out:

| Metric | Value |
|---|---:|
| evaluated | 10 |
| abstained | 1 |
| MAE | 2.25 tok/s |
| MAPE | 291 bps |
| coverage | 100% |
| mean interval width | ~2,240 bps |
| global-median baseline MAE | 36.45 tok/s |
| better than baseline | yes |

Per group: CPU MAE 0.94 (4 points), GPU 4.06 (4), hybrid 1.25 (2); all 100%
coverage. This supports interpolation within one model/machine. It does not
establish cross-model or cross-machine accuracy. The sample is small and the
baseline comparison is included precisely to avoid overclaiming.

## J. Testing

Command:

```sh
FORGE_LLAMA_DIR=/var/tmp/forge-native \
LD_LIBRARY_PATH=/var/tmp/forge-native/build/bin \
cargo test --workspace --no-fail-fast
```

Result: **784 passed, 0 failed, 51 ignored**. Baseline before R2 was 752 passed,
0 failed, 51 ignored. The increase is the new unit and integration tests; no
existing test was removed, disabled or weakened.

New tests cover identity tiers, compatibility, envelopes, distributions,
prediction, abstention, stale evidence, leave-one-out validation, quality
comparison/classification, determinism, planner objectives, constraints,
quality rejection, calibration budgets, provenance validation, pruning,
persistence round-trip and pipeline integration.

## K. Performance overhead

Measured in `intelligence_pipeline.rs` on a six-record synthetic store:

| Operation | Time |
|---|---:|
| 1,000 predictions | 11.85 ms (~11.8 µs each) |
| 100 envelope builds | 1.61 ms (~16 µs each) |
| store save + load | 0.63 ms |

The intelligence layer is negligible relative to model load (~1 s) or a decode
step. It has no background service and no network call.

## L. Remaining limitations

### Implemented and validated

- Identity, provenance, conditions, hardware retention, bounded persistence.
- Envelopes and distributions.
- Empirical prediction, intervals, confidence caps, abstention.
- Leave-one-out validation and baseline comparison on 11 real records.
- Free-output exact/similarity gates and determinism detection.
- Planner objectives/constraints/quality rejection/explanation.
- Bounded calibration selection.
- Real CPU/CUDA/Vulkan benchmarks and quality comparisons.

### Implemented, insufficiently validated

- Partial hardware compatibility: the logic exists and is unit-tested, but no
  second machine was available to measure transfer error.
- Cross-architecture prediction: capped at low confidence, not empirically
  validated across models.
- Resource prediction: analytical plus blend, but no systematic error study of
  RAM/VRAM estimates across many models.
- Calibration priority heuristic: deterministic and bounded, not shown to be
  optimal.

### Partially implemented

- Profile lifecycle CLI: library prune/load-recovering/export-by-JSON exists, but
  no `profiles` command.
- Multi-prompt quality suite: the evaluator supports multiple samples, but the
  benchmark CLI runs one prompt per invocation.
- Energy: power/temperature are recorded, not used in prediction.
- Multi-device: identity supports it; no multi-device measurements were taken.

### Designed but deferred

- Calibrated probabilistic confidence (isotonic/Bayesian).
- Learned regression/GP predictor after enough data.
- Semantic/task quality metrics and local prompt categories.
- Logprob/perplexity capture.
- Value-of-information experiment selection.
- Continuous online observation during serving.

### Unsupported

- True semantic equivalence from lexical similarity.
- Cross-vendor GPU transfer without a stored comparable profile.
- Stochastic seeded quality evaluation.
- Theoretical prefill/TTFT prediction without measured hardware calibration.

## M. R3 recommendations

1. **Calibrate confidence on a larger held-out set.** Add a calibration report
   that buckets predictions by confidence and measures empirical coverage; fit a
   monotonic map. Files: `intelligence/predict.rs`, new
   `intelligence/calibration_report.rs`; extend `ValidationReport`.
2. **Add a multi-prompt quality suite.** Define local prompt categories and
   expected invariants; run one model once per category; attach evaluator
   identity/version. Files: `intelligence/quality.rs`, CLI benchmark/quality
   commands, a small local fixture set.
3. **Capture token logprobs.** Extend `GenerationStats`/`GenerationReport` and the
   sampler at the point of selection; compute perplexity without a second pass.
   Files: `inference_service.rs`, `sampling.rs`, `benchmark_runner.rs`.
4. **Validate cross-machine transfer.** Run the same matrix on a second GPU/CPU
   if available; measure partial-hardware confidence error. Files:
   `intelligence/identity.rs`, `predict.rs`, `BENCHMARK_RESULTS.md`.
5. **Model hybrid placement continuously.** Measure several layer counts (e.g.
   7/14/21/28) and fit a per-layer cost model; require it to beat nearest
   placement on held-out counts. Files: `intelligence/predict.rs`.
6. **Expose profile lifecycle.** Add `ramforge profiles --summary|--prune|--merge`
   with explicit export/import and age policy. Files: `crates/ramforge-cli/src/main.rs`,
   `profiling.rs`.
7. **Improve resource calibration.** Compare predicted versus observed PSS/VRAM
   per model/context; learn a residual margin instead of a fixed 512 MiB. Files:
   `profiling.rs`, `predict.rs`, `planner.rs`.
8. **Integrate prediction into `adaptive-plan` output.** Append a
   prediction decision/risk section to the existing plan without replacing it;
   keep native readback authoritative. Files: `adaptive/plan.rs`, CLI.
9. **Add seeded stochastic evaluation.** Introduce an optional seed and
   distribution-level comparison, documenting cross-backend irreproducibility.
   Files: `sampling.rs`, `inference_service.rs`, `quality.rs`.
10. **Measure the cost of continuous observation.** Bound telemetry sampling and
    envelope updates during serving; separate experimental evidence from deployed
    evidence. Files: `telemetry.rs`, `intelligence/envelope.rs`.

## Closing statement

R2 does not claim that RAMforge now knows why every configuration performs well.
It claims, with code and measurements, that RAMforge can:

- distinguish what it measured from what it estimated;
- predict nearby configurations with an explicit interval;
- say when the evidence is insufficient;
- detect a free-output quality regression;
- choose a plan for an objective and constraints;
- explain the choice and recommend the next useful measurement.

That is the foundation R3 can build on.
