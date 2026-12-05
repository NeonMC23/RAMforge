# R2 Architecture

## Position in RAMforge

R2 adds a performance-intelligence layer above existing RAMforge components. It
does not create a second runtime and does not bypass forgeCORE.

```text
MachineProfile / ModelProfile / RuntimePlan
                 │
                 ▼
        PerformanceIdentity  (profiling.rs)
                 │
                 ▼
     BenchmarkReport / PerformanceRecord
                 │
                 ▼
   Measurement provenance + conditions + quality
                 │
                 ▼
   PerformanceProfileStore (JSON, bounded)
                 │
        ┌────────┴────────┐
        ▼                 ▼
 EnvelopeIndex       CompatibilityIndex
 (descriptive)       (identity + stored hardware profiles)
        │                 │
        └────────┬────────┘
                 ▼
            Predictor
     analytical + empirical + confidence
                 │
                 ▼
          Quality gates
                 │
                 ▼
        IntelligencePlan
   objectives / constraints / explanations
                 │
                 ▼
       Adaptive execution (existing)
```

The existing `adaptive` planner remains authoritative for turning a strategy
into a `RuntimePlan`. `intelligence::plan_execution` ranks candidate identities
and quality gates before an existing plan is applied; it does not replace
`build_plan`, `assess_budget`, or native readback.

## Components

### `profiling.rs` (extended)

Owns the stable representation of a measurement:

- `PerformanceIdentity`: model, architecture, quantization, hardware fingerprint,
  backend, device, workload, context key, multi-device topology, runtime schema.
- `MeasurementProvenance`: measured, imported, estimated, simulated.
- `MeasurementConditions`: warmup/runs, prompt/generated tokens, peak RAM/VRAM,
  CPU/GPU utilisation, storage, temperature, power, memory pressure, interruption.
- `QualityEvidence`: optional quality status attached to a record.
- `PerformanceProfileStore`: versioned JSON, bounded record count and file size,
  atomic save, corruption quarantine, hardware-profile registry, pruning.

Exact lookup uses full identity equality. `best_for_model_hardware` is advisory
and remains separate from prediction.

### `intelligence::identity`

Classifies compatibility and computes a ranking similarity. It also compares two
stored `HardwareProfile`s so a RAM upgrade or driver change can reuse evidence at
reduced confidence instead of discarding it.

### `intelligence::envelope`

Groups records by model, hardware, backend, device, quantization, residency and
context bucket. Produces `Distribution` (min, max, mean, median, standard
deviation, p25/p75/p90/p95, range-ratio variability) and reliability labels.
Low sample counts are never labelled high reliability.

### `intelligence::predict`

Three layers:

1. analytical resource accounting: weight bytes, KV estimate, fixed 512 MiB
   headroom, feasibility against observed free RAM/VRAM;
2. weighted empirical interpolation over compatible records;
3. confidence, extrapolation classification, and abstention.

GPU-layer placement is treated as a discrete execution mode: a 14-layer hybrid
is not pooled with a fully offloaded model. CPU-only and GPU records are not
pooled either.

### `intelligence::quality`

Compares free-running outputs from benchmark reports. It measures exact token
identity, common prefix, positional agreement, token edit similarity, text edit
similarity when text is retained, stop-reason match, length delta and repeated-run
determinism. It returns one of: exact-validated, quality-validated,
regression-detected, insufficient-evidence, not-evaluated.

### `intelligence::planner`

Evaluates candidate identities with predictions, hard constraints, required
quality, and confidence. Returns an `IntelligencePlan` with selected candidate,
alternatives, per-candidate predictions, rejection reasons, trade-offs and a
calibration recommendation. It is advisory and does not apply anything.

### `intelligence::active_calibration`

Ranks candidate experiments by uncertainty (inverse confidence), missing
compatible evidence, partial identity match and extrapolation. Enforces an
experiment count, run count and time budget.

### Benchmark retention

`BenchmarkRun` now retains `output_text` (schema 22) so free-output evaluation
does not need to regenerate. Token IDs were already retained.

## Data flow of one measurement

1. `run_benchmark` resolves a `RuntimePlan`, loads through forgeCORE, and records
   per-run generation, prefill, TTFT, memory, telemetry and output tokens/text.
2. The CLI builds a workload from the resolved plan and calls
   `performance_identity_with_plan`.
3. `PerformanceRecord::from_benchmark` stores medians plus the last run's
   resource conditions. GPU energy/VRAM telemetry is only attributed when the
   run actually offloads.
4. The store registers the current `HardwareProfile`.
5. Adaptive calibration compares candidate output against the baseline output
   and can reject a faster candidate on a quality regression.
6. The record is inserted and saved atomically.

## Boundaries preserved

- No direct llama.cpp or forge-sys dependency in RAMforge.
- Native revision remains `7fe450e19305b828c199d602c23a8337aaa1f03b`.
- Prediction reads metadata and stored records only; it never executes native
  code.
- Persistence is JSON in user space, not a database service.
- No background process or network dependency.

## Failure behaviour

- Missing store: empty store, predictions abstain.
- Corrupt store: optional quarantine and empty store; data is not silently
  overwritten.
- Invalid record: rejected by validation; failed or interrupted runs are not
  inserted as measured evidence.
- Incompatible evidence: excluded, not averaged.
- Excessive extrapolation: performance predictions abstain.
- Low confidence: eligible with a warning unless `strict_confidence` is set, plus
  a calibration recommendation.
- Quality regression: candidate is rejected when a quality requirement is
  active.

## Overhead

Measured in the integration test (`intelligence_pipeline.rs`) on a six-record
synthetic store:

- 1000 predictions: ~11.8 ms (~11.8 µs each);
- 100 envelope builds: ~1.6 ms (~16 µs each);
- store save + load: ~0.63 ms.

This is negligible relative to model load or one decode step. Predicted metrics
use exact arithmetic over a small candidate set, not a background service.
