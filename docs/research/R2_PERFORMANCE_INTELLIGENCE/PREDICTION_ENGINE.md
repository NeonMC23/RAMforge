# Prediction Engine

## Targets

`PredictionMetric`:

- prefill throughput;
- decode throughput;
- generation throughput;
- time to first TTFT;
- generation latency;
- peak RAM;
- peak VRAM;
- feasibility;
- memory headroom.

Each target is predicted independently. A configuration can have high-confidence
VRAM feasibility and low-confidence decode throughput; the engine does not force
one global confidence value.

## Layer 1 — Analytical

Analytical prediction is used for resources and feasibility, where metadata is
sufficient:

```text
weights = tensor payload bytes (fallback: file bytes)
kv      = layers × kv_heads × head_dim × 2 (K,V) × 2 bytes × context
overhead = 512 MiB
ram     = weights_not_on_gpu + kv + overhead
vram    = gpu_weight_share + kv + overhead   (when gpu_layers > 0)
```

Feasibility compares these estimates with observed available RAM and free VRAM.
The KV estimate is explicit about being an upper-bound arithmetic estimate: it
ignores sliding-window and attention-window savings. `kv_is_estimate` is true
when head metadata is incomplete.

This layer deliberately does **not** invent a memory-bandwidth number for an
unknown machine. Decode throughput from analytical physics would require measured
effective bandwidth; without it the engine abstains.

## Layer 2 — Empirical interpolation

Eligible evidence excludes:

- interrupted records;
- estimated/simulated provenance;
- incompatible identities;
- records with interruption or no metric value;
- CPU/GPU pooling;
- GPU placements farther than `max(target/2, 4)` layers from the target.

Each observation receives a weight:

```text
weight = (similarity_bps / 10000)^2
       × recency (1.0 ≤7d, 0.85 ≤30d, 0.6 ≤180d, 0.35 older)
       × measurement quality (run count, raw variability, memory pressure)
       × provenance (measured 1.0, imported 0.6, others 0)
```

The estimate is the weighted median. The interval starts at weighted p10/p90 and
is widened by tier, sample count and extrapolation margins.

## Layer 3 — Confidence and abstention

Confidence is metric-specific and derived from:

- the best compatibility tier ceiling (9,500 exact → 3,500 same-hardware);
- sample-count bonus (0/400/900/1,400);
- variance penalty (`variability_bps / 3`, capped 2,000);
- extrapolation penalty (400 workload, 1,200 context, 2,500 architecture,
  3,500 high);
- stale penalty 2,000, with a hard 4,000 cap;
- count caps: 1 → 5,500; 2 → 6,800; 3–4 → 7,800; ≥5 → 9,500.

Labels: high ≥8,000; medium 6,000–7,999; low 3,500–5,999; very low 1–3,499;
none 0.

Abstention reasons:

- `insufficient-evidence`;
- `unsupported-architecture`;
- `incompatible-backend`;
- `unknown-model-characteristics`;
- `excessive-extrapolation`;
- `stale-evidence`;
- `non-measured-evidence`.

Rules:

- performance metrics abstain when the model fingerprint is unknown;
- performance metrics abstain from a different architecture tier;
- context beyond `4 × max_context_extrapolation_bps` (default 25%, so >100%
  beyond the nearest observed context) abstains for performance;
- resource metrics still return an analytical estimate with explicit assumptions.

An abstention is a valid result, not an error. It is the signal to calibrate.

## Prediction output

Every prediction contains estimate, unit, lower/upper, confidence bps and label,
basis (empirical/analytical/mixed/none), evidence count, similarity, extrapolation
class, assumptions, uncertainty sources, abstention reason, and reasons.

The interval is widened, not narrowed, when evidence is weak. The engine does not
print many decimals as a substitute for precision.

## Validation

`Predictor::validate(metric)` performs leave-one-out evaluation:

- for each record with the metric, predict it from the remaining records;
- actual, predicted, interval, coverage, confidence and extrapolation are kept;
- abstentions are counted, not scored as zero;
- MAE, RMSE, MAPE, bias, interval coverage and mean interval width are reported;
- results are grouped by `backend|architecture`;
- a global-median baseline is computed on the same points;
- `better_than_baseline` is true only when the predictor's MAE is lower.

There is no training/test split because the predictor is not fitted; leave-one-out
is the appropriate held-out check for local interpolation.

### Measured validation on the merged store (11 records, one model)

Command:

```sh
ramforge forecast MODEL.gguf --context 512 --threads 4 \
  --performance-profile profiles-all.json --json
```

Result for decode throughput:

| Metric | Value |
|---|---:|
| evaluated points | 10 |
| abstained | 1 |
| MAE | 2.25 tokens/s |
| MAPE | 291 bps |
| bias | +57 bps (CPU), +57 bps (GPU), +239 bps (hybrid) |
| interval coverage | 10,000 bps |
| mean interval width | ~2,240 bps |
| global-median baseline MAE | 36.45 tokens/s |
| better than baseline | yes |

Per group:

| Group | Points | MAE | Coverage |
|---|---:|---:|---:|
| CPU | 4 | 0.94 tokens/s | 100% |
| GPU | 4 | 4.06 tokens/s | 100% |
| Hybrid 14L | 2 | 1.25 tokens/s | 100% |

Interpretation: within one model and one machine, context and placement
interpolation is accurate and the interval covers the held-out point. This is a
small sample and does not establish cross-model or cross-machine accuracy. The
baseline comparison is included because a predictor that loses to a median is
not an improvement.

## What is not predicted analytically

- prefill/tokens per second from theoretical FLOPs;
- TTFT from queueing theory;
- transfer/synchronization overhead without measured bandwidth;
- energy without per-run power telemetry.

These require either measured hardware calibration or more data; guessing them
would violate the evidence model.
