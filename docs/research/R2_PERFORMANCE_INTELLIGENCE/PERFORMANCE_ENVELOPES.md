# Performance and Resource Envelopes

## Envelope definition

An envelope describes what was observed for one compatible configuration. It is
not a prediction and not a guarantee.

Grouping key (`envelope.rs`):

```text
model fingerprint
hardware fingerprint
backend
device id
quantization
residency
context bucket (<=512, <=2048, <=8192, >8192)
```

Records that differ in model, hardware, backend, device, quantization or
residency are never merged. Context buckets prevent a 256-token run from being
presented as evidence for 32k context.

## Metrics

Retained separately:

- generation throughput (tokens/s);
- decode throughput (tokens/s);
- prefill throughput (tokens/s);
- time to first token (ns);
- peak RAM (bytes);
- peak VRAM (bytes);
- storage read throughput (bytes/s);
- observed storage read bytes.

Decode is not inferred from generation when the runtime measured it separately.

## Distribution

`Distribution::from_values` computes:

- count, min, max, mean;
- median;
- sample standard deviation (n−1);
- p25, p75, p90, p95 with linear interpolation;
- `variability_bps = (max − min) / median × 10,000`, clamped.

`variability_bps` is a range ratio, not a confidence interval. A small count can
produce a low ratio by luck; therefore reliability requires both count and
spread:

| Reliability | Requirement |
|---|---|
| high | ≥5 observations and variability ≤1,000 bps |
| medium | ≥3 observations and variability ≤2,500 bps |
| low | otherwise |

## Resource envelope

`ResourceEnvelope` separates:

- `peak_ram_bytes`;
- `peak_vram_bytes`;
- `storage_read_bytes`;
- `storage_read_bytes_per_second`;
- `kv_bytes_observed` (currently uses peak VRAM as a proxy when available).

Model-load, steady-state and peak execution are not conflated. A model is not
feasible merely because its weight file fits VRAM; the planner uses predicted
peak RAM/VRAM plus runtime headroom.

## Freshness

Each envelope records first/last capture and a stale flag (30-day window). A stale
envelope remains visible but cannot be described as current evidence.

## Limitations recorded by the code

- Envelopes describe observations, not guarantees.
- Variability is a range ratio, not a confidence interval.
- Fewer than three observations are explicitly low reliability.
- GPU-layer placement is grouped inside an envelope and reported as a range;
  individual layer counts remain in records and are used by the predictor, which
  refuses to pool distant placements.

## Example from measured data

The CPU/256-token envelope in `BENCHMARK_RESULTS.md` contains four observations
across 4 and 8 threads. Its generation distribution is roughly 32–34 tokens/s,
with a range ratio near 4%. It is labelled medium, not high, because the sample is
small and the machine was not under a controlled thermal regime.

## Why not one score

Throughput, TTFT, memory and energy are not collapsed into a single number. A
configuration that is 10% faster but needs 30% more VRAM is not "better" without
an objective. The planner exposes the dimensions and applies the objective and
constraints explicitly.
