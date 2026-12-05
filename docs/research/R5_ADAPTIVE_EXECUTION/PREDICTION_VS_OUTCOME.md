# Prediction versus Outcome

## Compared metrics

- prefill throughput;
- decode throughput;
- generation throughput;
- TTFT;
- generation latency;
- peak RAM;
- peak VRAM.

For each: predicted value, confidence, lower/upper interval, actual, absolute
error, relative error in bps, inside-interval flag and status (Compared,
NoPrediction, NoActual, Abstained).

A missing prediction or measurement is not a zero-error result.

## Warm real results

CPU, Qwen2.5-1.5B, 4 threads, ctx256, warmup 1, 2 runs:

| Metric | Predicted | Actual | Relative error | Inside interval |
|---|---:|---:|---:|---|
| Prefill | 112.02 | 112.47 | 40 bps | yes |
| Decode | 33.71 | 34.01 | 89 bps | yes |
| TTFT | 45.95 ms | 46.20 ms | 54 bps | yes |
| Peak RAM | 1.811 GB | 2.014 GB | 1,007 bps | yes |

CUDA full, same model, warmup 1, 2 runs:

| Metric | Predicted | Actual | Relative error | Inside interval |
|---|---:|---:|---:|---|
| Prefill | 536.56 | 526.31 | 195 bps | yes |
| Decode | 126.75 | 124.75 | 161 bps | yes |
| TTFT | 10.51 ms | 10.79 ms | 259 bps | yes |
| Peak RAM | 619.9 MB | 689.2 MB | 1,006 bps | yes |
| Peak VRAM | 1.702 GB | 1.905 GB | 1,064 bps | yes |

Fallback CPU run (from a CUDA plan under CPU-only process):

- prefill error 12 bps;
- decode error 446 bps;
- promotion allowed after recomputing CPU predictions for the fallback config.

Cold/no-warmup run:

- execution completed;
- comparison carried a cold-start note;
- promotion rejected.

## Interpretation

Within one model/machine and warm workload, throughput/TTFT predictions were
accurate and intervals covered actuals. Peak memory was conservative by ~10%.
The sample is small and not a universal accuracy claim.

The CUDA cold run (before the warmup rule) showed 3× TTFT and 3× prefill errors;
this was a real failed comparability experiment and motivated the warmup
promotion rule.
