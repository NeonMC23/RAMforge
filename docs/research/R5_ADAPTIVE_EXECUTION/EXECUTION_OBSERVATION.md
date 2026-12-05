# Execution Observation

`ExecutionObservation` records:

- model load duration;
- context creation duration;
- prefill/prompt throughput;
- decode throughput;
- generation throughput;
- TTFT;
- total generation duration;
- generated tokens;
- stop reason;
- process PSS;
- device memory component total;
- memory snapshot id;
- timestamp.

Source: `BenchmarkReport` plus an optional R4 `MemorySnapshot` built from
`BenchmarkReport.memory_observation`.

## Warm versus cold

`run_benchmark` records warmup and measured runs. R5 does not compare a cold
single run to warm evidence as if it were equivalent:

- no warmup → comparison note and promotion rejection;
- predictions come from warm R2 evidence;
- warm measured demos use warmup 1 and two runs.

## Bounded measurement

R5 uses the existing bounded benchmark runner. It does not add a background
sampler or continuous telemetry service. Memory observation is captured once
before unload.

## Real examples

CPU warm adaptive run:

```text
load 1.091 s, context 3.57 ms, TTFT 46.20 ms,
decode 34.01 tok/s, generation 32.87 tok/s, PSS 2.01 GB
```

CUDA warm adaptive run:

```text
load 953.5 ms, context 4.17 ms, TTFT 10.79 ms,
decode 124.75 tok/s, generation 122.19 tok/s, PSS 689 MB
```

A cold run (warmup 0, one run) was preserved as a session but rejected for
evidence promotion.
