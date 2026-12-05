# Real Benchmarks and Adaptive Executions

Environment re-detected 2026-12-05:

- Intel Core i5-11400H, 6C/12T;
- 15 GiB RAM;
- NVIDIA RTX 3050 Laptop 4 GiB, driver 620.85.02;
- CachyOS, kernel 7.3.7-2-cachyos;
- Rust 1.100.1;
- native pin `7fe450e…`.

Models: Qwen2.5-1.5B Q4_0 (CPU/CUDA).

## Plan compilation

CPU plan:

- objective min-memory;
- config host estimate 2.403 GB, VRAM 0;
- no model load;
- duration 0.148 s.

CUDA plan:

- objective throughput;
- selected `gpu-29l`, predicted decode 126.75 tok/s;
- host estimate 0.604 GB, VRAM 1.403 GB;
- R2 evidence present.

CUDA plan with `--max-vram 1G`:

- GPU candidate rejected (VRAM estimate 1.403 GB > 1 GiB);
- CPU selected;
- no invalid plan produced.

## CPU adaptive apply

Command: plan max tokens 16, apply with warmup 1, 2 runs, quality expected Paris.

| Metric | Predicted | Actual | Rel. error | Inside interval |
|---|---:|---:|---:|---|
| Prefill | 112.02 | 112.47 | 40 bps | yes |
| Decode | 33.71 | 34.01 | 89 bps | yes |
| TTFT | 45.95 ms | 46.20 ms | 54 bps | yes |
| Peak RAM | 1.811 GB | 2.014 GB | 1,007 bps | yes |

- load 1.091 s; context 3.57 ms; generation 32.87 tok/s;
- quality passed;
- promotion Promoted;
- duration 2.9 s.

## CUDA adaptive apply

| Metric | Predicted | Actual | Rel. error | Inside interval |
|---|---:|---:|---:|---|
| Prefill | 536.56 | 526.31 | 195 bps | yes |
| Decode | 126.75 | 124.75 | 161 bps | yes |
| TTFT | 10.51 ms | 10.79 ms | 259 bps | yes |
| Peak RAM | 619.9 MB | 689.2 MB | 1,006 bps | yes |
| Peak VRAM | 1.702 GB | 1.905 GB | 1,064 bps | yes |

- load 953.5 ms; context 4.17 ms; generation 122.19 tok/s;
- quality passed;
- promotion Promoted;
- duration 2.35 s.

## Failed comparability experiment

An early CUDA apply used warmup 0 and one run:

- prefill 131 tok/s vs predicted 537;
- TTFT 39.4 ms vs predicted 10.5 ms;
- decode 115 vs predicted 126.75.

This was a cold-start comparison. R5 now records a cold-start note and rejects
promotion when warmup is zero. The failed session is preserved.

## Fallback

CUDA-full plan applied by a CPU-only process with best-effort + allow-fallback:

- primary GPU: Unsupported;
- GPU half: Unsupported;
- CPU alternative: Passed;
- fallback reason persisted;
- config ID changed to CPU config;
- predictions recomputed;
- prefill error 12 bps, decode error 446 bps;
- execution completed and promoted.

## Quality safeguard

Apply with expected `Berlin` while the model answered Paris:

- quality `failed`;
- promotion Rejected;
- performance record count unchanged.

## Confirmation boundary

Apply without `--confirm`:

- session state `rejected`;
- no model load;
- no record.

## Evidence state

- CPU store: performance records increased by promoted runs; rejected runs did
  not increase.
- CUDA store: warm run promoted; cold run rejected for promotion.
- Execution plans and sessions persisted; history and compare work.

## Limitations of the sample

One model, one machine, two backends, small sample. The accuracy is evidence for
this environment, not a universal claim.
