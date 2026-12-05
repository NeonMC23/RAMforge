# Benchmark Results

These are measurements from this campaign, not historical claims. The historical
R1 reference (Qwen2.5-1.5B Q4_0: ~28.8 CPU vs ~142.1 CUDA tokens/s) is context
only; it is not asserted as reproduced.

## Environment

| Item | Value |
|---|---|
| Date | 2026-12-05 (UTC) |
| OS kernel | Linux 7.3.7-2-cachyos |
| CPU | 11th Gen Intel Core i5-11400H, 6 physical / 12 logical |
| RAM | 15 GiB total, ~8 GiB available during runs |
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU, 4096 MiB, driver 620.85.02 |
| CUDA | CUDA 13.5 toolkit libraries used by the native build |
| Rust | 1.100.1 |
| RAMforge start HEAD | `99d6b103e478ce3946cffda41eb91823d4a8dee8` |
| forgeCORE | `a58f8d73481cde3aff0ea6e000ee1df695db17f5` |
| Native llama.cpp | `7fe450e19305b828c199d602c23a8337aaa1f03b` (pin unchanged) |

## Model

`qwen2.5-1.5b-instruct-q4_0.gguf`
(`models/qwen2.5-1.5b-instruct-q4_0/`), 1,066,227,232 bytes, Q4_0, 28 transformer
layers.

Prompt: `The capital of France is` (5 prompt tokens after tokenization).
Generation: 16 tokens, greedy (`temperature=0`), context 256 or 1024, batch
resolved by the runtime, 1 warmup, 3 measured runs, one reused context.

## Method

```sh
# CPU
ramforge benchmark MODEL.gguf --device cpu --context 256 --max-tokens 16 \
  --runs 3 --warmup 1 --threads 4 \
  --performance-profile profiles.json --json

# CUDA
ramforge benchmark MODEL.gguf --device auto --gpu-layers 99 --context 256 \
  --max-tokens 16 --runs 3 --warmup 1 --threads 4 \
  --performance-profile profiles-cuda.json --json

# Vulkan
ramforge benchmark MODEL.gguf --device auto --gpu-layers 99 --context 256 \
  --max-tokens 16 --runs 3 --warmup 1 --threads 4 \
  --performance-profile profiles-vulkan.json --json
```

The CPU binary used the source checkout at `/var/tmp/forge-native` (symbolic link
to the protected native checkout at the pinned revision). CUDA and Vulkan used
separately built native libraries in `~/.cache/ramforge-native/{cuda,vulkan}`.
No native source, pin, package, driver or system setting was modified.

## Measured results

| Configuration | GPU layers | Generation tok/s | Decode tok/s | Prefill tok/s | TTFT ms | Peak RAM MiB | Peak VRAM MiB | Runs identical |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CPU ctx256, 4 threads | 0 | 32.59 | 33.71 | 112.02 | 45.95 | 1930 | not attributed | 3/3 |
| CPU ctx256, 8 threads | 0 | 33.45 | 34.37 | 131.91 | 39.64 | 1924 | not attributed | 3/3 |
| CPU ctx1024, 4 threads | 0 | 31.71 | 32.81 | 111.59 | 46.04 | 1946 | not attributed | 3/3 |
| CPU ctx1024, 8 threads | 0 | 33.97 | 34.60 | 140.97 | 37.21 | 1944 | not attributed | 3/3 |
| CUDA full ctx256 | 29 | 124.15 | 126.75 | 536.56 | 10.50 | 658 | 1546 | 3/3 |
| CUDA full ctx1024 | 29 | 124.41 | 127.01 | 537.09 | 10.51 | 663 | 1716 | 3/3 |
| CUDA 14 layers ctx256 | 14 | 50.38 | 54.21 | 126.31 | 40.84 | 1363 | 1162 | 3/3 |
| CUDA 14 layers ctx1024 | 14 | 50.74 | 54.60 | 127.92 | 40.49 | 1379 | 1322 | 3/3 |
| Vulkan full ctx256 | 29 | 117.01 | 123.44 | 356.38 | 15.24 | 473 | 1477 | 3/3 |
| Vulkan full ctx1024 | 29 | 114.27 | 120.68 | 347.03 | 15.73 | 416 | 1650 | 3/3 |
| Vulkan 14 layers ctx256 | 14 | 48.15 | 52.10 | 116.02 | 44.42 | 1120 | 1095 | 3/3 |

Notes:

- "Peak RAM" is process PSS from the last measured run. It is not a system-wide
  memory claim.
- CPU rows show no VRAM attribution because the run did not offload. The machine
  telemetry still reports desktop GPU use; that is not this model's allocation.
- CUDA full offload is ~3.7× CPU generation throughput on this model and context.
- Hybrid 14-layer placement is ~1.5× CPU and ~0.4× full offload. It did not
  automatically outperform full GPU placement, consistent with the R1 historical
  observation.
- CUDA prefill is much faster than Vulkan prefill in this setup at 16 generated
  tokens; TTFT follows the prefill path. This is a measured result for this
  build and driver, not a general CUDA/Vulkan ranking.
- The 1024-token context changes throughput only slightly here because the model
  is weight-bandwidth dominated and the prompt is short. The KV cost is visible
  in VRAM (CUDA 1546 → 1716 MiB).

## Quality results

Three greedy runs per configuration, same prompt.

| Baseline | Candidate | Status | Token agreement | Edit similarity | Text similarity |
|---|---|---|---:|---:|---:|
| CPU 4 threads | CPU 8 threads | exact-validated | 10000 | 10000 | 10000 |
| CPU | Vulkan full | exact-validated | 10000 | 10000 | 10000 |
| CPU | CUDA full | regression-detected | 5000 | 6250 | 6622 |
| CUDA full | Vulkan full | regression-detected | 5000 | 6250 | 6622 |

The CUDA output shares the first 8 tokens with CPU/Vulkan, then diverges. Each
backend was deterministic across its own three runs. The divergence is a
cross-backend numerical difference; the gate reports it and does not declare one
backend semantically superior.

## Prediction validation on this data

Merged store: 11 records (4 CPU, 4 full GPU, 3 hybrid), one model, one machine.

Decode-throughput leave-one-out validation:

| Metric | Value |
|---|---:|
| evaluated | 10 |
| abstained | 1 |
| MAE | 2.25 tokens/s |
| MAPE | 291 bps |
| interval coverage | 100% |
| mean interval width | ~2,240 bps |
| global-median baseline MAE | 36.45 tokens/s |
| better than baseline | yes |

Per group:

| Group | Points | MAE | Bias | Coverage |
|---|---:|---:|---:|---:|
| CPU | 4 | 0.94 | +57 bps | 100% |
| GPU | 4 | 4.06 | +57 bps | 100% |
| Hybrid | 2 | 1.25 | +239 bps | 100% |

This is a small single-model sample. It supports interpolation across context and
placement on one machine; it does not establish cross-model accuracy.

## Throughput of the intelligence layer

Synthetic six-record store, integration test:

- 1000 predictions: 11.85 ms;
- 100 envelope builds: 1.61 ms;
- save + load: 0.63 ms.

These are microbenchmarks of the metadata layer, not of inference.

## Safety observations

- GPU temperature stayed around 59–61 °C during the runs; no thermal throttling
  or instability was observed.
- Free system memory remained above ~4 GiB; no swap-driven benchmark was run.
- No package, driver, firmware, bootloader, partition, fan or power setting was
  changed.
- No model or dataset was downloaded.
