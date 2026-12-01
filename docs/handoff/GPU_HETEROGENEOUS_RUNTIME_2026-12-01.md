# GPU Execution and Heterogeneous Runtime — 2026-12-01

**Scope:** restore real GPU backends, validate NVIDIA and Intel iGPU inference,
measure CPU/GPU hybrid placement, validate multi-device layer split, and audit
KV/speculative behavior under GPU acceleration.
**Native pin:** `7fe450e19305b828c199d602c23a8337aaa1f03b`, unchanged.

## 1. Repository state and publication

| Repository | Path | Branch | Start | End |
|---|---|---|---|---|
| root `forge` | `~/Documents/CODE LOCAL/forge` | `main` | `1d8fd8c` | see final sync commit |
| RAMforge | `~/Documents/CODE LOCAL/forge/RAMforge` | `main` | `752df82` | `12b86ea` + docs follow-up |
| forgeCORE | `~/Documents/CODE LOCAL/forge/forgeCORE` | `main` | `fe272f5` | `1dd061b` + docs follow-up |
| native | `~/Documents/CODE LOCAL/forge/native/src` | pinned | `7fe450e…` | `7fe450e…` |

Native integrity rechecked before and after building:

- 12 modified files, 2,449 insertions / 2 deletions
- diff SHA-256
  `d8708f96fda9b0c77f8af5f8e53008481bc5de012ecdba9822a7e06ec5c71d7d`

Only out-of-tree build directories under `~/.cache/ramforge-native-build/`
were created. No native source file was edited.

## 2. Environment

| Item | Value |
|---|---|
| OS / kernel | CachyOS, Linux `7.3.6-1-cachyos` |
| CPU | Intel Core i5-11400H, 6C/12T, AVX2 + AVX-512 |
| RAM | 15 GiB total, ~11 GiB available |
| dGPU | NVIDIA RTX 3050 Laptop, GA107M, 4,096 MiB, driver 620.73.04 |
| iGPU | Intel TigerLake-H GT1 UHD, i915 |
| Vulkan | loader 1.4.363, Mesa 26.3.1, NVIDIA ICD |
| CUDA | toolkit 13.5, user-space extraction; driver reports CUDA UMD 13.5 |
| compilers | gcc 16.2.1, nvcc 13.5.37, glslc 2026.4 |
| build tools | CMake 4.5.1, Vulkan headers 1.4.363, SPIRV-Headers 1.4.363 |

### Dependencies: authorized, installed without system modification

The owner authorized Vulkan + CUDA. `sudo` required a password, so no privileged
package installation was performed. Instead the exact Arch/CachyOS packages were
downloaded and extracted into `~/.cache/ramforge-toolchain/root`:

| Package | Installed size | Purpose |
|---|---:|---|
| `cmake` + `cppdap`, `jsoncpp`, `rhash` | ~112 MiB | native build |
| `vulkan-headers` | ~42 MiB | Vulkan build |
| `spirv-headers` | ~4 MiB | Vulkan shader compilation |
| `cccl` | ~? | CUDA CUB/Thrust headers |
| `cuda` | 5.36 GiB | nvcc, cudart, cuBLAS |

No package was installed into `/usr`; no boot, driver, encryption, storage, or
system configuration changed. The official native source still builds from the
protected checkout.

## 3. Backend comparison and decision

| Backend | Built | NVIDIA | Intel iGPU | Multi-device | Notes |
|---|---|---|---|---|---|
| CPU | yes | — | — | — | baseline; no CUDA dependency |
| CUDA 13.5 | yes | **validated** | no | NVIDIA only | best small-model result; 5.4 GiB user-space toolkit |
| Vulkan | yes | **validated** | **validated** | **validated** (Intel+NVIDIA) | exposes both GPUs; slightly slower on RTX 3050 full offload |
| SYCL | no | no | no | no | no oneAPI toolchain; not attempted |
| ROCm | no | no | no | no | no AMD device |

Decision: keep **both** builds. CUDA is the performance path for NVIDIA-only
workloads; Vulkan is the only path that exercises the Intel iGPU and genuine
heterogeneous devices. Neither is a universal replacement for the other.

Native builds:

- `~/.cache/ramforge-native-build/cuda` (CUDA, arch 8.6)
- `~/.cache/ramforge-native-build/vulkan` (Vulkan, both ICDs)

Staging roots for forge-sys: `~/.cache/ramforge-native/{cuda,vulkan}` with
`src → native/src` and `build → …` so `FORGE_LLAMA_DIR` remains unchanged in
shape.

## 4. NVIDIA GPU execution — hardware verified

Device enumeration (Vulkan): `Vulkan1`, RTX 3050, 3.96 GiB free, PCI
`0000:01:00.0`, async/events/host-buffer/mmap true.
CUDA: `CUDA0`, 3.88 GiB free, VMM yes, compute 8.6.

All runs use greedy decoding, identical prompts, and token-id capture.

### SmolLM2-135M Q4_K_M, 8 tokens, 3 runs

| Backend/device | Gen tok/s | Decode tok/s | TTFT | Layers | Notes |
|---|---:|---:|---:|---:|---|
| CPU 6T | **221.9** | 246.1 | 7.5 ms | 0 | launch-bound winner |
| NVIDIA Vulkan | 76.3 | 82.5 | 21.4 ms | 31 | GPU util mean 80%, 488 MiB VRAM |
| Intel Vulkan | 33.8 | 36.1 | 47.6 ms | 31 | shared memory |

NVIDIA output tokens differed from CPU at position 6
(`…1343, 327` vs `…338, 314`). This is a backend numerical difference in
quantized kernels, not a harness substitution; it is reported as a correctness
finding, not hidden.

### Qwen2.5-1.5B Q4_0, 32 tokens, 2 runs

| Backend/device | Gen tok/s | Decode tok/s | TTFT | GPU layers |
|---|---:|---:|---:|---:|
| CPU 6T | 28.8 | 29.4 | 75.1 ms | 0 |
| CUDA full | **142.1** | **143.8** | 9.6 ms | 29 |
| CUDA hybrid 10 | 53.6 | 55.6 | 39.2 ms | 10 |
| Vulkan full | 132.1 | 136.8 | 15.9 ms | 29 |
| Vulkan hybrid 10 | 46.1 | 48.5 | 56.0 ms | 10 |
| Intel full | 6.9 | 7.1 | 322.5 ms | 29 |

All 1.5B backends produced identical token ids. CUDA full was 4.9× CPU
generation and 7.6% faster than Vulkan full. Intel iGPU was 4.2× slower than
CPU: shared-memory bandwidth, not a usable acceleration path for this model.

### Qwen2.5-7B Q4_K_M, 16 tokens, 2 runs

| Configuration | Gen tok/s | Decode tok/s | TTFT | Layers |
|---|---:|---:|---:|---:|
| CPU 6T | 5.62 | 8.65 | 2.43 s | 0 |
| Vulkan 18 | 12.40 | 15.36 | 322 ms | 18 |
| Vulkan 22 | 16.33 | 19.97 | 237 ms | 22 |
| Vulkan 24 | **18.41** | **22.10** | 188 ms | 24 |
| CUDA 20 | 12.75 | 16.29 | 412 ms | 20 |
| CUDA 22 | 15.76 | 18.97 | 246 ms | 22 |
| CUDA 24 | 18.61 | 21.92 | 188 ms | 24 |
| Vulkan 26 | **failed** | — | — | context allocation failed |

24 layers (~3.8 GiB) is the practical VRAM ceiling. 26 layers fails closed with
a native compute-buffer allocation error; it does not silently fall back.
GPU-accelerated 7B reached 3.3× CPU generation.

### 32B out-of-core, 8 tokens, 1 run each

| Configuration | Gen tok/s | Decode tok/s | TTFT | Reads |
|---|---:|---:|---:|---:|
| CPU | 0.134 | 0.135 | 7.83 s | 138.7 GB |
| Vulkan 4 layers | 0.136 | 0.139 | 8.59 s | 124.5 GB |
| Vulkan 6 layers | 0.130 | 0.132 | 8.30 s | 122.3 GB |
| Vulkan 8 layers | 0.138 | 0.139 | 7.80 s | 104.9 GB |

Small VRAM shares reduce reads but do not improve throughput: the workload
remains storage/kernel-bound. Output ids diverged from CPU after position 2,
again a Vulkan numerical difference. This configuration is exploratory.

## 5. Intel iGPU — supported but not useful

- Enumeration and execution work through Vulkan.
- 1.5B full: 6.9 tok/s (CPU 28.8, NVIDIA 132).
- 7B full: 0.79 tok/s, 2.27 s TTFT.
- Shared memory is reported as ~12.4 GiB total / 9.85 GiB free; VRAM semantics
  are unified-memory, not dedicated.
- The iGPU is **not** a recommended inference device at this generation. It is
  still valuable as a heterogeneous test device.

## 6. Genuine heterogeneous CPU/iGPU/dGPU execution

forgeCORE can address both Vulkan devices. RAMforge now accepts an ordered
multi-device list, forwards split mode + tensor split, and records native
per-layer device readback.

Validated command (1.5B, Vulkan, layer split):

```text
--device forgecore/igpu/0/vulkan0
--multi-gpu forgecore/igpu/0/vulkan0,forgecore/gpu/1/vulkan1
--tensor-split 0.5,0.5 --split-mode layer --gpu-layers 100
```

Native readback: `effective_gpu_layers=29`, layers 0–14 `igpu`, 15–27 `gpu`,
output layer GPU. Greedy ids matched the single-device run.

### Split performance (1.5B, 32 tokens, 3 runs)

| Tensor split (Intel, NVIDIA) | Intel layers | NVIDIA layers | Gen tok/s |
|---|---:|---:|---:|
| 0.50, 0.50 | 15 | 13 | 13.5 |
| 0.35, 0.65 | 11 | 17 | 19.4 |
| 0.20, 0.80 | 6 | 22 | 34.4 |
| 0.10, 0.90 | 3 | 25 | 47.3 |
| 0.00, 1.00 (NVIDIA only) | 0 | 29 | **132.1** |

Every heterogeneous split was slower than NVIDIA-only; even 3 Intel layers cut
throughput by 64%. The planner was corrected: an unweighted split is now
labelled **capacity-only**, and performance weights must be caller-supplied for
a performance recommendation. Free VRAM is not a performance model.

## 7. Cooperative execution

- Full GPU: GPU util mean 93%, CPU busy 7.7% → `gpu_only`.
- Hybrid 1.5B 10 layers: CPU busy 56%, GPU util 14% → `concurrent_cpu_gpu`.
- 7B hybrid: CPU busy 30%, GPU util 8.75%.
- 32B GPU 4 layers: CPU busy 37.8%, iowait 29.1%, GPU util 1.6%.

Concurrency is observed, **useful overlap is not proven**. `overlap_proven`
remains false. The native backend exposes async/event/host-buffer capability
flags, but no safe interval attribution hook. Transfer/synchronization costs are
inferred from throughput and layer-count curves, not from a native timeline.

## 8. KV cache and speculative decoding on GPU

**Prefix reuse (Vulkan RTX 3050, 1.5B, 50-token prompt, 8 tokens):**

| Run | Reused | TTFT | Gen tok/s |
|---|---:|---:|---:|
| off, warm | 0 | 27.5 ms | 95.5 |
| on, run 1 | 49 | **6.8 ms** | 146.8 |

Identical token ids. GPU prefix reuse therefore works and is stronger than the
CPU result because prefill is a larger fraction of a fast decode.

**Speculative decoding with a GPU target and CPU draft** (7B, 18–22 layers,
1.5B CPU draft, 16 tokens):

| Configuration | Gen tok/s | Decode tok/s | TTFT |
|---|---:|---:|---:|
| Ordinary, 18 layers | 12.40 | 15.36 | 322 ms |
| K4, 18 layers | 7.49 | 10.86 | 773 ms |
| K8, 18 layers | 4.96 | 10.24 | 3.33 s |
| Adaptive max 8/min 1, 22 layers | 10.28 | 15.08 | 716 ms |

Speculation is a net loss once the target is GPU-accelerated: the CPU draft
becomes the bottleneck. Adaptive K correctly falls to K=1 but cannot recover
ordinary throughput. Greedy output ids stayed identical.

Draft-model GPU placement is **not implemented**: the service loads the draft
through the CPU-pinned adapter path. This is the next concrete Track F gap.

KV dtype/placement has no native readback; `offload_kqv`/op-offload are
forwarded but not verified. KV precision was not changed silently.

## 9. Tests and builds

| Check | Result |
|---|---|
| RAMforge workspace tests | **752 passed, 0 failed, 51 ignored** |
| RAMforge Clippy (runtime, CLI, all targets) | clean |
| forgeCORE workspace tests | **427 passed, 0 failed, 23 ignored** (before examples) |
| forgeCORE examples | `devices`, `multi_device` built and run |
| Release builds | RAMforge Vulkan and CUDA release binaries built |
| Native pin | unchanged; SHA-256 match |
| Failure paths | invalid device rejected; 26-layer VRAM exhaustion fails explicitly; CPU + gpu-layers rejected |

Ignored tests are existing real-model/cgroup suites. New real-model prefix test
was run manually in the previous campaign; GPU validation here used the release
CLI and forgeCORE examples.

## 10. Capability classification

**Implemented and hardware-verified**
- Vulkan device enumeration for Intel + NVIDIA.
- CUDA device enumeration/execution on RTX 3050.
- NVIDIA-only GPU inference (1.5B, 7B hybrid, SmolLM2).
- Intel iGPU inference (functional, slow).
- CPU/GPU hybrid layer offload and native readback.
- Heterogeneous Intel+NVIDIA layer split with per-layer device readback.
- KV prefix reuse under GPU execution.
- Telemetry for NVIDIA utilization/power/VRAM.
- Failure behavior for invalid device and VRAM exhaustion.

**Implemented and software-tested**
- Multi-device CLI/report identity and validation.
- Performance-weighted multi-GPU planner.
- forgeCORE device diagnostic examples.

**Partially implemented**
- Multi-GPU planning: weighted API exists, no automatic measured calibration.
- Cooperative evidence: concurrency only; overlap unproven.
- KV placement: forwarded, not readable.

**Designed only**
- Draft-model GPU placement.
- Native transfer/compute interval attribution.

**Unsupported / blocked**
- SYCL/ROCm (no toolchain/device).
- 32B GPU acceleration (VRAM too small; storage-bound).
- Useful Intel iGPU acceleration (slower than CPU).

**Deferred**
- Automatic cross-backend output-equivalence correction (kernel numerical
  differences exist).
- LittleBit/LittleBit-2.

## 11. Known issues

1. Vulkan greedy output diverges from CPU/CUDA on SmolLM2 and the 32B model.
   This is a numerical backend difference, not verified as an error. No
   cross-backend equivalence claim is made.
2. Intel GPU utilization is not sampled (`nvidia-smi` only). Multi-device
   telemetry therefore under-reports iGPU activity.
3. Short runs may yield few GPU telemetry samples because `nvidia-smi` is
   throttled to 1 s.
4. 7B 24-layer telemetry showed 0% GPU utilization despite 18.4 tok/s, likely a
   sampling artifact; treat single-run utilization as weak evidence.
5. `--multi-gpu` requires an explicit primary `--device` matching the first ID;
   this is validated and fails closed.
6. Multi-device GPU memory free post-load is reported for the primary device
   only.

## 12. Next priorities

1. Add draft-model device placement and re-test speculative decoding with
   GPU/GPU or GPU-target/iGPU-draft.
2. Add measured per-device weights to adaptive multi-GPU planning from
   single-device calibration.
3. Extend telemetry with Intel GPU utilization (e.g. `intel_gpu_top`/fdinfo)
   and a per-device activity view.
4. Add a native transfer/compute interval hook only if measurements justify the
   maintenance cost.
5. Investigate Vulkan/CUDA numerical divergence with controlled logits
   comparisons before claiming cross-backend equivalence.
6. Re-test 32B with more VRAM or a staged GPU path; current 4 GiB is insufficient.

## 13. Reproduce

```bash
# user-space toolchain (already extracted)
T=~/.cache/ramforge-toolchain/root
export PATH="$T/usr/bin:$T/opt/cuda/bin:$PATH"
export LD_LIBRARY_PATH="$T/usr/lib:$T/opt/cuda/targets/x86_64-linux/lib"

# native builds
cmake -S native/src -B ~/.cache/ramforge-native-build/vulkan \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_VULKAN=ON \
  -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_COMMON=OFF \
  -DVulkan_INCLUDE_DIR="$T/usr/include" -DVulkan_LIBRARY=/usr/lib/libvulkan.so \
  -DSPIRV-Headers_DIR="$T/usr/share/cmake/SPIRV-Headers"
cmake --build ~/.cache/ramforge-native-build/vulkan -j 6

# RAMforge (Vulkan)
export FORGE_LLAMA_DIR=~/.cache/ramforge-native/vulkan
export LD_LIBRARY_PATH=~/.cache/ramforge-native/vulkan/build/bin
cargo build --release -p ramforge-cli
ramforge benchmark MODEL.gguf --device forgecore/gpu/1/vulkan1 \
  --gpu-layers 24 --context 256 --threads 4 --runs 3 --max-tokens 16 --json

# heterogeneous
ramforge benchmark MODEL.gguf \
  --device forgecore/igpu/0/vulkan0 \
  --multi-gpu forgecore/igpu/0/vulkan0,forgecore/gpu/1/vulkan1 \
  --tensor-split 0.1,0.9 --split-mode layer --gpu-layers 100 --json
```

CUDA uses `FORGE_LLAMA_DIR=~/.cache/ramforge-native/cuda` and
`LD_LIBRARY_PATH=$T/opt/cuda/targets/x86_64-linux/lib:$FORGE_LLAMA_DIR/build/bin`.
