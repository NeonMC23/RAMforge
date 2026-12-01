# Hardware Orchestration Campaign — 2026-12-01

**Scope:** hardware discovery, runtime telemetry, adaptive planning, tier-aware
residency, cooperative-execution evidence, KV/context handling, and adaptive
speculative decoding.
**Native pin:** `7fe450e19305b828c199d602c23a8337aaa1f03b`, unchanged.
**Host:** CachyOS on the Acer Nitro AN515-57.

This report distinguishes implemented, unit-tested, hardware-validated, and
simulated work. It does not treat a compiling enum or a plan as execution.

## 1. Repository state

| Repository | Path | Branch | Campaign start | Campaign end |
|---|---|---|---|---|
| root `forge` | `~/Documents/CODE LOCAL/forge` | `main` | `474ede1` | see the final session summary / `git log` |
| `RAMforge` | `~/Documents/CODE LOCAL/forge/RAMforge` | `main` | `61182c1` | see `git log -1` |
| `forgeCORE` | `~/Documents/CODE LOCAL/forge/forgeCORE` | `main` | `45bf95f` | `631cbae` + follow-ups |
| native | `~/Documents/CODE LOCAL/forge/native/src` | pinned | `7fe450e…` | `7fe450e…` |

Native verification at the end of the campaign:

- 12 modified integration files, 2,449 insertions / 2 deletions
- content diff SHA-256
  `d8708f96fda9b0c77f8af5f8e53008481bc5de012ecdba9822a7e06ec5c71d7d`

No native source file was reset, cleaned, rebased, or overwritten. Only two
broken MSYS-style symlink stubs in the prebuilt `native/build*/bin` directories
were replaced with real symlinks so the existing libraries could be linked; no
source, model, or user data changed.

## 2. Environment audit (CachyOS)

| Item | Observed |
|---|---|
| OS / kernel | CachyOS, Linux `7.3.6-1-cachyos` |
| CPU | Intel Core i5-11400H, 6 cores / 12 threads, AVX2 + AVX-512 |
| RAM | 15 GiB total; ~11 GiB available at rest |
| Swap | 15.4 GiB zram only; no disk swap; 1–5 GiB used under load |
| dGPU | NVIDIA RTX 3050 Laptop, GA107M, 4,096 MiB, driver 620.73.04 |
| iGPU | Intel TigerLake-H GT1 UHD Graphics, `i915`, `/dev/dri/card1` |
| NVIDIA runtime | driver + `nvidia-smi` work; **CUDA runtime/cuBLAS are absent** |
| ggml backends | CPU build registers CPU only; CUDA build links `libcudart.so.13` which is not installed |
| Model storage | `/home` on `nvme1n1p2` (HFM512GD3JX016N, 476 GB, btrfs) |
| 990 PRO | `nvme0n1p1`, 1.8 TB btrfs, **unmounted** |
| HDDs | four rotational NTFS partitions, all behind a **USB 2.0 hub**, unmounted |

The iGPU is enabled and visible to the OS but **not usable by the current
inference build**: no Vulkan/SYCL backend is registered. The dGPU is detected
and reported with VRAM, temperature, power, clocks and PCIe link, but no CUDA
runtime means no GPU inference can be executed in this session. This is a
software/toolkit blocker, not a hardware absence.

### Storage devices (read-only inventory)

| Device | Size | Tier | Transport | Filesystem | Mounted |
|---|---:|---|---|---|---|
| `nvme1n1p2` | 476 GB | NVMe SSD | NVMe | btrfs | `/`, `/home`, … |
| `nvme0n1p1` | 1.8 TB | NVMe SSD | NVMe | btrfs | no |
| `sda1` | 466 GB | HDD | USB 2.0 | NTFS | no |
| `sdb1` | 1.8 TB | HDD | USB 2.0 | NTFS | no |
| `sdc1` | 932 GB | HDD | USB 2.0 | NTFS | no |
| `sdd1` | 932 GB | HDD | USB 2.0 | NTFS | no |

The four HDDs share a 480 Mbit/s USB 2.0 hub. Their theoretical ceiling is about
60 MB/s and realistic throughput is lower, shared across four drives. They are
valid for a *storage-tier* benchmark after authorization, but they are not a
viable backing store for a 20 GB model that must stream every forward pass.

## 3. Track 1 — hardware capability and telemetry

### Implemented

- `machine_profile/gpu.rs`: OS-level GPU inventory independent of the inference
  backend. It reads DRM sysfs (vendor/device/driver/PCI address/PCIe link),
  queries `nvidia-smi` with a 2.5 s timeout, resolves names from `pci.ids`, and
  classifies integrated/discrete/virtual devices. A GPU is reported even when no
  backend can use it (`backend_selectable = false`).
- `machine_profile/storage_devices.rs`: whole-block-device and partition
  inventory, including unmounted devices; rotational/transport/model/mount/free
  space. Read-only: it never mounts, probes privileged metadata, or writes.
- `HardwareProfile` now includes detected-but-unusable GPUs (explicit
  `unavailable` backend) and notes for rotational storage and integrated GPUs.
  `max_free_vram_bytes()` only considers selectable devices, so planning cannot
  budget VRAM from an unusable GPU.
- `telemetry.rs`: bounded background sampler. Per-core CPU utilization,
  user/system/iowait split, memory/swap/pressure, NVIDIA utilization/VRAM/
  temperature/power/clocks, per-device storage read bytes, rate and latency.
  `nvidia-smi` is throttled to at most once per second; `/proc` is sampled at
  50 ms during benchmarks. Missing values stay `None`.
- Benchmark runs carry `telemetry` plus a coarse `cooperative` summary.

### Evidence

On this host the profile reports:

- `drm:card1` Intel UHD (integrated, i915, no backends, VRAM unknown)
- `drm:card2` NVIDIA RTX 3050 (discrete, 4 GiB, ~3.9 GiB free, 53 °C,
  ~6.9 W idle, PCIe gen 1 × 8 current / gen 4 × 16 max, backends `[]`)

A 32B CPU run sampled 1,110 telemetry points: CPU busy mean 30.4%, **iowait
31.5%**, system 22.3%, user 8.7%; NVMe read mean 2.54 GB/s at 1.58 ms mean
latency; memory full-stall pressure peaked at 1.7%; swap peaked at 4.7 GB.

## 4. Track 2 — adaptive hardware orchestration

### Implemented

- GPU/staged placement candidates are generated **before** speculative K
  sweeps. Previously a CPU baseline with four K values could fill the
  eight-candidate budget and silently drop every GPU option.
- GPU placement uses the executable device with the most free VRAM (not the
  first enumerated), offers full-fit and half-fit (hybrid) placements, and
  reports partial placement as `hybrid`, not `gpu`.
- Candidate budgets recompute KV bytes for that candidate's KV dtype instead of
  inheriting the baseline estimate.
- Thread candidates include both physical-core and logical-CPU counts.
- `multi_gpu.rs`: proportional layer-split planning from free VRAM, exact
  largest-remainder layer allocation, normalized tensor split, CPU overflow,
  and explicit `hardware_validated = false`.
- forgeCORE adapter now forwards `gpu_device_indices`, `split_mode`, `main_gpu`
  and `tensor_split`, with validate-before-load checks (unique devices, non-zero
  layers, a real split mode, matching tensor-split length/values).
- forgeCORE `DeviceInfo` now carries the native device id and capability flags
  (async compute, events, host buffers, caller-pointer wrapping, mmap).

### Status

Planning is implemented and unit-tested. Multi-GPU **execution is wired but not
validated**: no machine in this campaign had two selectable inference devices,
and CUDA execution is blocked by the missing runtime.

## 5. Track 3 — dynamic memory and residency

### Implemented

- `residency_plan.rs` + `ramforge residency-plan`:
  - tiers: HDD, SATA SSD, USB storage, NVMe, network, memory-backed, virtual,
    host RAM, VRAM;
  - data states: stored/mapped/resident/staged/pinned/in-transfer/evicted/
    unknown;
  - separates reclaimable file-backed weights from non-reclaimable KV, draft
    and runtime overhead;
  - admission is `within-budget`, `within-budget-with-assumptions`, `risky`,
    `infeasible`, or `unknown`;
  - per-forward storage-read estimate with a **named origin** (measured
    benchmark vs tier default) and a stated page-cache assumption;
  - never allocates, pins, mounts, evicts, or writes.
- `plan_expert_residency` (Track 3/MoE): ranks hot `(layer, expert)` slots from
  read-only routing observations, reports LRU and offline-frequency simulated
  hit rates, and is explicitly **non-executable**. The blocker is stated: the
  native page API operates on whole tensor indices, and routing is known only
  after the top-k tensor is produced.

### 32B plan evidence

`ramforge residency-plan` on the 19.85 GB 32B model with a 10 GiB budget:

- storage tier NVMe, model stored; host mapped window ~11.7 GB
- non-reclaimable host bytes ~0.57 GB (KV + draft + 512 MiB overhead)
- admission `within-budget-with-assumptions`
- estimated per-forward storage reads **13.7 GB**, 6.9 s at the 2 GB/s tier
  default

The measured 32B CPU run read 17.3 GB per token and decoded at ~0.135 tok/s
(7.4 s/token). The estimate is conservative in the right direction and within
~20% of observed I/O per token.

## 6. Track 4 — CPU/GPU cooperative execution

### Native audit

The pinned backend exposes asynchronous graph submission internally and an
execution-quiescence contract for page release, but no safe hook that attributes
transfer and compute intervals. Staging is prepared before context creation;
there is no intra-decode layer-substitution pipeline that RAMforge can schedule
against the native graph. `DeviceCaps.async_compute/events/host_buffer` are now
visible, but they are capability flags, not a scheduling API.

### Implemented

- `cooperative.rs` records a per-run verdict (`cpu_only`, `gpu_only`,
  `concurrent_cpu_gpu`, `neither`, `unknown`), CPU/GPU utilization, iowait, GPU
  idle samples, storage read volume/rate, and notes.
- `overlap_proven` is always false. Concurrent samples are explicitly described
  as concurrency, not useful overlap.

### Finding

The 32B CPU run had 31.5% iowait and <5% GPU utilization: there is real idle
time that a safe pipeline could target, but no native hook exists at this pin.
A future extension would need a measured transfer/compute interval interface and
must preserve graph dependencies. No native patch was added.

## 7. Track 5 — KV cache and context

### Implemented

- Native session readback (context/batch/ubatch/threads/sequences) and whether
  KV options were forwarded are now stored per benchmark. Applied-plan
  verification uses native readback instead of the resolved plan.
- Performance identity includes flash attention, KQV offload, op offload and
  resolved context/batch/sequence values (`performance_identity_with_plan`),
  schema 4.
- The service hierarchy path marks KV unknown when the planned dtype cannot be
  sized; it no longer silently reports an f16 estimate for a q8 plan.
- `open_selected_context` no longer discards the caller's context policy.
- **KV prefix reuse** (opt-in): the context retains prompt-token identity;
  a later request with a common prefix trims KV to the longest common prefix
  (always keeping one token for logits) and prefills only the suffix. Identity
  covers model path, context, batch, KV dtype and flash attention. A failed trim
  fails closed.

### Hardware evidence

Qwen2.5-1.5B Q4_0, CPU, 50-token prompt, 8 generated tokens, two runs:

| Mode | Run | Reused prompt tokens | TTFT | Output ids |
|---|---|---:|---:|---|
| off | 0 | 0 | 201.4 ms | identical |
| off | 1 | 0 | 210.4 ms | identical |
| on | 0 | 0 | 213.8 ms | identical |
| on | 1 | 49 | **29.5 ms** | identical |

Repeated-prefix TTFT fell by 86% with byte-identical output. This is a
single-model CPU validation; it does not prove GPU KV reuse.

A real-model correctness test (`prefix_reuse_matches_fresh_generation`, ignored
by default) generates a second prompt that only shares a partial prefix and
compares its greedy ids against a fresh service; it passed on Qwen2.5-1.5B.

The speculative path shares the same prefix logic and trims both target and
draft KV. Qwen2.5-7B + 1.5B draft, K4, 8 tokens, CPU: second-run TTFT 932.5 ms
without reuse and **389.9 ms** with reuse (18 prompt tokens reused), generation
4.86 → 7.57 tok/s, identical output ids.

## 8. Track 6 — speculative decoding 2.0

### Implemented

- Opt-in adaptive K with a measured cost model:
  - Laplace-smoothed per-position acceptance;
  - measured target-forward and draft-token times;
  - target-batch cost shape inferred from measured per-position time
    (compute-shaped for resident targets, flat for out-of-core storage-bound
    targets);
  - gradual exploration (+4 per decision), 2% improvement margin;
  - starts at the floor for resident models and at the maximum for out-of-core
    models; the cost model can lower K after a round.
- Adaptive plans emit one adaptive speculative candidate before fixed-K sweeps.
- Every decision and the per-round K history are recorded in
  `SpeculativeStats`.
- `--adaptive-k` and `--min-draft-tokens` on the benchmark CLI; fixed-K behavior
  is unchanged when the feature is off.

### Benchmarks

All runs: greedy decoding, exact token-id verification, CPU, 6 threads,
Qwen2.5 tokenizer family, same prompt. 32B runs are exploratory single runs;
7B runs are two or three runs.

**Qwen2.5-7B Q4_K_M target + Qwen2.5-1.5B Q4_0 draft, 32 tokens**

| Configuration | Generation tok/s | Decode tok/s | TTFT | Identical ids |
|---|---:|---:|---:|---|
| Ordinary | **8.02** | 8.67 | 0.44 s | yes |
| Fixed K4 | 7.35 | 8.66 | 0.78 s | yes |
| Fixed K8 | 5.23 | 6.08 | 1.13 s | yes |
| Fixed K12 | 4.07 | 4.65 | 1.24 s | yes |
| Adaptive, max 12, min 1 | 7.16 (3 runs) | — | 0.65 s | yes |

The cost model correctly rejects expensive speculation on this memory-resident
target; ordinary decoding remains the best system choice. Fixed K12 is 2× worse
and adaptive avoids that failure, but does not beat ordinary.

**Qwen2.5-Coder-32B Q4_K_M, CPU out-of-core, 8 tokens**

| Configuration | Generation tok/s | Decode tok/s | Reads | Identical ids |
|---|---:|---:|---:|---|
| Ordinary | 0.134 | 0.135 | 138.7 GB | baseline |
| Fixed K4 | 0.243 | 0.423 | 76.6 GB | yes |
| Fixed K8 | **0.332** | **0.889** | **48.5 GB** | yes |
| Adaptive, max 8, min 4 | 0.246 | 0.439 | 73.0 GB | yes |

**32B, 16 tokens (exploratory)**

| Configuration | Generation tok/s | Reads | Rounds |
|---|---:|---:|---:|
| Fixed K8 | **0.382** | 90.4 GB | 4 |
| Adaptive seeded, max 12, min 4 | 0.336 | 97.2 GB | 4 |

Fixed K8 is the best short-horizon choice; adaptive exploration needs longer
runs to amortize. Both speculative paths preserve exact token ids and cut
storage reads substantially. This is a genuine win on the storage-bound target
(2.5–2.8× generation, 6.6× decode at K8) and a negative result on the
memory-resident target.

## 9. Artifact changes

### RAMforge

- `crates/ramforge-runtime/src/machine_profile/gpu.rs` (new)
- `crates/ramforge-runtime/src/machine_profile/storage_devices.rs` (new)
- `crates/ramforge-runtime/src/telemetry.rs` (new)
- `crates/ramforge-runtime/src/residency_plan.rs` (new)
- `crates/ramforge-runtime/src/multi_gpu.rs` (new)
- `crates/ramforge-runtime/src/cooperative.rs` (new)
- `machine_profile.rs`, `profiling.rs`, `benchmark_runner.rs`,
  `inference_service.rs`, `speculative.rs`, `moe_routing.rs`,
  `adaptive/engine.rs`, `adaptive/plan.rs`, `forgecore.rs`, `service_server.rs`,
  `execution.rs`, `lib.rs`, CLI `main.rs`.

### forgeCORE

- `crates/forge-core/src/device.rs`: device id + capability flags in the safe
  device snapshot, `DeviceCaps` accessors/Default, snapshot/props consistency
  tests.
- RAMforge pin moved to `631cbae`.

## 10. Capability matrix

| Capability | State | Evidence |
|---|---|---|
| CPU hardware discovery | implemented, hardware-validated | machine profile |
| iGPU/dGPU inventory | implemented, hardware-validated | 2 DRM GPUs, VRAM/PCIe/temp |
| NVIDIA telemetry | implemented, hardware-validated | nvidia-smi sampling |
| Per-core CPU/iowait telemetry | implemented, hardware-validated | 7 samples/run, 32B 1,110 |
| Storage device inventory | implemented, hardware-validated | 6 block devices, 4 HDDs |
| GPU inference | **blocked** | no CUDA runtime; no Vulkan build |
| iGPU inference | **blocked** | no registered backend |
| CPU/GPU hybrid execution | **blocked** | GPU execution unavailable |
| Multi-GPU planning | implemented, unit-tested, not hardware-validated | proportional plan |
| Multi-GPU execution forwarding | implemented, not validated | split mode/tensor split |
| Tier-aware residency plan | implemented, unit-tested, CPU-validated | 32B plan vs reads |
| Native layer staging | existing, not exercised (no CUDA) | prior campaigns |
| Expert residency policy | implemented, advisory only | non-executable blocker |
| KV prefix reuse | implemented, CPU-validated | 210 ms → 29.5 ms |
| Quantized KV accounting | implemented, plan/estimate only | no native getter |
| Cooperative overlap proof | **not implemented** | `overlap_proven=false` |
| Adaptive speculative K | implemented, hardware-validated | 7B and 32B tables |
| Sampling-preserving speculation | **not implemented** | greedy only |
| HDD-backed inference | **not tested / not authorized** | proposal below |

## 11. HDD experiment proposal (no writes performed)

All four HDDs are on a **USB 2.0** hub. A 20 GB model cannot be streamed from
that tier at useful speed. If the owner still wants a tier measurement:

1. Device: `/dev/sdb1` (1.8 TB, `ST2000VN004`, NTFS, rotational, USB 2.0).
2. Current filesystem/mount: NTFS, **unmounted**; free space cannot be read
   without mounting.
3. Existing data: unknown without a read-only mount; no file was inspected,
   moved, or modified.
4. Proposed destination after authorization: a new directory such as
   `/mnt/ramforge-hdd-probe/`, containing exactly one file
   `ramforge-read-probe.bin` (256 MiB) created by the campaign.
5. Required writes: mount (state change), create 256 MiB patterned file, fsync,
   read it back buffered and with `O_DIRECT`, then remove only that file.
   No model copy, no format, no partition change, no boot/encryption change.
6. Integrity: SHA-256 of the in-memory pattern before write and of the read-back
   file; require equality; report throughput and latency; remove the probe file.
7. Expected result: ~20–40 MB/s, far below the NVMe tier. Recommendation: use
   an internal SATA/NVMe device for any serious tier experiment, or test the
   USB HDD only as a "slowest tier" robustness case.

No mount, write, format, copy, or cache drop was performed. The 990 PRO
(`nvme0n1p1`) is also unmounted; using it would require explicit authorization
and a destination/cleanup plan.

## 11.5 Tests and validation

| Target | Result |
|---|---|
| RAMforge `cargo test --workspace` | **748 passed, 0 failed, 51 ignored** |
| forgeCORE `cargo test --workspace` | **427 passed, 0 failed, 23 ignored** |
| RAMforge Clippy (`ramforge-runtime`, `ramforge-cli`, all targets) | clean |
| forgeCORE Clippy (`forge-core`, all targets) | one pre-existing loop-index warning in context code, not introduced here |
| Release build | `ramforge` release binary built and used for all reported benchmarks |
| Real-model prefix correctness | ignored test run manually on Qwen2.5-1.5B; partial-prefix ids matched fresh generation |
| Native integrity | pin unchanged; 12 files; +2449/−2; SHA-256 match |

Ignored tests are the existing real-model/cgroup/native suites that require
`FORGE_TEST_MODEL`, delegated cgroups, or unavailable GPU runtimes. None were
weakened or converted into synthetic successes.

Campaign code heads at report time: RAMforge `a364f38`, forgeCORE `fe272f5`,
root workspace at the following synchronization commit. Final heads and push
status are reported in the session summary and can be checked with `git log`.

## 12. Limitations and next steps

1. **Install/authorize CUDA runtime** (or build a Vulkan backend) to validate
   GPU, hybrid and multi-device paths. This is the largest blocker.
2. **iGPU**: a Vulkan build could expose Intel + NVIDIA as two devices; the
   adapter now forwards split options but no hardware validation exists.
3. **KV placement**: native KV dtype has no getter; placement remains
   native-managed. Prefix reuse currently covers the CPU service path.
4. **MoE movement**: blocked by whole-tensor page APIs and post-top-k routing
   visibility; a native expert-range API is required before any movement.
5. **Cooperative execution**: needs a native transfer/compute interval hook;
   coarse utilization is insufficient to prove overlap.
6. **Speculative decoding**: fixed-K remains better than adaptive on short
   horizons; a preflight gate or longer-horizon controller is needed. Greedy
   only.
7. **Storage**: HDD tier is USB 2.0 on this host; do not generalize this to
   internal SATA HDD performance.
8. **Planner duplication**: legacy `planner.rs` and adaptive/profiling paths
   still overlap; consolidation is desirable but was not attempted.

## 13. Commands

```bash
export FORGE_LLAMA_DIR=/var/tmp/forge-native       # symlink to the workspace native tree
export LD_LIBRARY_PATH="$FORGE_LLAMA_DIR/build/bin"

ramforge machine --json
ramforge residency-plan MODEL.gguf --ram 10G --context 128 --threads 6
ramforge benchmark MODEL.gguf --ram 8G --context 256 --threads 6 \
  --runs 2 --warmup 0 --max-tokens 32 --prefix-reuse --json
ramforge benchmark 32B.gguf --ram 24G --context 256 --threads 6 \
  --runs 1 --warmup 0 --max-tokens 8 --residency off --no-repack --no-prefetch \
  --draft-model 1.5B.gguf --draft-tokens 8 --json
ramforge benchmark 32B.gguf ... --draft-tokens 12 --adaptive-k \
  --min-draft-tokens 4 --json
```

`ramforge residency-plan` and every profiling command are read-only except for
the optional storage benchmark, which writes a temporary file in the chosen
directory; that benchmark was **not** run on any HDD or unmounted device.
