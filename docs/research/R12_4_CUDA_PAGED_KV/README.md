# R12.4 — forgeCORE adoption and native CUDA paged-KV integration

Date: 2026-12-18. Repository: RAMforge. Branch: `main`.
Implementation baseline: `6ac3e8b805801898cc41b247e0e5d44310eb7ba6` (clean at audit start).
Evidence code revision: `1596edb90d1e85a9f26bc58c792e24bef4d3a061`.

Status: **M1 complete for the documented scope** — model-level CUDA paged-KV
execution for Qwen2.5-1.5B Q4_0 with F16 KV, full CUDA offload, standard Qwen2
attention and the local RTX 3050 with verified native artifact. This is a
correctness/lifecycle milestone, not a performance claim.

## 1. Dependency and native prerequisite

- forgeCORE dependency revision:
  `c7d80731e0aabf830e402f87699c1d6dacb0509f`.
- Verified as `main` HEAD and `origin/main` (fetched HTTPS remote refs match
  exactly; left/right `0 0`). No forgeCORE push was needed; no forgeCORE file
  was modified by this mission.
- `Cargo.toml`, `Cargo.lock`, `EXPECTED_FORGECORE_REV` in
  `crates/ramforge-runtime/tests/forgecore_dependency_contract.rs`, and the
  dependency contract all agree. `forge-core` remains the only direct
  forgeCORE dependency (`forge-staging`/`forge-sys` only resolve transitively
  from the same pinned Git revision; no path override or `[patch]`).
- Native upstream pin: `v0.5.0`, commit
  `7fe450e19305b828c199d602c23a8337aaa1f03b`.
- 11-patch series, 29 changed files; patch 0011 SHA-256
  `3775f9d4aaca848b1db51afdba6d2721a821d1c2b61d4c9e2eee3248ad1ca8d3`.
- A fresh native tree was produced at
  `/var/tmp/forge-toolchain/native-r124-m1` using forgeCORE's official
  `scripts/setup-native.sh` and `scripts/setup-native-cuda.sh` (cached CUDA
  13.5.37/CMake 4.5.1 toolchain under
  `/home/neon/.cache/ramforge-toolchain/root`, GCC 16.2.1 host compiler).
  `native_patches.py verify-applied` and `verify-series` passed all 29 file
  hashes. The shared workspace `/home/neon/Documents/CODE LOCAL/forge/native`
  build was not used because it is older than the R12.4 patch series.
- Fresh build artifacts:
  - CPU `build/bin/libllama.so.0.5.0` SHA-256
    `3b8e7fb613991dac13c66a99e8169d290e0e0e4aa43a040e7705331beb2b6c17`;
  - CUDA `build-cuda/bin/libggml-cuda.so.0.25.1` SHA-256
    `06d908bbc8e836b847a04a2449b21b0640c1edc35f0b304b5aa3787ae28099df`.
- The rebuilt CUDA artifact hash differs from the historical R12.4 reference
  hash `73436fe3...` recorded in forgeCORE evidence. Its source patch hashes
  match the manifest exactly, all 29 files match, and the rebuilt artifact was
  verified for structure/load and all required symbols. The actual rebuilt
  hash is recorded in `results/native_verification.log` and the evidence JSON.
  `scripts/verify-native-r124.sh` verifies source pin/hashes, CPU libraries,
  CUDA artifact hash (pass `--expected-sha256` for the recorded rebuild) and
  all required R12.2/R12.3/R12.4 procedure symbols:
  - `ggml_backend_cuda_buffer_from_device_ptr`
  - `ggml_backend_cuda_buffer_from_expert_ptrs`
  - `ggml_backend_cuda_buffer_get_expert_ptr`
  - `ggml_cuda_paged_kv_store`, `ggml_cuda_paged_kv_attn`
  - `ggml_backend_cuda_paged_kv_store`, `ggml_backend_cuda_paged_kv_attn`
- The evidence report records the library actually loaded in the process from
  `/proc/self/maps`:
  `/var/tmp/forge-toolchain/native-r124-m1/build-cuda/bin/libggml-cuda.so.0.25.1`,
  SHA-256 `06d908bbc8e836b847a04a2449b21b0640c1edc35f0b304b5aa3787ae28099df`.
- The R12.4 standalone probe (`GpuPagedKv::open` + `shutdown`) returned
  `state=supported`, contract version 1.

## 2. Architecture and ownership boundary

RAMforge implements only policy, orchestration, accounting and diagnostics:

- `crates/ramforge-runtime/src/gpu_runtime.rs`
  - `R12GpuRuntime`: safe owner of `forge_core::GpuRuntime` plus the selected,
    initialized CUDA device. Explicit device selection (`cuda:N`, ordinal,
    name/UUID), typed error mapping, runtime/device reports, loaded CUDA
    library path/SHA-256 inspection, required-proc constants, actual
    `probe_cuda_paged_kv` via public `GpuPagedKv`.
  - `R12CapabilityState::{Supported, Unsupported, RequiresProbe, Unavailable}`
    distinguishes generic CUDA selection from verified R12 procedure support.
- `crates/ramforge-runtime/src/device_budget.rs`
  - `DeviceMemoryBudget`: separate per-device VRAM reservation ledger.
    Tracks reserved, committed and pending-release bytes; reserves before
    allocation, commits after registration, keeps pending-release bytes charged
    until the native resource and owner allocations are gone, rejects capacity
    or headroom overflow, and checks entry/state accounting.
  - The existing `MemoryBudget`/`SharedMemoryBudget` remains the host-memory
    ledger and is neither merged with nor used to represent VRAM.
- `crates/ramforge-runtime/src/cuda_paged_kv.rs`
  - `CudaPagedKvConfig`, `CudaPagedKvManager`, `CudaPagedKvAttachment`,
    diagnostics snapshots, logit-probe types and cleanup reports.
  - Uses forgeCORE's `GpuPagedKvLayout::validate()` derived geometry as the
    single source of exact K/V block sizes; registers model-level blocks through
    `Context::gpu_paged_kv_*` adapter methods only.
  - Initial policy: unique mutable blocks per sequence, lazy page-boundary
    extension, no prefix sharing, no shared immutable/mutable COW mappings;
    `UnsupportedCow`/native rejection is explicit. forgeCORE retains native
    resource identity, generations, sequence tables, leases, deferred release
    and observations.
- `crates/ramforge-runtime/src/forgecore.rs`
  - `ForgeCoreContextOptions.paged_kv` (default `false`) forwards the actual
    forgeCORE option; safe forwarding methods for all model-level
    `Context::gpu_paged_kv_*` operations and leases. No raw FFI.
- `crates/ramforge-runtime/src/inference_service.rs`
  - Opt-in `InferenceService::with_cuda_paged_kv(config)`. The default CPU and
    contiguous-KV paths are unchanged unless explicitly enabled.
  - Opens the model context with `paged_kv=true`, `offload_kqv=true` and
    requires plan/full-CUDA readback. Rejects conflict with R11.6 native KV
    snapshots, draft speculation, multi-device, staged layers, CPU/hybrid plans,
    expert/routing CPU paths, unsupported architecture/MLA/PLE/SWA metadata,
    mismatched/quantized KV dtype, or missing CUDA native support.
  - `generate` starts from a clean unique sequence table, extends at page
    boundaries with new native generations, decodes through normal
    `ForgeCoreSession::decode_tokens`, synchronizes, and releases the sequence
    on success, cancellation, sink error, decode error or extension failure.
  - Exposes snapshots, runtime reports, native probe, explicit cleanup and
    contiguous/paged logit probes for evidence.
- `crates/ramforge-runtime/src/cuda_paged_kv_bench.rs` and CLI
  `ramforge kv cuda-paged-bench`: real-model evidence runner and JSON/human
  diagnostics. It never falls back to CPU/contiguous KV and exits nonzero if
  verification fails.

### Threading and lifecycle

All `GpuRuntime`, `GpuBuffer`, paged-KV and `Context` handles remain on the
decode-owning thread. R11.3 async workers remain host-I/O workers only and are
not used to own or call R12 handles. R12.4 operations are eager and
synchronous; cancellation is cooperative between token decodes. No async kernel
cancellation, transfer/compute overlap or performance improvement is claimed.

### Host/device budget semantics and cleanup order

- Host `SharedMemoryBudget`: not attached to this GPU-only path; evidence
  records it as absent/unchanged rather than fabricating host charges.
- Device ledger: capacity is the configured `--vram` budget or observed free
  bytes at session open; headroom is reserved below capacity (default 128 MiB).
  Only RAMforge-owned paged-KV blocks are charged. Native model/context/compute
  allocations remain native-owned and outside this ledger.
- Allocation lifecycle: validate layout/device → reserve exact K+V block bytes →
  `GpuRuntime::allocate_device` owner buffers → create device views → register
  with forgeCORE → commit reservation → retain owner/identity records → bind
  sequence table → unbind before release → request native release → drop owner
  buffers → finalize reservation; deferred releases remain pending and charged
  until the native resource is gone.
- Cleanup order: synchronize/unbind sequences → release blocks → drain pending
  releases → verify native state zero → verify budget zero → verify R12.0
  runtime current bytes/in-flight zero → shutdown R12.0 runtime. Owner buffers
  are retained until native views/resources are gone.

## 3. Scope and explicit exclusions

Supported for M1:

- `qwen2`/standard-attention Qwen2.5-1.5B Q4_0, F16 K/V, full CUDA offload,
  block_tokens 3, single active sequence (unique mutable blocks), context 64
  such that prompt/continuation fits available VRAM on RTX 3050 Laptop 4 GiB.
- Native CUDA paged attention/store and sequence logical-to-physical remapping,
  page-boundary extension, generation changes, mapped-release Busy, stale/missing/
  duplicate/overflow rejection, shared/immutable write rejection, leases and
  deferred release via public forgeCORE R12.4.

Explicitly unsupported/not claimed:

- GPU prefix sharing or copy-on-write (R12.4 has no GPU block-copy/COW API; no
  hidden host copy was added).
- DeepSeek-Coder-V2-Lite CUDA paged KV (MLA/unsupported architecture and model
  too large for this GPU), Qwen2.5-7B full CUDA placement on this 4 GiB GPU,
  arbitrary model compatibility.
- Quantized KV dtypes, mixed CPU/CUDA paged placement, SWA/PLE/multi-position,
  ALiBi/unsupported architectures, quantized CUDA dense streaming, quantized/
  real CUDA MoE execution, asynchronous native kernel cancellation,
  transfer/compute overlap, general GPU streaming inference, or any performance
  improvement.
- Strict logit parity for Qwen2.5-1.5B Q4_0 is not claimed; behavioral metrics
  are reported against the measured flash-vs-nonflash baseline spread.

## 4. Real Qwen2.5-1.5B RTX 3050 evidence

Evidence: `results/qwen1_5b_cuda_paged_kv.json` and
`results/qwen1_5b_cuda_paged_kv.log` (code revision
`1596edb90d1e85a9f26bc58c792e24bef4d3a061`).

Workload: local
`/mnt/ssd-2tb/models/qwen2.5-1.5b-instruct-q4_0/qwen2.5-1.5b-instruct-q4_0.gguf`,
1,066,227,232 bytes, 339 tensors, Qwen2 dense architecture, 28 layers,
heads 12/2, head_dim 128. Prompt `"The capital of France is"` (5 tokens),
context 64, batch 16, 4 threads, F16 K/V, block_tokens 3, max_tokens 4, full
CUDA offload, `--no-repack --no-prefetch`, device `cuda:0`, headroom 128 MiB.
Layout: K/V row 512 B, layer stride 1536 B, block K/V 43,008 B each, total
86,016 B/block.

- Baseline flash and paged greedy output both `[12095, 11, 323, 279]`, text
  `" Paris, and the"`, equal.
- Step parity (baseline flash vs paged; spread = flash vs non-flash):
  - prompt: argmax 12095 = 12095, top-10 overlap 9/10, diff 1.0376267,
    spread 0.85630417, bound 1.5344563;
  - next1: 11 = 11, overlap 10/10, diff 0.6554289, spread 0.6551566,
    bound 1.2327349;
  - next2: 323 = 323, overlap 10/10, diff 0.9415159, spread 0.91068244,
    bound 1.6160237;
  - next3: 279 = 279, overlap 9/10, diff 0.7820995, spread 0.7524185,
    bound 1.3786278;
  - next4: 6722 = 6722, overlap 8/10, diff 0.63487864, spread 0.7219024,
    bound 1.3328536.
  All argmax equal, overlaps ≥8/10, diffs within `1.5*spread+0.25`.
- Reversed logical-to-physical block binding: max abs logit diff `0.0` across
  all 5 steps (within `1e-5`), proving page-table mapping/direct external reads.
- External first-block zero overwrite (explicit R12.0 transfer evidence step):
  next4 logits changed by `5.921073` (> `1e-2`).
- Native counters before cleanup: `native_attention_paged=true`, registered 3,
  mapped 3, active sequences 1, reads 27,216, token writes 476, metadata
  transfer 1,161,576 bytes, native copied bytes `0`, live resources 3,
  in-flight 0, last table generation 2.
- Device ledger during probe: committed/used 258,048 B (3 blocks), peak
  258,048 B, capacity 2,818,113,536 B, headroom 134,217,728 B.
- Cleanup: each probe cleanup released 3 blocks/1 sequence and left budget 0;
  final cleanup complete `true`, blocks/sequences remaining 0, native
  registered/mapped/sequences/live/copied 0, device budget used 0, R12.0
  runtime current owned/registered/device/in-flight 0 (high-water owned
  301,056 B; cumulative evidence transfer 2 requests/86,016 B from the
  deliberate corruption test). Runtime shutdown succeeded.
- Host shared budget: not attached/absent, recorded explicitly rather than
  claimed.

## 5. Validation summary

- CPU workspace (`cargo test --workspace --locked`): **1225 passed, 0 failed,
  99 ignored** (including new unit tests for device budget, GPU error mapping
  and capability states, layout/preflight rejection, service config/conflict
  checks and dependency contract).
- Preserved R11.6 Qwen2.5-1.5B native KV snapshot regression: 3/3 passed.
- Preserved R11.7 DeepSeek-Coder-V2-Lite CPU streaming integration regression:
  1/1 passed, baseline/first/second `[8913]`, prefix reused 5, budget
  `291,117,788 -> 0`.
- Real GPU integration/negative/lifecycle tests (`cuda_paged_kv_real`, 4/4):
  - Qwen real benchmark/behavior/cleanup;
  - Qwen service cancellation, low-budget page-extension failure, repeated
    generation/cleanup/open-close lifecycle;
  - direct manager negative tables/generations/leases/deferred release/
    shared-immutable rejection/mapped Busy/cleanup;
  - `tiny-qwen2moe` fixture paged-KV lifecycle.
- Targeted clippy exited 0; no new warnings remain in the new/modified R12
  code (pre-existing repository warnings remain separate).

## 6. Reproduction

```sh
export FORGE_LLAMA_DIR=/var/tmp/forge-toolchain/native-r124-m1
export CUDA_HOME=/home/neon/.cache/ramforge-toolchain/root/opt/cuda
export CUDA_PATH="$CUDA_HOME"
export PATH="/home/neon/.cache/ramforge-toolchain/root/usr/bin:$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$FORGE_LLAMA_DIR/build-cuda/bin:$CUDA_HOME/lib64:$CUDA_HOME/targets/x86_64-linux/lib:/home/neon/.cache/ramforge-toolchain/root/usr/lib"
export FORGE_LLAMA_BUILD_DIR=build-cuda

sh scripts/verify-native-r124.sh \
  --root "$FORGE_LLAMA_DIR" \
  --expected-sha256 06d908bbc8e836b847a04a2449b21b0640c1edc35f0b304b5aa3787ae28099df

export FORGE_TEST_MODEL=/mnt/ssd-2tb/models/qwen2.5-1.5b-instruct-q4_0/qwen2.5-1.5b-instruct-q4_0.gguf
export FORGE_TINY_QWEN2MOE="/home/neon/Documents/CODE LOCAL/forge/forgeCORE/crates/forge-core/tests/fixtures/gguf/tiny-qwen2moe.gguf"

cargo test -p ramforge-runtime --test cuda_paged_kv_real --locked -- \
  --ignored --nocapture --test-threads=1

cargo run --locked -p ramforge-cli --bin ramforge -- \
  kv cuda-paged-bench "$FORGE_TEST_MODEL" \
  --context 64 --batch-tokens 16 --threads 4 --max-tokens 4 --block-tokens 3 \
  --kv-type f16 --device cuda:0 --vram-headroom 128MiB \
  --no-repack --no-prefetch --json
```

For CPU-only validation set `FORGE_LLAMA_BUILD_DIR=build` and use
`LD_LIBRARY_PATH=$FORGE_LLAMA_DIR/build/bin`, then run
`cargo test --workspace --locked` and the R11.6/R11.7 ignored tests with
`FORGE_TEST_MODEL` pointing at the local Qwen/DeepSeek models.

## 7. Remaining forgeCORE gaps / next milestone

Still forgeCORE's responsibility and not claimed by RAMforge:

- GPU block-copy/COW support for shared paged-KV prefixes and multi-sequence
  sharing; quantized KV; MLA/SWA/PLE/multi-position paged attention; mixed
  CPU/CUDA paged placement; async completion/cancellation/fence contracts and
  shared stream/event adoption.
- Model-level external dense CUDA weights and quantized dense support; R12.2
  remains standalone F32 matrices.
- Quantized/F16/BF16 CUDA expert hardware validation and a CUDA callback-scoped
  expert demand path; current R12.3 model-level proof is F32 tiny fixture.
- Arbitrary full-model GPU inference and performance claims.

The next appropriate milestone is **M2: paged-KV policy hardening** —
multi-sequence isolation, retained-prefix/COW design only after a native-safe
GPU block-copy contract exists, safe block reuse/eviction, and unified
host/device orchestration/reporting across R12.0–R12.4 without claiming later
stages complete.
