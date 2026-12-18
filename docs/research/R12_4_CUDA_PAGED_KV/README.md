# R12.4 — forgeCORE adoption and native CUDA paged-KV integration

Date: 2026-12-18. Repository: RAMforge. Branch: `main`.
Implementation baseline: `6ac3e8b805801898cc41b247e0e5d44310eb7ba6` (M1 audit
start); `b3020047a0460aa3c3d16d9e05d42dab9302b487` (M2 audit start).
Evidence code revision: `1596edb90d1e85a9f26bc58c792e24bef4d3a061` (M1),
`352820390dc162bd073f190b3d85c141cef436e3` (M2 implementation).

Status: **M1 and M2 complete historically; M3.4 current for the R14 scope** —
model-level CUDA paged-KV execution for Qwen2.5-1.5B Q4_0 with F16 KV, full
CUDA offload, standard Qwen2 attention and the local RTX 3050 with verified
native artifact. M2 added safe multi-sequence pool/ownership hardening,
reuse/eviction, deferred-release quiescence, separate host/device budget
coordination, diagnostics/CLI and explicit COW rejection at the R12.4 pin.
M3 now integrates forgeCORE R14 per-resource deferred-release completion,
native D2D copy, sequence fork/shared ownership and transactional synchronous
COW preparation. M3.1 adds COW-aware admission planning so shared/immutable
pages touched by a decode write reserve COW spare-block demand in the admission
capacity calculation while retaining the manager allocation boundary as the
authoritative check. M3.2 validates full-sequence multi-token/multi-fork COW
execution and lifecycle on the documented Qwen2.5-1.5B/RTX 3050 scope and adds
explicit sequence unload, drain-failure escalation and shared/private ownership
visibility. M3.3 adds multi-model compatibility and structured operational
diagnostics: GGUF-authoritative plan/model/geometry checks, attention-layout
feature classification (MLA/SWA/PLE/soft-cap/ALiBi/heterogeneous/explicit
dimensions), capacity assessment, preserved rollback diagnostics, and real GPU
paged-KV/fork/COW evidence for `llama` SmolLM2-135M and `qwen2moe` fixture
F32/F16/BF16 alongside the Qwen2.5-1.5B `qwen2` baseline. M3.4 hardens the
validated dtype/block-geometry surface: checked block/capacity arithmetic and
manager K/V equality, real-model F16/F32/BF16 fork/COW/lifecycle matrix for
Qwen2.5-1.5B and SmolLM2-135M, block-size 1/3/8 and context/partial-final-block
boundaries, geometry-aware conservative capacity assessment with
`vram_ledger_insufficient_for_context_geometry` and known/unknown capacity
information, additive live admission geometry fields, and clean allocation
rollback. This is a correctness/compatibility milestone, not a performance
claim.

> R15 continuation: operational state/readiness, admission/preflight, failure
> isolation, cleanup/recovery orchestration and read-only CLI status are
> documented separately in
> [`../R15_GPU_OPERATIONAL_RELIABILITY/README.md`](../R15_GPU_OPERATIONAL_RELIABILITY/README.md).
> M3 R14 ownership/copy/fork/COW integration and RTX 3050 evidence are in
> [`M3_R14_OWNERSHIP_AND_COW.md`](M3_R14_OWNERSHIP_AND_COW.md); COW-aware
> admission accounting (M3.1) is in
> [`M31_COW_AWARE_ADMISSION.md`](M31_COW_AWARE_ADMISSION.md). Full-sequence
> multi-fork/multi-token COW execution and lifecycle evidence (M3.2) is in
> [`M32_FULL_SEQUENCE_COW_LIFECYCLE.md`](M32_FULL_SEQUENCE_COW_LIFECYCLE.md).
> Multi-model compatibility/diagnostics evidence (M3.3) is in
> [`M33_MULTI_MODEL_COMPATIBILITY_DIAGNOSTICS.md`](M33_MULTI_MODEL_COMPATIBILITY_DIAGNOSTICS.md).
> Dtype, block-geometry and operational-boundary hardening evidence (M3.4) is
> in
> [`M34_DTYPE_GEOMETRY_BOUNDARY_HARDENING.md`](M34_DTYPE_GEOMETRY_BOUNDARY_HARDENING.md).
> The M1/M2
> evidence below is historical at the R12.4 pin `c7d80731...`; the current
> repository dependency pin is forgeCORE R14 `52dd15a...` with `native-r1211`.
> M2 rejection statements below describe that historical pin, not the current
> M3 behavior.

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
  - M2 adds bounded transition audit (`Reserve`, `Commit`,
    `CancelReservation`, `MarkPendingRelease`, `FinalizeRelease` with event ids,
    reservation ids, names, bytes and state transitions) and counters. Rollback
    of failed reservations remains explicit and audit-visible.
  - The existing `MemoryBudget`/`SharedMemoryBudget` remains the host-memory
    ledger and is neither merged with nor used to represent VRAM.
- `crates/ramforge-runtime/src/budget_coordination.rs`
  - `BudgetCoordinator` snapshots one optional host `SharedMemoryBudget` and
    zero or more per-device `DeviceMemoryBudget`s side by side in
    `HostDeviceBudgetSnapshot`. Sections stay separate; the host section
    reports which lifecycle metrics are unsupported (`reserved` is an alias for
    used; no host reserved/committed/pending states) and an absent host ledger
    is explicit. It never transfers capacity/bytes between domains, never
    fabricates host charges, and states that native model/context/compute
    allocations are outside both ledgers.
- `crates/ramforge-runtime/src/cuda_paged_kv.rs`
  - `CudaPagedKvConfig`, `CudaPagedKvManager`, `CudaPagedKvAttachment`,
    diagnostics snapshots, logit-probe types and cleanup reports.
  - Uses forgeCORE's `GpuPagedKvLayout::validate()` derived geometry as the
    single source of exact K/V block sizes; registers model-level blocks through
    `Context::gpu_paged_kv_*` adapter methods only.
  - M2 pool policy: explicit `free`, `reserved`, `mapped` and
    `pending-release` block states; exclusive mutable sequence ownership with
    logical block bindings, resource/block identities and per-assignment
    generations; duplicate/out-of-range/owned-block table rejection; lazy
    page-boundary extension; bounded free retention (`max_free_blocks`, M1
    default `0`) and deterministic free-LRU eviction (`evict-free-lru` vs
    `reject`); reuse only after native quiescence (zero sequence refs,
    leases/readers/writers/operations and live owner views), with rejection
    counters/reasons. Deferred release stays charged until owner
    `GpuBuffer::info().view_count` reaches zero and native active users are
    clear, then `drain_pending_releases` drops owners and finalizes budget.
  - Snapshot/diagnostics expose active sequences, pool counts, block states,
    per-sequence logical mappings, native generations/leases, reuse/eviction
    counters, pending bytes, consistency check, cleanup-related state and
    historical M2 explicit COW capability (`supported=false`); M3 replaces this
    with the R14 copy/fork/COW path described in
    `M3_R14_OWNERSHIP_AND_COW.md`. forgeCORE retains native resource identity,
    generations, sequence tables, leases, deferred release and observations.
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
  - Exposes snapshots, combined budget, diagnostics, runtime reports, native
    probe, explicit cleanup and contiguous/paged logit probes for evidence.
  - M2 adds multi-sequence service lifecycle APIs: begin/prefill an explicit or
    lowest-free sequence slot, decode continuation tokens on one sequence,
    finish normally to the bounded free pool, cancel/fail with physical block
    release, explicit eviction, drain pending releases, consistency check and
    explicit COW rejection. Decode failure cancels only the failing sequence;
    budget/capacity failure before native decode leaves that sequence at its
    previous valid committed length and leaves sibling sequences untouched.
    `generate()` still preserves M1 default `max_free_blocks=0` cleanup, refuses
    to implicitly wipe active sequences, and only uses free-pool retention when
    configured. `unload()`/`cleanup` unbind/release all active sequences.
  - `ServiceStatus` carries pool counts, counters, pending bytes, clean flag
    and combined budget alongside the existing device budget/cleanup fields.
- `crates/ramforge-runtime/src/cuda_paged_kv_bench.rs` and CLI
  `ramforge kv cuda-paged-bench` / `kv cuda-paged-m2`: real-model evidence
  runners and JSON/human diagnostics. M2 records interleaved multi-sequence
  parity, disjoint blocks, free reuse/generations, deterministic eviction,
  low-budget failure survivor parity, separate host/device budgets, COW
  rejection and cleanup. They never fall back to CPU/contiguous KV and exit
  nonzero if verification fails.

### Threading and lifecycle

All `GpuRuntime`, `GpuBuffer`, paged-KV and `Context` handles remain on the
decode-owning thread. R11.3 async workers remain host-I/O workers only and are
not used to own or call R12 handles. R12.4 operations are eager and
synchronous; cancellation is cooperative between token decodes. No async kernel
cancellation, transfer/compute overlap or performance improvement is claimed.

### Host/device budget semantics and cleanup order

- Host `SharedMemoryBudget`: separate authority for host charges. M1 benchmark
  did not attach one and recorded it as absent; M2 exposes `BudgetCoordinator`
  and service diagnostics with an optional host ledger, and the M2 evidence
  attaches an empty real `SharedMemoryBudget` (capacity set, zero charges) to
  demonstrate separate sections without fabricating host reservations.
- Device ledger: capacity is the configured `--vram` budget or observed free
  bytes at session open; headroom is reserved below capacity (default 128 MiB).
  Only RAMforge-owned paged-KV blocks are charged. Native model/context/compute
  allocations remain native-owned and outside this ledger. Transitions are
  audited; rejected/failed operations do not charge capacity and rollback
  cancels/releases reservations.
- Allocation lifecycle: validate layout/device → reserve exact K+V block bytes →
  `GpuRuntime::allocate_device` owner buffers → create device views → register
  with forgeCORE → commit reservation → retain owner/identity records → bind
  sequence table → unbind before release/reuse/eviction → request native
  release → drop owner buffers → finalize reservation. Deferred releases are
  marked pending and remain charged until owner view_count is zero (and native
  readers/writers/operations are zero), at which point drain drops owners and
  finalizes the reservation. Free retained blocks stay committed/charged and
  are reusable only after the same native-quiescence checks.
- Cleanup order: synchronize/unbind sequences (or cancel/cancel on failure paths)
  → physically release non-retained/pending blocks → drain pending releases →
  verify managed/native consistency and native state zero → verify budget zero →
  verify R12.0 runtime current bytes/in-flight zero → shutdown R12.0 runtime.
  Owner buffers are retained until native views/resources are gone.

## 3. Scope and explicit exclusions

Supported for M1 + M2:

- `qwen2`/standard-attention Qwen2.5-1.5B Q4_0, F16 K/V, full CUDA offload,
  block_tokens 3, context 64 such that prompt/continuation fits available VRAM
  on RTX 3050 Laptop 4 GiB. M1 single-sequence behavior remains the default;
  M2 safely supports multiple independent active sequences (bounded by native
  `n_seq_max`, e.g. 2 in evidence/tests) with unique mutable blocks only.
- Native CUDA paged attention/store and sequence logical-to-physical remapping,
  page-boundary extension, generation changes, mapped-release Busy, stale/missing/
  duplicate/overflow rejection, shared/immutable write rejection, leases and
  deferred release via public forgeCORE R12.4.
- M2 bounded free-block retention/reuse, deterministic LRU eviction of free
  quiescent blocks, native-quiescence lease blocking, owner-view-verified
  deferred release, table/ownership validation, explicit rejection reasons,
  separate host/device budget diagnostics, service multi-sequence lifecycle and
  COW capability rejection.

Explicitly unsupported/not claimed (historical M2 boundary; M3 now supports
the R14 copy/fork/COW scope while retaining these non-claims for other areas):

- M2 had no GPU prefix sharing or copy-on-write (R12.4 had no GPU block-copy/
  COW API; no hidden host copy was added). M3 uses forgeCORE R14 public native
  APIs; see `M3_R14_OWNERSHIP_AND_COW.md`. Async COW commit scheduling,
  in-flight kernel cancellation, host-staged fallback and full real-model COW
  decode coverage remain unclaimed.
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

## 5. M2 real Qwen2.5-1.5B RTX 3050 evidence

Evidence: `results/qwen1_5b_cuda_paged_kv_m2.json` and
`results/qwen1_5b_cuda_paged_kv_m2.log` (code revision
`352820390dc162bd073f190b3d85c141cef436e3`). CLI:
`ramforge kv cuda-paged-m2` with the same model, F16 K/V, block_tokens 3,
context 64, batch 16, 4 threads, max_tokens 4, `--max-free-blocks 8`,
`--eviction-policy evict-free-lru`, `--no-repack --no-prefetch`, device
`cuda:0`, headroom 128 MiB, `n_seq_max=2` (model-level CUDA paged KV).

- Prompt A `"The capital of France is"`, prompt B
  `"The capital of Germany is"`. Contiguous baseline tokens:
  A `[12095, 11, 323, 279, 6722]`, B `[19846, 13, 576, 6722, 315]`.
- Two independent active sequences (slots 0 and 1) began on disjoint blocks:
  A `[1, 2, 3, 4]`, B `[5, 6, 7, 8]`. Interleaved greedy tokens matched the
  contiguous baseline prefix exactly:
  A `[12095, 11, 323, 279]`, B `[19846, 13, 576, 6722]`.
- Active snapshot: 2 active sequences, 8 registered/mapped blocks, 0 free/
  reserved/pending-release, consistency `ok`; native state active sequences 2,
  registered/mapped 8, reads 24,192, token writes 448, metadata transfer
  1,085,184 bytes, native copied bytes `0`, no active readers/writers/ops.
- Device budget active: committed/used/peak 688,128 B (8 × 86,016 B), capacity
  2,816,016,384 B; host `SharedMemoryBudget` attached with zero charges and
  reported separately; native model/context allocations excluded.
- Normal completion of sequence A retained 4 free, reusable blocks still
  charged (budget before/after reuse both 688,128 B) while sibling sequence B
  stayed mapped and untouched. A new independent sequence reused slot 0 and
  blocks `[1, 2, 3, 4]` with assignment generations `[2, 2, 2, 2]`,
  `blocks_reused_total=4`; reused sequence and sibling token parity passed.
- Explicit deterministic free-LRU eviction reclaimed block 5 (86,016 bytes),
  leaving 7 free blocks; policy `evict-free-lru`, no pending releases/errors,
  consistency `ok`; final pre-cleanup snapshot had 7 free blocks/0 mapped/
  0 active sequences and counters `blocks_allocated_total=8`,
  `blocks_bound_total=12`, `blocks_reused_total=4`, `blocks_evicted_total=1`,
  `sequences_completed_total=3`.
- Low-budget second sequence: separate service budget 344,064 B (4 blocks) let
  sequence A use blocks `[1, 2, 3, 4]`; the second sequence was rejected with an
  explicit device-budget error (`available=0`, `used=344064`,
  `active_sequences=1`). Snapshot after failure showed 1 active sequence,
  4 mapped/committed blocks, consistency `ok`, and surviving-sequence next-token
  parity true; cancellation and cleanup left clean state/budget zero.
- COW capability `supported=false`; copy request rejected with explicit
  unsupported-contract error; no copy executed.
- Final cleanup complete `true`: blocks/sequences remaining 0, pending 0,
  budget `602,112 -> 0` B (7 retained free blocks released), accounting ok,
  native after cleanup registered/mapped/active/live/copied 0. R12.0 runtime
  before cleanup reflected the 7 retained owner blocks (602,112 B owned/
  registered/device, inflight 0); cleanup released and shut down the runtime.
  Native probe `supported`, contract 1, loaded CUDA library path/SHA-256 match
  the M1 verified artifact.

M2 GPU test suite additions (`cuda_paged_kv_real`, total 8/8 passed):
manager reuse/LRU/lease-block/quiescence/deferred-release/COW rejection;
low-budget partial-allocation rollback with unique-ownership/duplicate/out-of-range
rejections; service multi-sequence isolation/reuse/cancel/low-budget failure/
unload-active cleanup; M2 real Qwen benchmark.

## 6. Validation summary

- M1 CPU workspace baseline: **1225 passed, 0 failed, 99 ignored**.
- M2 CPU workspace (`cargo test --workspace --locked`): **1230 passed, 0 failed,
  103 ignored** (adds budget coordination/combined-snapshot tests, device
  budget transition audit test, M2 policy default/parsing test; all prior
  forgeCORE adapter/service/dependency contract tests preserved).
- Preserved R11.6 Qwen2.5-1.5B native KV snapshot regression: 3/3 passed.
- Preserved R11.7 DeepSeek-Coder-V2-Lite CPU streaming integration regression:
  1/1 passed, baseline/first/second `[8913]`, prefix reused 5, budget
  `291,117,788 -> 0`.
- Real GPU integration/negative/lifecycle tests (`cuda_paged_kv_real`, 8/8):
  - Qwen real benchmark/behavior/cleanup (M1);
  - Qwen service cancellation, low-budget page-extension failure, repeated
    generation/cleanup/open-close lifecycle (M1);
  - direct manager negative tables/generations/leases/deferred release/
    shared-immutable rejection/mapped Busy/cleanup (M1);
  - `tiny-qwen2moe` fixture paged-KV lifecycle (M1);
  - direct manager reuse, deterministic LRU trim/eviction, lease-blocked reuse,
    owner-view deferred quiescence/drain and COW rejection (M2);
  - low-budget partial-allocation rollback, unique ownership/duplicate/out-of-
    range rejection and surviving-sequence decode (M2);
  - service two-sequence isolation/reuse/cancel/low-budget survivor/unload-
    active cleanup (M2);
  - M2 real Qwen benchmark runner JSON/human evidence (M2).
- M2 targeted clippy/check: runtime compiles clean; clippy reported no
  diagnostics in the modified runtime files (pre-existing repository warnings
  remain separate).

## 7. Reproduction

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

cargo run --locked -p ramforge-cli --bin ramforge -- \
  kv cuda-paged-m2 "$FORGE_TEST_MODEL" \
  --context 64 --batch-tokens 16 --threads 4 --max-tokens 4 --block-tokens 3 \
  --kv-type f16 --device cuda:0 --vram-headroom 128MiB \
  --max-free-blocks 8 --eviction-policy evict-free-lru \
  --no-repack --no-prefetch --json
```

For CPU-only validation set `FORGE_LLAMA_BUILD_DIR=build` and use
`LD_LIBRARY_PATH=$FORGE_LLAMA_DIR/build/bin`, then run
`cargo test --workspace --locked` and the R11.6/R11.7 ignored tests with
`FORGE_TEST_MODEL` pointing at the local Qwen/DeepSeek models.

## 8. Remaining gaps / next milestone

M3 now consumes R14's public GPU block-copy/COW/fork/shared-block and
per-resource deferred-release completion APIs. Deterministic manager/adapter
failure-injection tests cover native-sync failure after COW spare allocation,
stale destination placeholder bind, deferred-release timeout/quiescence and
context-drop completion retention; forgeCORE exposes no hardware CUDA copy
fault-injection or `Failed` release-completion injection hook, so those remain
validation gaps. M3.1 makes decode admission account separately for logical
page growth and deduplicated COW spare destinations from live shared/immutable
ownership (with `cow_spare_capacity_insufficient` diagnostics), while the
manager/budget boundary remains authoritative and low-level explicit prepare,
copy and direct manager calls remain manager-boundary enforced rather than
admission-gated. Manual validation for M3.1 is **NOT TESTED** (automated
hardware evidence only). Remaining gaps/non-claims:

- Quantized KV, MLA/SWA/PLE/multi-position paged attention, mixed CPU/CUDA
  paged placement, async COW commit scheduling, in-flight kernel cancellation
  and shared stream/event adoption remain unsupported/open. M3.3 classifies and
  rejects these metadata features early with structured codes; broader
  real-model/hardware execution beyond the documented Qwen2.5-1.5B, SmolLM2-135M
  and qwen2moe fixture scope remains future work.
- Broader real-model/hardware validation beyond Qwen2.5-1.5B Q4_0,
  SmolLM2-135M Q4_K_M and tiny-qwen2moe fixture on RTX 3050; M3.4 covers
  F16/F32/BF16 fork/COW/lifecycle for these standard-attention models and
  block_tokens 1/3/8 geometry on SmolLM2. Qwen2.5-7B/32B exceed tested 4 GiB
  device capacity and are metadata/config only. M3.3/M3.4 make no performance
  claim and mark no later roadmap stage complete.
- Model-level external dense CUDA weights and quantized dense support; R12.2
  remains standalone F32 matrices.
- Quantized/F16/BF16 CUDA expert hardware validation and a CUDA callback-scoped
  expert demand path; current R12.3 model-level proof is F32 tiny fixture.
- Arbitrary full-model GPU inference and performance claims.

M2 completed the historical paged-KV policy hardening scope. M3 adopts the
forgeCORE R14 native-safe copy/fork/COW and deferred-release completion
contract; subsequent work is broader validation and any separately contracted
asynchronous/overlapped execution capabilities, without claiming them now.
M3.4 completes the bounded paged-KV consolidation (dtype/block-geometry and
capacity boundary hardening). The recommended next RAMforge milestone is
**R12.4 M4 — Dynamic Expert Execution Integration** using existing pinned R14
public APIs (R11.8 CPU callback-scoped external host experts plus R12.3 CUDA
external expert streaming on the F32 tiny fixture with RAMforge device-budget
ownership); callback-scoped CUDA demand binding/async overlap would require a
separate forgeCORE-owned contract. No Dynamic Expert Execution work is
implemented by M3.4.
