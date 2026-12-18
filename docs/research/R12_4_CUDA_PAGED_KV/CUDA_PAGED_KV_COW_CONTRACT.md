# CUDA paged-KV COW / GPU block-copy contract preparation (M2)

> Historical R12.4/M2 note: this document describes the missing native contract
> at the M2 audit pin `c7d80731...`. The current repository dependency pin is
> forgeCORE R14 `52dd15a...`, and **M3 now implements the copy/fork/COW and
> per-resource deferred-release completion scope** documented in
> [`M3_R14_OWNERSHIP_AND_COW.md`](M3_R14_OWNERSHIP_AND_COW.md). The rejection
> and contract-gap text below is historical M2 context, not the current R14
> behavior. R15 itself added no COW; M3 integrates R14 separately.

Date: 2026-12-18. Historical scope: design and explicit rejection preparation
for future GPU prefix sharing / copy-on-write (COW) at the R12.4 pin. At that
pin it was **not implemented**; M3 supersedes this historically by integrating
forgeCORE R14 (`M3_R14_OWNERSHIP_AND_COW.md`).

## 1. What pinned forgeCORE R12.4 provides

Pinned revision: `c7d80731e0aabf830e402f87699c1d6dacb0509f`.

Public model-level CUDA paged-KV APIs cover:

- layout/block registration (`GpuPagedKvLayout`, `GpuPagedKvBlockDescriptor`),
- unique mutable block binding per sequence (`gpu_paged_kv_bind_sequence`,
  `gpu_paged_kv_unbind_sequence`),
- native store/attention and sequence-table validation,
- read/write/operation leases and native observations,
- explicit block release with deferred outcome when native retainers remain.

Pinned native behavior relevant to sharing:

- sequence tables are validated per sequence generation;
- a mutable block referenced by more than one sequence can be bound, but appends
  that would write a shared mutable block are rejected as requiring COW;
- immutable blocks reject writes as requiring COW;
- no public GPU block-copy, clone, fork, or COW primitive exists in R12.4;
- `release_block` removes a block from `gpu_paged_kv_resources()` immediately
  even when retention defers physical payload destruction.

Therefore RAMforge M2 enforces **unique mutable block ownership per sequence**
and keeps prefix sharing / COW unsupported.

## 2. Missing forgeCORE contract

A future native-safe GPU block-copy/COW contract must be public, safe and
observable. Minimum requirements:

1. **Identity and validation**
   - source and destination resource ids + generations (and block ids/generations
     if mapped), checked against the same runtime, device, paged-KV layout,
     dtype, `block_tokens`, geometry and layer count;
   - explicit source mutability/immutability and destination state validation
     (destination must be unbound/unmapped or COW-owned from the sequence);
   - rejection when source/destination sequences or generations are stale.
2. **Device-to-device semantics**
   - native CUDA D2D copy/kernel or copy-on-write page-table operation with no
     hidden host staging or RAMforge-side driver calls;
   - exact copy of full K and V block payloads for all layers, or an explicit
     native page-table fork with verified immutable backing;
   - synchronization/completion contract (synchronous operation or waitable
     token) integrated with the decode owner-thread quiescence boundary.
3. **Lease/operation integration**
   - source/destination participation in native streaming leases and operation
     tokens; COW write path must not mutate a shared source;
   - deterministic Busy/lease errors and safe cancellation/rollback semantics if
     copy or sequence-table update fails partway.
4. **Accounting/observability**
   - native `copied_bytes` and operation counters reflecting the copy (or zero
     for a true native COW page-map move, explicitly distinguished);
   - observation of source/destination states, generations, sequence refs and
     deferred release completion;
   - direct query for deferred-release completion (currently RAMforge infers
     this from owner `GpuBuffer::info().view_count` plus native lease/operation
     observations, because released blocks leave the active resource list).
5. **Sequence/table semantics**
   - explicit bind/fork API semantics and generation rules for shared immutable
     source blocks and private mutable destinations;
   - rules for releasing/evicting source/destination blocks, refcounts and
     deferred destruction while sharing remains active;
   - explicit errors for unsupported sharing (e.g. quantized KV, unsupported
     architectures, mixed placement).

## 3. RAMforge-prepared interface and invariants

Current public interfaces already make capability and rejection explicit:

- `CudaPagedKvCowCapability { supported: false, required_native_contract, reason }`
  returned by `CudaPagedKvManager::cow_capability()` and service diagnostics;
- `CudaPagedKvManager::copy_block_for_cow(...) -> Err(UnsupportedCow)` and
  `InferenceService::cuda_paged_kv_copy_block(...) -> Err(UnsupportedExecution)`;
- `CudaPagedKvSnapshot.blocks[*].reuse_rejection_reason` and native
  observations expose shared/immutable/lease blockers;
- assignment generations, block/resource identities and sequence logical
  mappings provide the bookkeeping shape needed later to distinguish a source
  prefix binding from a COW-private destination binding.

Future implementation invariants (when a native contract exists):

- never emulate COW with host staging copies or direct raw FFI;
- charge destination block VRAM separately in `DeviceMemoryBudget`; source
  blocks stay charged according to ownership/refcount/sharing policy;
- only copy/fork when the source is natively quiescent or covered by the
  native copy contract's lease rules; never overwrite a mapped mutable source;
- advance destination assignment/block generations on reuse and validate
  stale identities;
- keep deferred destruction charged until native objects and owner views are
  actually gone;
- surface deterministic rejection reasons in snapshots, status and CLI JSON,
  and clean up sequences/blocks/budget/native state to zero on failure.

## 4. Current M2 validation of the rejection boundary

- Direct manager test asserts `cow_capability().supported == false` and
  `copy_block_for_cow` returns `UnsupportedCow`.
- Service test asserts `cuda_paged_kv_copy_block` returns
  `UnsupportedExecution`.
- Real Qwen2.5-1.5B RTX 3050 M2 evidence records COW unsupported and copy
  rejected, alongside zero native `copied_bytes` and zero residue cleanup.
