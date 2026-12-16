# forgeCORE integration contract — paged KV cache and context memory

Status: R11.5 proposal / blocker specification. **No forgeCORE, native, llama.cpp
or other repository code was modified by this mission.** This contract describes
what must exist in forgeCORE/native before RAMforge's host paged KV manager can
be used by real attention/decoding.

## What R11.5 provides on the host side

- `KvCacheManager`: bounded host-RAM paged KV storage with configurable
  `block_tokens`, explicit `KvContextId`/`KvSequenceId`, separate K/V physical
  slots laid out `[layer][slot][kv_head][head_dim]`, `KvBlockTable` token→block
  mapping, incremental `append_token`, `read_token`, `read_layer_range`,
  truncate/partial release, release/cancel, `fork_sequence`/`fork_prefix`,
  `seal_prefix`/`create_sequence_from_prefix`, refcounted immutable shared
  blocks, copy-on-write, LRU eviction of unreferenced retained prefixes only,
  and idempotent shutdown.
- Exact budget integration through `SharedMemoryBudget` (`MemoryBudget` is the
  sole ledger), with `kv:paged:*` charges classified under `KvCache` and
  competition against R11.0 weights, R11.2 experts and R11.3 staging.
- Diagnostics: `KvCacheSnapshot`, stats, `KvAccountingCheck`, CLI
  `ramforge kv paged-bench` scenarios and raw evidence JSON.
- Host element formats F32/F16/BF16 only; no lossy quantization admitted or
  validated.

All of this is **host memory management**. There is no native paged attention,
no GPU/VRAM KV storage or transfer, no compute/KV overlap, and no real
long-context inference claim.

## Required forgeCORE/native contracts

### P1 — Paged KV buffer handoff and attention consumption

- **Owner:** forgeCORE + native (pinned llama.cpp/ggml layer).
- **Requirement:** At a declared attention boundary, forgeCORE accepts a
  RAMforge-owned KV descriptor or buffer handle for one layer/sequence and
  consumes K/V from the paged block table (`[layer][slot][kv_head][head_dim]`,
  separate K/V slots) without assuming a contiguous `[position][head][dim]`
  layout, or provides an explicit validated copy/repack boundary. The contract
  must validate model/layer/kv-head/head-dim, element format (F32/F16/BF16 and
  future validated formats), block size, token positions and sequence identity.
- **Lifetime:** RAMforge retains ownership of host slots/charges until
  forgeCORE signals consume/append completion (success, error or cancel). While
  a native consumer holds a handle, RAMforge must not evict, trim, mutate or
  reuse those blocks. Shared prefix blocks must remain immutable; a native
  write at a shared position must go through RAMforge copy-on-write or be
  rejected before mutation.
- **Failure semantics:** layout/model mismatch, missing block, stale handle,
  sequence mismatch, out-of-range position or busy graph returns a typed error
  before mutating native state; original KV/context state remains usable or the
  context reports a clean rebuild requirement. No raw pointer escapes to
  RAMforge.
- **Acceptance:** a real model uses RAMforge paged KV for a token prefill/decode
  through forgeCORE and matches the static contiguous baseline output within
  tolerance; injected format/invalid-position/COW-busy failures leave no partial
  native writes and no leaked RAMforge pins/charges.

### P2 — Token append and KV read boundary with partial-release semantics

- **Owner:** forgeCORE + native + RAMforge coordination.
- **Requirement:** Expose a safe boundary for appending one token's K/V for all
  layers (and reading committed history for attention) using the paged
  `KvBlockTable`, including `truncate_sequence`/`read_range` semantics and
  partial-block boundary handling. Native position ids and RAMforge logical
  positions must agree explicitly; the contract must define how positions map
  to slots without silently assuming contiguous storage.
- **Failure semantics:** a failed append leaves prior committed positions
  intact; partial native writes are rolled back or the context is marked
  unusable; invalid ranges/sequence ids are rejected. Native attention must not
  read uncommitted slots beyond `token_count`.
- **Acceptance:** deterministic multi-block token sequences match contiguous
  baseline K/V reads for all layers, head dims and F16/BF16; failure injection
  mid-append preserves prior tokens; partial release/truncate and re-append
  produce the expected attention outputs.

### P3 — Prefix sharing, COW synchronization and cancellation

- **Owner:** forgeCORE + native + RAMforge coordination.
- **Requirement:** Native attention/context must respect shared immutable KV
  blocks, fork/prefix handles and COW boundaries. If forgeCORE maintains its
  own KV/attention state, it must consume RAMforge's block table/format or
  provide an explicit mirror with generation/ownership validation so stale or
  aliased blocks cannot be used. Cancellation at a safe boundary must stop
  native consumption and let RAMforge cancel running sequences/release
  reservations without use-after-free.
- **Failure semantics:** native cannot mutate a shared block in place; COW
  allocation failure aborts the append with no partial sequence; cancellation
  returns a typed cancelled status and no dangling native reference; repeated
  shutdown is safe.
- **Acceptance:** fork/prefix scenarios with divergent suffix appends match
  contiguous outputs; fault/cancel tests during append/attention leave zero
  leaked pins, reservations or charges; repeated shutdown is idempotent.

### P4 — Truthful KV residency/placement observation

- **Owner:** forgeCORE + native.
- **Requirement:** Report which KV blocks/layers/sequences are actually bound
  or consumed by the live native context/graph generation, distinct from
  RAMforge host allocation, free-slot retention and OS page cache. Host-only
  KV must be reported as host-only; no VRAM residency may be inferred from
  allocation.
- **Acceptance:** live context observation matches RAMforge's active handle
  set and detects stale generations/handles; no fabricated device residency.

### P5 — Device KV tier and transfer (future, blocked)

- **Owner:** forgeCORE/forge-staging + native.
- **Requirement:** bounded GPU/VRAM KV buffers with explicit host→device and
  device→host submit/wait/query/cancel, completion identity, separate device
  accounting (not silently added to host budget), and native attention that
  consumes the transferred buffer at a safe boundary with fence/phase
  timestamps.
- **Acceptance:** real decode with bounded device KV matches baseline output,
  reports truthful residency/transfer evidence and measures overlap only after
  P1–P4 are proven. Until then RAMforge remains host-RAM only.

### P6 — Format extension and quantized KV gating

- **Owner:** forgeCORE + native + RAMforge quality validation.
- **Requirement:** if quantized/other KV formats are added, expose exact block
  packing/layout and kernel support, and require model/hardware/context quality
  evidence before admission/promotion. RAMforge's existing R6 quality gates must
  be consulted; unsupported formats must be rejected explicitly.
- **Acceptance:** matching host/native format layout, no silent approximation,
  quality regression gate enforced.

## Ownership split

| Responsibility | RAMforge | forgeCORE | native |
|---|---|---|---|
| KV config, block size, sequence/context ids, block table | Owns | Validates supported shape | Consumes positions |
| Host K/V slot allocation, charges, prefix/COW, eviction policy | Owns (`KvCacheManager` + `SharedMemoryBudget`) | May consume handles | — |
| Native attention/context KV consumption | Requests through contract | Owns safe boundary, handle validation, lifetime | Owns attention kernel/layout |
| Native KV placement/residency observation | Records/compares | Reports native facts/refusals | Reports actual backend facts |
| Device KV transfer tier | Future accounting/request coordination | Owns transfer primitives/contract | Future kernel consumption |

Invariant: RAMforge must not bypass forgeCORE with direct llama.cpp/ggml KV
access. If forgeCORE cannot safely consume paged KV, it must return a typed
unsupported/rejected result; RAMforge must keep using the existing contiguous
`KvCache` path for current inference and must not fake paged attention.

## Current blockers (as of R11.5)

- No native paged KV block table, paged attention kernel or attention-boundary
  handle contract in the pinned forgeCORE/native revision.
- Existing native KV is contiguous and managed by the native context; no
  RAMforge-owned host KV buffer handoff exists.
- No GPU KV residency/transfer or truthful per-block native residency
  observation.
- Existing R11.4 forgeCORE expert boundary concerns expert weights, not KV
  attention; it does not unblock paged KV integration.

## Recommended integration order

1. **P1 + P2 (host only):** minimal safe descriptor/handle handoff for one
   layer/sequence with append/read/COW validation; prove output parity against
   the existing contiguous baseline on a real model.
2. **P3 + P4:** cancellation/shutdown, fork/prefix synchronization and truthful
   live KV handle observation.
3. **P6:** explicit additional format layout/quality gating if needed.
4. **P5:** device KV tiers/transfer and overlap only after host paged KV is
   proven end-to-end; do not claim SSD→VRAM or native PagedAttention before
   measured native evidence exists.
