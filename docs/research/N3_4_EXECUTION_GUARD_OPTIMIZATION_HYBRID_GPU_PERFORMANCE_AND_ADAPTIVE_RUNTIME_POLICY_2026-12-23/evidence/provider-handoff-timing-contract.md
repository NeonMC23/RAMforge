# ForgeCORE handoff — additive per-decode timing contract (N3.4)

Status: proposed forgeCORE/provider contract gap. RAMforge did **not** change the
forgeCORE pin, native tree, patches or artifacts for N3.4.

## Current gap (pinned forgeCORE `fce6ffce74214aef90be996d4854395aaf85ca02`)

- `forge-core` `Context::decode(&mut self, batch: &Batch) -> Result<()>`
  (`crates/forge-core/src/context.rs:1315`) wraps the native `llama_decode`
  call and returns no phase timing.
- `Context::synchronize(&mut self)` (`crates/forge-core/src/context.rs:1162`) is
  a separate explicit call. Whether `decode` blocks on device work depends on
  the execution path (CPU work / CUDA enqueue / internal sync), and the provider
  does not report this per call.
- RAMforge's adapter `ForgeCoreSession::decode_tokens` -> `decode_chunk`
  (`crates/ramforge-runtime/src/forgecore.rs:1964`) performs two provider
  operations in one call: `self.context.decode(&batch)` (native graph compute /
  enqueue) and `self.logits(token_index)` (provider logits materialization/copy
  into `ForgeCoreLogits`). RAMforge cannot separate native compute from logits
  copy without changing the provider boundary.
- `TraceSummary` / `NodeDispatchSummary` expose structural graph/dispatch events,
  not per-decode phase durations.

## N3.4 RAMforge measurement contract (already implemented, fail-closed)

RAMforge reports wrapper-boundary timings only:

- `provider_decode_call_ns`: monotonic wrapper time around
  `session.decode_tokens(...)` (inclusive of provider decode + logits copy).
- `provider_synchronize_ns`: monotonic wrapper time around explicit
  `session.synchronize()`.
- `provider_timing_available = false`,
  `provider_native_compute_ns = null`, `provider_logits_copy_ns = null`,
  `provider_timing_source = "ramforge_wrapper_boundaries_only"`, with
  `unavailable_reason` when the provider offers no timed phase API.
- `ramforge_observed_stage_ns` covers only RAMforge-side stages (tokenization,
  sampling, tokenizer decode, sink, observation/guard work); the residual
  `unattributed_request_ns` is wrapper loop/accounting time and never overlaps
  the provider call fields. Nested fields (e.g. the decode resource-observation
  subset) are kept as subsets and are not added twice.

## Proposed additive provider API (smallest coherent change)

Add an opt-in timed variant without changing existing behavior or return types:

```rust
pub struct DecodeTiming {
    pub batch_build_ns: u64,          // adapter/prost batch preparation
    pub native_decode_call_ns: u64,   // around llama_decode / provider decode boundary
    pub native_synchronize_ns: Option<u64>, // only if provider syncs inside this call
    pub logits_copy_ns: u64,          // materializing/copying selected logits into Vec<f32>
    pub decode_total_ns: u64,         // monotonic total of the timed provider call
    pub timing_source: DecodeTimingSource, // provider_measured_explicit
}

impl Context {
    pub fn decode_timed(&mut self, batch: &Batch) -> Result<DecodeTiming, Error>;
}
impl ForgeCoreSession {
    pub fn decode_tokens_timed(
        &mut self,
        tokens: &[u32],
        start_position: u32,
    ) -> Result<(ForgeCoreLogits, DecodeTiming), ForgeCoreAdapterError>;
}
```

Required semantics:

1. Monotonic provider-owned clock; `None` is never filled by inference. If a
   phase cannot be isolated (e.g. fused logits copy inside native), report it as
   unavailable rather than guessing or splitting total proportionally.
2. `native_decode_call_ns` and `logits_copy_ns` must be non-overlapping.
   `decode_total_ns` is the inclusive timed call; nested provider phases must be
   explicitly documented and never double-counted by consumers.
3. For async CUDA paths, document whether `native_decode_call_ns` includes device
   completion, and report `native_synchronize_ns` only when sync happens inside
   the timed call. RAMforge's explicit `synchronize()` wrapper boundary remains
   separate and may include device wait not captured by `decode_timed`.
4. Timing must be opt-in/zero-cost when disabled, additive/semver-compatible,
   and preserve the existing `decode_tokens` API and outputs/errors.
5. Validate on CPU dense, CPU MoE, CUDA host-resident MoE cache, and
   external-device expert residency paths, including checks that sum of explicit
   provider phases <= wrapper total and across repeated trials.

## RAMforge consumption rule after provider lands

Map `provider_native_compute_ns` from explicit `native_decode_call_ns` (or a
provider-defined combined compute phase), `provider_logits_copy_ns` from
explicit `logits_copy_ns`, set `provider_timing_available = true` and
`provider_timing_source = "provider_explicit_timed_decode"`; keep wrapper fields
unchanged for accounting and do not add provider phases to wrapper totals.
If only part of the timing is exposed, keep the missing fields `null` and mark
the partial/unavailable state explicitly.
