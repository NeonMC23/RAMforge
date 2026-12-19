# RAMforge → forgeCORE contract handoff — NIGHT-DYNAMIC-EXPERT-2026-12-19

**Published handoff issue:** https://github.com/NeonMC23/RAMforge/issues/10
(Project #6 item `PVTI_lAHOBCifs84BwXpczhS6AXg`, RAMforge-owned cross-repository
coordination; open, not implemented).  
**Campaign tracking:** https://github.com/NeonMC23/RAMforge/issues/9.  
**Related forgeCORE records:** https://github.com/NeonMC23/forgeCORE/issues/1
(audit/handoff) and https://github.com/NeonMC23/forgeCORE/issues/2 (proposed
callback-scoped CUDA demand contract; Backlog).  
**Pin:** RAMforge remains pinned to forgeCORE R14
`52dd15a949915c27042aa3f603487ee4bf8dffba` (`native-r1211`); public forgeCORE
`98dfd56e73ace4dd47bbe22f1877c5af538b28ca` is observed but **not adopted** and
no pin change is requested now.  
**Manual validation:** NOT TESTED.

## What was consumed at pinned `52dd15a`

- **R11.8 CPU callback-scoped external expert streaming:** implemented and
  validated by RAMforge over the existing expert cache/shared host budget,
  including real DeepSeek-Coder-V2-Lite CPU decode, no pre-decode static
  binding, native `consume_count > 0`, `copied_bytes = 0`, logit parity,
  corrupt-buffer logit sensitivity, post-bind failure rollback, zero budget
  residue after close and `InferenceService` integration. See
  [`README.md`](README.md) and [`results/`](results/) for exact numbers.
- **R12.3 CUDA external experts:** implemented as a RAMforge-owned
  **quiescent-boundary** external group binding/budget/lifecycle manager over
  the F32 `tiny-qwen2moe` hardware-validated scope only; validated on RTX 3050
  with baseline/CPU parity, native consumptions, `copied_bytes = 0`, in-place
  overwrite sensitivity, atomic replacement, explicit release accounting and
  zero-residue cleanup. It is not callback-scoped CUDA demand-time loading.

## Missing public capabilities / requirements

1. **Callback-scoped CUDA demand-time external-expert upload/binding during
   active decode.** R12.3 only permits registration/group binding at a quiescent
   boundary. A future additive versioned contract should provide a synchronous
   decode-thread callback after actual top-k selection and before native routed
   `MUL_MAT_ID`, carrying actual selected/unique experts, layer, token count,
   execution/token generation and a callback-scoped handle that cannot escape
   the callback. It should reject stale generation, reentrancy, wrong
   thread/context/device use; allow callback-scoped registration/binding/
   replacement (no pre-decode static binding) with either synchronous H2D or
   explicit async transfer + targeted stream/event ordering that never requires
   RAMforge raw CUDA calls or hidden global device synchronization; provide
   public ownership/placement/byte/copy/consume diagnostics; roll back on error
   or panic; automatically release callback-window resources; support explicit
   unbind/unregister/release-with-completion and safe buffer reuse only after
   native destruction/quiescence; and define scope/concurrency rules.
2. **Async staging and SSD→RAM→VRAM overlap.** If a future joint milestone is
   to overlap prefetch/upload with decode without native duplication in
   RAMforge, expose public transfer/submission/completion primitives (stream,
   event, fence, targeted waits, pinned-host staging lifecycle), with
   cancellation/failure rollback and deferred release for in-flight transfers
   and buffers, separate observable host/device ledgers and no hidden copies;
   preserve quiescent-boundary behavior as a supported subset.
3. **Quantized/F16/BF16 CUDA external routed experts.** Pinned R12.3 hardware
   evidence is F32 `tiny-qwen2moe`/standalone only. RAMforge should not expose
   other dtypes until forgeCORE publishes supported dtype/shape/alignment/
   layout/architecture restrictions, validation errors, physical-hardware parity
   evidence (baseline vs external decode, overwrite sensitivity, `consume_count
   > 0`, `copied_bytes = 0`) and explicit partial/unsupported fallback/error
   behavior.
4. **Native fallback/coverage counters.** R11.8 partial binding and model-level
   R12.3 partial groups fall back per slot to model-owned storage, and
   `consume_count` proves only bound external resources. RAMforge requests a
   native fallback/coverage observation or counter (consumed model-owned routed
   slots/bytes per tensor/layer, bound vs selected slot counts, explicit
   unbound/fallback observations) so full dynamic coverage can be reported and
   verified rather than inferred.
5. **Revision compatibility note.** Public `98dfd56` includes the R12.3
   model-level release consumption-counter sync fix (`e6ab431`) absent from
   pinned `52dd15a`. When RAMforge considers a later pin, forgeCORE should
   publish compatibility/validation guidance and preserve existing public
   APIs/ABI. No pin change is part of this campaign.

## RAMforge acceptance criteria for a future joint milestone

- Safe public `forge-core` APIs only; no `forge-sys`/llama.cpp/ggml/CUDA FFI,
  path override or `[patch]` in RAMforge. forgeCORE owns native allocation,
  transfer, synchronization, leases and completion; RAMforge owns runtime
  policy, cache/residency, host/device budgets, admission, binding policy,
  lifecycle and diagnostics.
- Additive versioned contract with capability reporting and clear errors;
  preserve existing R11.8/R12.3 APIs and native baseline unless separately
  coordinated.
- Hardware evidence first on RTX 3050 `tiny-qwen2moe` F32 (parity, corruption
  sensitivity, consumption with zero copy, rollback, stale-generation/
  reentrancy rejection, replacement/release completion, zero budget/native
  residue), then real-model F32, then dtype extensions only after explicit
  support proof.
- Dynamic behavior must be proven callback-scoped with no pre-decode static
  substitution, bounded diagnostics and clean lifecycle failure handling; no
  false claims for deferred features.

## Proposed next joint action

- **forgeCORE:** evaluate and, if prioritized, design/implement the
  callback-scoped CUDA demand contract extending proposed issue #2 with the
  ownership/timing/completion/rollback/diagnostics rules above; publish later
  pin-adoption compatibility guidance if useful.
- **RAMforge:** keep pin `52dd15a` unchanged for this campaign; schedule a
  follow-up dynamic CUDA expert milestone only after a validated public
  contract exists; do not add native sync/upload mechanisms in RAMforge.
- **Hub:** track handoff issue #10 as open/deferred coordination and update the
  contract registry when forgeCORE publishes support.
