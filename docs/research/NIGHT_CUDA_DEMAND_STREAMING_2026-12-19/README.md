# NIGHT-CUDA-DEMAND-STREAMING-2026-12-19 — RAMforge campaign evidence

Date: `2026-12-19` (five-hour bounded campaign; started `2026-12-19T07:46Z`).
Repository: `NeonMC23/RAMforge` only.

**Baseline `main`:** `40f3a29422df865ac798a7335f78c32735f336fa` (clean;
local/public remote match).  
**Pinned forgeCORE:** R14
`52dd15a949915c27042aa3f603487ee4bf8dffba` (`native-r1211`), unchanged.  
**Observed public forgeCORE:** `98dfd56e73ace4dd47bbe22f1877c5af538b28ca`
(20 commits above `52dd15a`, 0 behind); **not adopted/pinned** by RAMforge.
Public proposed CUDA demand contract
https://github.com/NeonMC23/forgeCORE/issues/2 remains OPEN/Backlog and is not
implemented in public source.  
**Campaign tracking:** https://github.com/NeonMC23/RAMforge/issues/11.  
**Contract handoff:** https://github.com/NeonMC23/RAMforge/issues/10.  
**Manual validation:** NOT TESTED.

## Campaign outcome

**Callback-scoped CUDA demand-time expert upload/binding during active decode
was NOT implemented**, because no verified public forgeCORE contract provides
it at pinned `52dd15a` or public `98dfd56`. RAMforge did not use private/local
API assumptions, raw CUDA/FFI, or an unsafe quiescent-boundary approximation.

The campaign delivered:

1. **Verified contract audit matrix:**
   [`CONTRACT_AUDIT_MATRIX.md`](CONTRACT_AUDIT_MATRIX.md) — actual public
   signatures, implementation, native patch facts and public tests for every
   requested capability. Key blockers: `set_streaming_expert_demand_handler`
   rejects GPU-offloaded models; R12.3 exposes only quiescent-boundary device
   group bind/replace/unbind/release; no callback-scoped CUDA upload/bind
   completion token; no native model-storage fallback counter (contract v1);
   F32 tiny-fixture/standalone CUDA hardware proof only; generic R12.0 async
   transfer/stream primitives are not linked to CUDA demand binding.
2. **Actionable RAMforge adapter design:**
   [`ADAPTER_DESIGN.md`](ADAPTER_DESIGN.md) — minimal future
   `DynamicCudaExpertBridge` seam over existing cache/budget/device policy,
   callback/window lifecycle, fallback diagnostics, acceptance tests and
   dependency/pin rule. Design only, not compiled or claimed as implemented.
3. **Detailed forgeCORE handoff:**
   [`FORGECORE_HANDOFF.md`](FORGECORE_HANDOFF.md) — concrete missing contract
   requirements and acceptance evidence, linked to Hub/issue #10 and forgeCORE
   proposed issue #2.
4. **Independently useful RAMforge hardening (no unavailable CUDA demand
   assumptions):**
   - strict routed tensor/layer-prefix admission validation for all layers
     (reject mismatched `blk.<layer>.*_exps.weight` before budget/device work);
   - non-zero F32 shape-dimension rejection before allocation/upload;
   - deterministic budget-rejection and validation-rollback coverage on real
     RTX 3050 (capacity exactly one slice: first valid admission survives a
     second rejected admission; cleanup releases exactly the live slice);
   - duplicate release/unbind and idempotent cleanup coverage;
   - CPU dynamic bridge `usize` conversion moved before budget reservation so
     a theoretical conversion failure cannot leak a host budget charge.
5. **Existing validated paths preserved:** R11.8 CPU callback-scoped external
   host streaming (real DeepSeek Q4_K_M/tiny fixture) and R12.3
   quiescent-boundary CUDA external group binding/budget/lifecycle (RTX 3050
   F32 tiny-qwen2moe), both explicitly labeled for what they prove.

## Evidence files

- [`CONTRACT_AUDIT_MATRIX.md`](CONTRACT_AUDIT_MATRIX.md)
- [`ADAPTER_DESIGN.md`](ADAPTER_DESIGN.md)
- [`FORGECORE_HANDOFF.md`](FORGECORE_HANDOFF.md)
- [`results/VALIDATION_SUMMARY.md`](results/VALIDATION_SUMMARY.md) — exact
  commands/results and limitations

## Required explicit answers (campaign questions)

1. **Was callback-scoped CUDA demand-time binding during active decode
   implemented?** No. No verified public contract provides it; implementing an
   approximation was explicitly rejected by campaign scope.
2. **Which exact public forgeCORE revision provides the contract?** None.
   Pinned `52dd15a949915c27042aa3f603487ee4bf8dffba` and latest observed public
   `98dfd56e73ace4dd47bbe22f1877c5af538b28ca` do not expose callback-scoped CUDA
   demand upload/binding; proposed issue #2 remains Backlog/unimplemented.
3. **Was actual native external CUDA consumption proven during active decode?**
   No for demand-time binding. Existing pinned R12.3 evidence proves native
   CUDA `MUL_MAT_ID` consumption of **quiescent-boundary pre-bound** external
   device experts (15 consumed resources / 30 native consumptions after
   overwrite, `copied_bytes=0`, RTX 3050 `tiny-qwen2moe` F32) — before decode,
   not from an active-decode demand callback.
4. **Were fallback counters validated?** No; forgeCORE contract version 1 has
   no native model-storage fallback counter. RAMforge does not fabricate one;
   full-expert binding is used for external-coverage test fixtures, and
   fallback remains an explicit missing contract requirement.
5. **Which dtypes were actually executed on hardware?** CUDA external-expert
   hardware evidence remains F32 `tiny-qwen2moe` (RTX 3050) and standalone F32
   slices (forgeCORE public evidence). CPU R11.8 real-model evidence executed
   `DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M` host expert streaming. F16/BF16/
   quantized CUDA external experts were not executed and are not claimed;
   RAMforge rejects non-F32 CUDA expert admission before allocation.
6. **What remains forgeCORE-owned?** Native allocation/import/device views,
   callback timing/dispatch and callback-scoped execution handle, H2D/stream/
   event/fence ordering, resource identity/generations/leases, atomic
   bind/replace/unbind, rollback/quarantine, consumption and fallback counters,
   release completion/retention and native CUDA safety.
7. **What remains RAMforge-owned?** Demand/cache/eviction and residency
   policy, which experts/layers to load/retain, host and device budgets,
   admission/reservation/release accounting, scheduling/orchestration around
   the public callback, fallback policy/diagnostics presentation, bounded
   evidence and lifecycle failure handling.
8. **Is the next RAMforge integration safe to start?** Not yet for
   callback-scoped CUDA demand-time execution. It becomes safe only after
   forgeCORE publishes and hardware-validates the contract in
   [`FORGECORE_HANDOFF.md`](FORGECORE_HANDOFF.md), the Hub coordinates review
   and pin adoption, and RAMforge performs a separate dependency update with
   full regressions. Safe existing improvements (bounded admission/cleanup
   hardening and regressions) are complete in this campaign.

## Limitations / blockers

- No callback-scoped CUDA demand upload/binding during active decode.
- No async SSD→RAM→VRAM overlap claim; generic transfer primitives are not a
  demand-window integration.
- No native fallback/coverage counters; no quantized/F16/BF16 CUDA expert
  support claim; no mutable expert resources/in-flight CUDA cancellation/
  hardware fault injection/device-loss recovery/177B/performance claim.
- Public `98dfd56` release-counter sync fix `e6ab431` is not in RAMforge's
  pinned `52dd15a`; no pin change was made.
- Manual validation remains NOT TESTED.
