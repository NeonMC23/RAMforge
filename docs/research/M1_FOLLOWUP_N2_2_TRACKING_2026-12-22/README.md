# M1 follow-up — N2.2 provider migration tracking & readiness (2026-12-22)

**Mission:** M1 follow-up tracking of in-progress forgeCORE N2.2 native baseline advancement and patch reconciliation; RAMforge consumer/integration readiness assessment.
**Status:** RAMforge tracking/assessment complete for this snapshot; **forgeCORE N2.2 remains OPEN/in progress with no public migration/ABI/build/regression evidence at check**; **M1 remains open / In Progress; M2–M4 remain Blocked; N3 remains NO-GO, not started, not authorized**.
**Starting RAMforge baseline:** public `main` `2003dc305a92eaacc70b93cf727dc982d65603c6` (M1–M4 baseline readiness docs; M5 code `56af2c6d3fa6b5de06a4a407d327802f030afc59`, docs `79220f08b6edc9e2a56b75b06cc00223ccb01485`); provider pin forgeCORE `55166f98327187c45be245c7b734e90555ab2192`; native `v0.5.0` `7fe450e19305b828c199d602c23a8337aaa1f03b` + 13 patches / 29 files.
**Provider baseline observed:** forgeCORE public `main` `1e6b48cae17ba39f250aabd33cd73c0039da6dd7` (N2.1 design/evidence docs-only; code/contract baseline `635cc40de1f7661694439f9933b3e6122aa7c35c`; native `v0.5.0` + 14 patches / 29 files; not adopted by RAMforge).
**Provider implementation tracking:** forgeCORE issue #12 (`https://github.com/NeonMC23/forgeCORE/issues/12`, Project item `PVTI_lAHOBCifs84BwXpczhT57vg`, Owner forgeCORE, Roadmap Milestone `N2.2-NATIVE-BASELINE-ADVANCEMENT-IMPLEMENTATION`) — OPEN, created/updated `2026-12-22T14:26:56Z`, 0 comments; no public N2.2 commits/evidence at check.
**RAMforge tracking record:** issue #26 / Project item `PVTI_lAHOBCifs84BwXpczhT67E8`; shared Hub phase `PVTI_lAHOBCifs84BwXpczhT5-Ps` (In Progress); outcomes M1 `PVTI_lAHOBCifs84BwXpczhT5-S4` (In Progress), M2 `PVTI_lAHOBCifs84BwXpczhT5-WE` (Blocked), M3 `PVTI_lAHOBCifs84BwXpczhT5-Yk` (Blocked), M4 `PVTI_lAHOBCifs84BwXpczhT5-bU` (Blocked).
**Manual validation:** **NOT TESTED**.

**Scope/boundaries:** RAMforge-only coordination/research/readiness documentation. No forgeCORE/llama.cpp/ggml/forge-sys/provider patch edits; no RAMforge runtime, provider pin or native patch change; no NemoChonk load, native context creation, tokenizer execution, inference, CUDA/hardware validation or N3 authorization. Provider technical decisions, migration sequence and implementation remain owned by forgeCORE/upstream; this report is a consumer assessment and evidence checklist, not an implementation prescription.

---

## 1. Current revisions and N2.2 status

| Item | Observed value |
|---|---|
| RAMforge public/local/origin `main` | `2003dc305a92eaacc70b93cf727dc982d65603c6` (clean; docs baseline; pinned code unchanged) |
| RAMforge provider pin | `55166f98327187c45be245c7b734e90555ab2192` in `Cargo.toml`/`Cargo.lock`; native `v0.5.0` `7fe450e19305b828c199d602c23a8337aaa1f03b` + 13 patches / 29 files |
| forgeCORE public `main` | `1e6b48cae17ba39f250aabd33cd73c0039da6dd7` (N2.1 docs-only; code/contract baseline `635cc40de1f7661694439f9933b3e6122aa7c35c`; 14 patches / 29 files at `v0.5.0`; not adopted) |
| forgeCORE N2.1 design | issue #11 closed/Done `2026-12-22T13:24:07Z` (item `PVTI_lAHOBCifs84BwXpczhT4ISo`); proposed target `517de4be6d22b2a9d6612a384d8d4520ba519cd5` (tag `b13531`) remains design-only; 14/14 patches fail direct apply and require semantic re-authoring; no target build/migration/test |
| forgeCORE N2.2 implementation | issue #12 OPEN, created/updated `2026-12-22T14:26:56Z`, 0 comments, Project item `PVTI_lAHOBCifs84BwXpczhT57vg` In Progress; no public commits/evidence yet |
| Shared Hub phase | `M1-M4-NEMOCHONK-NATIVE-READINESS` open; M1 In Progress; M2–M4 Blocked; RAMforge issue #25 readiness baseline closed/Done (assessment scope) and issue #26 tracking record |

N2.2 is provider-owned implementation authority; RAMforge did not duplicate its implementation work or modify forgeCORE. In-progress/local work is not counted as published or consumer-verifiable evidence.

---

## 2. Provider evidence review — required vs actually available

| Consumer evidence requirement | Current status at check | Evidence / notes |
|---|---|---|
| **Coherent native target baseline** containing required NemoChonk and `tekken-num3` changes | **Not provided / not verified.** | Target `517de4be6`/`b13531` is an N2.1 source-level proposal, not a built/published provider baseline. Public forgeCORE `main` remains `1e6b48c` docs-only; no N2.2 commits. Read-only upstream target source presence (`LLM_ARCH_NEMOCHONK`, `LLAMA_VOCAB_PRE_TYPE_TEKKEN_NUM3`) is source-level only, not build/load/execution evidence. |
| **Semantically correct, traceable migration of existing provider patch series** | **Not provided / not verified.** | N2.1 reported all 14 current patches fail direct `git apply --check` at target; requires semantic re-authoring (only obsolete `iqp.cpp` hunks may retire with replacement hooks, no silent drops). No N2.2 re-authored patch files, manifest/checksum/apply-state, verify-series output or traceability evidence published. |
| **ABI and `forge-sys` compatibility with resulting baseline** | **Not provided / not verified.** | N2.1 documented ABI drift (`llama_context_params` 160→176 upstream; expected forge 184 with appended `paged_kv`; `ggml_backend_dev_caps` 5→6; 275 bound functions = 195 target-present + 80 patch-added, 0 removed/collisions). No target header/`forge-sys` mirror/probe/layout test updates or clean rebuild evidence published. |
| **Successful provider/native builds and relevant regression tests** | **Not provided / not verified.** | No target CPU/CUDA build, `cargo check`/clippy/test, native pin/series verification, fixture/contract/regression output or exact pass/fail/ignored counts published for N2.2. Prior N2-I 183 passed / 0 failed / 16 ignored are old-14-patch-baseline historical context only. |
| **Preserved provider contracts required by RAMforge bounded CPU path** | **Pending target verification; no provider change requested.** | RAMforge bounded CPU path (N2-R + M5) consumes stable provider APIs at pinned `55166f9`: see §3. N2.1 expects public `forge-core` API/contracts could remain unchanged while raw ABI/patches change, but this is unverified on target until N2.2 publishes builds/tests. No speculative RAMforge contract change is proposed. |
| **Explicit limitations, external dependencies and unsupported behavior** | **Not yet published for N2.2.** | N2.1 documented target risks/decisions (model-class `create_memory`, scheduler/decode rewrite, `llama_memory_i`/KV transaction model, MoE-cache/external-expert conflict, CPU tiled/repack/fusion hooks, CUDA split/custom-op/streams, ABI/toolchain); N2.2 actual resolution/limitations and any blocked CUDA/hardware scope are not published. |

**Conclusion:** At this snapshot, no N2.2 evidence satisfies M1 acceptance. **M1 remains In Progress/open**; source/design presence or a provider statement of work-in-progress cannot convert missing migration/build/ABI/regression evidence into readiness.

---

## 3. RAMforge consumer contract compatibility review

RAMforge's actual integration boundary is the safe `forge-core` API at the pinned Git revision; RAMforge does not call raw `forge-sys`/llama.cpp FFI. The current consumer-side bounded-CPU guarantees are implemented/tested synthetic in N2-R + M5 (workspace **1,314 passed / 0 failed / 138 ignored** across 44 targets parallel and serial; no real model context/inference). The target baseline must be reviewed against these concrete contracts before RAMforge considers pin adoption:

| Contract area | RAMforge consumer requirement / expected check | Current status / potential mismatch to watch |
|---|---|---|
| **CPU-only bounded load/policy** | CPU-only placement with zero GPU layers, `mmap-no-prefetch` (`LLAMA_LOAD_MODE_MMAP_NO_PREFETCH=5`), CPU repacking disabled (`without_cpu_weight_repacking`/`use_extra_bufts=false`), one sequence, no staging/draft/callback/paged-KV/multi-device conflicts; `effective_gpu_layers=0` readback. | N2-R/M5 synthetic tests pass at pin `55166f9`; target provider contract must compile and preserve behavior/defaults. N2.1 reports target still pads `n_ctx` to 256; RAMforge M5 effective-config enforcement is designed for that, but target live readback/re-admission remains M2 validation. |
| **Live residency facts** | `Model::tensor_storage()` returns non-empty live `is_host`/`file_backed` facts for every loaded tensor; post-load check fails closed on anonymous/non-host tensors. `tensor_mappings` metadata used by diagnostics; no pointer/ownership inference. | Provider facts exist at pin `55166f9`; target patch re-authoring of mapping/residency/storage hooks (N2.1 patches 0002/0003/0004) not yet published or re-audited on target. RAMforge will reject unknown/non-file-backed target tensors rather than claim success. |
| **Bounded context/effective readback** | `ContextOptions` bounded n_ctx/batch/ubatch/n_seq_max/threads/KV types/flash/offload flags; effective getters `n_ctx`, `n_ctx_seq`, `n_batch`, `n_ubatch`, `n_seq_max`; RAMforge M5 validates effective values against policy and re-admits with effective context/batch. | Current pin supports all getters; target `ContextOptions`/effective readback must be verified in N2.2 build/tests; N2.1 expects `llama_context_params` raw layout changed but effective readback retained. Padded `n_ctx`→256 observed in N2.1 target source line; live target values remain M2. |
| **Explicit token IDs / batch decode / logits** | `BatchBuilder`/immutable `Batch`/`Context::decode`/`logits`; explicit token IDs validated against vocab; no tokenizer needed for IDs; finite-logit validation consumer-owned (M5). Target `llama_batch`/`llama_decode` deprecated wrappers vs new `llama_process`/`llama_batch_ext` must not break provider explicit batch/decode path without documented provider contract change. | Provider path exists at pin `55166f9`; target wrapper behavior must be validated by N2.2 regressions/N2-I contract suites; no provider API change requested by RAMforge. Non-finite logit safety remains RAMforge M5 (provider raw logits expected). |
| **Memory/state facts interpretation** | `Context::memory_breakdown` point-in-time aggregate facts; `state_size` serialization-only; do not treat as process-wide ledger or per-layer residency. RAMforge owns OS/cgroup admission/headroom and fails closed on unknown KV/non-KV state. | Provider semantics must be preserved/documented on target; no per-layer state API requested before M3 measurement. N2.1 confirms target `memory_breakdown`/`state_size` semantics not newly evidenced; RAMforge `RequiredResourcesUnknown` behavior remains correct. |
| **Lifecycle, quiescence, cleanup** | CPU `decode` holds shared gate until `synchronize()`/`logits`/context drop; `release_*` returns Busy before sync; clean CPU `Drop`; bounded failures unload model/context/tokenizer and leave no ownership. | Provider behavior tested at old baseline; target context scheduler/decode/memory transaction rewrite (N2.1 risk R4–R6) requires re-validation (N2.2 must publish tests; RAMforge M2 will verify bounded cleanup). |
| **Raw ABI / downstream rebuild** | RAMforge consumes `forge-core` via immutable pin and does not directly bind raw `forge-sys`; raw changes require clean downstream rebuild/relink and dependency contract test update (`crates/ramforge-runtime/tests/forgecore_dependency_contract.rs`) when/if pin changes. | N2.1 expects `forge-sys` mirrors/probe/layout changes (`llama_context_params` 184 expected, `ggml_backend_dev_caps` 6, 80 patch-added symbols) while public `forge-core` API/contracts may remain unchanged; N2.2 must demonstrate this. **No RAMforge pin/Cargo change made or authorized.** |
| **Provider API/contract stability** | Existing public `forge-core` bounded CPU APIs/contract versions/status behavior preserved; no silent fallback/removed capability; additive changes only if separately justified; raw ABI differences must not leak into public API. | Pending N2.2 target build/API/test evidence. N2.1 design D4/D7 proposes preserving public API/contracts and existing `llama_batch`/decode paths; RAMforge makes no speculative changes. |
| **Tokenizer/M4** | Native load must recognize `tekken-num3` pre-type; explicit token path avoids prompt tokenization but still needs model load; no tokenizer-parity claim; text path separate M4 validation. | Target source contains `LLAMA_VOCAB_PRE_TYPE_TEKKEN_NUM3`; no N2.2 build/load/encode/decode evidence. RAMforge explicit-token path tested synthetic/protocol only; no model/tokenizer execution. |
| **GPU/CUDA/async/optional features** | Canonical bounded CPU N3 is CPU-only and does not require provider MXFP4 safe dtype/callback or CUDA features; existing public CUDA/provider contracts must not silently regress; any unvalidated CUDA scope must be documented explicitly. | N2.1 notes CUDA patch group 0009–0014 needs redesign/validation; no N2.2 CUDA build/hardware evidence. RAMforge does not require CUDA for N3 and has not adopted public 14-patch series; unsupported/unverified CUDA must be explicit limitation. |

**Current findings:** no confirmed target contract mismatch is published yet; instead, **target compatibility is unverified** because N2.2 has not published migration/build/API/test evidence. Key consumer risks to check when evidence lands: patch 0002/0003/0004 residency/mapping/quiescence behavior; target context/`llama_memory_i` rewrite vs bounded effective readback/cleanup; `llama_batch`/`llama_process` transition for explicit decode; `llama_moe_cache` default-off/external-expert conflict; ABI raw layout/probe; CPU tiled/repack/fusion hooks and tokenizer pre-type load. No RAMforge-side contract change is needed speculatively; any future additive/behavioral change must be justified after provider evidence and separate authorization.

---

## 4. M1–M4 dependencies and N3 decision

| Outcome | Status at this snapshot | Remaining dependency / owner |
|---|---|---|
| **M1** Native NemoChonk compatibility | **In Progress (open); not complete** | forgeCORE/native + upstream llama.cpp/ggml: N2.2 provider migration, semantic re-authoring all 14 patches, target manifest/checksums, ABI/forge-sys update, clean CPU/CUDA builds and regression evidence per provider-owned plan; then RAMforge consumer review/acceptance; separate pin-adoption decision. |
| **M2** Bounded CPU runtime guarantees | **Blocked** | Requires validated M1 target baseline + separately authorized target NemoChonk bounded-CPU load/residency/effective-config/memory-breakdown/cleanup measurements; RAMforge policy/M5 synthetic side is ready (1,314 tests), but no target evidence. |
| **M3** Authoritative hybrid-state resource facts | **Blocked** | Requires M1 target baseline + target source/context measurement; `state_size` serialization-only and aggregate `memory_breakdown` are not authoritative per-layer state residency; any per-layer contract needs separate evidence/authorization. |
| **M4** Tokenizer compatibility | **Blocked** | Requires M1 target build/load + target `tekken-num3` load/encode/decode validation; explicit-token-only smoke boundary remains acceptable for a first smoke only if native load works, without tokenizer parity claim. |
| **M5** RAMforge bounded CPU safety | **Complete** (predecessor; code `56af2c6`) | Preserved; does not authorize N3 or target load. |
| **M6/N3** | **Not authorized / not started** | Only after M1–M4 evidence and separate N3 authorization; provider pin adoption remains separate. |

**N3 readiness decision:** **NO-GO at this snapshot.** Missing public N2.2 migration/build/regression evidence means M1 cannot be accepted; M2–M4 remain blocked; don't convert missing evidence into readiness.

---

## 5. Consumer-side handoff checklist (for when provider evidence becomes available)

RAMforge will review provider evidence against the following non-prescriptive checklist; forgeCORE retains authority over how it implements the migration:

1. **Revisions/manifest:** exact target upstream commit/tag, forgeCORE public commit, patch series count/order, manifest/checksums/applied-state, clean replay/verify-series results, and preservation of existing provider/API ownership intent.
2. **Patch traceability:** per-patch disposition (adapted/redesigned/retired obsolete hunk with replacement), no silent drops; native pin/patch verification output; target source/build reproducibility.
3. **ABI/forge-sys:** updated raw mirrors/build probe/layout assertions (`llama_context_params` expected forge size/offsets, `ggml_backend_dev_caps`, symbol list including 80 patch-added, no collisions); clean build of `forge-sys`/`forge-core` against target; public `forge-core` API/contract compatibility statement.
4. **Builds/regressions:** actual target CPU build and full/targeted provider test results with exact commands/counts/ignored reasons; any CUDA build/hardware results or explicit blocked/not-tested limitation; no reuse of old-baseline counts as target evidence.
5. **RAMforge bounded-CPU contract checks:** confirm provider contracts used by N2-R/M5 (CPU-only placement/readback, `MmapNoPrefetch`/no repack, live host/file-backed tensor storage, bounded context/effective getters, explicit batch/decode/logits, memory breakdown/state_size semantics, lifecycle/quiescence/cleanup, public API/contract compatibility) compile/behave on target; document any intentional change or incompatibility.
6. **Limitations/unsupported behavior:** explicit external/toolchain dependencies, target `n_ctx` padding, MoE-cache/external-expert policy, unsupported attention/hybrid/CUDA paths, tokenizer scope, and any deferred work.
7. **Consumer acceptance record:** RAMforge will publish a separate review/acceptance assessment after evidence is public; M1 remains open until then. Pin adoption/update requires a separate decision and validation.

---

## 6. Coordination, Git and Hub state

- **RAMforge tracking issue #26** (`https://github.com/NeonMC23/RAMforge/issues/26`, Project item `PVTI_lAHOBCifs84BwXpczhT67E8`) records this M1 follow-up assessment (closed/Done for tracking snapshot after publication; final comment/readback recorded in Hub).
- **Shared Hub phase:** `M1-M4-NEMOCHONK-NATIVE-READINESS` open; shared phase `PVTI_lAHOBCifs84BwXpczhT5-Ps` In Progress; M1 `PVTI_lAHOBCifs84BwXpczhT5-S4` In Progress; M2 `PVTI_lAHOBCifs84BwXpczhT5-WE` Blocked; M3 `PVTI_lAHOBCifs84BwXpczhT5-Yk` Blocked; M4 `PVTI_lAHOBCifs84BwXpczhT5-bU` Blocked. M1/M2–M4 bodies updated with this tracking snapshot; no duplicate forgeCORE implementation issue created.
- **Provider authority:** forgeCORE N2.2 issue #12 remains OPEN/In Progress (item `PVTI_lAHOBCifs84BwXpczhT57vg`); no provider implementation edits by RAMforge; no pin/native change; no NemoChonk access/load/context/tokenizer/inference/hardware; no N3 authorization.
- **Docs updates:** new M1 follow-up report, M1–M4 baseline report addendum, docs README, roadmap.
- **Git state:** starting public `main` `2003dc305a92eaacc70b93cf727dc982d65603c6`; docs commit containing this report and closeout readback recorded in RAMforge issue #26/Hub; branch `main`, local/origin/public match, clean worktree; code and pin unchanged. **Manual validation: NOT TESTED.**

---

## 7. N2.2 delivery reassessment addendum (2026-12-22)

Superseding watch update: forgeCORE published N2.2 evidence at public `38ee3ed907a5759ebffd2df887df0c39eaf4b315` / implementation `8e2667b0ac850a5c2d674b44b8b4dd91690ffe19`, closing issue #12 at `2026-12-22T15:27:34Z`. RAMforge consumer reassessment is recorded at [`../M1_N2_2_DELIVERY_REASSESSMENT_2026-12-22/README.md`](../M1_N2_2_DELIVERY_REASSESSMENT_2026-12-22/README.md) (issue #27 / item `PVTI_lAHOBCifs84BwXpczhT8PCo`). Provider migration/ABI/build/regression and public API/contract preservation evidence is **accepted at provider/native baseline and source-contract level**; **M1 remains In Progress/open** pending a separately scoped RAMforge pin-adoption/native rebuild/relink/consumer-workspace verification and target-model validation. **M2–M4 remain Blocked; N3 remains NO-GO**; no RAMforge pin/runtime/native change or NemoChonk/model/hardware validation; manual validation NOT TESTED.
