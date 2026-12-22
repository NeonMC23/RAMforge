# M1–M4 — NemoChonk native readiness baseline (2026-12-22)

**Phase:** `M1-M4-NEMOCHONK-NATIVE-READINESS` — coordinated Forge Ecosystem Hub phase; RAMforge readiness assessment and Hub coordination.
**Status:** phase open; baseline readiness assessment complete; **N3 decision: NO-GO at this baseline**. M1–M4 native/provider capabilities remain absent or unverified. N3 is not authorized/not started.
**Starting RAMforge baseline:** public `main` `79220f08b6edc9e2a56b75b06cc00223ccb01485` (M5 closure; code `56af2c6d3fa6b5de06a4a407d327802f030afc59`; N2-R code `795250e48cca8ee9f771104a64c3bc2fc72a935d`).
**Provider baseline observed:** forgeCORE public `main` `1e6b48cae17ba39f250aabd33cd73c0039da6dd7` (N2.1 design/evidence docs-only; code/contract baseline `635cc40de1f7661694439f9933b3e6122aa7c35c`; native `v0.5.0` `7fe450e19305b828c199d602c23a8337aaa1f03b` + 14 patches / 29 files; not adopted by RAMforge). Proposed migration target `517de4be6d22b2a9d6612a384d8d4520ba519cd5` (upstream tag `b13531`) is design-only and not built/tested.
**Provider in-progress observation:** forgeCORE issue #12 (`N2.2 — NATIVE BASELINE ADVANCEMENT & PATCH RECONCILIATION IMPLEMENTATION — native migration candidate`) opened `2026-12-22T14:26:56Z`, OPEN with no public implementation/evidence commits at baseline check; not counted as M1-M4 evidence.
**RAMforge dependency pin:** forgeCORE `55166f98327187c45be245c7b734e90555ab2192` unchanged; native `v0.5.0` `7fe450e...` + 13 patches / 29 files unchanged.
**Tracking/coordination:** RAMforge readiness assessment issue #25 / Project item `PVTI_lAHOBCifs84BwXpczhT5-MU`; shared Hub phase item `PVTI_lAHOBCifs84BwXpczhT5-Ps` (draft `DI_lAHOBCifs84BwXpczgMOtm4`); outcome items M1 `PVTI_lAHOBCifs84BwXpczhT5-S4`, M2 `PVTI_lAHOBCifs84BwXpczhT5-WE`, M3 `PVTI_lAHOBCifs84BwXpczhT5-Yk`, M4 `PVTI_lAHOBCifs84BwXpczhT5-bU`; forgeCORE N2.1 design issue #11 / item `PVTI_lAHOBCifs84BwXpczhT4ISo`; provider N2.2 issue #12 (open).
**Manual validation:** **NOT TESTED**.

**Scope and authorization boundaries:** this is a Hub-phase coordination and RAMforge readiness assessment only. No RAMforge runtime/provider-pin/native-patch change; no forgeCORE/llama.cpp/ggml/other-repository edit; no NemoChonk artifact access/load, real model context, tokenizer execution, inference or hardware validation; **no N3 authorization**. Pin adoption, native patch adoption, integrated target validation and any N3 attempt require explicit follow-up decisions in the owning repositories. Provider implementation choices, internal design and upstream coordination remain owned by forgeCORE/upstream.

---

## 1. Phase objective and evidence baseline

The phase establishes whether the native/provider capabilities required before bounded CPU NemoChonk execution exist and are evidenced. It does not prescribe provider implementation. Evidence is separated into source/design-only, synthetic/fixture tests, native build/regression evidence and target/hardware evidence; a design or source inspection is never presented as target readiness.

**Inspected evidence sources:**

- **forgeCORE N2.1 design** at public `1e6b48cae17ba39f250aabd33cd73c0039da6dd7` (`docs/evidence/N21_NATIVE_BASELINE_ADVANCEMENT_2026-12-22/`: `README.md`, `TARGET_SELECTION_AND_UPSTREAM_ANALYSIS.md`, `PATCH_RECONCILIATION_MATRIX.md`, `ABI_FORGE_SYS_AND_PROVIDER_COMPATIBILITY.md`, `VALIDATION_AND_MIGRATION_GATES.md`, `RISKS_DECISIONS_AND_RAMFORGE_COORDINATION.md`, `VALIDATION_AND_GIT_STATE.md`, `results/N21_FINAL_REPORT.md`) — read-only; design/coordination only, no target build/migration.
- **forgeCORE N2-I provider audit** at public `3b9632a1cf17a68b6797ec4b9c84061d70d1ebce` / evidence `3c9ce1b15d8a58318378d931ef436950f3ca3c60` — read-only; old 14-patch baseline tests 183 passed / 0 failed / 16 ignored; tiny-fixture no-decode probe; no NemoChonk access.
- **RAMforge N1/N2/N2-R/N2-I/M5** published reports and code at `79220f08b6edc9e2a56b75b06cc00223ccb01485` — metadata hardening, gap analysis/design, bounded CPU foundational policy/admission/residency/cleanup, provider convergence and M5 effective-config + finite-logit safety closure.
- **Read-only source checks at baseline:** pinned native `v0.5.0` source has **0 files** matching `nemochonk`/`tekken-num3`; proposed upstream target `517de4be6d22b2a9d6612a384d8d4520ba519cd5` source contains `LLM_ARCH_NEMOCHONK` and `LLAMA_VOCAB_PRE_TYPE_TEKKEN_NUM3` (source presence only, not build/execution evidence). Read-only upstream scratch clone inspected at exact target SHA; no upstream repository modification, build or test.

---

## 2. M1–M4 evidence-backed status

### M1 — Native NemoChonk compatibility

| Required evidence field | Status |
|---|---|
| **Ownership / dependency attribution** | **forgeCORE/native** owns native baseline migration, 14-patch reconciliation, manifest/ABI/provider contracts and provider builds; **upstream llama.cpp/ggml** owns NemoChonk architecture/tensor/graph/hybrid-memory/MTP/recurrent implementation and target sources; **RAMforge** owns consumer-boundary compatibility and pin-adoption decision (not authorized). |
| **Implementation status** | **Design-only; target not implemented/built.** N2.1 recommends target `517de4be6...` (tag `b13531`) containing `80ca635` NemoChonk, `3ea58b1` MTP, `b8cf501` model-class `create_memory`/`get_memory_layers`, `af0cdb0`/`76559a2` pre-tokenizer regex engine/init fix, `67c5ad3` recurrent rollback, `78feec0` `tekken-num3` lineage and `517de4be6` TEKKEN/GPT4O Unicode fix. Current native baseline remains `v0.5.0` `7fe450e...` + 14 patches/29 files; **all 14 patches fail direct `git apply --check` at target and require semantic re-authoring** (no silent drops; only obsolete `iqp.cpp` hunks retired with replacement hooks). Target delta is 2,385 commits / 4,590 files. Provider-owned N2.2 implementation issue #12 is OPEN; no implementation commits/evidence published at baseline check. RAMforge pin stays `55166f9` (13/29); public forgeCORE baseline `1e6b48c` remains docs-only above code/contract baseline `635cc40`. |
| **Automated test evidence** | N2.1 ran **no target native/Cargo build or tests**; executed exact target tag/ancestry/diffstat checks, per-patch apply checks (14/14 fail direct), C header layout probes old vs target, forge-sys symbol audit (275 = 195 target-present + 80 patch-added, 0 removed/collisions), docs link/diff checks. Prior N2-I 183 passed / 0 failed / 16 ignored suites are old-14-patch-baseline historical context only, not target migration evidence. |
| **Native build / regression evidence** | **None at target.** Proposed gates G0–G5 (authorization/isolated baseline → clean target build → header/raw ABI probe compile → CPU patch adaptation + full CPU/fixture/contract regression → CUDA adaptation/build/hardware if claimed → manifest integrity/docs) are future requirements, not executed results. |
| **Hardware / target-model evidence** | **None.** No NemoChonk artifact access/load, no context/tokenizer/decode/inference, no CUDA/RTX/hardware validation. |
| **Known limitations / unvalidated behavior** | Target buildability/toolchain; semantic re-authoring of all 14 patches; model-class/memory factory, context scheduler/decode rewrite, `llama_memory_i`/KV transaction rewrite, `llama_moe_cache`/external-expert interaction, CPU tiled/repack/fusion hook coverage, CUDA split/custom-op/stream compatibility; ABI drift (`llama_context_params` 160→176 upstream, expected forge 184 with appended `paged_kv`; `ggml_backend_dev_caps` 5→6; 80 patch-added symbols) not implemented; public API/contract compatibility not verified on target. |
| **Resulting provider revision / compatibility** | Public forgeCORE `1e6b48c` docs-only / code baseline `635cc40`; proposed target `517de4be6`/`b13531` **not adopted/built**; public `forge-core` API/contract versions may remain unchanged in an authorized migration but must be verified; RAMforge pin/native series unchanged. Any pin adoption requires a verified target manifest/build/evidence and separate RAMforge authorization. |
| **Evidence classification** | **Design-only / implementation in progress (N2.2), not validated; not target-ready.** |

### M2 — Bounded CPU runtime guarantees

| Required evidence field | Status |
|---|---|
| **Ownership / dependency attribution** | **forgeCORE/native** owns target model load, tensor storage/mapping/residency facts, context effective readback/memory breakdown and CPU lifecycle cleanup; **upstream llama.cpp/ggml** owns native execution; **RAMforge** owns bounded CPU policy/admission/effective-config enforcement/finite-logit guard/residency verification/cleanup orchestration (N2-R + M5 implemented/tested synthetic). Integrated target validation requires M1 baseline, target artifact access and separate N3-scope authorization. |
| **Implementation status** | **RAMforge bounded-CPU runtime policy is implemented and tested at synthetic/pure/fixture level; target NemoChonk runtime guarantees are absent/unverified.** N2-R + M5 implement fail-closed host/cgroup admission, file-backed `mmap-no-prefetch`/no-repack contract, service post-load all-tensor host/file-backed verification, effective `n_ctx`/`n_ctx_seq`/`n_seq_max`/`n_batch`/`n_ubatch` policy/re-admission, post-context measured host context+compute check and unload cleanup, explicit token-ID input and finite-logit rejection before sampling. N2-I tiny-fixture probe on the old provider baseline observed 12/12 and 37/37 host+file-backed tensors, effective 64→256 context, host context+compute 8,192+53,056 B / 32,768+58,304 B, serialization-only `state_size` 17/20 B — **fixture-level evidence only, not NemoChonk target evidence**. No target NemoChonk load/context exists. |
| **Automated test evidence** | RAMforge N2-R + M5 workspace **1,314 passed / 0 failed / 138 ignored** across 44 targets in parallel and serial runs (11 new M5 tests covering effective-config rejection/re-admission/cleanup and NaN/+Inf/−Inf rejection across direct/batched/CUDA paged/continuous/legacy/speculative paths); synthetic bounded CPU fixture tests and N2-I provider tests (old baseline); no target model/target-build tests. |
| **Native build / regression evidence** | **None at target.** M1 target build/patch series is not implemented; no target bounded-CPU integration/regression run. |
| **Hardware / target-model evidence** | **None.** No NemoChonk artifact access/load/execution, no real model context, no tokenizer execution, no inference or CUDA/RTX/hardware validation. Target all-tensor host/file-backed status, measured effective context/memory breakdown and cleanup remain unmeasured. |
| **Known limitations / unvalidated behavior** | Target tensor residency/mapping under re-authored patches 0002/0003/0004 not audited; target `n_ctx` padding (upstream still pads 256) not exercised live through RAMforge; memory breakdown/anonymous requirement/headroom not measured on target; lifecycle cleanup, finite-logit/determinism and effective re-admission not validated against a real loaded model. Fixture/source evidence does not substitute for target evidence. |
| **Resulting provider revision / compatibility** | RAMforge pin `55166f9` / native `v0.5.0` 13/29 and public forgeCORE `1e6b48c`/code `635cc40` unchanged; target not adopted. N2-I provider-contract readiness GO applies to the N2-R bounded CPU policy path, not to NemoChonk target readiness. |
| **Evidence classification** | **RAMforge policy implemented/tested synthetic; target runtime guarantee unsupported/inconclusive — blocked on M1 and separate target validation authorization.** |

### M3 — Authoritative hybrid-state resource facts

| Required evidence field | Status |
|---|---|
| **Ownership / dependency attribution** | **Upstream llama.cpp/ggml** owns attention/KV/SSM/indexer/recurrent state semantics and target hybrid memory classes; **forgeCORE** owns provider/core state facts/measurement path and any additive contract if later justified; **RAMforge** owns resource accounting/admission interpretation and fail-closed unknown handling. |
| **Implementation status** | **Unsupported/unknown; no authoritative state-byte facts or runtime measurement path at current or target baseline.** N1/N2 metadata established 8 per-layer KV `1` entries (layers 3,7,12,17,22,27,32,36) and 32 zeros plus upstream `n_head_kv==0` recurrent/SSM source semantics, but this is metadata/source-level only. N2-I provider confirmed `Context::state_size` is serialization-only, `Context::memory_breakdown` is aggregate/point-in-time without KV/non-KV split, and no per-layer state API exists at current pin. N2.1 identifies target `create_memory`/`get_memory_layers`/hybrid memory classes as future measurement anchors but performs no measurement and proposes no per-layer contract now. RAMforge preserves unknown KV/SSM/indexer state and rejects NemoChonk via `RequiredResourcesUnknown`. |
| **Automated test evidence** | N1 metadata/KV accounting tests and N2-R/M5 synthetic unknown-state rejection tests verify fail-closed behavior only; no target state-byte measurement or state contract test; N2.1 ran no target build/test/context measurement. |
| **Native build / regression evidence** | **None at target** (M1 not implemented); no target context/memory breakdown or state export/import measurement. |
| **Hardware / target-model evidence** | **None.** No NemoChonk artifact/context/tokenizer/inference/hardware validation; no measured per-layer attention/KV/SSM/indexer/runtime bytes, reload/rollback/cleanup facts, or aggregate-vs-per-layer sufficiency evidence. |
| **Known limitations / unvalidated behavior** | Per-layer hybrid state bytes/layout, zero-entry semantics, reload/rollback/cleanup, runtime residency vs serialization bytes, and whether aggregate `memory_breakdown` plus source facts can bound admission are unverified. Unknown values must not be treated as zero or measured residency. A per-layer contract is not justified before target measurement and requires separate evidence/authorization. |
| **Resulting provider revision / compatibility** | Public forgeCORE `1e6b48c`/code `635cc40` and RAMforge pin `55166f9` unchanged; target `517de4be6` not built; no state API/ABI change proposed. |
| **Evidence classification** | **Unsupported/unknown; blocked on M1 target build + target context measurement.** |

### M4 — Tokenizer compatibility

| Required evidence field | Status |
|---|---|
| **Ownership / dependency attribution** | **Upstream llama.cpp/ggml** owns `tekken-num3` pre-tokenizer enum/regex engine/Unicode behavior; **forgeCORE** owns provider vocabulary/tokenizer wrapper, target build and native validation evidence; **RAMforge** owns explicit-token input policy, text-prompt decision and no-tokenizer-parity boundary. |
| **Implementation status** | **Source-level only on proposed target; unvalidated at current baseline and target.** Current pinned native `v0.5.0` has zero `tekken-num3` source matches and rejects the pre-tokenizer (N2/N2-I audit); N2.1 confirms proposed target `517de4be6` contains `LLAMA_VOCAB_PRE_TYPE_TEKKEN_NUM3=66`, dedicated regex engine (`llama-vocab-regex.cpp/.h`) and initialization/Unicode case-splitting fixes, but target is not built/tested. No target native load/encode/decode/round-trip/parity evidence. RAMforge explicit token-ID path (`TokenGenerationOptions`/`generate_from_tokens`, JSON-lines `prompt_tokens`, vocabulary validation) is implemented/tested synthetic/protocol only; no real tokenizer execution or real decode; text prompt path unvalidated; no tokenizer parity claimed. |
| **Automated test evidence** | N2-I historical old-baseline tokenizer suite (17/17) and N2/N2.1 source audits are not target `tekken-num3` evidence; N2.1 executed source/revision/apply/ABI/docs checks only; RAMforge N2-R/M5 explicit-token validation/protocol and synthetic tests pass. No target tokenizer tests run. |
| **Native build / regression evidence** | **None at target** (M1 not implemented); no target tokenizer/vocab suite. |
| **Hardware / target-model evidence** | **None.** No NemoChonk artifact access/load, tokenizer execution, tokenization/generation or hardware validation. Explicit-token-only first smoke remains a documented boundary **only if** target native model load passes pre-type support; it does not establish tokenizer parity or text-prompt readiness. |
| **Known limitations / unvalidated behavior** | Target `tekken-num3` load/encode/decode, Unicode/regex behavior, tokenizer parity with RAMforge, and text-prompt scope are unverified; model load still requires native pre-type support even for explicit IDs; no tokenizer execution or real decode occurred. |
| **Resulting provider revision / compatibility** | Public forgeCORE `1e6b48c`/code `635cc40` and RAMforge pin `55166f9` unchanged; target `517de4be6` not built; no public API/ABI change proposed. |
| **Evidence classification** | **Source-level only / unvalidated — blocked on M1 target build/load and target tokenizer validation.** |

---

## 3. Ownership and remaining dependency summary

| Outcome | Primary owner(s) | Current evidence-backed status | Remaining dependency / next gate | Authorized now? |
|---|---|---|---|---|
| **M1** Native NemoChonk compatibility | forgeCORE/native + upstream llama.cpp/ggml | Design-only; target `517de4be6`/`b13531` proposed; 14 patches need semantic re-authoring; no target build/migration; N2.2 #12 open with no evidence | Provider-owned N2.2 implementation/authorization → G0–G5 target build, patched series/manifest/ABI, CPU/CUDA regressions; separate RAMforge pin adoption | **No RAMforge pin/native adoption authorized**; provider work owned by forgeCORE |
| **M2** Bounded CPU runtime guarantees | forgeCORE/native + RAMforge (upstream execution) | RAMforge bounded CPU policy/M5 synthetic tests complete; target residency/memory/effective-config/cleanup guarantees absent; fixture/source evidence only | M1 target baseline + separately authorized target NemoChonk bounded-load validation/measurements; no N3 until M2 evidence | **No target load/validation or N3 authorized** |
| **M3** Authoritative hybrid-state resource facts | Upstream llama.cpp/ggml semantics + forgeCORE provider facts + RAMforge accounting | Unknown/unsupported; no authoritative state bytes/measurement path; fail-closed `RequiredResourcesUnknown` correct | M1 target build + target context/source measurement; reuse aggregate/provider facts first; additive per-layer contract only if measurement proves insufficient and separately authorized | **No state contract/model measurement authorized** |
| **M4** Tokenizer compatibility | Upstream llama.cpp/ggml + forgeCORE provider wrapper + RAMforge input policy | Source-level only at target; current pin rejects `tekken-num3`; no target build/load/encode/decode/parity; explicit-token boundary documented | M1 target build/load + target tokenizer validation; RAMforge explicit-token vs text decision; no parity claim without evidence | **No tokenizer/model execution authorized** |
| **M5** RAMforge bounded CPU safety (predecessor) | RAMforge | **Complete:** N2-R + M5 code/tests (`X1`/`X2` resolved; 1,314 synthetic/pure tests; no real model context/inference) | Preserved; real-target validation remains M2/N3 | Done; does not authorize N3 |
| **M6** Explicit N3 authorization/validation plan | RAMforge/shared governance | **Not authorized/not started** | Only after M1–M4 evidence and explicit follow-up decision; pin adoption separately authorized | **No** |

**Critical path:** M1 provider/native implementation and verified target baseline → M2/M3/M4 target evidence (provider facts + RAMforge consumption/validation) → separate RAMforge pin-adoption decision → explicit N3 authorization. No M1–M4 provider implementation, pin advancement, target model access or N3 execution is authorized by this Hub phase.

---

## 4. N3 readiness decision

**Decision: NO-GO for NemoChonk bounded CPU N3 at this baseline.**

Basis:
- **M1:** target native NemoChonk capability is design-only; all 14 patches need semantic re-authoring; no target build/patches/ABI/provider compatibility evidence; current pinned native has no `nemochonk`/`tekken-num3` support.
- **M2:** RAMforge bounded CPU policy and M5 safety closure are ready and synthetic-tested, but no target NemoChonk load, all-tensor host/file-backed verification, effective-config live readback, measured memory breakdown or cleanup evidence exists.
- **M3:** no authoritative KV/SSM/indexer/hybrid state byte facts; `state_size` is serialization-only and memory breakdown is aggregate; RAMforge fail-closed unknown handling remains required.
- **M4:** `tekken-num3` is source-present at the proposed upstream target only; no target load/encode/decode/parity evidence; explicit-token-only scope is a possible boundary if native load works, not a tokenizer-parity claim.
- **Authorization:** RAMforge pin remains `55166f9`; newer forgeCORE public baseline/14-patch series not adopted; NemoChonk has not been loaded/executed; N3 is not authorized.

A future change to GO requires evidence-backed completion of M1–M4 and separate pin-adoption/N3 authorization. A typed capacity rejection during a properly authorized bounded N3 attempt remains a valid outcome if resource admission cannot bound the target; an unverified load/execution is not.

---

## 5. Untested areas and non-claims

- No NemoChonk artifact access/load/copy/download, real model context creation, tokenizer execution, inference/decode or CUDA/RTX/hardware validation in this phase or N2.1.
- No target baseline build, patch migration, `forge-sys` ABI update/probe rebuild, CPU/CUDA regression run, or patched target source verification.
- No target bounded-CPU load/residency/memory/cleanup/effective-context/finite-logit determinism evidence; N2-I tiny-fixture probe and RAMforge synthetic tests are not target evidence.
- No authoritative per-layer hybrid state measurements or per-layer provider contract; no tokenizer parity or text-prompt validation.
- No RAMforge pin/native/provider change; no N3 authorization; no provider/upstream repository edit from this RAMforge assessment. Manual validation **NOT TESTED**.

---

## 6. Coordination, Git and Hub state

- **RAMforge docs:** new M1–M4 readiness report, `docs/README.md`, `docs/roadmap/DEVELOPMENT_ROADMAP.md`, N2-I §10/N2-R §11/M5 addenda; docs-only on top of M5 code/docs `79220f0`.
- **RAMforge issue #25:** `https://github.com/NeonMC23/RAMforge/issues/25` / Project item `PVTI_lAHOBCifs84BwXpczhT5-MU` — RAMforge assessment/coordination record (closed/Done after publication; final comment URL recorded in Hub).
- **Shared Hub phase:** `PVTI_lAHOBCifs84BwXpczhT5-Ps` (`M1–M4 NEMOCHONK NATIVE READINESS — shared Hub phase`, In Progress); outcome items M1 `PVTI_lAHOBCifs84BwXpczhT5-S4` (In Progress), M2 `PVTI_lAHOBCifs84BwXpczhT5-WE` (Blocked), M3 `PVTI_lAHOBCifs84BwXpczhT5-Yk` (Blocked), M4 `PVTI_lAHOBCifs84BwXpczhT5-bU` (Blocked); Workstream MoE, Work Type Research, Owner Shared, Repository Scope Cross-repository, Priority High, Roadmap Milestone `M1-M4-NEMOCHONK-NATIVE-READINESS`.
- **Provider references:** forgeCORE N2.1 design issue #11 / item `PVTI_lAHOBCifs84BwXpczhT4ISo` closed/Done; public `1e6b48c`; N2.2 implementation issue #12 OPEN/provider-owned (no evidence at baseline check); RAMforge pin unchanged `55166f9`.
- **Final Git state:** code unchanged in this assessment; docs commit containing this report and Hub readback recorded in RAMforge issue #25/Hub README; branch `main`, local/origin/public match, clean worktree. **Manual validation: NOT TESTED.**

---

## 7. M1 follow-up tracking addendum (2026-12-22)

Live follow-up tracking snapshot: [`../M1_FOLLOWUP_N2_2_TRACKING_2026-12-22/README.md`](../M1_FOLLOWUP_N2_2_TRACKING_2026-12-22/README.md) (RAMforge issue #26 / item `PVTI_lAHOBCifs84BwXpczhT67E8`). Public state at that check: forgeCORE N2.2 issue #12 remains OPEN, created/updated `2026-12-22T14:26:56Z`, 0 comments, no public implementation/evidence commits; forgeCORE public `main` remains `1e6b48c` (N2.1 docs-only); RAMforge pin `55166f9` unchanged. **M1 remains In Progress/open**; no N2.2 target baseline/patch migration/ABI/build/regression/provider-contract evidence is published yet, so M1 cannot be accepted and **M2–M4 remain Blocked; N3 remains NO-GO/not authorized**. RAMforge consumer contract compatibility checklist and remaining dependencies are recorded in the follow-up report; no provider/native/model/hardware changes or N3 authorization occurred. **Manual validation: NOT TESTED.**

---

## 8. N2.2 provider delivery consumer reassessment addendum (2026-12-22)

N2.2 provider delivery is now published at forgeCORE public `38ee3ed907a5759ebffd2df887df0c39eaf4b315` / implementation `8e2667b0ac850a5c2d674b44b8b4dd91690ffe19` (issue #12 closed/Done `15:27:34Z`). Full RAMforge consumer reassessment: [`../M1_N2_2_DELIVERY_REASSESSMENT_2026-12-22/README.md`](../M1_N2_2_DELIVERY_REASSESSMENT_2026-12-22/README.md) (issue #27 / item `PVTI_lAHOBCifs84BwXpczhT8PCo`). Reviewed evidence: exact target `517de4be6`/`b13531`, manifest SHA `1abc783...`, 14 semantically re-authored patches/30 files with verified apply/replay/hashes, raw ABI layout tests 13/13, clean CPU/CUDA builds, workspace CPU **544 passed / 0 failed / 78 ignored**, RTX 3050 fixture/contract hardware **44/44** (Qwen2.5 model-env skipped), public `forge-core` API/contracts unchanged and source-compatible with RAMforge bounded-CPU surface. Provider baseline accepted at source/API level; **M1 remains In Progress/open** pending separately scoped RAMforge pin-adoption/native rebuild/relink/workspace verification and target-model validation; **M2–M4 remain Blocked; N3 NO-GO**; no RAMforge pin/runtime/native/model/hardware change; manual validation NOT TESTED.

---

## 9. b13531 candidate consumer validation addendum (2026-12-22)

Isolated RAMforge consumer validation of candidate `38ee3ed` / target `517de4be6` (`b13531`; manifest `1abc783...`; 14 patches/30 files): [`../M1_B13531_CONSUMER_REVIEW_2026-12-22/README.md`](../M1_B13531_CONSUMER_REVIEW_2026-12-22/README.md) (RAMforge issue #28 / item `PVTI_lAHOBCifs84BwXpczhT8vxw`). Results: manifest hash-check/verify-applied/verify-series/verify-native-pin exit 0 (30 applied files); independent clean CPU and CUDA target native builds; isolated RAMforge pin-only compile exit 0 with pre-migration tests **1,313 passed / 1 failed / 138 ignored** (sole failure hardcoded `EXPECTED_FORGECORE_REV`); bounded 7-file isolated metadata/verifier/test-helper migration yields **1,314 passed / 0 failed / 138 ignored** CPU and CUDA-linked, plain Clippy exit 0, migrated verifier passes CPU and full independent CUDA; source/API **Compatible**, compile **Compatible**, non-model workspace tests **Requires Migration**, hardware/real-model/NemoChonk/tokenizer/state **Untested/Inconclusive**. Recommendation **GO WITH PREREQUISITES** for a separately authorized production adoption change (pin/lock, constants, verifier, test helper, clean rebuild/relink, canonical CUDA digest, current-reference docs); production pin remains `55166f9`/native `v0.5.0`+13/29; **M1 remains In Progress/open** pending explicit adoption; **M2–M4 Blocked; M5 complete; N3 NO-GO**; no provider handoff needed; manual validation NOT TESTED.

---

## 10. N2.3 provider successor consumer review addendum (2026-12-22)

N2.3 is now the current candidate review target (N2.2 `38ee3ed` historical): [`../M1_N2_3_CONSUMER_REVIEW_2026-12-22/README.md`](../M1_N2_3_CONSUMER_REVIEW_2026-12-22/README.md) (RAMforge issue #29 / item `PVTI_lAHOBCifs84BwXpczhUEXiw`). Provider N2.3 public `8fe14e3` / implementation `9d11a9e` (target `517de4be6`/`b13531`; manifest `65a4b14b...`; 14 patches/30 files; issue #13 closed/Done) fixes the N2.2 native paged multi-stream batch splitter abort (patch 0006: `split_simple` only `n_stream == 1`, `split_equal` for multi-stream paged) and internal `deepseek41`/`hy_v4_flash` Rust bounds; no public API/C ABI/contract change. RAMforge's dedicated CUDA paged path uses single-sequence batches; generic multi-sequence batch methods benefit from the provider fix; `deepseek41`/`hy_v4_flash` remain unregistered/fail-closed at RAMforge execution registry/preflight/paged-KV layers and runtime-untested, with no architecture-specific support claimed. N2.2 migration remains valid after N2.3 revision/`llama-kv-cache.cpp` hash/CUDA-digest adjustments; isolated validation passed manifest apply/replay/hash, independent CPU/CUDA builds, migrated verifier, and full non-model workspace **1,314/0/138** CPU/CUDA-linked. Recommendation **GO WITH PREREQUISITES** for separately authorized production adoption; production pin remains `55166f9`/native `v0.5.0`+13/29; **M1 remains In Progress/open** pending explicit adoption; **M2–M4 Blocked; M5 complete; N3 NO-GO**; no provider handoff needed; **manual validation NOT TESTED**.


---

## 11. N2.3 production adoption and readiness assessment addendum (2026-12-23)

N2.3 production adoption is complete and **M1 production integration is closed** under explicit authorization: forgeCORE `8fe14e3...` / native `b13531` `517de4be...` + N2.3 manifest `65a4b14b...` (14/30); canonical CPU/CUDA builds, production verifier/relink, CPU/CUDA-linked workspace **1,314/0/138** and focused/ABI checks passed; canonical CUDA digest `a4f1e49c...`. NemoChonk readiness assessment: **~34% demonstrated technical readiness** (range 28–40%; generic/foundation ~87%, target-specific ~17%, end-to-end 0%) — not an execution probability; native target load/residency/state/tokenizer/inference gates remain blocked. **M2–M4 remain Blocked; N3 remains NO-GO**. Report: [`../M1_N2_3_PRODUCTION_ADOPTION_AND_NEMOCHONK_READINESS_2026-12-23/README.md`](../M1_N2_3_PRODUCTION_ADOPTION_AND_NEMOCHONK_READINESS_2026-12-23/README.md) (issue #30 / item `PVTI_lAHOBCifs84BwXpczhUEpmE`). NemoChonk execution NOT TESTED; manual validation NOT TESTED.


---

## 12. M2-A NemoChonk bounded CPU load addendum (2026-12-23)

On the adopted N2.3 production baseline, actual NemoChonk metadata inspection succeeded, but the first safe bounded-CPU load attempt (`serve --bounded-cpu`, context 64/batch 1/ubatch 1/f16/threads 2/CPU-only) failed closed at bounded admission with **`required_resources_unknown`** (32 zero per-layer KV entries; unknown SSM/indexer non-KV bytes) before tokenizer/native model load. Native source/compiled `llama_model_nemochonk` symbols are present (source/compiled evidence only); no target load/context/residency/effective-config/cleanup lifecycle was established. **M2 remains Blocked** on M3 authoritative hybrid-state facts (recommended next step: M3-A state-fact derivation/measurement, separate authorization); M3/M4 remain Blocked; N3 NO-GO; readiness remains ~34%. Report: [`../M2A_NEMOCHONK_BOUNDED_CPU_LOAD_AND_RESIDENCY_2026-12-23/README.md`](../M2A_NEMOCHONK_BOUNDED_CPU_LOAD_AND_RESIDENCY_2026-12-23/README.md) (issue #31 / item `PVTI_lAHOBCifs84BwXpczhUFl8g`). Manual validation/NemoChonk execution NOT TESTED.
