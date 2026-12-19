# Engineering stabilization & harmonization results

**Sanitized summary — local absolute paths and private model locations are intentionally omitted.**  
**Manual validation:** NOT TESTED.

## Baseline and revisions

- RAMforge baseline: `1bb3cfe94ad9a4e6fdbdf60f5485ae6823b38d3e` (main, clean before campaign)
- Remediation commits (in order): `1576478` baseline audit; `952d0c0` supervisor/journal; `e13b096` staging; `60c0ee3` prefix/continuous; `d0cd20d` experts/adapter; `bf7a4b7` streaming/paged-KV; `ada97e4` overwrite quiescence; `6a0e907` tooling/docs; campaign doc/evidence commit(s) follow.
- forgeCORE pin: `55166f98327187c45be245c7b734e90555ab2192` (unchanged in `Cargo.toml`, `Cargo.lock`, contract test)
- Native substrate: `v0.5.0` `7fe450e19305b828c199d602c23a8337aaa1f03b`, 13 forgeCORE patches / 29 changed files; CUDA artifact reference SHA-256 `3e7319f0c166835d5d303b1d031ef199c14d1f58ced470caf27b7f1517c74071`

## Commands and outcomes

| Check | Outcome |
|---|---|
| `cargo check --workspace --all-targets` | Exit 0 |
| `cargo clippy --workspace --all-targets --locked` | Exit 0; pre-existing non-fatal warnings remain (unused mut, unused optional deps, CLI style) |
| `cargo test --workspace --locked` (with pinned native env + existing tiny fixture) | **1273 passed / 0 failed / 138 ignored** across 45 summaries |
| `scripts/verify-native-r124.sh --root "$FORGE_LLAMA_DIR"` | Exit 0; verified pin, 13-patch/29-file state, source hashes, CPU libs, CUDA artifact SHA, 7 symbols |
| `scripts/verify-native-r124.sh --root "$FORGE_LLAMA_DIR" --skip-cuda` | Exit 0 |
| Focused `runtime_intel::supervisor::tests` | 34 passed / 0 failed |
| Focused `host_staging` tests | 5 passed / 0 failed |
| Focused `shared_budget` tests | 5 passed / 0 failed |
| Focused `inference_service::tests` | 10 passed / 0 failed |
| Focused `runtime_intel::continuous::tests` | 21 passed / 0 failed |
| Focused `paged_kv::tests` + `cuda_paged_kv::tests` lib units | 24 passed / 0 failed |
| Focused `forgecore::tests` | 7 passed / 0 failed |
| `async_streaming` filtered lib tests | 9 passed / 0 failed |
| `cuda_dynamic_expert_real` (tiny fixture, RTX 3050) | 2 passed / 0 failed |
| `cuda_external_experts_real` (tiny fixture, RTX 3050) | 2 passed / 0 failed (includes quiescent overwrite + validation rollback) |
| `dynamic_expert_real` (tiny fixture, CPU) | 2 passed / 0 failed; DeepSeek real-model test skipped without `FORGE_TEST_MODEL` (not claimed) |
| Staging post-stage failure hardware test | Attempted with available tiny fixture; rejected before staging because fixture lacks layer 2/preflight metadata — **not validated** |
| Manual validation | **NOT TESTED** |

## Evidence classification

- **Source-verified + unit/fixture tested:** supervisor/journal P0/P1 fixes; host-staging error propagation; shared-budget poison recovery; prefix-cache invalidation; continuous release tracking; ForgeCore device-selection mismatch; fixture dynamic CPU/CUDA and external CUDA quiescent-boundary execution.
- **Source-fixed, hardware failure-injection unexecuted:** staging commit/abort/invalidation cleanup, static expert window rollback, deferred CUDA release failure retention, paged-KV COW restore-failure and release-drain ordering, async poisoned/accounting mismatch paths, overwrite active-lease rejection.
- **Deferred P2/P3:** see `ENGINEERING_STABILIZATION_REMEDIATION.md` §4 and baseline `F-022`.
- **Historical evidence only (not re-run):** earlier real DeepSeek partial-offload CUDA and paged-KV campaign evidence remains valid for its recorded revisions; not claimed as current-campaign hardware validation.
- **Not claimed:** async SSD→RAM→VRAM overlap, pipeline scheduler, performance improvement, manual validation, OS/driver/package changes, forgeCORE/Studio/root source edits, model changes.
