# forgeCORE `5e80585` compile-fix handoff (2026-12-28)

**Owner:** forgeCORE. **Tracker:** https://github.com/NeonMC23/forgeCORE/issues/25
**Discovered by:** RAMforge N5.0 integration after RAMforge public `main` advanced to `26a4970` (FC-PAGED-KV consumer adoption pinning forgeCORE `5e805850d0e1eed7a5d6023e69f474b028791665`).

## Blocker

`forge-core` at `5e80585` does not compile; `crates/forge-core/src/context/gpu_paged_kv.rs` has 5 errors:

- `E0521` (`validate_sequence_mirror` passes `operation: &str` to `map_paged_status(operation: &'static str, ...)`; helper formats strings so `&str` is sufficient).
- Four `E0502` at `record_mirror_issue(&mut observation, format!(... observation.<field> ...))` for `native_registered_blocks`/`mirrored_registered_blocks` and `native_active_sequences`/`mirrored_sequences`; copy field values into locals before the mutable call.

## Diagnostic validation

A temporary local copy with those 5 edits plus a temporary 16-patch CPU native tree allowed RAMforge `cargo check --workspace --all-targets` to pass, and RAMforge N5.0 focused tests/JSON-lines campaigns passed (10/12/2/14/2 unit tests, 100/100 N5.0, 124/124 N4 regression). No forgeCORE repository, canonical RAMforge repo dependency, or canonical native tree was modified for this diagnostic; RAMforge later fixed its own unrelated `clear_kv_or_fail!` macro-hygiene compile error in commit `ef5fb7a`.

## Follow-up required in forgeCORE

1. Fix the 5 errors, validate `cargo check`/tests in forgeCORE, and publish a normal commit on forgeCORE `main`.
2. RAMforge then performs a separately scoped pin/lock/verifier/documentation update and clean integrated validation. Until then RAMforge public `main` remains compile-blocked by its pinned dependency; N5.0 report records non-clean integration status and does not claim a clean published-tree build.


## Resolution (2026-12-31)

- forgeCORE issue #25 compile defects were corrected publicly in `ba4c740` (B2 paged-KV status lifetime/borrow fix + unit tests) with follow-up all-target test compile fixes in `954bbb6` and executed CPU validation evidence in `10ed781afb45f712b7628a8b024ed6c9d2a79a70` (public forgeCORE `main`).
- RAMforge adopted that exact public revision in commit `3c8a75c`. The real public-dependency integrated CPU baseline (separated 16-patch CPU native tree; canonical old 14-patch tree untouched) passed check, Clippy 0 errors, workspace 1,419/0/160, fixtures, N5 JSON-lines 100/100, N4 regression 124/124, dependency contract 3/0 and native CPU verifier exit 0. GPU/CUDA hardware validation remains deferred.
- See `docs/research/FC_PAGED_KV_COMPILE_RECOVERY_2026-12-31/README.md` and forgeCORE `docs/evidence/FC_PAGED_KV_COMPILE_FIX_25_2026-12-31/README.md`.
