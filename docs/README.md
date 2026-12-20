# RAMforge documentation index

This index separates current reference documents from dated research and handoff history. Where older documents disagree with the current integration pin/state, the current pin/status below and the stabilization campaign documents take precedence for the current tree.

## Current references

- [Root README](../README.md) — project overview, build/test requirements, current forgeCORE/native pins and stabilization summary.
- [ForgeCore integration contract](FORGECORE_INTEGRATION.md) — pinned dependency, ownership boundary, consumed safe API surface, native prerequisite and upgrade procedure.
- [Development roadmap](roadmap/DEVELOPMENT_ROADMAP.md) — canonical long-lived roadmap with dated campaign milestones; current dependency pin is forgeCORE `55166f98327187c45be245c7b734e90555ab2192`.
- [Engineering stabilization & harmonization 2026-12-19](research/ENGINEERING_STABILIZATION_HARMONIZATION_2026-12-19/README.md) — current audit baseline, remediation report, async SSD→RAM→VRAM pipeline readiness verdict, cross-repository contract matrix and sanitized evidence.
- [Cross-repository async readiness reconciliation 2026-12-19](research/CROSS_REPOSITORY_ASYNC_READINESS_RECONCILIATION_2026-12-19/RECONCILIATION_REPORT.md) — current cross-repository reconciliation of RAMforge `061bdf6` (pin `55166f9`, 13-patch native) with forgeCORE public `635cc40` (14-patch native): contract comparison, unresolved issue register, minimum async transfer contract proposal, readiness gates and evidence index.
- [Async pipeline architecture design 2026-12-19](research/ASYNC_PIPELINE_ARCHITECTURE_DESIGN_2026-12-19/RAMFORGE_ARCHITECTURE.md) — **proposed** RAMforge architecture, lifecycle, forgeCORE boundary questions, provider compatibility recommendation, phase plan and evidence; forgeCORE response/resolutions `73d2610` compared and architecture convergence mutually acknowledged with conditions/initial-scope exclusions (22 current comparison rows: 2 AGREED, 15 AGREED WITH CONDITIONS, 5 OUT OF SCOPE; provider questions Q-01..Q-14 resolved with conditions; Stage 0 contract/adoption prerequisites and internal policy questions remain; underlying conflicts open; no shared contract implementation, API/ABI, pin change, overlap claim or implementation authorization).
- [NemoChonk 95B target assessment 2026-12-20](research/NEMOCHONK_95B_TARGET_ASSESSMENT/README.md) — N0 metadata-only target characterization of the primary upcoming MoE artifact (`NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL`): artifact inventory, hybrid/MoE topology, hardware/memory constraints, RAMforge capability matrix, metadata-accounting/KV findings, unsupported/unvalidated requirements, implementation dependency graph and proposed N1 metadata hardening / N2 provider-native support / N3 bounded first-inference gates; 177B retained as subsequent target; no inference or implementation performed.
- [Handoff index](handoff/README.md) — dated engineering handoff and campaign history (R3–R15, M1, R10.x, etc.).
- [Research directory](research/) — per-campaign evidence and design records. Recent campaigns:
  - [N0 NemoChonk 95B target characterization 2026-12-20](research/NEMOCHONK_95B_TARGET_ASSESSMENT/README.md) — metadata-only assessment of `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL` (`nemochonk`, 40 layers, 28 MoE layers, 512 experts/top-10, 56 MXFP4 routed-expert tensors, 53,382,844,864 bytes): artifact/topology inventory, hardware/memory constraints, capability matrix, unsupported/unvalidated requirements, dependency graph, proposed N1/N2/N3 gates and sanitized evidence; identifies NemoChonk as primary MoE target with 177B retained as subsequent; **no inference/implementation performed** and execution remains unsupported (`NOT TESTED` manual validation).
  - [REAL-MOE-CUDA-VALIDATION 2026-12-19](research/REAL_MOE_CUDA_VALIDATION_2026-12-19/README.md) — real DeepSeek partial-offload callback evidence.
  - [R12.4 CUDA paged-KV](research/R12_4_CUDA_PAGED_KV/) — M1–M3.4 paged-KV vertical-slice evidence and contract notes.
  - [Stabilization & harmonization 2026-12-19](research/ENGINEERING_STABILIZATION_HARMONIZATION_2026-12-19/README.md).

## Current status snapshot

- **forgeCORE pin:** `55166f98327187c45be245c7b734e90555ab2192` (unchanged; guarded by `crates/ramforge-runtime/tests/forgecore_dependency_contract.rs`).
- **Native substrate:** llama.cpp/ggml `v0.5.0` `7fe450e19305b828c199d602c23a8337aaa1f03b` + 13 forgeCORE patches / 29 changed files; verify with `scripts/verify-native-r124.sh --root "$FORGE_LLAMA_DIR"`.
- **Current verification entry point:** `scripts/test.sh` resolves `FORGE_LLAMA_DIR` (or pass it explicitly) and `LD_LIBRARY_PATH`; see the stabilization results for the latest executed counts and explicit non-evidence.
- **Primary MoE target (N0 characterization complete 2026-12-20, metadata-only):** `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL` (`nemochonk`) replaces the 177B artifact as the primary upcoming MoE target; the 177B target remains subsequent. RAMforge inspection/planning is generic only and currently reports execution unsupported for this architecture (MXFP4 routed experts, native `nemochonk` architecture absent from the pinned toolchain, metadata-accounting/KV caveats). Proposed N1 metadata hardening, N2 provider/native support and N3 bounded first-inference smoke are **not started/not authorized**; no inference was attempted. See [N0 target assessment](research/NEMOCHONK_95B_TARGET_ASSESSMENT/README.md).
- **Manual validation:** NOT TESTED unless a campaign report explicitly records an executed manual procedure.

## History note

Dated documents under `handoff/` and older `research/` directories are historical snapshots. Many record earlier dependency pins (`c7d80731...`, `52dd15a...`, etc.) and earlier native patch series; they are retained for traceability rather than rewritten. Newer campaign documents classify what was implemented, tested, hardware-validated, historical or deferred at their recorded revisions.
