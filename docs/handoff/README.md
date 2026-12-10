# RAMforge engineering handoff

This directory is the transfer package for a new developer or agent arriving without the prior conversation. It documents the repository as it exists, separates verified facts from investigation records and proposals, and identifies the planned replacement numerical core as **ForgeCore**.

> **R10 planning milestone (2026-12-07):** [R10_PLANNING_2026-12-07.md](R10_PLANNING_2026-12-07.md) records the architecture/research/roadmap consolidation for R10: the hybrid Global Execution Planner, controlled autonomy, resource model, subsystem contracts, three scenarios, ten validation gates and 92 roadmap objectives. No R10 runtime feature was implemented. The full dossier is `docs/research/R10_ARCHITECTURE_CONSOLIDATION/`.

> **R9 stabilization and R10.0/R10.1 implementation (2026-12-07):** [R9_R10_2026-12-07.md](R9_R10_2026-12-07.md) records the R9 evidence/IO/movement corrections, canonical R10.0 resource/capability/proposal/autonomy contracts, and the shadow-only Global Execution Planner with bounded candidate composition, conflict detection, global feasibility, deterministic arbitration, persistence and CLI. It remains shadow-only; no plan was applied.

> **R10.2/R9-C/R10.3 execution campaign (2026-12-07):** [R10_EXECUTION_2026-12-07.md](R10_EXECUTION_2026-12-07.md) records the controlled legacy-CPU execution controller and `orchestrate execute`, genuine real-model read/compute overlap via `io overlap-model` (1.5B under 512 MiB, identical hidden state, 98.75% temporal overlap), and strict R10.3 transition foundations for managed releases. Native/ForgeCore execution, dynamic migration, heterogeneous execution and interruption remain blocked.

> **R10.14 live-runtime campaign (2026-12-10):** [R10_14_LIVE_RUNTIME_2026-12-10.md](R10_14_LIVE_RUNTIME_2026-12-10.md) records versioned live runtime configuration applied to the continuous scheduler with per-execution attribution and in-flight immutability, multi-generation operation-registry snapshots with corrupt-newest fallback, empirically evaluated predictive interval coverage, and the sustained soak campaign. Raw data is in `R10_14_LIVE_RUNTIME_2026-12-10.json`. Shared native streaming and long-horizon drift adaptation remain limitations.

> **R10.13 integration campaign (2026-12-10):** [R10_13_INTEGRATION_2026-12-10.md](R10_13_INTEGRATION_2026-12-10.md) records atomic multi-parameter adaptation with effective readback and verified rollback, compacted operation-registry snapshots with journal replay fallback, robust median/MAD stage costs, durable streaming operation records, a 10-cycle restart storm and a 43.15 s mixed soak. Raw data is in `R10_13_INTEGRATION_2026-12-10.json`. Shared native streaming, calibrated uncertainty, multi-generation registry snapshots and tens-of-minutes soak remain limitations.

> **R10.12 cost-normalized runtime campaign (2026-12-10):** [R10_12_COST_AWARE_2026-12-10.md](R10_12_COST_AWARE_2026-12-10.md) records a cost-normalized prefill/decode budget with stage-cost uncertainty, a durable journal-derived global-operation registry with lifecycle reconstruction, multi-parameter adaptation conflict arbitration, and child-process fault coverage for journal append/sync, manifest phases, lock release and recovery save. Raw data is in `R10_12_COST_AWARE_2026-12-10.json`. Shared native streaming, multi-hour soak and full automatic multi-parameter application remain limitations.

> **R10.11 coordinated runtime campaign (2026-12-10):** [R10_11_COORDINATED_2026-12-10.md](R10_11_COORDINATED_2026-12-10.md) records child-process-validated compaction crash windows, measured prefill/decode stage costs, best-effort deadline states, GEP-arbitrated recovery and streaming proposals, decode-aware streaming deferral, a 23.41 s soak and repeated decode-interference evidence. Raw data is in `R10_11_COORDINATED_2026-12-10.json`. Shared native streaming, fully cost-normalized scheduling, complete persistence fault coverage and multi-hour soak remain limitations.

> **R10.10 unified runtime campaign (2026-12-10):** [R10_10_UNIFIED_2026-12-10.md](R10_10_UNIFIED_2026-12-10.md) records multi-generation checksummed snapshots with durable manifests and previous-generation fallback, child-process kills at snapshot transitions, durable output provenance and bounded exposure/acknowledgement, explicit rejection of unsupported resume, weighted prefill plus decode scheduling with stage-separated accounting, seeded randomized fault injection, a 22.78 s 256-request soak and measured streaming/decode interference. Raw data is in `R10_10_UNIFIED_2026-12-10.json`. Multi-writer append, exact checkpoint/resume, compaction-rename crash injection, shared-runtime streaming and multi-hour soak remain limitations.

> **R10.9 recovery and fairness campaign (2026-12-10):** [R10_9_RECOVERY_2026-12-10.md](R10_9_RECOVERY_2026-12-10.md) records cross-process single-writer journal locking, snapshot-safe compaction, authorized idempotent restart-from-beginning recovery (duplicate and exposed-output refusal), token-level weighted decode service, evidence-gated workload compatibility, child-process kill fault injection at persistence boundaries, a 256-request soak and supervised execution of the supported legacy-CPU streaming overlap path. Raw data is in `R10_9_RECOVERY_2026-12-10.json`. Multi-writer append, exact continuation, automatic family transfer, all crash windows, shared-runtime streaming overlap and multi-hour soaks remain limitations.

> **R10.8 persistent supervisor campaign (2026-12-10):** [R10_8_SUPERVISOR_2026-12-10.md](R10_8_SUPERVISOR_2026-12-10.md) records a foreground persistent supervisor with lifecycle, durable checksummed event journal, conservative restart recovery (unknown-outcome never replayed), GEP-arbitrated workload admission, weighted admission order, bounded event/soak behavior and operational CLI. Raw data is in `R10_8_SUPERVISOR_2026-12-10.json`. Multi-writer durability, compatible-family transfer, token-level weighted fairness, per-token GEP and multi-hour soak remain limitations.

> **R10.7 global optimization orchestration campaign (2026-12-10):** [R10_7_GEP_RECOVERY_2026-12-10.md](R10_7_GEP_RECOVERY_2026-12-10.md) records first-class optimization proposals arbitrated by the GEP at experiment/promotion boundaries, priority-aware events and replans, workload-scoped promotions, chronological prediction validation, and policy-controlled automatic recovery verified through the controller (real contention-induced regression → rollback → observed config → cooldown). Raw data is in `R10_7_BENCHMARKS_2026-12-10.json`. Per-iteration GEP arbitration, background recovery, compatible-family reuse and formal fairness guarantees remain limitations.

> **R10.6 multi-dimensional optimization campaign (2026-12-09):** [R10_6_OPTIMIZATION_2026-12-09.md](R10_6_OPTIMIZATION_2026-12-09.md) records typed parameter descriptors, bounded single/pairwise candidate generation, a real prefill×active interaction experiment (+10.6% super-additive effect), conservative prediction-bias correction, Pareto/hard-constraint decisions, versioned promotion and a verified config-changing rollback, regression signals, cooldowns, a 128-request mixed soak and priority fairness. Raw data is in `R10_6_BENCHMARKS_2026-12-09.json`. Full multi-step search, automatic regression rollback, per-event GEP arbitration and shared-context overlap remain limitations.

> **R10.5 predictive optimization campaign (2026-12-09):** [R10_5_OPTIMIZATION_2026-12-09.md](R10_5_OPTIMIZATION_2026-12-09.md) records continuous workload identity, prediction-versus-observation comparison, a real quality-gated promotion (prefill 16->128, +17% throughput, exact outputs), a faster candidate rejected for output regression, bounded event/replan records, a 64-request repeated soak and process-level R9-C coexistence. Raw data is in `R10_5_BENCHMARKS_2026-12-09.json`. Online learning, GEP per-event re-arbitration, rollback and shared-context overlap remain limitations.

> **R10.4 continuous execution campaign (2026-12-09):** [R10_CONTINUOUS_2026-12-09.md](R10_CONTINUOUS_2026-12-09.md) records genuine iteration-level continuous batching with arrivals during decode, per-request sampling/stop isolation, native sequence KV removal, GEP/controller gating, reservation accounting, bounded adaptive prefill sizing and a 24-request bounded soak. Raw benchmark data is in `R10_CONTINUOUS_BENCHMARKS_2026-12-09.json`. Arbitrary native interruption, GPU continuous validation, physical reclamation and prediction feedback remain blocked or planned.

> **Latest audit (2026-11-25):** [AUDIT_2026-11-25.md](AUDIT_2026-11-25.md) is the current evidence-driven assessment of capacity, throughput, overflow behavior, forgeCORE/native capability gaps, and the prioritized engineering roadmap. Where older documents disagree with it, prefer the audit's measured findings and verified commit pins.

> **Execution-core milestone (2026-11-25):** [INFERENCE_CORE_OPTIMIZATION_2026-11-25.md](INFERENCE_CORE_OPTIMIZATION_2026-11-25.md) records the implemented DeepSeek2 support, KV dtype/batch/flash forwarding, CLI threading fix, combined static-offload plus dynamic-staging mode, benchmark session reuse, and per-run storage/fault instrumentation, with before/after measurements.

> **MoE routing milestone (2026-11-25):** [MOE_EXPERT_RESIDENCY_2026-11-25.md](MOE_EXPERT_RESIDENCY_2026-11-25.md) documents verified read-only CPU expert-routing observation, measured DeepSeek2 expert locality, per-layer expert accounting, cache/prefetch simulations, the exact expert-granularity blocker, and the native capability proposal.

> **Dense overflow milestone (2026-11-25):** [DENSE_OVERFLOW_2026-11-25.md](DENSE_OVERFLOW_2026-11-25.md) measures the 32B dense storage-bound baseline, adds per-token storage/fault and PSS/mapping instrumentation, introduces the `--residency auto` bounded staging policy, and reports +24.8% decode / 13-32% fewer reads along with the negative experiments.

> **GPU and heterogeneous runtime (2026-12-01):** [GPU_HETEROGENEOUS_RUNTIME_2026-12-01.md](GPU_HETEROGENEOUS_RUNTIME_2026-12-01.md) restores real Vulkan and CUDA execution in user space, validates RTX 3050 inference (142 tok/s on Qwen2.5-1.5B full offload), Intel UHD execution (functional, slower than CPU), genuine Intel+NVIDIA layer split with native per-layer readback, GPU KV prefix reuse (TTFT 27.5 ms → 6.8 ms), and documents that heterogeneity is slower than NVIDIA-only on this machine. Dependencies were extracted user-space because privileged installation was unavailable.

> **Hardware orchestration campaign (2026-12-01):** [HARDWARE_ORCHESTRATION_2026-12-01.md](HARDWARE_ORCHESTRATION_2026-12-01.md) audits the CachyOS hardware (Intel iGPU + RTX 3050 + USB2 HDDs), adds OS-level GPU/storage inventory and sampled telemetry, tier-aware residency planning, multi-GPU option forwarding and planning, expert-residency policy, opt-in KV prefix reuse (TTFT 210 ms → 29.5 ms on a repeated CPU prompt), and measured-cost adaptive speculative K. GPU execution remains blocked by the missing CUDA runtime; multi-GPU and cooperative overlap are not hardware-validated.

> **Night performance research (2026-11-27):** [NIGHT_PERFORMANCE_2026-11-27.md](NIGHT_PERFORMANCE_2026-11-27.md) executes the outstanding 32B plan, raises the best measured 32B generation throughput from 0.554 to **0.7215 tok/s** (7B draft, K20, no-repack/no-prefetch) and 0.711 tok/s with a cache-stable 1.5B draft, validates GPT-NeoX and DeepSeek2 inference, adds CPU/per-position/resource observability, and documents the measured storage/cache ceiling that keeps the 2 tok/s target out of reach.

> **Adaptive inference and resource management (2026-11-26):** [ADAPTIVE_2026-11-26.md](ADAPTIVE_2026-11-26.md) integrates feature-level compatibility, conservative resource admission, bounded multi-objective calibration, environment-aware performance invalidation, and confirmed `adaptive-plan` / `adaptive-apply` execution plans with native readback and applied/verified field states.

> **Model-agnostic profiling foundation (2026-11-26):** [PROFILING_2026-11-26.md](PROFILING_2026-11-26.md) adds structured model/hardware/workload profiles, exact performance-profile identity and persistence, and an advisory `ramforge recommend` path validated across Qwen2, Llama, GPT-NeoX, and DeepSeek2 metadata.

> **Overnight 32B campaign (2026-11-26):** [OVERNIGHT_32B_CAMPAIGN_2026-11-26.md](OVERNIGHT_32B_CAMPAIGN_2026-11-26.md) integrates speculative decoding into the inference service and benchmark path, combines it with `--residency auto`, and measures 16-token generation improving from 0.2145 to **0.554 tok/s (2.58x)** with identical token IDs and storage reads falling from 132.6 GB to 53.3 GB.

> **Speculative decoding milestone (2026-11-25):** [SPECULATIVE_DECODING_2026-11-25.md](SPECULATIVE_DECODING_2026-11-25.md) proves multi-token target verification, validates 1.5B/7B Qwen draft vocabulary compatibility, implements greedy speculative decoding with exact KV rollback, and reports 1.69-1.97x on 8 tokens and 2.94x on a controlled 16-token run, with byte-identical output.

> **R9 controlled streaming handoff (2026-12-07):** [R9_2026-12-07.md](R9_2026-12-07.md) records the access/movement taxonomy, bounded read/consume coordination with cancellation and injected failure, and the first genuine out-of-core runs: Qwen2.5-7B (4.68 GB) under a 2 GiB managed budget with baseline-equal output, plus 1.5B under 512 MiB. ForgeCore weights/KV remain static and no VRAM or dynamic-movement claim is made.

## Reading order

1. [PROJECT_STATE.md](PROJECT_STATE.md) — what exists, what is supported, and the current conclusion.
2. [ARCHITECTURE.md](ARCHITECTURE.md) — the actual source-tree architecture and its boundaries.
3. [CURRENT_INFERENCE_ENGINE.md](CURRENT_INFERENCE_ENGINE.md) — the current numerical and streaming implementation.
4. [PREDICTION.md](PREDICTION.md) — predictive staging, confidence, feedback, simulation, and limits.
5. [MEMORY_ACCOUNTING.md](MEMORY_ACCOUNTING.md) — ledger categories, provenance, reconciliation, policy profiles, and report semantics.
6. [GRAPH_SAFETY.md](GRAPH_SAFETY.md) — trace/manifest/profile guarantees and the intra-decode safety blocker.
7. [BENCHMARKS.md](BENCHMARKS.md) — reproducible residency benchmark commands, columns, baseline, and caveats.
8. [QWEN25_CORRECTNESS_INVESTIGATION.md](QWEN25_CORRECTNESS_INVESTIGATION.md) — the numerical-divergence evidence and its limits.
9. [REBUILD_PLAN.md](REBUILD_PLAN.md) — the proposed ForgeCore replacement plan.
10. [VALIDATION.md](VALIDATION.md) — commands, results, diagnostic entry points, and unavailable evidence.
11. [PHASE_2_ENGINEERING_REPORT.md](PHASE_2_ENGINEERING_REPORT.md) — the implemented pinned ForgeCore adapter and historical validation record.
12. [PHASE_4_ENGINEERING_REPORT.md](PHASE_4_ENGINEERING_REPORT.md) — static device discovery, explicit selection, adapter integration, and current validation status.
13. [REPOSITORY_TRANSFER.md](REPOSITORY_TRANSFER.md) — how to start a new repository/session without losing the useful infrastructure or historical evidence.

## Evidence labels

- **VERIFIED** — directly supported by current source or a command actually run against this checkout.
- **OBSERVED** — an investigation result recorded in the handoff or task history, but not reproducible from files currently present in the sandbox.
- **UNKNOWN** — not present in the repository or available recorded evidence; no value is inferred.
- **HYPOTHESIS** — a possible explanation that has not been established.
- **PROPOSED** — future architecture or work, not an implemented RAMforge component.

## Current conclusion

The legacy RAMforge numerical engine is **not considered numerically trustworthy for Qwen2.5-1.5B** based on the collected evidence. The infrastructure around it remains valuable. The explicit `--backend forgecore` path delegates numerical execution to the pinned llama.cpp/ggml implementation through forgeCORE; it is the current validated execution path, while the legacy path remains available for comparison. GPU execution and intra-decode page eviction remain unimplemented.

Phase 2 has a real RAMforge adapter in `crates/ramforge-runtime/src/forgecore.rs`; the current ForgeCore pin is `457c4f75193b004ed01c1cc0c8e620a4a7683196`. Phase 4 adds safe ForgeCore device discovery, explicit static selection, capability/accounting metadata, and `run --device`; CPU remains selectable while this RAMforge adapter deliberately rejects non-CPU model binding without fallback. The pinned native llama.cpp/ggml source remains `7fe450e19305b828c199d602c23a8337aaa1f03b`, with residency behavior supplied by the tracked patch rather than a native upgrade. The adapter owns the safe `Model → Context → Batch → decode → Logits` boundary; the legacy `InferenceEngine` and its numerical modules remain available as the default comparison path.

The current milestone adds a native execution-quiescence contract, model/context lifetime identities, a non-blocking release gate, an explicit resource-lifetime state machine, validated persisted execution profiles, and typed `Busy`/`Unsupported` release errors. Page release is still restricted to the post-operation safe boundary; intra-decode eviction remains unsupported because synchronized completion does not prove future reuse. See [MEMORY_ACCOUNTING.md](MEMORY_ACCOUNTING.md) and [GRAPH_SAFETY.md](GRAPH_SAFETY.md).

The real-model Qwen2.5 diagnostic is intentionally ignored and was not run during the current documentation handoff. Exact external llama.cpp statistics that are not present in the repository are marked **UNKNOWN** rather than reconstructed or fabricated.
