# R10 Architecture Consolidation Dossier

Status: planning dossier, updated with the 2026-12-07 implementation results
Repository: `NeonMC23/RAMforge`
Canonical roadmap: [`../../roadmap/DEVELOPMENT_ROADMAP.md`](../../roadmap/DEVELOPMENT_ROADMAP.md)
Scope: architecture, research, repository audit and roadmap preparation. The
later implementation campaign added R10.0 contracts and the R10.1 shadow
planner; execution authority and dynamic residency remain unimplemented.

## Executive summary

R10 is defined as **Adaptive Runtime & Intelligent Resource Orchestration**.
The target is a runtime that can continuously observe, coordinate, adapt and
improve execution under **controlled autonomy**, not a collection of independent
advanced features.

The agreed architecture is **hybrid**:

- specialized planners keep ownership of their domain knowledge and proposals;
- a central Global Execution Planner composes, validates, arbitrates and
  explains one global plan;
- an Execution Controller owns the lifecycle from authorization to
  reconciliation;
- an autonomy policy engine decides which actions may happen automatically,
  which require strict preflight, and which require explicit authorization;
- observations from real native execution feed prediction and controlled
  self-optimization.

R10 is explicitly **runtime only**. Model training, pruning, abliteration,
distillation, merging, transformation workflows and a model-engineering GUI are
out of scope. The roadmap may define integration boundaries but must not
implement them.

## Roadmap decomposition

The canonical roadmap now contains **92 R10 objectives**: 84 new child
objectives plus the retained R10-001…008 IDs.

| Status | Count |
|---|---:|
| planned | 58 |
| blocked | 13 |
| partially_implemented | 21 |

| Priority | Count |
|---|---:|
| P0 | 24 |
| P1 | 43 |
| P2 | 24 |
| P3 | 1 |

No R10 objective is marked validated or completed.

## What was verified- RAMforge is at `29b3d74`, clean, with R9 code and evidence present.
- forgeCORE is at `a58f8d7`, clean.
- Native source is at the required pin
  `7fe450e19305b828c199d602c23a8337aaa1f03b`; the 12 protected files and
  diff SHA-256 `d8708f96...` are unchanged.
- R9's legacy CPU out-of-core path was independently re-executed in this
  campaign on Qwen2.5-1.5B under a 512 MiB managed budget: out-of-core, 503.13
  MiB managed peak, 3.61 GiB logical/physical reads, exit 0.
- The 177B exploratory model was inspected read-only: 80,086,292,992 bytes,
  2 shards, 1,224 tensors, `qwen4exp`, 48 layers, 512 experts (10 routed),
  262,144 context, IQ2_S/IQ3_S/IQ4_NL tensors. It is not executable by the
  current RAMforge capability gate.

## Dossier map

| Document | Purpose |
|---|---|
| [CURRENT_STATE_AUDIT.md](CURRENT_STATE_AUDIT.md) | What R2–R9 actually implement, what is duplicated, and what the native boundary exposes |
| [RESEARCH_DOSSIER.md](RESEARCH_DOSSIER.md) | Primary external research, licensing, adoptability and non-adoptable claims |
| [TARGET_ARCHITECTURE.md](TARGET_ARCHITECTURE.md) | Hybrid layered architecture and design rationale |
| [GLOBAL_EXECUTION_PLANNER.md](GLOBAL_EXECUTION_PLANNER.md) | Planner phases, contracts, conflict resolution, arbitration, abstention and replanning |
| [SUBSYSTEM_CONTRACTS.md](SUBSYSTEM_CONTRACTS.md) | Responsibilities and interfaces of each specialized planner and the controller |
| [RESOURCE_MODEL.md](RESOURCE_MODEL.md) | Global resource identity, ownership, accounting, reservations and reconciliation |
| [CONTROLLED_AUTONOMY.md](CONTROLLED_AUTONOMY.md) | Complete action-policy matrix A/B/C/D and audit requirements |
| [EXECUTION_SCENARIOS.md](EXECUTION_SCENARIOS.md) | Three end-to-end scenarios with states, failures and acceptance tests |
| [DEPENDENCY_AND_SEQUENCE.md](DEPENDENCY_AND_SEQUENCE.md) | Objective dependency graph and recommended implementation phases |
| [VALIDATION_STRATEGY.md](VALIDATION_STRATEGY.md) | Ten acceptance gates with fixtures, procedures and evidence |
| [BLOCKERS_AND_OPEN_QUESTIONS.md](BLOCKERS_AND_OPEN_QUESTIONS.md) | Native blockers, hardware limits, open decisions and unblock conditions |

## Evidence labels used

- **Inspected** — verified in this campaign by reading the checkout.
- **Executed** — verified in this campaign by running a command.
- **Recorded** — present in a prior handoff/evidence file and re-read here, but
  not re-executed in this campaign.
- **Reported** — supplied by the user or history and not independently proven.
- **Proposed** — R10 architecture or roadmap decision, not implemented.

## Implementation update (2026-12-07)

The first implementation campaign landed:

- R9 evidence schema 2, scoped movement evidence and corrected consumer-failure
  handling.
- R10.0 canonical resource/capability/proposal/autonomy contracts.
- R10.1 shadow-only Global Execution Planner with seven adapters, bounded
  candidates, conflicts, aggregate feasibility, deterministic arbitration,
  abstention, CLI and persistence.

See [`../../handoff/R9_R10_2026-12-07.md`](../../handoff/R9_R10_2026-12-07.md)
and `results/`. This is implementation evidence for the contracts and shadow
planner; it is not evidence that R10 dynamic residency or execution control
exists.

## Core conclusions

1. RAMforge has substantial planning intelligence, but no single global
   decision authority. `UnifiedPlanner` is a sequential aggregator, not an
   arbitrator (`runtime_intel/unified.rs`).
2. Resource models are duplicated across R4, R8 and R9. R10 needs one global
   identity/ledger while preserving domain-specific views.
3. The native pin exposes more than R9 used: KV sequence removal/copy, a
   CPU-only abort callback with per-ubatch memory rollback, static multi-device
   split modes, and static MoE tensor overrides. It does **not** expose dynamic
   weight, KV-block, or expert migration.
4. Iteration-level continuous batching is feasible at the `llama_decode`
   boundary without native changes. Mid-graph preemption is not.
5. ForgeCore does not expose the native abort callback, and the callback is
   CPU-only at the pin. In-flight CUDA interruption is a native-code blocker,
   not a RAMforge bug.
6. Staging is boundary-based, whole-layer and CUDA-only: a pending layer can be
   prepared during compute, but commit requires graph invalidation and
   quiescence. Native reports `transfer_compute_overlap_supported = false`.
7. The 177B model is an important future MoE target, but it is blocked by
   RAMforge's architecture/quantization gate and by the absence of an expert
   movement API. It must not be used as a near-term acceptance test.
8. The first implementable campaign is **R10.0 foundations plus a shadow-mode
   R10.1 planner**: contracts, ledger, autonomy policy and explainable planning
   with no runtime behavior change.
