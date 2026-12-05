# Objective-Aware Adaptive Planning

## Separation from execution

`intelligence::plan_execution` produces an advisory `IntelligencePlan`. It never
loads a model, allocates memory, or applies settings. The existing
`adaptive-plan` / `adaptive-apply` path remains responsible for confirmation,
native readback and verification.

A capacity-feasible candidate is not assumed to be performance-optimal. An
unevaluated optimization is not assumed to preserve quality.

## Objectives

| Objective | Score direction |
|---|---|
| `max-throughput` | predicted decode tokens/s |
| `min-ttft` | predicted TTFT (lower is better) |
| `min-generation-latency` | predicted end-to-end latency |
| `min-memory` | predicted peak RAM + VRAM (lower is better) |
| `max-feasible-model` | model bytes, subject to feasibility |
| `balanced` | normalised throughput, TTFT and memory |
| `quality-constrained` | throughput after the quality requirement passes |

## Constraints

- maximum predicted peak RAM;
- maximum predicted peak VRAM;
- maximum context;
- maximum TTFT;
- minimum decode throughput;
- required quality: none / exact / similar;
- allow or reject unknown quality;
- minimum confidence;
- strict confidence mode.

A candidate is rejected when a hard constraint fails. If a memory or TTFT
constraint is set but the metric cannot be predicted, the candidate is rejected:
an unverifiable constraint is not silently treated as satisfied.

## Decision process

1. Generate candidate identities (CPU, requested GPU placement, half placement).
2. Predict feasibility, peak RAM/VRAM, decode, TTFT and latency for each.
3. Reject infeasible or unsupported candidates.
4. Apply hard constraints.
5. Apply quality gates.
6. Evaluate confidence.
7. Score by objective.
8. Select the highest score, with confidence as tie-break.
9. Explain selection, rejections and trade-offs.
10. Recommend calibration when the winner is low-confidence or all candidates
    fail for lack of evidence.

## Quality integration

`PlanCandidateRequest.quality` carries a `QualityReport`.

- `ExactRequired`: only `exact-validated` passes.
- `SimilarAllowed`: `exact-validated` or `quality-validated` passes.
- `regression-detected` always fails.
- `not-evaluated` or `insufficient-evidence` fails unless
  `allow_unknown_quality` is true, in which case it remains eligible with an
  explicit trade-off note.

CLI:

```sh
ramforge intelligence-plan MODEL.gguf \
  --context 256 --threads 4 --device auto --gpu-layers 99 \
  --performance-profile profiles.json \
  --objective throughput --quality similar \
  --quality-report quality-map.json
```

The map is `{ "candidate-id": QualityReport }`. It can be populated from
`quality-compare --json`.

## Explanations

Every candidate exposes:

- predicted metrics with units, intervals and confidence;
- rejection reasons;
- trade-offs (low confidence, unknown quality, unknown constraint metric);
- quality status;
- score and objective.

The plan exposes selected candidate, alternatives, calibration advice and fixed
limitations.

## Example (measured store)

Merged CPU/CUDA/Vulkan store, CPU binary, context 256:

```text
cpu eligible=true score=33.71 tok/s confidence=medium
Selected: cpu
```

CUDA binary with `--device auto --gpu-layers 99`:

```text
cpu       eligible=true score=54.60 tok/s confidence=low   (cross-backend estimate)
requested eligible=true score=126.75 tok/s confidence=medium
Selected: requested
```

The CPU estimate in the CUDA plan was low-confidence because the available store
did not contain an exact CPU record for that hardware build; it was a
same-model/hardware transfer. The planner did not present it as measured.

With a quality regression attached to the CPU candidate:

```text
cpu eligible=false quality=regression-detected
rejected: quality gate detected a regression
Selected: none
Calibration recommended: no candidate satisfied the hard constraints
```

## Calibration recommendation

A recommendation is emitted when:

- the selected candidate's decisive prediction is below
  `min_confidence_bps`; or
- no candidate is eligible.

It names the metric(s) with missing/low-confidence evidence, the contexts that
should be measured, a bounded experiment count and the explicit note that
calibration must compare free output, not only teacher-forced tokens.

## Limitations

- `balanced` weights are fixed (0.5 throughput, 0.25 TTFT, 0.25 memory); they are
  not user-tunable yet.
- `max-feasible-model` uses model bytes and feasibility, not a full Pareto front.
- The planner ranks a supplied candidate set; it does not generate every possible
  thread/layer/KV combination.
- Uncertainty is represented by intervals and confidence labels, not a full
  probability distribution over plans.
