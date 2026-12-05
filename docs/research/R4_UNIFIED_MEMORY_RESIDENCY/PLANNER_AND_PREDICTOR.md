# Planner and Predictor Integration

## R2 predictor reuse

`memory plan` builds a `PerformanceIdentity` for each candidate and calls the R2
`Predictor` for:

- decode tokens/s;
- TTFT.

If both abstain, the candidate has no measured performance prediction. The
planner does not turn abstention into zero or into a confident number.

A prediction carries evidence count, confidence and basis. The planner includes
that in the selected candidate's confidence and explanation.

## Objectives

- `max-throughput`
- `min-ttft`
- `min-memory`
- `max-context`
- `balanced`
- `user-constrained`

Scoring:

- throughput: predicted decode;
- TTFT: negative predicted TTFT;
- memory: negative estimated host+VRAM;
- context: context size;
- balanced: predicted throughput minus memory penalty when evidence exists,
  otherwise memory feasibility;
- constrained: throughput when available, otherwise memory.

## Constraints

- max RAM;
- max VRAM;
- max context;
- minimum headroom metadata (planner reserves the field; current feasibility
  uses explicit max budgets and estimate confidence);
- objective.

Rejected candidates retain explicit reasons. If no candidate is feasible, the
plan has no selection and recommends reducing context/layers or calibrating.

## Explainability

Every plan exposes:

- selected candidate;
- alternatives;
- estimated host/VRAM;
- predicted decode/TTFT or absence;
- rejection reasons;
- unsupported operations;
- confidence;
- calibration recommendation;
- limitations.

## No evidence, no speed claim

When there is no compatible performance evidence:

```text
selected ... for max-throughput
no compatible measured performance evidence; selection is feasibility/memory
based, not a measured speed claim
calibration recommendation: performance evidence is missing; calibrate the
selected placement
```

This is a deliberate abstention from an unvalidated performance claim.

## Real planner results

- CUDA full, R2 store, objective throughput: `gpu-29l` selected with predicted
  126.75 tokens/s, confidence 7,800 bps.
- CUDA full with `--max-vram 1G`: `gpu-29l` rejected (1.403 GB estimate), CPU
  selected with predicted 33.71 tokens/s.
- CPU-only store with no performance records: CPU selected by memory
  feasibility and calibration recommended.
- CUDA hybrid 14 layers remains a candidate but is not assumed faster; the
  planner picks by measured predictions/objective.

## Residual limitations

- Performance evidence is from a single machine/model family.
- The predictor does not model allocator failure directly.
- Candidate generation is bounded and not a global optimum.
- Hybrid layer placement is discrete, not continuous.
- The plan is not applied automatically.
