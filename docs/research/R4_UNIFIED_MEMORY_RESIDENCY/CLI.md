# CLI

## memory

```text
ramforge memory inspect MODEL [--context N] [--threads N] [--device ...]
  [--gpu-layers N] [--performance-profile PATH] [--json]
```

Loads the model and context, records model-loaded and steady-state snapshots,
and optionally persists them. This is an explicit model-load operation.

```text
ramforge memory estimate MODEL [--context N] [--threads N] [--gpu-layers N]
  [--sequences N] [--json]
```

Analytical only; no model load, no generation.

```text
ramforge memory plan MODEL [--context N] [--zig ...] [--device ...]
  [--gpu-layers N] [--objective throughput|ttft|memory|context|balanced|constrained]
  [--max-ram SIZE] [--max-vram SIZE] [--performance-profile PATH] [--json]
```

Builds an advisory placement plan. It does not load the model or apply the plan.
Persists the plan when a store is supplied.

```text
ramforge memory calibrate MODEL --mode quick|extended [--max-contexts N]
  --context N [--performance-profile PATH] [--json]
```

Measures model-loaded and steady-state snapshots for bounded contexts. Extended
doubles context up to the model maximum and `--max-contexts` (max 4).

```text
ramforge memory pressure [--json]
```

Classifies current host/device pressure without loading a model.

```text
ramforge memory transfer-bench [--device auto|cpu|NAME]
  [--bytes N] [--iterations N] [--performance-profile PATH] [--json]
```

Measures and verifies raw tensor H2D/D2H transfer through forgeCORE.

```text
ramforge memory capabilities [--json]
ramforge memory explain PLAN_ID --performance-profile PATH [--json]
```

## moe

```text
ramforge moe inspect MODEL [--performance-profile PATH] [--json]
ramforge moe profile MODEL --routing-report REPORT.json
  [--capacity N] [--performance-profile PATH] [--json]
```

`inspect` is structural and does not load the model. `profile` consumes a saved
R3 routing report, re-aggregates the working set and remains advisory.

## profiles

The existing `ramforge profiles` summary now includes memory snapshots, plans,
MoE profiles and transfer measurements. Export/import/prune include the memory
domain.

## Distinctions

- `estimate` is not `inspect`.
- `inspect` is not `calibrate`.
- `plan` is not `apply`.
- `capabilities` is not a claim that an operation is implemented.
- `moe profile` is not physical expert movement.
