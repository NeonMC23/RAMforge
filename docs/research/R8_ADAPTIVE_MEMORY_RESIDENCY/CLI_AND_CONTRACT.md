# R8 CLI and Public Contract

## `residency capabilities`

Prints the pinned capability matrix. Statuses distinguish supported,
conditional, unsupported and unknown. Dynamic weight/KV/expert movement is
unsupported.

## `residency plan`

```bash
ramforge residency plan MODEL --ram 8GiB --vram 2GiB \
  --gpu-layers 10 --context 512 --objective balanced \
  --performance-profile STORE.json --json
```

- Calculates a plan; it does not execute transitions.
- Uses the supplied host/VRAM budgets.
- Reports `feasible` and `infeasible_reasons`.
- Exits non-zero for an infeasible plan after emitting the report.
- Persists a bounded plan record when a profile path is supplied.
- Objectives are heuristics; they are documented as such.

## `residency moe`

- Metadata-derived advisory only.
- Reports expert count/used count, capacity slots and routing evidence.
- `executable=false` at the pin.
- Never claims expert transfer.

## `residency transfer`

```bash
ramforge residency transfer --bytes 64MiB --iterations 3 \
  --memory pinned --direction both --json
```

- Real pinned/pageable H2D/D2H transfer through forge-staging.
- Requires a CUDA driver/staging engine; otherwise returns a typed error.
- Waits explicitly and verifies byte equality.
- Exits non-zero on verification failure.
- Reports measured bytes, direction, iterations, duration and effective
  bandwidth.
- Not an inference-performance benchmark.

## Advisory vs executable

| Feature | Contract |
|---|---|
| Static layer planning | advisory plan; execution via existing static/staged path |
| KV placement | creation-time native behavior; not moved by R8 |
| Page release | advisory |
| Pinned/pageable staging | executable |
| H2D/D2H transfer | executable and verified |
| Dynamic weight/KV movement | unsupported/rejected |
| Expert movement | unsupported; advisory only |
| Prefix serialization | conditional; not a retention manager |
| Eviction | recommendation; actual reclaim not claimed |

## Persistence semantics

Residency history is historical evidence, not current allocation state. A
process restart does not restore resources from plans or transfer records.
