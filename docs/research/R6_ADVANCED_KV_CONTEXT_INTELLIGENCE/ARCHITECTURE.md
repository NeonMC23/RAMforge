# R6 Architecture

## Position in the stack

```
RAMforge CLI
  kv inspect / estimate / allocation / quality / budget / reuse / history
  execution plan / apply
        │
        ▼
ramforge-runtime::kv_intel
  architecture  format capabilities  registry
        │
        ▼
ramforge-runtime::execution_intel (R5)
  ExecutableConfiguration → plan → preflight → authorize → apply
  → reconcile → compare → promote
        │
        ▼
ramforge-runtime::memory_intel (R4) / validation (R3.1) / intelligence (R2)
        │
        ▼
forgeCORE
        │
        ▼
pinned llama.cpp / ggml
```

R6 adds no new execution path. `kv_intel` feeds evidence into the existing R5
plan and apply lifecycle.

## Modules

### `kv_intel::architecture`

- `AttentionKind`: `mha`, `gqa`, `mqa`, `mla_like`, `unknown`.
- `KvArchitecture`: model fingerprint, architecture, layers, query/KV heads,
  K/V head dimensions, context maximum, sliding window, MLA flag, assumptions
  and unknowns.
- `KvEstimate`: K bytes, V bytes, total bytes, requested context, sequence
  count, native allocated context, per-sequence allocated context, confidence
  and limitations.
- `allocated_context_tokens`: models native 256-token padding and sequence
  partitioning.
- `max_context_for_budget`: binary search for the largest requested context
  whose padded allocation fits a byte budget.

### `kv_intel::formats`

A declaration matrix for the eight supported KV dtypes. Each entry records:

- native type name;
- quantized flag;
- block width and block bytes (32 elements; 18/20/22/24/34 bytes);
- K and V support classification;
- flash-attention requirement;
- independent K/V support;
- notes and restrictions.

`format_supported` applies model-level restrictions that the matrix cannot:
head-dimension divisibility, quantized V requiring flash attention, and MLA
requiring matching K/V dtypes. The matrix is a capability declaration, not
proof of backend kernel support. Backend support is measured by allocation and
quality experiments.

### `kv_intel::registry`

Persistent evidence:

- architectures, keyed by model fingerprint;
- allocations, with estimated and native bytes plus relative error;
- quality comparisons, with model, hardware, backend, context, sequences,
  prompt, status and similarity metrics;
- prefix-reuse observations.

The registry is embedded in `PerformanceProfileStore` as a new `kv` domain and
validated with bounded collection sizes.

## Integration with R5

### Plan compilation

`execution plan` accepts `--kv-types` and `--sequences`. Each format produces
an `ExecutableConfiguration` through `RuntimePlan::resolve_with_context`.
Quantized candidates are skipped unless the registry contains passing quality
evidence for:

- the same model fingerprint;
- the same hardware fingerprint;
- the same requested context;
- the same backend class (`cpu` for 0 GPU layers, non-CPU for offload);
- the same candidate format.

Unquantized formats are treated as reference-class and do not require a
quantized-KV gate.

The memory estimate for each candidate is rebuilt with the R6
padding/sequence-aware KV total before the R5 planner scores it.

### Apply and promotion

Before authorization, `execution apply` re-checks the gate for the selected
configuration and for bounded fallback alternatives. A quantized plan without
matching passing evidence is refused.

After execution, the KV allocation is recorded automatically (estimated vs
native). Promotion is rejected if the gate fails even when the R5 measurement,
preflight and reconciliation checks pass. R5 promotion semantics are otherwise
unchanged: explicit `--confirm`, matching output budget, warmup greater than
zero, and bounded fallback.

## Measured vs estimated vs planned

| Kind | Example | Meaning |
|---|---|---|
| Measured | `native_context_bytes`, `token_agreement_bps`, TTFT | Read from a completed native run |
| Estimated | `KvEstimate`, `KvAllocationObservation::estimated_bytes` | Analytical, labelled with assumptions |
| Planned | `ExecutableConfiguration`, `CompiledExecutionPlan` | Requested and resolved before execution |
| Observed | `ExecutionSession::observation`, reconciliation | Readback after a run |

R6 never promotes an estimate to a measurement. A native buffer observation is
not a peak, and a short greedy-output comparison is not a semantic quality
proof.

## Data flow for a gated format

1. `kv quality` runs reference and candidate formats on the same prompt and
   records a `KvQualityComparison`.
2. `execution plan --kv-types ...` loads the store, rejects formats without
   passing evidence, and compiles the remaining candidates.
3. `execution apply` re-checks evidence and records the measured allocation.
4. Promotion is rejected if evidence is absent or regressed.
