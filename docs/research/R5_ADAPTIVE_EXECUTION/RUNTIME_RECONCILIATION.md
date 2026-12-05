# Runtime Reconciliation

## Inputs

- compiled `ExecutableConfiguration`;
- real `BenchmarkReport` from `run_benchmark`;
- `RuntimePlan` effective fields;
- native status/readback.

## Statuses

Exact, Partial, DefaultSubstitution (reserved), RuntimeOverride, Rejected,
Unknown, Unverifiable.

## Observed reconciliation

CPU and CUDA warm runs:

```text
device_id      Exact
gpu_layers     Exact
context_tokens Exact
batch_tokens   Exact
ubatch_tokens  Exact
threads        Exact
sequence_max   Exact
threads_batch  Exact
kv_type_k      Unverifiable
kv_type_v      Unverifiable
load_mode      Unverifiable
no_repack      Unverifiable
offload_kqv    Unverifiable
op_offload     Unverifiable
```

Overall: `Partial`, because the pinned runtime does not expose KV dtype, load
mode, repack, offload or flash-attention effective values.

This is honest: the fields were forwarded but not verified. They are not filled
from the requested configuration.

## Overrides

If requested `device=auto` resolves to a concrete device, reconciliation reports
`RuntimeOverride`. If requested GPU layers differ from native effective layers,
the report shows both and marks override.

## Consequences

- Promotion still allows unverifiable fields, but the session and record include
  the requested values; later planners must not treat them as native-verified.
- If KV/flash options were not forwarded, a warning is recorded.
- A rejected reconciliation prevents evidence promotion.
