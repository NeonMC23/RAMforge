# R5 Lifecycle and Persistence Audit

## Lifecycle path

```
plan → preflight → authorize → apply → load → execute
     → reconcile → compare → quality → promote/reject
```

R6.1 keeps the R5 lifecycle and adds stricter KV checks at three points.

### Plan

After a candidate `ExecutableConfiguration` is resolved, the gate checks:

- exact model/hardware;
- backend and device;
- candidate K/V formats;
- context, sequences and split/unified mode;
- batch and micro-batch;
- flash attention;
- output budget.

A reduced-precision candidate without complete passing evidence is skipped
with an explanation. F16/F32 remain reference-class.

### Apply

Before authorization, the same gate is re-checked for the selected plan and
for bounded fallback candidates. A plan compiled under R6 with Q8_0 and only
version-1 evidence is refused.

Apply authorization still requires explicit `--confirm`. R5 output-budget,
preflight, reconciliation and warmup rules are unchanged.

### Promotion

`promotion_decision` is computed first. If the KV gate fails, the decision is
forced to `Rejected` with a reason. No performance record is written for a
blocked KV configuration.

A passing reduced-precision plan still promotes only when the normal R5
measurement conditions hold. R6.1 does not allow KV evidence to bypass
reconciliation, warmup or authorization.

## Automatic allocation evidence

After a real apply run, R6.1 records:

- estimated KV;
- native context bytes;
- host/device placement and buffer breakdown;
- relative error;
- formats, context, sequences, mode, batch, flash and offload.

If the estimate differs by more than 5%, a session note is added. The note does
not fail execution; it records unexplained error for investigation.

## Persistence migration

Store schema remains 4. `PerformanceProfileStore.kv` is `#[serde(default)]`.

New fields are serde-defaulted:

- allocation: device id, sequence mode, batch/ubatch, offload, flash,
  host/device bytes, buffer list;
- quality: evidence version, device id, K/V sides, sequence mode, batch/ubatch,
  flash, max tokens, allow-similar, prompt texts, expected values, comparison
  list;
- reuse: sequence mode, KV formats, flash, batch/ubatch, prompt text/digest,
  with/without TTFT and prefill rates, runs.

Legacy R6 records deserialize and validate. They are deliberately not accepted
as admission evidence because their scope is incomplete. A migration test
constructs representative R6 allocation and quality JSON and verifies:

1. deserialization succeeds;
2. `scope_complete()` is false;
3. the registry validates;
4. the gate rejects the legacy evidence.

## Failure isolation

- A regression measurement is recorded, then the command exits non-zero.
- A failed or refused apply does not write a performance record.
- Reuse observations require positive context and `reused <= prompt`.
- Out-of-range host/device placement sums are rejected.
- Registry collections remain bounded.

## Remaining lifecycle limits

- No persistent cross-session prefix cache.
- No dynamic KV relocation.
- No production multi-sequence scheduler.
- GPU budget checks VRAM but not both host and VRAM together.
- `kv quality` still reloads the model per prompt; correctness is isolated but
  the measurement is slower than necessary.
