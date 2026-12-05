# Application Lifecycle

## States

Draft, Compiled, PreflightPassed, PreflightFailed, AwaitingConfirmation,
Applying, Applied, LoadStarted, LoadSucceeded, ExecutionStarted,
ExecutionCompleted, ReconciliationRequired, Rejected, Unsupported, Failed,
Cancelled.

Each transition stores from/to, timestamp and reason.

## Distinctions

- **Planned**: `CompiledExecutionPlan` exists.
- **Approved**: `Authorization.approved = true` after explicit confirmation and
  policy evaluation.
- **Applied**: runtime accepted the supported settings (benchmark load/context
  succeeded).
- **Observed**: effective values and measurement exist.
- **Validated**: reconciliation and quality policy allow evidence promotion.

They are not collapsed into one success flag.

## Authorization

Policies:

- `InspectOnly` (never apply);
- `RequireConfirmation` (default);
- `Strict` (no warnings/unknowns);
- `BestEffort` (permissive, with fallback when explicitly allowed).

`--confirm` is mandatory. Without it the session transitions to Rejected and a
session record is persisted; no model is loaded.

## Observed lifecycle

CPU adaptive apply:

```text
draft -> compiled
compiled -> preflight-passed
preflight-passed -> awaiting-confirmation
awaiting-confirmation -> applying
applying -> load-started
load-started -> load-succeeded
load-succeeded -> applied
applied -> execution-started
execution-started -> execution-completed
```

The load transitions are derived from the successful `run_benchmark` call, not
from a per-phase native callback. This is documented as a coarse transition
model; it does not claim finer native observability.

## Failure behavior

- Missing confirmation → Rejected.
- Preflight failure → PreflightFailed then Rejected (unless fallback).
- Load failure → Failed; error stored; no evidence promotion.
- Quality regression → execution may complete, but promotion is Rejected.
- No warmup → execution completes, but promotion is Rejected as incomparable.
