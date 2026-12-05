# Closed-Loop Learning

## Evidence promotion

A session may produce a `PerformanceRecord` only when:

- configuration validates;
- benchmark report validates;
- reconciliation is not Rejected;
- at least one measured run and generated token exist;
- warmup > 0 (warm comparability);
- required quality status passes, if quality is required.

The record uses `PerformanceRecord::from_benchmark` and is inserted into the
existing performance store. Quality evidence is attached when a check ran.

Promotion failure leaves the session and observation persisted for diagnostics;
it does not create positive performance evidence.

## Distinctions

- raw execution observation;
- valid performance measurement;
- quality-validated measurement;
- reusable performance evidence.

Only the last enters the predictor’s positive evidence.

## Observed outcomes

- CPU warm quality-pass: Promoted; record count increased.
- CUDA warm: Promoted.
- CPU fallback from CUDA plan: fallback session Promoted after CPU prediction
  recomputation.
- Quality expected `Berlin` while model answered Paris: quality Failed;
  promotion Rejected; record count unchanged.
- Cold/no-warmup: promotion Rejected; record count unchanged.
- Missing confirmation: session Rejected; no execution; no record.

## Determinism

The predictor remains the deterministic R2 weighted empirical model. R5 adds
evidence admission, not an opaque self-modifying model.

## Failure preservation

Failed reports remain in execution sessions. They do not erase or weaken
previous records. Evidence identity remains model/hardware/runtime/workload
scoped.
