# Persistence and Migration

## Store extension

`PerformanceProfileStore` gains:

```json
"execution": {
  "schema_version": 1,
  "plans": [],
  "sessions": []
}
```

Bounded at 10,000 plans and 10,000 sessions.

## Plan

`CompiledExecutionPlan` stores model path/fingerprint, hardware fingerprint,
selected config, alternatives, memory estimate, predictions, quality status,
preflight (when applied), explanations, unsupported operations, timestamps and
limitations.

## Session

`ExecutionSession` stores:

- plan/config IDs;
- state and transition history;
- authorization;
- preflight;
- observation;
- reconciliation;
- prediction comparison;
- quality;
- promotion;
- fallback reason;
- error/notes;
- timestamps.

A failed application keeps its session and does not create a positive
performance record.

## Migration

- missing `execution` defaults empty;
- older stores (R2/R3/R3.1/R4) load without execution data;
- benchmark schema 22 → 23 adds optional `memory_observation` with
  `serde(default)`;
- no old record is converted into a validated R5 execution.

## Import/export/prune

`profiles --export/--import` includes execution plans and sessions; merge
replaces same-ID plans/sessions and keeps distinct evidence. `profiles --prune`
bounds execution sessions by count.

## Atomicity

The existing atomic save and bounded-file validation apply to the whole store.
There is no second evidence database.
