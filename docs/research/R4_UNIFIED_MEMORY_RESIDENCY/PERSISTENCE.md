# Persistence and Migration

## Store extension

`PerformanceProfileStore` gains:

```json
"memory": {
  "schema_version": 1,
  "snapshots": [],
  "plans": [],
  "calibrations": [],
  "moe_profiles": [],
  "transfers": []
}
```

Bounds:

- 10,000 snapshots
- 2,000 plans
- 5,000 memory calibration runs
- 1,000 MoE profiles
- 1,000 transfer measurements

Snapshots are keyed by stable `snapshot_id`; a repeated identical snapshot
replaces the record. Plans have a hash-derived ID that includes model, hardware,
objective and constraints. Calibration runs identify contexts and snapshot IDs.
Transfer measurements include device, bytes, iterations, raw timings, bandwidth,
verification and limitations.

## Separation

- Performance records remain performance evidence.
- Quality runs remain in `validation`.
- Calibration history remains in `calibration_runs`.
- Memory snapshots/plans are a distinct domain.
- A failed memory calibration does not create a snapshot.
- A failed transfer does not create a residency success.
- An estimate is never persisted as a measured snapshot.

## Migration

- Missing `memory` defaults to an empty registry.
- Older snapshots missing `phase` load with `serde(default)`.
- Earlier R3.1/R4 stores without the memory domain were loaded successfully.
- Old performance and validation data remains readable.
- No incomplete identity is upgraded to verified identity.

## Import/export/prune

`profiles --export` includes memory evidence. `profiles --import` merges memory
domains, deduplicating identical plans/calibrations/transfers and replacing
same-ID snapshots. `profiles --prune` bounds measurement records, quality runs
and memory snapshots; plans are bounded to 2,000.

## Corruption

The existing atomic save, size bound, validation and `load_recovering` behavior
applies to the whole store. A corrupt store is not silently treated as current.
