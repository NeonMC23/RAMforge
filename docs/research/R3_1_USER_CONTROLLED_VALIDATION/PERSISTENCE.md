# Persistence and Migration

## Store

`PerformanceProfileStore` remains the single JSON registry:

```json
{
  "schema_version": 4,
  "records": [],
  "hardware_profiles": [],
  "model_profiles": [],
  "calibration_runs": [],
  "validation": {
    "schema_version": 1,
    "scenarios": [],
    "suites": [],
    "quality_runs": []
  }
}
```

- Performance records and quality runs are distinct domains.
- Calibration attempts (including failures/skips) are distinct from successful
  records.
- Built-in scenarios/suites are code and are not duplicated into user storage.

## Bounds

- 64 MiB store, 20,000 measurement records;
- 512 stored model profiles, 10,000 calibration runs;
- 512 user scenarios, 128 suites, 10,000 quality runs.

A bad record is rejected rather than silently repaired.

## Migration

- missing `validation` field defaults to an empty registry;
- older quality runs missing newly added scope fields load with `serde(default)`;
- legacy R2/R3 JSON without validation fields was loaded successfully during
  validation;
- a changed model fingerprint (for example shard-aware identity) does not reuse
  old exact evidence; old records remain readable;
- old incomplete identities are not converted into verified identities.

## Import/export

`ramforge profiles --export/--import` includes scenarios, suites, quality runs,
models, calibration history and performance records.

Import:

- merges performance records by identity;
- registers hardware/model profiles;
- deduplicates identical calibration/quality runs;
- rejects conflicting scenario or suite definitions with the same id/version;
- never silently overwrites a different definition.

## Pruning

`profiles --prune` prunes measurement records by age/count and quality runs by
count. Scenario/suite definitions are not age-pruned automatically; explicit
removal is required.

## Corruption

`load_recovering` can quarantine a corrupt store and return an empty store plus a
warning. Normal `load` refuses corrupt/oversized data. Saves are atomic via temp
file + `sync_all` + rename.
