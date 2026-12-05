# Persistence

## Where evidence lives

R6 reuses the R5 `PerformanceProfileStore`. No second store is introduced.

```json
{
  "schema_version": 4,
  "records": [],
  "hardware_profiles": [],
  "model_profiles": [],
  "calibration_runs": [],
  "validation": {},
  "memory": {},
  "execution": {},
  "kv": {
    "schema_version": 1,
    "architectures": [],
    "allocations": [],
    "quality": [],
    "reuse": []
  }
}
```

The store schema remains 4. The `kv` field is `#[serde(default)]`, so stores
written by R2–R5 load without migration and gain an empty KV registry. The
existing legacy-schema migration path is unchanged.

## Domains

### `architectures`

Keyed by model fingerprint. Re-recording the same model replaces the entry.
Used to retain the derived KV dimensions and assumptions without re-reading
the artifact.

### `allocations`

Each record contains:

- model and hardware fingerprints;
- backend;
- K/V formats;
- requested context and sequences;
- analytical estimate;
- native context bytes when observable;
- relative error in basis points;
- source and limitations;
- capture time.

`native_context_bytes = null` means the run did not observe context buffers; it
is never silently written as zero.

### `quality`

Each record contains the comparison scope, status, exact matches, prompt count,
token agreement, edit similarity, optional text similarity, timestamp and
limitations.

Quality evidence is scoped. A record for context 256 on CPU does not authorize
context 1024 or a CUDA plan.

### `reuse`

Prefix-reuse observations with prompt tokens, reused tokens, TTFT, context bytes
and limitations.

## Bounds

The registry enforces:

| Collection | Maximum |
|---|---:|
| architectures | 512 |
| allocations | 10,000 |
| quality | 10,000 |
| reuse | 5,000 |

When a bound is exceeded the oldest entries are dropped. The whole store remains
limited by `MAX_PROFILE_STORE_BYTES` (64 MiB) in the existing loader.

## Merge behavior

`KvRegistry::merge` is used by the onboarding/store merge path:

- architectures are upserted by model fingerprint;
- allocations, quality and reuse are appended if not already present;
- the merged registry is validated.

This preserves R5 merge semantics and avoids duplicate records across repeated
onboarding or inspection.

## Failure handling

- Invalid schema versions are rejected.
- Non-positive context or sequence counts are rejected.
- Empty format/backend identities are rejected.
- Oversized collections are rejected before writing.
- A corrupt store is quarantined by the existing R2 loader, not silently
  replaced.

R6 does not add destructive cleanup. All writes go through the existing
`PerformanceProfileStore::save` path.
