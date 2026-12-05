# Performance Identity and Measurement Integrity

## Why identity is layered

A single hash cannot answer "is this measurement still useful?" A record can be
useful with a different context length, or useless with a different model. R2
therefore keeps separate dimensions and compares them explicitly.

## Identity fields

`PerformanceIdentity` (`crates/ramforge-runtime/src/profiling.rs`) contains:

| Group | Fields |
|---|---|
| Model | `model_fingerprint`, `architecture`, `quantization` |
| Hardware | `hardware_fingerprint` (CPU, cores, RAM, OS, kernel, devices, backends, execution environment) |
| Runtime/backend | `backend`, `device_id`, `runtime_schema`, `context_key` |
| Workload | context, batch, ubatch, sequence max, threads, GPU layers, KV types, load mode, repack, residency, draft model/tokens, max tokens, RAM budget |
| Topology | `multi_device_ids` |

`context_key` from a resolved `RuntimePlan` encodes flash-attention, KQV offload,
op offload, context, batch, ubatch and sequence count. A change in any of these
cannot reuse exact evidence.

`key()` includes max tokens and RAM budget in addition to execution fields, so
two records that differ only in output budget do not collide.

`is_reusable()` now also requires the current runtime schema.

### Deliberately excluded from identity

- free RAM/VRAM at measurement time (condition, not identity);
- temperature, power, CPU/GPU utilisation;
- timestamps;
- capture path or hostname.

These are recorded as `MeasurementConditions`, not identity. A machine under
thermal throttling is the same machine with worse conditions.

## Provenance

Every record declares `MeasurementProvenance`:

- `measured` — produced by this runtime and this machine;
- `imported` — valid record from another store; down-weighted;
- `estimated` — analytical or inferred; never used as empirical evidence;
- `simulated` — synthetic; never used as empirical evidence.

`PerformanceRecord::validate` rejects a measured record that is interrupted, has
zero throughput, or claims implausibly high throughput (>100k tokens/s). A failed
benchmark therefore cannot enter the store as a valid zero.

## Conditions

`MeasurementConditions` records:

- warmup and measured run counts;
- prompt and generated tokens;
- peak RAM (PSS) and peak VRAM;
- CPU busy and GPU utilisation;
- storage bytes and throughput;
- temperature and power;
- memory pressure and interruption;
- measurement method (`benchmark`), aggregation (`median`), and the raw
  per-run generation/decode/TTFT observations.

`PerformanceRecord::measurement_quality_bps()` combines run count, raw
variability and memory pressure into a 0–10,000 score. The predictor uses it as
a weight, so a noisy run cannot dominate a clean one.

GPU telemetry is only attributed to records whose run actually offloaded. On a
CPU-only benchmark the desktop may still use the GPU; that is machine telemetry,
not this model's VRAM.

## Compatibility tiers

`assess_compatibility` returns:

| Tier | Meaning |
|---|---|
| `exact` | model, hardware, backend, device, workload, runtime schema all match |
| `same-configuration` | same model/hardware/backend/device/runtime; workload differs |
| `same-model-hardware` | same model and machine, different backend or device |
| `same-architecture-hardware` | same architecture/quantization and machine, different model file |
| `same-hardware` | same machine, different architecture |
| `incompatible` | no usable common basis |

Tiers set a confidence ceiling. One exact observation cannot claim high
confidence; one cross-architecture observation cannot claim more than 5,000 bps.

Similarity is a weighted score: model fingerprint 2,400, hardware 2,400,
architecture 600, quantization 400, backend 600, device 300, context key 400,
load/KV/residency/runtime 800, continuous context/batch/sequence/thread/layer
closeness 1,950, multi-device and speculative 300. It is a ranking signal, not a
probability.

## Partial hardware compatibility

The store retains up to 64 `HardwareProfile` snapshots. When fingerprints differ,
`assess_hardware_compatibility` compares:

- CPU model and physical-core ratio;
- total RAM ratio;
- GPU names/backends intersection and free-VRAM ratio;
- backend intersection;
- storage kind, OS, execution environment.

A score ≥8,000 can reuse evidence at the `same-model-hardware` tier; ≥6,000 at
`same-architecture-hardware`. It is never promoted to `exact`, and it must match
the backend. This lets a RAM upgrade or driver change reuse history without
pretending it is the same machine.

## Freshness and staleness

Default freshness is 30 days (`DEFAULT_MAX_AGE_MS`). Older records are retained
but marked stale, down-weighted, and capped at 4,000 bps confidence. A stale
record never becomes exact evidence merely because it is the only one.

## Persistence format

`PerformanceProfileStore` is pretty JSON:

```json
{
  "schema_version": 4,
  "records": [ ... ],
  "hardware_profiles": [ ... ]
}
```

- missing file → empty store;
- file larger than 64 MiB → rejected;
- more than 20,000 records → rejected;
- legacy schema 1–3 is read and migrated on save;
- atomic save via unique temp file, `sync_all`, rename;
- `load_recovering` moves a corrupt file to `.corrupt-<timestamp>` and returns an
  empty store plus a warning;
- `prune(max_age_ms, now, max_records)` removes stale/surplus records while
  retaining the newest per identity within the window.

Export/import is the JSON file itself; there is no hidden database. Profile age,
identity and provenance travel with the data.

## What is not yet captured

- GPU driver/firmware version is inside the execution-environment fingerprint but
  not exposed as a separately comparable field.
- PCIe generation/link width is not collected.
- CPU instruction-set flags are not a separate identity field; they are implied
  by the build and hardware fingerprint.
- Runtime build features beyond the execution environment and schema are not
  enumerated.
- Tokenizer identity is not part of the performance identity; it is part of the
  model fingerprint.

These are explicit limits, not silent omissions.
