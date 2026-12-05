# Persistent Calibration Registry

## Storage

R3 extends the R2 `PerformanceProfileStore` (JSON, schema 4) with two
defaulted collections:

```json
{
  "schema_version": 4,
  "records": [],
  "hardware_profiles": [],
  "model_profiles": [],
  "calibration_runs": []
}
```

- `records` — R2 performance measurements, unchanged.
- `hardware_profiles` — up to 64 profiles for partial compatibility.
- `model_profiles` — up to 512 inspected model profiles.
- `calibration_runs` — up to 10,000 attempts, including skips and failures.

There is no second database. The registry is a query view over this store.

## Bounds and safety

- maximum file size: 64 MiB;
- maximum measurement records: 20,000;
- maximum model profiles: 512;
- maximum calibration runs: 10,000;
- atomic save via unique temp file, `sync_all`, rename;
- corrupt store can be quarantined by `load_recovering`;
- `prune(max_age_ms, now, max_records)` drops stale/surplus records;
- import merge deduplicates identical calibration runs;
- legacy store JSON without the new fields loads as empty collections.

## Model profile cache

`ModelProfile` stores architecture, quantization, tensor counts, layer/head/
expert metadata, support flags and the fingerprint. It is registered during
onboarding and refreshed on each encounter. It is not a measurement.

## Calibration run history

`CalibrationRunRecord`:

- schema version;
- model fingerprint;
- hardware fingerprint;
- runtime key;
- adapter id;
- level;
- status (`completed`, `failed`, `skipped`, `not-supported`,
  `not-applicable`, `insufficient-inputs`, `unsupported-runtime`);
- reason;
- timestamp;
- measurement key (when completed);
- notes.

A skipped run has no measurement key. A failed run has no measurement key and
does not alter existing records.

## Reuse rules

On `onboard`:

1. register/refresh hardware and model profile;
2. collect records for the same model fingerprint;
3. assess compatibility with the target identity, including partial hardware
   similarity;
4. exact fresh records above the measurement-quality threshold → `reuse-exact`;
5. compatible records above the confidence threshold → `reuse-compatible`;
6. otherwise select a bounded calibration if an adapter exists and the budget
   allows;
7. unsupported/ambiguous models → skip/abstain;
8. record the outcome as a calibration run.

The predictor uses only the same model fingerprint by default. Cross-model
evidence requires an explicit policy opt-in and remains low confidence.

## Selective invalidation

| Change | Effect |
|---|---|
| Model artifact changed | new fingerprint; old exact records are not reused |
| Quantization changed | distinct model fingerprint/profile; not reused |
| Context changed | other contexts retained; missing context may calibrate |
| Backend/device changed | exact identity fails; compatible evidence may apply |
| Runtime schema changed | exact identity fails; old evidence retained |
| Driver/software changed | hardware/execution fingerprint changes; partial profile may apply |
| Available RAM/VRAM changed | dynamic state refresh only; historical performance retained |
| Record age > freshness | stale; exact reuse refused, calibration preferred |

No change silently deletes historical measurements.

## Registry CLI

```sh
ramforge profiles --performance-profile profiles.json
ramforge profiles --performance-profile profiles.json --json
ramforge profiles --performance-profile profiles.json --export exported.json
ramforge profiles --performance-profile profiles.json --import other.json
ramforge profiles --performance-profile profiles.json --prune \
  --max-age-days 180 --max-records 20000
```

The summary reports records, stored models, hardware profiles, calibration runs,
stale records, per-model calibration outcomes and warnings.

## Real registry after validation

At the end of the validation campaign:

- 4 measurement records;
- 6 stored model profiles;
- 2 hardware profiles (CPU and CUDA execution environments);
- 15 calibration runs;
- 0 stale records.

Per model:

| Model | Records | Calibration runs | Outcomes |
|---|---:|---:|---|
| Qwen2.5-1.5B Q4_0 | 3 | 7 | all completed |
| Qwen2.5-7B Q4_K_M | 1 | 2 | completed |
| Whisper Large v3 Q4_K_M | 0 | 1 | unsupported-runtime |
| Idol Q8_0 | 0 | 1 | skipped (structural) |
| SmolLM2-135M Q4_K_M | 0 | 3 | 2 failed, 1 skipped |
| phonon-40m-en | 0 | 1 | skipped/unknown |

The failed SmolLM2 attempts remain in history as failures; they did not create
records or corrupt the Qwen records.
