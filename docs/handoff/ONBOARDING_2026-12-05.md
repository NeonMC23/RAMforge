# Adaptive hardware and model onboarding (R3)

> **R3.1:** `onboard` defaults to `--mode none` and does not execute a prompt or
> calibration. Use `--mode quality-only`, `--mode calibration-only` or
> `--mode full` explicitly. Use `ramforge test` for manual/automatic quality
> tests and `ramforge evidence` to inspect existing evidence without execution.

`ramforge onboard` is the operational entry point for a new model:

```sh
ramforge onboard MODEL.gguf --device cpu --context 256 --threads 4 \
  --level microbenchmark --performance-profile profiles.json
```

It validates the machine profile, inspects the exact GGUF artifact, classifies
task/modality, resolves a runtime identity, checks the persistent registry, and
either reuses fresh evidence or performs a bounded calibration through the
existing benchmark path. The result is persisted as an R2 `PerformanceRecord`
plus a calibration-run history entry and a cached model profile.

`ramforge profiles` summarizes, exports, imports and prunes the registry.

Important semantics:

- exact reuse requires the same model/hardware/backend/device/workload/runtime
  identity and fresh evidence;
- compatible reuse requires confidence above the policy threshold and is
  labelled as compatible;
- unsupported/unknown models are skipped or abstained, not failed;
- failed calibration never deletes or overwrites existing records;
- prediction refuses cross-model evidence by default;
- no plan is applied automatically and the native pin is unchanged.

See `docs/research/R3_ADAPTIVE_ONBOARDING/` for the full design and measured
validation.
