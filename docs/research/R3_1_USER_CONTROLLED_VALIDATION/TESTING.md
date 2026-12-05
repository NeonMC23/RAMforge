# Testing

## Command

```sh
FORGE_LLAMA_DIR=/var/tmp/forge-native \
LD_LIBRARY_PATH=/var/tmp/forge-native/build/bin \
cargo test --workspace --no-fail-fast
```

Final R3.1 result: see `R3_1_FINAL_REPORT.md`; the workspace run completed with
**0 failures** and **51 pre-existing ignored tests**.

## New coverage

### Policy and modes

- default mode is `none`;
- default onboarding never calls calibration;
- quality-only never calibrates;
- calibration-only executes calibration;
- mode independence is unit-tested;
- default report has `quality_status = not-requested`.

### Scenarios

- built-ins are valid/versioned;
- size bands;
- manual scenario validation and stable IDs;
- built-ins cannot be stored as user scenarios;
- scenario conflict requires explicit replace;
- suite/scenario persistence;
- merge conflict is explicit;
- missing/unknown scenario errors.

### EOS and fallback

- immediate EOS classification;
- manual EOS is prompt-incompatible;
- fallback is bounded;
- both attempts are preserved;
- fallback success does not turn the original into a pass;
- token budget marks remaining scenarios not evaluated.

### Quality

- objective contains pass/fail;
- no expected answer is inconclusive;
- non-deterministic repeated runs are inconclusive;
- quality/performance separation;
- quality evidence scoped to scenario/suite/model/runtime.

### Calibration

- calibration failure preserves records;
- calibration-only works without quality;
- quality-only works without calibration;
- extended multi-context is exercised manually;
- new failure records do not create invalid measurements.

### Identity

- file modification changes fingerprint;
- multi-shard fingerprint includes all shards;
- shard change changes fingerprint;
- missing shard is incomplete;
- partial hardware compatibility is never exact;
- legacy stores load.

### CLI

- root help lists onboard/test/evidence/scenarios/profiles;
- onboard help states default `none` and all modes;
- test help lists prompt/scenario/suite/automatic flags;
- scenarios help lists management commands;
- run help lists `--evidence` and `--performance-profile`.

### Real

- default no execution;
- quality-only pass/fail;
- manual prompt and prompt file;
- automatic selection;
- unsupported abstention;
- SmolLM2 immediate EOS;
- calibration-only;
- full;
- extended contexts;
- sharded identity;
- run `--evidence`.
