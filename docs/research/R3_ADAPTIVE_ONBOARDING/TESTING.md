# Testing

## Command

```sh
export FORGE_LLAMA_DIR=/var/tmp/forge-native
export LD_LIBRARY_PATH="$FORGE_LLAMA_DIR/build/bin:${LD_LIBRARY_PATH:-}"
cargo test --workspace --no-fail-fast
```

Result after R3:

- **809 passed**
- **0 failed**
- **51 ignored** (pre-existing real-model / manual benchmarks)

R2 baseline was 784 passed, 0 failed, 51 ignored. No test was removed,
disabled, skipped or weakened.

## New coverage

### Model intelligence

`crates/ramforge-runtime/src/onboarding/model.rs`

- Qwen is text generation.
- Whisper is speech recognition + audio, not text.
- Idol is image generation + image/3D, not text.
- BERT with pooling metadata is embedding.
- Unknown architecture stays unknown.
- Fingerprint exists for a local artifact and states its non-cryptographic
  method.

### Hardware validation

`onboarding/hardware.rs`

- dynamic RAM/VRAM is always refresh-recommended;
- stale software identity flips `verified` false and warns;
- missing available RAM is reported, not invented.

### Adapter selection

`onboarding/adapter.rs`

- workload levels are bounded;
- text generation gets an executable adapter with bounded runs;
- unsupported runtime is a terminal skip, not a failure;
- unknown model abstains.

### Policy and budget

`onboarding/policy.rs`

- budget bounds;
- reuse/calibration/skip/abstain rules exercised through lifecycle tests.

### Lifecycle

`crates/ramforge-runtime/tests/onboarding_lifecycle.rs`

- first encounter calibrates and persists a record, model profile and run;
- repeated encounter reuses exact evidence and does not call the executor;
- different model does not reuse exact evidence;
- calibration failure preserves existing records;
- unsupported model skips without a record;
- structural budget never executes.

The executor is a deterministic mock; the synthetic model has a real temporary
file so fingerprinting is exercised. These tests do not claim inference
measurements.

### Registry and compatibility

- empty registry is explicit and warns;
- registration and calibration history are bounded;
- legacy store without R3 fields loads;
- similar hardware profile is partial, never exact;
- cross-model performance evidence is disabled by default.

### Persistence

- round-trip JSON;
- legacy schema load;
- import/export/prune exercised in CLI validation;
- interrupted measured records rejected;
- calibration run schema validation.

## Regression protection

- Existing R2 tests remain green.
- R2 store files from the previous campaign load and forecast successfully.
- The benchmark schema remains versioned; the only field addition is
  `output_text` with a schema bump to 22.
- No workspace-wide formatting was applied; only new files were formatted.

## Exact real-model validation commands

```sh
# first encounter
ramforge onboard qwen2.5-1.5b-instruct-q4_0.gguf \
  --device cpu --context 256 --threads 4 --level microbenchmark \
  --performance-profile /tmp/opencode/r3/store.json

# reuse
ramforge onboard qwen2.5-1.5b-instruct-q4_0.gguf \
  --device cpu --context 256 --threads 4 --level microbenchmark \
  --performance-profile /tmp/opencode/r3/store.json

# different model
ramforge onboard qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf \
  --device cpu --context 256 --threads 4 --level smoke \
  --performance-profile /tmp/opencode/r3/store.json

# unsupported non-LLM
ramforge onboard whisper-large-v3-Q4_K_M.gguf \
  --device cpu --context 256 --threads 4 --level smoke \
  --performance-profile /tmp/opencode/r3/store.json

# registry
ramforge profiles --performance-profile /tmp/opencode/r3/store.json
```
