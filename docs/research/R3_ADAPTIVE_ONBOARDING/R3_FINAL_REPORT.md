# R3 Final Report — Adaptive Hardware and Model Onboarding

## A. Executive summary

R3 delivers an operational onboarding lifecycle:

**hardware validation → exact model inspection → task/modality classification →
runtime identity → registry lookup → reuse-or-calibrate decision → bounded
model-specific execution → persistence → prediction → reuse.**

It is exposed as:

- `ramforge onboard MODEL.gguf ...`
- `ramforge profiles --performance-profile ...`

Demonstrated on real local models:

- first encounter calibrates Qwen2.5-1.5B on CPU in 3.19 s;
- repeated encounter reuses exact evidence in 0.149 s without loading the model;
- Qwen2.5-7B is calibrated separately and then reused in 0.196 s;
- Whisper is classified as speech recognition but skipped as
  `unsupported-runtime` without execution;
- Idol is classified as image/3D generation and skipped structurally;
- phonon remains unknown and abstains;
- SmolLM2 calibration fails safely (zero tokens before EOS), creates no record,
  and preserves existing evidence;
- CUDA onboarding produces a separate hardware/runtime profile and reuses it in
  0.376 s.

The system does not claim universal performance knowledge. It claims an
explainable, persistent, confidence-aware lifecycle with explicit unsupported
and failure states.

## B. Repository state

Initial state:

| Repository | HEAD | Branch | Status |
|---|---|---|---|
| Root `forge` | `1ff9cdac069e4f77f102cda996f8867256e66dc5` | `main` | RAMforge path modifications intentionally uncommitted |
| RAMforge | `4991c9703e1d5e67de8d116db99d2e5c071082f6` | `main` | clean |
| forgeCORE | `a58f8d73481cde3aff0ea6e000ee1df695db17f5` | `main` | clean |
| Native llama.cpp | `7fe450e19305b828c199d602c23a8337aaa1f03b` | protected | 12 pre-existing modified files, unchanged |

R3 commits (RAMforge only):

- `fc386cd` — onboarding implementation, tests, CLI and handoff;
- this R3 research dossier — committed separately;
- final pushed HEAD recorded in the delivery response.

No root/forgeCORE commit, force-push, history rewrite, branch deletion, remote
change, reset or destructive cleanup occurred. The native pin and its 12
protected modifications were not touched.

## C. Architecture

New module: `crates/ramforge-runtime/src/onboarding/`

| File | Responsibility |
|---|---|
| `hardware.rs` | static/software/dynamic/measured fact validation and freshness |
| `model.rs` | artifact identity, structure, task/modality classification |
| `adapter.rs` | calibration levels, adapters, bounded workloads, skip states |
| `policy.rs` | reuse/calibrate/skip/abstain decision and budget |
| `lifecycle.rs` | orchestration, executor trait, persistence, report |
| `registry.rs` | summary, compatibility explanation, merge/import view |

Extended:

- `profiling.rs` — `model_profiles`, `calibration_runs`, bounds, validation;
- `support.rs` — serializable execution support;
- `intelligence/identity.rs` — `assess_compatibility_with_hardware`;
- `intelligence/predict.rs` — cross-model evidence disabled by default;
- `crates/ramforge-cli/src/main.rs` — `onboard` and `profiles`;
- `docs/handoff/ONBOARDING_2026-12-05.md`.

Data flow:

```text
MachineProfile → HardwareState
GgufModel → ModelIntelligence
requested execution → PerformanceIdentity
store → registry view → policy → adapter/workload
     → CLI CalibrationExecutor (RuntimePlan + run_benchmark)
     → PerformanceRecord + CalibrationRunRecord
     → Predictor → onboarding report
```

No direct llama.cpp/forge-sys FFI was added to RAMforge.

## D. Implemented capabilities

### Complete

- Hardware validation categories and freshness.
- Exact model fingerprint (bounded, documented method).
- Structural model intelligence.
- Task/modality classification with unknown preservation.
- Text-generation adapter and levels 0–3.
- Explicit speech/image/embedding adapter descriptors and skip states.
- Reuse-exact and reuse-compatible decisions.
- Bounded calibration policy and budget.
- Persistent model profiles and calibration history.
- Registry summary/import/export/prune.
- CLI onboarding and registry inspection.
- Real CPU/CUDA lifecycle validation.
- Failure and unsupported handling.

### Partial

- Non-text adapters (descriptors only).
- Extended calibration (more tokens, not more contexts).
- Shard count (reported as 1).
- Onboarding quality (smoke output check, not a full gate).
- Incremental dynamic hardware refresh (fresh collection per command).

### Experimental

- Partial hardware-profile transfer (unit-tested, no second machine).
- Compatible reuse threshold (6,000 bps; validated on context change, not across
  hosts).

### Unsupported

- Executing Whisper/Idol in the current runtime.
- Semantic quality from lexical similarity.
- Cryptographic artifact verification.
- Automatic unconfirmed plan application.

## E. Real validation

Environment: i5-11400H (6C/12T), 15 GiB RAM, RTX 3050 Laptop 4 GiB, driver
620.85.02, Linux 7.3.7-2-cachyos, Rust 1.100.1, native pin unchanged.

| Model | Backend | Level | Result | Time | Key measurement |
|---|---|---|---|---:|---|
| Qwen2.5-1.5B Q4_0 | CPU | microbenchmark | calibrated | 3.19 s | 36.19 tok/s decode, 93.34 ms TTFT, 1.81 GB RAM |
| Qwen2.5-1.5B Q4_0 | CPU | reuse | reused-exact | 0.149 s | no model load |
| Qwen2.5-1.5B Q4_0 | CPU, ctx512 | microbenchmark | calibrated | 3.13 s | 36.78 tok/s, 93.88 ms TTFT |
| Qwen2.5-1.5B Q4_0 | CPU, ctx512 | reuse | reused-exact | 0.147 s | no model load |
| Qwen2.5-7B Q4_K_M | CPU | smoke | calibrated | 5.98 s | 8.31 tok/s, 502.4 ms TTFT, 6.52 GB RAM |
| Qwen2.5-7B Q4_K_M | CPU | reuse | reused-exact | 0.196 s | no model load |
| Qwen2.5-1.5B Q4_0 | CUDA 29L | microbenchmark | calibrated | 1.71 s | 126.45 tok/s, 12.35 ms TTFT, 1.55 GB VRAM |
| Qwen2.5-1.5B Q4_0 | CUDA 29L | reuse | reused-exact | 0.376 s | no model load |
| SmolLM2-135M Q4_K_M | CPU | microbenchmark | calibration-failed | 0.39 s | 0 tokens, EOS; no record |
| Whisper Large v3 Q4_K_M | CPU | smoke | unsupported-runtime | 0 ms execution | no record; STT adapter |
| Idol Q8_0 | CPU | structural | skipped | — | image/3D classification |
| phonon-40m-en | CPU | smoke | insufficient-inputs | — | unknown task/modality |

Registry after validation: 4 records, 6 stored models, 2 hardware profiles, 15
calibration runs, 0 stale records.

The SmolLM2 failure is real: the fixed smoke prompt caused EOS before any
generated token. A different prompt produced tokens in a manual benchmark. The
failure was handled correctly and did not contaminate the Qwen records.

## F. Test results

```sh
FORGE_LLAMA_DIR=/var/tmp/forge-native \
LD_LIBRARY_PATH=/var/tmp/forge-native/build/bin \
cargo test --workspace --no-fail-fast
```

Result: **809 passed, 0 failed, 51 ignored**.

R2 baseline: 784 passed, 0 failed, 51 ignored. No test removed or weakened.

New coverage includes:

- 17 onboarding unit tests (model, hardware, adapter, policy, registry);
- 6 lifecycle integration tests with a mock executor;
- partial hardware compatibility test;
- legacy store load test;
- cross-model evidence default-off test.

## G. Performance and overhead

Observed durations include hardware collection, inspection, plan resolution and
(for calibration) model load + benchmark:

| Operation | Time |
|---|---:|
| Exact reuse, CPU 1.5B | 0.149 s |
| Exact reuse, CPU 7B | 0.196 s |
| Exact reuse, CUDA 1.5B | 0.376 s |
| Structural inspection | ~0.10–0.15 s |
| First CPU microbenchmark 1.5B | 3.19 s |
| First CPU smoke 7B | 5.98 s |
| First CUDA microbenchmark 1.5B | 1.71 s |
| Failed calibration | 0.36–0.39 s |

The repeated path avoids model load and benchmark entirely. No background
service or network access is used. Fingerprinting reads a bounded 64 KiB header,
not the whole model.

## H. Persistence and reuse

First encounter with Qwen2.5-1.5B CPU/256 stored:

- exact model fingerprint;
- hardware profile;
- model profile;
- one performance record;
- one completed calibration run.

Second encounter matched:

- model fingerprint;
- hardware fingerprint;
- backend and device;
- context, batch, ubatch, sequence max;
- threads and GPU layers;
- KV K/V types, load mode, repack, residency;
- draft configuration;
- max tokens and RAM budget;
- runtime schema.

Because all fields matched and the record was fresh and above the measurement
quality threshold, the policy returned `reuse-exact`. The report listed the
measurement key and did not load the model.

Compatible reuse was demonstrated for a new context (512) with one compatible
256-token record: confidence was 5,500 bps, below the 6,000 threshold, so the
policy calibrated instead of extrapolating. After calibration, repetition reused
exactly.

## I. Known limitations

- One machine and one discrete GPU; partial cross-host transfer is not measured.
- Only the text-generation adapter executes.
- SmolLM2's fixed-prompt failure shows adapter prompt selection needs work.
- Shard count is not captured.
- Extended level does not sweep multiple contexts.
- No semantic or task-quality metric.
- No audio/image fixtures or executables.
- No automatic onboarding during normal execution.
- Dynamic refresh is a fresh collection, not an incremental update API.
- No NUMA/PCIe topology.
- The fingerprint is non-cryptographic.

None of these is described as complete.

## J. Next milestone recommendations

1. **Adapter prompt policy.** Select or verify a smoke prompt per model family
   and handle EOS-before-token failures. Files:
   `onboarding/adapter.rs`, `onboarding/lifecycle.rs`.
2. **Multi-prompt quality suite.** Add local prompt categories and an evaluator
   identity; connect onboarding to `quality-compare`. Files:
   `intelligence/quality.rs`, CLI.
3. **Extended multi-context calibration.** Run a bounded context sweep and
   persist context coverage explicitly. Files: `onboarding/policy.rs`, CLI.
4. **Shard-aware identity.** Propagate model-set shard count into
   `ArtifactIdentity`. Files: `ramforge-core/src/model_set.rs`,
   `onboarding/model.rs`.
5. **Non-text execution.** Implement one real adapter (Whisper is present
   locally) once the runtime supports it; otherwise keep explicit skips.
6. **Second-machine transfer study.** Use a second host to measure partial
   hardware confidence error.
7. **Incremental hardware refresh.** Refresh only dynamic fields during serving.
8. **Registry compaction.** Add age/size policy and deduplicated run history.
9. **Calibrated confidence.** Fit interval coverage after enough onboarding data.
10. **Execution integration.** Optionally invoke onboarding from `run` when no
    profile exists, respecting confirmation and budget.

## K. Reproducibility

```sh
export FORGE_LLAMA_DIR=/var/tmp/forge-native
export LD_LIBRARY_PATH="$FORGE_LLAMA_DIR/build/bin:${LD_LIBRARY_PATH:-}"
cargo build -p ramforge-cli

M1="$HOME/Documents/CODE LOCAL/forge/models/qwen2.5-1.5b-instruct-q4_0/qwen2.5-1.5b-instruct-q4_0.gguf"
M2=$(find "$HOME/Documents/CODE LOCAL/forge/models/qwen2.5-7b-instruct-q4_k_m" -name '*-00001-of-00002.gguf')
W=$(find "$HOME/Documents/CODE LOCAL/forge/models/whisper-large-v3-Q4_K_M" -name '*.gguf' | head -1)
S=/tmp/opencode/r3/repro-store.json

rm -f "$S"
./target/debug/ramforge onboard "$M1" --device cpu --context 256 --threads 4 \
  --level microbenchmark --performance-profile "$S"
./target/debug/ramforge onboard "$M1" --device cpu --context 256 --threads 4 \
  --level microbenchmark --performance-profile "$S"
./target/debug/ramforge onboard "$M2" --device cpu --context 256 --threads 4 \
  --level smoke --performance-profile "$S"
./target/debug/ramforge onboard "$W" --device cpu --context 256 --threads 4 \
  --level smoke --performance-profile "$S"
./target/debug/ramforge profiles --performance-profile "$S"
```

CUDA requires the existing CUDA native build and its library path; the command
is the same with `--device auto --gpu-layers 99`.

No privileged operation, package installation, model download, driver change or
native modification is required.
