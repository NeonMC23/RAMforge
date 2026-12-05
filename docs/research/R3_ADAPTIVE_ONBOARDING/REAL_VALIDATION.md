# Real Validation

All results below are from the actual machine and local models. No model or
dataset was downloaded. Historical R2 measurements are not reused as if they
were R3 onboarding results unless explicitly stated.

## Environment

| Item | Value |
|---|---|
| Date | 2026-12-05 UTC |
| OS kernel | Linux 7.3.7-2-cachyos |
| CPU | Intel Core i5-11400H, 6 physical / 12 logical |
| RAM | 15 GiB total |
| GPU | NVIDIA RTX 3050 Laptop, 4096 MiB, driver 620.85.02 |
| Rust | 1.100.1 |
| Native pin | `7fe450e19305b828c199d602c23a8337aaa1f03b` |
| RAMforge start | `4991c9703e1d5e67de8d116db99d2e5c071082f6` |

Local models:

- `qwen2.5-1.5b-instruct-q4_0`
- `qwen2.5-7b-instruct-q4_k_m`
- `SmolLM2-135M-Instruct-Q4_K_M`
- `whisper-large-v3-Q4_K_M`
- `Idol-Q8_0-0.9B`
- `phonon-40m-en`

## Scenario A — First encounter

Command:

```sh
ramforge onboard qwen2.5-1.5b-instruct-q4_0.gguf \
  --device cpu --context 256 --threads 4 \
  --level microbenchmark --performance-profile /tmp/opencode/r3/store.json
```

Observed:

- status `calibrated`;
- decision `calibrate`, reason "no compatible measurement exists";
- adapter `llm.text-generation.v1`;
- 3 measured runs, 16 generated tokens, smoke output contained "Paris";
- decode 36.19 tokens/s; TTFT 93.34 ms;
- peak RAM 1.81 GB; no VRAM attributed;
- duration 3.19 s (including discovery, inspection, plan resolution, load and
  benchmark).

Persisted: 1 measurement record, 1 model profile, 1 completed calibration run,
1 hardware profile.

## Scenario B — Repeated execution

Same command, same store.

- status `reused-exact`;
- exact record matched model, hardware, backend, device, context, batch, threads,
  GPU layers, KV types, load mode, residency, max tokens and runtime schema;
- calibration status `completed` at structural level with the existing
  measurement key;
- no model load, no benchmark;
- duration 0.149 s.

Profile counts: still 1 measurement record, 2 calibration runs.

## Scenario C — Different model

`qwen2.5-7b-instruct-q4_k_m`, CPU, smoke level:

- status `calibrated`;
- no exact reuse of the 1.5B record;
- decode 8.31 tokens/s; TTFT 502.4 ms; peak RAM 6.52 GB;
- duration 5.98 s;
- second invocation: `reused-exact`, duration 0.196 s.

`SmolLM2-135M-Instruct-Q4_K_M`, CPU, microbenchmark:

- calibration failed because the final measured run produced zero tokens and
  stopped at EOS before the 16-token budget;
- status `calibration-failed`;
- no measurement record created;
- existing Qwen records unchanged;
- estimated TTFT/decode abstained;
- failure preserved in calibration history.

This is a legitimate calibration failure, not a model load failure. A manual
`benchmark` with a different prompt produced 16 tokens, showing the smoke prompt
is not universally suitable for every instruct model.

## Scenario D — Runtime change

Qwen2.5-1.5B, CPU, context changed from 256 to 512:

- no exact record;
- one compatible record at `SameConfiguration`;
- decode confidence 5,500 bps, below the 6,000 bps reuse threshold;
- status `calibrated` (missing context coverage);
- decode 36.78 tokens/s; TTFT 93.88 ms;
- duration 3.13 s;
- second 512-token invocation: `reused-exact`, 0.147 s.

The 256-token record was preserved; the new context was added.

## Scenario E — Hardware/runtime mismatch

CUDA onboarding of the same Qwen2.5-1.5B artifact:

- CPU records have a different hardware/execution fingerprint;
- no compatible CPU measurement was counted;
- status `calibrated`;
- effective GPU layers 29;
- decode 126.45 tokens/s; TTFT 12.35 ms;
- peak RAM 615 MB; peak VRAM 1.55 GB;
- duration 1.71 s;
- second CUDA invocation: `reused-exact`, 0.376 s.

The store then contains two hardware profiles (CPU and CUDA). Partial hardware
similarity is unit-tested separately; no second physical machine was available
for a real partial-transfer experiment.

## Scenario F — Non-LLM model

Whisper Large v3 Q4_K_M:

- tasks `[SpeechRecognition]`, modalities `[Audio]`;
- adapter `stt.whisper.v1` registered but not executable by the current runtime;
- status `unsupported-runtime`;
- no execution, no measurement record;
- a skipped calibration history entry was written.

Idol Q8_0:

- tasks `[ImageGeneration]`, modalities `[Image, ThreeD]`;
- structural onboarding only;
- status `skipped`;
- no execution.

phonon-40m-en:

- task `unknown`, modality `unknown`;
- status `abstained`, reason `insufficient-inputs`;
- no adapter selected.

## Scenario G — Calibration failure

SmolLM2 microbenchmark (described above):

- failure did not modify existing records;
- failure appended a `failed` calibration run;
- model profile remained inspectable;
- predictions abstained rather than reporting a fabricated number.

## Scenario H — Dynamic hardware state

The hardware validator always marks available RAM and free VRAM for refresh.
Unit tests cover:

- dynamic fact classification;
- software freshness becoming stale;
- missing values remaining missing rather than zero.

The onboarding CLI collects a fresh machine profile each invocation, so the
report's dynamic values are current.

## Registry lifecycle

```sh
ramforge profiles --performance-profile store.json --export exported.json
ramforge profiles --performance-profile store.json --import exported.json
ramforge profiles --performance-profile store.json --prune \
  --max-age-days 3650 --max-records 2
```

Observed:

- export produced a complete copy;
- import merged without creating duplicate calibration runs after deduplication;
- prune reduced 4 records to 2 while preserving model and calibration history;
- legacy R2 store (`/tmp/opencode/r2/profiles-all.json`, 11 records, no R3
  fields) loaded and forecast successfully.

## Validation limits

- One physical machine, one discrete GPU.
- No second GPU vendor for cross-vendor transfer.
- No working audio/image inference path.
- SmolLM2 is a real calibration failure; a different prompt might succeed, but it
  was not retried with a model-specific prompt.
- Partial hardware compatibility is unit-tested, not measured on a second
  machine.
