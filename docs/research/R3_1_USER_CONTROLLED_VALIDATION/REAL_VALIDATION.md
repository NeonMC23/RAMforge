# Real Validation

Environment re-detected on 2026-12-05:

- Intel Core i5-11400H, 6 physical / 12 logical cores;
- 15 GiB RAM;
- NVIDIA RTX 3050 Laptop, 4096 MiB, driver 620.85.02;
- CachyOS, kernel 7.3.7-2-cachyos;
- Rust 1.100.1;
- native pin `7fe450e19305b828c199d602c23a8337aaa1f03b`.

Local models used: Qwen2.5-1.5B-Instruct Q4_0, Qwen2.5-7B Q4_K_M,
SmolLM2-135M-Instruct Q4_K_M, Whisper Large v3 Q4_K_M, Idol Q8_0, phonon-40m-en.

## Default onboarding

```sh
ramforge onboard qwen2.5-1.5b-instruct-q4_0.gguf \
  --device cpu --context 256 --threads 4 \
  --performance-profile /tmp/opencode/r31/store.json
```

Observed:

- status `skipped`, action `skip`, level structural;
- decision "validation mode is none; model was inspected but no test or
  calibration ran";
- quality `not-requested`;
- no model load, no prompt, no benchmark;
- duration **0.157 s**;
- store: 0 performance records created by this call.

`ramforge evidence` on the same model took **0.155 s** and reported existing
performance/quality evidence without execution.

## Quality-only

```sh
ramforge onboard MODEL --mode quality-only
```

Observed on Qwen2.5-1.5B:

- automatic Small selection: smoke + capital;
- both scenarios passed objective contains checks;
- aggregate `passed`;
- duration ~2.8 s;
- performance records: 0 (fresh `qonly.json`);
- quality runs: 1.

On a fresh store with existing quality, repeated quality-only runs create new
quality runs but still no performance records.

## Manual test

```sh
ramforge test MODEL --prompt "What is the capital of France? Answer with the city name only." \
  --expected Paris --max-tokens 16
```

Observed:

- one manual scenario;
- outcome `successful-generation`, 16 tokens, stop `max_tokens`;
- contains check passed;
- duration ~1.6 s;
- no calibration, no performance record.

Manual prompt without `--expected`:

- successful generation, status `inconclusive`;
- limitation: limited smoke check, not semantic correctness.

Prompt file test with `What is 2 + 2?` and expected `4` passed.

## Automatic test

Qwen2.5-1.5B (Small band):

- selected smoke + capital;
- both passed.

SmolLM2-135M (Tiny band):

- selected smoke + echo;
- smoke passed;
- echo failed its expected check;
- aggregate failed, per-scenario results preserved;
- model was not marked unsupported.

Whisper:

- automatic selection abstained: speech-recognition/audio has no text scenario;
- no prompt executed.

phonon:

- automatic selection abstained: unknown task/modality.

## EOS regression

SmolLM2 manual prompt "What is the capital of France?...":

- 0 generated tokens, stop `eos`;
- outcome `immediate-eos`;
- status `prompt-incompatible`;
- exact prompt preserved;
- no retry, no rewrite;
- no performance record changed.

This reproduces the historical R3 issue safely.

## Calibration-only

Fresh store, Qwen2.5-1.5B, smoke level:

- status calibrated;
- one performance record;
- quality status `not-requested`;
- quality runs 0.

Existing records are unaffected by a failed calibration (covered by integration
tests).

## Full

Fresh store, Qwen2.5-1.5B, smoke:

- one performance record;
- one quality run;
- aggregate quality `passed`;
- report/scenario mode `full`;
- both domains present independently.

## Extended calibration

Qwen2.5-1.5B, calibration-only, extended, `--max-contexts 2`:

- contexts 256 and 512 calibrated;
- two performance records;
- duration ~11 s;
- second context prediction had two observations.

## Identity and shards

Qwen2.5-7B Q4_K_M:

- 2 shards detected;
- fingerprint includes `shards=2:size=4683073632`;
- verification `fast-unverified`;
- old single-shard style R3 record does not match the new fingerprint (safe
  invalidation, old record retained).

Missing shard unit test marks verification `incomplete`.

## Normal-run integration

```sh
ramforge run MODEL --ram 8G --prompt "Hi" --max-tokens 1 --backend forgecore \
  --evidence --performance-profile store.json
```

Printed evidence (model/tasks/shards, performance compatibility, quality status,
recommendation) and then proceeded with the ordinary run. Without `--evidence`,
run is unchanged.

## Persistence

- Old R3 store `/tmp/opencode/r3/store.json` loaded with zero validation data.
- New quality runs with added scope fields loaded from an earlier R3.1 store via
  `serde(default)`.
- Scenario/suite add/list/show/remove tested.
- User suite `user.core.two.v1` executed successfully.
- Import/export/prune remains available.
