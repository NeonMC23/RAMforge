# R6 CLI

All KV commands live under `ramforge kv` and reuse the R5 store when
`--performance-profile` is supplied.

## Inspect architecture and format capabilities

```bash
ramforge kv inspect MODEL --context 256 --json
```

Reports attention kind, layers, query/KV heads, K/V head dimensions, model
context maximum, sliding window, MLA flag, assumptions, unknowns, analytical
estimates for all eight formats, and the capability matrix.

## Estimate without loading the model

```bash
ramforge kv estimate MODEL --context 2048 --sequences 1 \
  --formats f16,q8_0,q4_0 --json
```

Reports K bytes, V bytes, total bytes, allocated context tokens and confidence.
The estimate includes 256-token native padding.

## Measure native allocation

```bash
ramforge kv allocation MODEL --context 512 --sequences 1 \
  --kv-type-k q8_0 --kv-type-v q8_0 \
  --performance-profile ~/.ramforge/performance.json --json
```

Loads the model through forgeCORE, creates a real native context, reads the
context buffer breakdown, compares it with the analytical estimate, and records
a `KvAllocationObservation`.

Options include `--flash-attn auto|on|off`, `--device` and `--gpu-layers`.

## Compare KV quality

```bash
ramforge kv quality MODEL --context 256 \
  --reference-format f16 --candidate-format q8_0 \
  --flash-attn auto --max-tokens 32 --runs 3 --warmup 1 \
  --performance-profile ~/.ramforge/performance.json --json
```

Runs both formats on the same prompt and records a `KvQualityComparison`.
A `regression_detected` result exits with status 1 after recording evidence.
A passing result exits 0.

## Budget context and sequences

```bash
ramforge kv budget MODEL --ram 1GiB --reserve 512MiB \
  --formats f16,q8_0,q4_0 --sequences 1,2 --max-context 8192 --json
```

For GPU KV placement:

```bash
ramforge kv budget MODEL --vram 3GiB --reserve 512MiB \
  --device auto --gpu-layers 99 --sequences 1,2 --json
```

Reports the fitted requested context, allocated total and per-sequence tokens,
estimated bytes and quality-evidence status at the fitted context.

## Measure prefix reuse

```bash
ramforge kv reuse MODEL --context 512 --prompt "..." \
  --max-tokens 4 --runs 3 --warmup 1 \
  --performance-profile ~/.ramforge/performance.json --json
```

Runs the same prompt with prefix reuse off and on, records reused tokens, TTFT
and context bytes, and persists a `KvReuseObservation`.

## Inspect persisted evidence

```bash
ramforge kv history --performance-profile ~/.ramforge/performance.json --limit 20
```

## Compile a KV-aware executable plan

```bash
ramforge execution plan MODEL --context 256 --device cpu --max-tokens 16 \
  --kv-types f16,q8_0,q5_0,q4_0 --sequences 1 \
  --performance-profile ~/.ramforge/performance.json --json
```

Quantized formats without matching passing quality evidence are skipped with
an explicit explanation. The selected plan and alternatives use the ordinary
R5 `ExecutableConfiguration`, preflight and persistence path.

## Apply a plan

```bash
ramforge execution apply PLAN_ID \
  --performance-profile ~/.ramforge/performance.json \
  --confirm --max-tokens 16 --runs 2 --warmup 1 --json
```

The R5 authorization requirements remain. R6 adds a quantized-KV quality gate
before authorization and before promotion.
