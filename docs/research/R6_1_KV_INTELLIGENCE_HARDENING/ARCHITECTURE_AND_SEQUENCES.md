# Architecture and Sequence Model

## Architecture coverage

Local GGUF inventory was re-inspected. The table separates analytical support
from native execution support.

| Local model | Architecture | Attention | Layers | KV heads | K/V dim | Native execution |
|---|---|---|---:|---:|---|---|
| Qwen2.5-1.5B Q4_0 | qwen2 | GQA | 28 | 2 | 128/128 | validated |
| Qwen2.5-7B Q4_K_M | qwen2 | GQA | 28 | 4 | 128/128 | validated |
| Qwen2.5-Coder-32B Q4_K_M | qwen2 | GQA | 64 | 8 | 128/128 | inspected only (19 GiB) |
| SmolLM2-135M Q4_K_M | llama | GQA | 30 | 3 | 64/64 | validated |
| DeepSeek-Coder-V2-Lite Q4_K_M | deepseek2 | MLA-like | 27 | 16 | 192/128 | validated |
| gpt-neox-20B Q4_K_M | gptneox | MHA | 44 | 64 | 96/96 | inspected only (13 GiB) |
| LFM3-1.7B Q8_0 | lfm3 | MHA + SWA | 24 | 16 | 128/128 | **native pin rejects `lfm3`** |
| Idol 0.9B Q8_0 | idol | unknown | — | — | — | metadata insufficient |
| phonon-40m | phonon | unknown | — | — | — | metadata insufficient |
| whisper-large-v3 | whisper | encoder/decoder | — | — | — | metadata insufficient |

The 32B and 20B models were not loaded: their files exceed safe available RAM.
The MHA analytical path is covered by a synthetic model fixture and by the
gpt-neox metadata inspection; no real gpt-neox execution claim is made.

Metadata-poor models now return an explicit unsupported inspection result
instead of a generic failure. That is not evidence that the model cannot run;
it means the KV dimensions cannot be derived from GGUF metadata.

## Missing KV-head metadata

For standard multi-head attention the native default is that every query head
has a KV head. R6.1 applies the same fallback in `ModelRequirements` and
`KvArchitecture` when `attention.head_count_kv` is absent. This unblocks
analytical sizing for MHA models such as LFM3 metadata, even when the native
pin cannot execute that architecture.

## Split versus unified KV storage

The pinned runtime has two storage modes.

### Split (native default)

```
padded       = ceil(context / 256) * 256
per_sequence = ceil(floor(padded / sequences) / 256) * 256
total_cells  = per_sequence * sequences
```

More sequences can increase total cells because each stream is padded to 256
cells. The per-sequence usable window shrinks.

### Unified (opt-in `kv_unified`)

```
padded       = ceil(context / 256) * 256
total_cells  = padded
per_sequence = padded
```

All sequences share one cell budget. Total KV bytes do not grow with sequence
count; every sequence can address the full window.

R6.1 exposes this mode through:

- `ContextConfig::kv_unified`;
- `ForgeCoreContextOptions::kv_unified`;
- `EffectiveRuntimeConfig::kv_unified`;
- `ExecutableConfiguration::kv_unified`;
- CLI `--kv-unified` on `kv inspect/estimate/allocation/quality/budget/reuse/sequences`
  and on `execution plan` via shared context arguments.

The pinned runtime has no public getter for the effective mode, so the plan
records it as requested-only; allocation measurements confirm its effect.

## Measured sequence partitioning

Qwen2.5-1.5B, context 512, F16:

| Mode | Sequences | Allocated cells | Native bytes |
|---|---:|---:|---:|
| split | 1 | 512 | 14,680,064 |
| split | 2 | 512 | 14,680,064 |
| split | 3 | 768 | 22,020,096 |
| split | 4 | 1024 | 29,360,128 |
| split | 8 | 2048 | 58,720,256 |
| unified | 1 | 512 | 14,680,064 |
| unified | 2 | 512 | 14,680,064 |
| unified | 3 | 512 | 14,680,064 |
| unified | 4 | 512 | 14,680,064 |
| unified | 8 | 512 | 14,680,064 |

All estimates matched native context bytes exactly.

## Context padding examples

| Requested | Sequences | Mode | Allocated cells | Native bytes |
|---:|---:|---|---:|---:|
| 100 | 1 | split | 256 | 7,340,032 |
| 300 | 1 | split | 512 | 14,680,064 |
| 300 | 3 | split | 768 | 22,020,096 |
| 100 | 2 | unified | 256 | 7,340,032 |
| 300 | 3 | unified | 512 | 14,680,064 |
| 700 | 4 | unified | 1024 | 22,020,096 |

## Overflow and invalid metadata

`allocated_context_tokens_checked` rejects arithmetic overflow. Tests cover
`u64::MAX` context and zero layers/heads/dimensions. The legacy tuple helper
saturates rather than panicking, but estimation paths use the checked form.

## Remaining architecture limits

- MLA detection is based on the GGUF architecture name (`deepseek2`,
  `deepseek_v4`, `deepseek4`) rather than a native `is_mla` query.
- Sliding-window and hybrid caches may allocate additional state not captured
  by the standard formula.
- DeepSeek-V4 unified memory has a documented per-sequence exception that R6.1
  does not measure locally.
- Whisper/phonon metadata does not expose text-transformer KV dimensions.
