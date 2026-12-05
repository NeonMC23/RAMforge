# Multi-Sequence Runtime Investigation

## Native capability

The pinned runtime supports multiple sequence ids in one decode batch. The
forgeCORE abstraction already exposes:

- `BatchBuilder::push_on_sequences`;
- sequence ids;
- `Context::decode`;
- per-batch logits;
- memory sequence operations (`clear`, `remove_range`, `copy_seq`,
  `keep_seq`);
- `n_seq_max`, `n_ctx_seq` and the `kv_unified` option.

RAMforge's normal generation service was single-sequence. R6.1 added the
smallest safe integration through the existing forgeCORE abstraction:

- `ForgeCoreSession::decode_sequence_tokens(tokens, position, sequence)` for
  explicit per-sequence decode;
- `ForgeCoreSession::decode_multi_sequence([(sequence, tokens, position)])` for
  one native batch containing independent sequences;
- `InferenceService::sequence_probe` for first-token logits;
- `InferenceService::sequence_generation_probe` for bounded greedy generation;
- `ramforge kv sequences` for a user-facing real probe.

No llama.cpp or ggml FFI was added to RAMforge.

## Semantics

- **Sequential mode** reuses one context but decodes one sequence at a time.
  It is not concurrent execution.
- **Batched mode** places one token from each sequence in a single native
  decode. This is concurrent native execution.
- Generation probes use greedy argmax and a bounded token budget. They do not
  implement EOS stopping or production scheduling.
- The probe clears KV before each order/mode run.
- Batched prefill requires total prompt tokens to fit `n_batch`; otherwise the
  probe returns an explicit configuration error.

## Isolation and order tests

Forward order is the prompt list. Reverse order is the same prompts reversed.
Per-prompt outputs are keyed by a digest and compared. A mismatch is a failure.

CPU, Qwen2.5-1.5B, context 512, 4 sequences, 8 generated tokens:

| Mode | Prefill | Generation | Order/mode agreement |
|---|---:|---:|---|
| batched | 142–154 ms | 267–289 ms | yes |
| sequential | 176–184 ms | 841–936 ms | yes |

The batched command also ran the reverse order and the alternate sequential
mode; all outputs matched per prompt. Batched decode was roughly 3× faster for
four sequences in these bounded probes.

CUDA, RTX 3050, 2 sequences, 4 tokens:

| Mode | Prefill | Generation | Agreement |
|---|---:|---:|---|
| batched | 29–45 ms | 38–41 ms | yes |
| sequential | 20 ms | 54–55 ms | yes |

Batched generation was faster; batched prefill was slower in this single
measurement, likely through graph/buffer setup. No broad prefill claim is made.

Split and unified KV both produced identical per-prompt outputs in the CPU
four-sequence probe.

## Measured example outputs

CPU, batched, 4 sequences, 8 tokens:

```text
seq0  [12095, 11, 323, 279, ...]   " Paris, and the ..."
seq1  [2518, 11, 6303, 11, ...]    " red, blue, ..."
seq2  [220, ...]                   "4 ..."
seq3  [23268, ...]                 "Apple ..."
```

Exact token arrays are retained in `results/multi_sequence_cpu_4.json`.

## Allocation and sequence mode

Split KV allocates more cells at non-divisible sequence counts. Unified KV
keeps one cell budget. Both modes executed four independent sequences without
cross-contamination. The allocation tables are in
[ARCHITECTURE_AND_SEQUENCES.md](ARCHITECTURE_AND_SEQUENCES.md).

## What is not claimed

- No production multi-request scheduler.
- No concurrent sampling policies or per-sequence EOS handling.
- No KV prefix sharing between sequences. Independent sequences have separate
  KV state; no sharing/copy was used.
- No persistent multi-sequence session restoration.
- No broad performance claim from a single bounded probe.

The value of R6.1 is that native batched existence, isolation, order
independence and split/unified behavior are now measured rather than assumed.
