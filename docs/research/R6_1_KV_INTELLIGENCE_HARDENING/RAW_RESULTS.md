# Raw Results

Selected compact JSON is stored in `results/`. Full benchmark reports include
large telemetry and are not committed.

## Files

| File | Description |
|---|---|
| `results/allocation_cpu_formats_256.json` | Qwen2.5-1.5B, context 256, all eight KV formats |
| `results/allocation_sequences_512.json` | split/unified, sequences 1–8, context 512 |
| `results/allocation_model_coverage.json` | Qwen2.5-7B, DeepSeek-Coder-V2-Lite MLA, SmolLM2 |
| `results/allocation_cuda_placement_256.json` | CUDA full/hybrid placement and KQV offload |
| `results/quality_cpu_four_prompts.json` | BF16/Q8_0 four-prompt CPU suite |
| `results/quality_retrieval_1024.json` | BF16/Q8_0/Q4_0 retrieval suite and expected answers |
| `results/quality_cuda_two_prompts.json` | CUDA Q8_0 two-prompt suite |
| `results/multi_sequence_cpu_4.json` | batched CPU generation probe |
| `results/multi_sequence_cpu_sequential_4.json` | sequential CPU generation probe |
| `results/multi_sequence_cuda_2.json` | CUDA generation probe |
| `results/prefix_reuse_long.json` | 92-token repeated-prompt reuse |
| `results/budget_total.json` | full-memory budget |
| `results/budget_kvonly.json` | KV-only budget |

## Key values

- CPU allocation error: 0 bps for all eight formats at context 256.
- Split sequence cells: 512, 512, 768, 1024, 2048 for 1, 2, 3, 4, 8.
- Unified sequence cells: 512 for every sequence count up to 8.
- CUDA hybrid 10/99 layers: host 4,980,736, device 2,359,296.
- CUDA quantized error: -54 to -68 bps.
- CPU BF16 four-prompt: 2/8 exact, 6,328 bps.
- CPU Q8_0 four-prompt: 2/8 exact, 6,562 bps.
- Retrieval expected answers: BF16 2/2, Q8_0 2/2, Q4_0 0/2.
- CUDA Q8_0: 2/4 exact, 6,250 bps.
- Prefix reuse: 91/92 tokens, 386.8 ms → 25.3 ms.
- CPU batched 4-sequence generation: median about 278 ms vs 899 ms sequential (about 3×).
- CUDA batched 2-sequence generation: 38–41 ms vs 54–55 ms sequential.

## Interpretation

These are bounded measurements on one machine and a small local model set.
They support the corrections and the conservative gate. They do not establish
universal format safety, universal performance gains, or production
multi-sequence scheduling.
