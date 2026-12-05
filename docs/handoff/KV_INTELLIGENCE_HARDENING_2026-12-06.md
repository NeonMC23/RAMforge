# R6.1 Handoff — KV Intelligence Hardening

Date: 2026-12-06
Repository: RAMforge
Base: `0662c27` (R6)

## Status

R6.1 implementation, real CPU/CUDA validation, tests and documentation are
committed to RAMforge in `cff20d3` plus the documentation commit on top.
Push status is verified at handoff close.

Not modified:

- root `forge`;
- forgeCORE;
- pinned native sources;
- drivers, firmware, kernel, boot or partitions.

Native pin remains `7fe450e19305b828c199d602c23a8337aaa1f03b`. The 12 protected
files and diff SHA-256 remain unchanged:
`d8708f96fda9b0c77f8af5f8e53008481bc5de012ecdba9822a7e06ec5c71d7d`.

## What changed

- BF16 is reduced precision and gated.
- Quality evidence version 2 with exact model/hardware/backend/device/KV/
  context/sequence/mode/batch/ubatch/flash/generation scope.
- R6 version-1 evidence is readable but non-authorizing.
- Multi-prompt grouped quality evaluation.
- `kv_unified` end to end; split/unified allocation model.
- Checked padding arithmetic and invalid-dimension rejection.
- MHA KV-head fallback.
- Side-aware flash requirements.
- Hybrid KV split by offloaded layer share.
- Multi-sequence explicit and batched decode through forgeCORE; `kv sequences`.
- Prefix-reuse scope, compatibility and advisory metrics.
- Full-memory context budget with objectives and `--kv-only`.
- Allocation host/device placement and buffer evidence.
- Expected-substring quality evidence.
- Graceful unsupported model inspection.

## Important behavior changes

1. BF16 and quantized candidates require version-2 evidence with at least two
   prompts.
2. Evidence matches exact device, context, sequences, split/unified mode,
   batch, ubatch, flash and generation budget.
3. Similarity evidence requires explicit `--allow-similar`.
4. R6 evidence cannot authorize plans or promotion.
5. Unified KV is selectable via `--kv-unified` and is modelled exactly.
6. Context budget is full-memory by default; `--kv-only` is explicit.
7. Multi-sequence probes are diagnostic, not a production scheduler.

## Verification

```text
cargo test --workspace
906 passed; 0 failed; 52 ignored
```

Real multi-sequence test, run explicitly:

```bash
FORGE_TEST_MODEL=/path/to/model.gguf \
cargo test -p ramforge-cli --test kv_sequences_real -- --ignored
```

Passed on Qwen2.5-1.5B CPU.

## Key evidence

- CPU all eight formats exact at context 256.
- Split/unified sequence allocation exact for 1–8 sequences.
- Qwen7B, DeepSeek MLA and SmolLM2 allocation exact.
- CUDA full/hybrid KV placement measured; 10/99 layers yields 4.98 MB host /
  2.36 MB device.
- CPU BF16/Q8_0 and CUDA Q8_0 quality regressions found on multi-prompt suites.
- Retrieval: BF16/Q8_0 expected answer 2/2, Q4_0 0/2.
- Multi-sequence batched/sequential/reverse agreement; CPU batched generation
  about 4× faster in the bounded probe.
- Prefix reuse 91/92 tokens, 386.8 ms → 25.3 ms.
- Legacy v1 quality evidence blocked at apply time.

## Documentation

- `docs/research/R6_1_KV_INTELLIGENCE_HARDENING/`
- `docs/research/R6_1_KV_INTELLIGENCE_HARDENING/results/`
- correction notices in R6 and R4 dossiers.

## Known issues / limitations

- Quality suite is still small and greedy-only.
- `kv quality` reloads the model per prompt.
- No production multi-sequence scheduler or EOS policy.
- No persistent cross-session prefix cache or eviction model.
- No dynamic KV relocation.
- SWA/hybrid/DeepSeek-V4 special cases not locally validated.
- Vulkan and gpt-neox execution not exercised.
- GPU budget checks VRAM, not both host and VRAM simultaneously.

## Recommended next steps

1. Commit and push RAMforge.
2. Expand task-oriented quality scenarios and model families.
3. Add production-safe multi-sequence scheduling.
4. Validate Vulkan and multi-GPU placement.
5. Implement both host and VRAM budget constraints.
6. If persistent prefix retention is desired, require explicit native support
   and an eviction/restore policy.
