# R6.1 — KV Intelligence Hardening and Validation

R6.1 is a corrective and validation campaign on top of R6. It did not rewrite
the working execution stack. It audited the implemented behavior, fixed
correctness defects, expanded native validation, added real multi-sequence
execution, and tightened quality admission.

## Main corrections

1. **R6's BF16/Q8_0 "exact" results were prompt-specific.** Multi-prompt suites
   found CPU BF16, CPU Q8_0 and CUDA Q8_0 divergence on other prompts.
2. **BF16 is reduced precision.** It is no longer treated as a reference-class
   format; like quantized formats it needs measured quality evidence.
3. **Quality evidence now has an exact scope.** Model, hardware, backend,
   device, K/V formats, context, sequences, sequence mode, batch, micro-batch,
   flash attention and generation budget must match. R6 version-1 evidence is
   readable but cannot authorize selection or promotion.
4. **Multi-prompt determinism was broken.** R6 compared all prompts as one
   sample set, so different prompts looked non-deterministic. Grouped
   evaluation now preserves per-prompt determinism.
5. **Unified KV storage was not exposed or modelled.** R6 only modelled split
   per-sequence storage. R6.1 exposes `kv_unified`, models both cell-budget
   modes, and validated both natively.
6. **Hybrid KV placement was mis-accounted.** R4/R6 charged all KV to VRAM when
   KQV offload was enabled. Measured hybrid runs show a per-layer split; the
   estimate now splits KV by offloaded layer share.
7. **MHA models without `head_count_kv` were blocked.** Missing KV-head
   metadata now falls back to the query-head count, the native MHA convention.
8. **Quantized K does not require flash attention.** The format registry is now
   side-aware; only quantized V requires flash. Native checks confirmed
   `q8_0`/`f16` and `q4_0`/`f16` work with flash off.
9. **Multi-sequence execution was not implemented or validated.** R6.1 adds
   real per-sequence decode and batched multi-sequence decode through
   forgeCORE, plus a CLI probe that verifies order and mode agreement.
10. **Context budgets were KV-only and had no objective selection.** The budget
    command now defaults to full weights + KV + compute + overhead, offers
    `--kv-only`, and ranks `max-context`, `max-sequences`, `min-memory` and
    `balanced`.
11. **Extreme context values could overflow.** Padding arithmetic is checked
    and tested.
12. **Metadata-poor models hard-failed `kv inspect`.** They now return an
    explicit unsupported result with the missing metadata reason.

## Headline measured results

### Allocation

CPU Qwen2.5-1.5B, context 256: all eight formats matched native context bytes
exactly (0 bps error).

Split vs unified KV, context 512:

| Mode | Sequences | Allocated cells | Native bytes |
|---|---:|---:|---:|
| split | 1 | 512 | 14,680,064 |
| split | 3 | 768 | 22,020,096 |
| split | 8 | 2048 | 58,720,256 |
| unified | 1 | 512 | 14,680,064 |
| unified | 3 | 512 | 14,680,064 |
| unified | 8 | 512 | 14,680,064 |

Additional models matched exactly:

- Qwen2.5-7B, context 512, F16 and Q8_0.
- DeepSeek-Coder-V2-Lite MLA, context 256, F16 and Q8_0.
- SmolLM2-135M GQA, context 1024, Q8_0.

CUDA hybrid placement, context 256 F16:

| GPU layers | KQV offload | Host KV | Device KV | Total |
|---:|---|---:|---:|---:|
| 99 | on | 0 | 7,340,032 | 7,340,032 |
| 99 | off | 7,340,032 | 0 | 7,340,032 |
| 10 | on | 4,980,736 | 2,359,296 | 7,340,032 |
| 10 | off | 7,340,032 | 0 | 7,340,032 |

### Quality

Four-prompt CPU suite, F16 reference, 2 runs, 32 tokens:

| Candidate | Status | Exact samples | Token agreement |
|---|---|---:|---:|
| BF16 | regression detected | 2/8 | 6,328 bps |
| Q8_0 | regression detected | 2/8 | 6,562 bps |

Retrieval prompts at context 1024 with an expected access code:

| Candidate | Status | Expected answer matches | First divergence |
|---|---|---:|---|
| BF16 | regression detected | 2/2 | tokens 0 and 7 |
| Q8_0 | regression detected | 2/2 | tokens 24 and 7 |
| Q4_0 | regression detected | 0/2 | tokens 0 and 0 |

CUDA, two prompts: Q8_0 was regression detected (2/4 exact, 6,250 bps
agreement). The first prompt diverged at token 8; the second was exact.

These results show why exact continuation stability and scenario correctness
must be reported separately. Q8_0/BF16 answered the retrieval question but
changed the following continuation; Q4_0 did not answer it. The gate remains
conservative and blocks all three.

### Multi-sequence

Real batched native decode was validated against sequential execution and
reverse ordering:

- 4 CPU sequences, 8 greedy tokens each: outputs identical across batched,
  sequential and reversed-order runs.
- Batched generation was about 278 ms vs 743–899 ms sequential in repeated
  bounded runs (about 3×).
- 2 CUDA sequences, 4 tokens each: outputs identical; batched generation about
  38–41 ms vs 54–55 ms sequential (about 1.4×).
- Split and unified KV both produced identical multi-sequence outputs.

### Prefix reuse

A 92-token repeated prompt reused 91 tokens: TTFT 386.8 ms → 25.3 ms, saving
361.5 ms. Shorter prompts reused 4/5 tokens. This is repeated-prompt evidence,
not a general cache-hit rate.

## Reading order

- [AUDIT_AND_DEFECTS.md](AUDIT_AND_DEFECTS.md)
- [ARCHITECTURE_AND_SEQUENCES.md](ARCHITECTURE_AND_SEQUENCES.md)
- [ALLOCATION_VALIDATION.md](ALLOCATION_VALIDATION.md)
- [QUALITY_AND_GATING.md](QUALITY_AND_GATING.md)
- [MULTI_SEQUENCE.md](MULTI_SEQUENCE.md)
- [PREFIX_REUSE_AND_PLACEMENT.md](PREFIX_REUSE_AND_PLACEMENT.md)
- [CONTEXT_BUDGET.md](CONTEXT_BUDGET.md)
- [LIFECYCLE_AND_PERSISTENCE.md](LIFECYCLE_AND_PERSISTENCE.md)
- [BENCHMARKS.md](BENCHMARKS.md)
- [TESTING.md](TESTING.md)
- [LIMITATIONS.md](LIMITATIONS.md)
- [R6_1_FINAL_REPORT.md](R6_1_FINAL_REPORT.md)
- [RAW_RESULTS.md](RAW_RESULTS.md)
