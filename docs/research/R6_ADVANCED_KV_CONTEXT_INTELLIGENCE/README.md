# R6 — Advanced KV Cache and Context Intelligence

> **R6.1 correction (2026-12-06).** R6's quality conclusions were measured on
> one short prompt. R6.1 reproduced them with multi-prompt suites and found
> that CPU BF16, CPU Q8_0 and CUDA Q8_0 can diverge on other prompts even when
> the original prompt matched exactly. R6 evidence lacked batch/device/generation
> scope and is no longer accepted by the hardened gate. See
> `docs/research/R6_1_KV_INTELLIGENCE_HARDENING/`.

R6 turns RAMforge's KV/context handling from a set of forwarded options into an
evidence-driven subsystem. It adds:

- an architecture-derived KV model (GQA/MQA/MHA/MLA-like, K and V dimensions,
  native 256-token padding, sequence partitioning);
- a KV format capability registry covering `f32`, `f16`, `bf16`, `q8_0`,
  `q5_1`, `q5_0`, `q4_1` and `q4_0`;
- native allocation validation against analytical estimates;
- context and sequence budget planning;
- measured prefix-reuse evidence;
- persisted KV quality comparisons;
- a quality gate that blocks quantization formats from plan selection, apply
  authorization and evidence promotion unless matching measured evidence
  passed on the same model, hardware, context and backend class.

R6 does not add a second execution stack. It extends the R5 executable plan,
preflight, authorization, reconciliation and promotion lifecycle. It does not
move weights, layers, KV blocks or experts dynamically; the pinned native
runtime still owns allocation and execution.

## Headline measured results

CPU: Intel i5-11400H (6C/12T), 11th Gen. GPU: NVIDIA RTX 3050 Laptop 4 GiB.
Native pin: `7fe450e19305b828c199d602c23a8337aaa1f03b`.
Primary model: Qwen2.5-1.5B-Instruct Q4_0, GQA, 28 layers, 2 KV heads,
head dimension 128, context maximum 32768.

| Context | Format | Estimated KV | Native context bytes | Error |
|---|---|---:|---:|---:|
| 256 | f16 | 7,340,032 | 7,340,032 | 0 bps |
| 256 | q8_0 | 3,899,392 | 3,899,392 | 0 bps |
| 256 | q5_0 | 2,523,136 | 2,523,136 | 0 bps |
| 256 | q4_0 | 2,064,384 | 2,064,384 | 0 bps |
| 2048 | f16 | 58,720,256 | 58,720,256 | 0 bps |
| 2048 | q8_0 | 31,195,136 | 31,195,136 | 0 bps |
| 2048 | q4_0 | 16,515,072 | 16,515,072 | 0 bps |

CPU quality against the F16 reference at context 256, 32 greedy tokens,
3 measured runs and 1 warmup:

| Candidate | Status | Token agreement |
|---|---|---:|
| bf16 | exact validated | 10,000 bps |
| q8_0 | exact validated | 10,000 bps |
| q5_1 | regression detected | 2,500 bps |
| q5_0 | regression detected | 313 bps |
| q4_1 | regression detected | 938 bps |
| q4_0 | regression detected | 1,875 bps |

On CUDA, F16/BF16 allocations matched exactly. Quantized context buffers were
0.54–0.68% larger than the analytical estimate due to backend buffer padding.
CUDA Q8_0 also failed the short-output quality gate (2,500 bps agreement),
despite passing on CPU. That difference is real evidence that format support is
backend- and kernel-dependent, not a property of the dtype name alone.

## Reading order

- [ARCHITECTURE.md](ARCHITECTURE.md) — subsystem and R5 integration.
- [NATIVE_AUDIT.md](NATIVE_AUDIT.md) — pinned llama.cpp/forgeCORE audit.
- [ALLOCATION_AND_CONTEXT.md](ALLOCATION_AND_CONTEXT.md) — formulas, padding,
  sequence partitioning and budgets.
- [QUALITY_GATING.md](QUALITY_GATING.md) — evidence scope and gates.
- [PREFIX_REUSE.md](PREFIX_REUSE.md) — measured prefix reuse.
- [CLI.md](CLI.md) — commands and workflows.
- [PERSISTENCE.md](PERSISTENCE.md) — store schema and migration.
- [REAL_RESULTS.md](REAL_RESULTS.md) — raw result tables.
- [LIMITATIONS.md](LIMITATIONS.md) — what R6 does and does not establish.
- [TESTING.md](TESTING.md) — test coverage and counts.
- [R6_FINAL_REPORT.md](R6_FINAL_REPORT.md) — final assessment.
