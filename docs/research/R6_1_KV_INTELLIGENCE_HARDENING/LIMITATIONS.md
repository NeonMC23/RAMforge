# Limitations

## Claims not made

- No dynamic KV relocation between host and device.
- No persistent cross-session prefix reuse.
- No production multi-sequence scheduler.
- No per-sequence EOS handling in the probe.
- No semantic equivalence from lexical similarity.
- No universal BF16/Q8_0/Q5/Q4 safety.
- No Vulkan results.
- No real gpt-neox execution validation (file too large for safe loading).
- No native execution of `lfm3` (pinned runtime rejects the architecture).
- No DeepSeek-V4 unified-memory validation (no local model).

## Quality evidence

- Multi-prompt coverage is still small: four general prompts and two retrieval
  prompts on one local model family.
- Greedy decoding only; no temperature/top-p sampling matrix.
- Output budgets are short (16–32 tokens in most suites; 64 in some planned
  checks).
- Retrieval expected answers are substring checks, not a task benchmark.
- A passing evidence scope is exact for context, batch, flash and generation
  budget. Evidence does not transfer to other settings.
- Similarity-validated evidence requires explicit `--allow-similar`; default
  runs block it.
- `kv quality` reloads the model per prompt. This is slower but preserves
  isolation; it is not a throughput path.

## Allocation

- The formula matches measured Qwen2.5, SmolLM2 and DeepSeek-Coder-V2-Lite
  cases. Sliding-window, hybrid and recurrent caches may allocate additional
  state.
- CUDA quantized buffers can be 0.5–0.7% larger than the formula because of
  backend alignment.
- `native_context_bytes` is a context buffer sum, not peak/resident/process
  memory.
- Host/device classification uses buffer device names.
- Unified mode is requested through RAMforge but has no native effective-mode
  getter; allocation behavior is measured.
- DeepSeek-V4's unified special case is not modelled.

## Multi-sequence

- The probe validates bounded prefill and greedy generation, not a scheduler.
- Batched prefill requires all prompt tokens to fit `n_batch`.
- Generation stops at `max_tokens`, not at EOS.
- Timing is from a small number of bounded runs; directional only.
- No KV prefix sharing between sequences was tested or claimed.
- Normal RAMforge generation remains single-sequence.

## Prefix reuse

- Evidence is repeated-prompt, in-session reuse.
- No persistent retention, eviction or cross-session restore.
- TTFT includes run-order and cache-warmth effects.
- Advisory cost terms are measured per workload; no future reuse probability
  is inferred.

## Context budget

- The full-memory estimate is analytical.
- GPU mode checks VRAM, not both host and VRAM simultaneously.
- Performance objectives remain in R5 execution planning, not `kv budget`.
- Sliding-window overhead is not modelled.
- The search assumes analytical memory monotonicity; native preflight remains
  authoritative.

## R5 lifecycle

- Apply performs a baseline run; it is not a production server.
- Fallback remains bounded and explicit.
- A blocked reduced-precision plan requires new matching evidence; R6 evidence
  is intentionally not grandfathered.
- No automatic promotion of KV quality from unrelated validation scenarios.

## Hardware and safety

- Experiments used local models only.
- No downloads, sudo, driver, firmware, kernel, boot or partition changes.
- No unrelated user processes were killed.
- Large models were inspected only.

## Documentation

- R6 historical documents retain their original results with correction
  notices. They are not rewritten as if R6.1 had produced them.
- Raw result JSON is a selected subset; full benchmark reports contain large
  telemetry and are not committed.
