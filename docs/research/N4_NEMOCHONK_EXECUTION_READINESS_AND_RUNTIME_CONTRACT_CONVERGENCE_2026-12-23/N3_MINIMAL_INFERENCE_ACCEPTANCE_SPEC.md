# N3 minimal inference acceptance specification

**Status:** prepared by N4 for a **separate, explicitly authorized** N3 campaign.
**Authorization:** N4 does not authorize inference. This specification is not permission to execute decode/logits/sampling/generation. Current RAMforge NemoChonk inference gates remain fail-closed until a separate explicit authorization defines a narrowly scoped N3 activation path.

## 1. Purpose and non-goals

The smallest meaningful N3 experiment must establish that a ready NemoChonk CPU context can transition through actual native decode, return valid finite logits, advance token state, honor the provider-native tokenizer/text and streaming contracts where authorized, recover from deterministic error/cancellation boundaries, and unload/exit without residue. It is a **first-decode readiness check**, not a production, quality, throughput, long-context, CUDA or broad determinism campaign.

**Non-goals:** long generation, sampling quality/temperature/top-k/top-p sweeps, model quality evaluation, multi-sequence serving, chat behavior, GPU/CUDA, MTP/draft, long-context/4K tests, soak/performance claims, provider code changes, artifact modification.

## 2. Starting conditions (all mandatory before any N3 command runs)

1. Separate explicit user authorization naming N3, the target artifact, CPU-only/bounded policy, machine, and the exact RAMforge commit/probe or CLI entry used.
2. RAMforge worktree clean; local/origin/public HEAD match authorized commit; adopted provider pin `8fe14e3...` and native `b13531`/manifest `65a4b14b...` unchanged or explicitly re-authorized and re-verified.
3. Target artifact read-only; both shard SHA-256/sizes/mtimes re-verified before and after:
   - `acaa1922...` (`49,524,185,280 B`), `c874ab8b...` (`3,858,659,584 B`).
4. An explicitly authorized, narrowly scoped RAMforge activation method for N3 evidence exists (for example an opt-in ignored target-gated test/probe or an explicitly reviewed scoped capability activation). N4 intentionally did not create such an inference path. The normal UI/CLI/service inference paths must not be casually enabled or weakened.
5. Bounded CPU policy defaults: max context 4,096, max sequences 1, host utilization 8,000 bps, safety headroom 256 MiB; CPU-only, GPU layers 0, `mmap-no-prefetch`, no weight repacking.
6. External process wrapper with hard timeout, memory/available-host guard and bounded retention of logs; stop on guard breach; no automatic retry after any failure.

## 3. N3 configuration contract

| Field | Required N3 value / policy |
|---|---|
| Backend / device | CPU-only; backend cpu, device cpu, GPU layers 0 |
| Load mode / repacking | `mmap-no-prefetch`; repacking disabled |
| Requested context | 64 (native effective expected 256; reject if > policy max 4,096) |
| Batch / micro-batch | 1 / 1 |
| Sequences | 1 |
| Threads | 2 / batch 2 |
| K/V dtype | F16/F16 primary; F32/F32 optional diagnostic if separately in scope |
| Offloads | `offload_kqv=false`, `op_offload=false`, flash attention auto |
| Tokenizer | Provider-native `tekken-num3` via `TokenizerContract`; no pure-Rust fallback for loaded target |
| Policy/headroom | Bounded policy defaults above; admission must be `admitted`, `unknowns=[]` |
| Model residency | 1,048/1,048 tensors host + file-backed, `53,363,567,164 B`, zero non-host/non-file-backed |
| Native context | Native context bytes expected 59,441,152 (F16) or 62,062,592 (F32); compute 2,095,840; post-context residency `within=true` |

## 4. Experimental paths and minimal scale

- **Path A — explicit token IDs (mandatory):** validate prompt token IDs against `n_vocab=262,144`; use a small stable prompt (for example `[1]` or `[1, 2599]` with BOS/piece tokens within vocab); execute one prompt decode and one greedy continuation decode at the next position. Record returned logit vector length, finiteness, token index, greedy argmax IDs and timing.
- **Path B — text prompt (mandatory if text-prompt N3 scope is authorized; otherwise explicitly marked out-of-scope by the authorization):** use a small ASCII prompt and a representative Unicode/whitespace prompt from the N4 tokenizer matrix; verify provider tokenizer IDs match the `TokenizerContract` expectation; execute the same one-prompt/one-continuation decode budget.
- **Streaming path (mandatory when Path B is authorized):** invoke streaming generation with a small sink; require concatenated sink pieces + report.text equality and equality with non-streaming provider decode of generated token IDs; verify non-empty/empty piece behavior as applicable.
- **No extra samples beyond the authorized budget;** one/two generated tokens are sufficient. Any desire to extend budget requires explicit approval.

## 5. Acceptance criteria and required evidence

| ID | Criterion | Class | Required evidence / pass condition |
|---|---|---|---|
| N3-01 | Explicit authorization and baseline integrity | Mandatory | Authorization record; clean/hash-matched RAMforge/provider/native/artifact; policy defaults recorded; wrapper guard active. |
| N3-02 | Bounded admission and native bring-up | Mandatory | `outcome=admitted`, `unknowns=[]`; load succeeds CPU-only, 40 CPU layers/0 GPU layers, tensors all host+file-backed; context ready effective `n_ctx=256`, `n_ctx_seq=256`, `n_batch=1`, `n_ubatch=1`, `n_seq_max=1`, threads 2; native context/compute bytes match expected above and `within=true`. |
| N3-03 | Prompt decode transition (Path A) | Mandatory | Native decode accepts valid prompt tokens at positions starting 0; returns logits for final prompt token with exact length `n_vocab=262,144`; every value finite; token index correct. |
| N3-04 | Finite logits and sampling validity | Mandatory | No NaN/+Inf/-Inf; M5 finite-logit check passes; greedy argmax yields token ID `< n_vocab`; token ID recorded. |
| N3-05 | Decode progression (Path A) | Mandatory | Continuation token decoded at next position (position = prompt_len); returns finite logits of exact length; no context/KV/state error; token progression identity recorded. |
| N3-06 | Text-prompt path (Path B, if authorized) | Mandatory when Path B authorized; otherwise explicitly out-of-scope | Provider tokenizer prompt IDs equal `TokenizerContract::encode_prompt`; decode proceeds as N3-03..N3-05; no pure-Rust tokenizer use. |
| N3-07 | Streaming equivalence (if Path B authorized) | Mandatory when streaming authorized | Concatenated stream pieces + report.text equals non-streaming provider decode of generated token IDs; no prefix/suffix loss or duplication. |
| N3-08 | Determinism / repeatability | Mandatory | Repeat the same Path A (and Path B if authorized) in a second fresh context/service under identical binary/config/threads; require identical greedy token ID sequence; record each logit checksum and max-abs difference (same-process/controlled conditions; exact equality is desirable but not assumed across all environments). Do not claim broad determinism from 2 tokens. |
| N3-09 | Invalid input/error recovery | Mandatory | Out-of-range explicit token ID rejected typed before native decode; invalid config/plan rejected; provider tokenizer error path typed; no partial context mutation/residue; process remains safe (or exits cleanly). |
| N3-10 | Cancellation boundary | Mandatory pre-cancelled; optional mid-decode diagnostic | Pre-cancelled request returns cancellation without native decode/leak; if a deterministic mid-decode cancellation point is exercised, record between-token cancellation state, cleanup and no residue; do not claim kernel cancellation. |
| N3-11 | Service unload/release report | Mandatory | `unload_with_report` state terminated; model/context IDs null; tokenizer/model/session absent; mapping count 0 and mapped bytes 0 for both shards; errors empty; report retained. |
| N3-12 | Process exit and residue | Mandatory | Process exits 0, wrapper reaps it, no leftover process; record in-process RSS/PSS before/after unload and process-exit result; state clearly that allocator residual may persist in-process and process exit is the release boundary. |
| N3-13 | External resource guards | Mandatory | Peak process RSS, minimum available host memory, elapsed time and cgroup observations recorded; no guard breach (proposed stop thresholds: available host < 512 MiB, process RSS > 2 GiB above baseline or > admitted allowance + headroom, timeout 180 s); stop immediately on breach. |
| N3-14 | Artifact/provider integrity after run | Mandatory | Both artifact SHA-256/sizes/mtimes unchanged; provider pin/native manifest unchanged; no provider/native edit; no leftover target process. |
| N3-15 | Decode-time resource observation | Mandatory diagnostic observation | Record native/process memory observation before prompt decode, after prompt decode and after continuation decode; record any change in `memory_breakdown`, RSS/PSS/anonymous/mapping residency; compare against admission allowance. Growth beyond admitted anonymous requirement is a mandatory stop condition; absence of growth is recorded, not assumed. |
| N3-16 | Representative Unicode/trailing-space/special-literal output behavior | Optional diagnostic unless Path B scope requires it | If generated text exercises them, record output; tokenizer contract already covers Unicode/trailing space/special literals without model decode. |
| N3-17 | Throughput/latency notes | Optional diagnostic | Wall timings of first decode/continuation and cleanup; no benchmark or production speed claim. |
| N3-18 | Logits checksum / cross-run comparison | Mandatory observation; exact bitwise equality optional diagnostic | Store deterministic checksums/first-token IDs; note whether logits were bitwise identical or within a stated tolerance; do not invent a quality/tolerance claim without evidence. |

## 6. Mandatory stop conditions

Stop immediately (no retry) if any of the following occurs:

- admission rejected, effective config beyond policy, residency verification failure, or context/compute bytes exceeding admitted anonymous requirement;
- wrapper timeout or available host memory < 512 MiB or process RSS exceeding 2 GiB above baseline / exceeding admitted allowance + headroom;
- any non-finite logit (NaN/+Inf/-Inf) or sampling/token-ID error;
- provider tokenizer error, vocabulary mismatch, or pure-Rust fallback attempted on target;
- native decode/context/model error, panic/abort, cancellation ambiguity, or inflight/unsynchronized context state at teardown;
- unload report mapping_after nonzero, state not terminated, model/context IDs still present or non-empty unload errors;
- artifact/provider/native state change or leftover target process.

## 7. Success statement and limits

**Minimal N3 success:** all mandatory criteria applicable to the authorized scope pass with no stop-condition breach, no crash, no leftover process and unchanged artifact/provider/native state. The explicit-token path and authorized text-prompt/streaming path demonstrate prompt-decode → finite logits → valid greedy token → continuation-decode progression, fixed-config repeatability, deterministic pre-cancel/error handling and clean service unload/process termination.

**Even on success, this does not establish:** production readiness, model quality, broad numerical determinism, long-context or multi-sequence behavior, throughput, memory stability over long generations, CUDA/GPU capability, or absence of allocator retention beyond process exit. Any promotion of `nemochonk` inference capability to `Supported` in RAMforge must be a separate reviewed decision based on recorded N3 evidence and explicit scope; N4 leaves the inference stage `NotYet`.
