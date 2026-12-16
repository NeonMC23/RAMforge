# R11.4 — forgeCORE expert boundary and static MoE placement

Date: 2026-12-16. This milestone implements the forgeCORE/native side of the
R11.2 contract ([`FORGECORE_EXPERT_STREAMING_CONTRACT.md`](../R11_2_MOE_EXPERT_STREAMING/FORGECORE_EXPERT_STREAMING_CONTRACT.md))
and connects it to RAMforge's resident expert cache. It is a **CPU host static
placement and actual-demand boundary** milestone. It does not implement a
VRAM/device expert tier, device transfer, compute/I/O overlap, or a prefetch
benefit claim.

## 1. What was implemented

### forgeCORE/native (pinned llama.cpp revision unchanged, tracked patch extended)

See forgeCORE
[`docs/EXPERT_BOUNDARY.md`](https://github.com/NeonMC23/forgeCORE/blob/main/docs/EXPERT_BOUNDARY.md)
and
[`patches/llama-model-residency.patch`](https://github.com/NeonMC23/forgeCORE/blob/main/patches/llama-model-residency.patch).

- **Expert tensor classification:** routed `*_exps` vs shared `*_shexp`
  tensors, with layer, dtype, `ne/nb`, slice/stride and bindability facts.
- **Static host-slab binding:** `Context::bind_expert_slices` / `unbind_*` /
  `expert_bindings` validate all requested routed slices before changing state,
  copy bytes into model-owned aligned host slabs, restore default mapping on
  unbind, bump binding generations and reject stale/busy/mismatched requests.
  CPU `MUL_MAT_ID` kernels consume the bound pointer and increment a real
  consume counter. GPU/repacked layouts reject explicitly; shared tensors are
  classified but not bindable.
- **Pre-layer actual routed-expert boundary:** native isolates
  `ffn_moe_topk-<layer>` after it completes, reads the real top-k ids, calls
  `on_demand` before any MoE expert weight node for that layer, and calls
  `on_release` after `ffn_moe_out-<layer>`. Callback failure, Rust panic or user
  cancel aborts graph compute cleanly, invokes release with `Cancelled` for
  active windows, resets the cached graph/scheduler, and reports lifecycle
  counters/events. The scheduling callback's `false` result now returns
  `GGML_STATUS_ABORTED` instead of continuing later splits.

### RAMforge (`expert_boundary.rs`)

- `ExpertBoundaryBridge` owns an `ExpertCacheManager`, `GgufDataSource` and
  shared `SharedMemoryBudget` and implements the ForgeCore demand handler.
- `bind_static_experts(session, layer, experts)` loads selected experts via the
  existing R11.2 host cache window, copies resident segments into native slabs,
  completes the cache window (pins released; native slab owns copy), and returns
  a versioned report with actual binding placement, copied bytes, cache stats
  and budget snapshot. A bind failure cancels/rolls back the window. Native
  slab bytes are reported separately from RAMforge budget bytes.
- Live decode demands call `begin_expert_window` with the actual unique expert
  set from native top-k; successful windows stay pinned until native
  `on_release` completes them, or are cancelled/rolled back on abort/teardown.
- Caller-supplied explicit prefetch hints can still use the R11.2 prefetch
  policy (`prefetch_explicit`); no routing prediction is invented here.
- The ForgeCore adapter forwards expert metadata, handler installation, static
  binding/unbinding, placement/consume readback and lifecycle/event queries.
- **Dependency status update (2026-12-16):** the temporary local `[patch]`
  bridge to `../forgeCORE` was removed after forgeCORE's revision was pushed and
  verified. RAMforge now pins the full immutable forgeCORE revision
  `113d30febbec9542a14460d1033fd71aaea13908` from its Git remote, with no
  sibling checkout required; see
  [`docs/FORGECORE_INTEGRATION.md`](../../FORGECORE_INTEGRATION.md).

## 2. Acceptance coverage

| Contract | Result | Evidence |
|---|---|---|
| E1 static binding | **CPU host coverage** — selected DeepSeek-Coder-V2-Lite routed slices loaded via `ExpertCacheManager`, bound into native host slabs, consumed (`consume_count > 0`), output/logits equal baseline; mismatched shape/type/size/duplicate/stale requests rejected atomically | forgeCORE `tests/expert_boundary.rs`; RAMforge real test |
| E2 pre-layer actual demand | **CPU host coverage** — actual post-top-k ids per layer delivered in order (layers 1..26), matched against independent routing observations; `begin/complete` windows release pins after each layer; failure/cancel abort cleanly | real evidence JSON; deterministic forgeCORE tests |
| E3 static placement controls | **CPU host only** — explicit selected routed expert host slabs; effective placement reported as `host-bound-slab`; shared tensors classified separately; GPU/repacked binding explicitly unsupported | `EXPERT_BOUNDARY.md`; tests |
| E4 completion/cancel/rollback | **CPU host coverage** — window identity/complete/cancel, failure/cancel/panic cleanup, zero active windows after failure, deterministic cancellation via user-eval abort, retry/recovery | forgeCORE `expert_boundary`, `expert_boundary_cancel`; RAMforge unit tests |
| E5 truthful observation | **CPU host coverage** — bound/routed bytes, slice placement, consume count, cache hit/miss/loaded/evicted bytes, native lifecycle counters, separate native-slab bytes; no VRAM claim | evidence JSON; unit tests |
| E6 VRAM expert tier | **Still unsupported/blocked** — no device expert buffer or host↔device transfer exists; no fake GPU residency claim | explicit rejection paths; docs |

## 3. Real DeepSeek-Coder-V2-Lite evidence

Model: `DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf` (10,364,416,768 B),
CPU load with `use_extra_bufts=false`, `MmapNoPrefetch`, 4 threads, cache
capacity 1024 MiB, RAMforge budget 1536 MiB. Raw report:
[`results/deepseek_expert_boundary_static_placement.json`](results/deepseek_expert_boundary_static_placement.json).

Observed facts:

- Model metadata: `deepseek2`, 64 experts / 6 used, 27 layers, 78 routed expert
  tensors (26 MoE layers × gate/up/down) and 78 shared expert tensors; all
  routed tensors bindable on CPU (host-buffer, unre­packed, contiguous).
- Actual-routing order: per token demands arrived for layers 1,2,…,26 (26
  windows, 6 unique experts each), matching the independent baseline routing
  observation sets. Events/stats: 0 failed, 0 active windows after decode.
- Static placement: selected layer-1 experts `[0, 25]`, 12,615,680 native slab
  bytes copied into 6 bindings (`host-bound-slab`); all 6 bindings had
  `consume_count > 0` after decoding token 1. The static-placement cache window
  had 0 hits / 2 misses.
- Baseline vs bound output:
  - token 1 position 0: max abs logit diff `0.0`, greedy token `185` in both;
  - token 2 position 1: max abs logit diff `0.0`, greedy token `185` in both;
  - repeated token 1 after `clear_kv()`: max abs logit diff `0.0`.
  Tolerance is set to `1e-5` for identical CPU kernels/weights; observed diff
  was exactly zero. Bound bytes were proven consumed both by native consume
  counters and by the deterministic tight test where zeroed bound slices change
  output.
- RAMforge cache/lifecycle behavior:
  - token 1: 26 demand windows, 156 expert requests, 2 hits (preloaded static
    layer-1 experts), 154 misses, 880,574,464 B loaded; 0 evictions;
  - token 2: 52 cumulative windows, 14 hits / 298 misses, 1,699,151,872 B
    loaded cumulative, 114 evictions;
  - repeated token 1: 78 cumulative windows, 26 hits / 442 misses, 258
    evictions (1,457,651,712 B evicted), reflecting real LRU pressure at the
    1024 MiB cache cap; all pins released (`active_windows = 0`);
  - failure injection at layer 2: decode failed with the injected message;
    lifecycle showed 1 aborted execution, 1 failed window, 1 completed layer-1
    window, 0 active windows; RAMforge manager active windows 0;
  - recovery with a fresh session (fault cleared): logits diff `0.0`, all
    156 layer windows hit the warm cache, active windows 0;
  - clean unload: 6 bindings removed (generation bumped), bridge close with
    0 active windows, RAMforge budget used bytes `1,089,470,464 -> 0`.
- Elapsed real-model test run: ~9.9 s (warm page cache; not a performance
  benchmark). `physical_bytes_read` matched requested loads through RAMforge's
  data source; page-cache state was not controlled.

## 4. How to reproduce

```sh
# forgeCORE deterministic CPU tests (pinned native patch built)
cd forgeCORE
cargo test -p forge-core --test expert_boundary --locked
cargo test -p forge-core --test expert_boundary_cancel --locked
sh scripts/verify.sh

# RAMforge deterministic bridge tests
cd ../RAMforge
cargo test -p ramforge-runtime --lib expert_boundary

# Real DeepSeek opt-in test (evidence JSON optional)
FORGE_TEST_MODEL=/path/to/DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf \
FORGE_EVIDENCE_OUT=/tmp/deepseek_expert_boundary.json \
cargo test -p ramforge-runtime --test expert_boundary_real -- --ignored --nocapture --test-threads=1
```

## 5. Remaining limits / explicit non-claims

- Static placement is host-slab CPU placement only; no expert movement to/from
  VRAM, no CUDA expert placement validation in this environment (CUDA runtime
  libraries unavailable). The native binding API explicitly rejects non-CPU
  placement and repacked layouts.
- Shared experts are classified and accounted but are not bindable; only
  routed expert tensors bind.
- The layer-boundary callback is synchronous and has no within-layer lookahead;
  no prefetch benefit or overlap is claimed. Only caller-supplied future hints
  can drive R11.2 prefetch.
- The real test focuses on two tokens plus a repeated request, failure recovery
  and clean close; it is not a throughput or full-generation benchmark.
- Dynamic per-layer rebinding during decode is supported by the native
  callback-scoped binding path but the RAMforge bridge this milestone uses
  pre-decode static binding plus per-layer demand/residency windows; dynamic
  replacement policy remains future work.
- DSV4 (tiny fixture) cannot roll back a partial position after abort without
  rollback snapshots; deterministic retry tests abort at position 0. DeepSeek2
  failure recovery was validated with a fresh session.
