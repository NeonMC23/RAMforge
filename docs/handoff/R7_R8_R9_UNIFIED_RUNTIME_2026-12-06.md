# R7–R9 Unified Runtime Handoff

Date: 2026-12-06
Repository: RAMforge
Starting R6.1 HEAD: `1c71976`
Implementation commit: `6f36980`
Documentation commit: this commit

## 1. Executive summary

R7, R8 and R9 were implemented as one integrated runtime layer:

- R7: real request lifecycle, deterministic scheduling policies, bounded
  admission, independent batched generation, EOS/stop-token isolation,
  partial-failure isolation, deadlines, observability and persistence.
- R8: unified resource/tier model, capability contracts, explainable residency
  planner, transition ledger, pressure eviction eligibility, MoE advice and real
  pinned/pageable transfer measurements.
- R9: GGUF working-set intelligence, oversized placement planning, bounded
  concurrent read pipeline, physical/logical I/O separation, staged-layer
  execution and persistence.

The unified planner connects batch admission, residency and I/O planning.
`schedule run` executes real batched requests through forgeCORE and records
scheduler, staging and runtime evidence.

Genuinely unsupported capabilities remain explicit:

- no dynamic weight/layer/KV/expert movement;
- no controlled CPU out-of-core layer streaming through the current ForgeCore
  path;
- no request pause/resume or native preemption;
- no production daemon or continuous batching scheduler;
- no Vulkan validation.

## 2. Starting repository state

| Repository | HEAD | Branch | State |
|---|---|---|---|
| `forge` | `1ff9cda` | main | pre-existing uncommitted RAMforge subtree state |
| `RAMforge` | `1c71976` | main | clean |
| `forgeCORE` | `a58f8d7` | main | clean |
| native | `7fe450e` | — | 12 protected modifications |

Protected diff SHA-256:
`d8708f96fda9b0c77f8af5f8e53008481bc5de012ecdba9822a7e06ec5c71d7d`.

No native, forgeCORE, driver, firmware, kernel, boot or partition changes were
made.

## 3. R7 results

### Implemented

- State machine: created, validated, queued, eligible, selected, preparing,
  prefilling, decoding, completed, cancelled, failed, expired.
- Policies: FIFO, priority, fair-share, shortest-first, deadline, throughput,
  latency, balanced.
- Aging and served-count fairness.
- Bounded queue and batch formation.
- Dual host/VRAM admission with headroom, per-request KV estimates and
  reservation release.
- Independent batched generation:
  - batched prefill when prompts fit `n_batch`;
  - sequential prefill fallback with batched decode;
  - independent sampler and seeded RNG per request;
  - per-request max tokens, EOS, stop tokens and context limit.
- Partial failure: one request can fail without failing the rest of its batch.
- Deadline expiration and cancellation API.
- `schedule run` CLI with simple prompts or heterogeneous JSON requests.
- Bounded persistence in `runtime.scheduler_runs`.

### Measured CPU scheduler result

Qwen2.5-1.5B, four requests, eight generated tokens each, context 512:

| Mode | Batches | Prefill median | Decode median | Total median |
|---|---:|---:|---:|---:|
| sequential (`max-batch-requests=1`) | 4 | 152.8 ms | 704.3 ms | 857.1 ms |
| one batch | 1 | 124.7 ms | 251.2 ms | 375.9 ms |

About 2.3× end-to-end in this bounded workload. The benefit is mainly decode.

CUDA, four requests, eight tokens: one batch, prefill 68.7 ms, decode 116.3 ms.

### Behavioral evidence

- Priority batches: `[2,3]`, `[4,1]`, `[5]` for priorities 10/5/1/0/0.
- Per-request max lengths: 4, 6, 3, 4, 5 tokens honored.
- Stop token: generation stopped with reason `stop` after emitting the token.
- Partial failure: a 401-token prompt was rejected for a 256-token per-sequence
  context while the other request completed.
- Deadline 0 expired while the other request completed.
- 1 MiB host budget rejected admission; no batch was executed.
- Low-memory run failed pending requests explicitly instead of leaving the queue
  silently stuck.

### R7 limitations

- No production daemon.
- No continuous batching from later arrivals during execution.
- No native preemption/pause-resume.
- Cancellation is available in the scheduler API, not during an in-flight
  synchronous CLI decode.
- Sampling supports greedy, temperature, top-k and top-p; min-p and repetition
  penalties are absent.
- Fair-share is served-count plus aging, not a full historical share model.

## 4. R8 results

### Implemented

- Unified resource model across weights, layers, tensors, KV, prefix state,
  experts, scratch, staging and I/O buffers.
- Explicit tiers: VRAM, host RAM, pinned host, page cache, storage.
- Capability contracts for static placement, KV placement, page release,
  staging, transfers, unsupported dynamic movement and conditional prefix
  state.
- Residency planner with min-latency, max-throughput, min-memory,
  min-transfer, max-feasibility and balanced objectives.
- Pressure eviction only for inactive, unpinned, reconstructable
  scratch/staging/prefix resources.
- Transition ledger with begin, complete, fail and cancel.
- MoE residency advice from existing structural/routing evidence; explicitly
  non-executable at the pin.
- Real pinned/pageable transfer benchmark through forge-staging.
- `residency capabilities|plan|moe|transfer` CLI.
- Bounded persistence in `runtime.residency_runs`.

### Measured transfer

RTX 3050, 64 MiB, 3 iterations, both directions:

| Host memory | Effective bandwidth | Verified |
|---|---:|---|
| pinned | 12.77 GB/s | yes |
| pageable | 9.85 GB/s | yes |

Each transfer writes a deterministic pattern, performs H2D and D2H, waits,
reads the destination back and verifies byte equality. The transition ledger
records a successful resident transition.

### Residency plan evidence

Qwen2.5-1.5B, 8 GiB host, 2 GiB VRAM, 10 layers: ten layer resources were
planned for static load-time VRAM placement; persistent weights and active KV
were kept on host. Reasons and confidence are recorded per decision.

### MoE

DeepSeek-Coder-V2-Lite: 64 experts, 6 used/token. Advice reports capacity and
hit-rate evidence, with `executable=false`, blocker “dynamic expert movement is
unsupported by the pinned native API”.

### R8 limitations

- No dynamic weight/layer/KV/expert movement.
- Prefix serialization exists but no persistent retention/eviction manager is
  claimed.
- Transfer microbenchmark is not end-to-end inference throughput.
- Page release remains advisory; RSS reduction is not proven.
- Residency planning is analytical; native allocation remains authoritative.

## 5. R9 results

### Implemented

- GGUF working-set derivation with per-layer tensor bytes and persistent bytes.
- Storage descriptor and bounded I/O plan.
- Oversized strategy planner: host resident, GPU resident, static hybrid,
  controlled streaming (only when supported), mmap demand paging, infeasible.
- Real read pipeline: bounded workers, positional reads, sync-channel
  backpressure, short-read/error detection,/proc/self/io physical read bytes.
- Staged-layer execution in `schedule run` via the existing forgeCore staging
  path.
- `io bench|plan|history` CLI.
- Bounded persistence in `runtime.io_runs`.

### Measured I/O

Warm/cache-served, Qwen2.5-1.5B:

| Queue | Throughput | Physical read bytes |
|---:|---:|---:|
| 1 | 7.75 GB/s | 0 |
| 4 | 10.07 GB/s | 0 |

Cold/physical, Qwen2.5-Coder-32B, distinct 512 MiB ranges:

| Queue | Offset | Throughput | Physical read bytes |
|---:|---|---:|---:|
| 1 | 0 | 3.05 GB/s | 533 MB |
| 4 | 2 GiB | 3.13 GB/s | 537 MB |
| 1 | 4 GiB | 2.80 GB/s | 542 MB |
| 4 | 6 GiB | 3.10 GB/s | 537 MB |

Cold concurrency gave a modest gain; cache-served reads gave a larger gain. The
benchmark does not evict caches and labels cache state from physical reads.

### Oversized plans

- Qwen2.5-7B, 8 GiB host / 2 GiB VRAM: fully resident host (~4.97 GB working
  set); static hybrid infeasible because VRAM needed ~2.18 GB against 2 GiB.
- Qwen2.5-Coder-32B, 8 GiB host / 3 GiB VRAM: selected mmap demand paging.
  Explicit warning: VM demand paging is not controlled streaming.

### Real staged layers

CUDA, `--gpu-layers 5 --staged-layers 6,7 --staged-budget 512MiB`:
resident layers `[6,7]`, 52,683,264 bytes, 2 staging allocations, 2 graph
rebuilds, transfer/compute overlap false.

### R9 limitations

- No controlled CPU out-of-core streaming through ForgeCore.
- 32B model was planned but not loaded.
- Read pipeline is a bounded read primitive, not an execution pipeline with
  compute overlap.
- No cache eviction/control, expert I/O or Vulkan validation.
- Staged layers are static and bounded by the existing staging engine.

## 6. Unified integration

`UnifiedPlanner` produces one plan containing:

- selected batch and deferred reasons;
- admission snapshot with peak host/VRAM reservations;
- residency decisions and tier projections;
- I/O pipeline plan;
- quality readiness;
- explanations and limitations.

`schedule run` uses the unified planner for every batch, executes through
forgeCORE, records scheduler and staged-layer evidence, and releases admission
reservations on completion.

Shared accounting:

- R6.1 KV estimates feed per-request admission;
- R8 resources include active KV so it is never an eviction candidate;
- R9 working set uses the same model/KV/scratch accounting;
- quality gating is re-checked before any reduced-precision schedule;
- persistence is one versioned store with bounded domains.

## 7. Performance evidence

Raw files:

- `docs/research/R7_MULTI_SEQUENCE_CONTEXT_ORCHESTRATION/results/`
- `docs/research/R8_ADAPTIVE_MEMORY_RESIDENCY/results/`
- `docs/research/R9_OVERSIZED_MODEL_IO/results/`

Methodology: local models only, explicit context/batch/generation budgets,
warmup where generation is measured, multiple repetitions for CPU scheduler
comparison, distinct file offsets for cold I/O, physical read accounting from
`/proc/self/io`.

No performance result is extrapolated to all models, backends or workloads.

## 8. Quality evidence

R6.1 quality gating is preserved unchanged. The scheduler refuses a
reduced-precision execution before batching when complete matching evidence is
absent. No quality threshold was relaxed to make the scheduler appear more
capable.

The scheduler benchmark uses F16 reference KV. It does not claim quality
equivalence for reduced-precision runs.

## 9. Test results

```text
cargo test --workspace
935 passed; 0 failed; 54 ignored
```

Ignored real tests run explicitly and passed:

- `kv_sequences_real`: batched/sequential/reverse agreement.
- `runtime_real`: scheduler batch execution and bounded I/O pipeline.

## 10. Repository changes

Implementation commit `6f36980` plus this documentation commit. RAMforge only.
Final push status is verified at handoff close.

Added:

- `crates/ramforge-runtime/src/runtime_intel/`
- `crates/ramforge-runtime/tests/runtime_intel.rs`
- `crates/ramforge-cli/tests/runtime_real.rs`
- R7/R8/R9 research dossiers and raw results
- this handoff

Modified:

- CLI command surface and scheduler execution
- `sampling.rs` for caller-owned seeded RNG
- `forgecore.rs` for explicit sequence decode, batched decode and per-sequence
  context
- `inference_service.rs` for independent batched generation
- `profiling.rs` and onboarding merge for the runtime evidence domain

## 11. Known limitations and risks

- No production scheduler daemon or continuous batching.
- No dynamic residency movement.
- No controlled CPU out-of-core execution.
- No request preemption.
- Transfer benchmark and I/O benchmark are primitives, not full inference
  pipelines.
- Admission estimates can be wrong; native allocation is authoritative.
- CUDA staged-layer validation used one model and bounded runs.
- No Vulkan or multi-GPU R7-R9 validation.
- The 7B model was planned, not executed in this campaign.
- The 32B model was planned and read for I/O, not loaded for inference.

## 12. Correction campaign backlog

Priority:

1. Validate scheduler under longer runs, more prompts, EOS-heavy generations
   and mixed CUDA/CPU pressure.
2. Add in-flight cancellation/preemption only if a safe native contract exists.
3. Add dual host+VRAM budget constraints to `io plan` and `residency plan`.
4. Add real MoE model execution/routing validation if a suitable local model is
   loaded.
5. Validate Vulkan and multi-GPU scheduling/residency.
6. Evaluate whether legacy CPU layer streaming can be safely integrated with
   ForgeCore/R7 without creating a second execution stack.
7. Add end-to-end staged-layer performance comparisons with quality gates.
8. Expand I/O tests to failure injection (truncated file, concurrent truncation,
   permissions) without destructive actions.

## 13. R10 readiness

Mature foundations:

- explicit request lifecycle and deterministic policies;
- batch/admission accounting;
- native batched generation with independent sampling;
- capability-aware residency contracts;
- real staging transfer primitives;
- working-set and I/O planning;
- unified planning interface and persistence.

Not mature enough for R10:

- controlled CPU out-of-core execution;
- dynamic residency movement;
- production scheduling/preemption;
- expert transfer;
- broad backend validation;
- dual-budget enforcement across every command.

R10 should not begin until this backlog is corrected and stabilized.
