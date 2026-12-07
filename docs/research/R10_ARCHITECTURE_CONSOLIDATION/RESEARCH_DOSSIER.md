# R10 Research Dossier

Access date for all URLs: **2026-12-07**. This dossier separates primary
sources, vendor claims and RAMforge proposals. No external code was copied into
RAMforge during this campaign.

## 1. Research method and licensing rules

- Prefer papers, official documentation, and inspected source over blog posts.
- Record the license before proposing code reuse.
- RAMforge is `MIT OR Apache-2.0`. Apache-2.0 and MIT sources are compatible
  for incorporation **with notices**, but this campaign copies no code.
- A design idea can be adopted without copying an implementation.
- Vendor benchmarks are labelled as reported, not validated.

## 2. Primary sources

### 2.1 Iteration-level scheduling and continuous batching

**Orca — OSDI '22**
Gyeong-In Yu et al., "Orca: A Distributed Serving System for Transformer-Based
Generative Models", USENIX OSDI 2022.
<https://www.usenix.org/conference/osdi22/presentation/yu>

Finding: iteration-level scheduling schedules one model iteration at a time;
requests can leave and join between iterations; selective batching applies
batching only to selected operations. Reported 36.9× throughput improvement
over FasterTransformer at equal latency.

Adoptability: **high as a scheduling concept**. RAMforge already decodes
batches through `Context::decode`; the missing piece is rebuilding the batch
per iteration and managing a running set. No native change required.

**vLLM V1 scheduler source**
<https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/v1/core/sched/scheduler.py>
License: Apache-2.0 (GitHub license API).

Inspected behavior:

- scheduling unit is “tokens to compute this step per request”, not a request;
- running requests are scheduled first against a token budget;
- waiting requests are admitted when budget and KV blocks allow;
- preemption is used under KV pressure;
- chunked prefill, prefix caching, speculative decoding and KV connectors share
  the same token-budget loop.

Adoptability: **high as a token-budget scheduling pattern**; the Python/CUDA
implementation is not portable to RAMforge's Rust/llama.cpp boundary.

**PagedAttention / vLLM — SOSP '23**
Woosuk Kwon et al., arXiv:2309.06180.
<https://arxiv.org/abs/2309.06180>

Finding: KV cache is managed in blocks with near-zero waste and sharing.
The gain depends on a custom attention kernel and a block table.

Adoptability: **design only in R10**. RAMforge's pinned KV cache is a native
contiguous/split cache; there is no native paged-KV block table. Implementing
PagedAttention would be a native/kernel project, not a runtime orchestration
task. R10 can adopt logical block accounting and eviction *policy* without
claiming paged attention.

**SGLang / RadixAttention**
Lianmin Zheng et al., arXiv:2312.07104.
<https://arxiv.org/abs/2312.07104>

Finding: prefix reuse via a radix tree over KV cache, structured program
execution, compressed FSM decoding.

Adoptability: **medium**. RAMforge has prefix-state export/import and KV
sequence copy; a radix-like prefix index is possible at the orchestration
layer, but sharing across requests needs native KV ownership guarantees. R10
should keep prefix reuse as a scoped objective, not a baseline assumption.

**Sarathi-Serve**
Amey Agrawal et al., arXiv:2403.02310.
<https://arxiv.org/abs/2403.02310>

Finding: chunked prefills split long prompts into near-equal chunks and create
stall-free schedules without pausing ongoing decodes; uniform batches reduce
pipeline bubbles.

Adoptability: **medium-term**. Chunked prefill requires the ability to decode
a prefix chunk without sampling and to resume; the native batch API supports
arbitrary positions, but RAMforge's R7 runner must be redesigned around a
running set. It is a natural R10-E follow-up after iteration-level batching.

### 2.2 KV lifecycle and memory management

**llama.cpp at the pinned revision**
Local: `/home/neon/Documents/CODE LOCAL/forge/native/src`
License: MIT (GitHub license API).

Inspected:

- `llama_memory_seq_rm/cp/keep/clear` and `llama_memory_seq_add/div` exist;
- the abort callback exists (`llama_set_abort_callback`) but is **CPU-only**;
- an aborted ubatch removes memory entries from the aborted position onward
  (`src/llama-context.cpp:1955`);
- batch construction supports multiple sequences per token but has no
  add/remove-in-flight API; a new batch is built per decode call;
- split modes `none/layer/row/tensor` exist, with tensor marked experimental;
- static MoE offload exists as tensor buffer overrides in `common/arg.cpp`.

Implication: iteration-level batching and boundary-safe KV removal are feasible
without native edits. Mid-graph mutation is not. In-flight CUDA abort requires
new native code.

**MLC-LLM**
<https://llm.mlc.ai/docs/>
License: Apache-2.0 (GitHub license API).

Finding: a compiler-based deployment stack with paged KV and platform-specific
code generation.

Adoptability: **low for direct integration**. It validates compilation and
paged KV as a product direction, but RAMforge cannot replace its native
substrate with TVM without abandoning the forgeCORE boundary.

### 2.3 MoE and hierarchical memory

**Colibri**
<https://github.com/JustVugg/colibri>
License: Apache-2.0 (GitHub license API).

Reported design: pure-C engines, dense/shared weights resident, routed experts
streamed from disk, per-layer expert caches, prefetch/loader pools, optional
GPU expert tier, O_DIRECT experiments, multi-SSD mirroring. The README reports
Qwen3.8-Flash-Next UD-IQ2_XS (~80 GB) at 7.5–8.2 tok/s on CPU with 32–96
experts per layer, and 55.8–56.6 tok/s with CUDA on the vendor's machine.

Adoptability: **design inspiration only**. Colibri is a separate engine with
its own model loaders and kernels; it does not run through llama.cpp/forgeCORE.
Its claims are vendor-reported and not independently reproduced here. It does
prove that expert streaming is a viable architecture class.

**KTransformers**
<https://github.com/kvcache-ai/ktransformers>
License: Apache-2.0 (GitHub license API).
Paper: KTransformers, ACM SIGOPS SOSP 2025 (DOI 10.1145/3731569.3764843).

Finding: CPU-GPU heterogeneous MoE inference with hot experts on GPU and cold
experts on CPU, AMX/AVX kernels, NUMA-aware placement; later versions add
expert scheduling and multi-concurrency.

Adoptability: **medium as a placement reference**, low as code. It depends on
its own kernels and expert layout. RAMforge cannot match its CPU kernel
performance without a kernel project, and the pin exposes no expert movement.

**llama.cpp static MoE offload**
Local `common/arg.cpp` and `tools/cli/README.md`; upstream documentation
<https://github.com/ggml-org/llama.cpp/blob/master/docs/multi-gpu.md>.
License: MIT.

Behavior: `--cpu-moe` / `--n-cpu-moe N` keep expert tensors on CPU by adding
tensor buffer overrides. This is static load-time placement. It is not dynamic
expert caching or movement.

Adoptability: **high for a static MoE placement objective**, provided forgeCORE
exposes tensor buffer overrides. It cannot support paging experts per token.

**DeepSeek-V3 technical report**
arXiv:2412.19437.
<https://arxiv.org/abs/2412.19437>

Finding: large-scale MoE with MLA attention, auxiliary-loss-free load balancing,
and expert parallelism. Useful for understanding expert sizing and routing, not
as a drop-in runtime design.

### 2.4 Multi-GPU and heterogeneous execution

**llama.cpp multi-GPU guide**
<https://github.com/ggml-org/llama.cpp/blob/master/docs/multi-gpu.md>
License: MIT.

Finding:

- `layer` split is pipeline parallelism and is the default/compatible mode;
- `tensor` split is experimental, needs flash attention, rejects quantized KV,
  and is not implemented for many architectures (including many MoE/hybrids);
- `row` is deprecated;
- NCCL is build-time; P2P is opt-in and may crash or corrupt outputs on some
  boards/IOMMU configurations.

Adoptability: **static layer split is executable** through forgeCORE
`ModelOptions`; tensor split must remain experimental and hardware-gated.

**ExLlamaV3**
<https://github.com/turboderp-org/exllamav3>
License: MIT (GitHub license API).

Reported: EXL3 quantization, continuous dynamic batching, flexible
tensor/expert parallelism, CPU offload for large MoE models, 2–8 bit cache.
Some architectures (Qwen3-Next/Qwen3.5) do not support tensor/expert
parallelism.

Adoptability: **architecture reference only**. It is a CUDA/PyTorch/Triton
stack with its own quantization format; not compatible with the GGUF/forgeCORE
boundary.

**CUDA Runtime API — stream synchronization**
<https://docs.nvidia.com/cuda/cuda-runtime-api/stream-sync-behavior.html>

Finding: the legacy default stream implicitly synchronizes with other blocking
streams; non-blocking streams avoid that. Stream/event semantics are required
to prove overlap.

Adoptability: **necessary correctness reference** for any H2D/D2H overlap
objective. RAMforge must record stream/event identity and wait evidence, not
infer overlap from asynchronous API calls.

### 2.5 Storage, page cache and direct I/O

**Linux `open(2)` manual**
<https://man7.org/linux/man-pages/man2/open.2.html>

Finding: `O_DIRECT` tries to minimize cache effects but “in general this will
degrade performance”; it has alignment restrictions that vary by filesystem;
applications should avoid mixing `O_DIRECT` and normal I/O or `mmap` on the same
file. Page cache and kernel readahead are kernel-owned.

Adoptability: **high as a measurement discipline**. R10 must keep buffered,
mmap, prefetch, readahead and direct I/O as distinct mechanisms. It must not
equate a page-cache hit with controlled streaming.

**`io_uring` / `io_submit`**
Local man pages: `io_uring_setup(2)`, `io_submit(2)`.
Adoptability: **deferred**. Async I/O could improve pipelines, but adding a new
I/O backend requires a Linux/version/compatibility matrix and a measured
benefit. The current bounded `pread` pipeline is simpler and already measured.

### 2.6 Planning, arbitration and resource control

**Kubernetes Scheduling Framework**
<https://kubernetes.io/docs/concepts/scheduling-eviction/scheduling-framework/>
Documentation license: CC BY 4.0; code Apache-2.0.

Finding: a lightweight core with plugin extension points:
`PreEnqueue → QueueSort → PreFilter → Filter → PostFilter → PreScore → Score →
NormalizeScore → Reserve → Permit → PreBind → Bind → PostBind`. The scheduling
cycle is serial; the binding cycle may run concurrently. `Reserve`/`Unreserve`
exist to avoid races; `Permit` can approve, deny or wait with timeout.

Adoptability: **high as the structural pattern** for the hybrid planner. It
supports specialized planners without a monolithic optimizer and gives explicit
places for feasibility, scoring, reservation and commit.

**Borg, Omega, and Kubernetes**
ACM Queue, 2016.
<https://queue.acm.org/detail.cfm?id=2898444>

Finding: two-level scheduling and optimistic concurrency with a shared state
model; different systems trade centralized arbitration against parallelism.

Adoptability: **high as rationale** for “specialized planners propose, global
planner arbitrates”. It supports neither a free-for-all nor one opaque global
optimizer.

**RFC 5681 — TCP Congestion Control**
<https://www.rfc-editor.org/rfc/rfc5681.html>

Finding: additive increase / multiplicative decrease, slow start, restart after
idle. Useful as a stability analogy for adaptation: increase cautiously, back
off sharply on failure, and do not burst after idleness.

Adoptability: **conceptual**. R10 self-optimization needs hysteresis, cooldowns
and failure backoff, not literal TCP.

**Conformal prediction**
Angelopoulos and Bates, arXiv:2107.07511.
<https://arxiv.org/abs/2107.07511>

Finding: distribution-free prediction intervals with finite-sample coverage
under exchangeability; extensions exist for distribution shift and abstention.

Adoptability: **medium**. RAMforge can calibrate intervals and abstention
thresholds from local evidence, but must state the exchangeability assumption
and invalidate under hardware/model/backend changes. It must not claim
guarantees it cannot test.

## 3. Concepts considered and rejected for R10

| Concept | Why not R10 |
|---|---|
| Copying vLLM/SGLang scheduler code | Python/CUDA stack, different KV/attention kernels; incompatible with the Rust/forgeCORE boundary |
| PagedAttention implementation | Needs native paged KV and custom attention kernels; the pin has no block table |
| Tensor-parallel multi-GPU as a default | Experimental in llama.cpp; not implemented for many MoE/hybrid architectures; no local multi-GPU hardware |
| Generic ML predictor for runtime decisions | No justified dataset, baseline or validation protocol; R2's evidence-based predictor is sufficient |
| Dynamic expert paging | No native expert movement API at the pin |
| Copying Colibri/KTransformers engines | Separate runtimes/kernels; licensing is compatible, but architecture is not |
| Treating page-cache hits as streaming | Mechanically false; R9 explicitly separates these |

## 4. Research conclusions that shape the R10 roadmap

1. **Iteration-level scheduling is the highest-confidence dynamic capability.**
   It follows Orca/vLLM, maps to the existing `llama_decode` boundary, and does
   not require native changes.
2. **Boundary-safe cancellation is CPU-only and not exposed by forgeCORE.**
   The native callback exists, but in-flight CUDA interruption requires new
   native code. R10 must not claim it.
3. **KV sequence removal is already available.** Completed/cancelled sequences
   can be removed at iteration boundaries; GPU calls need synchronization.
4. **Global planning should use plugin phases and reservations**, following the
   Kubernetes pattern, not a monolithic optimizer.
5. **Static placement is the only multi-GPU/MoE capability that can be made
   executable soon.** Dynamic placement/migration remains blocked.
6. **Storage claims require mechanism labels.** O_DIRECT, mmap, page cache,
   readahead and prefetch are not interchangeable.
7. **Self-optimization must be bounded and reversible.** Use hysteresis,
   cooldowns, quality gates and explicit authorization for persistent changes.
8. **Prediction must abstain.** Conformal-style intervals and compatibility
   invalidation are more trustworthy than a new opaque model.
9. **Staging is not a general overlap contract.** It is whole-layer, CUDA-only,
   boundary-committed, and the native state explicitly reports no
   transfer/compute overlap support.
