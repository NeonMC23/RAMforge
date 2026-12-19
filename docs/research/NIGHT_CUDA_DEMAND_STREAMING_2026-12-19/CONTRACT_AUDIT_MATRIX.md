# NIGHT-CUDA-DEMAND-STREAMING-2026-12-19 — public contract audit matrix

**Observation timestamp:** `2026-12-19T07:52Z` (UTC).  
**RAMforge baseline:** `main` `40f3a29422df865ac798a7335f78c32735f336fa`
(clean; local/public remote match).  
**Pinned forgeCORE revision:** R14
`52dd15a949915c27042aa3f603487ee4bf8dffba` (`native-r1211`, from
`Cargo.toml`/`Cargo.lock`).  
**Latest observed public forgeCORE `main`:**
`98dfd56e73ace4dd47bbe22f1877c5af538b28ca` (public compare
`52dd15a...98dfd56`: 20 commits ahead, 0 behind; no adoption by RAMforge).
Public `main` includes R15/R15.1 safety changes and the
`NIGHT-DYNAMIC-EXPERT-2026-12-19` clarifications/fix `e6ab431`, but **does
not** add callback-scoped CUDA demand-time expert execution. forgeCORE
issue https://github.com/NeonMC23/forgeCORE/issues/2 remains
`OPEN`/Backlog (proposed contract only, not implemented).  
**Method:** read public Rust signatures/docs/tests and the pinned native patch
series; no capability was inferred from API names. Manual validation remains
NOT TESTED.

> **Post-audit public publication and integration update (`2026-12-19T08:22Z`):**
> forgeCORE subsequently published public `main`
> `55166f98327187c45be245c7b734e90555ab2192` (3 commits above `98dfd56`:
> `115aac5` callback-scoped CUDA expert demand + native fallback counters,
> `1be6327` non-owning internal runtime views, `55166f9` docs/evidence). The
> sections below preserve the initial T+30 audit at `52dd15a`/`98dfd56`.
> Section 5 records the verified public contract update and RAMforge adoption.

## 1. Contract matrix

| Capability | Pinned `52dd15a` | Public `98dfd56` | Verified public source / test facts | RAMforge integration implication |
|---|---|---|---|---|
| **Callback-scoped CUDA demand notification** | **Not available** | **Not available** | `Context::set_streaming_expert_demand_handler(Box<dyn StreamingExpertHandler>)` exists in `context/streaming.rs`, but rejects GPU-offloaded models: `llama_model_effective_gpu_layers > 0` returns `StreamingError::Unsupported("streaming expert execution currently supports CPU model placement only")`. `StreamingExpertHandler::on_expert_demand/on_expert_release` receives CPU `ExpertDemandRequest`/release requests only. Public `Context::gpu_expert_*` exposes no callback/handler/observer registration; proposed issue #2 is not implemented. Native patch 0004 installs the CPU eval observer; patch 0010 adds CUDA device-expert pointer tables but no CUDA demand callback or upload hook. | RAMforge cannot install a real CUDA demand observer or trigger CUDA upload/bind from actual post-top-k CUDA routing. Any implementation claiming callback-scoped CUDA demand at this pin would be fabricated or would require private/unpublished APIs. |
| **Expert identity and layer/expert selection** | CPU: yes; CUDA callback: **no** | CPU: yes; CUDA callback: **no** | CPU `ExpertDemandRequest` fields: `execution_generation`, `layer`, raw `selected_experts`, sorted/dedup `unique_experts`, `n_expert_used`, `n_tokens`; CPU handler context is `StreamingExecution<'_>` bound to one synchronous callback. CUDA R12.3 `GpuExpertBufferDescriptor::new(resource_id, resource_generation, tensor_name, layer, expert, n_expert, dtype, shape)` + `Context::gpu_expert_bind_group(tensor_name, resources, expected_binding_generation)` binds a complete tensor group at a quiescent boundary; standalone `GpuExpertStreaming::mul_mat_id_selected` takes explicit ids. | RAMforge's existing `CudaExternalExpertManager` maps tensor/layer/expert to `(resource_id, generation)` and binds a full tensor group for all `n_expert` slices; it cannot react to actual selected experts inside active CUDA decode. Admission validation can reject malformed tensor/layer/expert identity before allocation. |
| **Device-buffer allocation and upload** | Low-level primitives: yes; callback-scoped CUDA upload: **no** | Same | Public `GpuRuntime::allocate_device(device, bytes)`, `GpuBuffer::device_view(offset, len, ReadOnly)`, `allocate_host_pinned`, `create_stream(Transfer)`, `submit_transfer(GpuTransferRequest::between(...))`, `GpuTransfer::query/wait/wait_timeout/cancel`; `GpuExpertStreaming::register_expert_buffer` moves a same-runtime/same-device `GpuBuffer` view into native storage and verifies `direct_pointer_binding_verified` with native patch 0010 procs (`ggml_backend_cuda_buffer_from_expert_ptrs`, `ggml_backend_cuda_buffer_get_expert_ptr`). Public docs say R12.3 uses external device views directly with `copied_bytes = 0` and no hidden CPU/staging fallback. | RAMforge can allocate owner buffers and upload through public transfer APIs at an explicit quiescent boundary (as current manager does, waiting for transfer completion before registration). There is no public contract to perform this upload inside an active-decode callback or to have forgeCORE auto-order upload against attention/MoE execution. |
| **Binding while decode is active** | **Not available as callback-scoped CUDA binding** | **Not available as callback-scoped CUDA binding** | R12.3 docs/contract state external CUDA expert bind/replace is a quiescent-boundary operation; native `llama_context::mutate_stream_resource` (patch 0007) returns `LLAMA_STREAM_BUSY` when `has_inflight_execution()` unless `expert_kind && expert_in_callback` and `active_contexts == inflight_contexts == 1`. The only public installer of an expert observer rejects GPU models (above), and patch 0010 adds no CUDA callback that sets `expert_in_callback` during CUDA MoE execution. Public `ContextGpuExpertStreaming::bind_expert_group` calls native bind directly; no demand-window handle is exposed for CUDA. | Current `CudaExternalExpertManager` is explicitly a quiescent-boundary external group-binding layer, not callback-scoped dynamic execution. Active decode must not be mutated by RAMforge; no overlap or in-decode replacement claim is made. |
| **Synchronization and asynchronous completion** | General GPU runtime async primitives: yes; CUDA demand upload/bind completion: **no** | Same | `GpuStream`, `GpuEvent`, `GpuResourceFence`, `GpuTransfer::{query,wait,wait_timeout,cancel}`, `GpuSyncReport`, `NativeStreamingReleaseCompletion::{query,observation,is_destroyed,wait_timeout}` exist. Streaming release completion is an exact `(resource_id, generation)` local tracker (`Rc<RefCell<...>>`, not `Send`); no CUDA demand-window upload/bind completion token exists. Public streaming contract explicitly lists no asynchronous dense/expert/paged-KV completion/fence/cancellation API; R12.0 streams/transfers are generic primitives. | RAMforge can poll/wait its own H2D transfer and native release completion, and can use targeted waits instead of global device synchronization where supported. It cannot defer or complete a CUDA expert upload/bind tied to a native decode demand window, nor protect an in-flight bind with a published lease. |
| **Resource leases and generation validation** | Partial: generation validation + standalone GPU leases + generic buffer leases; no callback-scoped CUDA execution lease | Same | `NativeStreamingResourceRef { resource_id, resource_generation }`; `GpuExpertStreaming::bind_expert_group(..., expected_binding_generation)` atomically validates group members and stale binding generation; public tests reject stale generation, malformed members, duplicate resource ids and unbound releases without changing previous state. `GpuExpertStreaming::acquire_read_lease/acquire_operation_lease`, `GpuBuffer::lease_read/lease_write`, and `NativeStreamingLease`/`NativeStreamingOperationLease` exist; model-level `Context::gpu_expert_*` exposes bind/unbind/release/completion/observations, not context-level lease acquisition for expert resources. | RAMforge tracks resource id/generation/binding generation and rejects stale expected generations before/at native calls; owner `view_count` is used as an additional quiescent-release guard. A future CUDA demand contract needs an explicit callback-scoped lease/execution token and generation validation across upload→bind→consume→release. |
| **Unbind and deferred release** | Yes at quiescent boundary | Yes; public `e6ab431` also synchronizes consumption counts before unregister | `gpu_expert_unbind_group`, `gpu_expert_release_buffer`, `gpu_expert_release_buffer_with_completion`, `gpu_expert_release_completion`; native `NativeStreamingReleaseState::{Active,ReleaseRequested,Destroyed,Failed}`, `NativeStreamingReleaseObservation` (`outstanding_operations/read_leases/write_leases/retained_references`). At pinned `52dd15a`, `release_expert_buffer*` can unregister before syncing native consumption counters (the `98dfd56` commit `e6ab431` fixes this but is not in RAMforge's pin). | Existing `CudaExternalExpertManager` unbinds before release, retains exact completions for deferred paths, polls/drains, releases budget only after native destruction/owner quiescence, and preserves charges on cleanup failure. RAMforge evidence at pinned `52dd15a` queries observations before release; release-before-observation counter preservation is not claimed at the pin. |
| **Cancellation and failure rollback** | CPU callback: yes; CUDA demand callback: **not available** | Same | R11.8 CPU Rust trampoline rolls back resources registered in a failed/panic demand callback and auto-retires window resources at release; native CPU cancellation invokes release with `Cancelled`. R12.3 `bind_expert_group`/`unbind_expert_group` roll back native binding changes on error; validation rejects before native mutation. Generic `GpuTransfer::cancel` exists. No public CUDA demand callback cancellation/abort hook or in-flight CUDA expert cancellation API exists; R15 adds safety observations/quarantine but not demand execution. | No unsafe substitute: RAMforge must not attempt active-decode cancellation or rollback through private CUDA APIs. Current manager supports validation/budget/allocation/upload/register cleanup on errors and quiescent release; injected-native-failure behavior for a future CUDA demand callback cannot be validated until the contract exists. |
| **Native external-expert consumption counters** | Yes for bound external CUDA resources | Same (plus release sync fix) | `NativeStreamingObservation.consume_count`, `NativeStreamingState.total_consumptions`, `copied_bytes`; `gpu_expert_resources/gpu_expert_state/gpu_expert_resource_observation` synchronize native records. Patch 0010 increments `src0->expert_data[i02].consume_counter` only on the external expert pointer path. Existing RTX 3050 fixture evidence: 15 consumed resources / 30 native consumptions after overwrite, `copied_bytes=0`, GPU parity `0.0`, CPU parity `9.6075e-6`, corrupt logit diff `0.04974506`. | RAMforge can prove native consumption of bound external resources, with zero native copy bytes, but cannot prove they were bound inside an active decode callback because R12.3 binds before decode. |
| **Native model-storage fallback counters** | **Not available (contract v1)** | **Not available (contract v1)** | Public docs state per-slot model-storage fallback occurs when a selected `(tensor, expert)` slot is not externally bound: `consume_count` proves only bound external resources; "there is no fallback counter in contract version 1". Patch 0010's non-external/fallback branch uses `src0->data + i02*nb02` and does not increment a model-storage fallback counter. Model-level partial CUDA groups fall back per slot; standalone `mul_mat_id_selected*` rejects unbound selected experts. | RAMforge cannot report native fallback slot counts; current manager binds all `n_expert` slices per routed tensor for the validated fixture so full external coverage can be asserted structurally, but this is **not** a native fallback counter. A future contract must expose native fallback/coverage observations before RAMforge can report them. |
| **Supported dtypes and hardware guarantees** | F32 `tiny-qwen2moe`/standalone CUDA proof; CPU R11.8 broader host expert evidence | Same CUDA hardware scope | Public R12.3 docs/evidence: hardware validation is F32 tiny-qwen2moe and standalone slices; no quantized/F16/BF16 CUDA external-expert execution parity claim. `GpuExpertBufferDescriptor` accepts `DType`; `prepare_expert_slice` validates layout/length/alignment (128-byte external device alignment), but public hardware evidence is F32 only. RAMforge CPU R11.8 tests executed real `DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M` host expert slices. RAMforge `CudaExternalExpertManager` currently rejects non-F32 before budget/device allocation. | F32 atomic fixture may be tested; F16/BF16/quantized CUDA expert support remains unsupported/unclaimed until explicit public native support and hardware parity evidence. CPU R11.8 DeepSeek Q4_K_M evidence is separate from CUDA dtype support. |

## 2. Cross-check of public revision delta

`GET /repos/NeonMC23/forgeCORE/compare/52dd15a...98dfd56` (observed
`2026-12-19T07:46Z`) reports 20 commits ahead, 0 behind, including R15/R15.1
safety work, roadmap docs, and the four NIGHT-DYNAMIC-EXPERT commits
(`e6ab431`, `a6f0b9e`, `13c05c5`, `98dfd56`). The public `Context::gpu_expert_*`
surface at `98dfd56` adds `gpu_expert_safety_observation` and
`gpu_expert_resource_safety` plus the model-level release counter sync fix;
it adds **no** callback/handler/upload-data-demand API. Public issue #2
remains a proposal only.

## 3. RAMforge/Pinned-API validation facts (not a contract substitute)

- **RTX 3050 `tiny-qwen2moe` F32 quiescent-boundary run** (pinned
  `52dd15a`, RAMforge commit `40f3a29` plus current hardening):
  6 routed tensors / 24 external resources, 30 native consumptions after
  in-place overwrite, 15 consumed resources, `copied_bytes=0`, GPU parity
  `0.0`, CPU parity `9.6075e-6`, overwrite logit diff `0.04974506`,
  bounded replacement `[0,1]`, release budget `12288 -> 10240`, cleanup
  budget `0`, native `live=0/bound=0/destroyed=24`.
- **CPU R11.8 comparison** (prior NIGHT-DYNAMIC-EXPERT evidence, pinned
  `52dd15a`): real DeepSeek-Coder-V2-Lite Q4_K_M callback-scoped host expert
  streaming, 52 windows, 1872 native consumptions, `copied_bytes=0`, baseline
  logit diff `0.0`, budget `284409856 -> 0`. This proves the R11.8 CPU
  callback contract, not a CUDA callback contract.

## 4. Audit verdict

No verified public forgeCORE revision observed during this audit exposes
callback-scoped CUDA demand-time expert upload/binding during active decode.
The safe public API boundary remains:

- R11.8 callback-scoped **CPU host** expert streaming;
- R12.3 **quiescent-boundary** external **CUDA device** expert group
  binding plus generic R12.0/R14 GPU transfer/release primitives;
- no native CUDA demand callback, no callback-scoped CUDA upload/bind
  ordering, no model-storage fallback counters, and F32-only CUDA hardware
  evidence.

Therefore RAMforge must not implement an active-decode CUDA demand adapter
against private or unpublished APIs. It should keep the pin unchanged and
deliver the adapter design plus the concrete forgeCORE contract handoff in
this evidence directory and https://github.com/NeonMC23/RAMforge/issues/10.


## 5. Public contract update — `55166f98327187c45be245c7b734e90555ab2192` (adopted by RAMforge)

After the initial audit, forgeCORE published public `main` at
`55166f98327187c45be245c7b734e90555ab2192` (public compare
`52dd15a...55166f9`: 23 commits ahead, 0 behind; tree
`b553a9d2b781b3328baf583a88a68d48a0f099df`; public branches only `main`;
RAMforge audited exact public source/docs/tests/evidence and rebuilt the
13-patch / 29-file native toolchain). forgeCORE issue #3 final report is the
public handoff. RAMforge updated its pin to this revision and implemented
`cuda_dynamic_expert.rs` + service integration + RTX 3050 validation.

| Capability | `55166f9` verified public contract / evidence | RAMforge integration result |
|---|---|---|
| Callback-scoped CUDA demand notification | **Available:** `GpuExpertDemandHandler` (`on_expert_demand`/`on_expert_release`), `GpuExpertDemandExecution<'_>`, `Context::set_gpu_expert_demand_handler` / `clear_gpu_expert_demand_handler`; GPU-offloaded model + `gpu_expert_streaming_open` required; synchronous decode-thread after `ffn_moe_topk-<layer>` sync, before routed CUDA `MUL_MAT_ID`; Rust lifetime keeps handle callback-scoped; reentrancy/sole-active context enforced; forgeCORE RTX 3050 tests 3/3 passed. | Implemented `DynamicCudaExpertBridge` handler installed by `install_on_session`/`InferenceService`; real 12-window direct test + 10-window service test recorded actual demand. |
| Expert identity and selection | **Available:** existing `ExpertDemandRequest` fields (`execution_generation`, `layer`, `selected_experts`, `unique_experts`, `n_expert_used`, `n_tokens`) delivered on CUDA decode; callback handle binds per tensor group. | RAMforge builds per-layer routed tensor metadata from GGUF descriptors (F32-only validated scope) and selects actual unique experts per demand; no pre-decode full-model bind. |
| Device-buffer allocation/upload | **Available:** `execution.allocate_device_buffer(byte_len)`, `upload_host_bytes(&target, offset, bytes)` -> targeted default-stream H2D + temporary pinned staging, returns `GpuExpertUploadReport`; no global sync; native `copied_bytes=0`; `register_expert_buffer`/`bind_expert_group` inside callback; runtime non-owning internal views fixed in `1be6327`. | RAMforge reserves device budget before allocation and host staging budget before upload; uses callback upload helper only; verifies observation/report; tracks explicit upload bytes/wait; strict 0-copy native accounting. |
| Binding while decode active | **Available:** callback handle `bind_expert_group`/`unbind_expert_group`/`unbind_expert_buffer`/`release_expert_buffer(_with_completion)` accepted for sole active/in-flight context inside native callback; stale/duplicate/invalid rejected atomically; forgeCORE 3/3 hardware tests include atomic replacement/probe cleanup. | Implemented in `on_expert_demand` per window with generation tracking; injected stale binding rejected with zero residue; real parity/corruption evidence proves active-decode bind consumption. |
| Synchronization/completion/leases | **Available:** callback H2D targeted wait (stream_wait_ns in report); `GpuExpertDemandExecution` state/observation/resources/fallback; `release_expert_buffer_with_completion` returns exact `NativeStreamingReleaseCompletion`; deferred release completion query/wait semantics; sole-context/conditional mutation gate. No async SSD→RAM→VRAM overlap or in-flight decode cancellation API is claimed. | RAMforge uses H2D report and exact release completions; explicit owner view-count/lease quiescence, strict release, pending-release list/drain and mandatory buffered balance; no hidden global sync; preserves R12.0 device budget separation. |
| Unbind and deferred release | **Available:** callback handle unbind/release-with-completion; auto trampoline cleanup unbinds/releases callback-window resources on demand error/panic/release completion; public test explicit completion `is_destroyed()==true`, auto cleanup zero residue. | RAMforge explicitly unbinds/releases each resource, finalizes device budget only after completion+dissociation/owner release, retains pending completions if deferred; tests cover normal/budget/post-bind failure/stale cleanup. |
| Cancellation/failure rollback | **Available:** contract reports error/panic in demand rolls back callback-created resources and aborts decode; release callback runs on `Completed`/`Cancelled`; auto-cleanup after handler; release error/panic cleanup; sole-context task `Busy` in forgeCORE test. | RAMforge injected post-bind failure and stale generation roll back cache/native/budgets to zero; release handler implements both outcomes; adapter-specific Cancelled hardware trigger not separately tested (forgeCORE test covers contract safety). |
| Native external consumption counters | **Available:** per-resource `consume_count`, `NativeStreamingState.total_consumptions`, `copied_bytes=0`; native patch 0010/0013; forgeCORE test 27 external consumptions in 28 resources with probe untouched. | RAMforge evidence: 96 callback resources, 78 native consumptions total across 12 windows, every bound completed resource consumed, `native_copied_bytes_total=0`; service 60 consumptions/60 resources. |
| Native model-storage fallback counters | **Available (new):** `EXPERT_FALLBACK_CONTRACT_VERSION=1`, `ExpertFallbackObservation`/`ExpertFallbackTensorObservation`, `Context::expert_fallback_observation`, `GpuExpertDemandExecution::fallback_observation`; native patch 0013 creates tracked slots and counts actual selected model-storage fallback; forgeCORE partial test 13 fallback/6656 bytes then 25 cumulative, full binding 0. | RAMforge evidence: full binding fallback `0/0`, partial binding (`max_experts_per_tensor=1`) fallback **9/4608** with per-tensor byte arithmetic and 6 bound external consumptions; subsequent full binding kept fallback unchanged while external consumption increased. |
| Supported dtypes/hardware | **F32 RTX 3050 `tiny-qwen2moe`** hardware-validated for CUDA callback demand (forgeCORE tests 3/3 plus R12.3 4/4); F16/BF16/quantized callback CUDA explicitly unclaimed (descriptor validator supports set but no hardware proof). | RAMforge rejects non-F32 routed metadata before budget/device work; hardware evidence limited to F32 tiny fixture; CPU R11.8 DeepSeek Q4_K_M real regression on new pin passed (3/3). |

**Revised verdict:** The public `55166f9` contract is sufficient for a bounded,
safe RAMforge callback-scoped CUDA demand integration in the validated F32
`tiny-qwen2moe` scope. Remaining gaps/non-goals (non-fixture F32 real-model
validation, F16/BF16/quantized CUDA callback, async SSD→RAM→VRAM overlap,
in-flight cancellation, performance) remain separate; no claim beyond tested
scope.
