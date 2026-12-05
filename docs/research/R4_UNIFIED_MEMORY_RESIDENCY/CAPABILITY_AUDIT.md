# Capability Audit: Execution Substrate and Movement

## forgeCORE public capabilities used

| Capability | API | Backend scope | R4 use |
|---|---|---|---|
| Enumerate devices | `forge_core::device::enumerate_devices` | registered backends | device selection |
| Device capabilities | `DeviceInfo::caps`, `supports_host_buffer`, `supports_buffer_from_host_ptr`, `supports_mmap`, `supports_mlock` | backend-reported | capability context |
| Allocate buffer | `BufferType::alloc_buffer` | backend | transfer tensor allocation |
| Host→device | `Tensor::upload_bytes` / `from_bytes` | backend | measured transfer |
| Device→host | `Tensor::to_bytes` | backend | measured transfer/readback |
| Tensor-to-tensor | `Tensor::copy_into` | backend | not used for weight movement |
| Model memory breakdown | `ForgeCoreModel::memory_breakdown` | loaded model | snapshot |
| Context memory breakdown | `ForgeCoreSession::memory_breakdown` | loaded context | KV/compute snapshot |
| Tensor storage ownership | `ForgeCoreModel::tensor_storage` | loaded model | weights by tier/device |
| Tensor page sample/release/prefetch | `sample_tensor_pages`, `release_tensor_pages`, `prefetch_tensor_pages` | file-backed model | supported residency operations |
| Mapping residency | `page_residency::model_mapping_residency` | Linux smaps | mapped/resident/PSS |
| Pinned/staging | `host_staging`, `PinnedPool` | CPU/host path | capability evidence |

## Native movement boundaries

| Operation | Classification | Evidence |
|---|---|---|
| Choose GPU layer count | **Supported, requires reload** | model placement is selected at load; `RuntimePlan`/native model options |
| KV offload / op offload | **Supported, requires context restart** | context creation options |
| Page prefetch/release | **Supported** | forgeCORE tensor page APIs |
| Host-pinned staging | **Supported** | host staging and pinned pool |
| Raw H2D/D2H tensor transfer | **Supported** | `Tensor::upload_bytes`/`to_bytes`, validated by readback |
| Dynamic whole-model move | **Unsupported** | no API to relocate loaded weights between devices |
| Dynamic layer move | **Unsupported** | placement fixed at model load |
| Dynamic KV move | **Unsupported** | no KV relocation API; context placement fixed |
| Expert-granular move | **Unsupported** | page API is tensor-granular; routing known after top-k |
| Storage-backed mmap | **Supported with caveats** | mmap exists; pages are not guaranteed resident and streaming performance is not implied |

## Why no fake transfer

A transfer is only reported when:

1. a forgeCORE tensor was allocated;
2. bytes were uploaded/downloaded;
3. backend synchronization completed;
4. readback matched the source data;
5. the measurement records device, size, iterations and limitations.

The `memory transfer-bench` command does exactly this. It does **not** move model
weights, and it does not claim compute/transfer overlap.

## MoE boundary

Existing `moe_routing` establishes:

- structural expert layout from GGUF tensor names/bytes;
- optional CPU routing observation;
- frequency/LRU simulations;
- an advisory hot-expert policy with `executable = false`;
- blocker: the native page API accepts whole tensor indices, while routing is
  known only after the top-k tensor is produced.

R4 therefore implements working-set analysis and cost estimates, not physical
expert movement.

## Snapshot boundaries

- Native breakdown is not a process-wide GPU measurement.
- Native tensor storage is ownership metadata, not proof of residency.
- Process PSS includes mapped/device-independent host pages but not VRAM.
- Device free memory is point-in-time and may include other processes.
- CPU repack overhead is not exposed as a distinct native category in the
  snapshot; it appears in unaccounted host memory.

## Conclusion

R4 implements real memory observation, estimation, planning, page operations and
raw transfer measurement. It deliberately does not implement dynamic weight,
KV or expert relocation because the pinned substrate does not expose a safe API.
