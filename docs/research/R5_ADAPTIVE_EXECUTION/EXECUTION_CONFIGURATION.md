# Executable Configuration

## Fields

`ExecutableConfiguration`:

- schema version, config id;
- model and hardware fingerprints;
- runtime schema;
- backend and device;
- threads and batch threads;
- GPU layers;
- context, batch, microbatch, sequence max;
- KV K/V types;
- load mode and repacking;
- KQV and operator offload;
- flash-attention mode;
- output token budget;
- per-field records.

## Field record

`ConfigField`:

- requested value;
- effective value (filled only after real readback);
- capability class;
- application phase;
- verifiable flag;
- status;
- source;
- note.

Statuses: Requested, Accepted, Applied, Verified, Defaulted, Rejected, Unknown,
Unsupported.

## Capability classification

| Field | Capability | Phase | Observable |
|---|---|---|---|
| backend | supported | model load | runtime/device status |
| device | supported | model load | native placement readback |
| threads | supported | context | effective threads |
| threads_batch | supported | context | effective batch threads |
| gpu_layers | supported | model load | effective GPU layers |
| context | supported | context | context length |
| batch/ubatch | supported | context | effective batch/ubatch |
| sequence_max | supported | context | effective sequence max |
| KV K/V | supported, unobservable | context | no native dtype value |
| load_mode | supported, unobservable | model load | no readback |
| repacking | supported, unobservable | model load | no readback |
| KQV/op offload | supported, unobservable | context | no getter |
| flash attention | supported, unobservable | context | no getter |
| max tokens | supported | generation | bounded by loop |

No unsupported runtime keystroke is invented.

## Identity

`config_id` is a deterministic FNV identity over model, hardware, runtime schema,
backend, device, threads, GPU layers, context, batch, microbatch, sequences, KV
types, load mode, repacking, offload flags, flash attention, output budget and
schema version.

It is intentionally narrower than the whole process state, but broad enough that
different execution behavior cannot silently share evidence.

## Requested versus effective

`from_runtime_plan` populates requested values from the resolved plan and leaves
effective values empty. `reconcile` fills only values actually exposed by the
runtime. Unobservable fields remain `Unknown`; they are never filled from the
request.
