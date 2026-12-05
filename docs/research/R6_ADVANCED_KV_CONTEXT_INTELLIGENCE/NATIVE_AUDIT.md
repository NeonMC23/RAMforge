# Native KV Audit (pinned revision)

Native pin: `7fe450e19305b828c199d602c23a8337aaa1f03b`.

R6 did not modify native sources, forgeCORE, or the protected-file set. The
protected diff SHA-256 remained
`d8708f96fda9b0c77f8af5f8e53008481bc5de012ecdba9822a7e06ec5c71d7d`.

## What the pinned runtime exposes

### Context options

`forgeCORE::ContextOptions` exposes:

- `type_k: DType`
- `type_v: DType`
- `flash_attn: FlashAttnType`
- `n_ctx`, `n_batch`, `n_ubatch`, `n_seq_max`, `n_threads`, and
  `n_threads_batch`
- offload controls (`offload_kqv`, `op_offload`)

`ContextOptions::default` uses `F16` for K and V. RAMforge maps every accepted
`KvCacheType` to a `forge_core::DType`; no direct FFI is added to RAMforge.

The pinned native revision has no getter for the effective KV dtype. Forwarding
an option is not proof that the backend kernel used it. RAMforge therefore
records `kv_options_forwarded` separately and does not claim a native dtype
readback. Native allocation size is observed through context buffer breakdown,
which is a stronger signal than the option alone.

### Validation rules in `llama-context.cpp`

The native context constructor enforces:

1. MLA-like architectures and DeepSeek4 require `type_k == type_v`
   (`llama-context.cpp` around lines 4484–4486).
2. A quantized V cache requires flash attention. `AUTO` is promoted to
   `ENABLED`; `DISABLED` fails context creation (around lines 4489–4499).
3. With flash attention, a quantized K or V block width must divide the
   corresponding head dimension for every layer (around lines 4500–4522).
4. Recurrent architectures force F32 KV regardless of the requested fields
   (documented by forgeCORE and verified in the native memory factory).

R6 mirrors these rules in the capability registry, but the native runtime
remains authoritative.

### Allocation and padding

`llama-context.cpp` pads `n_ctx` to a multiple of 256:

```cpp
cparams.n_ctx = GGML_PAD(cparams.n_ctx, 256);
```

When the cache is not unified (the default at the pin):

```cpp
cparams.n_ctx_seq = cparams.n_ctx / cparams.n_seq_max;
cparams.n_ctx_seq = GGML_PAD(cparams.n_ctx_seq, 256);
```

The total cell count is therefore the padded per-sequence count multiplied by
`n_seq_max`, not the requested total. This is why requesting more sequences can
allocate the same total or, after padding, more cells than requested.

`llama-kv-cache.cpp` constructs a 3-D tensor per layer:

```cpp
ggml_new_tensor_3d(ctx, type_k, n_embd_k_gqa, kv_size, n_stream)
ggml_new_tensor_3d(ctx, type_v, n_embd_v_gqa, kv_size, n_stream)
```

with `n_stream = unified ? 1 : n_seq_max`. For standard attention this makes
the K/V byte total proportional to the allocated cell count, which is what R6
models.

`llama-kv-cache.cpp` logs `size_k_bytes()` and `size_v_bytes()` per layer and
the total in MiB. Those are native allocation sizes, not process RSS or peak
memory.

### `state_size` is not residency

`forgeCORE::Context::state_size` is a serialization size: architecture tag plus
live KV cells. Its own documentation states that it is not allocated, resident
or device memory. R6 does not use it as a memory measurement.

## forgeCORE boundary

- `ContextOptions` fields and defaults: `crates/forge-core/src/context.rs`.
- Native option mapping: `context.rs` around the `ContextOptions` → context
  parameters block.
- `Context::state_size`: serialization-only, explicitly documented as
  non-residency.
- `KvCache` in `forge-core/src/kv.rs` is a RAMforge/forgeCORE helper for
  staged history; it is not the native KV allocator.

## RAMforge boundary

- `KvCacheType` is a RAMforge configuration enum.
- `native_kv_type` maps it to `forge_core::DType`; there is no llama.cpp FFI in
  RAMforge.
- `ContextConfig::validate` rejects zero batches, invalid sequence counts,
  ubatch greater than batch, and quantized V with flash explicitly disabled.
- The runtime plan carries requested and effective values; unobservable fields
  stay `None` rather than being invented.

## Consequences for R6

- Format support is model-, backend- and kernel-dependent. Passing a dtype to
  the native context is not enough to claim quality or performance.
- Context budgets must model 256-token padding and sequence partitioning.
- MLA models can have different K and V head dimensions; R6 reads
  `attention.key_length` and `attention.value_length` when present.
- No safe native API exists for dynamic KV relocation or per-layer dynamic KV
  dtype changes. R6 does not claim either.
