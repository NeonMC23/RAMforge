# Limitations

R6 is deliberately bounded. The following are not supported, not measured, or
not generalizable.

## No dynamic movement

R6 does not move weights, layers, KV blocks or experts at runtime. It does not
change KV dtype per layer or per request after context creation. R4 established
that no safe native API exists for these operations at the pin. R6 only selects
a configuration before context creation and measures what the runtime did.

## Format support is empirical

The capability matrix describes what the pinned runtime can accept in principle.
It does not prove that a specific backend kernel is correct or fast. CUDA Q8_0
passed allocation and failed short-output quality on this machine; CPU Q8_0
passed both. Format admission therefore depends on measured evidence for the
exact model, hardware, backend, context and settings.

## Quality evidence is narrow

- Greedy decoding only.
- Short output budgets (32 tokens in most comparisons).
- One prompt family per comparison.
- Token agreement, edit similarity and lexical text similarity.
- No semantic correctness, task accuracy, multilingual or long-form evaluation.

A passing comparison is evidence of output stability under those conditions,
not proof that the format is universally safe. A regression is treated as a
block for that scope, not as a claim that the format can never work.

## Sequence and padding model

The analytical model assumes the pinned non-unified standard attention cache:

```
padded = ceil(context / 256) * 256
per_sequence = ceil(floor(padded / sequences) / 256) * 256
allocated = per_sequence * sequences
```

This matched Qwen2.5 and DeepSeek-Coder-V2-Lite measurements. Sliding-window,
hybrid, recurrent, MTP and other specialised caches may allocate additional
state that this formula does not model. R6 reports those cases through native
observation when possible and does not claim exactness.

## Context ceilings

The budget search caps at model metadata when available and accepts an explicit
`--max-context`. It does not test whether a context is useful, stable or fast.
Long-context quality beyond the measured 1024-token CPU check is not
established.

## Mixed K/V

The native runtime accepts independent K and V dtypes for non-MLA models and R6
measured exact allocations. R6 does not select or promote mixed quantized K/V
because its quality evidence model compares a single candidate format applied
to both sides. This is a conservative gap, not evidence that mixed KV is
unsafe.

## Allocation observations

`native_context_bytes` is the sum of context buffer bytes from the native
breakdown. It is not:

- peak memory;
- compute or graph buffer memory;
- process RSS or PSS;
- a guarantee of residency;
- a measurement of transfer or fragmentation.

CUDA quantized buffers were 0.54–0.68% larger than the analytical estimate.
F16/BF16 matched exactly on this device. Other devices may differ.

## Memory budgets

`kv budget` uses a user-supplied or observed free-memory value minus an explicit
reserve. Free memory is point-in-time and can change. The budget is analytical;
it does not reserve memory or prevent another process from taking it.

## Prefix reuse

The measured 24/25-token reuse is for one repeated prompt on one model. It is
not a general cache-hit rate. TTFT is affected by run order and cache warmth.
R6 does not enable prefix reuse in normal R5 evidence runs, so performance
records remain comparable.

## Plan selection

When no compatible measured decode prediction exists, R5 selection is
memory/feasibility based. R6 does not invent a throughput prediction. A selected
plan is not necessarily the fastest; it is the best admissible candidate under
the available evidence and objective.

## Backends not exercised

R6 ran CPU and CUDA experiments. Vulkan and other discovered backends were not
used for KV allocation or quality experiments in this campaign. No claim is
made about them.

## Native and protected files

No native, forgeCORE, driver, firmware, kernel, boot or partition changes were
made. The protected native diff hash is unchanged. R6 does not claim support
for native APIs that the pin does not expose.
