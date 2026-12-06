# R8 Architecture

## Unified resource model

`ResourceDescriptor` records identity, kind, model fingerprint, size, current
and allowed tiers, state, priority, access count, recency, transfer/reload
estimates, pinning, immutability, active requests, reconstructability and
dependencies.

Kinds:

```
Weights, Layer, Tensor, KvSequence, PrefixState, Expert, Scratch, Staging, IoBuffer
```

Not every kind is movable. `movable_at_runtime()` marks only staging, I/O buffer
and scratch resources as runtime-movable in the planner.

## Tiers

`TierState` records capacity, free bytes, reservations, pressure and measured
read/write rates. Absent values remain unknown; the planner does not invent
bandwidth.

## Capability contracts

`CapabilityMatrix::pinned()` lists operation, status, preconditions, failure
semantics, observability and notes. The important distinction is:

- static layer placement and creation-time KV placement are supported;
- transfers are supported primitives;
- dynamic weight/KV/expert movement is unsupported.

`ramforge residency capabilities` prints the matrix.

## Planner

Objectives:

```
MinLatency, MaxThroughput, MinMemoryPressure, MinTransfer, MaxFeasibility, Balanced
```

Decision procedure:

1. Project resident usage per tier.
2. Under host pressure ≥ 8500 bps, evict inactive, unpinned, reconstructable
   scratch/staging/prefix resources, lowest reuse and largest reclaim first.
3. Consider static load-time placement for layers whose priority/access and
   allowed tiers permit it.
4. Verify projected VRAM capacity before each placement decision.
5. Keep active, pinned, immutable, KV, expert and otherwise unsafe resources.
6. Explain every decision and list limitations.

A prefetch decision means “static load-time placement opportunity”, never live
migration.

## Transition ledger

`TransitionRecord`:

```
resource_id, from_tier, to_tier, bytes, started_ms, completed_ms, state, error
```

Supported transitions: begin → complete, fail, cancel.

Refusals:

- active resource;
- pinned resource;
- tier not allowed;
- duplicate transition in flight;
- completing/failing a transition not in flight.

The CLI transfer benchmark uses the ledger for the verified staging transition.

## MoE

`moe_residency_advice` consumes `memory_intel::MoeWorkingSet` and reports:

- capability status;
- capacity slots;
- working-set bytes;
- hot-expert count;
- LRU/frequency hit-rate evidence;
- blocker and limitations.

At the pin, executable is false. Routing forecasts are not treated as transfer
instructions.

## R7 integration

`UnifiedPlanner` runs the scheduler first, then produces a residency plan for
the same resource set and tier state, then an I/O plan. The scheduler's
admission reservations prevent a batch from being selected when host or VRAM
capacity would be exceeded. Active KV resources are marked active so they are
not eviction candidates.

## Persistence

`ResidencyRunRecord` stores operation, backend/device, source/destination tiers,
bytes, iterations, duration, effective bandwidth, verification and limitations.
Evidence is bounded and serde-defaulted into the existing store.
