# R10 Global Resource Model

R10 needs one global resource identity and accounting model while preserving
the specialized views used by R4, R6, R8 and R9.

## 1. Design rules

1. Every byte charged to a budget has exactly one owner and one reservation.
2. Requested, reserved, native-accepted and observed values are distinct.
3. Transition peaks include source and destination coexistence.
4. A ledger entry is not proof of native allocation.
5. Active, pinned, shared and non-reconstructable resources cannot be evicted.
6. Resource identity is stable across plans and executions.
7. Evidence binds to the model/hardware/backend/placement identity.
8. All collections are bounded and pruned deterministically.

## 2. Resource identity

```text
ResourceId {
    model_fingerprint,
    kind,
    domain_key,          // tensor name, layer id, sequence id, expert id, buffer role
    instance,            // model/context/execution instance
}
```

Kinds:

- `ModelWeights`
- `Layer`
- `Tensor`
- `KvSequence`
- `KvBlock` (logical; no native paged table at pin)
- `Expert`
- `PrefixState`
- `StagingBuffer`
- `IoBuffer`
- `PinnedBuffer`
- `Scratch`
- `Workspace`
- `DeviceBuffer`
- `HostMapping`

Domain keys must preserve existing identities. For example, the tensor name is
the GGUF name; the layer id is the `blk.N` index; the KV sequence id is the
native `SeqId`; the expert id includes layer and expert index.

## 3. Resource record

```text
ResourceRecord {
    id: ResourceId,
    bytes: u64,
    tier: Storage | HostPageable | HostPinned | Device(id) | Unified,
    state: Discovered | Owned | Referenced | Active | Idle | Releasing |
           Released | Failed | Unknown,
    owner: Model | Context | Execution | Request | Sequence | Shared,
    active_refs: u32,
    pinned: bool,
    reconstructable: bool,
    shareable: bool,
    lifetime: ResourceLifetimeState,
    capabilities: CapabilitySet,
    native_handle: Option<NativeHandle>,
    observed: ObservedState,
    reservation: Option<ReservationId>,
}
```

`active_refs` must be incremented before an operation can use the resource and
decremented at the safe boundary. A zero count is necessary but not sufficient
for eviction; the capability and lifetime states must also permit it.

## 4. Tiers and accounting domains

| Tier | Examples | Accounting source |
|---|---|---|
| Storage | NVMe/SSD/HDD files | file size, measured read bytes |
| Host pageable | model mapping, ordinary buffers | `MemoryBudget`, `/proc`, PSS where available |
| Host pinned | staging buffers | allocator/staging stats |
| Device | VRAM per device | forgeCORE `memory_breakdown`, device free/total |
| Unified | integrated GPU/host shared | vendor/telemetry, marked approximate |

The model must not add page cache to RAMforge-managed bytes. It must not add
device unified memory to both host and device without an explicit sharing rule.

## 5. Reservations

```text
Reservation {
    id,
    plan_id,
    action_id,
    resource_id or pool,
    bytes_by_tier,
    transition_peak_bytes,
    owner_execution,
    state: Requested | Granted | Applied | Committed | Released | Failed,
    expires_at,
}
```

Rules:

- reserve before allocate;
- one reservation per action/resource;
- reservations are released in reverse order on failure;
- a committed reservation is released when the resource is released;
- a reservation cannot outlive its execution unless explicitly transferred;
- stale reservations are detectable and reclaimable only through a safe
  reconciliation path.

## 6. Transition peaks

For a movement `source → destination`:

```text
peak = source_live + destination_live + temporary_buffers + metadata
```

The admission decision must use `peak`, not steady-state destination size.
For a copy that frees the source only after verification, both coexist. For an
in-place repack, the transient may be larger than both.

At the pin, no weight/KV/expert migration is supported. Transition peaks still
matter for staging, KV growth, prefix copy and speculative decoding.

## 7. Reconciliation

Every resource mutation records:

- requested bytes and tier;
- reserved bytes;
- native-accepted bytes (if exposed);
- observed bytes before/after (if exposed);
- operation return code;
- verification method (byte compare, checksum, handle identity, memory
  breakdown delta);
- reconciliation status: `Verified`, `Partial`, `Mismatch`, `Unknown`,
  `Refused`.

A successful API return alone is `Unknown`, not `Verified`.

## 8. KV resources

At the pin:

- KV is created with the context and placed according to context/model options;
- sequences are addressed by `SeqId`;
- `remove_range`, `copy_seq`, `keep_seq`, `shift_positions`, `clear` are
  available through forgeCORE `Memory`;
- partial removal may be refused by recurrent/DSV4 caches;
- there is no paged KV block table and no KV tier migration.

R10 may model logical KV blocks for accounting and future paging, but must not
claim native paged attention. Sequence removal at iteration boundaries is the
supported dynamic operation.

## 9. Expert resources

Expert identity:

```text
ExpertId { layer, expert_index, tensor_role }
```

At the pin:

- expert metadata and byte ranges can be derived from GGUF tensor names;
- routing can be observed read-only on CPU;
- static expert placement is possible only if forgeCORE exposes tensor buffer
  overrides;
- there is no expert paging, prefetch, load or unload API.

Therefore expert resources are `StaticPlacementOnly` or `Unsupported` for
movement. Routing history is evidence about past selections, not a guarantee of
future selections.

## 10. Ownership and sharing

Ownership classes:

- **Model-owned:** persistent weights, model mapping.
- **Context-owned:** KV, graph/workspace.
- **Execution-owned:** request/sequence state, temporary activations.
- **Planner-owned:** reservations, not physical memory.
- **Shared:** prefix state or staged layers explicitly shared between contexts.

A resource with multiple owners needs reference counting and a release protocol.
No planner may release a resource it does not own.

## 11. Global invariants

1. Sum of live reservations per tier ≤ tier capacity − headroom.
2. Sum of observed native allocations per tier ≤ tier capacity (or a recorded
   violation with a failure).
3. No resource is both `Released` and referenced by an active execution.
4. No active sequence's KV is evicted or removed.
5. No persistent weight is released while a context references it.
6. No staging buffer is reused before transfer completion verification.
7. No reservation is silently transferred between executions.
8. No evidence authorizes a plan after its identity becomes incompatible.

## 12. Mapping from existing models

| Existing model | R10 mapping |
|---|---|
| `memory_intel::MemoryEstimate` | analytical requirement, not observed |
| `memory_hierarchy::PlacementModel` | tier feasibility view |
| `residency_plan::ResidencyPlan` | domain allocation proposal |
| `runtime_intel::ResourceDescriptor` | live resource record adapter |
| `runtime_intel::TransitionLedger` | action ledger, not native ownership |
| `streaming::MovementRow` | capability classification |
| forgeCORE `BufferMemory` | observed native buffer view |
| `MemoryBudget` | legacy managed ledger, not RSS/cgroup |

Adapters must be explicit. The global model must not pretend these sources are
identical or silently prefer one without recording the choice.
