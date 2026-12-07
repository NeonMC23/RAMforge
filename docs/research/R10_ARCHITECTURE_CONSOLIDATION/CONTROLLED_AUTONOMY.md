# R10 Controlled Autonomy

Controlled autonomy means RAMforge may adapt automatically, but only inside
explicit user policy, resource limits, quality gates and audit rules. It must
never widen its own permissions or budgets.

## 1. Policy model

```text
AutonomyPolicy {
    policy_id,
    version,
    budgets: {
        host_bytes, vram_bytes, storage_bytes, pinned_bytes,
        max_concurrent_executions, max_queue, max_planning_ms,
        max_experiments, max_experiment_time_ms, max_experiment_bytes,
    },
    allowed_actions: [ActionKind],
    forbidden_actions: [ActionKind],
    quality: { required, minimum_score, allowed_regressions },
    confidence: { class_a_bps, class_b_bps, class_c_requires_user },
    cooldowns: { replan_ms, promotion_ms, rollback_ms },
    authorization: { require_confirmation_for_c, confirmation_ttl_ms },
    rollback: { auto_revert_on_failure, max_attempts },
    audit: { retention_records, retain_rejected_plans },
}
```

Rules:

- Policy versions are immutable once used by a plan.
- A derived policy may only be stricter than its parent. Any expansion is a new
  user-approved policy version.
- Missing budgets are not “unlimited”; they are unknown and block actions that
  require them.
- A plan records the policy id/version and every authorization decision.

## 2. Action classes

- **A — Automatically permitted within configured bounds.** Low-risk,
  reversible, no persistent strategy change, no cross-request harm.
- **B — Conditionally automatic.** Requires capability evidence, preflight,
  budget/reservation checks, quality/confidence thresholds, verification and
  audit. Reversible or safely compensatable.
- **C — Explicit authorization required.** High-impact, persistent, potentially
  irreversible, cross-request, or quality-sensitive.
- **D — Unsupported or forbidden at the current substrate/policy.** Must fail
  explicitly; never silently degrade or simulate.

Class is a property of the action **in context**, not only of its name. For
example, KV release is A for a completed sequence and D for an active one.

## 3. Complete action-policy matrix

Legend: `Rev` = reversible; `Comp` = compensating action; `Irr` = irreversible;
`Unk` = unknown. Confidence thresholds are examples for the default policy and
must be configured explicitly.

| # | Action | Default | Capability evidence | Preflight / budget | Quality | Confidence | Confirmation | Reversibility | Failure behavior | Audit |
|---:|---|---|---|---|---|---|---|---|---|---|
| 1 | Scheduler ordering change | **A** | scheduler policy + queue state | queue/age/deadline bounds | none | none | no | Rev | restore prior order; record reason | decision + order diff |
| 2 | Batch-size adjustment | **A** within hard caps | context n_batch/n_ubatch, KV capacity | token budget, KV reservation | none | none | no | Rev | keep prior batch; defer excess | old/new size, capacity |
| 3 | Request admission / deferral | **A** | admission + budget | host/VRAM/sequence reservation | policy gate | none | no | Rev | release reservation; keep queued | admission decision |
| 3b | Reject active request / evict to admit | **C** | same + eviction evidence | full transition peak | quality gate | B | yes | Comp | cancel safely, restore/reconcile | full action record |
| 4 | Context allocation change | **B** | context creation/reconfiguration support | new KV/workspace reservation | quality gate if KV changes | B | no (C if global) | Comp | restore prior context or fail load | old/new context, KV |
| 5 | KV format selection | **C** default; **B** if pre-validated for identity | KV type support + quality record | KV size/quality budget | required | B for B | yes for C | Comp | keep prior format; no silent change | format, evidence id |
| 6 | KV allocation / release | **A** within sequence reservation; **B** if global growth/eviction | KV API + sequence ownership | KV budget + transition peak | none | none/B | no | Rev/Comp | seq_rm/keep; release; mark mismatch | bytes, seq id, result |
| 7 | Prefetch hint | **A** within reserved buffers; **B** if extra pressure | prefetch/madvise support | reserved buffer + budget | none | none | no | Rev | drop hint; no failure | bytes, pages, outcome |
| 8 | Readahead / page-cache tuning | **B** advisory | OS support; no guarantee | no extra allocation | none | B | no | Rev | ignore/restore hint | mechanism, observed effect |
| 9 | Buffer-pool resizing | **A** within reserved pool; **B** if total memory grows | allocator/pool limits | pool + total budget | none | none/B | no | Rev | keep prior size | old/new bytes |
| 10 | Staging allocation | **B** | staging engine + device capability | pinned/host/device budget + peak | none | B | no | Rev | release buffer; fail transfer | buffer bytes, device, verify |
| 11 | H2D / D2H transfer | **B** for authorized data | transfer API + direction + device | source/destination + temporary peak | none | B | no | Rev/Comp | cancel/wait; verify bytes; release | bytes, bandwidth, verification |
| 12 | Weight / layer / tensor movement | **D now**, **C future** | native relocation API (absent) | full transition peak | required | C | yes | Unk | refuse; do not simulate | blocker record |
| 13 | Expert movement | **D now**, **C future** | native expert API (absent) | expert + route evidence | required | C | yes | Unk | refuse; fall back to static/fail | blocker + routing evidence |
| 14 | Eviction / reclamation | **A** scratch/staging inactive; **B** prefix; **C** shared; **D** active/unproven | native release proof | reclaim bytes + peak | none | none/B/C | C for C | Irr/Unk | fail safely; mark unreclaimed | before/after native bytes |
| 15 | CPU/GPU placement change | **C** (static reload); **D** in-flight | device/placement API | per-device budget + reload peak | required | C | yes | Comp | keep prior placement; reload or fail | old/new placement |
| 16 | Multi-GPU placement change | **C** if hardware; **D now** | multi-device support + topology | per-device + interconnect | required | C | yes | Comp | refuse or reload | full topology record |
| 17 | Native interruption | **D now**, **C future** | forgeCORE abort contract (absent) | in-flight budget/rollback | quality if output partial | C | yes | Comp | wait for boundary or cancel safely | abort code, KV rollback |
| 18 | Execution cancellation | **A** before submit; **C** during native execution | cancellation/interruption contract | reservation release | none | none/C | no/yes | Rev/Comp | terminate, release, reconcile | state + reservation |
| 19 | Calibration experiment | **B** within experiment budget; **C** if production change | measurement path + compatibility | experiment time/bytes/concurrency | required if promotion | B | no/C | Rev | stop, discard, preserve baseline | experiment id, budget, results |
| 20 | Strategy promotion | **C** | evidence + compatibility + quality | persistent change budget | required | C | yes | Comp | keep prior strategy; rollback | full promotion record |
| 21 | Strategy rollback | **A** automatic to last-known-good on failure; **C** if user config changes | rollback path | restore budget | required | A/C | no/yes | Rev | stay on current; report failure | reason, restored id |

## 4. Classification rules

Staging actions (rows 10–11) are B only at a safe boundary: a pending layer may
be prepared during compute, but commit/eviction requires graph invalidation and
quiescence. No staging action may be classified A while an execution may
reference the resource.

### 4.1 Automatically permitted (A)

An action is A only if all are true:

- it is within an existing reservation or an explicitly configured bound;
- it does not change persistent strategy or user configuration;
- it does not affect another request's state;
- it is reversible without data loss;
- it does not require native movement that is uncertain;
- it cannot expand budgets.

Examples: scheduler ordering, batch size within caps, admission/deferral,
sequence-owned KV growth/release, bounded prefetch within reserved buffers.

### 4.2 Conditionally automatic (B)

B adds strict preflight:

- capability is proven for this model/backend/device;
- evidence is fresh and compatible;
- reservation and transition peak fit;
- quality gate passes where relevant;
- confidence ≥ policy threshold;
- verification method exists and will be executed;
- failure path releases reservations and records mismatch.

Examples: staging allocation, authorized H2D/D2H transfer, context/KV growth
that changes global accounting, calibration within budget.

### 4.3 Explicit authorization (C)

C is required when any is true:

- persistent strategy/config change;
- cross-request resource impact;
- quality-sensitive format/placement change;
- irreversible or unknown-reversibility action;
- native interruption of active work;
- promotion/rollback that changes user intent;
- action exceeds automatic budget/experiment limits.

### 4.4 Unsupported/forbidden (D)

D is used when:

- no native API exists (weight/KV/expert migration at the pin);
- forgeCORE does not expose the required contract (abort callback);
- the hardware/backend does not support the operation;
- the policy forbids it;
- the action would evict active/non-reconstructable state;
- the evidence is insufficient and no safe fallback exists.

D must produce an explicit `Unsupported` result with the exact blocker. It must
not silently fall back to a different mechanism that changes semantics.

## 5. Reversibility taxonomy

| Class | Meaning | Examples |
|---|---|---|
| Rev | Undo restores prior state without data loss | ordering, batch size, buffer resize, hint |
| Comp | Compensating action can restore service, not necessarily the exact prior state | context reload, placement reload, transfer cancel |
| Irr | Cannot be undone | destructive eviction of non-reconstructable state, lost output |
| Unk | Native contract does not prove reversibility | weight/KV/expert migration at the pin |

A `Comp` or `Irr` action needs a stronger authorization class than a `Rev`
action with the same name.

## 6. Budget enforcement

Budgets are hard ceilings for automatic actions:

- host bytes (managed, pageable, pinned separately);
- VRAM per device;
- storage bytes reserved for scratch/staging/experiments;
- max concurrent executions/sequences;
- max queue and batch tokens;
- max planning time;
- max experiment count/time/bytes;
- max evidence retention.

An action that would exceed a ceiling is rejected, not queued indefinitely. A
reservation is not a budget expansion. Derived limits are stricter, never
looser.

## 7. Quality and confidence gates

- No strategy promotion without a quality gate that covers the model,
  backend, KV format and workload scope.
- No KV format change from lexical-equality evidence alone.
- Confidence below the class threshold produces abstention/deferral.
- Stale or incompatible evidence produces abstention, not a low-confidence
  guess.
- A failed experiment cannot be promoted because it is “close enough”.

## 8. Cooldowns, hysteresis and oscillation

- Minimum dwell time between strategy changes.
- Hysteresis band: change only when the predicted/observed improvement exceeds
  a threshold, not on noise.
- Maximum revisions per minute at decode boundaries.
- Maximum experiments per workload window.
- Repeated failures disable the strategy and require authorization to retry.
- Alternating strategies are detected and blocked with an explanation.

## 9. Audit record

Every action records:

```text
DecisionAudit {
    decision_id, plan_id, revision, action_id,
    action_kind, class, policy_id/version,
    requested_by, authorized_by, confirmation_id,
    inputs_hash, evidence_ids,
    budget_before/after, reservation_id,
    native_operation, return_code,
    applied, observed, reconciliation,
    failure_class, rollback_id,
    started_at, finished_at,
}
```

Audit records are bounded, persisted with the existing profile store, and
retained according to policy. Rejected plans and abstentions are retained when
configured, because they explain why the runtime did not act.

## 10. User control guarantees

- The user owns budgets, permissions and quality thresholds.
- The runtime cannot grant itself a new class or a larger budget.
- A policy change is a new version with an audit record.
- Explicit authorization is scoped to an action/plan and expires.
- “Best effort” never means “ignore safety”.
- Cancellation and rollback remain available even when autonomy is enabled.
