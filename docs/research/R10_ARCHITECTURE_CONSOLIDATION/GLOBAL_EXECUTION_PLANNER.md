# R10 Global Execution Planner

The Global Execution Planner (GEP) is the central architectural component of
R10. It is an **arbitration and composition layer**, not a replacement for the
specialized planners and not a generic AI agent.

## 1. Responsibilities

The GEP must:

1. collect specialized proposals for one planning epoch;
2. construct a bounded set of candidate global strategies;
3. detect conflicts between proposals;
4. enforce global capability, budget, quality and policy constraints;
5. arbitrate objectives deterministically;
6. reserve resources in dependency order;
7. produce an explainable `GlobalPlan`;
8. abstain when evidence is insufficient or no candidate is feasible;
9. revise plans at safe boundaries when conditions change;
10. never claim an operation that the capability registry marks unsupported.

## 2. What the GEP does not do

- It does not own scheduler queues, KV layout, I/O buffers or device placement.
- It does not execute native operations; the Execution Controller does.
- It does not invent native capabilities.
- It does not silently change user budgets or permissions.
- It does not run unbounded search or online ML optimization.
- It does not merge incompatible proposals into a fictional plan.

## 3. Planning inputs

```text
PlanningRequest {
    workload: WorkloadDescriptor,
    resources: ResourceSnapshot,
    capabilities: CapabilityContractSet,
    policy: AutonomyPolicy,
    evidence: EvidenceView,
    previous_plan: Option<GlobalPlan>,
    boundary: SafeBoundary,
    budget: PlanningBudget,
}
```

`ResourceSnapshot` contains requested/reserved/native-observed values per tier
and owner. `EvidenceView` filters stale/incompatible evidence before planning.

## 4. Planner contract

Each specialized planner implements the same logical phases. Rust-like
pseudocode (design only):

```rust
trait SpecializedPlanner {
    fn domain(&self) -> PlannerDomain;
    fn version(&self) -> PlannerVersion;

    /// Produce a bounded set of alternatives, not one forced answer.
    fn propose(&self, ctx: &PlanningContext)
        -> Result<Vec<PlanProposal>, PlannerError>;

    /// Hard feasibility for this domain. Must not mutate state.
    fn filter(&self, ctx: &PlanningContext, candidate: &Candidate)
        -> Feasibility;

    /// Normalized 0..=10_000 score for one objective dimension.
    fn score(&self, ctx: &PlanningContext, candidate: &Candidate)
        -> DomainScore;

    /// Request reservations for a tentatively selected candidate.
    fn reserve(&self, ctx: &PlanningContext, candidate: &Candidate)
        -> Result<ReservationRequest, PlannerError>;

    /// Post-selection validation against the global plan.
    fn validate(&self, ctx: &PlanningContext, plan: &GlobalPlan)
        -> Vec<ConstraintViolation>;
}
```

A proposal declares:

- actions and resource deltas;
- required reservations;
- hard constraints and assumptions;
- confidence and evidence ids;
- advisory vs executable;
- supported/unsupported operations;
- dependencies on other domains.

## 5. Planning phases

### Phase 0 — Normalize

- freeze `WorkloadDescriptor`;
- reject unknown/unsupported model/backend combinations;
- check evidence freshness and compatibility;
- select planning budget based on boundary (decode boundary vs model load).

### Phase 1 — Collect

- invoke specialized planners concurrently where safe;
- cap proposals per planner and total proposals;
- enforce per-planner timeout;
- record planner abstentions and errors as first-class results.

### Phase 2 — Compose candidates

- build candidate strategies from compatible proposals;
- each candidate is a complete set of actions for the epoch;
- prune candidates that violate a hard constraint immediately;
- cap candidates (default 64); never enumerate unbounded combinations;
- if a domain has no proposal, use its safe default (no action) only when the
  domain is not required for the candidate.

### Phase 3 — Filter

Run domain filters and global filters:

- capability: operation supported and evidence sufficient;
- ownership: resource owner and lifetime permit the action;
- budget: host, VRAM, storage, pinned, queue, concurrency, transition peak;
- quality: quality gate satisfied for the candidate;
- policy: action class permitted, forbidden list respected;
- dependencies: ordering acyclic and prerequisites satisfied;
- evidence: not stale/incompatible;
- reversibility: irreversible action requires the right authorization.

A candidate that fails is retained with reasons for explainability, not silently
discarded.

### Phase 4 — Detect conflicts

Conflict classes:

| Class | Example |
|---|---|
| Resource double-claim | two actions reserve the same layer buffer |
| Tier incompatibility | one planner wants a tensor on CPU, another on GPU |
| Budget sum | individually feasible, jointly over budget |
| Ordering cycle | KV release before sequence drain, or vice versa |
| Capability mismatch | one plan needs unsupported expert movement |
| Quality conflict | a latency plan uses a KV format without quality evidence |
| Policy conflict | an action exceeds automatic permission |
| Stale evidence | prediction based on a different backend/driver |

### Phase 5 — Resolve

Allowed resolutions, in order:

1. select a different candidate;
2. ask the domain planner for one constrained re-proposal;
3. defer the conflicting action;
4. reject the candidate;
5. escalate to explicit authorization if the policy allows it;
6. abstain.

Resolution never silently edits a domain proposal. One re-proposal round is the
maximum; otherwise the candidate is rejected.

### Phase 6 — Arbitrate objectives

Hard constraints dominate. Among feasible candidates, use a lexicographic
objective order selected by policy:

```text
safety/correctness
  > quality
  > deadline/fairness
  > latency (TTFT, tail)
  > throughput
  > memory pressure
  > transfer/I/O cost
  > energy/cost (if measured)
```

Within a tier, domain scores are normalized to `0..=10_000` and combined with
explicit weights. Ties are broken deterministically by candidate id, then plan
id. The planner records the objective vector and the winning margin.

The GEP must not average incompatible units without normalization. It must not
hide a hard failure inside a score.

### Phase 7 — Reserve

Reservations are acquired in dependency order:

1. execution identity and request slots;
2. KV/context capacity;
3. host buffers and staging;
4. device buffers/transfers;
5. weight/layer placement;
6. I/O buffers and read slots.

Each reservation is transactional: `reserve → apply → commit` or
`reserve → fail → release`. A failed reservation invalidates the candidate and
releases earlier reservations in reverse order.

### Phase 8 — Authorize

The Autonomy Policy Engine classifies every action (A/B/C/D), checks budgets,
quality, confidence, reversibility and cooldowns, and returns an
`AuthorizationDecision`. A plan containing a C action cannot proceed without
explicit confirmation. A D action makes the plan unsupported.

### Phase 9 — Emit

`GlobalPlan` includes:

- chosen strategy and objective vector;
- actions and reservations;
- accepted/rejected conflicts;
- rejected candidate summaries;
- confidence and abstention state;
- policy version and authorization requirements;
- evidence ids and freshness;
- explanations, limitations and expiry;
- replan triggers and revision number.

## 6. Abstention

The GEP must abstain when:

- no candidate passes hard constraints;
- prediction confidence is below the policy threshold for the action class;
- required evidence is stale, incompatible or missing;
- a capability is unknown rather than proven;
- the planning budget expires before a safe candidate is found;
- proposals conflict and no bounded resolution is available.

Abstention is not failure. It returns a reason and a safe action:

- `Defer` (keep current plan, retry later);
- `RejectRequest` (do not admit);
- `InspectOnly` (produce a plan for the user without applying it);
- `FallbackToLastKnownGood` (only if the policy allows it and it is
  resource-safe).

## 7. Bounded planning

Default bounds (configurable, not hard-coded promises):

| Bound | Decode boundary | Model-load boundary |
|---|---:|---:|
| proposals per planner | 4 | 8 |
| total proposals | 24 | 48 |
| candidates | 32 | 64 |
| per-planner time | 5 ms | 250 ms |
| total planning time | 25 ms | 2 s |
| re-proposal rounds | 1 | 1 |

If the bound is exceeded, the GEP keeps the current plan and schedules a later
replan. Decode must not be stalled by planning. All bounds are recorded in the
plan.

## 8. Safe boundaries and replanning

Replanning is event-driven, not a polling daemon.

Events:

- request arrival/completion;
- budget/pressure threshold;
- prediction error threshold;
- action failure/reconciliation mismatch;
- deadline risk;
- quality policy change;
- cooldown expiry;
- explicit user request.

Safe boundaries:

- before model load;
- between decode iterations;
- after a batch completes;
- after verified transfer completion;
- after KV sequence change;
- after a documented quiescence point.

Revision rules:

- committed actions are immutable;
- pending actions may be replaced;
- reservations are carried only when the action is unchanged;
- a revision has a new plan id and a `parent_plan_id`;
- revisions are rate-limited by cooldown and a maximum per minute;
- oscillation detection compares recent strategies; repeated flip-flopping is
  blocked and reported.

## 9. Explainability contract

Every plan must answer:

- what was requested;
- what was proposed by each domain;
- what was rejected and why;
- which constraints were binding;
- which resources were reserved and at what peak;
- which operations require authorization;
- what confidence and evidence were used;
- what would trigger a replan;
- what remains unknown/unsupported.

The JSON representation must be versioned and stable enough for tests and
external tooling. Natural-language explanations are derived from structured
fields, never the reverse.

## 10. Integration with existing code

The first implementation should:

- wrap, not replace, `Scheduler::form_batch`;
- use `ResidencyPlanner` as the residency domain plugin;
- use `plan_io_pipeline`/`plan_oversized` as the I/O domain plugin;
- use `KvArchitecture`/`estimate_with_mode` as the KV domain plugin;
- use `Predictor` as the prediction domain plugin;
- use `Preflight`/`ExecutionSession` as the controller substrate;
- add a global ledger and capability registry rather than reusing a ledger as
  native truth.

`UnifiedPlanner` remains as a compatibility facade until the GEP shadow plans
match or improve its decisions. It must not be silently deleted.

## 11. Test strategy for the planner itself

- deterministic selection under equal scores;
- hard-constraint rejection with reasons;
- budget-sum conflict detection;
- tier-conflict detection;
- capability-unknown abstention;
- stale-evidence abstention;
- reservation failure releases earlier reservations;
- planning timeout keeps the current plan;
- revision preserves committed actions;
- oscillation block;
- explainability snapshot tests.
