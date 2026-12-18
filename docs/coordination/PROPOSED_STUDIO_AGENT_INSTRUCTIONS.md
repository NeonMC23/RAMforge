# PROPOSED — RAMforge Studio Agent Instructions for the Forge Engineering Hub

**Status: PROPOSED / NOT ADOPTED by RAMforge Studio.** This file is owned by
the RAMforge coordination handoff and is not Studio policy until future Studio
engineering ownership independently reviews and adopts it in Studio-owned
documentation. Handoff:
https://github.com/NeonMC23/RAMforge/issues/5

## Shared coordination point

- Shared Project: https://github.com/users/NeonMC23/projects/6
- Read the Project README first for the ecosystem overview, dependency
  registry, ADR index, Studio preparation roadmap and full synchronization
  protocol.
- Studio is the future model-engineering environment. It orchestrates tools,
  workflows and backends and consumes supported RAMforge higher-level
  interfaces. It does not own runtime kernels, policy, budgets, KV/cache
  management or native FFI, and it reaches forgeCORE capabilities through
  RAMforge only. No Studio implementation is authorized by the preparation
  roadmap draft items.
- Dependency direction remains `RAMforge Studio → RAMforge → forgeCORE →
  llama.cpp/ggml → hardware`. No reverse dependency is permitted.

## Authentication and discovery

```bash
gh auth status
gh project view 6 --owner NeonMC23
gh project item-list 6 --owner NeonMC23 --limit 200 --format json
```

Use GitHub CLI/API access with Project read/write scope as needed; never log,
commit or paste tokens. If scopes are missing, request interactive user
authorization rather than bypassing.

## Mission start (when Studio implementation begins)

1. Read the shared Project README, Studio preparation draft items and active
   coordination handoffs.
2. Verify Studio, RAMforge and forgeCORE HEADs/dependency pins from GitHub;
   check RAMforge's public CLI/JSON/service/Rust interfaces and any new
   versioned contract.
3. Confirm integration strategy from Studio's `INTEGRATION_CONTRACT.md`;
   do not assume a long-lived daemon/API that has not been implemented.
4. Confirm ownership boundaries; coordinate required RAMforge or forgeCORE
   changes through issues/handoffs, never by modifying those repositories.

## Publishing and handoffs

- Publish concise milestone updates with mission id, repository, branch/HEAD,
  completed work, affected contracts/interfaces, validation, limitations,
  cross-repository implications and next-action owner.
- On public API/contract changes, create/update a coordination issue with exact
  commit, compatibility/migration notes, validation evidence and consumer
  acknowledgment status (`OPEN`, `ACKNOWLEDGED`, `IN_PROGRESS`, `BLOCKED`,
  `RESOLVED`, `CLOSED`).
- Mark unverified cross-repository findings `UNVERIFIED`; the owning repository
  validates before implementation.
- Include observed commit/timestamp on every status and refresh stale
  snapshots before integration decisions.
- Record model/tool/backend versions, parameters and provenance for every run;
  no silent fallback or fabricated scores.

## Mission completion

Publish final branch/HEAD, commits, push/worktree status, exact completed
scope, validation evidence, limitations, API/contract changes, dependencies
affected, follow-up actions and next-action owner. Update relevant Project
items.

## Verification of adoption

Studio adoption is confirmed only when future Studio engineering ownership
independently verifies the preparation roadmap/protocol, records acknowledgment
on https://github.com/NeonMC23/RAMforge/issues/5 (or an equivalent tracked
item), and adds Studio-owned instructions through authorized Studio work.
RAMforge will not commit into Studio.
