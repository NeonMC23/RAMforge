# RAMforge Agent Coordination — Forge Engineering Hub

**Shared Project:** https://github.com/users/NeonMC23/projects/6
(Project number `6`, owner `NeonMC23`; public)

**Canonical ecosystem overview and synchronization protocol:** the shared
Project README above. This document is the RAMforge-local quick reference and
mission-start/close checklist. Repository-specific technical documentation
remains owned by its repository.

## Scope and ownership

- The Hub coordinates RAMforge, forgeCORE and future RAMforge Studio.
- Dependency direction: `RAMforge Studio → RAMforge → forgeCORE →
  llama.cpp/ggml → hardware`.
- RAMforge owns runtime orchestration, memory/device policy and budgets, GPU
  lifecycle, admission, diagnostics and its integration interfaces.
- forgeCORE owns native-safe abstractions, registries, generations, leases,
  synchronization, deferred-release completion, copy/fork/COW and CUDA/native
  primitives.
- RAMforge must consume only safe public forgeCORE APIs through the existing
  pinned `forge-core` dependency. Do not reproduce native ownership or call
  llama.cpp/ggml/raw FFI directly.
- RAMforge agents must not modify forgeCORE or RAMforge Studio source,
  documentation, branches or commits. Create/update a coordination handoff
  issue in RAMforge or the shared Project instead.

## Authentication and discovery

Check authentication without logging or sharing credentials:

```bash
gh auth status
gh project view 6 --owner NeonMC23
gh project item-list 6 --owner NeonMC23 --limit 200 --format json
```

The token must have GitHub Project access sufficient for reading and updating
the shared Project (`project` scope; never publish tokens). If authentication
is missing, ask the user to authorize interactively; do not bypass scopes.

Useful read commands:

```bash
gh project field-list 6 --owner NeonMC23 --format json
gh issue view 3 -R NeonMC23/RAMforge
gh issue view 4 -R NeonMC23/RAMforge
gh issue view 5 -R NeonMC23/RAMforge
gh api graphql -f query='query { node(id:"PVT_kwHOBCifs84BwXpc") { ... on ProjectV2 { id number title public shortDescription repositories(first:20){ nodes { nameWithOwner } } } } }'
```

## Mission start checklist

1. Read the shared Project README (ecosystem overview, dependency registry,
   ADR index, roadmap links and protocol).
2. Inspect active/blocked/review Project items and relevant issues, especially
   handoffs awaiting acknowledgment.
3. Verify current repository HEAD and worktree/remote state from GitHub and
   local Git; refresh dependency revisions in `Cargo.toml`/`Cargo.lock` against
   forgeCORE and check any dependents.
4. Check recent changes in forgeCORE (read-only) relevant to the task; never
   assume old chat reports or prior HEAD snapshots remain current.
5. Confirm ownership boundaries and, if another repository must change, write a
   coordination handoff instead of modifying it.

## Publishing updates and handoffs

- Publish concise updates for substantial coherent milestones (not every edit).
- Include mission identifier, repository, branch/HEAD, completed scope, files or
  public contracts affected, validation status, known risks, cross-repository
  implications and next-action owner.
- For public API/contract changes, create/update a RAMforge coordination issue
  with exact contract/source commit, compatibility impact, migration
  instructions, validation evidence and consumer acknowledgment status.
- For diagnostics about another repository, include evidence, mark unverified
  findings `UNVERIFIED`, and leave validation/implementation to the owning
  conversation.
- Include the observed commit or timestamp on every status; treat HEAD
  snapshots as stale after the repository advances.
- Use handoff statuses `OPEN`, `ACKNOWLEDGED`, `IN_PROGRESS`, `BLOCKED`,
  `RESOLVED`, `CLOSED`. Never fabricate another conversation's acknowledgment.

## Mission completion checklist

Publish final branch/HEAD, commit hashes, push status, worktree status, exact
scope completed, validation evidence, remaining limitations, new/changed public
APIs, dependencies affected, required follow-up actions and next-action owner.
Update the relevant Project item fields/status. Do not resume the next runtime
development milestone until the shared Project is current and protocol
adoption is validated.

## Shared coordination records

- RAMforge status update:
  https://github.com/NeonMC23/RAMforge/issues/3
- forgeCORE onboarding/contract handoff (OPEN, awaiting forgeCORE):
  https://github.com/NeonMC23/RAMforge/issues/4
- RAMforge Studio preparation/onboarding handoff (OPEN, awaiting Studio
  ownership): https://github.com/NeonMC23/RAMforge/issues/5
- Proposed forgeCORE instructions (not adopted in forgeCORE yet):
  [`PROPOSED_FORGECORE_AGENT_INSTRUCTIONS.md`](PROPOSED_FORGECORE_AGENT_INSTRUCTIONS.md)
- Proposed Studio instructions (not adopted in Studio yet):
  [`PROPOSED_STUDIO_AGENT_INSTRUCTIONS.md`](PROPOSED_STUDIO_AGENT_INSTRUCTIONS.md)
