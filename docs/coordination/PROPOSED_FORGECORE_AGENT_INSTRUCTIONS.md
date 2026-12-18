# PROPOSED — forgeCORE Agent Instructions for the Forge Engineering Hub

**Status: PROPOSED / NOT ADOPTED by forgeCORE.** This file is owned by the
RAMforge coordination handoff and must not be treated as forgeCORE policy
until the forgeCORE engineering conversation independently reviews, adopts and
commits equivalent instructions in its own repository. Handoff:
https://github.com/NeonMC23/RAMforge/issues/4

## Shared coordination point

- Shared Project: https://github.com/users/NeonMC23/projects/6
- Read the Project README first for the ecosystem overview, dependency
  registry, architecture decisions, roadmap links and full synchronization
  protocol.
- forgeCORE remains the independent owner of native abstractions, resource
  registry/ownership, generations, leases, synchronization, release completion
  and copy/fork/COW primitives. It must not depend on RAMforge or Studio.

## Authentication and discovery

```bash
gh auth status
gh project view 6 --owner NeonMC23
gh project item-list 6 --owner NeonMC23 --limit 200 --format json
```

Use GitHub CLI/API access with Project read/write scope as needed; never log,
commit or paste tokens. If scopes are missing, request interactive user
authorization instead of bypassing.

## Mission start

1. Read the shared Project README and relevant active/blocked/review items.
2. Verify current forgeCORE HEAD, branch/worktree state and dependency state
   from GitHub and local Git; refresh RAMforge's pinned revision read-only.
3. Check relevant RAMforge/Studio dependency handoffs; do not rely on old chat
   or Project snapshots.
4. Confirm ownership boundaries before editing; coordinate cross-repository
   changes through issues and explicit handoffs.

## Publishing and handoffs

- Publish concise milestone updates with mission id, repository, branch/HEAD,
  completed work, affected public contracts/API contracts, validation,
  limitations, cross-repository implications and next-action owner.
- On public API/contract changes, create/update a coordination issue with exact
  source commit, compatibility/migration notes, validation evidence and
  consumer acknowledgment status (`OPEN`, `ACKNOWLEDGED`, `IN_PROGRESS`,
  `BLOCKED`, `RESOLVED`, `CLOSED`).
- Mark unverified cross-repository findings `UNVERIFIED`; the owning repository
  validates before implementation.
- Do not modify RAMforge or Studio repositories from a forgeCORE mission; use
  documented GitHub coordination items.
- Include observed commit/timestamp on every status and re-check stale state
  before integration decisions.

## Mission completion

Publish final branch/HEAD, commits, push/worktree status, exact scope,
validation evidence, limitations, public APIs changed, dependencies affected,
follow-up actions and next-action owner. Update relevant Project items.

## Verification of adoption

forgeCORE adoption is confirmed only when the forgeCORE engineering
conversation independently verifies this protocol, records acknowledgment on
https://github.com/NeonMC23/RAMforge/issues/4 (or an equivalent tracked item),
and commits its own repository-local instructions through authorized forgeCORE
work. RAMforge will not commit into forgeCORE.
