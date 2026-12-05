# Model Identity and Shard Safety

## Fast identity

`ArtifactIdentity`:

- fingerprint `fnv1a64:...:size=...`;
- method string explicitly says "FNV-1a, non-cryptographic";
- file bytes, architecture, quantization;
- shard count;
- `complete` (metadata fields available);
- `verification` state.

`ArtifactVerification`:

- `fast_unverified` (current default);
- `complete_cached` (reserved for a future complete hash);
- `incomplete` (missing/unreadable shard or metadata).

`fast_unverified` is never presented as verified complete artifact identity.

## Shards

`inspect_model_set(model, shard_paths)`:

- includes every shard header and exact shard size in the fast fingerprint;
- sets `shard_count`;
- changes the fingerprint if any shard header or size changes;
- marks verification `incomplete` if any shard cannot be read.

Observed Qwen2.5-7B Q4_K_M:

- 2 shards;
- fingerprint `fnv1a64:...:shards=2:size=4683073632`;
- `verification=fast-unverified`.

A missing shard does not produce a verified identity. The model-set discovery
path also rejects incomplete shard sets before identity construction.

## Consequences

- Old single-shard-style identity for a multi-shard model will not match the new
  shard-aware fingerprint. This is intentional: the old fingerprint did not
  cover all shard headers.
- Exact performance/quality reuse requires the new fingerprint.
- Old records remain readable and are not deleted.
- A changed shard set changes the fingerprint, so evidence is not reused across
  the change.

## Not implemented

- Complete cryptographic hashing of all tensor bytes.
- A cached complete hash with revalidation policy.
- A content-addressed artifact cache.

These are deferred. RAMforge does not claim that a fast fingerprint proves all
weights are identical; it proves the sampled headers and sizes match.

## Legacy

Legacy model profiles remain in `model_profiles`. They are not silently upgraded
to verified identities. Shard-aware fingerprints may make old exact evidence
unusable, which is a safe outcome rather than a false match.
