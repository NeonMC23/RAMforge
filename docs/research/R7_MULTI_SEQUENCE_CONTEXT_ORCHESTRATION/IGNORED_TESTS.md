# R7 Ignored-Test Classification

The full workspace suite reports 56 ignored tests in the final correction run.
This file classifies the R7-relevant subset and the remaining categories.

## R7-relevant tests executed

| Test | Category | Result |
|---|---|---|
| `runtime_real::scheduler_runs_independent_requests_in_batches` | model-gated | passed |
| `runtime_real::early_stop_does_not_truncate_other_sequences` | model-gated | passed |
| `runtime_real::batched_and_sequential_greedy_outputs_match` | model-gated | passed |
| `runtime_real::bounded_io_pipeline_reads_requested_bytes` | model-gated integration | passed |
| `kv_sequences_real::batched_multi_sequence_matches_sequential_and_reverse_order` | model-gated | passed |
| `inference_service_real` CPU tests (7) | model/native-gated | passed |
| `inference_service_real` CUDA tests | hardware-gated | not run in R7 correction |

## R7 coverage added without hardware

The following behaviors are covered by deterministic unit/integration tests:

- lifecycle transitions and terminal-state protection;
- duplicate completion;
- cancellation before/after execution start;
- reservation release on cancellation and completion;
- invalid request isolation;
- oversized prompt failure;
- queue capacity;
- batch-size and token limits;
- FIFO, priority, fair-share, deadline, shortest-first, throughput and latency
  heuristics;
- priority aging and starvation resistance;
- admission host/VRAM boundaries and overflow;
- persistence round-trip, legacy defaulting and corruption quarantine;
- policy parser stability.

## Remaining ignored classifications

- **Hardware-gated:** CUDA staging lifecycle, CUDA inference service, cgroup
  enforcement, GPU observability and real GPU placement tests.
- **Model-gated:** tests requiring `FORGE_TEST_MODEL`, `FORGE_DRAFT_MODEL` or a
  compatible tokenizer/model pair.
- **Environment-gated:** cgroup and process-control tests that require a
  writable cgroup or specific kernel configuration.
- **Expensive but meaningful:** resource-profile and lifecycle benchmark tests.
- **Obsolete/redundant:** none identified for R7.
- **Genuinely missing coverage:** asynchronous/in-flight cancellation, which is
  not implemented because no safe native interruption contract was found.

No `#[ignore]` marker was added merely to make a failing test pass. New real
tests are ignored because they require a local GGUF and native libraries, and
they were executed explicitly during this campaign.
