# R7 Source Audit and Corrections

This document is the adversarial audit record for the first R7 implementation.
It lists defects found after the original R7–R9 campaign, their correction and
the evidence.

## Defect register

| # | Severity | Subsystem | Defect | Correction | Regression evidence |
|---:|---|---|---|---|---|
| 1 | high | batched execution | A request that hit EOS or a stop token was not marked inactive. In a mixed batch it could be sampled again; it stopped accidentally only when it was the sole sequence. | Added per-request `active` flags; stopped requests are skipped for all later steps; loop exits when none remain. | Mixed stop + long request: stopped request 2 tokens, other request 8 tokens. `runtime_real::early_stop_does_not_truncate_other_sequences`. |
| 2 | high | admission/reservations | Cancelling an admitted request could leave its host/VRAM reservation held forever. | Added per-record `reserved`, `cancel_with_admission`, and reservation release on cancellation. `cancel` now refuses admitted requests. | `cancellation_after_selection_releases_reservation`; reservation returns to zero. |
| 3 | high | admission | `schedule run` subtracted a base estimate containing KV for all sequences and then reserved per-request KV again, double-counting memory. | Base estimate now uses one sequence and subtracts its KV from the non-KV baseline before per-request reservations. | Scheduler runs still execute; host/VRAM peaks are now per-request KV totals. CUDA peak 29,360,128 B for 4 requests. |
| 4 | medium | batching | A prompt larger than `max_batch_tokens` was admitted alone and could exceed the configured batch limit. | Oversized prompt now fails explicitly with a reason instead of entering a batch or blocking the queue. | `oversized_prompt_fails_explicitly_instead_of_blocking_queue`. |
| 5 | medium | lifecycle | Duplicate `complete_batch` calls could overwrite a terminal request’s output. | Terminal records are not overwritten; duplicate completion is ignored. | `duplicate_completion_does_not_overwrite_terminal_state`. |
| 6 | medium | failure isolation | A panic during native generation could skip `complete_batch`, leaking reservations and leaving active states. | CLI wraps batched generation in `catch_unwind`, marks the affected batch failed, releases reservations, fails pending requests and exits non-zero. | Code inspection; panic path covered by release logic. |
| 7 | medium | lifecycle | Batch formation transitioned directly to Prefilling; there was no safe boundary between selection and native execution. | `form_batch` ends in Preparing; `start_batch` commits to Prefilling; `schedule run` marks Decoding before native generation. | Scheduler tests; lifecycle history now includes Prefilling/Decoding. |
| 8 | medium | CLI validation | One invalid request aborted scheduling for all requests. | Invalid specs are recorded as failed via `reject_unvalidated`; valid requests continue. | `mixed-invalid` run: 1 failed, 1 completed. |
| 9 | low | batch cap | Reaching the 64-batch safety cap could leave queued requests non-terminal. | Remaining requests are failed explicitly with a batch-cap reason. | Code inspection; `fail_pending` unit test. |
| 10 | low | observability | Deadline misses were not recorded. | Added `deadline_ms` and `deadline_missed` to request summaries. | Deadline run records the expired request and normal completion of the other. |
| 11 | low | policy naming | “Throughput” and “latency” are ordering heuristics, not proven optimizers. | Documentation now states the heuristic explicitly. | Documentation audit. |
| 12 | low | fairness accounting | Fair-share counts a request as served when selected, not when completed. | Documented as a heuristic; selection-level fairness still prevents starvation. | Fair-share alternation test and aging test. |

## Additional audit findings

### Correct behavior confirmed

- Invalid transitions are rejected.
- Terminal states cannot return to active states.
- Queue and batch limits are bounded.
- Admission checks host and VRAM independently.
- Admission arithmetic overflow is rejected.
- Exact budget exhaustion is accepted; one byte over is rejected.
- Per-request sampling state is independent.
- Stop tokens and max lengths are independent.
- Batched and sequential greedy outputs match for controlled requests.
- Native decode failure maps to failed requests and releases reservations.

### Residual limitations

- No in-flight native interruption. Cancellation is safe only before
  `start_batch`; the CLI does not expose an in-flight cancel command.
- No continuous batching from requests arriving during execution.
- `schedule run` is a bounded campaign runner, not a daemon.
- Fair-share is served-count + aging, not full historical weighted fairness.
- No min-p or repetition penalty.
- Admission remains analytical; native allocation is authoritative.
- `mark_decoding` is set before native generation starts, so the state denotes
  the execution phase rather than the exact first decoded token.
