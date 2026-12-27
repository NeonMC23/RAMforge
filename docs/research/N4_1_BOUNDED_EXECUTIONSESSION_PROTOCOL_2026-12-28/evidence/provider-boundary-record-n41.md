# N4.1 provider/native boundary record

- **Repository:** `NeonMC23/RAMforge` only.
- **Baseline:** N4.0 public `main` `9d834918fe891beb229dd8d5b57ec6f85bfd6fa8` (N4.0 implementation `00bab95d683c4b6d8c109b01ba10d530b57815cb`; N4.0 validation explicitly NOT EXECUTED).
- **Provider/native pins (read-only, unchanged):**
  - forgeCORE `fce6ffce74214aef90be996d4854395aaf85ca02`
  - native llama.cpp/ggml b13531 `517de4be6d22b2a9d6612a384d8d4520ba519cd5`
  - manifest `c6a3ac772b6828d941c0095bb9c30700a15397338966987d911af40b3866aa9c` (14 patches / 30 files)
  - reference CUDA artifact `a64c20eb71d93dd57a819c28012ffc70cf1105bf2b6dbcda8703fa705a07676f`
- **Changes:** RAMforge runtime source/tests and docs only (`crates/ramforge-runtime/src/execution_session.rs`, `service_server.rs`, `lib.rs`, docs). No `Cargo.toml`/`Cargo.lock`, forgeCORE, native, patch, manifest, artifact, model or Studio file was modified.
- **Ownership:** RAMforge owns session orchestration, budgets, admission, request association, lifecycle and local JSON-lines protocol. forgeCORE/native ownership of allocations, generations, leases, retention, synchronization, completion, copy/fork/COW and quarantine is untouched. N4.1 reuses existing `InferenceService` and `ExecutionSession` paths and adds no native/provider API requirement.
- **Existing handoffs:** forgeCORE #20 and #19 remain open and distinct. No new provider/native handoff identified or created.
- **Validation:** provider/native verifier was not executed under the explicit N4.1 no-validation boundary; external publication integrity records pins/digests unchanged.
