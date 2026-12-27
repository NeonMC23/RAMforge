# N4.0 provider/native boundary record

- **Repository:** `NeonMC23/RAMforge` only.
- **Baseline:** published N3.9 local/public `main` `086bb279b51768fc027bcae8acb1b6417710cb81`.
- **Provider/native pins (read-only, unchanged):**
  - forgeCORE `fce6ffce74214aef90be996d4854395aaf85ca02`
  - native llama.cpp/ggml b13531 `517de4be6d22b2a9d6612a384d8d4520ba519cd5`
  - native manifest `c6a3ac772b6828d941c0095bb9c30700a15397338966987d911af40b3866aa9c` (14 patches / 30 files)
  - reference CUDA artifact `a64c20eb71d93dd57a819c28012ffc70cf1105bf2b6dbcda8703fa705a07676f`
- **Changes made:** RAMforge `crates/ramforge-runtime` and `crates/ramforge-cli` source, tests and documentation only. `Cargo.toml`/`Cargo.lock` were not edited; no forgeCORE/native source, patch, manifest, pin, artifact, model file or Studio file was modified.
- **Provider/native API use:** N4.0 only wraps existing RAMforge generation/service paths and the existing `Sampler::sample_checked_with_rng`; it adds no forgeCORE API dependency, no native ABI expectation and no CUDA/GPU contract.
- **Existing handoffs:** forgeCORE #20 (native MoE cache residency/telemetry observation) and #19 (provider timing/phase accounting) remain open and distinct. N4.0 exposes no native telemetry and requires no provider/native change; therefore no new forgeCORE handoff was created.
- **Validation:** provider/native verifier was not executed under the explicit N4.0 validation prohibition; external publication integrity records pins/digests unchanged.
