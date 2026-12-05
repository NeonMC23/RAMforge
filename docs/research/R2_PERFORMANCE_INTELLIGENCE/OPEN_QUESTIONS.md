# Open Questions

These are unresolved after R2. They are ordered by expected value for R3.

1. **How should confidence be calibrated probabilistically?**
   R2 uses heuristic bps and intervals. Interval coverage was 100% on a small
   sample, which may be conservative rather than calibrated. A larger held-out
   set should estimate coverage by confidence bucket and fit a calibration map
   (isotonic or beta calibration) without adding a heavy dependency.

2. **Which regression model beats weighted interpolation once enough data exists?**
   Candidates: regularised linear regression on log-throughput, gradient-boosted
   trees, Bayesian regression, Gaussian processes for small per-machine sets.
   The acceptance rule must be "beats nearest-neighbour and global median on
   held-out data", not "is more complex".

3. **How transferable is evidence across GPUs of the same class?**
   R2 can reuse a stored hardware profile at reduced confidence. We have no
   second GPU to measure transfer error. This is the largest untested claim.

4. **How should hybrid GPU placement be modelled continuously?**
   R2 treats layer placement as discrete and refuses to pool distant counts.
   A model of per-layer cost, CPU/GPU overlap and transfer could interpolate
   between 14 and 29 layers, but it needs measurements at several counts and
   evidence that the relationship is stable.

5. **What is the right quality protocol beyond one prompt?**
   R2 measures one prompt per benchmark. R3 should define a small local prompt
   suite by category, with deterministic expected behaviour and a task metric
   where possible, without downloading external datasets automatically.

6. **Can logprobs/perplexity be captured without changing execution semantics?**
   The sampler currently discards the distribution. A bounded per-token logprob
   capture would enable perplexity and a stronger quality signal, but must not
   perturb decode or force a second forward pass.

7. **How should stochastic sampling be evaluated?**
   Greedy is reproducible; temperature sampling is not seeded. A seeded sampler
   and a distribution-level comparison (e.g. multiple seeds, agreement rates)
   would be needed before quality claims for stochastic use.

8. **What is the correct handling of runtime upgrades?**
   Runtime schema and execution-environment fingerprint changes invalidate exact
   evidence. R2 retains old records and lowers confidence, but does not quantify
   how much a llama.cpp revision changes throughput or tokens. A controlled
   before/after measurement is needed.

9. **How should profile lifecycle be exposed in the CLI?**
   `prune` exists in the library; there is no user-facing import/export/prune
   command yet. A `profiles` command with summary, prune and merge would make the
   lifecycle operationally complete.

10. **How should multi-device and tensor-parallel records be compared?**
    `multi_device_ids` participates in identity, but the predictor has no
    multi-device evidence in this campaign. Placement, split mode and interconnect
    need their own compatibility dimensions.

11. **What is the right memory-feasibility margin?**
    R2 uses 512 MiB plus an arithmetic KV estimate. The measured PSS/VRAM
    overshoot was not systematically modelled. A distribution of observed
    estimate error would let the planner choose a risk level rather than a fixed
    margin.

12. **How should thermal and power state influence prediction?**
    Conditions are recorded but not used as predictors. With enough samples,
    temperature/power could explain residual variance; with few samples they can
    mislead.

13. **How should active calibration estimate value of information?**
    R2 ranks by uncertainty. A proper expected-improvement calculation would
    estimate how much a measurement reduces interval width for the objective,
    including cost and risk.

14. **How should model families share evidence?**
    Cross-architecture prediction is currently capped at low confidence. A
    family-level model (dense vs MoE, parameter count, quantization) might
    transfer better than raw architecture equality, but it needs multi-model
    data.

15. **What is the acceptable overhead for continuous observation?**
    R2 measures offline. A production loop that samples telemetry and updates
    envelopes during serving needs a bounded, low-overhead policy and a clear
    separation between experimental and deployed evidence.
