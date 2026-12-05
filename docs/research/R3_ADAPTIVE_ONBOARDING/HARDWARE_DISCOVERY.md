# Hardware Discovery and Validation

## Existing inventory

R3 builds on `MachineProfile` (`crates/ramforge-runtime/src/machine_profile.rs`)
and `HardwareProfile` (`profiling.rs`). The existing collector already records:

- CPU model, physical/logical cores, topology, feature fingerprint;
- total/available RAM, cgroup limit, OS/kernel;
- physical GPUs and native device registry entries;
- backend registrations and GPU-offload availability;
- storage devices, filesystem/mount information and bounded read benchmarks;
- NVIDIA driver version and GPU telemetry where available;
- provenance, observation state, freshness and sequence for many fields.

R3 does not duplicate this collector. `onboarding/hardware.rs` validates and
classifies the collected profile.

## Fact classes

| Class | Examples | Validity |
|---|---|---|
| Static | CPU model, physical cores, total RAM, GPU identity/capacity, storage kind | 30-day refresh window; usually stable |
| Software | OS, kernel, registered backends, driver/build identity | 7-day refresh window; can change after updates |
| Dynamic | available RAM, free VRAM, utilisation | always refresh before planning |
| Measured | storage read throughput, GPU telemetry | measurement-specific |

`HardwareState` emits individual `HardwareFact` entries with class, freshness and
a note. Missing values remain `None` and are listed in `validity.missing`; they
are never replaced with zero.

## Freshness

`validate_hardware(profile, observed_at, now)` computes:

- static freshness: fresh ≤30 days, refresh-recommended ≤60 days, stale beyond;
- software freshness: fresh ≤7 days, refresh-recommended ≤14 days, stale beyond;
- dynamic refresh: always recommended.

`validity.verified` is true only when static and software facts are fresh. The
onboarding report never treats an unverified inventory as current execution
proof.

## Integrated GPUs and multiple GPUs

`HardwareProfile.gpus` includes:

- devices registered by the active native backend (`selectable = true`);
- physical GPUs the backend did not register (`backend = unavailable`,
  `selectable = false`), explicitly detection-only;
- integrated/discrete classification from the machine profile.

The mobile RTX 3050 system used for validation reports the NVIDIA GPU and the
Intel integrated GPU through the Vulkan inventory. A physical GPU without a
usable backend is not counted as executable.

## Dynamic refresh

`HardwareState::refresh_is_recommended()` is always true. This is deliberate:
available RAM and free VRAM are point-in-time facts. R2 records keep their
captured conditions; R3 never treats historical free memory as current capacity.

The CLI collects a fresh `MachineProfile` during `onboard`, so the report's
dynamic values are current observations. A future serving loop can refresh only
the dynamic fields without rebuilding static identity.

## Missing and unavailable data

Examples:

- no cgroup limit: unknown, not unlimited;
- no free VRAM for a backend: unknown, not zero;
- no NVIDIA driver file: unknown;
- unavailable temperature/power: not invented;
- permissions blocked: the collector degrades; the validation lists the gap.

## Limitations

- NUMA topology is not yet a first-class validity field.
- PCIe generation/link width is not collected.
- Integrated-GPU shared-memory behaviour is recorded but not calibrated.
- Driver version participates in the execution-environment fingerprint but is
  not separately compared in the onboarding policy.
- Storage benchmarks are bounded, but R3 does not run a new storage benchmark
  during onboarding by default.

These are explicit limits; they do not block the lifecycle.
