//! Reproducibility contract for RAMforge's forgeCORE dependency.
//!
//! RAMforge consumes only the safe `forge-core` crate from a pinned,
//! immutable forgeCORE Git revision. These checks reject a moving branch/tag,
//! a local sibling path override, or a direct `forge-sys`/`forge-staging`
//! dependency.

use std::path::PathBuf;

const EXPECTED_FORGECORE_REV: &str = "2be18b38a3416c02d064f03235defc17a16af0b1";
const FORGECORE_GIT_URL: &str = "https://github.com/NeonMC23/forgeCORE.git";

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates directory")
        .parent()
        .expect("workspace root")
        .to_path_buf()
}

fn declared_rev(manifest: &str) -> &str {
    let line = manifest
        .lines()
        .find(|line| line.trim_start().starts_with("forge-core ="))
        .expect("workspace manifest declares forge-core");
    assert!(
        line.contains(&format!("git = \"{FORGECORE_GIT_URL}\"")),
        "forge-core must use the canonical forgeCORE Git URL: {line}"
    );
    let start = line
        .find("rev = \"")
        .map(|index| index + "rev = \"".len())
        .expect("forge-core declaration pins an explicit rev");
    let rest = &line[start..];
    let end = rest.find('"').expect("closed rev string");
    &rest[..end]
}

#[test]
fn workspace_pins_full_forgecore_git_revision_without_local_patch() {
    let root = workspace_root();
    let manifest = std::fs::read_to_string(root.join("Cargo.toml")).expect("workspace manifest");
    let rev = declared_rev(&manifest);
    assert_eq!(
        rev.len(),
        40,
        "forge-core rev must be a full 40-character commit id, got {rev:?}"
    );
    assert!(
        rev.bytes().all(|byte| byte.is_ascii_hexdigit()),
        "forge-core rev must be hexadecimal, got {rev:?}"
    );
    assert_eq!(rev, EXPECTED_FORGECORE_REV);
    assert!(
        !manifest.contains("[patch"),
        "RAMforge must not carry a local [patch] override for forgeCORE"
    );
    assert!(
        !manifest.contains("../forgeCORE"),
        "RAMforge must not depend on a sibling forgeCORE checkout"
    );

    let lock = std::fs::read_to_string(root.join("Cargo.lock")).expect("workspace lockfile");
    let expected_source = format!("source = \"git+{FORGECORE_GIT_URL}?rev={rev}#{rev}\"");
    assert_eq!(
        lock.matches(&expected_source).count(),
        3,
        "forge-core, forge-staging and forge-sys must resolve from the pinned forgeCORE Git revision"
    );
    assert!(
        !lock.contains("../forgeCORE"),
        "lockfile must not reference a local forgeCORE path"
    );
}

#[test]
fn pinned_forgecore_exposes_paged_kv_transaction_contracts() {
    assert_eq!(forge_core::CUDA_PAGED_KV_POPULATED_FORK_CONTRACT_VERSION, 1);
    assert_eq!(forge_core::PAGED_KV_MUTATION_INTEGRITY_CONTRACT_VERSION, 1);
    assert_eq!(
        forge_core::NATIVE_EXPERT_GROUP_ATOMICITY_CONTRACT_VERSION,
        1
    );
    assert_eq!(
        forge_core::CUDA_PAGED_KV_BYTE_TRANSACTION_CONTRACT_VERSION,
        1
    );
    assert_ne!(
        forge_core::GpuOperationSafetyState::FailedRolledBack,
        forge_core::GpuOperationSafetyState::FailedRetained
    );
}

#[test]
fn pinned_forgecore_exposes_transfer_cancellation_retirement_and_session_contracts() {
    assert_eq!(forge_core::GPU_CANCELLATION_CONTRACT_VERSION, 1);
    assert_eq!(forge_core::GPU_OWNER_RETIREMENT_CONTRACT_VERSION, 1);
    assert_eq!(forge_core::GPU_SESSION_RETIREMENT_CONTRACT_VERSION, 1);
    assert_eq!(
        ramforge_runtime::R12_4_FORGECORE_REV,
        EXPECTED_FORGECORE_REV
    );

    let token = forge_core::GpuCancellationRequest::new();
    assert_eq!(
        token.request_cancel(),
        forge_core::GpuCancellationOutcome::CancelledBeforeSubmission
    );
    assert!(token.is_cancelled());
    let mut queue = forge_core::GpuOwnerRetirementQueue::new();
    assert!(queue.owner_thread_is_current());
    let observation = queue.observation().expect("owner-thread observation");
    assert_eq!(
        observation.contract_version,
        forge_core::GPU_OWNER_RETIREMENT_CONTRACT_VERSION
    );
    assert_eq!(observation.pending, 0);
    assert_eq!(queue.try_shutdown().expect("empty queue").pending, 0);

    fn _cancellation_types(
        _outcome: forge_core::GpuCancellationOutcome,
        _request: &forge_core::GpuCancellationRequest,
        _submission: &forge_core::GpuCancellableSubmission<()>,
    ) {
    }
    fn _retirement_types(
        _outcome: forge_core::GpuOwnerRetirementOutcome,
        _queue_observation: forge_core::GpuOwnerRetirementObservation,
        _session_observation: forge_core::GpuSessionRetirementObservation,
    ) {
    }
    let _ = _cancellation_types;
    let _ = _retirement_types;
}

#[test]
fn workspace_has_no_direct_forge_sys_or_staging_dependency() {
    let root = workspace_root();
    for relative in [
        "Cargo.toml",
        "crates/ramforge-core/Cargo.toml",
        "crates/ramforge-runtime/Cargo.toml",
        "crates/ramforge-cli/Cargo.toml",
    ] {
        let manifest = std::fs::read_to_string(root.join(relative))
            .unwrap_or_else(|error| panic!("read {relative}: {error}"));
        for line in manifest.lines() {
            let trimmed = line.trim();
            if trimmed.starts_with('#') {
                continue;
            }
            let key = trimmed.split('=').next().unwrap_or("").trim();
            assert!(
                key != "forge-sys" && key != "forge-staging",
                "{relative} must not declare a direct {key} dependency"
            );
        }
    }
}
