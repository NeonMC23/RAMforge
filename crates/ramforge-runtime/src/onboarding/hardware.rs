//! Hardware state validation.
//!
//! Static hardware, software identity and dynamic availability have different
//! validity rules. This module makes those categories explicit instead of
//! treating one inventory snapshot as permanently true.

use serde::{Deserialize, Serialize};

use crate::profiling::HardwareProfile;

pub const HARDWARE_STATE_SCHEMA_VERSION: u32 = 1;
/// Static hardware facts are refreshed after this window when possible.
pub const STATIC_FRESHNESS_MS: u64 = 30 * 24 * 60 * 60 * 1000;
/// Software/driver identity can change after any update.
pub const SOFTWARE_FRESHNESS_MS: u64 = 7 * 24 * 60 * 60 * 1000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FactClass {
    Static,
    Software,
    Dynamic,
    Measured,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FactFreshness {
    Fresh,
    RefreshRecommended,
    Stale,
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HardwareFact {
    pub name: String,
    pub value: Option<String>,
    pub class: FactClass,
    pub freshness: FactFreshness,
    pub note: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HardwareValidity {
    pub static_freshness: FactFreshness,
    pub software_freshness: FactFreshness,
    pub dynamic_refresh_recommended: bool,
    pub missing: Vec<String>,
    pub warnings: Vec<String>,
    pub verified: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HardwareState {
    pub schema_version: u32,
    pub profile: HardwareProfile,
    pub facts: Vec<HardwareFact>,
    pub validity: HardwareValidity,
    pub observed_at_unix_ms: Option<u64>,
    pub validated_at_unix_ms: Option<u64>,
}

impl HardwareState {
    pub fn static_fingerprint(&self) -> &str {
        &self.profile.fingerprint
    }

    pub fn dynamic_available_ram(&self) -> Option<u64> {
        self.profile.available_ram_bytes
    }

    pub fn dynamic_available_vram(&self) -> Option<u64> {
        self.profile.max_free_vram_bytes()
    }

    /// Dynamic values are point-in-time observations. They are never used as
    /// identity and always require an explicit refresh when planning execution.
    pub fn refresh_is_recommended(&self) -> bool {
        self.validity.dynamic_refresh_recommended
    }
}

fn age_state(observed_at: Option<u64>, now: Option<u64>, limit: u64) -> FactFreshness {
    match (observed_at, now) {
        (Some(observed), Some(now)) => {
            let age = now.saturating_sub(observed);
            if age <= limit {
                FactFreshness::Fresh
            } else if age <= limit.saturating_mul(2) {
                FactFreshness::RefreshRecommended
            } else {
                FactFreshness::Stale
            }
        }
        _ => FactFreshness::Unknown,
    }
}

/// Validate an existing profile. This does not probe the system; callers that
/// need fresh dynamic values should collect a new `MachineProfile`.
pub fn validate_hardware(
    profile: &HardwareProfile,
    observed_at_unix_ms: Option<u64>,
    now_unix_ms: Option<u64>,
) -> HardwareState {
    let mut facts = Vec::new();
    let mut missing = Vec::new();
    let static_freshness = age_state(observed_at_unix_ms, now_unix_ms, STATIC_FRESHNESS_MS);
    let software_freshness = age_state(observed_at_unix_ms, now_unix_ms, SOFTWARE_FRESHNESS_MS);

    let mut push = |name: &str,
                    value: Option<String>,
                    class: FactClass,
                    freshness: FactFreshness,
                    note: &str| {
        facts.push(HardwareFact {
            name: name.to_string(),
            value,
            class,
            freshness,
            note: note.to_string(),
        });
    };

    push(
        "cpu.model",
        profile.cpu_model.clone(),
        FactClass::Static,
        static_freshness,
        "stable identity",
    );
    push(
        "cpu.physical_cores",
        profile.physical_cores.map(|value| value.to_string()),
        FactClass::Static,
        static_freshness,
        "stable identity",
    );
    push(
        "cpu.logical_cpus",
        profile.logical_cpus.map(|value| value.to_string()),
        FactClass::Static,
        static_freshness,
        "stable identity",
    );
    push(
        "ram.total",
        profile.total_ram_bytes.map(|value| value.to_string()),
        FactClass::Static,
        static_freshness,
        "stable capacity",
    );
    push(
        "ram.available",
        profile.available_ram_bytes.map(|value| value.to_string()),
        FactClass::Dynamic,
        FactFreshness::RefreshRecommended,
        "point-in-time; refresh before planning",
    );
    push(
        "os",
        Some(profile.os.clone()),
        FactClass::Software,
        software_freshness,
        "software environment",
    );
    push(
        "kernel",
        profile.kernel.clone(),
        FactClass::Software,
        software_freshness,
        "software environment",
    );
    push(
        "backends",
        (!profile.backends.is_empty()).then(|| profile.backends.join(",")),
        FactClass::Software,
        software_freshness,
        "registered native backends",
    );
    push(
        "storage.kind",
        profile.storage_kind.clone(),
        FactClass::Static,
        static_freshness,
        "storage class",
    );

    for gpu in &profile.gpus {
        push(
            &format!("gpu.{}.identity", gpu.id),
            Some(format!("{}:{}", gpu.backend, gpu.name)),
            FactClass::Static,
            static_freshness,
            "device identity",
        );
        push(
            &format!("gpu.{}.memory.total", gpu.id),
            gpu.total_bytes.map(|value| value.to_string()),
            FactClass::Static,
            static_freshness,
            "device capacity",
        );
        push(
            &format!("gpu.{}.memory.free", gpu.id),
            gpu.free_bytes.map(|value| value.to_string()),
            FactClass::Dynamic,
            FactFreshness::RefreshRecommended,
            "point-in-time; other processes may change it",
        );
        push(
            &format!("gpu.{}.selectable", gpu.id),
            Some(gpu.selectable.to_string()),
            FactClass::Software,
            software_freshness,
            "current backend can execute on this device",
        );
    }
    if profile.gpus.is_empty() {
        missing.push("gpus".to_string());
    }
    for fact in &facts {
        if fact.value.is_none() {
            missing.push(fact.name.clone());
        }
    }

    let mut warnings = Vec::new();
    if static_freshness != FactFreshness::Fresh {
        warnings.push("static hardware inventory is not fresh".to_string());
    }
    if software_freshness != FactFreshness::Fresh {
        warnings.push(
            "software/driver identity is not fresh; a runtime update may invalidate evidence"
                .to_string(),
        );
    }
    if profile.available_ram_bytes.is_none() {
        warnings.push("available RAM is unknown; feasibility must abstain".to_string());
    }
    if profile.gpus.iter().any(|gpu| gpu.free_bytes.is_none()) {
        warnings.push("free VRAM is unknown for at least one device".to_string());
    }
    if profile
        .gpus
        .iter()
        .any(|gpu| gpu.backend.eq_ignore_ascii_case("unavailable"))
    {
        warnings.push("at least one physical GPU has no registered execution backend".to_string());
    }

    HardwareState {
        schema_version: HARDWARE_STATE_SCHEMA_VERSION,
        profile: profile.clone(),
        facts,
        validity: HardwareValidity {
            static_freshness,
            software_freshness,
            dynamic_refresh_recommended: true,
            missing,
            warnings,
            verified: static_freshness == FactFreshness::Fresh
                && software_freshness == FactFreshness::Fresh,
        },
        observed_at_unix_ms,
        validated_at_unix_ms: now_unix_ms,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adaptive::environment::ExecutionEnvironment;

    fn profile() -> HardwareProfile {
        HardwareProfile {
            schema_version: 4,
            fingerprint: "hw".to_string(),
            cpu_model: Some("cpu".to_string()),
            physical_cores: Some(4),
            logical_cpus: Some(8),
            total_ram_bytes: Some(16 * 1024 * 1024 * 1024),
            available_ram_bytes: Some(8 * 1024 * 1024 * 1024),
            os: "linux".to_string(),
            kernel: Some("6.0".to_string()),
            gpus: Vec::new(),
            backends: vec!["cpu".to_string()],
            storage_kind: Some("nvme".to_string()),
            storage_read_bytes_per_second: None,
            cgroup_limit_bytes: None,
            execution_environment: ExecutionEnvironment {
                schema_version: 1,
                os: "linux".to_string(),
                kernel: Some("6.0".to_string()),
                ramforge_version: "test".to_string(),
                native_contract_version: 1,
                native_revision: None,
                backend_build: "cpu".to_string(),
                gpu_driver_version: None,
                cpu_feature_fingerprint: None,
                fingerprint: "env".to_string(),
            },
            notes: Vec::new(),
        }
    }

    #[test]
    fn dynamic_availability_always_needs_refresh() {
        let state = validate_hardware(&profile(), Some(1_000), Some(1_100));
        assert!(state.refresh_is_recommended());
        assert!(state.facts.iter().any(|fact| fact.name == "ram.available"
            && fact.class == FactClass::Dynamic
            && fact.freshness == FactFreshness::RefreshRecommended));
    }

    #[test]
    fn stale_software_is_reported() {
        let state = validate_hardware(
            &profile(),
            Some(1_000),
            Some(1_000 + SOFTWARE_FRESHNESS_MS + 1),
        );
        assert!(!state.validity.verified);
        assert!(state
            .validity
            .warnings
            .iter()
            .any(|warning| warning.contains("software")));
    }

    #[test]
    fn missing_values_are_not_invented() {
        let mut profile = profile();
        profile.available_ram_bytes = None;
        let state = validate_hardware(&profile, Some(1_000), Some(1_100));
        assert!(state
            .validity
            .missing
            .contains(&"ram.available".to_string()));
        assert!(state
            .validity
            .warnings
            .iter()
            .any(|warning| warning.contains("available RAM")));
    }
}
