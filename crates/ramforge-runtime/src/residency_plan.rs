//! Explicit residency planning across storage, RAM and VRAM.
//!
//! This module answers a planning question, not an execution question:
//! *where would each category of bytes live, what is the safety headroom, and
//! how much storage I/O does one forward pass need under stated assumptions?*
//!
//! It does not move data, pin pages, mount devices, or authorize writes. Every
//! numeric estimate names its origin. When a fact is missing the corresponding
//! field is `None` and an `unknowns` entry is added; missing telemetry is never
//! represented as zero.
//!
//! The estimate deliberately separates:
//! - weights that must be resident in host RAM,
//! - weights/staging assigned to device memory,
//! - KV cache placement (native-managed; this plan only budgets it),
//! - storage bytes that one forward may have to read.

use serde::{Deserialize, Serialize};

use crate::machine_profile::{MachineProfile, StorageKind};
use crate::model_requirements::{ModelRequirements, RequirementCertainty};
use crate::runtime_plan::RuntimePlan;

pub const RESIDENCY_PLAN_SCHEMA_VERSION: u32 = 1;
pub const RUNTIME_OVERHEAD_BYTES: u64 = 512 * 1024 * 1024;
pub const VRAM_OVERHEAD_BYTES: u64 = 256 * 1024 * 1024;
const RISK_FRACTION_BPS: u64 = 8_000;

/// Storage/memory tier. These are not interchangeable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TierKind {
    Hdd,
    SataSsd,
    UsbStorage,
    NvmeSsd,
    Network,
    MemoryBacked,
    Virtual,
    HostRam,
    Vram,
    Unknown,
}

impl TierKind {
    /// Conservative planning bandwidth used only when no measured value
    /// exists. These are order-of-magnitude defaults, explicitly labelled.
    pub fn conservative_read_bytes_per_second(self) -> Option<u64> {
        match self {
            Self::NvmeSsd => Some(2_000_000_000),
            Self::SataSsd => Some(450_000_000),
            Self::Hdd => Some(140_000_000),
            Self::UsbStorage => Some(90_000_000),
            Self::HostRam => Some(12_000_000_000),
            Self::Network | Self::MemoryBacked | Self::Virtual | Self::Vram | Self::Unknown => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DataState {
    Stored,
    Mapped,
    Resident,
    Staged,
    Pinned,
    InTransfer,
    Evicted,
    Unknown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResidencyAdmission {
    WithinBudget,
    WithinBudgetWithAssumptions,
    Risky,
    Infeasible,
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TierAllocation {
    pub tier: TierKind,
    pub device: Option<String>,
    pub capacity_bytes: Option<u64>,
    pub available_bytes: Option<u64>,
    pub assigned_bytes: u64,
    pub data_state: DataState,
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResidencyPlan {
    pub schema_version: u32,
    pub model_path: String,
    pub admission: ResidencyAdmission,
    pub storage_tier: TierKind,
    pub model_file_bytes: u64,
    /// Total host working set if every non-device weight were resident.
    pub host_required_bytes: Option<u64>,
    /// Bytes that cannot be reclaimed by the OS (KV, draft, runtime overhead,
    /// and any explicitly pinned window). File-backed weights are excluded.
    #[serde(default)]
    pub host_nonreclaimable_bytes: Option<u64>,
    /// Portion of the weights assumed to be resident in host RAM for admission
    /// and read-cost estimation. It is not a reservation.
    #[serde(default)]
    pub host_resident_window_bytes: Option<u64>,
    pub host_available_bytes: Option<u64>,
    pub vram_required_bytes: Option<u64>,
    pub vram_available_bytes: Option<u64>,
    pub kv_bytes: Option<u64>,
    pub draft_bytes: Option<u64>,
    pub gpu_layers: u32,
    pub cpu_layers: Option<u32>,
    pub weights_on_device_bytes: u64,
    pub weights_on_host_bytes: u64,
    /// Storage bytes one forward may read under the stated cache assumption.
    pub per_forward_storage_read_bytes: Option<u64>,
    pub estimated_read_bytes_per_second: Option<u64>,
    pub estimated_forward_read_ns: Option<u64>,
    pub read_estimate_origin: String,
    pub tiers: Vec<TierAllocation>,
    pub assumptions: Vec<String>,
    pub unknowns: Vec<String>,
    pub notes: Vec<String>,
}

impl ResidencyPlan {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != RESIDENCY_PLAN_SCHEMA_VERSION {
            return Err(format!(
                "unsupported residency plan schema {}",
                self.schema_version
            ));
        }
        if self.model_path.is_empty() {
            return Err("residency plan has no model path".to_string());
        }
        for tier in &self.tiers {
            if tier.assigned_bytes > tier.available_bytes.unwrap_or(u64::MAX) {
                // Not an error by itself, but it must have produced an
                // infeasible/risky admission rather than silently succeeding.
                if self.admission == ResidencyAdmission::WithinBudget {
                    return Err(format!(
                        "tier {} is over capacity but admission is within-budget",
                        tier.device.as_deref().unwrap_or("unknown")
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Build a residency plan for `plan` on `machine`.
///
/// `draft_bytes` is the draft model size when speculative decoding is planned.
/// `measured_read_bytes_per_second` should come from a real storage benchmark
/// for the model's filesystem; when absent, a tier default is used and labelled
/// as such.
pub fn plan_residency(
    machine: &MachineProfile,
    requirements: &ModelRequirements,
    plan: &RuntimePlan,
    draft_bytes: Option<u64>,
    measured_read_bytes_per_second: Option<u64>,
) -> ResidencyPlan {
    let model_path = plan.model_path.clone();
    let storage = machine
        .storage
        .iter()
        .find(|storage| {
            storage
                .local_path
                .as_deref()
                .is_some_and(|path| path == model_path || path.ends_with(&model_path))
        })
        .or_else(|| machine.storage.first());
    let storage_tier = storage
        .and_then(|storage| storage.storage_kind.as_ref().copied())
        .map(tier_from_storage_kind)
        .unwrap_or(TierKind::Unknown);
    let host_available = machine.memory.os_available_bytes.as_ref().copied();
    let cgroup_limit = machine.memory.cgroup.limit_bytes.as_ref().copied();
    let host_budget = match (host_available, cgroup_limit) {
        (Some(available), Some(limit)) => Some(available.min(limit)),
        (Some(available), None) => Some(available),
        (None, Some(limit)) => Some(limit),
        (None, None) => None,
    };

    let model_bytes = requirements.file_bytes.bytes.unwrap_or(0);
    let weights_bytes = requirements
        .fully_resident_weight_bytes
        .bytes
        .or(requirements.tensor_payload_bytes.bytes)
        .unwrap_or(model_bytes);
    let kv_bytes = requirements.kv_cache_bytes.bytes;
    let layers = requirements
        .architecture_info
        .as_ref()
        .and_then(|architecture| architecture.layer_count)
        .map(|layers| layers.saturating_add(1));
    let requested_gpu_layers = plan.effective.gpu_layers;
    let gpu_layers = layers
        .map(|layers| requested_gpu_layers.min(u32::try_from(layers).unwrap_or(u32::MAX)))
        .unwrap_or(requested_gpu_layers);
    let per_layer_bytes = layers
        .filter(|layers| *layers > 0)
        .map(|layers| weights_bytes / u64::from(layers))
        .unwrap_or(0);
    let weights_on_device = per_layer_bytes.saturating_mul(u64::from(gpu_layers));
    let weights_on_host = weights_bytes.saturating_sub(weights_on_device);
    let kv_on_device = if plan.effective.offload_kqv && gpu_layers > 0 {
        kv_bytes.unwrap_or(0)
    } else {
        0
    };
    let host_nonreclaimable = if kv_on_device > 0 {
        0
    } else {
        kv_bytes.unwrap_or(0)
    }
    .saturating_add(draft_bytes.unwrap_or(0))
    .saturating_add(RUNTIME_OVERHEAD_BYTES);
    let host_required = weights_on_host.saturating_add(host_nonreclaimable);
    // An oversized file-backed mapping is reclaimable. Admission therefore
    // compares non-reclaimable bytes, and only the estimated resident window
    // is treated as occupied RAM.
    let host_resident_window = match host_budget {
        Some(available) => {
            let usable = available.saturating_sub(host_nonreclaimable);
            if weights_on_host <= usable {
                weights_on_host
            } else {
                usable.min(weights_on_host)
            }
        }
        None => 0,
    };
    let vram_required = if gpu_layers > 0 {
        Some(
            weights_on_device
                .saturating_add(kv_on_device)
                .saturating_add(VRAM_OVERHEAD_BYTES),
        )
    } else {
        Some(0)
    };
    let vram_available = machine
        .devices
        .iter()
        .filter(|device| device.kind != "cpu" && device.selectable)
        .filter_map(|device| device.memory_free_bytes.as_ref().copied())
        .max();

    let (mut admission, mut assumptions, mut unknowns) = admission(
        host_nonreclaimable,
        host_budget,
        vram_required,
        vram_available,
        requirements.kv_cache_bytes.certainty,
        gpu_layers,
        machine,
    );

    let (per_forward_storage_read_bytes, estimated_read_bytes_per_second, read_estimate_origin) =
        estimate_forward_read(
            weights_on_host,
            host_budget,
            storage_tier,
            measured_read_bytes_per_second,
            &mut assumptions,
            &mut unknowns,
        );
    if per_forward_storage_read_bytes.is_some_and(|bytes| bytes > 0)
        && admission == ResidencyAdmission::WithinBudget
    {
        admission = ResidencyAdmission::WithinBudgetWithAssumptions;
        assumptions.push(
            "model weights exceed the resident window; each forward pass requires storage reads"
                .to_string(),
        );
    }
    let estimated_forward_read_ns = per_forward_storage_read_bytes
        .zip(estimated_read_bytes_per_second)
        .map(|(bytes, bytes_per_second)| {
            if bytes_per_second == 0 {
                0
            } else {
                bytes.saturating_mul(1_000_000_000) / bytes_per_second
            }
        });

    let mut tiers = Vec::new();
    if let Some(storage) = storage {
        tiers.push(TierAllocation {
            tier: storage_tier,
            device: storage.device_name.as_ref().cloned(),
            capacity_bytes: storage.capacity_bytes.as_ref().copied(),
            available_bytes: storage.available_bytes.as_ref().copied(),
            assigned_bytes: model_bytes.saturating_add(draft_bytes.unwrap_or(0)),
            data_state: DataState::Stored,
            detail: "model and draft files; reads are demand-paged or staged by policy".to_string(),
        });
    }
    tiers.push(TierAllocation {
        tier: TierKind::HostRam,
        device: Some("host".to_string()),
        capacity_bytes: machine.memory.physical_total_bytes.as_ref().copied(),
        available_bytes: host_budget,
        assigned_bytes: host_resident_window.saturating_add(host_nonreclaimable),
        data_state: if host_resident_window >= weights_on_host {
            DataState::Resident
        } else {
            DataState::Mapped
        },
        detail: "estimated resident window + non-reclaimable KV/draft/overhead; file pages remain reclaimable".to_string(),
    });
    if gpu_layers > 0 {
        tiers.push(TierAllocation {
            tier: TierKind::Vram,
            device: machine
                .devices
                .iter()
                .find(|device| device.kind != "cpu" && device.selectable)
                .map(|device| device.name.clone()),
            capacity_bytes: machine
                .devices
                .iter()
                .filter(|device| device.kind != "cpu" && device.selectable)
                .filter_map(|device| device.memory_total_bytes.as_ref().copied())
                .max(),
            available_bytes: vram_available,
            assigned_bytes: vram_required.unwrap_or(0),
            data_state: DataState::Staged,
            detail:
                "requested layer placement; native readback is required before calling it applied"
                    .to_string(),
        });
    }
    if machine
        .storage_devices
        .iter()
        .any(|device| device.is_rotational())
    {
        notes_rotational(&mut assumptions);
    }

    ResidencyPlan {
        schema_version: RESIDENCY_PLAN_SCHEMA_VERSION,
        model_path,
        admission,
        storage_tier,
        model_file_bytes: model_bytes,
        host_required_bytes: Some(host_required),
        host_nonreclaimable_bytes: Some(host_nonreclaimable),
        host_resident_window_bytes: Some(host_resident_window),
        host_available_bytes: host_budget,
        vram_required_bytes: vram_required,
        vram_available_bytes: vram_available,
        kv_bytes,
        draft_bytes,
        gpu_layers,
        cpu_layers: layers.map(|layers| layers.saturating_sub(u64::from(gpu_layers)) as u32),
        weights_on_device_bytes: weights_on_device,
        weights_on_host_bytes: weights_on_host,
        per_forward_storage_read_bytes,
        estimated_read_bytes_per_second,
        estimated_forward_read_ns,
        read_estimate_origin,
        tiers,
        assumptions,
        unknowns,
        notes: vec![
            "Planning only: no allocation, staging, pinning, eviction or mount is performed."
                .to_string(),
            "File-backed pages are reclaimable; a host requirement is not an OS reservation."
                .to_string(),
            "KV placement is native-managed; this plan budgets bytes, not ownership.".to_string(),
        ],
    }
}

fn notes_rotational(assumptions: &mut Vec<String>) {
    assumptions.push(
        "Rotational storage was detected in this machine; its estimate uses an HDD/USB tier default unless a measured read rate was supplied."
            .to_string(),
    );
}

#[allow(clippy::too_many_arguments)]
fn admission(
    host_nonreclaimable: u64,
    host_available: Option<u64>,
    vram_required: Option<u64>,
    vram_available: Option<u64>,
    kv_certainty: RequirementCertainty,
    gpu_layers: u32,
    machine: &MachineProfile,
) -> (ResidencyAdmission, Vec<String>, Vec<String>) {
    let mut assumptions = Vec::new();
    let mut unknowns = Vec::new();
    let mut admission = ResidencyAdmission::WithinBudget;
    if kv_certainty == RequirementCertainty::Unknown {
        unknowns.push(
            "KV cache bytes are unknown; host/VRAM requirements are lower bounds".to_string(),
        );
        admission = ResidencyAdmission::WithinBudgetWithAssumptions;
    }
    match host_available {
        Some(available) if available > 0 => {
            if host_nonreclaimable > available {
                admission = ResidencyAdmission::Infeasible;
                assumptions.push(format!(
                    "non-reclaimable host requirement {} exceeds observed available {}",
                    host_nonreclaimable, available
                ));
            } else if host_nonreclaimable.saturating_mul(10_000)
                > available.saturating_mul(RISK_FRACTION_BPS)
            {
                if admission == ResidencyAdmission::WithinBudget {
                    admission = ResidencyAdmission::Risky;
                }
                assumptions.push(format!(
                    "non-reclaimable host requirement uses more than 80% of observed available memory ({} of {})",
                    host_nonreclaimable, available
                ));
            }
        }
        _ => {
            unknowns.push("available host memory is unknown".to_string());
            admission = ResidencyAdmission::Unknown;
        }
    }
    if gpu_layers > 0 {
        match (vram_required, vram_available) {
            (Some(required), Some(available)) if available > 0 => {
                if required > available {
                    admission = ResidencyAdmission::Infeasible;
                    assumptions.push(format!(
                        "VRAM requirement {} exceeds observed free {}",
                        required, available
                    ));
                } else if required.saturating_mul(10_000)
                    > available.saturating_mul(RISK_FRACTION_BPS)
                    && admission == ResidencyAdmission::WithinBudget
                {
                    admission = ResidencyAdmission::Risky;
                    assumptions.push(format!(
                        "VRAM requirement uses more than 80% of observed free ({} of {})",
                        required, available
                    ));
                }
            }
            _ => {
                unknowns.push("free VRAM is unknown for the selected device".to_string());
                admission = ResidencyAdmission::Unknown;
            }
        }
    }
    if machine.memory.cgroup.limit_bytes.as_ref().is_some() {
        assumptions.push(
            "cgroup memory limit participates when present; it is a hard ceiling, not a target"
                .to_string(),
        );
    }
    (admission, assumptions, unknowns)
}

fn estimate_forward_read(
    weights_on_host: u64,
    host_available: Option<u64>,
    storage_tier: TierKind,
    measured: Option<u64>,
    assumptions: &mut Vec<String>,
    unknowns: &mut Vec<String>,
) -> (Option<u64>, Option<u64>, String) {
    let Some(available) = host_available else {
        unknowns
            .push("cannot estimate page-cache retention without available host memory".to_string());
        return (
            None,
            measured.or_else(|| storage_tier.conservative_read_bytes_per_second()),
            "unknown".to_string(),
        );
    };
    // If the file fits, assume page-cache residency. If it does not, a
    // sequential LRU scan is known to retain far less than all free RAM, so the
    // estimate retains only half of available memory and reads the rest. This
    // is a planning assumption, not an observation.
    let cacheable = if weights_on_host <= available.saturating_mul(9) / 10 {
        weights_on_host
    } else {
        weights_on_host.min(available / 2)
    };
    let read_bytes = weights_on_host.saturating_sub(cacheable);
    assumptions.push(format!(
        "per-forward storage reads assume the page cache retains up to {} of the {} non-device weight bytes{}; no pinning or mlock is claimed",
        cacheable,
        weights_on_host,
        if weights_on_host > cacheable {
            " (half of available RAM for an oversized sequential scan)"
        } else {
            " (the file fits in available RAM)"
        }
    ));
    let (bps, origin) = match measured {
        Some(bps) if bps > 0 => (Some(bps), "measured storage read benchmark".to_string()),
        _ => match storage_tier.conservative_read_bytes_per_second() {
            Some(bps) => (
                Some(bps),
                format!("tier default for {storage_tier:?}; not measured on this device"),
            ),
            None => {
                unknowns
                    .push("no measured or tier-default storage bandwidth is available".to_string());
                (None, "unknown".to_string())
            }
        },
    };
    (Some(read_bytes), bps, origin)
}

pub fn tier_from_storage_kind(kind: StorageKind) -> TierKind {
    match kind {
        StorageKind::Rotational => TierKind::Hdd,
        StorageKind::SolidState => TierKind::SataSsd,
        StorageKind::Nvme => TierKind::NvmeSsd,
        StorageKind::Network => TierKind::Network,
        StorageKind::MemoryBacked => TierKind::MemoryBacked,
        StorageKind::Virtual => TierKind::Virtual,
        StorageKind::Unknown => TierKind::Unknown,
    }
}

/// Transport-aware refinement used when the block-device inventory is
/// available. A rotational USB drive should not be planned like an internal
/// SATA HDD.
pub fn refine_tier_for_device(
    kind: StorageKind,
    transport: Option<crate::machine_profile::StorageTransport>,
) -> TierKind {
    use crate::machine_profile::StorageTransport;
    match (kind, transport) {
        (StorageKind::Rotational, Some(StorageTransport::Usb)) => TierKind::UsbStorage,
        (StorageKind::SolidState, Some(StorageTransport::Usb)) => TierKind::UsbStorage,
        _ => tier_from_storage_kind(kind),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tier_defaults_are_conservative_and_ordered() {
        let nvme = TierKind::NvmeSsd
            .conservative_read_bytes_per_second()
            .unwrap();
        let sata = TierKind::SataSsd
            .conservative_read_bytes_per_second()
            .unwrap();
        let hdd = TierKind::Hdd.conservative_read_bytes_per_second().unwrap();
        let usb = TierKind::UsbStorage
            .conservative_read_bytes_per_second()
            .unwrap();
        assert!(nvme > sata);
        assert!(sata > hdd);
        assert!(hdd > usb);
        assert!(TierKind::Unknown
            .conservative_read_bytes_per_second()
            .is_none());
    }

    #[test]
    fn usb_rotational_is_not_planned_as_internal_sata() {
        use crate::machine_profile::StorageTransport;
        assert_eq!(
            refine_tier_for_device(StorageKind::Rotational, Some(StorageTransport::Usb)),
            TierKind::UsbStorage
        );
        assert_eq!(
            refine_tier_for_device(StorageKind::Rotational, Some(StorageTransport::Sata)),
            TierKind::Hdd
        );
    }

    #[test]
    fn measured_bandwidth_wins_over_tier_default() {
        let mut assumptions = Vec::new();
        let mut unknowns = Vec::new();
        let (bytes, bps, origin) = estimate_forward_read(
            10 << 30,
            Some(4 << 30),
            TierKind::Hdd,
            Some(3_000_000_000),
            &mut assumptions,
            &mut unknowns,
        );
        assert_eq!(bytes, Some((10u64 << 30).saturating_sub(4u64 << 29)));
        assert_eq!(bps, Some(3_000_000_000));
        assert!(origin.contains("measured"));
        assert!(unknowns.is_empty());
    }

    #[test]
    fn missing_bandwidth_stays_unknown() {
        let mut assumptions = Vec::new();
        let mut unknowns = Vec::new();
        let (_, bps, origin) = estimate_forward_read(
            1 << 30,
            Some(4 << 30),
            TierKind::Unknown,
            None,
            &mut assumptions,
            &mut unknowns,
        );
        assert!(bps.is_none());
        assert_eq!(origin, "unknown");
        assert!(!unknowns.is_empty());
    }

    #[test]
    fn plan_requires_the_current_schema() {
        let plan = ResidencyPlan {
            schema_version: RESIDENCY_PLAN_SCHEMA_VERSION + 1,
            model_path: "m".to_string(),
            admission: ResidencyAdmission::Unknown,
            storage_tier: TierKind::Unknown,
            model_file_bytes: 0,
            host_required_bytes: None,
            host_nonreclaimable_bytes: None,
            host_resident_window_bytes: None,
            host_available_bytes: None,
            vram_required_bytes: None,
            vram_available_bytes: None,
            kv_bytes: None,
            draft_bytes: None,
            gpu_layers: 0,
            cpu_layers: None,
            weights_on_device_bytes: 0,
            weights_on_host_bytes: 0,
            per_forward_storage_read_bytes: None,
            estimated_read_bytes_per_second: None,
            estimated_forward_read_ns: None,
            read_estimate_origin: "unknown".to_string(),
            tiers: Vec::new(),
            assumptions: Vec::new(),
            unknowns: Vec::new(),
            notes: Vec::new(),
        };
        assert!(plan.validate().is_err());
    }
}
