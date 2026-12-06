//! Unified, capability-aware residency model for R8.
//!
//! The planner is pure decision logic. It never claims that a resource moved
//! unless a supported transition is executed and verified by the native layer.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

pub const RESIDENCY_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryTier {
    Vram,
    HostRam,
    PinnedHost,
    PageCache,
    Storage,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResourceKind {
    Weights,
    Layer,
    Tensor,
    KvSequence,
    PrefixState,
    Expert,
    Scratch,
    Staging,
    IoBuffer,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResidencyState {
    Unknown,
    Resident,
    Prefetching,
    Transferring,
    Evicting,
    Released,
    Failed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CapabilityStatus {
    Supported,
    Conditional,
    Unsupported,
    Unknown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResidencyOperation {
    InitialLayerPlacement,
    KvPlacementAtContextCreation,
    PageRelease,
    PinnedStaging,
    HostToDeviceTransfer,
    DeviceToHostTransfer,
    DynamicWeightMove,
    DynamicKvMove,
    ExpertLoadUnload,
    PrefixSerializeRestore,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapabilityContract {
    pub operation: ResidencyOperation,
    pub status: CapabilityStatus,
    pub preconditions: Vec<String>,
    pub failure_semantics: String,
    pub observable: bool,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapabilityMatrix {
    pub native_pin: String,
    pub contracts: Vec<CapabilityContract>,
    pub limitations: Vec<String>,
}

impl CapabilityMatrix {
    /// Facts verified against the pinned native source and forgeCORE APIs.
    pub fn pinned() -> Self {
        let contract = |operation,
                        status,
                        preconditions: &[&str],
                        observable,
                        failure: &str,
                        notes: &[&str]| {
            CapabilityContract {
                operation,
                status,
                preconditions: preconditions
                    .iter()
                    .map(|value| value.to_string())
                    .collect(),
                failure_semantics: failure.to_string(),
                observable,
                notes: notes.iter().map(|value| value.to_string()).collect(),
            }
        };
        Self {
            native_pin: "7fe450e19305b828c199d602c23a8337aaa1f03b".to_string(),
            contracts: vec![
                contract(
                    ResidencyOperation::InitialLayerPlacement,
                    CapabilityStatus::Supported,
                    &[
                        "model load",
                        "backend exposes the layer device",
                        "GPU layers requested",
                    ],
                    true,
                    "load fails or the layer remains on its selected device",
                    &["static placement at model load; not dynamic migration"],
                ),
                contract(
                    ResidencyOperation::KvPlacementAtContextCreation,
                    CapabilityStatus::Supported,
                    &[
                        "context creation",
                        "offload_kqv selected",
                        "layer device known",
                    ],
                    true,
                    "context creation fails or KV follows the layer device",
                    &["measured host/device KV split in R6.1"],
                ),
                contract(
                    ResidencyOperation::PageRelease,
                    CapabilityStatus::Supported,
                    &[
                        "file-backed mapping",
                        "no active operation",
                        "validated page range",
                    ],
                    true,
                    "advisory release; resident RSS reduction is not guaranteed",
                    &["R4 contract; logical ownership is retained"],
                ),
                contract(
                    ResidencyOperation::PinnedStaging,
                    CapabilityStatus::Supported,
                    &[
                        "forge-staging engine",
                        "CUDA driver available",
                        "bounded capacity",
                    ],
                    true,
                    "typed staging error; no silent pageable fallback",
                    &["host_staging.rs and forge-staging"],
                ),
                contract(
                    ResidencyOperation::HostToDeviceTransfer,
                    CapabilityStatus::Supported,
                    &[
                        "source host buffer",
                        "destination device buffer or device pointer",
                    ],
                    true,
                    "typed transfer error; caller must verify completion",
                    &["requires explicit wait before source reuse"],
                ),
                contract(
                    ResidencyOperation::DeviceToHostTransfer,
                    CapabilityStatus::Supported,
                    &["source device buffer", "destination host buffer"],
                    true,
                    "typed transfer error; caller must verify completion",
                    &["requires explicit wait before destination use"],
                ),
                contract(
                    ResidencyOperation::DynamicWeightMove,
                    CapabilityStatus::Unsupported,
                    &["no safe native relocation API at the pin"],
                    false,
                    "unsupported; reject rather than simulate",
                    &["R4 established lack of safe dynamic weight/layer movement"],
                ),
                contract(
                    ResidencyOperation::DynamicKvMove,
                    CapabilityStatus::Unsupported,
                    &["no safe native KV relocation API at the pin"],
                    false,
                    "unsupported; reject rather than simulate",
                    &["KV placement is creation-time/static"],
                ),
                contract(
                    ResidencyOperation::ExpertLoadUnload,
                    CapabilityStatus::Unsupported,
                    &["no safe native expert transfer API at the pin"],
                    false,
                    "unsupported; MoE residency remains advisory",
                    &["routing observability exists; expert movement does not"],
                ),
                contract(
                    ResidencyOperation::PrefixSerializeRestore,
                    CapabilityStatus::Conditional,
                    &[
                        "state export/import APIs exist",
                        "compatible context and model identity",
                    ],
                    true,
                    "state import rejects corrupt or incompatible bytes",
                    &[
                        "state serialization is not residency",
                        "cross-session retention policy is not implemented",
                    ],
                ),
            ],
            limitations: vec![
                "dynamic weight, layer, KV and expert movement are not supported".to_string(),
                "transfers are primitives; a transfer alone is not a residency manager".to_string(),
                "page release is advisory and does not prove RSS reduction".to_string(),
            ],
        }
    }

    pub fn status(&self, operation: ResidencyOperation) -> CapabilityStatus {
        self.contracts
            .iter()
            .find(|contract| contract.operation == operation)
            .map(|contract| contract.status)
            .unwrap_or(CapabilityStatus::Unknown)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TierState {
    pub tier: MemoryTier,
    pub capacity_bytes: Option<u64>,
    pub free_bytes: Option<u64>,
    pub reserved_bytes: u64,
    pub pressure_bps: Option<u32>,
    pub measured_read_bytes_per_second: Option<u64>,
    pub measured_write_bytes_per_second: Option<u64>,
}

impl TierState {
    pub fn available_bytes(&self) -> Option<u64> {
        self.free_bytes
            .map(|free| free.saturating_sub(self.reserved_bytes))
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResourceDescriptor {
    pub id: String,
    pub kind: ResourceKind,
    pub model_fingerprint: Option<String>,
    pub bytes: u64,
    pub current_tier: MemoryTier,
    pub allowed_tiers: Vec<MemoryTier>,
    pub state: ResidencyState,
    pub priority: u8,
    pub access_count: u64,
    pub last_access_ms: Option<u64>,
    pub estimated_transfer_ns: Option<u64>,
    pub estimated_reload_ns: Option<u64>,
    pub immutable: bool,
    pub pinned: bool,
    pub active_requests: u32,
    pub reconstructable: bool,
    pub dependencies: Vec<String>,
    pub provenance: String,
}

impl ResourceDescriptor {
    pub fn active(&self) -> bool {
        self.active_requests > 0
    }

    pub fn movable_at_runtime(&self) -> bool {
        matches!(
            self.kind,
            ResourceKind::Staging | ResourceKind::IoBuffer | ResourceKind::Scratch
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResidencyObjective {
    MinLatency,
    MaxThroughput,
    MinMemoryPressure,
    MinTransfer,
    MaxFeasibility,
    Balanced,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DecisionConfidence {
    Measured,
    NativeContract,
    Analytical,
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResidencyAction {
    Keep,
    Prefetch { destination: MemoryTier },
    Evict,
    Reload { destination: MemoryTier },
    Reject { reason: String },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResidencyDecision {
    pub resource_id: String,
    pub kind: ResourceKind,
    pub current_tier: MemoryTier,
    pub action: ResidencyAction,
    pub reason: String,
    pub confidence: DecisionConfidence,
    pub estimated_transfer_bytes: u64,
    pub estimated_transfer_ns: Option<u64>,
    pub estimated_reload_ns: Option<u64>,
    pub score: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TierPlanSummary {
    pub tier: MemoryTier,
    pub used_bytes: u64,
    pub available_bytes: Option<u64>,
    pub projected_used_bytes: u64,
    pub projected_available_bytes: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResidencyPlan {
    pub schema_version: u32,
    pub objective: ResidencyObjective,
    pub feasible: bool,
    pub infeasible_reasons: Vec<String>,
    pub decisions: Vec<ResidencyDecision>,
    pub tiers: Vec<TierPlanSummary>,
    pub explanations: Vec<String>,
    pub limitations: Vec<String>,
}

impl ResidencyPlan {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != RESIDENCY_SCHEMA_VERSION {
            return Err(format!(
                "unsupported residency plan schema {}",
                self.schema_version
            ));
        }
        if self.feasible && !self.infeasible_reasons.is_empty() {
            return Err("feasible plan carries infeasibility reasons".to_string());
        }
        Ok(())
    }
}

pub struct ResidencyPlanner {
    capabilities: CapabilityMatrix,
}

impl ResidencyPlanner {
    pub fn new(capabilities: CapabilityMatrix) -> Self {
        Self { capabilities }
    }

    pub fn capabilities(&self) -> &CapabilityMatrix {
        &self.capabilities
    }

    pub fn plan(
        &self,
        resources: &[ResourceDescriptor],
        tiers: &[TierState],
        objective: ResidencyObjective,
    ) -> ResidencyPlan {
        let mut decisions = Vec::new();
        let mut projected = BTreeMap::<MemoryTier, u64>::new();
        for resource in resources {
            if resource.state == ResidencyState::Resident {
                *projected.entry(resource.current_tier).or_insert(0) += resource.bytes;
            }
        }
        let tier_map = tiers
            .iter()
            .map(|tier| (tier.tier, tier))
            .collect::<BTreeMap<_, _>>();
        let host_capacity = tier_map
            .get(&MemoryTier::HostRam)
            .and_then(|tier| tier.capacity_bytes)
            .unwrap_or(0);
        let vram_capacity = tier_map
            .get(&MemoryTier::Vram)
            .and_then(|tier| tier.capacity_bytes)
            .unwrap_or(0);
        let prefetch_allowed = matches!(
            objective,
            ResidencyObjective::MinLatency
                | ResidencyObjective::MaxThroughput
                | ResidencyObjective::Balanced
        );
        let mut explanations = vec![format!(
            "objective {:?} evaluated {} resources and {} tiers (prefetch={}, host_capacity={}, vram_capacity={})",
            objective,
            resources.len(),
            tiers.len(),
            prefetch_allowed,
            host_capacity,
            vram_capacity
        )];
        // Evict eligible inactive resources under pressure or when the
        // projected host usage exceeds capacity. Active, pinned, immutable and
        // non-reconstructable resources are never candidates.
        let mut eviction_candidates = resources
            .iter()
            .filter(|resource| {
                resource.state == ResidencyState::Resident
                    && resource.current_tier == MemoryTier::HostRam
                    && !resource.active()
                    && !resource.pinned
                    && resource.reconstructable
                    && !resource.immutable
                    && matches!(
                        resource.kind,
                        ResourceKind::Scratch
                            | ResourceKind::Staging
                            | ResourceKind::IoBuffer
                            | ResourceKind::PrefixState
                    )
            })
            .collect::<Vec<_>>();
        eviction_candidates.sort_by(|left, right| {
            let left_score = left
                .access_count
                .saturating_mul(1_000)
                .saturating_add(left.bytes / 1024 / 1024);
            let right_score = right
                .access_count
                .saturating_mul(1_000)
                .saturating_add(right.bytes / 1024 / 1024);
            left_score
                .cmp(&right_score)
                .then_with(|| left.id.cmp(&right.id))
        });
        let host_pressure = tier_map
            .get(&MemoryTier::HostRam)
            .and_then(|tier| tier.pressure_bps)
            .unwrap_or(0);
        let projected_host = projected.get(&MemoryTier::HostRam).copied().unwrap_or(0);
        let pressure_threshold = match objective {
            ResidencyObjective::MinMemoryPressure => 5_000,
            ResidencyObjective::MaxFeasibility => 0,
            ResidencyObjective::MinTransfer => 9_000,
            _ => 8_500,
        };
        let need_reclaim = host_pressure >= pressure_threshold
            || (host_capacity > 0 && projected_host > host_capacity);
        let mut evicted = BTreeSet::new();
        if need_reclaim {
            for resource in eviction_candidates {
                let reclaim = resource.bytes;
                decisions.push(ResidencyDecision {
                    resource_id: resource.id.clone(),
                    kind: resource.kind,
                    current_tier: resource.current_tier,
                    action: ResidencyAction::Evict,
                    reason: format!(
                        "host pressure {} bps; inactive reconstructable resource with access_count {}",
                        host_pressure, resource.access_count
                    ),
                    confidence: DecisionConfidence::Analytical,
                    estimated_transfer_bytes: reclaim,
                    estimated_transfer_ns: None,
                    estimated_reload_ns: resource.estimated_reload_ns,
                    score: -(reclaim as i64),
                });
                projected
                    .entry(resource.current_tier)
                    .and_modify(|used| *used = used.saturating_sub(reclaim));
                evicted.insert(resource.id.clone());
                explanations.push(format!(
                    "evict {} to reclaim {} bytes under host pressure",
                    resource.id, reclaim
                ));
                let projected_host_after = projected
                    .get(&MemoryTier::HostRam)
                    .copied()
                    .unwrap_or(0);
                let target = if objective == ResidencyObjective::MaxFeasibility {
                    host_capacity
                } else {
                    host_capacity.saturating_mul(95) / 100
                };
                if projected_host_after <= target
                    && (host_pressure < pressure_threshold
                        || objective == ResidencyObjective::MaxFeasibility)
                {
                    break;
                }
            }
        }
        for resource in resources {
            if evicted.contains(&resource.id) || resource.state != ResidencyState::Resident {
                continue;
            }
            let (min_access, min_priority) = match objective {
                ResidencyObjective::MinLatency => (2, 160),
                ResidencyObjective::MaxThroughput => (2, 100),
                ResidencyObjective::Balanced => (2, 128),
                _ => (u64::MAX, u8::MAX),
            };
            let should_prefetch = prefetch_allowed
                && matches!(resource.kind, ResourceKind::Layer | ResourceKind::Tensor)
                && resource.current_tier == MemoryTier::HostRam
                && resource.allowed_tiers.contains(&MemoryTier::Vram)
                && resource.access_count >= min_access
                && resource.priority >= min_priority
                && !resource.active();
            if should_prefetch {
                let can_move = self
                    .capabilities
                    .status(ResidencyOperation::InitialLayerPlacement)
                    == CapabilityStatus::Supported;
                if !can_move {
                    decisions.push(ResidencyDecision {
                        resource_id: resource.id.clone(),
                        kind: resource.kind,
                        current_tier: resource.current_tier,
                        action: ResidencyAction::Keep,
                        reason: "static layer placement is unavailable for this backend"
                            .to_string(),
                        confidence: DecisionConfidence::NativeContract,
                        estimated_transfer_bytes: 0,
                        estimated_transfer_ns: None,
                        estimated_reload_ns: None,
                        score: 0,
                    });
                    continue;
                }
                let projected_vram = projected.get(&MemoryTier::Vram).copied().unwrap_or(0);
                let available = tier_map
                    .get(&MemoryTier::Vram)
                    .and_then(|tier| tier.free_bytes)
                    .map(|free| free.saturating_sub(projected_vram));
                let fits = available
                    .map(|bytes| bytes >= resource.bytes)
                    .unwrap_or(false);
                if fits {
                    let transfer_ns = resource.estimated_transfer_ns.or_else(|| {
                        tier_map
                            .get(&MemoryTier::Vram)
                            .and_then(|tier| tier.measured_write_bytes_per_second)
                            .filter(|rate| *rate > 0)
                            .map(|rate| {
                                resource
                                    .bytes
                                    .saturating_mul(1_000_000_000)
                                    .checked_div(rate)
                                    .unwrap_or(u64::MAX)
                            })
                    });
                    decisions.push(ResidencyDecision {
                        resource_id: resource.id.clone(),
                        kind: resource.kind,
                        current_tier: resource.current_tier,
                        action: ResidencyAction::Prefetch {
                            destination: MemoryTier::Vram,
                        },
                        reason: format!(
                            "static load-time placement opportunity: priority {}, access_count {}, {:.1} MiB",
                            resource.priority,
                            resource.access_count,
                            resource.bytes as f64 / 1024.0 / 1024.0
                        ),
                        confidence: DecisionConfidence::Analytical,
                        estimated_transfer_bytes: resource.bytes,
                        estimated_transfer_ns: transfer_ns,
                        estimated_reload_ns: resource.estimated_reload_ns,
                        score: i64::from(resource.priority),
                    });
                    *projected.entry(MemoryTier::Vram).or_insert(0) += resource.bytes;
                    *projected.entry(resource.current_tier).or_insert(0) = projected
                        .get(&resource.current_tier)
                        .copied()
                        .unwrap_or(0)
                        .saturating_sub(resource.bytes);
                    explanations.push(format!(
                        "prefetch {} to VRAM as static load-time placement",
                        resource.id
                    ));
                } else {
                    decisions.push(ResidencyDecision {
                        resource_id: resource.id.clone(),
                        kind: resource.kind,
                        current_tier: resource.current_tier,
                        action: ResidencyAction::Keep,
                        reason: tier_map
                            .get(&MemoryTier::Vram)
                            .and_then(|tier| tier.available_bytes())
                            .map(|available| {
                                format!(
                                    "VRAM available {available} bytes is below resource {} bytes",
                                    resource.bytes
                                )
                            })
                            .unwrap_or_else(|| "VRAM capacity is unknown".to_string()),
                        confidence: DecisionConfidence::Analytical,
                        estimated_transfer_bytes: 0,
                        estimated_transfer_ns: None,
                        estimated_reload_ns: None,
                        score: 0,
                    });
                }
            } else {
                decisions.push(ResidencyDecision {
                    resource_id: resource.id.clone(),
                    kind: resource.kind,
                    current_tier: resource.current_tier,
                    action: ResidencyAction::Keep,
                    reason: if resource.active() {
                        "resource is in use by an active request".to_string()
                    } else if resource.pinned {
                        "resource is pinned".to_string()
                    } else if resource.immutable {
                        "resource is immutable".to_string()
                    } else if resource.kind == ResourceKind::KvSequence {
                        "dynamic KV movement is unsupported at the pin".to_string()
                    } else if resource.kind == ResourceKind::Expert {
                        "expert load/unload is unsupported at the pin".to_string()
                    } else {
                        "no policy benefit justified a transition".to_string()
                    },
                    confidence: DecisionConfidence::NativeContract,
                    estimated_transfer_bytes: 0,
                    estimated_transfer_ns: None,
                    estimated_reload_ns: resource.estimated_reload_ns,
                    score: 0,
                });
            }
        }
        let mut tier_summaries = Vec::new();
        for tier in tiers {
            let used = projected.get(&tier.tier).copied().unwrap_or(0);
            let projected_available = tier
                .capacity_bytes
                .map(|capacity| capacity.saturating_sub(used));
            tier_summaries.push(TierPlanSummary {
                tier: tier.tier,
                used_bytes: used,
                available_bytes: tier.available_bytes(),
                projected_used_bytes: used,
                projected_available_bytes: projected_available,
            });
        }
        let projected_host_final = projected.get(&MemoryTier::HostRam).copied().unwrap_or(0);
        let projected_vram_final = projected.get(&MemoryTier::Vram).copied().unwrap_or(0);
        let mut infeasible_reasons = Vec::new();
        if host_capacity == 0 && projected_host_final > 0 {
            infeasible_reasons.push(
                "host capacity is unknown but host-resident resources exist".to_string(),
            );
        }
        if vram_capacity == 0 && projected_vram_final > 0 {
            infeasible_reasons.push(
                "VRAM capacity is unknown but VRAM-resident resources exist".to_string(),
            );
        }
        if host_capacity > 0 && projected_host_final > host_capacity {
            infeasible_reasons.push(format!(
                "projected host usage {projected_host_final} exceeds capacity {host_capacity}"
            ));
        }
        if vram_capacity > 0 && projected_vram_final > vram_capacity {
            infeasible_reasons.push(format!(
                "projected VRAM usage {projected_vram_final} exceeds capacity {vram_capacity}"
            ));
        }
        let feasible = infeasible_reasons.is_empty();
        let mut limitations = vec![
            "prefetch decisions describe static load-time placement, not runtime migration"
                .to_string(),
            "KV and expert resources are not dynamically movable at the pin".to_string(),
            "transfer estimates are analytical unless a measured rate is supplied".to_string(),
        ];
        if objective == ResidencyObjective::MinTransfer {
            limitations.push(
                "min-transfer objective may keep a resource on a slower tier when reuse is uncertain"
                    .to_string(),
            );
        }
        ResidencyPlan {
            schema_version: RESIDENCY_SCHEMA_VERSION,
            objective,
            feasible,
            infeasible_reasons,
            decisions,
            tiers: tier_summaries,
            explanations,
            limitations,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MoeResidencyAdvice {
    pub executable: bool,
    pub blocker: String,
    pub capacity_slots: u32,
    pub working_set_bytes: Option<u64>,
    pub hot_expert_count: usize,
    pub predicted_lru_hit_rate_bps: Option<u32>,
    pub predicted_frequency_hit_rate_bps: Option<u32>,
    pub observations: u64,
    pub notes: Vec<String>,
    pub limitations: Vec<String>,
}

/// Translate existing MoE working-set evidence into residency advice. The
/// pinned native substrate has no safe expert load/unload API, so this remains
/// advisory and explicitly non-executable.
pub fn moe_residency_advice(
    working_set: &crate::memory_intel::MoeWorkingSet,
    capabilities: &CapabilityMatrix,
) -> MoeResidencyAdvice {
    let status = capabilities.status(ResidencyOperation::ExpertLoadUnload);
    let executable = status == CapabilityStatus::Supported;
    let mut notes = vec![format!(
        "expert load/unload capability is {:?} at the pin",
        status
    )];
    if working_set.hot_experts.is_empty() {
        notes.push("no routing observations or hot experts are available".to_string());
    } else {
        notes.push(format!(
            "{} hot expert(s) derived from {} routing observation(s)",
            working_set.hot_experts.len(),
            working_set.observations
        ));
    }
    MoeResidencyAdvice {
        executable,
        blocker: if executable {
            "none".to_string()
        } else {
            "dynamic expert movement is unsupported by the pinned native API".to_string()
        },
        capacity_slots: working_set.capacity_slots,
        working_set_bytes: working_set.working_set_bytes,
        hot_expert_count: working_set.hot_experts.len(),
        predicted_lru_hit_rate_bps: working_set.lru_hit_rate_bps,
        predicted_frequency_hit_rate_bps: working_set.frequency_hit_rate_bps,
        observations: working_set.observations,
        notes,
        limitations: vec![
            "advisory only; no expert is moved".to_string(),
            "routing predictions are not proof of future routing".to_string(),
        ],
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransitionRecord {
    pub resource_id: String,
    #[serde(default = "default_transition_operation")]
    pub operation: ResidencyOperation,
    pub from_tier: MemoryTier,
    pub to_tier: MemoryTier,
    pub bytes: u64,
    pub started_ms: u64,
    pub completed_ms: Option<u64>,
    pub state: ResidencyState,
    pub error: Option<String>,
}

fn default_transition_operation() -> ResidencyOperation {
    ResidencyOperation::HostToDeviceTransfer
}

#[derive(Debug, Default)]
pub struct TransitionLedger {
    records: Vec<TransitionRecord>,
}

impl TransitionLedger {
    pub fn begin(
        &mut self,
        resource: &ResourceDescriptor,
        to_tier: MemoryTier,
        operation: ResidencyOperation,
        capabilities: &CapabilityMatrix,
        now_ms: u64,
    ) -> Result<usize, String> {
        if capabilities.status(operation) != CapabilityStatus::Supported {
            return Err(format!(
                "operation {:?} is not executable at the pinned native contract",
                operation
            ));
        }
        if resource.state != ResidencyState::Resident {
            return Err(format!(
                "resource {} is not resident (state {:?})",
                resource.id, resource.state
            ));
        }
        if resource.active() {
            return Err("cannot transition a resource in active use".to_string());
        }
        if resource.pinned {
            return Err("cannot transition a pinned resource".to_string());
        }
        if !resource.allowed_tiers.contains(&to_tier) {
            return Err(format!(
                "resource {} is not allowed on {:?}",
                resource.id, to_tier
            ));
        }
        if self.records.iter().any(|record| {
            record.resource_id == resource.id
                && matches!(
                    record.state,
                    ResidencyState::Transferring | ResidencyState::Prefetching
                )
        }) {
            return Err("resource already has a transition in flight".to_string());
        }
        self.records.push(TransitionRecord {
            resource_id: resource.id.clone(),
            operation,
            from_tier: resource.current_tier,
            to_tier,
            bytes: resource.bytes,
            started_ms: now_ms,
            completed_ms: None,
            state: ResidencyState::Transferring,
            error: None,
        });
        Ok(self.records.len() - 1)
    }

    pub fn complete(&mut self, index: usize, now_ms: u64) -> Result<(), String> {
        let record = self
            .records
            .get_mut(index)
            .ok_or_else(|| "transition record not found".to_string())?;
        if record.state != ResidencyState::Transferring {
            return Err("transition is not in flight".to_string());
        }
        record.state = ResidencyState::Resident;
        record.completed_ms = Some(now_ms);
        Ok(())
    }

    pub fn fail(
        &mut self,
        index: usize,
        now_ms: u64,
        error: impl Into<String>,
    ) -> Result<(), String> {
        let record = self
            .records
            .get_mut(index)
            .ok_or_else(|| "transition record not found".to_string())?;
        if !matches!(
            record.state,
            ResidencyState::Transferring | ResidencyState::Prefetching
        ) {
            return Err("transition is not in flight".to_string());
        }
        record.state = ResidencyState::Failed;
        record.completed_ms = Some(now_ms);
        record.error = Some(error.into());
        Ok(())
    }

    pub fn cancel(&mut self, index: usize, now_ms: u64) -> Result<(), String> {
        let record = self
            .records
            .get_mut(index)
            .ok_or_else(|| "transition record not found".to_string())?;
        if !matches!(
            record.state,
            ResidencyState::Transferring | ResidencyState::Prefetching
        ) {
            return Err("transition is not in flight".to_string());
        }
        record.state = ResidencyState::Released;
        record.completed_ms = Some(now_ms);
        record.error = Some("cancelled before completion".to_string());
        Ok(())
    }

    pub fn records(&self) -> &[TransitionRecord] {
        &self.records
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn resource(id: &str, kind: ResourceKind, bytes: u64) -> ResourceDescriptor {
        ResourceDescriptor {
            id: id.to_string(),
            kind,
            model_fingerprint: Some("model".to_string()),
            bytes,
            current_tier: MemoryTier::HostRam,
            allowed_tiers: vec![MemoryTier::HostRam, MemoryTier::Vram],
            state: ResidencyState::Resident,
            priority: 0,
            access_count: 0,
            last_access_ms: None,
            estimated_transfer_ns: Some(1_000),
            estimated_reload_ns: Some(10_000),
            immutable: false,
            pinned: false,
            active_requests: 0,
            reconstructable: true,
            dependencies: Vec::new(),
            provenance: "test".to_string(),
        }
    }

    #[test]
    fn capabilities_distinguish_static_and_dynamic() {
        let matrix = CapabilityMatrix::pinned();
        assert_eq!(
            matrix.status(ResidencyOperation::InitialLayerPlacement),
            CapabilityStatus::Supported
        );
        assert_eq!(
            matrix.status(ResidencyOperation::DynamicWeightMove),
            CapabilityStatus::Unsupported
        );
        assert_eq!(
            matrix.status(ResidencyOperation::DynamicKvMove),
            CapabilityStatus::Unsupported
        );
    }

    #[test]
    fn active_and_kv_resources_are_not_evicted() {
        let planner = ResidencyPlanner::new(CapabilityMatrix::pinned());
        let mut active = resource("layer", ResourceKind::Layer, 1024);
        active.active_requests = 1;
        let kv = resource("kv", ResourceKind::KvSequence, 1024);
        let tiers = vec![TierState {
            tier: MemoryTier::HostRam,
            capacity_bytes: Some(2048),
            free_bytes: Some(0),
            reserved_bytes: 0,
            pressure_bps: Some(9_500),
            measured_read_bytes_per_second: None,
            measured_write_bytes_per_second: None,
        }];
        let plan = planner.plan(&[active, kv], &tiers, ResidencyObjective::MinMemoryPressure);
        assert!(plan
            .decisions
            .iter()
            .all(|decision| !matches!(decision.action, ResidencyAction::Evict)));
    }

    #[test]
    fn pressure_evicts_inactive_reconstructable_resources() {
        let planner = ResidencyPlanner::new(CapabilityMatrix::pinned());
        let candidate = resource("staging", ResourceKind::Staging, 512 * 1024 * 1024);
        let tiers = vec![TierState {
            tier: MemoryTier::HostRam,
            capacity_bytes: Some(1024 * 1024 * 1024),
            free_bytes: Some(0),
            reserved_bytes: 0,
            pressure_bps: Some(9_000),
            measured_read_bytes_per_second: None,
            measured_write_bytes_per_second: None,
        }];
        let plan = planner.plan(&[candidate], &tiers, ResidencyObjective::MinMemoryPressure);
        assert!(plan
            .decisions
            .iter()
            .any(|decision| matches!(decision.action, ResidencyAction::Evict)));
    }

    #[test]
    fn prefetch_uses_measured_rate_when_available() {
        let planner = ResidencyPlanner::new(CapabilityMatrix::pinned());
        let mut layer = resource("layer", ResourceKind::Layer, 1000);
        layer.priority = 200;
        layer.access_count = 5;
        let tiers = vec![
            TierState {
                tier: MemoryTier::HostRam,
                capacity_bytes: Some(10_000),
                free_bytes: Some(10_000),
                reserved_bytes: 0,
                pressure_bps: Some(100),
                measured_read_bytes_per_second: None,
                measured_write_bytes_per_second: None,
            },
            TierState {
                tier: MemoryTier::Vram,
                capacity_bytes: Some(10_000),
                free_bytes: Some(10_000),
                reserved_bytes: 0,
                pressure_bps: Some(100),
                measured_read_bytes_per_second: None,
                measured_write_bytes_per_second: Some(1_000_000_000),
            },
        ];
        let plan = planner.plan(&[layer], &tiers, ResidencyObjective::MinLatency);
        let decision = plan
            .decisions
            .iter()
            .find(|decision| matches!(decision.action, ResidencyAction::Prefetch { .. }))
            .expect("prefetch decision");
        assert_eq!(decision.estimated_transfer_ns, Some(1_000));
    }

    #[test]
    fn transition_failure_and_cancellation_are_recorded() {
        let mut ledger = TransitionLedger::default();
        let first = resource("layer", ResourceKind::Layer, 10);
        let index = ledger.begin(
            &first,
            MemoryTier::Vram,
            ResidencyOperation::HostToDeviceTransfer,
            &CapabilityMatrix::pinned(),
            0,
        ).unwrap();
        ledger.fail(index, 1, "transfer failed").unwrap();
        assert_eq!(ledger.records()[index].state, ResidencyState::Failed);
        assert!(ledger.records()[index].error.is_some());

        let second = resource("staging", ResourceKind::Staging, 10);
        let index = ledger.begin(
            &second,
            MemoryTier::Vram,
            ResidencyOperation::HostToDeviceTransfer,
            &CapabilityMatrix::pinned(),
            2,
        ).unwrap();
        ledger.cancel(index, 3).unwrap();
        assert_eq!(ledger.records()[index].state, ResidencyState::Released);
    }

    #[test]
    fn infeasible_host_projection_is_reported() {
        let planner = ResidencyPlanner::new(CapabilityMatrix::pinned());
        let mut weights = resource("weights", ResourceKind::Weights, 800);
        weights.immutable = true;
        let tiers = vec![TierState {
            tier: MemoryTier::HostRam,
            capacity_bytes: Some(600),
            free_bytes: Some(600),
            reserved_bytes: 0,
            pressure_bps: Some(100),
            measured_read_bytes_per_second: None,
            measured_write_bytes_per_second: None,
        }];
        let plan = planner.plan(&[weights], &tiers, ResidencyObjective::MaxFeasibility);
        assert!(!plan.feasible);
        assert!(plan
            .infeasible_reasons
            .iter()
            .any(|reason| reason.contains("host usage")));
        assert!(plan.validate().is_ok());
    }

    #[test]
    fn min_memory_objective_does_not_prefetch() {
        let planner = ResidencyPlanner::new(CapabilityMatrix::pinned());
        let mut layer = resource("layer", ResourceKind::Layer, 100);
        layer.priority = 255;
        layer.access_count = 100;
        let tiers = vec![
            TierState {
                tier: MemoryTier::HostRam,
                capacity_bytes: Some(1000),
                free_bytes: Some(1000),
                reserved_bytes: 0,
                pressure_bps: Some(100),
                measured_read_bytes_per_second: None,
                measured_write_bytes_per_second: None,
            },
            TierState {
                tier: MemoryTier::Vram,
                capacity_bytes: Some(1000),
                free_bytes: Some(1000),
                reserved_bytes: 0,
                pressure_bps: Some(100),
                measured_read_bytes_per_second: None,
                measured_write_bytes_per_second: None,
            },
        ];
        let plan = planner.plan(&[layer.clone()], &tiers, ResidencyObjective::MinMemoryPressure);
        assert!(plan
            .decisions
            .iter()
            .all(|decision| !matches!(decision.action, ResidencyAction::Prefetch { .. })));
        let plan = planner.plan(&[layer], &tiers, ResidencyObjective::MinLatency);
        assert!(plan
            .decisions
            .iter()
            .any(|decision| matches!(decision.action, ResidencyAction::Prefetch { .. })));
    }

    #[test]
    fn max_feasibility_evicts_to_fit_capacity_without_pressure() {
        let planner = ResidencyPlanner::new(CapabilityMatrix::pinned());
        let staging = resource("staging", ResourceKind::Staging, 300);
        let tiers = vec![TierState {
            tier: MemoryTier::HostRam,
            capacity_bytes: Some(200),
            free_bytes: Some(200),
            reserved_bytes: 0,
            pressure_bps: Some(100),
            measured_read_bytes_per_second: None,
            measured_write_bytes_per_second: None,
        }];
        let plan = planner.plan(&[staging], &tiers, ResidencyObjective::MaxFeasibility);
        assert!(plan
            .decisions
            .iter()
            .any(|decision| matches!(decision.action, ResidencyAction::Evict)));
        assert!(plan.feasible);
    }

    #[test]
    fn moe_advice_is_explicitly_non_executable_at_the_pin() {
        let working_set = crate::memory_intel::MoeWorkingSet {
            schema_version: crate::memory_intel::MOE_MEMORY_SCHEMA_VERSION,
            architecture: Some("deepseek2".to_string()),
            expert_count: Some(64),
            expert_used_count: Some(6),
            layer_count: 2,
            total_routed_bytes: 1024,
            total_shared_bytes: 256,
            per_expert_min_bytes: Some(16),
            per_expert_max_bytes: Some(16),
            active_fraction_bps: Some(937),
            layers: Vec::new(),
            capacity_slots: 8,
            working_set_bytes: Some(512),
            hot_experts: Vec::new(),
            lru_hit_rate_bps: Some(5_000),
            frequency_hit_rate_bps: Some(6_000),
            observations: 0,
            executable: false,
            blocker: "advisory".to_string(),
            notes: Vec::new(),
            limitations: Vec::new(),
        };
        let advice = moe_residency_advice(&working_set, &CapabilityMatrix::pinned());
        assert!(!advice.executable);
        assert!(advice.blocker.contains("unsupported"));
        assert_eq!(advice.capacity_slots, 8);
        assert_eq!(advice.predicted_frequency_hit_rate_bps, Some(6_000));
    }

    #[test]
    fn transition_ledger_rejects_nonresident_resource() {
        let mut ledger = TransitionLedger::default();
        let mut resource = resource("staging", ResourceKind::Staging, 10);
        resource.state = ResidencyState::Failed;
        assert!(ledger
            .begin(
                &resource,
                MemoryTier::Vram,
                ResidencyOperation::HostToDeviceTransfer,
                &CapabilityMatrix::pinned(),
                0,
            )
            .is_err());
    }

    #[test]
    fn transition_ledger_rejects_unsupported_dynamic_movement() {
        let mut ledger = TransitionLedger::default();
        let kv = resource("kv", ResourceKind::KvSequence, 10);
        assert!(ledger
            .begin(
                &kv,
                MemoryTier::Vram,
                ResidencyOperation::DynamicKvMove,
                &CapabilityMatrix::pinned(),
                0,
            )
            .is_err());
    }

    #[test]
    fn transition_ledger_rejects_active_and_duplicate_transitions() {
        let mut ledger = TransitionLedger::default();
        let mut first = resource("layer", ResourceKind::Layer, 10);
        first.active_requests = 1;
        assert!(ledger.begin(
            &first,
            MemoryTier::Vram,
            ResidencyOperation::HostToDeviceTransfer,
            &CapabilityMatrix::pinned(),
            0,
        ).is_err());
        first.active_requests = 0;
        let index = ledger.begin(
            &first,
            MemoryTier::Vram,
            ResidencyOperation::HostToDeviceTransfer,
            &CapabilityMatrix::pinned(),
            0,
        ).unwrap();
        assert!(ledger.begin(
            &first,
            MemoryTier::Vram,
            ResidencyOperation::HostToDeviceTransfer,
            &CapabilityMatrix::pinned(),
            1,
        ).is_err());
        ledger.complete(index, 2).unwrap();
        assert_eq!(ledger.records()[index].state, ResidencyState::Resident);
    }
}
