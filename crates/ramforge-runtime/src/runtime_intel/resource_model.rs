//! R10.0 canonical resource, accounting, reservation and observation contracts.
//!
//! These types are planning and evidence contracts. They do not allocate native
//! memory, apply policy or execute runtime actions.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const RESOURCE_MODEL_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResourceKind {
    ModelWeights,
    Layer,
    Tensor,
    KvSequence,
    KvBlock,
    Expert,
    PrefixState,
    StagingBuffer,
    IoBuffer,
    PinnedBuffer,
    Scratch,
    Workspace,
    DeviceBuffer,
    HostMapping,
}

impl ResourceKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::ModelWeights => "model-weights",
            Self::Layer => "layer",
            Self::Tensor => "tensor",
            Self::KvSequence => "kv-sequence",
            Self::KvBlock => "kv-block",
            Self::Expert => "expert",
            Self::PrefixState => "prefix-state",
            Self::StagingBuffer => "staging-buffer",
            Self::IoBuffer => "io-buffer",
            Self::PinnedBuffer => "pinned-buffer",
            Self::Scratch => "scratch",
            Self::Workspace => "workspace",
            Self::DeviceBuffer => "device-buffer",
            Self::HostMapping => "host-mapping",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MemoryDomain {
    Host,
    PinnedHost,
    Device(String),
    Storage,
    Unified,
    Unknown,
}

impl Serialize for MemoryDomain {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        serializer.serialize_str(&self.label())
    }
}

impl<'de> Deserialize<'de> for MemoryDomain {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let value = String::deserialize(deserializer)?;
        if value == "host" {
            Ok(Self::Host)
        } else if value == "pinned-host" {
            Ok(Self::PinnedHost)
        } else if value == "storage" {
            Ok(Self::Storage)
        } else if value == "unified" {
            Ok(Self::Unified)
        } else if value == "unknown" {
            Ok(Self::Unknown)
        } else if let Some(id) = value.strip_prefix("device:") {
            Ok(Self::Device(id.to_string()))
        } else {
            Err(serde::de::Error::custom(format!(
                "unknown memory domain {value:?}"
            )))
        }
    }
}

impl MemoryDomain {
    pub fn label(&self) -> String {
        match self {
            Self::Host => "host".to_string(),
            Self::PinnedHost => "pinned-host".to_string(),
            Self::Device(id) => format!("device:{id}"),
            Self::Storage => "storage".to_string(),
            Self::Unified => "unified".to_string(),
            Self::Unknown => "unknown".to_string(),
        }
    }

    pub fn is_device(&self) -> bool {
        matches!(self, Self::Device(_))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ResourceId {
    pub model: Option<String>,
    pub kind: ResourceKind,
    pub key: String,
}

impl ResourceId {
    pub fn new(model: Option<String>, kind: ResourceKind, key: impl Into<String>) -> Self {
        Self {
            model,
            kind,
            key: key.into(),
        }
    }

    pub fn label(&self) -> String {
        format!("{}:{}", self.kind.label(), self.key)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.key.trim().is_empty() {
            return Err("resource id key is empty".to_string());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResidencyState {
    Discovered,
    Owned,
    Reserved,
    Active,
    Idle,
    Releasing,
    Released,
    Failed,
    Unknown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LifetimeClass {
    PersistentModel,
    Context,
    Execution,
    Request,
    Sequence,
    Transient,
    Reconstructable,
    Unknown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResourceOwnership {
    Model,
    Context,
    Execution,
    Request,
    Sequence,
    Shared,
    Planner,
    Unknown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MeasurementBasis {
    DirectObserved,
    NativeLogical,
    Estimated,
    Requested,
    Derived,
    Unknown,
}

impl MeasurementBasis {
    pub fn is_observed(self) -> bool {
        matches!(self, Self::DirectObserved | Self::NativeLogical)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AccountingMode {
    /// Exactly one action owns this resource in the candidate.
    Exclusive,
    /// The same resource may be referenced by several actions and is counted
    /// once per resource.
    Shared,
    /// Known to overlap a resource already counted by another component.
    Overlapping,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourceRecord {
    pub id: ResourceId,
    pub domain: MemoryDomain,
    /// Proposed destination, when a plan wants to move the resource.
    pub desired_domain: Option<MemoryDomain>,
    pub bytes: Option<u64>,
    pub state: ResidencyState,
    pub ownership: ResourceOwnership,
    pub lifetime: LifetimeClass,
    pub measurement: MeasurementBasis,
    pub confidence_bps: Option<u16>,
    pub active_refs: u32,
    pub pinned: bool,
    pub reconstructable: bool,
    pub shareable: bool,
    pub parent: Option<ResourceId>,
    pub dependencies: Vec<ResourceId>,
    pub reservation: Option<String>,
    pub provenance: Vec<String>,
}

impl ResourceRecord {
    pub fn validate(&self) -> Result<(), String> {
        self.id.validate()?;
        for dependency in &self.dependencies {
            dependency.validate()?;
            if dependency == &self.id {
                return Err("resource cannot depend on itself".to_string());
            }
        }
        if let Some(confidence) = self.confidence_bps {
            if confidence > 10_000 {
                return Err("resource confidence exceeds 10000 bps".to_string());
            }
        }
        if self.pinned && self.shareable && self.active_refs == 0 {
            // Allowed: a pinned shared resource can exist before first use.
        }
        if self.state == ResidencyState::Released && self.active_refs > 0 {
            return Err("released resource still has active references".to_string());
        }
        Ok(())
    }

    pub fn is_movable_candidate(&self) -> bool {
        self.active_refs == 0 && !self.pinned && self.reconstructable && self.shareable
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DomainCapacity {
    pub domain: MemoryDomain,
    pub physical_bytes: Option<u64>,
    pub budget_bytes: Option<u64>,
    pub used_bytes: Option<u64>,
    pub peak_bytes: Option<u64>,
    pub reserved_bytes: u64,
    pub headroom_bytes: u64,
    pub provenance: Vec<String>,
}

impl DomainCapacity {
    pub fn available_bytes(&self) -> Option<u64> {
        let budget = self.budget_bytes.or(self.physical_bytes)?;
        let used = self.used_bytes?;
        Some(
            budget
                .saturating_sub(used)
                .saturating_sub(self.reserved_bytes)
                .saturating_sub(self.headroom_bytes),
        )
    }

    pub fn validate(&self) -> Result<(), String> {
        if let (Some(physical), Some(budget)) = (self.physical_bytes, self.budget_bytes) {
            if budget > physical {
                return Err(format!(
                    "budget exceeds physical capacity for {}",
                    self.domain.label()
                ));
            }
        }
        if let (Some(peak), Some(budget)) = (self.peak_bytes, self.budget_bytes) {
            if peak > budget {
                return Err(format!(
                    "peak usage exceeds budget for {}",
                    self.domain.label()
                ));
            }
        }
        if let Some(available) = self.available_bytes() {
            if available > 0 && self.domain == MemoryDomain::Unknown {
                return Err("unknown domain cannot report available capacity".to_string());
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourceSnapshot {
    pub schema_version: u32,
    pub captured_at_unix_ms: Option<u64>,
    pub resources: Vec<ResourceRecord>,
    pub capacities: Vec<DomainCapacity>,
    pub provenance: Vec<String>,
}

impl ResourceSnapshot {
    pub fn empty() -> Self {
        Self {
            schema_version: RESOURCE_MODEL_SCHEMA_VERSION,
            captured_at_unix_ms: None,
            resources: Vec::new(),
            capacities: Vec::new(),
            provenance: vec!["empty planning snapshot".to_string()],
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != RESOURCE_MODEL_SCHEMA_VERSION {
            return Err(format!(
                "unsupported resource snapshot schema {}",
                self.schema_version
            ));
        }
        let mut ids = std::collections::BTreeSet::new();
        for resource in &self.resources {
            resource.validate()?;
            if !ids.insert(resource.id.clone()) {
                return Err(format!("duplicate resource id {}", resource.id.label()));
            }
        }
        let mut domains = std::collections::BTreeSet::new();
        for capacity in &self.capacities {
            capacity.validate()?;
            if !domains.insert(capacity.domain.clone()) {
                return Err(format!(
                    "duplicate capacity domain {}",
                    capacity.domain.label()
                ));
            }
        }
        Ok(())
    }

    pub fn capacity(&self, domain: &MemoryDomain) -> Option<&DomainCapacity> {
        self.capacities.iter().find(|entry| &entry.domain == domain)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourceRequirement {
    pub resource: ResourceId,
    pub domain: MemoryDomain,
    pub bytes: Option<u64>,
    pub mode: AccountingMode,
    pub provenance: String,
}

impl ResourceRequirement {
    pub fn validate(&self) -> Result<(), String> {
        self.resource.validate()?;
        if self.bytes == Some(0) {
            return Err("resource requirement has zero bytes".to_string());
        }
        if self.domain == MemoryDomain::Unknown {
            return Err("resource requirement has an unknown domain".to_string());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct DomainUsage {
    pub exclusive_bytes: u64,
    pub shared_bytes: u64,
    pub total_bytes: u64,
    pub unknown_resources: Vec<ResourceId>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourceBytes {
    pub resource: ResourceId,
    pub bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct AggregatedRequirements {
    pub domains: BTreeMap<MemoryDomain, DomainUsage>,
    pub resource_bytes: Vec<ResourceBytes>,
    pub unknown_resources: Vec<ResourceId>,
}

/// Aggregate requirements without double counting shared/overlapping resources.
///
/// The same resource may be referenced by several actions only in `Shared`
/// mode. Two exclusive owners, or a shared/exclusive mix, are a conflict and
/// are returned as an error rather than silently summed.
pub fn aggregate_requirements(
    requirements: &[ResourceRequirement],
) -> Result<AggregatedRequirements, String> {
    let mut aggregate = AggregatedRequirements::default();
    let mut resource_max: BTreeMap<ResourceId, u64> = BTreeMap::new();
    let mut modes: BTreeMap<ResourceId, (AccountingMode, MemoryDomain, Option<u64>)> =
        BTreeMap::new();
    for requirement in requirements {
        requirement.validate()?;
        match modes.get(&requirement.resource) {
            Some((mode, domain, _)) => {
                if *domain != requirement.domain {
                    return Err(format!(
                        "resource {} appears in both {} and {}",
                        requirement.resource.label(),
                        domain.label(),
                        requirement.domain.label()
                    ));
                }
                if *mode == AccountingMode::Exclusive
                    || requirement.mode == AccountingMode::Exclusive
                {
                    return Err(format!(
                        "resource {} has conflicting exclusive claims",
                        requirement.resource.label()
                    ));
                }
            }
            None => {
                modes.insert(
                    requirement.resource.clone(),
                    (
                        requirement.mode,
                        requirement.domain.clone(),
                        requirement.bytes,
                    ),
                );
            }
        }
        let entry = aggregate
            .domains
            .entry(requirement.domain.clone())
            .or_default();
        match requirement.bytes {
            None => {
                entry.unknown_resources.push(requirement.resource.clone());
                if !aggregate.unknown_resources.contains(&requirement.resource) {
                    aggregate
                        .unknown_resources
                        .push(requirement.resource.clone());
                }
            }
            Some(bytes) => {
                let current = resource_max
                    .entry(requirement.resource.clone())
                    .or_insert(bytes);
                if requirement.mode == AccountingMode::Exclusive {
                    *current = bytes;
                    entry.exclusive_bytes = entry.exclusive_bytes.saturating_add(bytes);
                } else {
                    *current = (*current).max(bytes);
                }
            }
        }
    }
    for (resource, (mode, domain, _)) in modes {
        if mode == AccountingMode::Shared || mode == AccountingMode::Overlapping {
            if let Some(bytes) = resource_max.get(&resource).copied() {
                if bytes > 0 {
                    let entry = aggregate.domains.entry(domain).or_default();
                    entry.shared_bytes = entry.shared_bytes.saturating_add(bytes);
                }
            }
        }
    }
    aggregate.resource_bytes = resource_max
        .into_iter()
        .map(|(resource, bytes)| ResourceBytes { resource, bytes })
        .collect();
    for usage in aggregate.domains.values_mut() {
        usage.total_bytes = usage.exclusive_bytes.saturating_add(usage.shared_bytes);
    }
    Ok(aggregate)
}

/// Check aggregated requirements against a snapshot. Unknown capacities or
/// unknown requirement sizes produce `Unknown`, never a silent pass.
pub fn check_capacity(
    aggregate: &AggregatedRequirements,
    snapshot: &ResourceSnapshot,
) -> CapacityCheck {
    let mut failures = Vec::new();
    let mut unknown = Vec::new();
    for (domain, usage) in &aggregate.domains {
        if !usage.unknown_resources.is_empty() {
            unknown.push(format!(
                "{} has {} requirement(s) with unknown bytes",
                domain.label(),
                usage.unknown_resources.len()
            ));
            continue;
        }
        let Some(capacity) = snapshot.capacity(domain) else {
            unknown.push(format!("no capacity record for {}", domain.label()));
            continue;
        };
        let Some(available) = capacity.available_bytes() else {
            unknown.push(format!("capacity is unknown for {}", domain.label()));
            continue;
        };
        if usage.total_bytes > available {
            failures.push(format!(
                "{} requires {} bytes but only {} are available",
                domain.label(),
                usage.total_bytes,
                available
            ));
        }
    }
    CapacityCheck {
        feasible: failures.is_empty() && unknown.is_empty(),
        unknown,
        failures,
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapacityCheck {
    pub feasible: bool,
    pub unknown: Vec<String>,
    pub failures: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReservationId(pub String);

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShadowReservationId(pub String);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReservationStatus {
    Requested,
    Granted,
    Committed,
    Released,
    Failed,
    Expired,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Reservation {
    pub id: ReservationId,
    pub plan_id: String,
    pub action_id: String,
    pub resource: ResourceId,
    pub domain: MemoryDomain,
    pub bytes: u64,
    pub status: ReservationStatus,
    pub created_at_unix_ms: Option<u64>,
    pub expires_at_unix_ms: Option<u64>,
    pub provenance: Vec<String>,
}

impl Reservation {
    pub fn validate(&self) -> Result<(), String> {
        if self.id.0.trim().is_empty() || self.plan_id.trim().is_empty() {
            return Err("reservation id/plan is empty".to_string());
        }
        self.resource.validate()?;
        if self.bytes == 0 {
            return Err("reservation bytes must be positive".to_string());
        }
        if self.domain == MemoryDomain::Unknown {
            return Err("reservation domain is unknown".to_string());
        }
        Ok(())
    }

    pub fn active(&self) -> bool {
        matches!(
            self.status,
            ReservationStatus::Requested
                | ReservationStatus::Granted
                | ReservationStatus::Committed
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReservationLedger {
    pub schema_version: u32,
    pub reservations: Vec<Reservation>,
}

impl Default for ReservationLedger {
    fn default() -> Self {
        Self {
            schema_version: RESOURCE_MODEL_SCHEMA_VERSION,
            reservations: Vec::new(),
        }
    }
}

impl ReservationLedger {
    pub const MAX_RESERVATIONS: usize = 4096;

    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != RESOURCE_MODEL_SCHEMA_VERSION {
            return Err(format!(
                "unsupported reservation ledger schema {}",
                self.schema_version
            ));
        }
        if self.reservations.len() > Self::MAX_RESERVATIONS {
            return Err("reservation ledger exceeds its bound".to_string());
        }
        let mut ids = std::collections::BTreeSet::new();
        for reservation in &self.reservations {
            reservation.validate()?;
            if !ids.insert(reservation.id.0.clone()) {
                return Err(format!("duplicate reservation {}", reservation.id.0));
            }
        }
        Ok(())
    }

    pub fn active_bytes(&self, domain: &MemoryDomain) -> u64 {
        self.reservations
            .iter()
            .filter(|reservation| reservation.active() && &reservation.domain == domain)
            .map(|reservation| reservation.bytes)
            .fold(0u64, u64::saturating_add)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn request(
        &mut self,
        plan_id: impl Into<String>,
        action_id: impl Into<String>,
        resource: ResourceId,
        domain: MemoryDomain,
        bytes: u64,
        now_unix_ms: Option<u64>,
        ttl_ms: Option<u64>,
    ) -> Result<ReservationId, String> {
        if self.reservations.len() >= Self::MAX_RESERVATIONS {
            return Err("reservation ledger is full".to_string());
        }
        let plan_id = plan_id.into();
        let action_id = action_id.into();
        let id = ReservationId(format!("res-{}-{}", self.reservations.len(), plan_id));
        let reservation = Reservation {
            id: id.clone(),
            plan_id,
            action_id: action_id.clone(),
            resource,
            domain,
            bytes,
            status: ReservationStatus::Requested,
            created_at_unix_ms: now_unix_ms,
            expires_at_unix_ms: now_unix_ms
                .zip(ttl_ms)
                .map(|(now, ttl)| now.saturating_add(ttl)),
            provenance: vec!["reservation request".to_string(), action_id],
        };
        reservation.validate()?;
        self.reservations.push(reservation);
        Ok(id)
    }

    pub fn release(&mut self, id: &ReservationId) -> Result<(), String> {
        let reservation = self
            .reservations
            .iter_mut()
            .find(|reservation| &reservation.id == id)
            .ok_or_else(|| format!("reservation {} not found", id.0))?;
        if reservation.status == ReservationStatus::Released {
            return Ok(());
        }
        reservation.status = ReservationStatus::Released;
        Ok(())
    }

    pub fn expire(&mut self, now_unix_ms: u64) -> usize {
        let mut expired = 0;
        for reservation in &mut self.reservations {
            if reservation.active()
                && reservation
                    .expires_at_unix_ms
                    .is_some_and(|expires| expires <= now_unix_ms)
            {
                reservation.status = ReservationStatus::Expired;
                expired += 1;
            }
        }
        expired
    }
}

/// A hypothetical reservation produced by a shadow plan. It is deliberately a
/// different type from [`Reservation`] so it cannot be passed to an apply path.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShadowReservation {
    pub id: ShadowReservationId,
    pub plan_id: String,
    pub action_id: String,
    pub resource: ResourceId,
    pub domain: MemoryDomain,
    pub bytes: u64,
    pub provenance: Vec<String>,
}

impl ShadowReservation {
    pub fn validate(&self) -> Result<(), String> {
        if self.id.0.trim().is_empty() || self.plan_id.trim().is_empty() {
            return Err("shadow reservation id/plan is empty".to_string());
        }
        self.resource.validate()?;
        if self.bytes == 0 {
            return Err("shadow reservation bytes must be positive".to_string());
        }
        if self.domain == MemoryDomain::Unknown {
            return Err("shadow reservation domain is unknown".to_string());
        }
        Ok(())
    }
}

/// Phase of an observation identity. Shadow plans end at `Proposed`/`Reserved`
/// and never claim native acceptance or reconciliation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObservationPhase {
    Requested,
    Proposed,
    Reserved,
    Authorized,
    NativeAccepted,
    Observed,
    Reconciled,
    Evaluated,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ObservationIdentity {
    pub workload_id: String,
    pub plan_id: Option<String>,
    pub proposal_id: Option<String>,
    pub candidate_id: Option<String>,
    pub action_id: Option<String>,
    pub reservation_id: Option<String>,
    pub execution_id: Option<String>,
    pub phase: ObservationPhase,
    pub measured: bool,
    pub provenance: Vec<String>,
}

impl ObservationIdentity {
    pub fn shadow(workload_id: impl Into<String>, plan_id: impl Into<String>) -> Self {
        Self {
            workload_id: workload_id.into(),
            plan_id: Some(plan_id.into()),
            proposal_id: None,
            candidate_id: None,
            action_id: None,
            reservation_id: None,
            execution_id: None,
            phase: ObservationPhase::Proposed,
            measured: false,
            provenance: vec!["shadow planning; no native execution".to_string()],
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.workload_id.trim().is_empty() {
            return Err("observation workload id is empty".to_string());
        }
        if self.measured
            && !matches!(
                self.phase,
                ObservationPhase::Observed
                    | ObservationPhase::Reconciled
                    | ObservationPhase::Evaluated
            )
        {
            return Err("measured observation requires observed/reconciled phase".to_string());
        }
        if self.execution_id.is_some() && self.plan_id.is_none() {
            return Err("execution observation requires a plan id".to_string());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn req(
        key: &str,
        domain: MemoryDomain,
        bytes: Option<u64>,
        mode: AccountingMode,
    ) -> ResourceRequirement {
        ResourceRequirement {
            resource: ResourceId::new(None, ResourceKind::Layer, key),
            domain,
            bytes,
            mode,
            provenance: "test".to_string(),
        }
    }

    #[test]
    fn shared_resource_is_counted_once() {
        let aggregate = aggregate_requirements(&[
            req("a", MemoryDomain::Host, Some(100), AccountingMode::Shared),
            req("a", MemoryDomain::Host, Some(100), AccountingMode::Shared),
        ])
        .unwrap();
        assert_eq!(aggregate.domains[&MemoryDomain::Host].total_bytes, 100);
    }

    #[test]
    fn shared_resource_uses_the_largest_claim_once() {
        let aggregate = aggregate_requirements(&[
            req("a", MemoryDomain::Host, Some(100), AccountingMode::Shared),
            req("a", MemoryDomain::Host, Some(250), AccountingMode::Shared),
        ])
        .unwrap();
        assert_eq!(aggregate.domains[&MemoryDomain::Host].total_bytes, 250);
    }

    #[test]
    fn exclusive_duplicate_is_a_conflict() {
        let error = aggregate_requirements(&[
            req(
                "a",
                MemoryDomain::Host,
                Some(100),
                AccountingMode::Exclusive,
            ),
            req(
                "a",
                MemoryDomain::Host,
                Some(100),
                AccountingMode::Exclusive,
            ),
        ])
        .unwrap_err();
        assert!(error.contains("conflicting exclusive"));
    }

    #[test]
    fn unknown_bytes_do_not_become_zero() {
        let aggregate = aggregate_requirements(&[req(
            "a",
            MemoryDomain::Host,
            None,
            AccountingMode::Exclusive,
        )])
        .unwrap();
        assert_eq!(aggregate.unknown_resources.len(), 1);
        let snapshot = ResourceSnapshot {
            schema_version: RESOURCE_MODEL_SCHEMA_VERSION,
            captured_at_unix_ms: None,
            resources: vec![],
            capacities: vec![DomainCapacity {
                domain: MemoryDomain::Host,
                physical_bytes: Some(1000),
                budget_bytes: Some(1000),
                used_bytes: Some(0),
                peak_bytes: Some(0),
                reserved_bytes: 0,
                headroom_bytes: 0,
                provenance: vec![],
            }],
            provenance: vec![],
        };
        let check = check_capacity(&aggregate, &snapshot);
        assert!(!check.feasible);
        assert!(!check.unknown.is_empty());
    }

    #[test]
    fn capacity_check_is_per_domain() {
        let aggregate = aggregate_requirements(&[
            req(
                "a",
                MemoryDomain::Host,
                Some(600),
                AccountingMode::Exclusive,
            ),
            req(
                "b",
                MemoryDomain::Device("gpu0".to_string()),
                Some(600),
                AccountingMode::Exclusive,
            ),
        ])
        .unwrap();
        let snapshot = ResourceSnapshot {
            schema_version: RESOURCE_MODEL_SCHEMA_VERSION,
            captured_at_unix_ms: None,
            resources: vec![],
            capacities: vec![
                DomainCapacity {
                    domain: MemoryDomain::Host,
                    physical_bytes: Some(1024),
                    budget_bytes: Some(1024),
                    used_bytes: Some(0),
                    peak_bytes: Some(0),
                    reserved_bytes: 0,
                    headroom_bytes: 0,
                    provenance: vec![],
                },
                DomainCapacity {
                    domain: MemoryDomain::Device("gpu0".to_string()),
                    physical_bytes: Some(512),
                    budget_bytes: Some(512),
                    used_bytes: Some(0),
                    peak_bytes: Some(0),
                    reserved_bytes: 0,
                    headroom_bytes: 0,
                    provenance: vec![],
                },
            ],
            provenance: vec![],
        };
        let check = check_capacity(&aggregate, &snapshot);
        assert!(!check.feasible);
        assert_eq!(check.failures.len(), 1);
        assert!(check.failures[0].contains("gpu0"));
    }

    #[test]
    fn shadow_and_real_reservations_are_distinct_types() {
        let shadow = ShadowReservation {
            id: ShadowReservationId("shadow-1".to_string()),
            plan_id: "plan".to_string(),
            action_id: "action".to_string(),
            resource: ResourceId::new(None, ResourceKind::IoBuffer, "buffer"),
            domain: MemoryDomain::Host,
            bytes: 1024,
            provenance: vec!["shadow".to_string()],
        };
        assert!(shadow.validate().is_ok());
        let ledger = ReservationLedger {
            schema_version: RESOURCE_MODEL_SCHEMA_VERSION,
            reservations: Vec::new(),
        };
        assert_eq!(ledger.active_bytes(&MemoryDomain::Host), 0);
    }

    #[test]
    fn real_reservations_request_release_and_expire() {
        let mut ledger = ReservationLedger::default();
        let id = ledger
            .request(
                "plan",
                "action",
                ResourceId::new(None, ResourceKind::KvSequence, "kv"),
                MemoryDomain::Host,
                1024,
                Some(100),
                Some(50),
            )
            .unwrap();
        assert_eq!(ledger.active_bytes(&MemoryDomain::Host), 1024);
        assert_eq!(ledger.expire(149), 0);
        assert_eq!(ledger.expire(150), 1);
        assert_eq!(ledger.active_bytes(&MemoryDomain::Host), 0);
        ledger.release(&id).unwrap();
        assert!(ledger.validate().is_ok());
    }
}
