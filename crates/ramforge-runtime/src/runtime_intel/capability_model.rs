//! R10.0 scoped capability contracts.
//!
//! A capability is an operation + resource + scope + evidence record. The
//! registry deliberately distinguishes locally validated, API-present but
//! unvalidated, advisory, unsupported and unknown capabilities.

use serde::{Deserialize, Serialize};

use super::residency::{
    CapabilityMatrix, CapabilityStatus as R8CapabilityStatus, ResidencyOperation,
};
use super::resource_model::{MemoryDomain, ResourceKind};
use super::streaming::{movement_matrix, EvidenceClass, MovementRow, MovementSupport};

pub const CAPABILITY_SCHEMA_VERSION: u32 = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CapabilityOperation {
    StaticLayerPlacement,
    KvPlacementAtContextCreation,
    PageRelease,
    PinnedStaging,
    HostToDeviceTransfer,
    DeviceToHostTransfer,
    DynamicWeightMove,
    DynamicLayerMove,
    DynamicTensorMove,
    DynamicKvMove,
    ExpertLoadUnload,
    PrefixStateExportImport,
    AbortDecode,
    DynamicBatchMutation,
    ReadAhead,
    Prefetch,
    TransferComputeOverlap,
}

impl CapabilityOperation {
    pub fn label(self) -> &'static str {
        match self {
            Self::StaticLayerPlacement => "static-layer-placement",
            Self::KvPlacementAtContextCreation => "kv-placement-at-context-creation",
            Self::PageRelease => "page-release",
            Self::PinnedStaging => "pinned-staging",
            Self::HostToDeviceTransfer => "host-to-device-transfer",
            Self::DeviceToHostTransfer => "device-to-host-transfer",
            Self::DynamicWeightMove => "dynamic-weight-move",
            Self::DynamicLayerMove => "dynamic-layer-move",
            Self::DynamicTensorMove => "dynamic-tensor-move",
            Self::DynamicKvMove => "dynamic-kv-move",
            Self::ExpertLoadUnload => "expert-load-unload",
            Self::PrefixStateExportImport => "prefix-state-export-import",
            Self::AbortDecode => "abort-decode",
            Self::DynamicBatchMutation => "dynamic-batch-mutation",
            Self::ReadAhead => "read-ahead",
            Self::Prefetch => "prefetch",
            Self::TransferComputeOverlap => "transfer-compute-overlap",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CapabilityStatus {
    SupportedValidated,
    SupportedUnvalidated,
    PartiallySupported,
    AdvisoryOnly,
    Unsupported,
    Unknown,
}

impl CapabilityStatus {
    pub fn executable(self) -> bool {
        matches!(self, Self::SupportedValidated | Self::SupportedUnvalidated)
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::SupportedValidated => "supported-validated",
            Self::SupportedUnvalidated => "supported-unvalidated",
            Self::PartiallySupported => "partially-supported",
            Self::AdvisoryOnly => "advisory-only",
            Self::Unsupported => "unsupported",
            Self::Unknown => "unknown",
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapabilityScope {
    pub architecture: Option<String>,
    pub backend: Option<String>,
    pub device: Option<String>,
    pub source: Option<MemoryDomain>,
    pub destination: Option<MemoryDomain>,
}

impl CapabilityScope {
    pub fn matches(&self, requested: &CapabilityScope) -> bool {
        let field = |contract: &Option<String>, request: &Option<String>| match contract {
            None => true,
            Some(value) => request.as_deref() == Some(value.as_str()),
        };
        field(&self.architecture, &requested.architecture)
            && field(&self.backend, &requested.backend)
            && field(&self.device, &requested.device)
            && (self.source.is_none() || self.source == requested.source)
            && (self.destination.is_none() || self.destination == requested.destination)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapabilityContract {
    pub schema_version: u32,
    pub id: String,
    pub operation: CapabilityOperation,
    pub resource_kinds: Vec<ResourceKind>,
    pub scope: CapabilityScope,
    pub status: CapabilityStatus,
    pub preconditions: Vec<String>,
    pub constraints: Vec<String>,
    pub evidence: Vec<String>,
    pub evidence_class: EvidenceClass,
    pub failure_semantics: String,
    pub notes: Vec<String>,
}

impl CapabilityContract {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != CAPABILITY_SCHEMA_VERSION {
            return Err(format!(
                "unsupported capability schema {}",
                self.schema_version
            ));
        }
        if self.id.trim().is_empty() {
            return Err("capability id is empty".to_string());
        }
        if self.evidence.is_empty() {
            return Err("capability has no evidence reference".to_string());
        }
        if self.status == CapabilityStatus::SupportedValidated
            && self.evidence_class != EvidenceClass::DirectObserved
        {
            return Err("validated capability requires directly observed evidence".to_string());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapabilityRegistry {
    pub schema_version: u32,
    pub native_pin: String,
    pub contracts: Vec<CapabilityContract>,
    pub limitations: Vec<String>,
}

impl CapabilityRegistry {
    pub const MAX_CONTRACTS: usize = 512;

    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != CAPABILITY_SCHEMA_VERSION {
            return Err(format!(
                "unsupported capability registry schema {}",
                self.schema_version
            ));
        }
        if self.contracts.len() > Self::MAX_CONTRACTS {
            return Err("capability registry exceeds its bound".to_string());
        }
        let mut ids = std::collections::BTreeSet::new();
        for contract in &self.contracts {
            contract.validate()?;
            if !ids.insert(contract.id.clone()) {
                return Err(format!("duplicate capability id {}", contract.id));
            }
        }
        Ok(())
    }

    /// Derive the operation-level registry from the R8 capability matrix and
    /// the R9 movement matrix. Movement rows remain resource-scoped.
    pub fn from_existing(residency: &CapabilityMatrix, movement: &[MovementRow]) -> Self {
        let mut contracts = Vec::new();
        for contract in &residency.contracts {
            let operation = match contract.operation {
                ResidencyOperation::InitialLayerPlacement => {
                    CapabilityOperation::StaticLayerPlacement
                }
                ResidencyOperation::KvPlacementAtContextCreation => {
                    CapabilityOperation::KvPlacementAtContextCreation
                }
                ResidencyOperation::PageRelease => CapabilityOperation::PageRelease,
                ResidencyOperation::PinnedStaging => CapabilityOperation::PinnedStaging,
                ResidencyOperation::HostToDeviceTransfer => {
                    CapabilityOperation::HostToDeviceTransfer
                }
                ResidencyOperation::DeviceToHostTransfer => {
                    CapabilityOperation::DeviceToHostTransfer
                }
                ResidencyOperation::DynamicWeightMove => CapabilityOperation::DynamicWeightMove,
                ResidencyOperation::DynamicKvMove => CapabilityOperation::DynamicKvMove,
                ResidencyOperation::ExpertLoadUnload => CapabilityOperation::ExpertLoadUnload,
                ResidencyOperation::PrefixSerializeRestore => {
                    CapabilityOperation::PrefixStateExportImport
                }
            };
            let status = match contract.status {
                R8CapabilityStatus::Supported => {
                    if matches!(
                        operation,
                        CapabilityOperation::PinnedStaging
                            | CapabilityOperation::HostToDeviceTransfer
                            | CapabilityOperation::DeviceToHostTransfer
                            | CapabilityOperation::StaticLayerPlacement
                            | CapabilityOperation::KvPlacementAtContextCreation
                    ) {
                        CapabilityStatus::SupportedValidated
                    } else {
                        CapabilityStatus::SupportedUnvalidated
                    }
                }
                R8CapabilityStatus::Conditional => CapabilityStatus::PartiallySupported,
                R8CapabilityStatus::Unsupported => {
                    if operation == CapabilityOperation::ExpertLoadUnload {
                        CapabilityStatus::AdvisoryOnly
                    } else {
                        CapabilityStatus::Unsupported
                    }
                }
                R8CapabilityStatus::Unknown => CapabilityStatus::Unknown,
            };
            contracts.push(CapabilityContract {
                schema_version: CAPABILITY_SCHEMA_VERSION,
                id: format!("r8:{}", residency_operation_label(contract.operation)),
                operation,
                resource_kinds: vec![resource_kind_for(operation)],
                scope: CapabilityScope::default(),
                status,
                preconditions: contract.preconditions.clone(),
                constraints: vec![contract.failure_semantics.clone()],
                evidence: vec!["R8 CapabilityMatrix::pinned".to_string()],
                evidence_class: EvidenceClass::DirectObserved,
                failure_semantics: contract.failure_semantics.clone(),
                notes: contract.notes.clone(),
            });
        }
        for row in movement {
            if let Some((operation, resource_kind)) = movement_operation(row) {
                let status = movement_status(row.during_execution);
                let scope = CapabilityScope {
                    architecture: None,
                    backend: Some(if row.scope.contains("legacy") {
                        "legacy-cpu".to_string()
                    } else {
                        "forgecore".to_string()
                    }),
                    device: if row.scope.contains("legacy") {
                        Some("cpu".to_string())
                    } else {
                        None
                    },
                    source: None,
                    destination: None,
                };
                contracts.push(CapabilityContract {
                    schema_version: CAPABILITY_SCHEMA_VERSION,
                    id: format!("r9:{}:{}", row.scope, row.resource),
                    operation,
                    resource_kinds: vec![resource_kind],
                    scope,
                    status,
                    preconditions: vec![
                        "resource ownership and active-use state must be safe".to_string()
                    ],
                    constraints: vec![row.evidence.clone()],
                    evidence: vec![row.evidence.clone()],
                    evidence_class: row.evidence_class,
                    failure_semantics: "reject or report the unsupported scope".to_string(),
                    notes: vec![format!("movement row scope {}", row.scope)],
                });
            }
        }
        contracts.push(CapabilityContract {
            schema_version: CAPABILITY_SCHEMA_VERSION,
            id: "r9:forge-staging:transfer-compute-overlap".to_string(),
            operation: CapabilityOperation::TransferComputeOverlap,
            resource_kinds: vec![ResourceKind::StagingBuffer],
            scope: CapabilityScope {
                architecture: None,
                backend: Some("forge-staging".to_string()),
                device: None,
                source: Some(MemoryDomain::Host),
                destination: None,
            },
            status: CapabilityStatus::SupportedUnvalidated,
            preconditions: vec!["explicit completion and verification".to_string()],
            constraints: vec![
                "no general transfer/compute overlap contract; staging is one in-flight"
                    .to_string(),
            ],
            evidence: vec!["R8 transfer evidence".to_string()],
            evidence_class: EvidenceClass::DirectObserved,
            failure_semantics: "report negative or partial overlap".to_string(),
            notes: vec!["not a model weight streaming claim".to_string()],
        });
        contracts.push(CapabilityContract {
            schema_version: CAPABILITY_SCHEMA_VERSION,
            id: "forgecore:dynamic-resource-moves".to_string(),
            operation: CapabilityOperation::DynamicWeightMove,
            resource_kinds: vec![ResourceKind::ModelWeights],
            scope: CapabilityScope {
                architecture: None,
                backend: Some("forgecore".to_string()),
                device: None,
                source: None,
                destination: None,
            },
            status: CapabilityStatus::Unsupported,
            preconditions: vec![],
            constraints: vec!["no safe dynamic weight relocation API at the pin".to_string()],
            evidence: vec!["R9 movement matrix / native pin audit".to_string()],
            evidence_class: EvidenceClass::DirectObserved,
            failure_semantics: "refuse; do not simulate".to_string(),
            notes: vec!["static load placement only".to_string()],
        });
        for (operation, kind) in [
            (CapabilityOperation::DynamicLayerMove, ResourceKind::Layer),
            (CapabilityOperation::DynamicTensorMove, ResourceKind::Tensor),
            (CapabilityOperation::DynamicKvMove, ResourceKind::KvSequence),
            (CapabilityOperation::ExpertLoadUnload, ResourceKind::Expert),
        ] {
            contracts.push(CapabilityContract {
                schema_version: CAPABILITY_SCHEMA_VERSION,
                id: format!("forgecore:{}", operation.label()),
                operation,
                resource_kinds: vec![kind],
                scope: CapabilityScope {
                    architecture: None,
                    backend: Some("forgecore".to_string()),
                    device: None,
                    source: None,
                    destination: None,
                },
                status: CapabilityStatus::Unsupported,
                preconditions: vec![],
                constraints: vec!["no safe dynamic relocation API at the pin".to_string()],
                evidence: vec!["R9 movement matrix / native pin audit".to_string()],
                evidence_class: EvidenceClass::DirectObserved,
                failure_semantics: "refuse; do not simulate".to_string(),
                notes: vec!["static load placement only".to_string()],
            });
        }
        contracts.push(CapabilityContract {
            schema_version: CAPABILITY_SCHEMA_VERSION,
            id: "native:abort-decode".to_string(),
            operation: CapabilityOperation::AbortDecode,
            resource_kinds: vec![ResourceKind::KvSequence],
            scope: CapabilityScope {
                architecture: None,
                backend: Some("forgecore".to_string()),
                device: None,
                source: None,
                destination: None,
            },
            status: CapabilityStatus::Unsupported,
            preconditions: vec![],
            constraints: vec![
                "native callback is CPU-only and forgeCORE does not expose a setter".to_string(),
            ],
            evidence: vec!["native pin audit 2026-12-07".to_string()],
            evidence_class: EvidenceClass::DirectObserved,
            failure_semantics: "refuse in-flight interruption".to_string(),
            notes: vec!["cancel only at iteration boundaries".to_string()],
        });
        contracts.push(CapabilityContract {
            schema_version: CAPABILITY_SCHEMA_VERSION,
            id: "native:dynamic-batch-mutation".to_string(),
            operation: CapabilityOperation::DynamicBatchMutation,
            resource_kinds: vec![ResourceKind::KvSequence],
            scope: CapabilityScope {
                architecture: None,
                backend: Some("forgecore".to_string()),
                device: None,
                source: None,
                destination: None,
            },
            status: CapabilityStatus::Unsupported,
            preconditions: vec![],
            constraints: vec!["batch is immutable per decode call".to_string()],
            evidence: vec!["native pin audit 2026-12-07".to_string()],
            evidence_class: EvidenceClass::DirectObserved,
            failure_semantics: "rebuild a new batch at the boundary".to_string(),
            notes: vec!["iteration-level rebuild is a future application loop".to_string()],
        });
        contracts.push(CapabilityContract {
            schema_version: CAPABILITY_SCHEMA_VERSION,
            id: "os:read-ahead".to_string(),
            operation: CapabilityOperation::ReadAhead,
            resource_kinds: vec![ResourceKind::HostMapping],
            scope: CapabilityScope::default(),
            status: CapabilityStatus::AdvisoryOnly,
            preconditions: vec!["kernel page-cache behaviour is not application-owned".to_string()],
            constraints: vec!["no guarantee of residency or completion".to_string()],
            evidence: vec!["Linux page-cache semantics".to_string()],
            evidence_class: EvidenceClass::AnalyticalEstimate,
            failure_semantics: "advisory hint only".to_string(),
            notes: vec!["distinct from controlled reads".to_string()],
        });
        contracts.push(CapabilityContract {
            schema_version: CAPABILITY_SCHEMA_VERSION,
            id: "os:prefetch".to_string(),
            operation: CapabilityOperation::Prefetch,
            resource_kinds: vec![ResourceKind::HostMapping],
            scope: CapabilityScope::default(),
            status: CapabilityStatus::PartiallySupported,
            preconditions: vec!["bounded budget".to_string()],
            constraints: vec!["advisory page prefetch".to_string()],
            evidence: vec!["R4/R9 prefetch evidence".to_string()],
            evidence_class: EvidenceClass::DirectObserved,
            failure_semantics: "report partial/unknown".to_string(),
            notes: vec!["not controlled streaming".to_string()],
        });
        Self {
            schema_version: CAPABILITY_SCHEMA_VERSION,
            native_pin: residency.native_pin.clone(),
            contracts,
            limitations: residency.limitations.clone(),
        }
    }

    pub fn pinned() -> Self {
        Self::from_existing(&CapabilityMatrix::pinned(), &movement_matrix())
    }

    /// Find the most specific matching contract. Unknown is returned rather
    /// than assuming support.
    pub fn lookup(
        &self,
        operation: CapabilityOperation,
        scope: &CapabilityScope,
    ) -> CapabilityContract {
        let mut matches: Vec<&CapabilityContract> = self
            .contracts
            .iter()
            .filter(|contract| contract.operation == operation && contract.scope.matches(scope))
            .collect();
        matches.sort_by_key(|contract| {
            let specificity = usize::from(contract.scope.architecture.is_some())
                + usize::from(contract.scope.backend.is_some())
                + usize::from(contract.scope.device.is_some())
                + usize::from(contract.scope.source.is_some())
                + usize::from(contract.scope.destination.is_some());
            std::cmp::Reverse(specificity)
        });
        matches
            .first()
            .map(|contract| (*contract).clone())
            .unwrap_or(CapabilityContract {
                schema_version: CAPABILITY_SCHEMA_VERSION,
                id: format!("unknown:{}", operation.label()),
                operation,
                resource_kinds: Vec::new(),
                scope: scope.clone(),
                status: CapabilityStatus::Unknown,
                preconditions: Vec::new(),
                constraints: vec!["no matching capability contract".to_string()],
                evidence: vec!["unknown".to_string()],
                evidence_class: EvidenceClass::Unknown,
                failure_semantics: "abstain or reject".to_string(),
                notes: vec!["capability was not found in the registry".to_string()],
            })
    }

    pub fn check(
        &self,
        operation: CapabilityOperation,
        scope: &CapabilityScope,
    ) -> CapabilityCheck {
        let contract = self.lookup(operation, scope);
        CapabilityCheck {
            operation,
            scope: scope.clone(),
            status: contract.status,
            contract_id: contract.id,
            reasons: contract.constraints,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapabilityCheck {
    pub operation: CapabilityOperation,
    pub scope: CapabilityScope,
    pub status: CapabilityStatus,
    pub contract_id: String,
    pub reasons: Vec<String>,
}

impl CapabilityCheck {
    pub fn executable(&self) -> bool {
        self.status.executable()
    }
}

fn residency_operation_label(operation: ResidencyOperation) -> &'static str {
    match operation {
        ResidencyOperation::InitialLayerPlacement => "initial-layer-placement",
        ResidencyOperation::KvPlacementAtContextCreation => "kv-placement-at-context-creation",
        ResidencyOperation::PageRelease => "page-release",
        ResidencyOperation::PinnedStaging => "pinned-staging",
        ResidencyOperation::HostToDeviceTransfer => "host-to-device-transfer",
        ResidencyOperation::DeviceToHostTransfer => "device-to-host-transfer",
        ResidencyOperation::DynamicWeightMove => "dynamic-weight-move",
        ResidencyOperation::DynamicKvMove => "dynamic-kv-move",
        ResidencyOperation::ExpertLoadUnload => "expert-load-unload",
        ResidencyOperation::PrefixSerializeRestore => "prefix-serialize-restore",
    }
}

fn resource_kind_for(operation: CapabilityOperation) -> ResourceKind {
    match operation {
        CapabilityOperation::StaticLayerPlacement | CapabilityOperation::DynamicLayerMove => {
            ResourceKind::Layer
        }
        CapabilityOperation::KvPlacementAtContextCreation | CapabilityOperation::DynamicKvMove => {
            ResourceKind::KvSequence
        }
        CapabilityOperation::PinnedStaging => ResourceKind::PinnedBuffer,
        CapabilityOperation::HostToDeviceTransfer | CapabilityOperation::DeviceToHostTransfer => {
            ResourceKind::DeviceBuffer
        }
        CapabilityOperation::DynamicWeightMove => ResourceKind::ModelWeights,
        CapabilityOperation::DynamicTensorMove => ResourceKind::Tensor,
        CapabilityOperation::ExpertLoadUnload => ResourceKind::Expert,
        CapabilityOperation::PrefixStateExportImport => ResourceKind::PrefixState,
        CapabilityOperation::PageRelease => ResourceKind::HostMapping,
        CapabilityOperation::AbortDecode | CapabilityOperation::DynamicBatchMutation => {
            ResourceKind::KvSequence
        }
        CapabilityOperation::ReadAhead
        | CapabilityOperation::Prefetch
        | CapabilityOperation::TransferComputeOverlap => ResourceKind::HostMapping,
    }
}

fn movement_status(support: MovementSupport) -> CapabilityStatus {
    match support {
        MovementSupport::SupportedValidated => CapabilityStatus::SupportedValidated,
        MovementSupport::SupportedUnvalidated => CapabilityStatus::SupportedUnvalidated,
        MovementSupport::StaticPlacementOnly => CapabilityStatus::SupportedUnvalidated,
        MovementSupport::RequiresContextReconstruction => CapabilityStatus::PartiallySupported,
        MovementSupport::AdvisoryOnly => CapabilityStatus::AdvisoryOnly,
        MovementSupport::Unsupported => CapabilityStatus::Unsupported,
        MovementSupport::Unknown => CapabilityStatus::Unknown,
    }
}

fn movement_operation(row: &MovementRow) -> Option<(CapabilityOperation, ResourceKind)> {
    match row.resource.as_str() {
        "weights" => Some((
            CapabilityOperation::DynamicWeightMove,
            ResourceKind::ModelWeights,
        )),
        "layers" => Some((CapabilityOperation::DynamicLayerMove, ResourceKind::Layer)),
        "tensors" => Some((CapabilityOperation::DynamicTensorMove, ResourceKind::Tensor)),
        "kv-blocks" => Some((CapabilityOperation::DynamicKvMove, ResourceKind::KvSequence)),
        "experts" => Some((CapabilityOperation::ExpertLoadUnload, ResourceKind::Expert)),
        "prefix-state" => Some((
            CapabilityOperation::PrefixStateExportImport,
            ResourceKind::PrefixState,
        )),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_distinguishes_legacy_layer_move_from_forgecore() {
        let registry = CapabilityRegistry::pinned();
        let legacy_scope = CapabilityScope {
            architecture: None,
            backend: Some("legacy-cpu".to_string()),
            device: Some("cpu".to_string()),
            source: None,
            destination: None,
        };
        let check = registry.check(CapabilityOperation::DynamicLayerMove, &legacy_scope);
        assert_eq!(check.status, CapabilityStatus::SupportedValidated);
        let forgecore = registry.check(
            CapabilityOperation::DynamicLayerMove,
            &CapabilityScope {
                backend: Some("forgecore".to_string()),
                ..CapabilityScope::default()
            },
        );
        assert_eq!(forgecore.status, CapabilityStatus::Unsupported);
    }

    #[test]
    fn unknown_capability_is_not_executable() {
        let registry = CapabilityRegistry::pinned();
        let check = registry.check(
            CapabilityOperation::DynamicWeightMove,
            &CapabilityScope {
                backend: Some("forgecore".to_string()),
                ..CapabilityScope::default()
            },
        );
        assert!(!check.executable());
    }

    #[test]
    fn abort_is_unsupported_not_merely_unknown() {
        let registry = CapabilityRegistry::pinned();
        let check = registry.check(
            CapabilityOperation::AbortDecode,
            &CapabilityScope {
                backend: Some("forgecore".to_string()),
                ..CapabilityScope::default()
            },
        );
        assert_eq!(check.status, CapabilityStatus::Unsupported);
    }

    #[test]
    fn validated_contract_requires_direct_evidence() {
        let contract = CapabilityContract {
            schema_version: CAPABILITY_SCHEMA_VERSION,
            id: "x".to_string(),
            operation: CapabilityOperation::DynamicLayerMove,
            resource_kinds: vec![ResourceKind::Layer],
            scope: CapabilityScope::default(),
            status: CapabilityStatus::SupportedValidated,
            preconditions: vec![],
            constraints: vec![],
            evidence: vec!["x".to_string()],
            evidence_class: EvidenceClass::AnalyticalEstimate,
            failure_semantics: "x".to_string(),
            notes: vec![],
        };
        assert!(contract.validate().is_err());
    }
}
