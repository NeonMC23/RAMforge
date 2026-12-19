//! R9 streaming access, movement capability and out-of-core evidence models.
//!
//! This module separates observed real execution from planning and from
//! capabilities the pinned substrate cannot provide. The legacy layer-streaming
//! engine is the only validated controlled out-of-core path; ForgeCore still
//! owns mmap/demand-paged loading without runtime weight replacement.

use serde::{Deserialize, Serialize};
use std::fs::File;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::time::Instant;

pub const STREAMING_SCHEMA_VERSION: u32 = 2;

/// How a piece of evidence was obtained. This is deliberately explicit so a
/// derived or analytical value can never be presented as a direct observation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum EvidenceClass {
    DirectObserved,
    DerivedFromObservation,
    AnalyticalEstimate,
    #[default]
    Unknown,
}

impl EvidenceClass {
    pub fn label(self) -> &'static str {
        match self {
            Self::DirectObserved => "direct-observed",
            Self::DerivedFromObservation => "derived-from-observation",
            Self::AnalyticalEstimate => "analytical-estimate",
            Self::Unknown => "unknown",
        }
    }
}

/// Scope and method used for the read counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ReadAccounting {
    /// Logical tensor reads from the engine profile plus process-wide physical
    /// reads from `/proc/self/io` during the generation window.
    GenerationLogicalAndProcessPhysical,
    /// Logical tensor reads only; physical traffic was not observed.
    LogicalOnly,
    #[default]
    Unknown,
}

impl ReadAccounting {
    pub fn label(self) -> &'static str {
        match self {
            Self::GenerationLogicalAndProcessPhysical => "generation-logical-and-process-physical",
            Self::LogicalOnly => "logical-only",
            Self::Unknown => "unknown",
        }
    }
}

/// Conditions that must match before two evidence records can be compared for
/// output equivalence. Missing conditions mean "not comparable", not "equal".
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvidenceConditions {
    pub context_tokens: u64,
    pub prompt_tokens: u64,
    pub generated_tokens: u64,
    pub max_tokens: u64,
    pub temperature_bps: u16,
}

impl EvidenceConditions {
    pub fn validate(&self) -> Result<(), String> {
        if self.context_tokens == 0 || self.max_tokens == 0 {
            return Err("evidence conditions require positive context and max_tokens".to_string());
        }
        if self.prompt_tokens > self.context_tokens {
            return Err("evidence prompt tokens exceed context".to_string());
        }
        if self.generated_tokens > self.max_tokens {
            return Err("evidence generated tokens exceed max_tokens".to_string());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AccessMechanism {
    OrdinaryFileRead,
    MemoryMappedFile,
    PageCache,
    DemandPaging,
    ExplicitPrefetch,
    Readahead,
    BufferedRead,
    PinnedHostStaging,
    HostToDeviceTransfer,
    ControlledLayerStreaming,
}

impl AccessMechanism {
    pub fn label(self) -> &'static str {
        match self {
            Self::OrdinaryFileRead => "ordinary-file-read",
            Self::MemoryMappedFile => "memory-mapped-file",
            Self::PageCache => "page-cache",
            Self::DemandPaging => "demand-paging",
            Self::ExplicitPrefetch => "explicit-prefetch",
            Self::Readahead => "readahead",
            Self::BufferedRead => "buffered-read",
            Self::PinnedHostStaging => "pinned-host-staging",
            Self::HostToDeviceTransfer => "host-to-device-transfer",
            Self::ControlledLayerStreaming => "controlled-layer-streaming",
        }
    }

    pub fn is_application_controlled(self) -> bool {
        matches!(
            self,
            Self::OrdinaryFileRead
                | Self::ExplicitPrefetch
                | Self::BufferedRead
                | Self::PinnedHostStaging
                | Self::HostToDeviceTransfer
                | Self::ControlledLayerStreaming
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AccessMechanismInfo {
    pub mechanism: AccessMechanism,
    pub controlled: bool,
    pub observable: bool,
    pub description: String,
    pub limitations: Vec<String>,
}

pub fn access_mechanisms() -> Vec<AccessMechanismInfo> {
    use AccessMechanism::*;
    vec![
        AccessMechanismInfo {
            mechanism: OrdinaryFileRead,
            controlled: true,
            observable: true,
            description: "buffered/positional reads issued by RAMforge".to_string(),
            limitations: vec!["may be served by page cache".to_string()],
        },
        AccessMechanismInfo {
            mechanism: MemoryMappedFile,
            controlled: false,
            observable: false,
            description: "file mapping; the OS controls residency".to_string(),
            limitations: vec![
                "mapping is not controlled streaming".to_string(),
                "page residency is not application-owned".to_string(),
            ],
        },
        AccessMechanismInfo {
            mechanism: PageCache,
            controlled: false,
            observable: false,
            description: "kernel cache of file pages".to_string(),
            limitations: vec!["cache state is not controlled by RAMforge".to_string()],
        },
        AccessMechanismInfo {
            mechanism: DemandPaging,
            controlled: false,
            observable: true,
            description: "page faults load mapped model data on demand".to_string(),
            limitations: vec!["no bounded prefetch or per-layer ownership".to_string()],
        },
        AccessMechanismInfo {
            mechanism: ExplicitPrefetch,
            controlled: true,
            observable: true,
            description: "bounded read-ahead requested by the runtime".to_string(),
            limitations: vec!["must not exceed reserved memory".to_string()],
        },
        AccessMechanismInfo {
            mechanism: Readahead,
            controlled: false,
            observable: false,
            description: "kernel readahead".to_string(),
            limitations: vec!["heuristic and not request-specific".to_string()],
        },
        AccessMechanismInfo {
            mechanism: BufferedRead,
            controlled: true,
            observable: true,
            description: "application-owned chunk buffer".to_string(),
            limitations: vec!["copy cost into the buffer".to_string()],
        },
        AccessMechanismInfo {
            mechanism: PinnedHostStaging,
            controlled: true,
            observable: true,
            description: "explicit pinned host staging buffer".to_string(),
            limitations: vec!["pinned memory is scarce".to_string()],
        },
        AccessMechanismInfo {
            mechanism: HostToDeviceTransfer,
            controlled: true,
            observable: true,
            description: "explicit H2D transfer through forge-staging".to_string(),
            limitations: vec!["requires explicit wait and verification".to_string()],
        },
        AccessMechanismInfo {
            mechanism: ControlledLayerStreaming,
            controlled: true,
            observable: true,
            description: "load one layer under a managed RAM budget, compute, release".to_string(),
            limitations: vec![
                "validated in the legacy CPU engine, not in the ForgeCore path".to_string(),
                "reads the model repeatedly per generated token".to_string(),
            ],
        },
    ]
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MovementSupport {
    SupportedValidated,
    SupportedUnvalidated,
    StaticPlacementOnly,
    RequiresContextReconstruction,
    AdvisoryOnly,
    Unsupported,
    Unknown,
}

impl MovementSupport {
    pub fn label(self) -> &'static str {
        match self {
            Self::SupportedValidated => "supported-validated",
            Self::SupportedUnvalidated => "supported-unvalidated",
            Self::StaticPlacementOnly => "static-placement-only",
            Self::RequiresContextReconstruction => "requires-context-reconstruction",
            Self::AdvisoryOnly => "advisory-only",
            Self::Unsupported => "unsupported",
            Self::Unknown => "unknown",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MovementRow {
    pub resource: String,
    /// Execution scope this row describes. A legacy CPU validation must never
    /// be read as a ForgeCore or GPU capability.
    pub scope: String,
    pub storage_to_ram: MovementSupport,
    pub ram_to_vram: MovementSupport,
    pub vram_to_ram: MovementSupport,
    pub ram_to_storage: MovementSupport,
    pub during_execution: MovementSupport,
    pub verified_release: MovementSupport,
    pub evidence_class: EvidenceClass,
    pub evidence: String,
}

/// Capability matrix for the pinned substrate. Legacy layer streaming is
/// validated for CPU layers; ForgeCore weights/tensors/KV remain static.
pub fn movement_matrix() -> Vec<MovementRow> {
    vec![
        MovementRow {
            resource: "weights".to_string(),
            scope: "forgecore-static-placement".to_string(),
            storage_to_ram: MovementSupport::StaticPlacementOnly,
            ram_to_vram: MovementSupport::StaticPlacementOnly,
            vram_to_ram: MovementSupport::Unsupported,
            ram_to_storage: MovementSupport::Unsupported,
            during_execution: MovementSupport::Unsupported,
            verified_release: MovementSupport::Unsupported,
            evidence_class: EvidenceClass::DirectObserved,
            evidence: "ForgeCore loads mapped/static weights; no dynamic replacement".to_string(),
        },
        MovementRow {
            resource: "layers".to_string(),
            scope: "legacy-cpu-layer-streaming".to_string(),
            storage_to_ram: MovementSupport::SupportedValidated,
            ram_to_vram: MovementSupport::StaticPlacementOnly,
            vram_to_ram: MovementSupport::Unsupported,
            ram_to_storage: MovementSupport::SupportedValidated,
            during_execution: MovementSupport::SupportedValidated,
            verified_release: MovementSupport::SupportedValidated,
            evidence_class: EvidenceClass::DirectObserved,
            evidence:
                "legacy CPU layer-wise streaming validated; ForgeCore layer placement is static"
                    .to_string(),
        },
        MovementRow {
            resource: "tensors".to_string(),
            scope: "forgecore-static-placement".to_string(),
            storage_to_ram: MovementSupport::StaticPlacementOnly,
            ram_to_vram: MovementSupport::StaticPlacementOnly,
            vram_to_ram: MovementSupport::Unsupported,
            ram_to_storage: MovementSupport::Unsupported,
            during_execution: MovementSupport::Unsupported,
            verified_release: MovementSupport::Unsupported,
            evidence_class: EvidenceClass::AnalyticalEstimate,
            evidence: "no safe per-tensor replacement in ForgeCore context".to_string(),
        },
        MovementRow {
            resource: "kv-blocks".to_string(),
            scope: "forgecore-context-creation".to_string(),
            storage_to_ram: MovementSupport::Unsupported,
            ram_to_vram: MovementSupport::StaticPlacementOnly,
            vram_to_ram: MovementSupport::Unsupported,
            ram_to_storage: MovementSupport::Unsupported,
            during_execution: MovementSupport::Unsupported,
            verified_release: MovementSupport::Unsupported,
            evidence_class: EvidenceClass::DirectObserved,
            evidence: "KV placement is creation-time only".to_string(),
        },
        MovementRow {
            resource: "experts".to_string(),
            scope: "forgecore-advisory".to_string(),
            storage_to_ram: MovementSupport::AdvisoryOnly,
            ram_to_vram: MovementSupport::AdvisoryOnly,
            vram_to_ram: MovementSupport::Unsupported,
            ram_to_storage: MovementSupport::Unsupported,
            during_execution: MovementSupport::Unsupported,
            verified_release: MovementSupport::Unsupported,
            evidence_class: EvidenceClass::AnalyticalEstimate,
            evidence: "no native expert load/unload API".to_string(),
        },
        MovementRow {
            resource: "staging-buffers".to_string(),
            scope: "forge-staging-transfer-primitive".to_string(),
            storage_to_ram: MovementSupport::SupportedValidated,
            ram_to_vram: MovementSupport::SupportedValidated,
            vram_to_ram: MovementSupport::SupportedValidated,
            ram_to_storage: MovementSupport::Unsupported,
            during_execution: MovementSupport::SupportedUnvalidated,
            verified_release: MovementSupport::SupportedValidated,
            evidence_class: EvidenceClass::DirectObserved,
            evidence: "forge-staging transfers with waits and verification; transfer overlap is not a general contract"
                .to_string(),
        },
        MovementRow {
            resource: "prefix-state".to_string(),
            scope: "forgecore-state-export-import".to_string(),
            storage_to_ram: MovementSupport::RequiresContextReconstruction,
            ram_to_vram: MovementSupport::RequiresContextReconstruction,
            vram_to_ram: MovementSupport::Unsupported,
            ram_to_storage: MovementSupport::RequiresContextReconstruction,
            during_execution: MovementSupport::Unsupported,
            verified_release: MovementSupport::Unknown,
            evidence_class: EvidenceClass::AnalyticalEstimate,
            evidence: "state export/import exists; no retention manager".to_string(),
        },
    ]
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PolicyStatus {
    Validated,
    Planned,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamingPolicyInfo {
    pub policy: String,
    pub status: PolicyStatus,
    pub inputs: Vec<String>,
    pub assumptions: Vec<String>,
    pub expected_benefit: String,
    pub limitations: Vec<String>,
}

pub fn streaming_policies() -> Vec<StreamingPolicyInfo> {
    vec![
        StreamingPolicyInfo {
            policy: "sequential-layer".to_string(),
            status: PolicyStatus::Validated,
            inputs: vec!["model layer order".to_string(), "RAM budget".to_string()],
            assumptions: vec!["one layer can fit with persistent weights".to_string()],
            expected_benefit: "executes models larger than the managed RAM budget".to_string(),
            limitations: vec![
                "legacy CPU engine only".to_string(),
                "repeated reads per token".to_string(),
            ],
        },
        StreamingPolicyInfo {
            policy: "layer-prefetch".to_string(),
            status: PolicyStatus::Planned,
            inputs: vec![
                "next-layer dependency".to_string(),
                "free buffers".to_string(),
            ],
            assumptions: vec!["layer execution order is monotonic".to_string()],
            expected_benefit: "hide layer read latency behind compute".to_string(),
            limitations: vec!["requires safe overlap and buffer ownership".to_string()],
        },
        StreamingPolicyInfo {
            policy: "fixed-window".to_string(),
            status: PolicyStatus::Planned,
            inputs: vec!["window size".to_string(), "storage latency".to_string()],
            assumptions: vec!["storage can sustain the window".to_string()],
            expected_benefit: "bounded read-ahead".to_string(),
            limitations: vec!["extra host memory".to_string()],
        },
        StreamingPolicyInfo {
            policy: "adaptive-window".to_string(),
            status: PolicyStatus::Planned,
            inputs: vec![
                "measured latency".to_string(),
                "memory pressure".to_string(),
            ],
            assumptions: vec!["feedback is stable".to_string()],
            expected_benefit: "adjust prefetch to pressure and storage".to_string(),
            limitations: vec!["not implemented".to_string()],
        },
        StreamingPolicyInfo {
            policy: "demand".to_string(),
            status: PolicyStatus::Planned,
            inputs: vec!["consumer request".to_string()],
            assumptions: vec!["consumer can wait for reads".to_string()],
            expected_benefit: "minimum memory".to_string(),
            limitations: vec!["no latency hiding".to_string()],
        },
        StreamingPolicyInfo {
            policy: "pressure-aware".to_string(),
            status: PolicyStatus::Planned,
            inputs: vec!["R8 pressure".to_string(), "buffer availability".to_string()],
            assumptions: vec!["pressure observations are timely".to_string()],
            expected_benefit: "avoid OOM while streaming".to_string(),
            limitations: vec!["requires admission integration".to_string()],
        },
        StreamingPolicyInfo {
            policy: "storage-aware".to_string(),
            status: PolicyStatus::Planned,
            inputs: vec![
                "device class".to_string(),
                "measured throughput".to_string(),
            ],
            assumptions: vec!["storage identity is reliable".to_string()],
            expected_benefit: "choose chunk/queue per device".to_string(),
            limitations: vec!["shared USB/HDD contention".to_string()],
        },
    ]
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayerStreamRange {
    pub layer: u32,
    pub tensor_bytes: u64,
    pub tensor_count: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamingPlan {
    pub schema_version: u32,
    pub access_mechanism: AccessMechanism,
    pub policy: String,
    pub model_bytes: u64,
    pub persistent_bytes: u64,
    pub tensor_payload_bytes: u64,
    pub layers: Vec<LayerStreamRange>,
    pub kv_bytes: u64,
    pub scratch_bytes: u64,
    pub chunk_bytes: u64,
    pub queue_depth: u32,
    pub prefetch_window: u32,
    pub estimated_host_peak_bytes: u64,
    pub estimated_vram_peak_bytes: u64,
    pub host_budget_bytes: u64,
    pub vram_budget_bytes: u64,
    pub feasible: bool,
    pub infeasible_reasons: Vec<String>,
    pub explanations: Vec<String>,
    pub limitations: Vec<String>,
}

impl StreamingPlan {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != STREAMING_SCHEMA_VERSION {
            return Err(format!(
                "unsupported streaming plan schema {}",
                self.schema_version
            ));
        }
        if self.feasible && !self.infeasible_reasons.is_empty() {
            return Err("feasible streaming plan has infeasible reasons".to_string());
        }
        if !self.feasible && self.infeasible_reasons.is_empty() {
            return Err("infeasible streaming plan has no reasons".to_string());
        }
        if self.chunk_bytes == 0 || self.queue_depth == 0 || self.queue_depth > 64 {
            return Err("streaming plan has an invalid chunk/queue".to_string());
        }
        if self.prefetch_window == 0 {
            return Err("streaming plan has a zero prefetch window".to_string());
        }
        if self.tensor_payload_bytes > self.model_bytes {
            return Err("tensor payload exceeds total model bytes".to_string());
        }
        let layer_bytes = self
            .layers
            .iter()
            .map(|layer| layer.tensor_bytes)
            .fold(0u64, u64::saturating_add);
        if self.persistent_bytes.saturating_add(layer_bytes) > self.tensor_payload_bytes {
            return Err(
                "persistent plus layer bytes exceed tensor payload; resource model is inconsistent"
                    .to_string(),
            );
        }
        let expected_host_peak = self
            .persistent_bytes
            .saturating_add(
                self.layers
                    .iter()
                    .map(|layer| layer.tensor_bytes)
                    .max()
                    .unwrap_or(0),
            )
            .saturating_add(self.kv_bytes)
            .saturating_add(self.scratch_bytes)
            .saturating_add(self.chunk_bytes.saturating_mul(u64::from(self.queue_depth)));
        if self.estimated_host_peak_bytes != expected_host_peak {
            return Err("streaming host peak does not match its components".to_string());
        }
        if self.host_budget_bytes == 0 {
            return Err("streaming plan has a zero host budget".to_string());
        }
        if self.feasible && self.estimated_host_peak_bytes > self.host_budget_bytes {
            return Err("feasible streaming plan exceeds its host budget".to_string());
        }
        if self.vram_budget_bytes > 0
            && self.estimated_vram_peak_bytes > self.vram_budget_bytes
            && self.feasible
        {
            return Err("feasible streaming plan exceeds its VRAM budget".to_string());
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
pub fn plan_legacy_layer_streaming(
    model_bytes: u64,
    persistent_bytes: u64,
    tensor_payload_bytes: u64,
    layers: Vec<LayerStreamRange>,
    kv_bytes: u64,
    scratch_bytes: u64,
    host_budget_bytes: u64,
    vram_budget_bytes: u64,
    chunk_bytes: u64,
    queue_depth: u32,
) -> Result<StreamingPlan, String> {
    if chunk_bytes == 0 || queue_depth == 0 || queue_depth > 64 {
        return Err("streaming chunk/queue must be positive and queue <=64".to_string());
    }
    let largest_layer = layers
        .iter()
        .map(|layer| layer.tensor_bytes)
        .max()
        .unwrap_or(0);
    let host_peak = persistent_bytes
        .saturating_add(largest_layer)
        .saturating_add(kv_bytes)
        .saturating_add(scratch_bytes)
        .saturating_add(chunk_bytes.saturating_mul(u64::from(queue_depth)));
    // The legacy layer-streaming engine is CPU-only; it does not transfer
    // weights into VRAM, so the streaming VRAM peak is zero.
    let vram_peak = 0u64;
    let mut reasons = Vec::new();
    if host_budget_bytes == 0 || host_peak > host_budget_bytes {
        reasons.push(format!(
            "legacy streaming host peak {host_peak} exceeds budget {host_budget_bytes}"
        ));
    }
    if vram_budget_bytes > 0 && vram_peak > vram_budget_bytes {
        reasons.push(format!(
            "transfer VRAM peak {vram_peak} exceeds budget {vram_budget_bytes}"
        ));
    }
    let feasible = reasons.is_empty();
    let plan = StreamingPlan {
        schema_version: STREAMING_SCHEMA_VERSION,
        access_mechanism: AccessMechanism::ControlledLayerStreaming,
        policy: "sequential-layer".to_string(),
        model_bytes,
        persistent_bytes,
        tensor_payload_bytes,
        layers,
        kv_bytes,
        scratch_bytes,
        chunk_bytes,
        queue_depth,
        prefetch_window: 1,
        estimated_host_peak_bytes: host_peak,
        estimated_vram_peak_bytes: vram_peak,
        host_budget_bytes,
        vram_budget_bytes,
        feasible,
        infeasible_reasons: reasons,
        explanations: vec![
            "legacy CPU engine loads one layer, computes, and releases it".to_string(),
            "managed budget excludes OS page cache and process RSS".to_string(),
        ],
        limitations: vec![
            "validated only in the legacy CPU engine".to_string(),
            "ForgeCore has no controlled weight streaming path".to_string(),
            "host peak is analytical; observed managed peak must be recorded separately"
                .to_string(),
        ],
    };
    plan.validate()?;
    Ok(plan)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OutOfCoreEvidence {
    pub schema_version: u32,
    pub model_fingerprint: Option<String>,
    pub model_bytes: u64,
    pub backend: String,
    pub ram_budget_bytes: u64,
    pub managed_peak_bytes: Option<u64>,
    pub process_rss_bytes: Option<u64>,
    pub logical_bytes_read: Option<u64>,
    pub physical_bytes_read: Option<u64>,
    pub generation_total_ns: Option<u64>,
    pub output_text: Option<String>,
    pub baseline_output_text: Option<String>,
    pub output_match: Option<bool>,
    pub captured_at_unix_ms: Option<u64>,
    /// True only when the model exceeds the declared managed host budget.
    pub out_of_core: bool,
    /// GGUF file bytes (including metadata), when known.
    #[serde(default)]
    pub model_file_bytes: Option<u64>,
    /// Stable artifact identity, when the engine could derive one.
    #[serde(default)]
    pub artifact_identity: Option<String>,
    #[serde(default)]
    pub hardware_fingerprint: Option<String>,
    #[serde(default)]
    pub device: String,
    #[serde(default)]
    pub evidence_class: EvidenceClass,
    #[serde(default)]
    pub read_accounting: ReadAccounting,
    #[serde(default)]
    pub measurement_method: String,
    #[serde(default)]
    pub conditions: Option<EvidenceConditions>,
    #[serde(default)]
    pub baseline_evidence_id: Option<String>,
    #[serde(default)]
    pub baseline_model_bytes: Option<u64>,
    #[serde(default)]
    pub baseline_conditions: Option<EvidenceConditions>,
    #[serde(default)]
    pub baseline_model_match: Option<bool>,
    #[serde(default)]
    pub baseline_conditions_match: Option<bool>,
    pub limitations: Vec<String>,
}

impl OutOfCoreEvidence {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != STREAMING_SCHEMA_VERSION {
            return Err(format!(
                "unsupported out-of-core evidence schema {}",
                self.schema_version
            ));
        }
        if self.model_bytes == 0 || self.ram_budget_bytes == 0 {
            return Err("out-of-core evidence model/budget must be positive".to_string());
        }
        if self.out_of_core != (self.model_bytes > self.ram_budget_bytes) {
            return Err(
                "out_of_core flag must match whether model bytes exceed the RAM budget".to_string(),
            );
        }
        if self.backend.is_empty() {
            return Err("out-of-core evidence backend is empty".to_string());
        }
        if let Some(peak) = self.managed_peak_bytes {
            if peak > self.ram_budget_bytes {
                return Err("managed peak exceeds the declared RAM budget".to_string());
            }
        }
        if self.out_of_core {
            if self.backend != "legacy-cpu" {
                return Err(
                    "out-of-core evidence is only valid for the legacy-cpu backend at this pin"
                        .to_string(),
                );
            }
            if self.evidence_class != EvidenceClass::DirectObserved {
                return Err(
                    "out-of-core evidence requires a directly observed evidence class".to_string(),
                );
            }
            if self.managed_peak_bytes.is_none() {
                return Err("out-of-core evidence requires an observed managed peak".to_string());
            }
            if self.device.is_empty() {
                return Err("out-of-core evidence requires a device identity".to_string());
            }
            if self
                .hardware_fingerprint
                .as_deref()
                .filter(|value| !value.is_empty())
                .is_none()
            {
                return Err("out-of-core evidence requires a hardware fingerprint".to_string());
            }
            if self.measurement_method.trim().is_empty() {
                return Err("out-of-core evidence requires a measurement method".to_string());
            }
            if self.read_accounting == ReadAccounting::Unknown {
                return Err("out-of-core evidence requires read accounting scope".to_string());
            }
            if self
                .artifact_identity
                .as_deref()
                .filter(|value| !value.is_empty())
                .is_none()
            {
                return Err("out-of-core evidence requires an artifact identity".to_string());
            }
            if let Some(file_bytes) = self.model_file_bytes {
                if file_bytes < self.model_bytes {
                    return Err("model file bytes are smaller than model weight bytes".to_string());
                }
            } else {
                return Err("out-of-core evidence requires model file bytes".to_string());
            }
            if self.logical_bytes_read.unwrap_or(0) == 0 {
                return Err("out-of-core evidence requires logical bytes read".to_string());
            }
            if self.physical_bytes_read.unwrap_or(0) == 0 {
                return Err("out-of-core evidence requires physical bytes read".to_string());
            }
            if self.generation_total_ns.unwrap_or(0) == 0 {
                return Err("out-of-core evidence requires generation duration".to_string());
            }
            if self.captured_at_unix_ms.is_none() {
                return Err("out-of-core evidence requires a capture timestamp".to_string());
            }
            let conditions = self
                .conditions
                .as_ref()
                .ok_or_else(|| "out-of-core evidence requires conditions".to_string())?;
            conditions.validate()?;
        }
        if let Some(conditions) = self.conditions.as_ref() {
            conditions.validate()?;
        }
        if self.baseline_output_text.is_some() != self.output_match.is_some() {
            return Err(
                "baseline text and output match must be present or absent together".to_string(),
            );
        }
        if self.baseline_output_text.is_some() && self.output_text.is_none() {
            return Err("baseline comparison requires current output text".to_string());
        }
        if self.output_match == Some(true) {
            if self.baseline_output_text.as_deref() != self.output_text.as_deref() {
                return Err("output_match=true but output texts differ".to_string());
            }
            if self.baseline_model_match != Some(true) {
                return Err(
                    "output_match=true requires matching baseline model identity".to_string(),
                );
            }
            if self.baseline_conditions_match != Some(true) {
                return Err("output_match=true requires matching baseline conditions".to_string());
            }
            if self.baseline_conditions.is_none() {
                return Err("output_match=true requires recorded baseline conditions".to_string());
            }
        }
        if self.baseline_model_match == Some(true)
            && self.baseline_model_bytes != Some(self.model_bytes)
        {
            return Err("baseline_model_match=true with different model sizes".to_string());
        }
        if self.baseline_conditions_match == Some(true)
            && self.baseline_conditions.as_ref() != self.conditions.as_ref()
        {
            return Err("baseline_conditions_match=true with different conditions".to_string());
        }
        Ok(())
    }

    /// Physical-read amplification relative to logical tensor reads.
    pub fn physical_amplification_bps(&self) -> Option<u32> {
        let logical = self.logical_bytes_read?;
        let physical = self.physical_bytes_read?;
        if logical == 0 {
            return None;
        }
        Some(((physical.saturating_mul(10_000)) / logical).min(u64::from(u32::MAX)) as u32)
    }

    pub fn exceeded_tier(&self) -> &'static str {
        "managed-host-ram"
    }
}

/// How a read workload is coordinated with its consumer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OverlapMode {
    /// Read the chunk, then consume it, with a single buffer.
    Serial,
    /// Read ahead into a bounded buffer pool while the consumer works.
    Pipelined,
}

impl OverlapMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Serial => "serial",
            Self::Pipelined => "pipelined",
        }
    }
}

/// Configuration for the coordinated read/consume benchmark.
///
/// The consumer is a synthetic CPU workload. It deliberately measures overlap
/// of application-owned reads with application-owned work; it is not a model
/// forward pass and must never be reported as inference throughput.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct OverlapConfig {
    pub offset_bytes: u64,
    pub bytes: u64,
    pub chunk_bytes: u64,
    pub queue_depth: u32,
    /// Number of hashing passes applied to each chunk by the synthetic consumer.
    pub consumer_passes: u32,
}

impl OverlapConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.chunk_bytes == 0 {
            return Err("overlap chunk must be positive".to_string());
        }
        if self.queue_depth == 0 || self.queue_depth > 64 {
            return Err("overlap queue depth must be in 1..=64".to_string());
        }
        if self.consumer_passes == 0 || self.consumer_passes > 1024 {
            return Err("overlap consumer passes must be in 1..=1024".to_string());
        }
        Ok(())
    }
}

/// Measured coordination result for one mode. Timings are wall-clock and come
/// from the same process that performed the reads.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OverlapReport {
    pub schema_version: u32,
    pub mode: OverlapMode,
    pub path: String,
    pub offset_bytes: u64,
    pub requested_bytes: u64,
    pub logical_bytes: u64,
    pub chunks_completed: u64,
    pub chunk_bytes: u64,
    pub queue_depth: u32,
    pub consumer_passes: u32,
    pub wall_ns: u64,
    pub read_busy_ns: u64,
    pub consume_busy_ns: u64,
    pub bytes_per_second: f64,
    pub buffers_allocated: u64,
    pub buffer_reuses: u64,
    pub peak_inflight_bytes: u64,
    pub short_reads: u64,
    pub cancelled: bool,
    pub consumer: String,
    pub notes: Vec<String>,
}

impl OverlapReport {
    pub fn serialized_busy_ns(&self) -> u64 {
        self.read_busy_ns.saturating_add(self.consume_busy_ns)
    }

    /// Fraction of the serialized read+consume busy time that the wall clock
    /// avoided. Zero means no observed overlap; negative values are clamped.
    pub fn overlap_bps(&self) -> u32 {
        let busy = self.serialized_busy_ns();
        if busy == 0 {
            return 0;
        }
        let saved = busy.saturating_sub(self.wall_ns);
        ((saved.saturating_mul(10_000)) / busy) as u32
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != STREAMING_SCHEMA_VERSION {
            return Err(format!(
                "unsupported overlap report schema {}",
                self.schema_version
            ));
        }
        if self.logical_bytes > self.requested_bytes {
            return Err("overlap logical bytes exceed the requested range".to_string());
        }
        if self.chunks_completed > self.requested_bytes.div_ceil(self.chunk_bytes.max(1)) {
            return Err("overlap chunk count exceeds the requested range".to_string());
        }
        if !self.cancelled && self.logical_bytes != self.requested_bytes {
            return Err("completed overlap report did not read the requested bytes".to_string());
        }
        if self.peak_inflight_bytes == 0 {
            return Err("overlap report has no in-flight bound".to_string());
        }
        let max_buffers = u64::from(self.queue_depth) + 2;
        if self.buffers_allocated > max_buffers {
            return Err(format!(
                "overlap report allocated {} buffers, above the bound {}",
                self.buffers_allocated, max_buffers
            ));
        }
        if !self.cancelled && self.buffer_reuses > self.chunks_completed {
            return Err("overlap report reuses exceed completed chunks".to_string());
        }
        Ok(())
    }
}

fn hash_passes(bytes: &[u8], passes: u32) -> u64 {
    // FNV-1a over 64-bit words. This is a synthetic, cache-friendly consumer
    // used only to give the coordination benchmark measurable work.
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for _ in 0..passes {
        let (words, remainder) = bytes.as_chunks::<8>();
        for word in words {
            let value = u64::from_le_bytes(*word);
            hash ^= value;
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        for &byte in remainder {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    hash
}

fn read_exact_at(file: &File, buffer: &mut [u8], mut offset: u64) -> std::io::Result<usize> {
    use std::os::unix::fs::FileExt;
    let mut filled = 0usize;
    while filled < buffer.len() {
        match file.read_at(&mut buffer[filled..], offset) {
            Ok(0) => break,
            Ok(read) => {
                filled += read;
                offset = offset.saturating_add(read as u64);
            }
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(error),
        }
    }
    Ok(filled)
}

fn overlap_range(path: &Path, config: &OverlapConfig) -> Result<(File, u64), String> {
    config.validate()?;
    let file = File::open(path).map_err(|error| format!("open {}: {error}", path.display()))?;
    let file_len = file
        .metadata()
        .map_err(|error| format!("metadata {}: {error}", path.display()))?
        .len();
    if config.offset_bytes >= file_len {
        return Err(format!(
            "offset {} is at or beyond file size {}",
            config.offset_bytes, file_len
        ));
    }
    let requested = config
        .bytes
        .min(file_len.saturating_sub(config.offset_bytes));
    if requested == 0 {
        return Err("requested byte range is empty".to_string());
    }
    Ok((file, requested))
}

fn chunk_want(requested: u64, chunk_bytes: u64, index: u64) -> usize {
    let relative = index.saturating_mul(chunk_bytes);
    requested.saturating_sub(relative).min(chunk_bytes) as usize
}

fn empty_report(
    mode: OverlapMode,
    path: &Path,
    config: &OverlapConfig,
    requested: u64,
) -> OverlapReport {
    OverlapReport {
        schema_version: STREAMING_SCHEMA_VERSION,
        mode,
        path: path.to_string_lossy().to_string(),
        offset_bytes: config.offset_bytes,
        requested_bytes: requested,
        logical_bytes: 0,
        chunks_completed: 0,
        chunk_bytes: config.chunk_bytes,
        queue_depth: config.queue_depth,
        consumer_passes: config.consumer_passes,
        wall_ns: 0,
        read_busy_ns: 0,
        consume_busy_ns: 0,
        bytes_per_second: 0.0,
        buffers_allocated: 0,
        buffer_reuses: 0,
        peak_inflight_bytes: 0,
        short_reads: 0,
        cancelled: false,
        consumer: "synthetic-hash".to_string(),
        notes: vec![
            "the consumer is synthetic hashing, not model inference".to_string(),
            "timings are wall-clock observations in this process".to_string(),
        ],
    }
}

/// Run a coordinated read/consume workload with application-owned buffers.
pub fn run_overlap_pipeline(
    path: &Path,
    mode: OverlapMode,
    config: OverlapConfig,
) -> Result<OverlapReport, String> {
    run_overlap_pipeline_controlled(path, mode, config, None, None)
}

/// Same as [`run_overlap_pipeline`] with cancellation and deterministic
/// failure injection for coordination tests.
pub fn run_overlap_pipeline_controlled(
    path: &Path,
    mode: OverlapMode,
    config: OverlapConfig,
    cancel: Option<Arc<AtomicBool>>,
    fail_after_chunks: Option<u64>,
) -> Result<OverlapReport, String> {
    run_overlap_pipeline_with_control(path, mode, config, cancel, fail_after_chunks, None)
}

/// Full coordination control surface. `fail_after_consumed` injects a
/// consumer-side failure after the requested number of chunks and must still
/// terminate the reader, recycle buffers and release the file handle.
pub fn run_overlap_pipeline_with_control(
    path: &Path,
    mode: OverlapMode,
    config: OverlapConfig,
    cancel: Option<Arc<AtomicBool>>,
    fail_after_chunks: Option<u64>,
    fail_after_consumed: Option<u64>,
) -> Result<OverlapReport, String> {
    let (file, requested) = overlap_range(path, &config)?;
    let chunks = requested.div_ceil(config.chunk_bytes);
    let chunk_bytes = config.chunk_bytes;
    let mut report = empty_report(mode, path, &config, requested);
    report.peak_inflight_bytes = match mode {
        OverlapMode::Serial => chunk_bytes,
        OverlapMode::Pipelined => chunk_bytes.saturating_mul(u64::from(config.queue_depth) + 1),
    };
    let started = Instant::now();
    let mut cancelled = false;

    match mode {
        OverlapMode::Serial => {
            let mut buffer = vec![0u8; chunk_bytes as usize];
            for index in 0..chunks {
                if cancel
                    .as_ref()
                    .map(|token| token.load(Ordering::Relaxed))
                    .unwrap_or(false)
                {
                    cancelled = true;
                    break;
                }
                if fail_after_chunks == Some(index) {
                    return Err(format!(
                        "injected read failure at chunk {} of {}",
                        index, chunks
                    ));
                }
                let want = chunk_want(requested, chunk_bytes, index);
                let offset = config.offset_bytes.saturating_add(index * chunk_bytes);
                let read_started = Instant::now();
                let read = read_exact_at(&file, &mut buffer[..want], offset)
                    .map_err(|error| format!("read_at offset {offset}: {error}"))?;
                report.read_busy_ns = report
                    .read_busy_ns
                    .saturating_add(read_started.elapsed().as_nanos() as u64);
                if read < want {
                    report.short_reads = report.short_reads.saturating_add(1);
                }
                if fail_after_consumed == Some(report.chunks_completed) {
                    return Err(format!(
                        "injected consumer failure after chunk {} of {}",
                        report.chunks_completed, chunks
                    ));
                }
                let consume_started = Instant::now();
                std::hint::black_box(hash_passes(&buffer[..read], config.consumer_passes));
                report.consume_busy_ns = report
                    .consume_busy_ns
                    .saturating_add(consume_started.elapsed().as_nanos() as u64);
                report.logical_bytes = report.logical_bytes.saturating_add(read as u64);
                report.chunks_completed = report.chunks_completed.saturating_add(1);
            }
            report.buffers_allocated = 1;
            report.buffer_reuses = report.chunks_completed.saturating_sub(1);
        }
        OverlapMode::Pipelined => {
            let (sender, receiver) = mpsc::sync_channel::<Result<(u64, Vec<u8>, usize, u64), String>>(
                config.queue_depth as usize,
            );
            let (recycle_sender, recycle_receiver) = mpsc::channel::<Vec<u8>>();
            let reader_cancel = cancel.clone();
            let reader_path = path.to_path_buf();
            let reader = std::thread::spawn(move || -> Result<(u64, u64, u64), String> {
                let file = File::open(&reader_path)
                    .map_err(|error| format!("open {}: {error}", reader_path.display()))?;
                let mut allocated = 0u64;
                let mut reused = 0u64;
                let mut short_reads = 0u64;
                for index in 0..chunks {
                    if reader_cancel
                        .as_ref()
                        .map(|token| token.load(Ordering::Relaxed))
                        .unwrap_or(false)
                    {
                        break;
                    }
                    if fail_after_chunks == Some(index) {
                        let _ = sender.send(Err(format!(
                            "injected read failure at chunk {} of {}",
                            index, chunks
                        )));
                        break;
                    }
                    let mut buffer = match recycle_receiver.try_recv() {
                        Ok(buffer) => {
                            reused = reused.saturating_add(1);
                            buffer
                        }
                        Err(mpsc::TryRecvError::Empty) | Err(mpsc::TryRecvError::Disconnected) => {
                            allocated = allocated.saturating_add(1);
                            vec![0u8; chunk_bytes as usize]
                        }
                    };
                    let want = chunk_want(requested, chunk_bytes, index);
                    let offset = config.offset_bytes.saturating_add(index * chunk_bytes);
                    let read_started = Instant::now();
                    let read = read_exact_at(&file, &mut buffer[..want], offset)
                        .map_err(|error| format!("read_at offset {offset}: {error}"))?;
                    let read_ns = read_started.elapsed().as_nanos() as u64;
                    if read < want {
                        short_reads = short_reads.saturating_add(1);
                    }
                    if sender.send(Ok((index, buffer, read, read_ns))).is_err() {
                        break;
                    }
                }
                Ok((allocated, reused, short_reads))
            });

            let mut consumer_error: Option<String> = None;
            for _ in 0..chunks {
                if cancel
                    .as_ref()
                    .map(|token| token.load(Ordering::Relaxed))
                    .unwrap_or(false)
                {
                    cancelled = true;
                    break;
                }
                let item = match receiver.recv() {
                    Ok(item) => item,
                    Err(_) => {
                        // The reader may observe cancellation and exit before
                        // sending its first item after our pre-recv check. Treat
                        // that as the requested cancellation, not a short read.
                        if cancel
                            .as_ref()
                            .map(|token| token.load(Ordering::Relaxed))
                            .unwrap_or(false)
                        {
                            cancelled = true;
                        }
                        break;
                    }
                };
                let (_, buffer, read, read_ns) = match item {
                    Ok(item) => item,
                    Err(error) => {
                        consumer_error = Some(error);
                        break;
                    }
                };
                report.read_busy_ns = report.read_busy_ns.saturating_add(read_ns);
                if fail_after_consumed == Some(report.chunks_completed) {
                    consumer_error = Some(format!(
                        "injected consumer failure after chunk {} of {}",
                        report.chunks_completed, chunks
                    ));
                    break;
                }
                let consume_started = Instant::now();
                std::hint::black_box(hash_passes(&buffer[..read], config.consumer_passes));
                report.consume_busy_ns = report
                    .consume_busy_ns
                    .saturating_add(consume_started.elapsed().as_nanos() as u64);
                report.logical_bytes = report.logical_bytes.saturating_add(read as u64);
                report.chunks_completed = report.chunks_completed.saturating_add(1);
                // A failed recycle send means the reader has already stopped;
                // it is not an error by itself.
                let _ = recycle_sender.send(buffer);
            }
            drop(recycle_sender);
            // Dropping the receiver releases a reader blocked on a full
            // bounded channel, so cancellation/failure cannot deadlock join.
            drop(receiver);
            let reader_result = reader
                .join()
                .map_err(|_| "overlap reader thread panicked".to_string())?;
            if let Some(error) = consumer_error {
                return Err(error);
            }
            let (allocated, reused, short_reads) = reader_result?;
            report.buffers_allocated = allocated;
            report.buffer_reuses = reused;
            report.short_reads = short_reads;
        }
    }

    report.cancelled = cancelled;
    report.wall_ns = started.elapsed().as_nanos() as u64;
    report.bytes_per_second = if report.wall_ns == 0 {
        0.0
    } else {
        report.logical_bytes as f64 / (report.wall_ns as f64 / 1_000_000_000.0)
    };
    if !cancelled && report.logical_bytes != requested {
        return Err(format!(
            "overlap pipeline read {} of {} requested bytes",
            report.logical_bytes, requested
        ));
    }
    report.validate()?;
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layer(layer: u32, bytes: u64) -> LayerStreamRange {
        LayerStreamRange {
            layer,
            tensor_bytes: bytes,
            tensor_count: 8,
        }
    }

    #[test]
    fn access_mechanisms_distinguish_controlled_and_os_paths() {
        let mechanisms = access_mechanisms();
        let mmap = mechanisms
            .iter()
            .find(|info| info.mechanism == AccessMechanism::MemoryMappedFile)
            .unwrap();
        assert!(!mmap.controlled);
        let streaming = mechanisms
            .iter()
            .find(|info| info.mechanism == AccessMechanism::ControlledLayerStreaming)
            .unwrap();
        assert!(streaming.controlled);
    }

    #[test]
    fn movement_matrix_marks_dynamic_weights_unsupported() {
        let matrix = movement_matrix();
        let weights = matrix.iter().find(|row| row.resource == "weights").unwrap();
        assert_eq!(weights.during_execution, MovementSupport::Unsupported);
        let staging = matrix
            .iter()
            .find(|row| row.resource == "staging-buffers")
            .unwrap();
        assert_eq!(staging.ram_to_vram, MovementSupport::SupportedValidated);
    }

    #[test]
    fn legacy_plan_is_infeasible_when_one_layer_does_not_fit() {
        let plan = plan_legacy_layer_streaming(
            1_000,
            100,
            900,
            vec![layer(0, 300), layer(1, 300)],
            50,
            50,
            400,
            100,
            32,
            2,
        )
        .unwrap();
        assert!(!plan.feasible);
        assert!(plan
            .infeasible_reasons
            .iter()
            .any(|reason| reason.contains("host peak")));
    }

    #[test]
    fn legacy_plan_is_feasible_when_layer_fits() {
        let plan = plan_legacy_layer_streaming(
            1_000,
            100,
            900,
            vec![layer(0, 300), layer(1, 300)],
            50,
            50,
            1_000,
            100,
            32,
            2,
        )
        .unwrap();
        assert!(plan.feasible);
        assert_eq!(plan.estimated_host_peak_bytes, 564);
    }

    #[test]
    fn out_of_core_evidence_requires_exceeded_budget() {
        let evidence = OutOfCoreEvidence {
            schema_version: STREAMING_SCHEMA_VERSION,
            model_fingerprint: Some("m".to_string()),
            model_bytes: 1_000,
            backend: "legacy-cpu".to_string(),
            ram_budget_bytes: 500,
            managed_peak_bytes: Some(480),
            process_rss_bytes: Some(600),
            logical_bytes_read: Some(2_000),
            physical_bytes_read: Some(2_000),
            generation_total_ns: Some(1),
            output_text: Some("a".to_string()),
            baseline_output_text: Some("a".to_string()),
            output_match: Some(true),
            captured_at_unix_ms: Some(1),
            out_of_core: true,
            model_file_bytes: Some(1_000),
            artifact_identity: Some("artifact".to_string()),
            hardware_fingerprint: Some("hw".to_string()),
            device: "cpu".to_string(),
            evidence_class: EvidenceClass::DirectObserved,
            read_accounting: ReadAccounting::GenerationLogicalAndProcessPhysical,
            measurement_method: "test".to_string(),
            conditions: Some(EvidenceConditions {
                context_tokens: 16,
                prompt_tokens: 4,
                generated_tokens: 2,
                max_tokens: 2,
                temperature_bps: 0,
            }),
            baseline_evidence_id: Some("baseline".to_string()),
            baseline_model_bytes: Some(1_000),
            baseline_conditions: Some(EvidenceConditions {
                context_tokens: 16,
                prompt_tokens: 4,
                generated_tokens: 2,
                max_tokens: 2,
                temperature_bps: 0,
            }),
            baseline_model_match: Some(true),
            baseline_conditions_match: Some(true),
            limitations: Vec::new(),
        };
        assert!(evidence.validate().is_ok());
        let mut resident = evidence.clone();
        resident.model_bytes = 400;
        resident.out_of_core = false;
        resident.baseline_model_bytes = Some(400);
        assert!(resident.validate().is_ok());
        let mut inconsistent = evidence.clone();
        inconsistent.model_bytes = 400;
        assert!(inconsistent.validate().is_err());
        let mut contradictory = evidence.clone();
        contradictory.baseline_output_text = Some("different".to_string());
        assert!(contradictory.validate().is_err());
        let mut model_mismatch = evidence.clone();
        model_mismatch.baseline_model_bytes = Some(999);
        model_mismatch.baseline_model_match = Some(true);
        assert!(model_mismatch.validate().is_err());
        let mut condition_mismatch = evidence.clone();
        condition_mismatch.baseline_conditions = Some(EvidenceConditions {
            context_tokens: 32,
            prompt_tokens: 4,
            generated_tokens: 2,
            max_tokens: 2,
            temperature_bps: 0,
        });
        condition_mismatch.baseline_conditions_match = Some(true);
        assert!(condition_mismatch.validate().is_err());
        let mut unknown_class = evidence.clone();
        unknown_class.evidence_class = EvidenceClass::AnalyticalEstimate;
        assert!(unknown_class.validate().is_err());
        let mut missing_conditions = evidence.clone();
        missing_conditions.conditions = None;
        assert!(missing_conditions.validate().is_err());
    }

    fn temp_file(name: &str, bytes: usize) -> std::path::PathBuf {
        let path = std::env::temp_dir().join(format!(
            "ramforge-r9-overlap-{}-{}-{}",
            std::process::id(),
            name,
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let data: Vec<u8> = (0..bytes).map(|index| (index % 251) as u8).collect();
        std::fs::write(&path, data).unwrap();
        path
    }

    fn overlap_config(bytes: u64) -> OverlapConfig {
        OverlapConfig {
            offset_bytes: 0,
            bytes,
            chunk_bytes: 64 * 1024,
            queue_depth: 4,
            consumer_passes: 1,
        }
    }

    #[test]
    fn serial_and_pipelined_overlap_read_the_same_bytes() {
        let path = temp_file("both", 256 * 1024 + 17);
        let config = overlap_config(256 * 1024 + 17);
        let serial = run_overlap_pipeline(&path, OverlapMode::Serial, config).unwrap();
        let pipelined = run_overlap_pipeline(&path, OverlapMode::Pipelined, config).unwrap();
        assert_eq!(serial.logical_bytes, pipelined.logical_bytes);
        assert_eq!(serial.logical_bytes, config.bytes);
        assert_eq!(serial.chunks_completed, pipelined.chunks_completed);
        assert_eq!(serial.short_reads, 0);
        assert_eq!(pipelined.short_reads, 0);
        assert_eq!(serial.buffers_allocated, 1);
        assert!(pipelined.buffers_allocated <= u64::from(config.queue_depth) + 3);
        assert_eq!(
            pipelined.peak_inflight_bytes,
            config.chunk_bytes * (u64::from(config.queue_depth) + 1)
        );
        assert!(serial.overlap_bps() <= 10_000);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn pipelined_overlap_reuses_recycled_buffers() {
        let path = temp_file("reuse", 1024 * 1024);
        let config = overlap_config(1024 * 1024);
        let report = run_overlap_pipeline(&path, OverlapMode::Pipelined, config).unwrap();
        assert!(report.buffer_reuses > 0);
        assert!(report.buffers_allocated < report.chunks_completed);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn overlap_cancellation_stops_without_error() {
        let path = temp_file("cancel", 1024 * 1024);
        let token = Arc::new(AtomicBool::new(true));
        let report = run_overlap_pipeline_controlled(
            &path,
            OverlapMode::Pipelined,
            overlap_config(1024 * 1024),
            Some(token),
            None,
        )
        .unwrap();
        assert!(report.cancelled);
        assert!(report.logical_bytes < 1024 * 1024);
        assert!(report.validate().is_ok());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn overlap_mid_run_cancellation_does_not_deadlock() {
        let path = temp_file("cancel-mid", 8 * 1024 * 1024);
        let token = Arc::new(AtomicBool::new(false));
        let signal = Arc::clone(&token);
        let canceller = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(2));
            signal.store(true, Ordering::Relaxed);
        });
        let mut config = overlap_config(8 * 1024 * 1024);
        config.queue_depth = 1;
        config.consumer_passes = 8;
        let report = run_overlap_pipeline_controlled(
            &path,
            OverlapMode::Pipelined,
            config,
            Some(token),
            None,
        )
        .unwrap();
        canceller.join().unwrap();
        assert!(report.cancelled);
        assert!(report.validate().is_ok());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn overlap_injected_failure_is_reported() {
        let path = temp_file("fail", 512 * 1024);
        let error = run_overlap_pipeline_controlled(
            &path,
            OverlapMode::Pipelined,
            overlap_config(512 * 1024),
            None,
            Some(3),
        )
        .unwrap_err();
        assert!(error.contains("injected read failure"));
        let error = run_overlap_pipeline_controlled(
            &path,
            OverlapMode::Serial,
            overlap_config(512 * 1024),
            None,
            Some(2),
        )
        .unwrap_err();
        assert!(error.contains("injected read failure"));
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn overlap_consumer_failure_terminates_both_modes() {
        let path = temp_file("consumer-fail", 512 * 1024);
        for mode in [OverlapMode::Serial, OverlapMode::Pipelined] {
            let error = run_overlap_pipeline_with_control(
                &path,
                mode,
                overlap_config(512 * 1024),
                None,
                None,
                Some(2),
            )
            .unwrap_err();
            assert!(
                error.contains("injected consumer failure"),
                "unexpected error for {mode:?}: {error}"
            );
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn overlap_report_rejects_unbounded_buffers() {
        let path = temp_file("bounds", 4096);
        let report =
            run_overlap_pipeline(&path, OverlapMode::Pipelined, overlap_config(4096)).unwrap();
        let mut invalid = report.clone();
        invalid.buffers_allocated = u64::from(invalid.queue_depth) + 3;
        assert!(invalid.validate().is_err());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn streaming_plan_rejects_inconsistent_components() {
        let plan = plan_legacy_layer_streaming(
            1_000,
            100,
            900,
            vec![layer(0, 300)],
            50,
            50,
            1_000,
            0,
            64,
            2,
        )
        .unwrap();
        assert!(plan.validate().is_ok());
        let mut invalid = plan.clone();
        invalid.persistent_bytes = 700;
        assert!(invalid.validate().is_err());
        let mut invalid = plan.clone();
        invalid.estimated_host_peak_bytes += 1;
        assert!(invalid.validate().is_err());
        let mut invalid = plan;
        invalid.host_budget_bytes = 0;
        assert!(invalid.validate().is_err());
    }

    #[test]
    fn movement_matrix_scope_prevents_cross_backend_misreading() {
        let matrix = movement_matrix();
        let layers = matrix.iter().find(|row| row.resource == "layers").unwrap();
        assert_eq!(layers.scope, "legacy-cpu-layer-streaming");
        assert_eq!(layers.during_execution, MovementSupport::SupportedValidated);
        let staging = matrix
            .iter()
            .find(|row| row.resource == "staging-buffers")
            .unwrap();
        assert_eq!(
            staging.during_execution,
            MovementSupport::SupportedUnvalidated
        );
        assert_eq!(staging.evidence_class, EvidenceClass::DirectObserved);
    }

    #[test]
    fn overlap_rejects_invalid_configuration() {
        let path = temp_file("config", 4096);
        let mut config = overlap_config(4096);
        config.queue_depth = 0;
        assert!(run_overlap_pipeline(&path, OverlapMode::Serial, config).is_err());
        config.queue_depth = 4;
        config.consumer_passes = 0;
        assert!(run_overlap_pipeline(&path, OverlapMode::Serial, config).is_err());
        std::fs::remove_file(path).unwrap();
    }
}
