//! Model-agnostic profiling, performance identity, and simple adaptive advice.
//!
//! Profiles separate model facts, hardware facts, workload configuration, and
//! measured results. A measurement is reusable only when the model fingerprint,
//! hardware fingerprint, and workload configuration match exactly. Estimates are
//! never presented as measurements.

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

use ramforge_core::GgufModel;

use crate::adaptive::environment::ExecutionEnvironment;
use crate::benchmark_runner::BenchmarkReport;
use crate::capacity::expert_accounting;
use crate::machine_profile::MachineProfile;
use crate::model_architecture::{inspect_architecture, ArchitectureKind};
use crate::model_requirements::{model_file_fingerprint, quantization_label};
use crate::runtime_plan::RuntimePlan;
use crate::support::model_execution_support;

/// Current schema. Record schemas 1 and 2 parse, but only records with the
/// current schema are reusable through exact identity matching.
pub const PROFILING_SCHEMA_VERSION: u32 = 4;
const LEGACY_PROFILING_SCHEMA_VERSIONS: [u32; 3] = [1, 2, 3];
/// Hard bound on a performance store read into memory. A profile store is
/// small metadata; a multi-megabyte file is either corrupt or misuse.
pub const MAX_PROFILE_STORE_BYTES: u64 = 64 * 1024 * 1024;
pub const MAX_PROFILE_RECORDS: usize = 20_000;
pub const MAX_STORED_MODELS: usize = 512;
pub const MAX_CALIBRATION_RUNS: usize = 10_000;
pub const CALIBRATION_RUN_SCHEMA_VERSION: u32 = 1;

/// A bounded record of a calibration attempt, including skips and failures.
/// A skipped or failed attempt is not a measurement and must not be confused
/// with a performance record.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CalibrationRunRecord {
    pub schema_version: u32,
    pub model_fingerprint: Option<String>,
    pub hardware_fingerprint: String,
    /// Stable key of the target execution configuration.
    pub runtime_key: String,
    pub adapter_id: String,
    pub level: String,
    pub status: String,
    pub reason: String,
    pub captured_at_unix_ms: Option<u64>,
    pub measurement_key: Option<String>,
    pub notes: Vec<String>,
}

impl CalibrationRunRecord {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != CALIBRATION_RUN_SCHEMA_VERSION {
            return Err(format!(
                "unsupported calibration run schema {}",
                self.schema_version
            ));
        }
        if self.hardware_fingerprint.is_empty() {
            return Err("calibration run has no hardware fingerprint".to_string());
        }
        if self.adapter_id.is_empty() || self.level.is_empty() || self.status.is_empty() {
            return Err("calibration run identity fields are empty".to_string());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuantizationBucket {
    pub name: String,
    pub tensors: u64,
    pub bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelProfile {
    pub schema_version: u32,
    pub fingerprint: Option<String>,
    pub path: Option<String>,
    pub architecture: Option<String>,
    pub kind: ArchitectureKind,
    pub parameters: Option<u64>,
    pub file_bytes: u64,
    pub tensor_payload_bytes: Option<u64>,
    pub tensor_count: usize,
    pub layer_count: Option<u64>,
    pub embedding_length: Option<u64>,
    pub head_count: Option<u64>,
    pub head_count_kv: Option<u64>,
    #[serde(default)]
    pub head_count_kv_per_layer: Option<Vec<u64>>,
    #[serde(default)]
    pub head_count_per_layer: Option<Vec<u64>>,
    #[serde(default)]
    pub key_length: Option<u64>,
    #[serde(default)]
    pub value_length: Option<u64>,
    #[serde(default)]
    pub sliding_window: Option<u64>,
    #[serde(default)]
    pub non_kv_state: Vec<crate::model_architecture::NonKvStateMetadata>,
    pub context_max: Option<u64>,
    pub vocab_size: Option<u64>,
    pub tokenizer_model: Option<String>,
    pub expert_count: Option<u64>,
    pub expert_used_count: Option<u64>,
    pub quantization: Option<String>,
    pub quantization_mix: Vec<QuantizationBucket>,
    pub legacy_execution_supported: bool,
    pub forgecore_execution_supported: bool,
    pub unsupported_tensor_formats: Vec<String>,
    pub routed_expert_bytes: Option<u64>,
    pub estimated_active_weight_bytes: Option<u64>,
    pub notes: Vec<String>,
}

impl ModelProfile {
    /// Reconstruct the shared KV architecture view from this profile.
    pub fn kv_architecture(&self) -> Result<crate::kv_intel::KvArchitecture, String> {
        let metadata = crate::model_architecture::ModelArchitecture {
            kind: self.kind,
            architecture: self.architecture.clone(),
            layer_count: self.layer_count,
            nextn_predict_layers: None,
            head_count: self.head_count,
            head_count_kv: self.head_count_kv,
            head_count_kv_per_layer: self.head_count_kv_per_layer.clone(),
            head_count_per_layer: self.head_count_per_layer.clone(),
            key_length: self.key_length,
            value_length: self.value_length,
            sliding_window: self.sliding_window,
            non_kv_state: self.non_kv_state.clone(),
            embedding_length: self.embedding_length,
            context_max: self.context_max,
            expert_count: self.expert_count,
            expert_used_count: self.expert_used_count,
            routed_expert_fraction_bps: None,
            provenance: "ModelProfile".to_string(),
            notes: Vec::new(),
            limitations: Vec::new(),
        };
        crate::kv_intel::KvArchitecture::from_architecture(&metadata, self.fingerprint.clone())
    }
}

pub fn model_profile(model: &GgufModel) -> ModelProfile {
    let info = model.info();
    let architecture = inspect_architecture(model);
    let support = model_execution_support(model);
    let parameters = model
        .tensors
        .iter()
        .try_fold(0u64, |total, tensor| total.checked_add(tensor.num_elements));
    let mut mix: BTreeMap<String, (u64, u64)> = BTreeMap::new();
    for tensor in &model.tensors {
        let entry = mix.entry(tensor.ggml_type.name()).or_default();
        entry.0 += 1;
        entry.1 = entry.1.saturating_add(tensor.byte_length.unwrap_or(0));
    }
    let quantization_mix = mix
        .into_iter()
        .map(|(name, (tensors, bytes))| QuantizationBucket {
            name,
            tensors,
            bytes,
        })
        .collect();
    let experts = expert_accounting(model);
    let storage = model.tensor_storage_summary();
    let mut notes = architecture.notes.clone();
    notes.extend(
        architecture
            .limitations
            .iter()
            .map(|limitation| format!("metadata limitation: {limitation}")),
    );
    notes.extend(
        storage
            .limitations()
            .iter()
            .map(|limitation| format!("tensor storage: {limitation}")),
    );
    if info.embedding_length.is_none() || info.head_count.is_none() {
        notes.push("attention shape metadata is incomplete".to_string());
    }
    if info.vocab_size.is_none() {
        notes.push("vocabulary size is unavailable from GGUF metadata".to_string());
    }
    if info.head_count_kv.is_none() && architecture.head_count_kv_per_layer.is_some() {
        notes.push(
            "per-layer attention.head_count_kv metadata is present; scalar profile head_count_kv is unavailable; use structured architecture metadata"
                .to_string(),
        );
    }
    if experts.routed_expert_bytes > 0 {
        notes.push(
            "routed expert bytes are metadata arithmetic; active-expert residency is not guaranteed"
                .to_string(),
        );
    }
    ModelProfile {
        schema_version: PROFILING_SCHEMA_VERSION,
        fingerprint: model_file_fingerprint(model),
        path: Some(model.path.display().to_string()),
        architecture: info.architecture,
        kind: architecture.kind,
        parameters,
        file_bytes: model.file_size,
        tensor_payload_bytes: model.total_tensor_bytes(),
        tensor_count: model.tensors.len(),
        layer_count: info.block_count,
        embedding_length: info.embedding_length,
        head_count: info.head_count,
        head_count_kv: info.head_count_kv,
        head_count_kv_per_layer: architecture.head_count_kv_per_layer.clone(),
        head_count_per_layer: architecture.head_count_per_layer.clone(),
        key_length: architecture.key_length,
        value_length: architecture.value_length,
        sliding_window: architecture.sliding_window,
        non_kv_state: architecture.non_kv_state.clone(),
        context_max: info.context_length,
        vocab_size: info.vocab_size.map(|value| value as u64),
        tokenizer_model: info.tokenizer_model,
        expert_count: info.expert_count,
        expert_used_count: info.expert_used_count,
        quantization: info.file_type.map(quantization_label),
        quantization_mix,
        legacy_execution_supported: support.is_legacy_supported(),
        forgecore_execution_supported: support.is_forgecore_supported(),
        unsupported_tensor_formats: support.unsupported_tensor_formats,
        routed_expert_bytes: (experts.routed_expert_bytes > 0)
            .then_some(experts.routed_expert_bytes),
        estimated_active_weight_bytes: experts.estimated_active_weight_bytes,
        notes,
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuProfile {
    pub id: String,
    pub backend: String,
    pub name: String,
    pub total_bytes: Option<u64>,
    pub free_bytes: Option<u64>,
    pub selectable: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HardwareProfile {
    pub schema_version: u32,
    pub fingerprint: String,
    pub cpu_model: Option<String>,
    pub physical_cores: Option<u32>,
    pub logical_cpus: Option<u32>,
    pub total_ram_bytes: Option<u64>,
    pub available_ram_bytes: Option<u64>,
    pub os: String,
    pub kernel: Option<String>,
    pub gpus: Vec<GpuProfile>,
    pub backends: Vec<String>,
    pub storage_kind: Option<String>,
    pub storage_read_bytes_per_second: Option<u64>,
    /// Observed cgroup memory limit, when available. Not enforcement.
    pub cgroup_limit_bytes: Option<u64>,
    /// Software identity that participates in the hardware fingerprint.
    pub execution_environment: ExecutionEnvironment,
    pub notes: Vec<String>,
}

pub fn hardware_profile(machine: &MachineProfile) -> HardwareProfile {
    let mut gpus: Vec<GpuProfile> = machine
        .devices
        .iter()
        .filter(|device| device.kind != "cpu")
        .map(|device| GpuProfile {
            id: device.id.clone(),
            backend: device.backend_id.clone(),
            name: device.name.clone(),
            total_bytes: device.memory_total_bytes.as_ref().copied(),
            free_bytes: device.memory_free_bytes.as_ref().copied(),
            selectable: device.selectable,
        })
        .collect();
    // Physical GPUs that the current backend build does not register are still
    // hardware facts. They are appended with an explicit `unavailable` backend
    // and `selectable = false`; planning must not treat them as executable.
    for physical in &machine.gpus {
        let name = physical.name.as_ref().cloned().unwrap_or_default();
        let already_present = gpus.iter().any(|gpu| {
            gpu.name.eq_ignore_ascii_case(&name)
                || (!name.is_empty() && gpu.name.contains(&name))
                || (physical.id.starts_with("drm:card")
                    && gpu.backend.eq_ignore_ascii_case("vulkan"))
        });
        if already_present {
            continue;
        }
        gpus.push(GpuProfile {
            id: physical.id.clone(),
            backend: "unavailable".to_string(),
            name: if name.is_empty() {
                physical.id.clone()
            } else {
                name
            },
            total_bytes: physical.memory_total_bytes.as_ref().copied(),
            free_bytes: physical.memory_free_bytes.as_ref().copied(),
            selectable: false,
        });
    }
    let mut backends: Vec<String> = machine
        .backend_inventory
        .registered
        .iter()
        .map(|backend| backend.name.clone())
        .collect();
    backends.extend(machine.backends.iter().map(|backend| backend.id.clone()));
    backends.sort();
    backends.dedup();
    let storage = machine.storage.first();
    let storage_kind = storage
        .and_then(|storage| storage.storage_kind.as_ref())
        .map(|kind| format!("{kind:?}").to_ascii_lowercase());
    let storage_bps = storage
        .and_then(|storage| storage.benchmark.as_ref())
        .map(|benchmark| benchmark.median_bytes_per_second);
    let cpu_model = machine.cpu.model.as_ref().cloned();
    let physical_cores = machine.cpu.hardware_physical_cores.as_ref().copied();
    let logical_cpus = machine.cpu.hardware_logical_cpus.as_ref().copied();
    let total_ram = machine.memory.physical_total_bytes.as_ref().copied();
    let cgroup_limit_bytes = machine.memory.cgroup.limit_bytes.as_ref().copied();
    let execution_environment = ExecutionEnvironment::collect(machine);
    let mut identity = String::new();
    for part in [
        cpu_model.clone().unwrap_or_default(),
        physical_cores.map(|v| v.to_string()).unwrap_or_default(),
        logical_cpus.map(|v| v.to_string()).unwrap_or_default(),
        total_ram.map(|v| v.to_string()).unwrap_or_default(),
        machine.os.clone(),
        machine.kernel.clone().unwrap_or_default(),
        machine
            .devices
            .iter()
            .map(|device| format!("{}:{}", device.backend_id, device.name))
            .collect::<Vec<_>>()
            .join(","),
        machine
            .gpus
            .iter()
            .map(|gpu| {
                format!(
                    "{}:{}:{}",
                    gpu.id,
                    gpu.name.as_ref().map(String::as_str).unwrap_or(""),
                    gpu.memory_total_bytes
                        .as_ref()
                        .map(u64::to_string)
                        .unwrap_or_default()
                )
            })
            .collect::<Vec<_>>()
            .join(","),
        backends.join(","),
        execution_environment.fingerprint.clone(),
    ] {
        identity.push_str(&part);
        identity.push('\u{1f}');
    }
    let mut notes = machine.limitations.clone();
    if machine
        .storage_devices
        .iter()
        .any(crate::machine_profile::StorageDeviceProfile::is_rotational)
    {
        notes.push(
            "Rotational storage is present; tier-aware residency must treat it as a slow backing store, not as RAM."
                .to_string(),
        );
    }
    if machine.gpus.iter().any(|gpu| gpu.is_integrated()) {
        notes.push(
            "An integrated GPU is present. Shared-memory GPUs need explicit backend support and are not assumed usable."
                .to_string(),
        );
    }
    HardwareProfile {
        schema_version: PROFILING_SCHEMA_VERSION,
        fingerprint: fnv_hex(identity.as_bytes()),
        cpu_model,
        physical_cores,
        logical_cpus,
        total_ram_bytes: total_ram,
        available_ram_bytes: machine.memory.os_available_bytes.as_ref().copied(),
        os: machine.os.clone(),
        kernel: machine.kernel.clone(),
        gpus,
        backends,
        storage_kind,
        storage_read_bytes_per_second: storage_bps,
        cgroup_limit_bytes,
        execution_environment,
        notes,
    }
}

impl HardwareProfile {
    pub fn gpu_available(&self) -> bool {
        self.gpus.iter().any(|gpu| gpu.selectable)
    }

    pub fn max_free_vram_bytes(&self) -> Option<u64> {
        self.gpus
            .iter()
            .filter(|gpu| gpu.selectable)
            .filter_map(|gpu| gpu.free_bytes)
            .max()
    }

    /// Best free VRAM among *registered and executable* devices, together with
    /// that device. Returns `None` when no GPU can execute.
    pub fn best_executable_gpu(&self) -> Option<&GpuProfile> {
        self.gpus
            .iter()
            .filter(|gpu| gpu.selectable)
            .max_by_key(|gpu| gpu.free_bytes.unwrap_or(0))
    }

    /// Physical GPUs are reported even when no backend registers them. This is
    /// detection evidence, never an execution claim.
    pub fn detected_gpu_count(&self) -> usize {
        self.gpus.len()
    }

    /// Number of GPUs the current process can actually execute on.
    pub fn executable_gpu_count(&self) -> usize {
        self.gpus.iter().filter(|gpu| gpu.selectable).count()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkloadProfile {
    pub context_tokens: u32,
    pub batch_tokens: u32,
    pub ubatch_tokens: u32,
    pub sequence_max: u32,
    pub threads: u32,
    pub gpu_layers: u32,
    pub kv_type_k: String,
    pub kv_type_v: String,
    pub load_mode: String,
    /// True when the runtime is asked to keep quantized weights in the
    /// file-backed mapping instead of repacking them.
    #[serde(default)]
    pub no_repack: bool,
    pub backend: String,
    pub device_id: String,
    pub residency: String,
    pub draft_model_fingerprint: Option<String>,
    pub draft_tokens: Option<u32>,
    pub max_tokens: Option<u32>,
    pub ram_budget_bytes: Option<u64>,
}

pub fn workload_from_plan(
    plan: &RuntimePlan,
    residency: impl Into<String>,
    draft_tokens: Option<u32>,
    max_tokens: Option<u32>,
    ram_budget_bytes: Option<u64>,
) -> WorkloadProfile {
    WorkloadProfile {
        context_tokens: plan.effective.context_tokens,
        batch_tokens: plan.effective.batch_tokens,
        ubatch_tokens: plan.effective.ubatch_tokens,
        sequence_max: plan.effective.sequence_max,
        threads: plan.effective.threads,
        gpu_layers: plan.effective.gpu_layers,
        kv_type_k: plan.effective.kv_type_k.clone(),
        kv_type_v: plan.effective.kv_type_v.clone(),
        load_mode: plan.effective.load_mode.clone(),
        no_repack: !plan.effective.weight_repacking,
        backend: plan.effective.backend.clone(),
        device_id: plan.effective.device_id.clone(),
        residency: residency.into(),
        draft_model_fingerprint: None,
        draft_tokens,
        max_tokens,
        ram_budget_bytes,
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PerformanceIdentity {
    pub model_fingerprint: Option<String>,
    pub architecture: Option<String>,
    pub quantization: Option<String>,
    pub hardware_fingerprint: String,
    pub backend: String,
    pub device_id: String,
    pub workload: WorkloadProfile,
    /// Context/precision-relevant settings that are not part of
    /// [`WorkloadProfile`]. Empty for legacy constructors; a benchmark path
    /// fills it from the resolved runtime plan so flash-attention, KQV
    /// offload, and op-offload changes cannot reuse stale evidence.
    #[serde(default)]
    pub context_key: String,
    /// Ordered multi-device IDs. Empty means single-device execution.
    #[serde(default)]
    pub multi_device_ids: Vec<String>,
    pub runtime_schema: u32,
}

impl PerformanceIdentity {
    pub fn is_reusable(&self) -> bool {
        self.model_fingerprint.is_some()
            && !self.hardware_fingerprint.is_empty()
            && self.runtime_schema == PROFILING_SCHEMA_VERSION
    }

    pub fn key(&self) -> String {
        let mut text = format!(
            "{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}",
            self.model_fingerprint.as_deref().unwrap_or(""),
            self.architecture.as_deref().unwrap_or(""),
            self.quantization.as_deref().unwrap_or(""),
            self.hardware_fingerprint,
            self.backend,
            self.device_id,
            self.workload.context_tokens,
            self.workload.batch_tokens,
            self.workload.ubatch_tokens,
            self.workload.sequence_max,
            self.workload.threads,
            self.workload.gpu_layers,
            self.workload.kv_type_k,
            self.workload.kv_type_v,
            self.workload.load_mode,
            self.workload.no_repack,
            self.workload.residency,
            self.workload.draft_tokens.unwrap_or(0),
            self.workload
                .draft_model_fingerprint
                .as_deref()
                .unwrap_or(""),
        );
        text.push_str(&format!(
            "|{}|{}|{}|{}|{}",
            self.context_key,
            self.multi_device_ids.join(","),
            self.runtime_schema,
            self.workload.max_tokens.unwrap_or(0),
            self.workload.ram_budget_bytes.unwrap_or(0)
        ));
        fnv_hex(text.as_bytes())
    }
}

pub fn performance_identity(
    model: &ModelProfile,
    hardware: &HardwareProfile,
    workload: &WorkloadProfile,
) -> PerformanceIdentity {
    PerformanceIdentity {
        model_fingerprint: model.fingerprint.clone(),
        architecture: model.architecture.clone(),
        quantization: model.quantization.clone(),
        hardware_fingerprint: hardware.fingerprint.clone(),
        backend: workload.backend.clone(),
        device_id: workload.device_id.clone(),
        workload: workload.clone(),
        context_key: String::new(),
        multi_device_ids: Vec::new(),
        runtime_schema: PROFILING_SCHEMA_VERSION,
    }
}

/// Build an identity whose context key comes from an explicit resolved plan.
///
/// The plan is the single place where requested context, batch, KV dtype,
/// flash attention, KQV offload, and op offload are resolved together. Using
/// it here prevents a benchmark from being reused for a materially different
/// execution configuration.
pub fn performance_identity_with_plan(
    model: &ModelProfile,
    hardware: &HardwareProfile,
    workload: &WorkloadProfile,
    plan: &crate::runtime_plan::RuntimePlan,
) -> PerformanceIdentity {
    let mut identity = performance_identity(model, hardware, workload);
    identity.context_key = format!(
        "flash={}|kqv={}|op={}|ctx={}|batch={}|ubatch={}|seq={}",
        plan.effective.flash_attn,
        plan.effective.offload_kqv,
        plan.effective.op_offload,
        plan.effective.context_tokens,
        plan.effective.batch_tokens,
        plan.effective.ubatch_tokens,
        plan.effective.sequence_max,
    );
    identity
}

/// As [`performance_identity_with_plan`], but records explicit multi-device
/// execution so a single-device measurement cannot satisfy a multi-device plan.
pub fn performance_identity_with_devices(
    model: &ModelProfile,
    hardware: &HardwareProfile,
    workload: &WorkloadProfile,
    plan: &crate::runtime_plan::RuntimePlan,
    multi_device_ids: &[String],
) -> PerformanceIdentity {
    let mut identity = performance_identity_with_plan(model, hardware, workload, plan);
    identity.multi_device_ids = multi_device_ids.to_vec();
    identity
}

/// How a performance record was obtained. Predictions are never Measurements.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum MeasurementProvenance {
    #[default]
    Measured,
    Imported,
    Estimated,
    Simulated,
}

/// Dynamic operating conditions captured with a measurement. Stable hardware
/// identity lives in [`HardwareProfile`]; these values must not participate in
/// exact-identity matching.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct MeasurementConditions {
    #[serde(default)]
    pub warmup_runs: u32,
    #[serde(default)]
    pub measured_runs: u32,
    #[serde(default)]
    pub prompt_tokens: u64,
    #[serde(default)]
    pub generated_tokens: u64,
    #[serde(default)]
    pub peak_ram_bytes: Option<u64>,
    #[serde(default)]
    pub peak_vram_bytes: Option<u64>,
    #[serde(default)]
    pub cpu_busy_bps: Option<u32>,
    #[serde(default)]
    pub gpu_utilization_bps: Option<u32>,
    #[serde(default)]
    pub storage_read_bytes: Option<u64>,
    #[serde(default)]
    pub storage_read_bytes_per_second: Option<u64>,
    #[serde(default)]
    pub temperature_celsius: Option<i32>,
    #[serde(default)]
    pub power_milliwatts: Option<u64>,
    #[serde(default)]
    pub memory_pressure_full_bps: Option<u32>,
    #[serde(default)]
    pub interrupted: bool,
    /// How the observation was produced (for example `benchmark`).
    #[serde(default)]
    pub measurement_method: String,
    /// Aggregation used for the point stored in the record.
    #[serde(default)]
    pub aggregation: String,
    /// Raw per-run observations. Bounded by the benchmark run limit.
    #[serde(default)]
    pub raw_generation_tokens_per_second: Vec<f64>,
    #[serde(default)]
    pub raw_decode_tokens_per_second: Vec<f64>,
    #[serde(default)]
    pub raw_time_to_first_token_ns: Vec<u64>,
}

/// Quality evidence attached to a performance record. The absence of this
/// field means "not evaluated", never "quality validated".
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QualityEvidence {
    pub status: String,
    pub prompts: u32,
    pub exact_matches: u32,
    pub detail: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PerformanceRecord {
    pub identity: PerformanceIdentity,
    pub captured_at_unix_ms: Option<u64>,
    pub generation_tokens_per_second: f64,
    pub decode_tokens_per_second: Option<f64>,
    pub prompt_tokens_per_second: Option<f64>,
    pub time_to_first_token_ns: Option<u64>,
    pub total_generation_ns: u64,
    pub emitted_tokens: u64,
    pub target_forwards: Option<u64>,
    pub accepted_tokens: Option<u64>,
    pub draft_tokens_generated: Option<u64>,
    pub acceptance_rate_bps: Option<u32>,
    pub storage_read_bytes: Option<u64>,
    pub pss_bytes: Option<u64>,
    /// Time spent in target verification forwards, when speculative.
    #[serde(default)]
    pub target_forward_ns: Option<u64>,
    /// Time spent generating draft candidates, when speculative.
    #[serde(default)]
    pub draft_forward_ns: Option<u64>,
    /// Whole-machine CPU busy percentage during the measured run.
    #[serde(default)]
    pub cpu_busy_bps: Option<u32>,
    /// Native staged-layer resident bytes after generation.
    #[serde(default)]
    pub staged_vram_bytes: Option<u64>,
    pub condition: String,
    pub limitations: Vec<String>,
    #[serde(default)]
    pub provenance: MeasurementProvenance,
    #[serde(default)]
    pub conditions: MeasurementConditions,
    /// `None` means quality was not evaluated for this record.
    #[serde(default)]
    pub quality: Option<QualityEvidence>,
}

impl PerformanceRecord {
    pub fn from_benchmark(identity: PerformanceIdentity, report: &BenchmarkReport) -> Self {
        let last = report.runs_detail.last();
        let speculative = last.and_then(|run| run.speculative.as_ref());
        let total_generation_ns = last.map(|run| run.generation_ns).unwrap_or(0);
        // Whole-machine telemetry is sampled even for a CPU-only run because
        // the GPU may be busy elsewhere. Device energy/VRAM fields are only
        // attributed to this measurement when the run actually offloaded.
        let uses_gpu = identity.workload.gpu_layers > 0
            || !identity.device_id.eq_ignore_ascii_case("cpu");
        let gpu_telemetry = if uses_gpu {
            last.and_then(|run| run.telemetry.as_ref())
        } else {
            None
        };
        Self {
            identity,
            captured_at_unix_ms: now_unix_ms(),
            generation_tokens_per_second: report.median_generation_tokens_per_second,
            decode_tokens_per_second: report.median_decode_tokens_per_second,
            prompt_tokens_per_second: report.median_prompt_tokens_per_second,
            time_to_first_token_ns: report.median_time_to_first_token_ns,
            total_generation_ns,
            emitted_tokens: last.map(|run| run.generated_tokens).unwrap_or(0),
            target_forwards: speculative.map(|stats| stats.target_forwards),
            accepted_tokens: speculative.map(|stats| stats.accepted_tokens),
            draft_tokens_generated: speculative.map(|stats| stats.draft_tokens_generated),
            acceptance_rate_bps: speculative.map(|stats| stats.acceptance_rate_bps),
            storage_read_bytes: last.and_then(|run| run.storage_read_bytes),
            pss_bytes: last.and_then(|run| run.pss_bytes),
            target_forward_ns: speculative.map(|stats| stats.target_forward_ns),
            draft_forward_ns: speculative.map(|stats| stats.draft_forward_ns),
            cpu_busy_bps: last.and_then(|run| run.cpu.as_ref().map(|cpu| cpu.busy_bps)),
            staged_vram_bytes: report
                .staging_lifecycle
                .as_ref()
                .map(|lifecycle| lifecycle.resident_bytes),
            condition: report.condition.clone(),
            limitations: report.limitations.clone(),
            provenance: MeasurementProvenance::Measured,
            conditions: MeasurementConditions {
                warmup_runs: report.warmup_runs,
                measured_runs: report.runs,
                prompt_tokens: last.map(|run| run.prompt_tokens).unwrap_or(0),
                generated_tokens: last.map(|run| run.generated_tokens).unwrap_or(0),
                peak_ram_bytes: last.and_then(|run| run.pss_bytes),
                peak_vram_bytes: gpu_telemetry
                    .and_then(|telemetry| telemetry.gpus.iter().filter_map(|gpu| gpu.memory_used_max_bytes).max()),
                cpu_busy_bps: last.and_then(|run| run.cpu.as_ref().map(|cpu| cpu.busy_bps)),
                gpu_utilization_bps: gpu_telemetry
                    .and_then(|telemetry| telemetry.gpus.iter().filter_map(|gpu| gpu.utilization_mean_bps).max()),
                storage_read_bytes: last.and_then(|run| run.storage_read_bytes),
                storage_read_bytes_per_second: last
                    .and_then(|run| run.telemetry.as_ref())
                    .and_then(|telemetry| {
                        telemetry
                            .storage
                            .iter()
                            .filter_map(|device| device.read_bytes_per_second_max)
                            .max()
                    }),
                temperature_celsius: gpu_telemetry
                    .and_then(|telemetry| {
                        telemetry
                            .gpus
                            .iter()
                            .filter_map(|gpu| gpu.temperature_max_celsius)
                            .max()
                    }),
                power_milliwatts: gpu_telemetry
                    .and_then(|telemetry| {
                        telemetry
                            .gpus
                            .iter()
                            .filter_map(|gpu| gpu.power_mean_milliwatts)
                            .max()
                    }),
                memory_pressure_full_bps: last
                    .and_then(|run| run.telemetry.as_ref())
                    .and_then(|telemetry| telemetry.memory_pressure_full_max_bps),
                interrupted: last.is_some_and(|run| run.stop_reason == "cancelled"),
                measurement_method: "benchmark".to_string(),
                aggregation: "median".to_string(),
                raw_generation_tokens_per_second: report
                    .runs_detail
                    .iter()
                    .map(|run| run.generation_tokens_per_second)
                    .collect(),
                raw_decode_tokens_per_second: report
                    .runs_detail
                    .iter()
                    .filter_map(|run| run.decode_tokens_per_second)
                    .collect(),
                raw_time_to_first_token_ns: report
                    .runs_detail
                    .iter()
                    .filter_map(|run| run.time_to_first_token_ns)
                    .collect(),
            },
            quality: None,
        }
    }

    /// Coarse measurement-quality score in basis points. This is not a
    /// statistical confidence interval; it penalises incomplete runs, high
    /// variability and memory pressure so such records do not dominate
    /// prediction.
    pub fn measurement_quality_bps(&self) -> u16 {
        let mut quality = 10_000u16;
        if self.conditions.interrupted {
            return 0;
        }
        quality = quality.saturating_sub(match self.conditions.measured_runs {
            0 => 5_000,
            1 => 3_000,
            2 => 1_500,
            _ => 0,
        });
        let mut raw = self.conditions.raw_generation_tokens_per_second.clone();
        raw.retain(|value| value.is_finite() && *value >= 0.0);
        if raw.len() >= 2 {
            raw.sort_by(|left, right| left.total_cmp(right));
            let median = raw[raw.len() / 2];
            if median > 0.0 {
                let spread = (raw[raw.len() - 1] - raw[0]) / median;
                let penalty = ((spread * 10_000.0) / 2.0).clamp(0.0, 3_000.0) as u16;
                quality = quality.saturating_sub(penalty);
            }
        }
        if self
            .conditions
            .memory_pressure_full_bps
            .is_some_and(|pressure| pressure > 500)
        {
            quality = quality.saturating_sub(1_500);
        }
        if self.conditions.measured_runs == 0
            && self.conditions.prompt_tokens == 0
            && self.conditions.generated_tokens == 0
        {
            quality = quality.saturating_sub(1_000);
        }
        quality
    }

    pub fn validate(&self) -> Result<(), String> {
        if !self.generation_tokens_per_second.is_finite() || self.generation_tokens_per_second < 0.0
        {
            return Err("generation throughput must be finite and non-negative".to_string());
        }
        if self.emitted_tokens == 0 {
            return Err("performance record has no emitted tokens".to_string());
        }
        if self.condition.is_empty() {
            return Err("performance record condition is empty".to_string());
        }
        if self.total_generation_ns == 0 {
            return Err("performance record has no generation duration".to_string());
        }
        if let Some(decode) = self.decode_tokens_per_second {
            if !decode.is_finite() || decode < 0.0 {
                return Err("decode throughput must be finite and non-negative".to_string());
            }
        }
        if let Some(ttft) = self.time_to_first_token_ns {
            if self.total_generation_ns > 0 && ttft > self.total_generation_ns.saturating_mul(2) {
                return Err("time to first token is inconsistent with total duration".to_string());
            }
        }
        if self.provenance == MeasurementProvenance::Measured {
            if self.conditions.interrupted {
                return Err("interrupted measurement must not be recorded as measured".to_string());
            }
            if self.generation_tokens_per_second <= 0.0 {
                return Err("measured throughput must be greater than zero".to_string());
            }
            // 100k tokens/s is far beyond any supported local inference path;
            // treating it as invalid catches unit errors and corrupt joins.
            if self.generation_tokens_per_second > 100_000.0 {
                return Err("measured throughput is implausibly large".to_string());
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PerformanceProfileStore {
    pub schema_version: u32,
    pub records: Vec<PerformanceRecord>,
    /// Hardware profiles referenced by stored records. Keeping the profile
    /// allows partial compatibility assessment when a machine is similar but
    /// not byte-identical (for example a driver or RAM upgrade). The identity
    /// fingerprint remains authoritative for exact matches.
    #[serde(default)]
    pub hardware_profiles: Vec<HardwareProfile>,
    /// Inspected model facts, retained so onboarding does not re-read the
    /// artifact on every launch. Model measurements remain in `records`.
    #[serde(default)]
    pub model_profiles: Vec<ModelProfile>,
    /// Calibration attempts, including explicit skips and failures.
    #[serde(default)]
    pub calibration_runs: Vec<CalibrationRunRecord>,
    /// Scenario definitions, suites and quality-test evidence. This is a
    /// distinct domain stored in the same versioned file.
    #[serde(default)]
    pub validation: crate::validation::ValidationRegistry,
    /// Memory snapshots, plans, calibration runs, MoE profiles and transfer
    /// measurements. Distinct from performance and quality evidence.
    #[serde(default)]
    pub memory: crate::memory_intel::MemoryRegistry,
    /// Compiled adaptive execution plans and application/session history.
    #[serde(default)]
    pub execution: crate::execution_intel::ExecutionRegistry,
    /// KV architecture, allocation and quality evidence.
    #[serde(default)]
    pub kv: crate::kv_intel::KvRegistry,
    /// R7-R9 scheduler, residency and I/O evidence.
    #[serde(default)]
    pub runtime: crate::runtime_intel::RuntimeRegistry,
    /// R10.5 predictive optimization experiments and the promoted continuous
    /// configuration. Additive; old stores deserialize to an empty registry.
    #[serde(default)]
    pub optimization: crate::runtime_intel::optimization::OptimizationRegistry,
}

impl Default for PerformanceProfileStore {
    fn default() -> Self {
        Self {
            schema_version: PROFILING_SCHEMA_VERSION,
            records: Vec::new(),
            hardware_profiles: Vec::new(),
            model_profiles: Vec::new(),
            calibration_runs: Vec::new(),
            validation: crate::validation::ValidationRegistry::default(),
            memory: crate::memory_intel::MemoryRegistry::default(),
            execution: crate::execution_intel::ExecutionRegistry::default(),
            kv: crate::kv_intel::KvRegistry::default(),
            runtime: crate::runtime_intel::RuntimeRegistry::default(),
            optimization: crate::runtime_intel::optimization::OptimizationRegistry::default(),
        }
    }
}

impl PerformanceProfileStore {
    pub fn load(path: &Path) -> Result<Self, String> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let metadata = std::fs::metadata(path).map_err(|error| error.to_string())?;
        if metadata.len() > MAX_PROFILE_STORE_BYTES {
            return Err(format!(
                "performance profile store is {} bytes; limit is {}",
                metadata.len(),
                MAX_PROFILE_STORE_BYTES
            ));
        }
        let text = std::fs::read_to_string(path).map_err(|error| error.to_string())?;
        let mut store: Self = serde_json::from_str(&text).map_err(|error| error.to_string())?;
        // Legacy stores are readable and migrate to the current schema on the
        // next save. Records themselves keep their own runtime schema, so a
        // legacy record never satisfies an exact current-identity lookup.
        if LEGACY_PROFILING_SCHEMA_VERSIONS.contains(&store.schema_version) {
            store.schema_version = PROFILING_SCHEMA_VERSION;
        }
        store.validate()?;
        Ok(store)
    }

    /// Load a store, quarantining a corrupt file instead of silently replacing
    /// it. Returns the empty store plus an explicit warning.
    pub fn load_recovering(path: &Path) -> (Self, Vec<String>) {
        match Self::load(path) {
            Ok(store) => (store, Vec::new()),
            Err(error) => {
                let mut warnings = Vec::new();
                if path.exists() {
                    let quarantine = path.with_extension(format!(
                        "corrupt-{}",
                        now_unix_ms().unwrap_or(0)
                    ));
                    match std::fs::rename(path, &quarantine) {
                        Ok(()) => warnings.push(format!(
                            "performance profile store was corrupt ({error}); moved to {}",
                            quarantine.display()
                        )),
                        Err(rename_error) => warnings.push(format!(
                            "performance profile store was corrupt ({error}); quarantine failed: {rename_error}"
                        )),
                    }
                }
                (Self::default(), warnings)
            }
        }
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        self.validate()?;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|error| error.to_string())?;
        }
        let mut snapshot = self.clone();
        snapshot.schema_version = PROFILING_SCHEMA_VERSION;
        let text = serde_json::to_string_pretty(&snapshot).map_err(|error| error.to_string())?;
        if text.len() as u64 > MAX_PROFILE_STORE_BYTES {
            return Err(format!(
                "performance profile store would be {} bytes; limit is {}",
                text.len(),
                MAX_PROFILE_STORE_BYTES
            ));
        }
        let temp = path.with_extension(format!("tmp-{}", std::process::id()));
        std::fs::write(&temp, text).map_err(|error| error.to_string())?;
        // Flush before replacing the destination so a crash cannot leave a
        // zero-length store in place.
        if let Ok(file) = std::fs::File::open(&temp) {
            let _ = file.sync_all();
        }
        std::fs::rename(&temp, path).map_err(|error| error.to_string())?;
        Ok(())
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != PROFILING_SCHEMA_VERSION
            && !LEGACY_PROFILING_SCHEMA_VERSIONS.contains(&self.schema_version)
        {
            return Err(format!(
                "unsupported performance profile schema {}",
                self.schema_version
            ));
        }
        if self.records.len() > MAX_PROFILE_RECORDS {
            return Err(format!(
                "performance profile store has {} records; limit is {}",
                self.records.len(),
                MAX_PROFILE_RECORDS
            ));
        }
        if self.model_profiles.len() > MAX_STORED_MODELS {
            return Err(format!(
                "performance profile store has {} model profiles; limit is {}",
                self.model_profiles.len(),
                MAX_STORED_MODELS
            ));
        }
        if self.calibration_runs.len() > MAX_CALIBRATION_RUNS {
            return Err(format!(
                "performance profile store has {} calibration runs; limit is {}",
                self.calibration_runs.len(),
                MAX_CALIBRATION_RUNS
            ));
        }
        for record in &self.records {
            record.validate()?;
        }
        for run in &self.calibration_runs {
            run.validate()?;
        }
        self.validation.validate()?;
        self.memory.validate()?;
        self.execution.validate()?;
        self.kv.validate()?;
        self.runtime.validate()?;
        self.optimization.validate()?;
        Ok(())
    }

    /// Remove stale or surplus records. The newest record per exact identity is
    /// always retained within the age window; older observations are dropped
    /// only when the store exceeds its cap.
    pub fn prune(&mut self, max_age_ms: u64, now_unix_ms: u64, max_records: usize) -> usize {
        let before = self.records.len();
        let mut retained: Vec<PerformanceRecord> = self
            .records
            .iter()
            .filter(|record| {
                record
                    .captured_at_unix_ms
                    .map(|captured| now_unix_ms.saturating_sub(captured) <= max_age_ms)
                    .unwrap_or(true)
            })
            .cloned()
            .collect();
        if retained.len() > max_records {
            retained.sort_by(|left, right| {
                right
                    .captured_at_unix_ms
                    .unwrap_or(0)
                    .cmp(&left.captured_at_unix_ms.unwrap_or(0))
            });
            retained.truncate(max_records);
        }
        self.records = retained;
        before.saturating_sub(self.records.len())
    }

    /// Insert or replace the exact identity. Never overwrite a different model,
    /// hardware, or workload configuration.
    pub fn insert(&mut self, record: PerformanceRecord) {
        if let Some(existing) = self
            .records
            .iter_mut()
            .find(|existing| existing.identity == record.identity)
        {
            *existing = record;
        } else {
            self.records.push(record);
        }
    }

    /// Register or refresh an inspected model profile.
    pub fn register_model(&mut self, model: &ModelProfile) {
        let Some(fingerprint) = model.fingerprint.as_deref() else {
            return;
        };
        if let Some(existing) = self
            .model_profiles
            .iter_mut()
            .find(|existing| existing.fingerprint.as_deref() == Some(fingerprint))
        {
            *existing = model.clone();
        } else {
            self.model_profiles.push(model.clone());
        }
        if self.model_profiles.len() > MAX_STORED_MODELS {
            self.model_profiles.remove(0);
        }
    }

    pub fn model_for(&self, fingerprint: &str) -> Option<&ModelProfile> {
        self.model_profiles
            .iter()
            .find(|model| model.fingerprint.as_deref() == Some(fingerprint))
    }

    pub fn record_calibration(&mut self, run: CalibrationRunRecord) {
        self.calibration_runs.push(run);
        if self.calibration_runs.len() > MAX_CALIBRATION_RUNS {
            let excess = self.calibration_runs.len() - MAX_CALIBRATION_RUNS;
            self.calibration_runs.drain(0..excess);
        }
    }

    pub fn calibrations_for(
        &self,
        model_fingerprint: Option<&str>,
        hardware_fingerprint: &str,
    ) -> Vec<&CalibrationRunRecord> {
        self.calibration_runs
            .iter()
            .filter(|run| {
                run.model_fingerprint.as_deref() == model_fingerprint
                    && run.hardware_fingerprint == hardware_fingerprint
            })
            .collect()
    }

    /// Register or refresh the hardware profile referenced by measurements.
    pub fn register_hardware(&mut self, hardware: &HardwareProfile) {
        if let Some(existing) = self
            .hardware_profiles
            .iter_mut()
            .find(|existing| existing.fingerprint == hardware.fingerprint)
        {
            *existing = hardware.clone();
        } else {
            self.hardware_profiles.push(hardware.clone());
        }
        if self.hardware_profiles.len() > 64 {
            self.hardware_profiles.remove(0);
        }
    }

    pub fn hardware_for(&self, fingerprint: &str) -> Option<&HardwareProfile> {
        self.hardware_profiles
            .iter()
            .find(|hardware| hardware.fingerprint == fingerprint)
    }

    pub fn exact(&self, identity: &PerformanceIdentity) -> Option<&PerformanceRecord> {
        self.records
            .iter()
            .find(|record| record.identity == *identity)
    }

    /// Best measured record for the same model and machine, ignoring workload
    /// differences. Used only for advisory recommendations.
    pub fn best_for_model_hardware(
        &self,
        model_fingerprint: Option<&str>,
        hardware_fingerprint: &str,
    ) -> Option<&PerformanceRecord> {
        let model_fingerprint = model_fingerprint?;
        self.records
            .iter()
            .filter(|record| {
                record.identity.model_fingerprint.as_deref() == Some(model_fingerprint)
                    && record.identity.hardware_fingerprint == hardware_fingerprint
            })
            .max_by(|left, right| {
                left.generation_tokens_per_second
                    .total_cmp(&right.generation_tokens_per_second)
            })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResidencyAdvice {
    pub stage_layers: bool,
    pub budget_bytes: Option<u64>,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlacementAdvice {
    pub mode: String,
    pub gpu_layers: u32,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpeculativeAdvice {
    pub draft_compatible: bool,
    pub recommended: bool,
    pub draft_tokens: u32,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MeasuredSummary {
    pub generation_tokens_per_second: f64,
    pub decode_tokens_per_second: Option<f64>,
    pub acceptance_rate_bps: Option<u32>,
    pub condition: String,
    pub key: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdaptiveRecommendation {
    pub model_fingerprint: Option<String>,
    pub hardware_fingerprint: String,
    pub kind: ArchitectureKind,
    pub residency: ResidencyAdvice,
    pub placement: PlacementAdvice,
    pub speculative: SpeculativeAdvice,
    pub measured_best: Option<MeasuredSummary>,
    pub evidence_quality: String,
    pub notes: Vec<String>,
}

/// Produce advisory recommendations from metadata and, optionally, a measured
/// record. Nothing here is applied automatically.
pub fn recommend(
    model: &ModelProfile,
    hardware: &HardwareProfile,
    workload: &WorkloadProfile,
    draft_compatible: Option<bool>,
    measured_best: Option<&PerformanceRecord>,
) -> AdaptiveRecommendation {
    let ram_budget = workload
        .ram_budget_bytes
        .or(hardware.total_ram_bytes)
        .unwrap_or(0);
    // File size alone is not runtime memory: backend/context buffers need
    // headroom too. KV cache is still not included here because the
    // recommendation API only receives model-level facts; the resource budget
    // adds KV and reports the remaining uncertainty.
    const PLANNING_OVERHEAD_BYTES: u64 = 512 * 1024 * 1024;
    let resident_requirement = model.file_bytes.saturating_add(PLANNING_OVERHEAD_BYTES);
    let model_fits_ram = ram_budget > 0 && resident_requirement <= ram_budget;
    let gpu = hardware.gpu_available();
    let free_vram = hardware.max_free_vram_bytes().unwrap_or(0);
    let safety = 256 * 1024 * 1024u64;

    let (placement, residency) = if gpu
        && model.file_bytes.saturating_add(512 * 1024 * 1024) <= free_vram
    {
        (
            PlacementAdvice {
                mode: "gpu".to_string(),
                gpu_layers: model.layer_count.unwrap_or(0).saturating_add(1) as u32,
                reason: "model plus a small reserve fits free VRAM; full offload is viable"
                    .to_string(),
            },
            ResidencyAdvice {
                stage_layers: false,
                budget_bytes: None,
                reason: "full GPU placement does not need host staging".to_string(),
            },
        )
    } else if gpu && !model_fits_ram && free_vram > safety {
        (
            PlacementAdvice {
                mode: "hybrid".to_string(),
                gpu_layers: 0,
                reason: "model exceeds RAM; keep CPU placement and use bounded staging".to_string(),
            },
            ResidencyAdvice {
                stage_layers: true,
                budget_bytes: Some(free_vram - safety),
                reason: "model exceeds the planning RAM budget; stage layers within free VRAM minus 256 MiB"
                    .to_string(),
            },
        )
    } else if model_fits_ram {
        (
            PlacementAdvice {
                mode: "cpu".to_string(),
                gpu_layers: 0,
                reason: "model plus a conservative runtime overhead fits the planning RAM budget"
                    .to_string(),
            },
            ResidencyAdvice {
                stage_layers: false,
                budget_bytes: None,
                reason: "no staging needed when the model fits RAM".to_string(),
            },
        )
    } else {
        (
            PlacementAdvice {
                mode: "cpu".to_string(),
                gpu_layers: 0,
                reason: "model exceeds RAM and no usable GPU staging path is available".to_string(),
            },
            ResidencyAdvice {
                stage_layers: false,
                budget_bytes: None,
                reason: "insufficient free VRAM for staged residency".to_string(),
            },
        )
    };

    let measured_k = measured_best
        .and_then(|record| record.identity.workload.draft_tokens)
        .or(workload.draft_tokens)
        .unwrap_or(8);
    let speculative = match draft_compatible {
        Some(true) => SpeculativeAdvice {
            draft_compatible: true,
            recommended: !model_fits_ram || measured_best.is_some(),
            draft_tokens: measured_k,
            reason: if !model_fits_ram {
                "compatible draft and an oversized target justify greedy speculative decoding"
                    .to_string()
            } else if measured_best.is_some() {
                "a measured record exists for this model/hardware; use its best workload as evidence".to_string()
            } else {
                "compatible draft exists, but the model already fits RAM; benchmark before enabling"
                    .to_string()
            },
        },
        _ => SpeculativeAdvice {
            draft_compatible: false,
            recommended: false,
            draft_tokens: 0,
            reason: "no compatible draft was supplied".to_string(),
        },
    };

    let measured_summary = measured_best.map(|record| MeasuredSummary {
        generation_tokens_per_second: record.generation_tokens_per_second,
        decode_tokens_per_second: record.decode_tokens_per_second,
        acceptance_rate_bps: record.acceptance_rate_bps,
        condition: record.condition.clone(),
        key: record.identity.key(),
    });

    AdaptiveRecommendation {
        model_fingerprint: model.fingerprint.clone(),
        hardware_fingerprint: hardware.fingerprint.clone(),
        kind: model.kind,
        residency,
        placement,
        speculative,
        measured_best: measured_summary,
        evidence_quality: if measured_best.is_some() {
            "measured".to_string()
        } else {
            "metadata-estimate".to_string()
        },
        notes: vec![
            "advisory only; RAMforge does not apply this recommendation automatically".to_string(),
            "planning RAM budgets are not enforced OS limits unless cgroup enforcement is enabled"
                .to_string(),
            if model.kind == ArchitectureKind::MixtureOfExperts {
                "MoE active-expert bytes are estimates; routing locality must be measured"
                    .to_string()
            } else {
                "dense models read their full weight working set per forward when they exceed RAM"
                    .to_string()
            },
        ],
    }
}

pub fn now_unix_ms() -> Option<u64> {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .ok()
        .map(|duration| duration.as_millis() as u64)
}

pub(crate) fn fnv_hex(bytes: &[u8]) -> String {
    let mut hash = 0xcbf29ce484222325u64;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    format!("{hash:016x}")
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use ramforge_core::{GgmlType, MetadataValue, TensorDescriptor};

    use super::*;

    fn model(
        metadata: BTreeMap<String, MetadataValue>,
        tensors: Vec<TensorDescriptor>,
    ) -> GgufModel {
        GgufModel {
            path: std::path::PathBuf::from("/tmp/generic-model.gguf"),
            file_size: tensors
                .iter()
                .map(|tensor| tensor.byte_length.unwrap_or(0))
                .sum(),
            version: 3,
            metadata,
            tensors,
            alignment: 32,
            data_start_offset: 0,
        }
    }

    fn tensor(name: &str, ggml_type: GgmlType, bytes: u64, elements: u64) -> TensorDescriptor {
        TensorDescriptor {
            name: name.to_string(),
            dimensions: vec![1],
            ggml_type,
            offset: 0,
            file_offset: 0,
            byte_length: Some(bytes),
            num_elements: elements,
        }
    }

    fn dense() -> GgufModel {
        let mut metadata = BTreeMap::new();
        metadata.insert(
            "general.architecture".to_string(),
            MetadataValue::String("llama".to_string()),
        );
        metadata.insert("general.file_type".to_string(), MetadataValue::UInt32(15));
        metadata.insert("llama.block_count".to_string(), MetadataValue::UInt64(2));
        model(
            metadata,
            vec![
                tensor("blk.0.attn_q.weight", GgmlType::Q4_K, 100, 50),
                tensor("blk.1.ffn_gate.weight", GgmlType::Q8_0, 50, 10),
            ],
        )
    }

    #[test]
    fn dense_profile_has_parameters_and_quant_mix() {
        let profile = model_profile(&dense());
        assert_eq!(profile.kind, ArchitectureKind::Dense);
        assert_eq!(profile.parameters, Some(60));
        assert_eq!(profile.quantization.as_deref(), Some("mostly-q4_k_m"));
        assert_eq!(profile.quantization_mix.len(), 2);
        assert!(profile.legacy_execution_supported);
    }

    #[test]
    fn moe_profile_reports_expert_structure() {
        let mut metadata = BTreeMap::new();
        metadata.insert(
            "general.architecture".to_string(),
            MetadataValue::String("deepseek2".to_string()),
        );
        metadata.insert(
            "deepseek2.expert_count".to_string(),
            MetadataValue::UInt64(8),
        );
        metadata.insert(
            "deepseek2.expert_used_count".to_string(),
            MetadataValue::UInt64(2),
        );
        let model = model(
            metadata,
            vec![
                tensor("blk.1.ffn_gate_exps.weight", GgmlType::Q4_K, 800, 100),
                tensor("blk.1.ffn_up_shexp.weight", GgmlType::Q4_K, 100, 10),
            ],
        );
        let profile = model_profile(&model);
        assert_eq!(profile.kind, ArchitectureKind::MixtureOfExperts);
        assert_eq!(profile.expert_count, Some(8));
        assert_eq!(profile.expert_used_count, Some(2));
        assert_eq!(profile.routed_expert_bytes, Some(800));
        assert!(profile
            .notes
            .iter()
            .any(|note| note.contains("active-expert")));
    }

    fn test_environment() -> ExecutionEnvironment {
        ExecutionEnvironment {
            schema_version: 1,
            os: "linux".to_string(),
            kernel: None,
            ramforge_version: "0.1.0".to_string(),
            native_contract_version: 1,
            native_revision: None,
            backend_build: "cpu".to_string(),
            gpu_driver_version: None,
            cpu_feature_fingerprint: None,
            fingerprint: "0000000000000000".to_string(),
        }
    }

    fn gpu_hardware() -> HardwareProfile {
        HardwareProfile {
            schema_version: 2,
            fingerprint: "hw-gpu".to_string(),
            cpu_model: Some("cpu".to_string()),
            physical_cores: Some(6),
            logical_cpus: Some(12),
            total_ram_bytes: Some(16 * 1024 * 1024 * 1024),
            available_ram_bytes: Some(8 * 1024 * 1024 * 1024),
            os: "linux".to_string(),
            kernel: None,
            gpus: vec![GpuProfile {
                id: "gpu0".to_string(),
                backend: "cuda".to_string(),
                name: "gpu".to_string(),
                total_bytes: Some(4 * 1024 * 1024 * 1024),
                free_bytes: Some(4 * 1024 * 1024 * 1024),
                selectable: true,
            }],
            backends: vec!["cuda".to_string(), "cpu".to_string()],
            storage_kind: Some("nvme".to_string()),
            storage_read_bytes_per_second: None,
            cgroup_limit_bytes: None,
            execution_environment: test_environment(),
            notes: Vec::new(),
        }
    }

    #[test]
    fn oversized_model_recommends_staging_and_requested_draft_length() {
        let mut model = model_profile(&dense());
        model.file_bytes = 20 * 1024 * 1024 * 1024;
        model.layer_count = Some(64);
        let hardware = gpu_hardware();
        let workload = WorkloadProfile {
            context_tokens: 128,
            batch_tokens: 64,
            ubatch_tokens: 64,
            sequence_max: 1,
            threads: 6,
            gpu_layers: 0,
            kv_type_k: "q8_0".to_string(),
            kv_type_v: "q8_0".to_string(),
            load_mode: "mmap".to_string(),
            no_repack: false,
            backend: "cpu".to_string(),
            device_id: "cpu".to_string(),
            residency: "auto".to_string(),
            draft_model_fingerprint: Some("draft".to_string()),
            draft_tokens: Some(12),
            max_tokens: Some(8),
            ram_budget_bytes: Some(10 * 1024 * 1024 * 1024),
        };
        let advice = recommend(&model, &hardware, &workload, Some(true), None);
        assert!(advice.residency.stage_layers);
        assert_eq!(advice.placement.mode, "hybrid");
        assert!(advice.speculative.recommended);
        assert_eq!(advice.speculative.draft_tokens, 12);
    }

    #[test]
    fn identity_requires_exact_model_and_hardware() {
        let mut profile = model_profile(&dense());
        profile.fingerprint = Some("model".to_string());
        let hardware = HardwareProfile {
            schema_version: 2,
            fingerprint: "hw".to_string(),
            cpu_model: Some("cpu".to_string()),
            physical_cores: Some(4),
            logical_cpus: Some(8),
            total_ram_bytes: Some(1024),
            available_ram_bytes: Some(1024),
            os: "linux".to_string(),
            kernel: None,
            gpus: Vec::new(),
            backends: vec!["cpu".to_string()],
            storage_kind: None,
            storage_read_bytes_per_second: None,
            cgroup_limit_bytes: None,
            execution_environment: test_environment(),
            notes: Vec::new(),
        };
        let workload = WorkloadProfile {
            context_tokens: 256,
            batch_tokens: 64,
            ubatch_tokens: 64,
            sequence_max: 1,
            threads: 4,
            gpu_layers: 0,
            kv_type_k: "f16".to_string(),
            kv_type_v: "f16".to_string(),
            load_mode: "mmap".to_string(),
            no_repack: false,
            backend: "cpu".to_string(),
            device_id: "cpu".to_string(),
            residency: "off".to_string(),
            draft_model_fingerprint: None,
            draft_tokens: None,
            max_tokens: Some(8),
            ram_budget_bytes: Some(1024),
        };
        let identity = performance_identity(&profile, &hardware, &workload);
        assert!(identity.is_reusable());
        let single_key = identity.key();
        let mut multi = identity.clone();
        multi.multi_device_ids = vec!["a".to_string(), "b".to_string()];
        assert_ne!(
            single_key,
            multi.key(),
            "multi-device execution must change identity"
        );
        let mut store = PerformanceProfileStore::default();
        store.insert(PerformanceRecord {
            identity: identity.clone(),
            captured_at_unix_ms: None,
            generation_tokens_per_second: 1.0,
            decode_tokens_per_second: None,
            prompt_tokens_per_second: None,
            time_to_first_token_ns: None,
            total_generation_ns: 1,
            emitted_tokens: 4,
            target_forwards: None,
            accepted_tokens: None,
            draft_tokens_generated: None,
            acceptance_rate_bps: None,
            storage_read_bytes: None,
            pss_bytes: None,
            target_forward_ns: None,
            draft_forward_ns: None,
            cpu_busy_bps: None,
            staged_vram_bytes: None,
            condition: "warm".to_string(),
            limitations: Vec::new(),
            provenance: MeasurementProvenance::Measured,
            conditions: MeasurementConditions::default(),
            quality: None,
        });
        assert!(store.exact(&identity).is_some());
        let mut other = identity.clone();
        other.model_fingerprint = Some("different".to_string());
        assert!(store.exact(&other).is_none());
    }

    #[test]
    fn recommendation_does_not_stage_when_model_fits() {
        let model = model_profile(&dense());
        let hardware = HardwareProfile {
            schema_version: 2,
            fingerprint: "hw".to_string(),
            cpu_model: Some("cpu".to_string()),
            physical_cores: Some(4),
            logical_cpus: Some(8),
            total_ram_bytes: Some(1_000_000),
            available_ram_bytes: Some(1_000_000),
            os: "linux".to_string(),
            kernel: None,
            gpus: Vec::new(),
            backends: vec!["cpu".to_string()],
            storage_kind: Some("nvme".to_string()),
            storage_read_bytes_per_second: None,
            cgroup_limit_bytes: None,
            execution_environment: test_environment(),
            notes: Vec::new(),
        };
        let workload = WorkloadProfile {
            context_tokens: 256,
            batch_tokens: 64,
            ubatch_tokens: 64,
            sequence_max: 1,
            threads: 4,
            gpu_layers: 0,
            kv_type_k: "f16".to_string(),
            kv_type_v: "f16".to_string(),
            load_mode: "mmap".to_string(),
            no_repack: false,
            backend: "cpu".to_string(),
            device_id: "cpu".to_string(),
            residency: "auto".to_string(),
            draft_model_fingerprint: None,
            draft_tokens: None,
            max_tokens: Some(8),
            ram_budget_bytes: Some(1_000_000),
        };
        let advice = recommend(&model, &hardware, &workload, None, None);
        assert!(!advice.residency.stage_layers);
        assert_eq!(advice.placement.mode, "cpu");
        assert_eq!(advice.evidence_quality, "metadata-estimate");
    }

    #[test]
    fn legacy_store_without_onboarding_fields_loads() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("legacy.json");
        std::fs::write(
            &path,
            r#"{"schema_version":4,"records":[],"hardware_profiles":[]}"#,
        )
        .unwrap();
        let store = PerformanceProfileStore::load(&path).unwrap();
        assert!(store.records.is_empty());
        assert!(store.model_profiles.is_empty());
        assert!(store.calibration_runs.is_empty());
    }

    #[test]
    fn profile_store_roundtrips_through_json() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("profiles.json");
        let mut store = PerformanceProfileStore::default();
        let record = PerformanceRecord {
            identity: PerformanceIdentity {
                model_fingerprint: Some("model".to_string()),
                architecture: Some("llama".to_string()),
                quantization: Some("mostly-q4_k_m".to_string()),
                hardware_fingerprint: "hw".to_string(),
                backend: "cpu".to_string(),
                device_id: "cpu".to_string(),
                context_key: String::new(),
                multi_device_ids: Vec::new(),
                workload: WorkloadProfile {
                    context_tokens: 128,
                    batch_tokens: 64,
                    ubatch_tokens: 64,
                    sequence_max: 1,
                    threads: 6,
                    gpu_layers: 0,
                    kv_type_k: "q8_0".to_string(),
                    kv_type_v: "q8_0".to_string(),
                    load_mode: "mmap".to_string(),
                    no_repack: false,
                    backend: "cpu".to_string(),
                    device_id: "cpu".to_string(),
                    residency: "auto".to_string(),
                    draft_model_fingerprint: None,
                    draft_tokens: None,
                    max_tokens: Some(8),
                    ram_budget_bytes: None,
                },
                runtime_schema: PROFILING_SCHEMA_VERSION,
            },
            captured_at_unix_ms: Some(1),
            generation_tokens_per_second: 0.5,
            decode_tokens_per_second: None,
            prompt_tokens_per_second: None,
            time_to_first_token_ns: None,
            total_generation_ns: 1,
            emitted_tokens: 8,
            target_forwards: None,
            accepted_tokens: None,
            draft_tokens_generated: None,
            acceptance_rate_bps: None,
            storage_read_bytes: None,
            pss_bytes: None,
            target_forward_ns: None,
            draft_forward_ns: None,
            cpu_busy_bps: None,
            staged_vram_bytes: None,
            condition: "warm".to_string(),
            limitations: vec!["short-run".to_string()],
            provenance: MeasurementProvenance::Measured,
            conditions: MeasurementConditions::default(),
            quality: None,
        };
        store.insert(record.clone());
        store.save(&path).unwrap();
        let loaded = PerformanceProfileStore::load(&path).unwrap();
        assert_eq!(loaded.records.len(), 1);
        assert_eq!(loaded.records[0], record);
        assert!(loaded.exact(&record.identity).is_some());
        assert!(!path.with_extension("tmp").exists());
    }
}
