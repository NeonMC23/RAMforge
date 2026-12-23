//! Generic GPU MoE placement, memory-feasibility admission and residency
//! accounting.
//!
//! RAMforge owns policy, admission, placement selection and supervision.
//! forgeCORE/native owns actual device memory, model loading and expert
//! transfers. All placement decisions are derived from GGUF tensor geometry,
//! quantization storage geometry, expert layout, actual observed device memory
//! and explicit policy budgets; no model name or target fingerprint is used.

use std::collections::BTreeMap;

use ramforge_core::model::GgufModel;
use serde::{Deserialize, Serialize};

use crate::model_requirements::{model_requirements, ModelRequirementConfig};
use crate::runtime_plan::{ExecutionMode, RuntimePlan};
use crate::support;

pub const GPU_EXECUTION_SCHEMA_VERSION: u32 = 1;
pub const GPU_EXECUTION_DEFAULT_SAFETY_HEADROOM_BYTES: u64 = 256 * 1024 * 1024;
pub const GPU_EXECUTION_DEFAULT_EXPERT_DEVICE_BUDGET_BYTES: u64 = 256 * 1024 * 1024;
pub const GPU_EXECUTION_DEFAULT_EXPERT_HOST_CACHE_BYTES: u64 = 512 * 1024 * 1024;
pub const GPU_EXECUTION_DEFAULT_EXPERT_HOST_STAGING_BYTES: u64 = 64 * 1024 * 1024;
pub const GPU_EXECUTION_DEFAULT_HOST_RUNTIME_ALLOWANCE_BYTES: u64 = 512 * 1024 * 1024;
pub const GPU_EXECUTION_DEFAULT_CONTEXT_COMPUTE_ALLOWANCE_BYTES: u64 = 64 * 1024 * 1024;
pub const GPU_EXECUTION_DEFAULT_MAX_PENDING_EXPERT_TRANSFERS: u32 = 4;
const GPU_LAYER_ALIGNMENT_BYTES: u64 = 128;
const GPU_LAYER_OVERHEAD_BYTES: u64 = 1024;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuExecutionPolicy {
    /// Device headroom kept free beyond the admitted projection.
    pub safety_headroom_bytes: u64,
    /// RAMforge device-budget allowance for callback-scoped routed experts.
    pub expert_device_budget_bytes: u64,
    /// Host-memory shared-budget capacity for reusable host expert segments.
    pub expert_host_cache_bytes: u64,
    /// Bounded pinned staging budget for provider-owned H2D transfer jobs.
    pub expert_host_staging_bytes: u64,
    /// Conservative allowance for process/runtime/CUDA/tokenizer host
    /// overhead beyond the model file mapping and explicit budgets.
    pub host_runtime_allowance_bytes: u64,
    /// Conservative GPU compute/graph workspace allowance per context.
    pub context_compute_allowance_bytes: u64,
    /// Maximum provider-owned H2D jobs outstanding for one demand window.
    pub max_pending_expert_transfers: u32,
    /// Require callback-scoped demand residency for models with routed experts.
    pub require_expert_residency: bool,
}

impl Default for GpuExecutionPolicy {
    fn default() -> Self {
        Self {
            safety_headroom_bytes: GPU_EXECUTION_DEFAULT_SAFETY_HEADROOM_BYTES,
            expert_device_budget_bytes: GPU_EXECUTION_DEFAULT_EXPERT_DEVICE_BUDGET_BYTES,
            expert_host_cache_bytes: GPU_EXECUTION_DEFAULT_EXPERT_HOST_CACHE_BYTES,
            expert_host_staging_bytes: GPU_EXECUTION_DEFAULT_EXPERT_HOST_STAGING_BYTES,
            host_runtime_allowance_bytes: GPU_EXECUTION_DEFAULT_HOST_RUNTIME_ALLOWANCE_BYTES,
            context_compute_allowance_bytes: GPU_EXECUTION_DEFAULT_CONTEXT_COMPUTE_ALLOWANCE_BYTES,
            max_pending_expert_transfers: GPU_EXECUTION_DEFAULT_MAX_PENDING_EXPERT_TRANSFERS,
            require_expert_residency: true,
        }
    }
}

impl GpuExecutionPolicy {
    pub fn validate(&self) -> Result<(), String> {
        if self.max_pending_expert_transfers == 0 || self.max_pending_expert_transfers > 64 {
            return Err(format!(
                "max_pending_expert_transfers must be in 1..=64; got {}",
                self.max_pending_expert_transfers
            ));
        }
        if self.require_expert_residency {
            if self.expert_device_budget_bytes == 0 {
                return Err(
                    "expert_device_budget_bytes must be non-zero when expert residency is required"
                        .to_string(),
                );
            }
            if self.expert_host_staging_bytes == 0 {
                return Err(
                    "expert_host_staging_bytes must be non-zero when expert residency is required"
                        .to_string(),
                );
            }
            if self.expert_host_cache_bytes == 0 {
                return Err(
                    "expert_host_cache_bytes must be non-zero when expert residency is required"
                        .to_string(),
                );
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuLayerGeometry {
    pub layer: u32,
    pub tensor_count: u32,
    pub tensor_bytes: u64,
    pub aligned_bytes: u64,
    pub routed_expert_tensor_count: u32,
    pub routed_expert_bytes: u64,
    /// Sum of per-expert slices across all routed tensors in this layer.
    pub per_expert_slice_bytes: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuModelGeometry {
    pub schema_version: u32,
    pub architecture: Option<String>,
    pub transformer_layers: u32,
    pub output_layer_bytes: u64,
    pub output_layer_aligned_bytes: u64,
    pub output_layer_tensor_count: u32,
    pub total_tensor_bytes: u64,
    pub total_aligned_bytes: u64,
    pub layers: Vec<GpuLayerGeometry>,
    pub expert_count: Option<u32>,
    pub expert_used_count: Option<u32>,
    pub routed_layer_count: u32,
    pub routed_tensor_count: u32,
    pub routed_tensor_bytes: u64,
    /// Largest per-expert slice size across routed tensors.
    pub max_tensor_expert_slice_bytes: u64,
    /// Largest sum of expert slices for one expert across all routed tensors in a layer.
    pub max_layer_per_expert_bytes: u64,
    pub quantization_bytes: BTreeMap<String, u64>,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuOffloadedLayerAccount {
    pub layer: u32,
    pub is_output_layer: bool,
    pub tensor_count: u32,
    pub tensor_bytes: u64,
    pub admitted_bytes: u64,
    pub routed_expert_tensor_count: u32,
    pub routed_expert_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuOffloadProjection {
    pub requested_gpu_layers: u32,
    pub total_model_layers: u32,
    pub offloaded_transformer_layers: Vec<u32>,
    pub output_layer_on_gpu: bool,
    pub offloaded_model_bytes: u64,
    pub offloaded_routed_expert_bytes: u64,
    pub offloaded_layers: Vec<GpuOffloadedLayerAccount>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuDeviceMemoryObservation {
    pub device_id: String,
    pub total_bytes: u64,
    pub free_bytes: u64,
    pub source: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuExecutionRejectionCode {
    InvalidPolicy,
    InvalidPlan,
    CpuPlan,
    UnsupportedArchitecture,
    InvalidModelGeometry,
    InvalidGpuLayerCount,
    NoGpuTransformerLayer,
    DeviceMemoryUnavailable,
    InsufficientDeviceMemory,
    HostMemoryUnavailable,
    InsufficientHostMemory,
    ExpertLayoutUnsupported,
    ExpertDeviceBudgetTooSmall,
    NativePlacementMismatch,
    NativeMemoryExceedsAdmission,
    DynamicExpertSetupFailed,
    PolicyConflict,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuExecutionRejection {
    pub code: GpuExecutionRejectionCode,
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuExecutionAdmissionDecision {
    pub schema_version: u32,
    pub architecture: Option<String>,
    pub device_id: String,
    pub requested_gpu_layers: u32,
    pub offloaded_transformer_layers: Vec<u32>,
    pub output_layer_on_gpu: bool,
    pub device_total_bytes: Option<u64>,
    pub device_free_bytes: Option<u64>,
    pub device_memory_source: Option<String>,
    pub projected_model_bytes: u64,
    pub projected_context_state_bytes: u64,
    pub projected_compute_bytes: u64,
    pub expert_device_budget_bytes: u64,
    pub safety_headroom_bytes: u64,
    pub projected_total_device_bytes: u64,
    pub device_remaining_after_admission_bytes: Option<u64>,
    pub host_available_bytes: Option<u64>,
    pub host_expert_cache_bytes: u64,
    pub host_expert_staging_bytes: u64,
    pub host_cache_workspace_bytes: u64,
    pub host_runtime_allowance_bytes: u64,
    pub host_required_bytes: u64,
    pub host_remaining_after_admission_bytes: Option<u64>,
    pub routed_layer_count: u32,
    pub expert_count: Option<u32>,
    pub expert_used_count: Option<u32>,
    pub max_layer_per_expert_bytes: u64,
    pub expert_layer_window_bytes: u64,
    pub max_pending_expert_transfers: u32,
    pub require_expert_residency: bool,
    pub offloaded_layers: Vec<GpuOffloadedLayerAccount>,
    pub outcome: String,
    pub rejection: Option<GpuExecutionRejection>,
    pub notes: Vec<String>,
}

impl GpuExecutionAdmissionDecision {
    pub fn is_admitted(&self) -> bool {
        self.outcome == "admitted"
    }

    pub fn with_rejection(&self, code: GpuExecutionRejectionCode, detail: String) -> Self {
        let mut clone = self.clone();
        clone.outcome = "rejected".to_string();
        clone.rejection = Some(GpuExecutionRejection { code, detail });
        clone
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuLayerSelection {
    pub schema_version: u32,
    pub gpu_layers: u32,
    pub admission: GpuExecutionAdmissionDecision,
    pub rejected_higher_layer_counts: Vec<(u32, GpuExecutionRejectionCode)>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuExecutionResidencyReport {
    pub schema_version: u32,
    pub device_id: String,
    pub requested_gpu_layers: u32,
    pub effective_gpu_layers: u32,
    pub gpu_transformer_layers: Option<u32>,
    pub cpu_transformer_layers: Option<u32>,
    pub output_device_type: Option<String>,
    pub layer_devices: Vec<String>,
    pub observed_gpu_model_bytes: u64,
    pub observed_gpu_context_bytes: u64,
    pub observed_gpu_compute_bytes: u64,
    pub observed_gpu_total_bytes: u64,
    pub observed_gpu_host_compute_bytes: u64,
    pub admitted_projected_device_bytes: u64,
    pub within_admission: Option<bool>,
    pub dynamic_expert_stats: Option<serde_json::Value>,
    pub detail: Vec<String>,
    pub sampled_at_unix_ms: Option<u64>,
}

fn align_up(value: u64, alignment: u64) -> u64 {
    if alignment == 0 {
        return value;
    }
    value.saturating_add(alignment - 1) / alignment * alignment
}

fn layer_from_tensor_name(name: &str) -> Option<u32> {
    name.strip_prefix("blk.")
        .and_then(|rest| rest.split('.').next())
        .and_then(|layer| layer.parse::<u32>().ok())
}

pub fn gpu_model_geometry(model: &GgufModel) -> Result<GpuModelGeometry, String> {
    let info = model.info();
    let transformer_layers = info
        .block_count
        .and_then(|value| u32::try_from(value).ok())
        .ok_or_else(|| "block_count metadata is missing or exceeds u32".to_string())?;
    if transformer_layers == 0 {
        return Err("block_count metadata is zero".to_string());
    }
    let expert_count = info
        .expert_count
        .and_then(|value| u32::try_from(value).ok())
        .filter(|value| *value > 1);
    let expert_used_count = info
        .expert_used_count
        .and_then(|value| u32::try_from(value).ok());
    if expert_count.is_some() && expert_used_count.is_none() {
        return Err(
            "expert_count metadata is present but expert_used_count is unavailable".to_string(),
        );
    }
    if let (Some(count), Some(used)) = (expert_count, expert_used_count) {
        if used == 0 || used > count {
            return Err(format!("expert_used_count {used} is outside 1..={count}"));
        }
    }

    let mut layer_acc: BTreeMap<u32, (u32, u64, u64, u32, u64, Option<u64>)> = BTreeMap::new();
    for layer in 0..transformer_layers {
        layer_acc.insert(layer, (0, 0, 0, 0, 0, Some(0)));
    }
    let mut output_bytes = 0u64;
    let mut output_aligned = 0u64;
    let mut output_count = 0u32;
    let mut total_tensor_bytes = 0u64;
    let mut total_aligned_bytes = 0u64;
    let mut routed_layer_count = 0u32;
    let mut routed_tensor_count = 0u32;
    let mut routed_tensor_bytes = 0u64;
    let mut max_tensor_slice = 0u64;
    let mut max_layer_per_expert = 0u64;
    let mut quantization_bytes: BTreeMap<String, u64> = BTreeMap::new();

    for tensor in &model.tensors {
        let bytes = tensor.byte_length.ok_or_else(|| {
            format!(
                "tensor '{}' has unknown byte length; GPU placement cannot be derived",
                tensor.name
            )
        })?;
        if bytes == 0 {
            return Err(format!("tensor '{}' has zero byte length", tensor.name));
        }
        total_tensor_bytes = total_tensor_bytes.saturating_add(bytes);
        let aligned = align_up(bytes, GPU_LAYER_ALIGNMENT_BYTES);
        total_aligned_bytes = total_aligned_bytes.saturating_add(aligned);
        *quantization_bytes
            .entry(tensor.ggml_type.name())
            .or_default() = quantization_bytes
            .get(&tensor.ggml_type.name())
            .copied()
            .unwrap_or(0)
            .saturating_add(bytes);

        if let Some(layer) = layer_from_tensor_name(&tensor.name) {
            if layer >= transformer_layers {
                return Err(format!(
                    "tensor '{}' references layer {layer} outside block_count {transformer_layers}",
                    tensor.name
                ));
            }
            let entry = layer_acc
                .get_mut(&layer)
                .ok_or_else(|| format!("layer {layer} missing from geometry map"))?;
            entry.0 = entry.0.saturating_add(1);
            entry.1 = entry.1.saturating_add(bytes);
            entry.2 = entry.2.saturating_add(aligned);
            if tensor.name.ends_with("_exps.weight") {
                let count = expert_count.ok_or_else(|| {
                    format!(
                        "routed expert tensor '{}' is present but expert_count metadata is unavailable",
                        tensor.name
                    )
                })?;
                let geometry =
                    crate::moe_routing::expert_tensor_geometry(tensor, u64::from(count))?;
                if geometry.expert_axis != 2 {
                    return Err(format!(
                        "routed tensor '{}' expert axis {} is outside validated ne[2]",
                        tensor.name, geometry.expert_axis
                    ));
                }
                entry.3 = entry.3.saturating_add(1);
                entry.4 = entry.4.saturating_add(bytes);
                entry.5 = entry
                    .5
                    .and_then(|acc| acc.checked_add(geometry.per_expert_bytes));
                max_tensor_slice = max_tensor_slice.max(geometry.per_expert_bytes);
            }
        } else if !tensor.name.starts_with("token_embd.") {
            output_bytes = output_bytes.saturating_add(bytes);
            output_aligned = output_aligned.saturating_add(aligned);
            output_count = output_count.saturating_add(1);
        }
    }

    let mut layers = Vec::with_capacity(transformer_layers as usize);
    for layer in 0..transformer_layers {
        let (tensor_count, tensor_bytes, aligned_bytes, routed_count, routed_bytes, per_expert) =
            layer_acc.remove(&layer).unwrap_or((0, 0, 0, 0, 0, None));
        if routed_count > 0 {
            routed_layer_count = routed_layer_count.saturating_add(1);
            routed_tensor_count = routed_tensor_count.saturating_add(routed_count);
            routed_tensor_bytes = routed_tensor_bytes.saturating_add(routed_bytes);
            if let Some(per_expert) = per_expert {
                max_layer_per_expert = max_layer_per_expert.max(per_expert);
            }
        }
        layers.push(GpuLayerGeometry {
            layer,
            tensor_count,
            tensor_bytes,
            aligned_bytes,
            routed_expert_tensor_count: routed_count,
            routed_expert_bytes: routed_bytes,
            per_expert_slice_bytes: per_expert,
        });
    }
    if layers.iter().any(|layer| layer.tensor_count == 0) {
        return Err("one or more transformer layers have no tensors in the model".to_string());
    }

    Ok(GpuModelGeometry {
        schema_version: GPU_EXECUTION_SCHEMA_VERSION,
        architecture: info.architecture,
        transformer_layers,
        output_layer_bytes: output_bytes,
        output_layer_aligned_bytes: output_aligned,
        output_layer_tensor_count: output_count,
        total_tensor_bytes,
        total_aligned_bytes,
        layers,
        expert_count,
        expert_used_count,
        routed_layer_count,
        routed_tensor_count,
        routed_tensor_bytes,
        max_tensor_expert_slice_bytes: max_tensor_slice,
        max_layer_per_expert_bytes: max_layer_per_expert,
        quantization_bytes,
        notes: vec![
            "layer bytes are derived from GGUF tensor descriptors and exact quantization storage geometry; aligned admission adds conservative per-tensor/per-layer padding".to_string(),
            "token_embd.* tensors stay on the CPU input path; output layer includes non-block tensors other than token_embd.*".to_string(),
            "routed expert geometry is validated by the shared ne[2] expert-axis validator and per-expert slice sizes are metadata arithmetic, not native allocations".to_string(),
        ],
    })
}

pub fn project_gpu_offload(
    geometry: &GpuModelGeometry,
    requested_gpu_layers: u32,
) -> Result<GpuOffloadProjection, String> {
    let total_layers = geometry.transformer_layers.saturating_add(1);
    if requested_gpu_layers == 0 || requested_gpu_layers > total_layers {
        return Err(format!(
            "gpu_layers must be in 1..={total_layers}; got {requested_gpu_layers}"
        ));
    }
    let offloaded_transformer_layers: Vec<u32> = if requested_gpu_layers > 1 {
        let count = requested_gpu_layers - 1;
        let start = geometry.transformer_layers.saturating_sub(count);
        (start..geometry.transformer_layers).collect()
    } else {
        Vec::new()
    };
    let output_layer_on_gpu = true;
    let mut offloaded_layers = Vec::new();
    let mut model_bytes = 0u64;
    let mut routed_bytes = 0u64;
    for layer_index in &offloaded_transformer_layers {
        let layer = geometry
            .layers
            .iter()
            .find(|layer| layer.layer == *layer_index)
            .ok_or_else(|| format!("layer {layer_index} missing from model geometry"))?;
        let admitted = layer.aligned_bytes.saturating_add(GPU_LAYER_OVERHEAD_BYTES);
        model_bytes = model_bytes.saturating_add(admitted);
        routed_bytes = routed_bytes.saturating_add(layer.routed_expert_bytes);
        offloaded_layers.push(GpuOffloadedLayerAccount {
            layer: layer.layer,
            is_output_layer: false,
            tensor_count: layer.tensor_count,
            tensor_bytes: layer.tensor_bytes,
            admitted_bytes: admitted,
            routed_expert_tensor_count: layer.routed_expert_tensor_count,
            routed_expert_bytes: layer.routed_expert_bytes,
        });
    }
    if output_layer_on_gpu {
        let admitted = geometry
            .output_layer_aligned_bytes
            .saturating_add(GPU_LAYER_OVERHEAD_BYTES);
        model_bytes = model_bytes.saturating_add(admitted);
        offloaded_layers.push(GpuOffloadedLayerAccount {
            layer: geometry.transformer_layers,
            is_output_layer: true,
            tensor_count: geometry.output_layer_tensor_count,
            tensor_bytes: geometry.output_layer_bytes,
            admitted_bytes: admitted,
            routed_expert_tensor_count: 0,
            routed_expert_bytes: 0,
        });
    }
    Ok(GpuOffloadProjection {
        requested_gpu_layers,
        total_model_layers: total_layers,
        offloaded_transformer_layers,
        output_layer_on_gpu,
        offloaded_model_bytes: model_bytes,
        offloaded_routed_expert_bytes: routed_bytes,
        offloaded_layers,
    })
}

fn gpu_runtime_selector_candidates(device_id: &str) -> Vec<String> {
    // The runtime plan uses forgeCORE registry device ids such as
    // `forgecore/gpu/<index>/<component>`; the R12 GPU runtime selector accepts
    // `cuda:N`, ordinal/index numeric forms, or a unique name/UUID substring.
    let mut candidates = vec![device_id.trim().to_string()];
    if let Some(rest) = device_id.trim().strip_prefix("forgecore/gpu/") {
        if let Some(index) = rest
            .split('/')
            .next()
            .and_then(|value| value.parse::<u32>().ok())
        {
            candidates.push(format!("cuda:{index}"));
            candidates.push(index.to_string());
        }
        if !candidates.iter().any(|candidate| candidate == "cuda") {
            candidates.push("cuda".to_string());
        }
    }
    candidates
}

/// Open the R12 GPU runtime matching a runtime-plan device id with explicit
/// selector normalization. Fails closed when no selector resolves.
pub fn open_gpu_runtime_for_device(
    device_id: &str,
) -> Result<(crate::gpu_runtime::R12GpuRuntime, String), String> {
    let mut last_error = None;
    for selector in gpu_runtime_selector_candidates(device_id) {
        match crate::gpu_runtime::R12GpuRuntime::open(Some(&selector)) {
            Ok(runtime) => return Ok((runtime, selector)),
            Err(error) => last_error = Some(format!("selector '{selector}': {error}")),
        }
    }
    Err(format!(
        "cannot open CUDA device '{device_id}': {}",
        last_error.unwrap_or_else(|| "no matching CUDA device".to_string())
    ))
}

pub fn observe_gpu_device_memory(device_id: &str) -> Result<GpuDeviceMemoryObservation, String> {
    let (runtime, selector) = open_gpu_runtime_for_device(device_id)?;
    let memory = runtime
        .device_memory()
        .map_err(|error| format!("cannot query CUDA device memory for '{device_id}': {error}"))?;
    Ok(GpuDeviceMemoryObservation {
        device_id: device_id.to_string(),
        total_bytes: memory.total_bytes,
        free_bytes: memory.free_bytes,
        source: format!(
            "forgeCORE R12 GPU runtime device_memory via selector '{selector}' (actual free at admission time)"
        ),
    })
}

fn rejected_decision(
    plan: &RuntimePlan,
    geometry: Option<&GpuModelGeometry>,
    policy: Option<&GpuExecutionPolicy>,
    device_memory: Option<&GpuDeviceMemoryObservation>,
    host_available_bytes: Option<u64>,
    code: GpuExecutionRejectionCode,
    detail: String,
) -> GpuExecutionAdmissionDecision {
    let mut notes = vec![
        "GPU admission is fail-closed: unknown metadata, device memory or host memory rejects before native model work".to_string(),
    ];
    if let Some(policy) = policy {
        notes.push(format!(
            "policy: safety_headroom_bytes={} expert_device_budget_bytes={} expert_host_cache_bytes={} expert_host_staging_bytes={} host_runtime_allowance_bytes={} context_compute_allowance_bytes={} max_pending_expert_transfers={} require_expert_residency={}",
            policy.safety_headroom_bytes,
            policy.expert_device_budget_bytes,
            policy.expert_host_cache_bytes,
            policy.expert_host_staging_bytes,
            policy.host_runtime_allowance_bytes,
            policy.context_compute_allowance_bytes,
            policy.max_pending_expert_transfers,
            policy.require_expert_residency
        ));
    }
    GpuExecutionAdmissionDecision {
        schema_version: GPU_EXECUTION_SCHEMA_VERSION,
        architecture: geometry
            .and_then(|geometry| geometry.architecture.clone())
            .or_else(|| {
                plan.architecture
                    .as_ref()
                    .and_then(|a| a.architecture.clone())
            }),
        device_id: plan.effective.device_id.clone(),
        requested_gpu_layers: plan.effective.gpu_layers,
        offloaded_transformer_layers: Vec::new(),
        output_layer_on_gpu: false,
        device_total_bytes: device_memory.map(|memory| memory.total_bytes),
        device_free_bytes: device_memory.map(|memory| memory.free_bytes),
        device_memory_source: device_memory.map(|memory| memory.source.clone()),
        projected_model_bytes: 0,
        projected_context_state_bytes: 0,
        projected_compute_bytes: policy
            .map(|policy| policy.context_compute_allowance_bytes)
            .unwrap_or(0),
        expert_device_budget_bytes: policy
            .map(|policy| policy.expert_device_budget_bytes)
            .unwrap_or(0),
        safety_headroom_bytes: policy
            .map(|policy| policy.safety_headroom_bytes)
            .unwrap_or(0),
        projected_total_device_bytes: 0,
        device_remaining_after_admission_bytes: None,
        host_available_bytes,
        host_expert_cache_bytes: policy
            .map(|policy| policy.expert_host_cache_bytes)
            .unwrap_or(0),
        host_expert_staging_bytes: policy
            .map(|policy| policy.expert_host_staging_bytes)
            .unwrap_or(0),
        host_cache_workspace_bytes: policy
            .map(|policy| policy.expert_host_staging_bytes)
            .unwrap_or(0),
        host_runtime_allowance_bytes: policy
            .map(|policy| policy.host_runtime_allowance_bytes)
            .unwrap_or(0),
        host_required_bytes: 0,
        host_remaining_after_admission_bytes: None,
        routed_layer_count: geometry
            .map(|geometry| geometry.routed_layer_count)
            .unwrap_or(0),
        expert_count: geometry.and_then(|geometry| geometry.expert_count),
        expert_used_count: geometry.and_then(|geometry| geometry.expert_used_count),
        max_layer_per_expert_bytes: geometry
            .map(|geometry| geometry.max_layer_per_expert_bytes)
            .unwrap_or(0),
        expert_layer_window_bytes: 0,
        max_pending_expert_transfers: policy
            .map(|policy| policy.max_pending_expert_transfers)
            .unwrap_or(0),
        require_expert_residency: policy
            .map(|policy| policy.require_expert_residency)
            .unwrap_or(false),
        offloaded_layers: Vec::new(),
        outcome: "rejected".to_string(),
        rejection: Some(GpuExecutionRejection { code, detail }),
        notes,
    }
}

#[allow(clippy::too_many_arguments)]
pub fn evaluate_gpu_execution_admission(
    model: &GgufModel,
    plan: &RuntimePlan,
    policy: &GpuExecutionPolicy,
    device_memory: Option<&GpuDeviceMemoryObservation>,
    host_available_bytes: Option<u64>,
) -> GpuExecutionAdmissionDecision {
    if let Err(error) = policy.validate() {
        return rejected_decision(
            plan,
            None,
            Some(policy),
            device_memory,
            host_available_bytes,
            GpuExecutionRejectionCode::InvalidPolicy,
            error,
        );
    }
    if let Err(error) = plan.validate() {
        return rejected_decision(
            plan,
            None,
            Some(policy),
            device_memory,
            host_available_bytes,
            GpuExecutionRejectionCode::InvalidPlan,
            error,
        );
    }
    if plan.effective.execution_mode == ExecutionMode::Cpu
        || plan.effective.gpu_layers == 0
        || plan.effective.device_id.eq_ignore_ascii_case("cpu")
        || plan.effective.backend.eq_ignore_ascii_case("cpu")
    {
        return rejected_decision(
            plan,
            None,
            Some(policy),
            device_memory,
            host_available_bytes,
            GpuExecutionRejectionCode::CpuPlan,
            "GPU execution requires a non-CPU plan with gpu_layers > 0 and a CUDA device"
                .to_string(),
        );
    }
    let geometry = match gpu_model_geometry(model) {
        Ok(geometry) => geometry,
        Err(error) => {
            return rejected_decision(
                plan,
                None,
                Some(policy),
                device_memory,
                host_available_bytes,
                GpuExecutionRejectionCode::InvalidModelGeometry,
                error,
            )
        }
    };
    let architecture = geometry.architecture.as_deref();
    let Some(architecture) = architecture else {
        return rejected_decision(
            plan,
            Some(&geometry),
            Some(policy),
            device_memory,
            host_available_bytes,
            GpuExecutionRejectionCode::UnsupportedArchitecture,
            "general.architecture metadata is absent; GPU execution capability is unestablished"
                .to_string(),
        );
    };
    if let Err(error) = support::ensure_gpu_inference_supported(architecture) {
        return rejected_decision(
            plan,
            Some(&geometry),
            Some(policy),
            device_memory,
            host_available_bytes,
            GpuExecutionRejectionCode::UnsupportedArchitecture,
            error,
        );
    }
    if let Some(descriptor) = plan.architecture.as_ref() {
        if let Err(error) =
            crate::kv_intel::architecture::HybridStateLayout::from_architecture(descriptor)
        {
            return rejected_decision(
                plan,
                Some(&geometry),
                Some(policy),
                device_memory,
                host_available_bytes,
                GpuExecutionRejectionCode::UnsupportedArchitecture,
                format!("architecture metadata validation failed: {error}"),
            );
        }
    }
    let projection = match project_gpu_offload(&geometry, plan.effective.gpu_layers) {
        Ok(projection) => projection,
        Err(error) => {
            return rejected_decision(
                plan,
                Some(&geometry),
                Some(policy),
                device_memory,
                host_available_bytes,
                GpuExecutionRejectionCode::InvalidGpuLayerCount,
                error,
            )
        }
    };
    if policy.require_expert_residency
        && geometry.routed_layer_count > 0
        && projection.offloaded_transformer_layers.is_empty()
    {
        return rejected_decision(
            plan,
            Some(&geometry),
            Some(policy),
            device_memory,
            host_available_bytes,
            GpuExecutionRejectionCode::NoGpuTransformerLayer,
            "expert residency requires at least one GPU-offloaded transformer layer (gpu_layers >= 2)".to_string(),
        );
    }
    let mut requirements = model_requirements(
        model,
        ModelRequirementConfig {
            context_tokens: plan.effective.context_tokens,
            batch_tokens: plan.effective.batch_tokens,
            kv_bytes_per_element: 2,
        },
    );
    let kv_type_k = match crate::context_config::KvCacheType::parse(&plan.effective.kv_type_k) {
        Ok(value) => value,
        Err(error) => {
            return rejected_decision(
                plan,
                Some(&geometry),
                Some(policy),
                device_memory,
                host_available_bytes,
                GpuExecutionRejectionCode::InvalidPlan,
                format!("invalid KV type k: {error}"),
            )
        }
    };
    let kv_type_v = match crate::context_config::KvCacheType::parse(&plan.effective.kv_type_v) {
        Ok(value) => value,
        Err(error) => {
            return rejected_decision(
                plan,
                Some(&geometry),
                Some(policy),
                device_memory,
                host_available_bytes,
                GpuExecutionRejectionCode::InvalidPlan,
                format!("invalid KV type v: {error}"),
            )
        }
    };
    if let Err(error) = requirements.apply_kv_cache_types(kv_type_k, kv_type_v) {
        return rejected_decision(
            plan,
            Some(&geometry),
            Some(policy),
            device_memory,
            host_available_bytes,
            GpuExecutionRejectionCode::InvalidModelGeometry,
            format!("context/state accounting failed: {error}"),
        );
    }
    let Some(context_state_bytes) = requirements.kv_cache_bytes.bytes.or_else(|| {
        requirements
            .state_breakdown
            .as_ref()
            .map(|state| state.total_state_bytes)
    }) else {
        return rejected_decision(
            plan,
            Some(&geometry),
            Some(policy),
            device_memory,
            host_available_bytes,
            GpuExecutionRejectionCode::InvalidModelGeometry,
            "context/state bytes are unknown; GPU admission rejects rather than assuming zero"
                .to_string(),
        );
    };
    let is_moe = geometry.routed_layer_count > 0;
    let expert_device_budget = if is_moe {
        policy.expert_device_budget_bytes
    } else {
        0
    };
    let expert_window_bytes = if is_moe {
        geometry
            .max_layer_per_expert_bytes
            .saturating_mul(u64::from(geometry.expert_used_count.unwrap_or(0)))
    } else {
        0
    };
    if is_moe && policy.require_expert_residency {
        if expert_window_bytes == 0
            || geometry.max_layer_per_expert_bytes == 0
            || geometry.routed_tensor_count == 0
        {
            return rejected_decision(
                plan,
                Some(&geometry),
                Some(policy),
                device_memory,
                host_available_bytes,
                GpuExecutionRejectionCode::ExpertLayoutUnsupported,
                "routed-expert layout or per-expert slice bytes could not be established"
                    .to_string(),
            );
        }
        if expert_window_bytes > expert_device_budget {
            return rejected_decision(
                plan,
                Some(&geometry),
                Some(policy),
                device_memory,
                host_available_bytes,
                GpuExecutionRejectionCode::ExpertDeviceBudgetTooSmall,
                format!(
                    "expert demand window requires {} bytes ({} experts * {} bytes) but policy expert_device_budget_bytes is {}",
                    expert_window_bytes,
                    geometry.expert_used_count.unwrap_or(0),
                    geometry.max_layer_per_expert_bytes,
                    expert_device_budget
                ),
            );
        }
    }
    let Some(device_memory) = device_memory else {
        return rejected_decision(
            plan,
            Some(&geometry),
            Some(policy),
            None,
            host_available_bytes,
            GpuExecutionRejectionCode::DeviceMemoryUnavailable,
            "actual free device memory is unavailable; nominal capacity is not assumed".to_string(),
        );
    };
    if device_memory.free_bytes == 0 {
        return rejected_decision(
            plan,
            Some(&geometry),
            Some(policy),
            Some(device_memory),
            host_available_bytes,
            GpuExecutionRejectionCode::DeviceMemoryUnavailable,
            "observed free device memory is zero".to_string(),
        );
    }
    let Some(host_available) = host_available_bytes else {
        return rejected_decision(
            plan,
            Some(&geometry),
            Some(policy),
            Some(device_memory),
            None,
            GpuExecutionRejectionCode::HostMemoryUnavailable,
            "available host memory is unavailable; nominal capacity is not assumed".to_string(),
        );
    };
    let host_expert_cache = if is_moe && policy.require_expert_residency {
        policy.expert_host_cache_bytes
    } else {
        0
    };
    let host_staging = if is_moe && policy.require_expert_residency {
        policy.expert_host_staging_bytes
    } else {
        0
    };
    let host_runtime_allowance = policy.host_runtime_allowance_bytes;
    // The cache manager budget covers reusable host segments plus an equal
    // read-workspace allowance; provider pinned-staging reservations are
    // charged separately so they cannot be starved by a full host cache.
    let host_cache_workspace = host_staging;
    let host_required = host_expert_cache
        .saturating_add(host_cache_workspace)
        .saturating_add(host_staging)
        .saturating_add(host_runtime_allowance)
        .saturating_add(policy.safety_headroom_bytes);
    let projected_total_device = projection
        .offloaded_model_bytes
        .saturating_add(context_state_bytes)
        .saturating_add(policy.context_compute_allowance_bytes)
        .saturating_add(expert_device_budget)
        .saturating_add(policy.safety_headroom_bytes);
    let device_remaining = device_memory
        .free_bytes
        .saturating_sub(projected_total_device);
    let host_remaining = host_available.saturating_sub(host_required);
    let mut rejection = None;
    if projected_total_device > device_memory.free_bytes {
        rejection = Some(GpuExecutionRejection {
            code: GpuExecutionRejectionCode::InsufficientDeviceMemory,
            detail: format!(
                "projected GPU requirement {} bytes exceeds observed free device memory {} bytes (model={} context_state={} compute={} expert_budget={} headroom={})",
                projected_total_device,
                device_memory.free_bytes,
                projection.offloaded_model_bytes,
                context_state_bytes,
                policy.context_compute_allowance_bytes,
                expert_device_budget,
                policy.safety_headroom_bytes
            ),
        });
    } else if host_required > host_available {
        rejection = Some(GpuExecutionRejection {
            code: GpuExecutionRejectionCode::InsufficientHostMemory,
            detail: format!(
                "projected non-reclaimable host requirement {} bytes exceeds observed available host memory {} bytes (expert_cache={} cache_workspace={} provider_staging={} runtime_allowance={} headroom={})",
                host_required, host_available, host_expert_cache, host_cache_workspace, host_staging, host_runtime_allowance, policy.safety_headroom_bytes
            ),
        });
    }
    let mut notes = vec![
        "device admission uses actual observed free device memory; nominal VRAM capacity is not assumed".to_string(),
        "context/state bytes are the full model metadata-derived estimate (conservative upper bound for partial offload)".to_string(),
        "file-backed CPU-resident model weights are reclaimable and excluded from non-reclaimable host requirement; process/allocator overhead remains a separate observed fact".to_string(),
        "host requirement = expert_host_cache_bytes + cache workspace allowance (equal to expert_host_staging_bytes) + provider pinned staging budget + host_runtime_allowance_bytes + safety_headroom_bytes; separate budgets prevent host cache saturation from starving provider staging".to_string(),
        "native placement readback and post-context memory breakdown are verified after load; admission alone is not a native allocation proof".to_string(),
    ];
    if is_moe {
        notes.push(format!(
            "routed expert geometry: layers={} tensors={} total_bytes={} max_per_expert_layer={} demand_window={} (used={})",
            geometry.routed_layer_count,
            geometry.routed_tensor_count,
            geometry.routed_tensor_bytes,
            geometry.max_layer_per_expert_bytes,
            expert_window_bytes,
            geometry.expert_used_count.unwrap_or(0)
        ));
    }
    GpuExecutionAdmissionDecision {
        schema_version: GPU_EXECUTION_SCHEMA_VERSION,
        architecture: geometry.architecture.clone(),
        device_id: device_memory.device_id.clone(),
        requested_gpu_layers: plan.effective.gpu_layers,
        offloaded_transformer_layers: projection.offloaded_transformer_layers.clone(),
        output_layer_on_gpu: projection.output_layer_on_gpu,
        device_total_bytes: Some(device_memory.total_bytes),
        device_free_bytes: Some(device_memory.free_bytes),
        device_memory_source: Some(device_memory.source.clone()),
        projected_model_bytes: projection.offloaded_model_bytes,
        projected_context_state_bytes: context_state_bytes,
        projected_compute_bytes: policy.context_compute_allowance_bytes,
        expert_device_budget_bytes: expert_device_budget,
        safety_headroom_bytes: policy.safety_headroom_bytes,
        projected_total_device_bytes: projected_total_device,
        device_remaining_after_admission_bytes: Some(device_remaining),
        host_available_bytes: Some(host_available),
        host_expert_cache_bytes: host_expert_cache,
        host_expert_staging_bytes: host_staging,
        host_cache_workspace_bytes: host_cache_workspace,
        host_runtime_allowance_bytes: host_runtime_allowance,
        host_required_bytes: host_required,
        host_remaining_after_admission_bytes: Some(host_remaining),
        routed_layer_count: geometry.routed_layer_count,
        expert_count: geometry.expert_count,
        expert_used_count: geometry.expert_used_count,
        max_layer_per_expert_bytes: geometry.max_layer_per_expert_bytes,
        expert_layer_window_bytes: expert_window_bytes,
        max_pending_expert_transfers: policy.max_pending_expert_transfers,
        require_expert_residency: policy.require_expert_residency,
        offloaded_layers: projection.offloaded_layers.clone(),
        outcome: if rejection.is_none() {
            "admitted".to_string()
        } else {
            "rejected".to_string()
        },
        rejection,
        notes,
    }
}

pub fn select_gpu_layers(
    model: &GgufModel,
    base_plan: &RuntimePlan,
    policy: &GpuExecutionPolicy,
    device_memory: &GpuDeviceMemoryObservation,
    host_available_bytes: Option<u64>,
) -> Result<GpuLayerSelection, GpuExecutionAdmissionDecision> {
    let geometry = match gpu_model_geometry(model) {
        Ok(geometry) => geometry,
        Err(error) => {
            return Err(rejected_decision(
                base_plan,
                None,
                Some(policy),
                Some(device_memory),
                host_available_bytes,
                GpuExecutionRejectionCode::InvalidModelGeometry,
                error,
            ))
        }
    };
    let max_layers = geometry.transformer_layers.saturating_add(1);
    let mut rejected_higher = Vec::new();
    let mut last_rejection = None;
    for gpu_layers in (1..=max_layers).rev() {
        let mut plan = base_plan.clone();
        plan.effective.gpu_layers = gpu_layers;
        plan.requested_gpu_layers = Some(gpu_layers);
        plan.effective.execution_mode = if gpu_layers >= max_layers {
            ExecutionMode::Gpu
        } else {
            ExecutionMode::Hybrid
        };
        let decision = evaluate_gpu_execution_admission(
            model,
            &plan,
            policy,
            Some(device_memory),
            host_available_bytes,
        );
        if decision.is_admitted() {
            return Ok(GpuLayerSelection {
                schema_version: GPU_EXECUTION_SCHEMA_VERSION,
                gpu_layers,
                admission: decision,
                rejected_higher_layer_counts: rejected_higher,
            });
        }
        let code = decision
            .rejection
            .as_ref()
            .map(|rejection| rejection.code.clone())
            .unwrap_or(GpuExecutionRejectionCode::InvalidPolicy);
        rejected_higher.push((gpu_layers, code));
        last_rejection = Some(decision);
    }
    Err(last_rejection.unwrap_or_else(|| {
        rejected_decision(
            base_plan,
            Some(&geometry),
            Some(policy),
            Some(device_memory),
            host_available_bytes,
            GpuExecutionRejectionCode::InsufficientDeviceMemory,
            "no positive GPU layer count fits observed device memory and policy budgets"
                .to_string(),
        )
    }))
}

/// Validate that a GPU plan/policy pair is structurally eligible before native
/// load. Admission against actual device memory happens during `load`.
pub fn validate_gpu_execution_plan(
    plan: &RuntimePlan,
    policy: Option<&GpuExecutionPolicy>,
) -> Result<(), String> {
    plan.validate()?;
    let policy = policy.ok_or_else(|| {
        "GPU execution requires an attached GpuExecutionPolicy (serve --gpu-expert-residency or InferenceService::with_gpu_execution)".to_string()
    })?;
    policy.validate()?;
    let architecture = plan.architecture.as_ref().ok_or_else(|| {
        "GPU execution requires full architecture metadata in the runtime plan".to_string()
    })?;
    let architecture_name = architecture.architecture.as_deref().ok_or_else(|| {
        "GPU execution requires general.architecture metadata in the runtime plan".to_string()
    })?;
    support::ensure_gpu_inference_supported(architecture_name)?;
    crate::kv_intel::architecture::HybridStateLayout::from_architecture(architecture).map_err(
        |reason| format!("GPU execution rejected by architecture metadata validation: {reason}"),
    )?;
    if plan.effective.execution_mode == ExecutionMode::Cpu
        || plan.effective.gpu_layers == 0
        || plan.effective.device_id.eq_ignore_ascii_case("cpu")
        || plan.effective.backend.eq_ignore_ascii_case("cpu")
    {
        return Err(
            "GPU execution requires a non-CPU plan with gpu_layers > 0 and a CUDA device"
                .to_string(),
        );
    }
    if plan.effective.sequence_max != 1
        || plan.effective.batch_tokens != 1
        || plan.effective.ubatch_tokens != 1
    {
        return Err(format!(
            "GPU MoE execution currently requires single-sequence batch=1/ubatch=1; got sequence_max={} batch={} ubatch={}",
            plan.effective.sequence_max, plan.effective.batch_tokens, plan.effective.ubatch_tokens
        ));
    }
    if plan.effective.weight_repacking {
        return Err(
            "GPU MoE execution requires CPU weight repacking disabled (use --no-repack)"
                .to_string(),
        );
    }
    if plan.effective.offload_kqv {
        // GPU state/KV offload is supported; this check documents the current
        // default without rejecting explicit future configurations.
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ramforge_core::model::{GgufModel, TensorDescriptor};
    use ramforge_core::types::{GgmlType, MetadataValue};

    fn descriptor(
        name: &str,
        dimensions: Vec<u64>,
        ggml_type: GgmlType,
        bytes: u64,
    ) -> TensorDescriptor {
        TensorDescriptor {
            name: name.to_string(),
            dimensions,
            ggml_type,
            offset: 0,
            file_offset: 0,
            byte_length: Some(bytes),
            num_elements: 1,
        }
    }

    fn synthetic_moe_model(layers: u32) -> GgufModel {
        let mut metadata = BTreeMap::new();
        metadata.insert(
            "general.architecture".to_string(),
            MetadataValue::String("nemochonk".to_string()),
        );
        metadata.insert(
            "nemochonk.block_count".to_string(),
            MetadataValue::UInt64(u64::from(layers)),
        );
        metadata.insert(
            "nemochonk.context_length".to_string(),
            MetadataValue::UInt64(1024),
        );
        metadata.insert(
            "nemochonk.embedding_length".to_string(),
            MetadataValue::UInt64(64),
        );
        metadata.insert(
            "nemochonk.attention.head_count".to_string(),
            MetadataValue::UInt64(4),
        );
        metadata.insert(
            "nemochonk.attention.key_length".to_string(),
            MetadataValue::UInt64(16),
        );
        metadata.insert(
            "nemochonk.attention.value_length".to_string(),
            MetadataValue::UInt64(16),
        );
        metadata.insert(
            "nemochonk.expert_count".to_string(),
            MetadataValue::UInt64(8),
        );
        metadata.insert(
            "nemochonk.expert_used_count".to_string(),
            MetadataValue::UInt64(2),
        );
        metadata.insert(
            "nemochonk.ssm.conv_kernel".to_string(),
            MetadataValue::UInt64(4),
        );
        metadata.insert(
            "nemochonk.ssm.group_count".to_string(),
            MetadataValue::UInt64(24),
        );
        metadata.insert(
            "nemochonk.ssm.inner_size".to_string(),
            MetadataValue::UInt64(1536),
        );
        metadata.insert(
            "nemochonk.ssm.state_size".to_string(),
            MetadataValue::UInt64(128),
        );
        metadata.insert(
            "nemochonk.ssm.time_step_rank".to_string(),
            MetadataValue::UInt64(24),
        );
        metadata.insert(
            "nemochonk.attention.indexer.head_count".to_string(),
            MetadataValue::UInt64(4),
        );
        metadata.insert(
            "nemochonk.attention.indexer.key_length".to_string(),
            MetadataValue::UInt64(128),
        );
        metadata.insert(
            "nemochonk.attention.indexer.top_k".to_string(),
            MetadataValue::UInt64(2048),
        );
        metadata.insert(
            "nemochonk.attention.head_count_kv".to_string(),
            MetadataValue::Array(ramforge_core::types::ArrayValue {
                element_type: ramforge_core::types::GgufValueType::UInt64,
                values: (0..layers)
                    .map(|layer| MetadataValue::UInt64(if layer == 0 { 1 } else { 0 }))
                    .collect(),
            }),
        );
        let mut tensors = vec![
            descriptor("token_embd.weight", vec![64, 16], GgmlType::Q8_0, 16_384),
            descriptor("output.weight", vec![64, 16], GgmlType::Q8_0, 16_384),
            descriptor("output_norm.weight", vec![64], GgmlType::F32, 256),
        ];
        for layer in 0..layers {
            tensors.push(descriptor(
                &format!("blk.{layer}.attn_norm.weight"),
                vec![64],
                GgmlType::F32,
                256,
            ));
            tensors.push(descriptor(
                &format!("blk.{layer}.attn_q.weight"),
                vec![64, 64],
                GgmlType::Q8_0,
                4096,
            ));
            if layer > 0 {
                tensors.push(descriptor(
                    &format!("blk.{layer}.ffn_up_exps.weight"),
                    vec![32, 4, 8],
                    GgmlType::MXFP4,
                    32 * 4 * 8 * 17 / 32,
                ));
                tensors.push(descriptor(
                    &format!("blk.{layer}.ffn_down_exps.weight"),
                    vec![32, 4, 8],
                    GgmlType::MXFP4,
                    32 * 4 * 8 * 17 / 32,
                ));
            }
        }
        GgufModel {
            path: std::path::PathBuf::from("/models/synthetic-gpu-moe.gguf"),
            file_size: 1_000_000,
            version: 3,
            metadata,
            tensors,
            alignment: 32,
            data_start_offset: 0,
        }
    }

    fn base_plan() -> RuntimePlan {
        let machine = crate::machine_profile::collect_machine_profile(
            &crate::machine_profile::MachineProfileConfig::default(),
        );
        let requirements = crate::model_requirements::ModelRequirements {
            schema_version: crate::model_requirements::MODEL_REQUIREMENTS_SCHEMA_VERSION,
            model_fingerprint: Some("fnv:synthetic-gpu".to_string()),
            model_name: Some("synthetic".to_string()),
            architecture: Some("nemochonk".to_string()),
            architecture_info: None,
            quantization: Some("MXFP4".to_string()),
            tensor_count: 1,
            file_bytes: crate::model_requirements::RequirementBytes::exact(1_000_000, "test"),
            tensor_payload_bytes: crate::model_requirements::RequirementBytes::exact(
                1_000_000, "test",
            ),
            fully_resident_weight_bytes: crate::model_requirements::RequirementBytes::exact(
                1_000_000, "test",
            ),
            kv_cache_bytes: crate::model_requirements::RequirementBytes::estimated(1024, "test"),
            state_breakdown: None,
            context_tokens: 64,
            batch_tokens: 1,
            model_max_context_tokens: Some(1024),
            resident_weights_plus_kv_bytes: crate::model_requirements::RequirementBytes::estimated(
                1_001_024, "test",
            ),
            mapped_weights_plus_kv_bytes: crate::model_requirements::RequirementBytes::estimated(
                1024, "test",
            ),
            unknown_requirements: Vec::new(),
            assumptions: Vec::new(),
        };
        let mut plan = RuntimePlan::resolve_with_context(
            &machine,
            &requirements,
            "/models/synthetic-gpu-moe.gguf",
            crate::runtime_plan::RuntimeProfileKind::Balanced,
            &crate::runtime_plan::CustomRuntimeRequest {
                context_tokens: Some(64),
                batch_tokens: Some(1),
                threads: Some(2),
                load_mode: Some("mmap-no-prefetch".to_string()),
                no_repack: Some(true),
                device: Some("cpu".to_string()),
                gpu_layers: Some(0),
            },
            &crate::context_config::ContextConfig {
                batch_tokens: Some(1),
                ubatch_tokens: Some(1),
                sequence_max: Some(1),
                ..crate::context_config::ContextConfig::default()
            },
        )
        .expect("CPU plan");
        plan.effective.execution_mode = ExecutionMode::Hybrid;
        plan.effective.backend = "cuda".to_string();
        plan.effective.device_id = "cuda:0".to_string();
        plan.effective.gpu_layers = 1;
        plan.effective.offload_kqv = false;
        plan.effective.op_offload = false;
        plan.requested_gpu_layers = Some(1);
        plan
    }

    #[test]
    fn geometry_derives_per_layer_and_expert_bytes_from_quantized_tensors() {
        let model = synthetic_moe_model(3);
        let geometry = gpu_model_geometry(&model).expect("geometry");
        assert_eq!(geometry.transformer_layers, 3);
        assert_eq!(geometry.expert_count, Some(8));
        assert_eq!(geometry.expert_used_count, Some(2));
        assert_eq!(geometry.routed_layer_count, 2);
        assert_eq!(geometry.routed_tensor_count, 4);
        assert_eq!(geometry.layers[0].routed_expert_tensor_count, 0);
        assert_eq!(geometry.layers[1].routed_expert_tensor_count, 2);
        let per_tensor = 4 * 17; // 32-element MXFP4 row (17 bytes) x 4 rows per expert
        assert_eq!(geometry.max_tensor_expert_slice_bytes, per_tensor);
        assert_eq!(geometry.max_layer_per_expert_bytes, per_tensor * 2);
        assert_eq!(
            geometry.quantization_bytes.get("MXFP4").copied(),
            Some(per_tensor * 8 * 4)
        );
        assert!(geometry.output_layer_bytes > 0);
        assert_eq!(geometry.output_layer_tensor_count, 2);
    }

    #[test]
    fn projection_includes_output_layer_and_offloads_last_layers_like_native() {
        let geometry = gpu_model_geometry(&synthetic_moe_model(4)).expect("geometry");
        let one = project_gpu_offload(&geometry, 1).expect("one");
        assert!(one.offloaded_transformer_layers.is_empty());
        assert!(one.output_layer_on_gpu);
        assert_eq!(one.offloaded_layers.len(), 1);
        let two = project_gpu_offload(&geometry, 2).expect("two");
        assert_eq!(two.offloaded_transformer_layers, vec![3]);
        assert!(two.offloaded_routed_expert_bytes > 0);
        let all = project_gpu_offload(&geometry, 5).expect("all");
        assert_eq!(all.offloaded_transformer_layers, vec![0, 1, 2, 3]);
        assert!(project_gpu_offload(&geometry, 6).is_err());
        assert!(project_gpu_offload(&geometry, 0).is_err());
    }

    #[test]
    fn admission_accounts_for_model_context_compute_expert_budget_and_headroom() {
        let model = synthetic_moe_model(4);
        let policy = GpuExecutionPolicy {
            safety_headroom_bytes: 1024,
            expert_device_budget_bytes: 4096,
            expert_host_cache_bytes: 2048,
            expert_host_staging_bytes: 512,
            host_runtime_allowance_bytes: 2048,
            context_compute_allowance_bytes: 1024,
            max_pending_expert_transfers: 2,
            require_expert_residency: true,
        };
        let mut plan = base_plan();
        plan.effective.gpu_layers = 2;
        plan.effective.execution_mode = ExecutionMode::Hybrid;
        let geometry = gpu_model_geometry(&model).expect("geometry");
        let model_bytes = project_gpu_offload(&geometry, 2)
            .unwrap()
            .offloaded_model_bytes;
        let large_device = GpuDeviceMemoryObservation {
            device_id: "cuda:0".to_string(),
            total_bytes: 1 << 40,
            free_bytes: 1 << 40,
            source: "test".to_string(),
        };
        let probe = evaluate_gpu_execution_admission(
            &model,
            &plan,
            &policy,
            Some(&large_device),
            Some(100_000_000),
        );
        assert!(probe.is_admitted(), "{:?}", probe.rejection);
        let state = probe.projected_context_state_bytes;
        let total = model_bytes + state + 1024 + 4096 + 1024;
        assert!(total > model_bytes + state);
        assert_eq!(probe.projected_total_device_bytes, total);
        let device = GpuDeviceMemoryObservation {
            device_id: "cuda:0".to_string(),
            total_bytes: total + 100,
            free_bytes: total + 100,
            source: "test".to_string(),
        };
        let decision =
            evaluate_gpu_execution_admission(&model, &plan, &policy, Some(&device), Some(100_000));
        assert!(decision.is_admitted(), "{:?}", decision.rejection);
        assert_eq!(decision.offloaded_transformer_layers, vec![3]);
        assert_eq!(decision.projected_total_device_bytes, total);
        assert_eq!(decision.device_remaining_after_admission_bytes, Some(100));
        assert_eq!(
            decision.expert_layer_window_bytes,
            geometry.max_layer_per_expert_bytes * 2
        );

        let tight = GpuDeviceMemoryObservation {
            free_bytes: total - 1,
            ..device.clone()
        };
        let rejected =
            evaluate_gpu_execution_admission(&model, &plan, &policy, Some(&tight), Some(100_000));
        assert!(!rejected.is_admitted());
        assert_eq!(
            rejected.rejection.unwrap().code,
            GpuExecutionRejectionCode::InsufficientDeviceMemory
        );
        let low_host =
            evaluate_gpu_execution_admission(&model, &plan, &policy, Some(&device), Some(1024));
        assert!(!low_host.is_admitted());
        assert_eq!(
            low_host.rejection.unwrap().code,
            GpuExecutionRejectionCode::InsufficientHostMemory
        );
        let no_device =
            evaluate_gpu_execution_admission(&model, &plan, &policy, None, Some(100_000));
        assert!(!no_device.is_admitted());
        assert_eq!(
            no_device.rejection.unwrap().code,
            GpuExecutionRejectionCode::DeviceMemoryUnavailable
        );

        let low_host =
            evaluate_gpu_execution_admission(&model, &plan, &policy, Some(&device), Some(1024));
        assert!(!low_host.is_admitted());
        assert_eq!(
            low_host.rejection.unwrap().code,
            GpuExecutionRejectionCode::InsufficientHostMemory
        );
    }

    #[test]
    fn admission_rejects_output_only_expert_residency_and_small_expert_budget() {
        let model = synthetic_moe_model(4);
        let plan = base_plan(); // gpu_layers = 1
        let mut policy = GpuExecutionPolicy::default();
        policy.safety_headroom_bytes = 0;
        let device = GpuDeviceMemoryObservation {
            device_id: "cuda:0".to_string(),
            total_bytes: 1 << 40,
            free_bytes: 1 << 40,
            source: "test".to_string(),
        };
        let decision =
            evaluate_gpu_execution_admission(&model, &plan, &policy, Some(&device), Some(1 << 40));
        assert!(!decision.is_admitted());
        assert_eq!(
            decision.rejection.unwrap().code,
            GpuExecutionRejectionCode::NoGpuTransformerLayer
        );

        let mut plan_two = plan.clone();
        plan_two.effective.gpu_layers = 2;
        plan_two.effective.execution_mode = ExecutionMode::Hybrid;
        policy.expert_device_budget_bytes = 1;
        let decision = evaluate_gpu_execution_admission(
            &model,
            &plan_two,
            &policy,
            Some(&device),
            Some(1 << 40),
        );
        assert!(!decision.is_admitted());
        assert_eq!(
            decision.rejection.unwrap().code,
            GpuExecutionRejectionCode::ExpertDeviceBudgetTooSmall
        );
    }

    #[test]
    fn selection_picks_largest_fitting_layer_count_from_actual_free_memory() {
        let model = synthetic_moe_model(4);
        let policy = GpuExecutionPolicy {
            safety_headroom_bytes: 1024,
            expert_device_budget_bytes: 8192,
            expert_host_cache_bytes: 2048,
            expert_host_staging_bytes: 512,
            host_runtime_allowance_bytes: 2048,
            context_compute_allowance_bytes: 1024,
            max_pending_expert_transfers: 2,
            require_expert_residency: true,
        };
        let geometry = gpu_model_geometry(&model).expect("geometry");
        let huge_device = GpuDeviceMemoryObservation {
            device_id: "cuda:0".to_string(),
            total_bytes: 1 << 40,
            free_bytes: 1 << 40,
            source: "test".to_string(),
        };
        let mut plan_two = base_plan();
        plan_two.effective.gpu_layers = 2;
        let probe_two = evaluate_gpu_execution_admission(
            &model,
            &plan_two,
            &policy,
            Some(&huge_device),
            Some(1 << 30),
        );
        assert!(probe_two.is_admitted());
        let bytes_for_two = probe_two.projected_total_device_bytes;
        let mut plan_three = base_plan();
        plan_three.effective.gpu_layers = 3;
        let probe_three = evaluate_gpu_execution_admission(
            &model,
            &plan_three,
            &policy,
            Some(&huge_device),
            Some(1 << 30),
        );
        assert!(probe_three.is_admitted());
        let bytes_for_three = probe_three.projected_total_device_bytes;
        assert!(bytes_for_three > bytes_for_two);
        assert_eq!(
            bytes_for_two,
            project_gpu_offload(&geometry, 2)
                .unwrap()
                .offloaded_model_bytes
                + probe_two.projected_context_state_bytes
                + 1024
                + 8192
                + 1024
        );
        let device = GpuDeviceMemoryObservation {
            device_id: "cuda:0".to_string(),
            total_bytes: bytes_for_three + 10,
            free_bytes: bytes_for_two + 100,
            source: "test".to_string(),
        };
        let selection = select_gpu_layers(&model, &base_plan(), &policy, &device, Some(1 << 30))
            .expect("selection");
        assert_eq!(selection.gpu_layers, 2);
        assert_eq!(
            selection
                .rejected_higher_layer_counts
                .first()
                .map(|(n, _)| *n),
            Some(5)
        );
        assert!(selection.admission.is_admitted());
    }
}
