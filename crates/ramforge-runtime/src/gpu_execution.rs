//! Generic GPU MoE placement, memory-feasibility admission and residency
//! accounting.
//!
//! RAMforge owns policy, admission, placement selection and supervision.
//! forgeCORE/native owns actual device memory, model loading and expert
//! transfers. All placement decisions are derived from GGUF tensor geometry,
//! quantization storage geometry, expert layout, actual observed device memory
//! and explicit policy budgets; no model name or target fingerprint is used.

use std::collections::{BTreeMap, BTreeSet};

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
pub const GPU_EXECUTION_DEFAULT_HOST_RUNTIME_ALLOWANCE_BYTES: u64 = 768 * 1024 * 1024;
pub const GPU_EXECUTION_DEFAULT_CONTEXT_COMPUTE_ALLOWANCE_BYTES: u64 = 64 * 1024 * 1024;
pub const GPU_EXECUTION_DEFAULT_MAX_PENDING_EXPERT_TRANSFERS: u32 = 4;
pub const GPU_EXECUTION_DEFAULT_MOE_CACHE_BYTES: u64 = 256 * 1024 * 1024;
pub const GPU_EXECUTION_DEFAULT_MOE_CACHE_CPU_SHARE: f32 = 0.0;
/// Adopted native b13531 `llama_moe_cache` performs its slot lookup inside the
/// graph only for ubatches up to this many tokens. Larger ubatches use the
/// native host-side slot-map lookup path.
pub const HOST_RESIDENT_MOE_CACHE_MAX_IN_GRAPH_UBATCH_TOKENS: u32 = 8;
/// Conservative RAMforge ceiling for the native host-side MoE-cache lookup
/// path (native `max_batch` is 32). Twice the in-graph window captures the
/// measured routing-deduplication/read reduction, stays below native's
/// ubatch >31 compute-bank borrow path, and bounds transient host workspace
/// inside the admitted host runtime allowance.
pub const HOST_RESIDENT_MOE_CACHE_MAX_HOST_UBATCH_TOKENS: u32 = 16;
/// Native allocates one additional bank slot beyond the advertised slot count
/// (`n_slots + n_zero + 1`) and pads each bank tensor to backend alignment.
/// Keep two slot units of margin when deriving a lower bound on native slots.
const HOST_RESIDENT_MOE_CACHE_SLOT_MARGIN: u64 = 2;
const GPU_LAYER_ALIGNMENT_BYTES: u64 = 128;
const GPU_LAYER_OVERHEAD_BYTES: u64 = 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum GpuContextStatePlacement {
    /// Existing conservative behavior: the full model metadata-derived state
    /// estimate is charged to the device and none is charged separately to the
    /// host. Used for non-hybrid layouts and for rejected admissions.
    #[default]
    FullModelConservative,
    /// Validated hybrid layout split by actual offloaded transformer layers:
    /// device-resident layers are charged to the device, CPU-resident layers
    /// are charged to the host.
    HybridLayerSplit,
}

impl GpuContextStatePlacement {
    pub fn label(self) -> &'static str {
        match self {
            Self::FullModelConservative => "full_model_conservative",
            Self::HybridLayerSplit => "hybrid_layer_split",
        }
    }
}

/// Generic routed-expert memory residency strategy for GPU-offloaded MoE
/// layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum GpuExpertResidencyStrategy {
    /// Keep routed expert tensors of GPU-offloaded layers in host file-backed
    /// memory and let the native context run a bounded on-device MoE cache.
    /// No full routed-expert copy is materialized in device model memory.
    #[default]
    HostResidentMoeCache,
    /// FC-ASYNC-05 path: keep routed expert tensors in device model memory
    /// and shadow demanded experts with callback-scoped external device
    /// residency and provider-owned async H2D jobs.
    DeviceModelExternalResidency,
}

impl GpuExpertResidencyStrategy {
    pub fn parse(value: &str) -> Result<Self, String> {
        match value.trim().to_ascii_lowercase().as_str() {
            "host-resident-moe-cache" | "host_resident_moe_cache" | "host-resident" | "host" => {
                Ok(Self::HostResidentMoeCache)
            }
            "device-model-external-residency" | "device_model_external_residency"
            | "external-device" | "external" => Ok(Self::DeviceModelExternalResidency),
            other => Err(format!(
                "unknown GPU expert residency strategy '{other}'; expected host-resident-moe-cache or device-model-external-residency"
            )),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::HostResidentMoeCache => "host-resident-moe-cache",
            Self::DeviceModelExternalResidency => "device-model-external-residency",
        }
    }
}

/// How the GPU layer count was selected. Keeps explicit layer-constrained
/// placement distinct from automatic layer selection in policy/reporting even
/// though both resolve to an admitted integer layer count in the plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum GpuLayerSelectionMode {
    /// Caller explicitly supplied the planned GPU layer count.
    #[default]
    Explicit,
    /// RAMforge selected the largest admitted count from actual device memory
    /// and policy; the resolved count is still reported as requested/admitted.
    Auto,
}

impl GpuLayerSelectionMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Explicit => "explicit",
            Self::Auto => "auto",
        }
    }
}

/// Policy for balancing full-GPU layers against the native MoE cache when
/// `--gpu-auto-layers` and automatic cache sizing are enabled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum GpuMoeCachePriority {
    /// FC-ASYNC-12 behavior: keep at least half of model non-expert
    /// device-eligible bytes on the device (full-GPU / cache balance).
    #[default]
    Balanced,
    /// Opt-in cache-efficiency policy: allow additional full-GPU layers to
    /// become MoE-only (non-expert tensors host file-backed) when that is
    /// required to admit the complete one-token routed-expert working-set
    /// cache target, while never moving below a hard minimum fraction of
    /// non-expert device-eligible bytes on the device.
    WorkingSetFirst,
}

impl GpuMoeCachePriority {
    pub fn label(self) -> &'static str {
        match self {
            Self::Balanced => "balanced",
            Self::WorkingSetFirst => "working-set-first",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value.trim().to_ascii_lowercase().replace('_', "-").as_str() {
            "balanced" | "balance" => Ok(Self::Balanced),
            "working-set-first" | "working-set" | "workingset" => Ok(Self::WorkingSetFirst),
            other => Err(format!(
                "unknown GPU MoE cache priority '{other}'; expected balanced or working-set-first"
            )),
        }
    }
}

/// Hard lower bound for non-expert device-eligible bytes kept on the device
/// by the opt-in working-set-first cache priority (25%). This prevents the
/// policy from moving most non-expert compute to the host on constrained
/// devices while still allowing a small number of additional MoE-only layers
/// when that completes the working-set cache threshold.
pub const GPU_EXECUTION_WORKING_SET_FIRST_MIN_NON_EXPERT_BPS: u32 = 2_500;

fn default_moe_cache_bytes() -> u64 {
    GPU_EXECUTION_DEFAULT_MOE_CACHE_BYTES
}

/// Explicit, bounded, explainable opt-in policy for runtime selection of
/// provider-async expert transfer pending depth. Disabled by default; static
/// `max_pending_expert_transfers` behavior is unchanged unless enabled.
/// When enabled, only `DeviceModelExternalResidency` is eligible because only
/// that strategy submits provider-owned async H2D expert transfer jobs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdaptiveResidencyPolicy {
    #[serde(default)]
    pub enabled: bool,
    /// Minimum runtime-selected pending depth. Never below one.
    #[serde(default = "default_adaptive_min_pending_expert_transfers")]
    pub min_pending_expert_transfers: u32,
    /// Maximum runtime-selected pending depth. Further clamped per window by
    /// the admitted provider staging byte budget divided by the largest expert
    /// slice in that window and by the provider's hard 64-job contract bound.
    #[serde(default = "default_adaptive_max_pending_expert_transfers")]
    pub max_pending_expert_transfers: u32,
}

pub const GPU_EXECUTION_ADAPTIVE_MIN_PENDING_EXPERT_TRANSFERS: u32 = 2;
pub const GPU_EXECUTION_ADAPTIVE_MAX_PENDING_EXPERT_TRANSFERS: u32 = 16;
pub const GPU_EXECUTION_ADAPTIVE_HARD_MAX_PENDING_EXPERT_TRANSFERS: u32 = 64;

fn default_adaptive_min_pending_expert_transfers() -> u32 {
    GPU_EXECUTION_ADAPTIVE_MIN_PENDING_EXPERT_TRANSFERS
}

fn default_adaptive_max_pending_expert_transfers() -> u32 {
    GPU_EXECUTION_ADAPTIVE_MAX_PENDING_EXPERT_TRANSFERS
}

impl Default for AdaptiveResidencyPolicy {
    fn default() -> Self {
        Self {
            enabled: false,
            min_pending_expert_transfers: GPU_EXECUTION_ADAPTIVE_MIN_PENDING_EXPERT_TRANSFERS,
            max_pending_expert_transfers: GPU_EXECUTION_ADAPTIVE_MAX_PENDING_EXPERT_TRANSFERS,
        }
    }
}

impl AdaptiveResidencyPolicy {
    pub fn validate(&self) -> Result<(), String> {
        if self.min_pending_expert_transfers == 0 {
            return Err(
                "adaptive_residency.min_pending_expert_transfers must be in 1..=64".to_string(),
            );
        }
        if self.max_pending_expert_transfers == 0
            || self.max_pending_expert_transfers
                > GPU_EXECUTION_ADAPTIVE_HARD_MAX_PENDING_EXPERT_TRANSFERS
        {
            return Err(
                "adaptive_residency.max_pending_expert_transfers must be in 1..=64".to_string(),
            );
        }
        if self.min_pending_expert_transfers > self.max_pending_expert_transfers {
            return Err(
                "adaptive_residency.min_pending_expert_transfers must not exceed max_pending_expert_transfers"
                    .to_string(),
            );
        }
        Ok(())
    }

    pub fn describe(&self) -> String {
        if self.enabled {
            format!(
                "enabled pending bounds {}..={}",
                self.min_pending_expert_transfers, self.max_pending_expert_transfers
            )
        } else {
            "disabled (static policy)".to_string()
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GpuExecutionPolicy {
    /// Device headroom kept free beyond the admitted projection.
    pub safety_headroom_bytes: u64,
    /// RAMforge device-budget allowance for callback-scoped routed experts
    /// (`DeviceModelExternalResidency` strategy).
    pub expert_device_budget_bytes: u64,
    /// Host-memory shared-budget capacity for reusable host expert segments
    /// (`DeviceModelExternalResidency` strategy).
    pub expert_host_cache_bytes: u64,
    /// Bounded host pinned-staging allowance: provider-owned H2D transfer job
    /// staging for `DeviceModelExternalResidency`, or native MoE reader/direct
    /// I/O staging for `HostResidentMoeCache`.
    pub expert_host_staging_bytes: u64,
    /// Conservative allowance for process/runtime/CUDA/tokenizer host
    /// overhead beyond the model file mapping and explicit budgets.
    pub host_runtime_allowance_bytes: u64,
    /// Conservative GPU compute/graph workspace allowance per context.
    pub context_compute_allowance_bytes: u64,
    /// Maximum provider-owned H2D jobs outstanding for one demand window.
    /// Static pending limit; when `adaptive_residency.enabled` it is the
    /// initial depth and must lie within the explicit adaptive bounds.
    pub max_pending_expert_transfers: u32,
    /// Opt-in bounded runtime selection of provider-async pending depth.
    #[serde(default)]
    pub adaptive_residency: AdaptiveResidencyPolicy,
    /// Require expert residency handling for models with routed experts.
    pub require_expert_residency: bool,
    /// Generic routed-expert residency strategy for GPU-offloaded MoE layers.
    #[serde(default)]
    pub expert_residency_strategy: GpuExpertResidencyStrategy,
    /// Native device MoE cache budget for host-resident routed experts
    /// (`HostResidentMoeCache` strategy). Counted as device context memory.
    #[serde(default = "default_moe_cache_bytes")]
    pub moe_cache_bytes: u64,
    /// Opt-in automatic MoE cache budget sizing for `HostResidentMoeCache`.
    /// Admission uses the minimum geometry-derived shared-slot floor for
    /// partial device placement, and with `layer_selection_mode=Auto` may
    /// balance full GPU layers against a one-token routed-expert working-set
    /// cache by keeping lower device layers' non-expert tensors on host while
    /// their routed experts use the native MoE cache. Full device placement
    /// retains the conservative routed-layer and batch-slot floor.
    #[serde(default)]
    pub moe_cache_bytes_auto: bool,
    /// Balance policy for automatic host-resident MoE cache placement.
    /// `balanced` preserves FC-ASYNC-12's half-non-expert device floor;
    /// `working-set-first` is opt-in and may trade additional MoE-only layers
    /// for completing the one-token working-set cache target within a hard
    /// 25% non-expert device-byte floor.
    #[serde(default)]
    pub moe_cache_priority: GpuMoeCachePriority,
    /// Share (`0.0..=1.0`) of native MoE cache misses computed on CPU instead
    /// of uploaded to the device. `0.0` uploads every miss.
    #[serde(default)]
    pub moe_cache_cpu_share: f32,
    /// Whether the resolved GPU layer count came from explicit caller input or
    /// RAMforge automatic device-memory admission. Configuration only; never
    /// used to infer effective native placement.
    #[serde(default)]
    pub layer_selection_mode: GpuLayerSelectionMode,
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
            adaptive_residency: AdaptiveResidencyPolicy::default(),
            require_expert_residency: true,
            expert_residency_strategy: GpuExpertResidencyStrategy::HostResidentMoeCache,
            moe_cache_bytes: GPU_EXECUTION_DEFAULT_MOE_CACHE_BYTES,
            moe_cache_bytes_auto: false,
            moe_cache_priority: GpuMoeCachePriority::Balanced,
            moe_cache_cpu_share: GPU_EXECUTION_DEFAULT_MOE_CACHE_CPU_SHARE,
            layer_selection_mode: GpuLayerSelectionMode::Explicit,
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
        self.adaptive_residency.validate()?;
        if self.adaptive_residency.enabled {
            if !self.require_expert_residency
                || self.expert_residency_strategy
                    != GpuExpertResidencyStrategy::DeviceModelExternalResidency
            {
                return Err(
                    "adaptive_residency requires require_expert_residency with the device-model-external-residency strategy (provider async pending transfers)"
                        .to_string(),
                );
            }
            if self.max_pending_expert_transfers
                < self.adaptive_residency.min_pending_expert_transfers
                || self.max_pending_expert_transfers
                    > self.adaptive_residency.max_pending_expert_transfers
            {
                return Err(format!(
                    "adaptive_residency enabled: static max_pending_expert_transfers {} must lie within adaptive bounds {}..={}",
                    self.max_pending_expert_transfers,
                    self.adaptive_residency.min_pending_expert_transfers,
                    self.adaptive_residency.max_pending_expert_transfers
                ));
            }
        }
        if !self.moe_cache_cpu_share.is_finite() || !(0.0..=1.0).contains(&self.moe_cache_cpu_share)
        {
            return Err(format!(
                "moe_cache_cpu_share must be finite and in 0.0..=1.0; got {}",
                self.moe_cache_cpu_share
            ));
        }
        if self.moe_cache_cpu_share != 0.0 && self.moe_cache_bytes == 0 {
            return Err("moe_cache_cpu_share requires moe_cache_bytes > 0".to_string());
        }
        if self.moe_cache_bytes_auto
            && (!self.require_expert_residency
                || self.expert_residency_strategy
                    != GpuExpertResidencyStrategy::HostResidentMoeCache)
        {
            return Err(
                "moe_cache_bytes_auto requires require_expert_residency with the host-resident-moe-cache strategy"
                    .to_string(),
            );
        }
        if self.moe_cache_priority == GpuMoeCachePriority::WorkingSetFirst
            && (!self.require_expert_residency
                || self.expert_residency_strategy
                    != GpuExpertResidencyStrategy::HostResidentMoeCache
                || !self.moe_cache_bytes_auto
                || self.layer_selection_mode != GpuLayerSelectionMode::Auto)
        {
            return Err(
                "moe_cache_priority working-set-first requires require_expert_residency with host-resident-moe-cache, automatic MoE cache sizing, and --gpu-auto-layers (no explicit --gpu-moe-cache-mib or --gpu-layers)"
                    .to_string(),
            );
        }
        if self.require_expert_residency {
            if self.expert_host_staging_bytes == 0 {
                return Err(
                    "expert_host_staging_bytes must be non-zero when expert residency is required (provider staging or native MoE reader staging allowance)"
                        .to_string(),
                );
            }
            match self.expert_residency_strategy {
                GpuExpertResidencyStrategy::HostResidentMoeCache => {
                    if self.moe_cache_bytes == 0 {
                        return Err(
                            "moe_cache_bytes must be non-zero when the host-resident native MoE cache strategy is required"
                                .to_string(),
                        );
                    }
                }
                GpuExpertResidencyStrategy::DeviceModelExternalResidency => {
                    if self.expert_device_budget_bytes == 0 {
                        return Err(
                            "expert_device_budget_bytes must be non-zero when the external-device expert residency strategy is required"
                                .to_string(),
                        );
                    }
                    if self.expert_host_cache_bytes == 0 {
                        return Err(
                            "expert_host_cache_bytes must be non-zero when the external-device expert residency strategy is required"
                                .to_string(),
                        );
                    }
                }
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
    /// Per-tensor aligned bytes of routed expert tensors in this layer.
    pub routed_expert_aligned_bytes: u64,
    /// Sum of per-expert slices across all routed tensors in this layer.
    pub per_expert_slice_bytes: Option<u64>,
    /// Native MoE-cache layout group for this layer's routed-expert
    /// tensors, when the layer is routed.
    #[serde(default)]
    pub routed_expert_layout_id: Option<u32>,
}

/// Distinct routed-expert layout group shared by the native MoE cache.
/// Native allocates one shared slot bank per device/layout group and splits
/// the configured cache budget across groups by host expert bytes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuRoutedExpertLayoutGroup {
    pub layout_id: u32,
    pub layer_count: u32,
    pub expert_slice_bytes: u64,
    pub routed_expert_bytes: u64,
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
    /// Distinct routed-expert layout groups used by the native MoE cache.
    #[serde(default)]
    pub routed_expert_layout_groups: Vec<GpuRoutedExpertLayoutGroup>,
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
    pub routed_expert_aligned_bytes: u64,
    /// True when this native device layer keeps all non-expert tensors on the
    /// host so only its routed experts use the GPU MoE cache.
    #[serde(default)]
    pub moe_only: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuOffloadProjection {
    pub requested_gpu_layers: u32,
    pub total_model_layers: u32,
    pub offloaded_transformer_layers: Vec<u32>,
    pub output_layer_on_gpu: bool,
    pub offloaded_model_bytes: u64,
    pub offloaded_routed_expert_bytes: u64,
    pub offloaded_routed_expert_aligned_bytes: u64,
    pub offloaded_layers: Vec<GpuOffloadedLayerAccount>,
    /// Native device layers whose non-expert tensors remain on the host.
    #[serde(default)]
    pub moe_only_transformer_layers: Vec<u32>,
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
    MoeCacheBudgetTooSmall,
    PrefillBatchAboveMoeCacheLimit,
    NativePlacementMismatch,
    HostResidentExpertMismatch,
    NativeMemoryExceedsAdmission,
    DynamicExpertSetupFailed,
    PolicyConflict,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuExecutionRejection {
    pub code: GpuExecutionRejectionCode,
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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
    /// Full model metadata-derived context/state estimate (both placements).
    pub projected_context_state_bytes: u64,
    /// Portion of the state estimate charged to device admission.
    #[serde(default)]
    pub projected_device_context_state_bytes: u64,
    /// Portion of the state estimate charged to host admission.
    #[serde(default)]
    pub projected_host_context_state_bytes: u64,
    /// How `projected_context_state_bytes` was placed.
    #[serde(default)]
    pub context_state_placement: GpuContextStatePlacement,
    /// Effective device compute-scratch allowance. For hybrid layer-split
    /// accounting this is raised to at least the device-resident context
    /// state so context-scaled scratch is not under-billed.
    pub projected_compute_bytes: u64,
    /// Conservative prompt-prefill batch/ubatch bound derived from the
    /// native MoE cache policy and expert geometry (across routed-expert
    /// layout groups). `None` when not applicable.
    #[serde(default)]
    pub max_prefill_ubatch_tokens: Option<u32>,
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
    #[serde(default)]
    pub adaptive_residency: AdaptiveResidencyPolicy,
    pub require_expert_residency: bool,
    #[serde(default)]
    pub expert_residency_strategy: GpuExpertResidencyStrategy,
    #[serde(default)]
    pub projected_model_bytes_before_host_residency: u64,
    #[serde(default)]
    pub host_resident_routed_expert_bytes: u64,
    #[serde(default)]
    pub host_resident_routed_layer_count: u32,
    #[serde(default)]
    pub projected_moe_cache_bytes: u64,
    #[serde(default)]
    pub moe_cache_required_bytes: u64,
    /// True when admission derived `projected_moe_cache_bytes` from geometry
    /// and batch requirements rather than copying `policy.moe_cache_bytes`.
    #[serde(default)]
    pub moe_cache_bytes_auto: bool,
    /// True when automatic admission selected a decode working-set cache
    /// target (balancing full GPU layers against cached routed experts).
    #[serde(default)]
    pub moe_cache_retention_target: bool,
    /// Cache-placement priority requested for automatic host-resident MoE
    /// cache placement.
    #[serde(default)]
    pub moe_cache_priority: GpuMoeCachePriority,
    /// True when an automatic retention target was selected and the admitted
    /// cache budget completed that one-token working-set target.
    #[serde(default)]
    pub moe_cache_retention_target_completed: bool,
    /// Observed policy decision input: non-expert device-eligible bytes kept
    /// on device relative to all model non-expert device-eligible bytes
    /// (basis points). Zero when no retention target was selected.
    #[serde(default)]
    pub moe_cache_nonexpert_device_fraction_bps: u32,
    #[serde(default)]
    pub moe_cache_cpu_share: f32,
    /// Native device layers whose non-expert tensors remain on the host.
    #[serde(default)]
    pub moe_only_transformer_layers: Vec<u32>,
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

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GpuLayerSelection {
    pub schema_version: u32,
    pub gpu_layers: u32,
    pub admission: GpuExecutionAdmissionDecision,
    pub rejected_higher_layer_counts: Vec<(u32, GpuExecutionRejectionCode)>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuHostResidentExpertResidencyReport {
    pub schema_version: u32,
    pub offloaded_routed_layers: Vec<u32>,
    pub tensor_count: u32,
    pub tensor_bytes: u64,
    pub all_host_resident: bool,
    pub all_file_backed: bool,
    pub all_not_cuda_device: bool,
    pub verified: bool,
    pub detail: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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
    #[serde(default)]
    pub observed_gpu_host_context_bytes: u64,
    pub admitted_projected_device_bytes: u64,
    pub within_admission: Option<bool>,
    #[serde(default)]
    pub expert_residency_strategy: Option<GpuExpertResidencyStrategy>,
    #[serde(default)]
    pub native_moe_cache_configured_bytes: u64,
    #[serde(default)]
    pub host_resident_routed_expert_bytes: u64,
    #[serde(default)]
    pub host_resident_experts: Option<GpuHostResidentExpertResidencyReport>,
    #[serde(default)]
    pub moe_only_transformer_layers: Vec<u32>,
    #[serde(default)]
    pub moe_only_host_tensor_count: u32,
    #[serde(default)]
    pub moe_only_host_tensor_bytes: u64,
    #[serde(default)]
    pub moe_only_host_tensors_verified: Option<bool>,
    pub dynamic_expert_stats: Option<serde_json::Value>,
    #[serde(default)]
    pub dynamic_expert_callback_uploads: Option<serde_json::Value>,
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

    type LayerAccumulator = (u32, u64, u64, u32, u64, u64, Option<u64>);
    let mut layer_acc: BTreeMap<u32, LayerAccumulator> = BTreeMap::new();
    for layer in 0..transformer_layers {
        layer_acc.insert(layer, (0, 0, 0, 0, 0, 0, Some(0)));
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
                entry.5 = entry.5.saturating_add(aligned);
                entry.6 = entry
                    .6
                    .and_then(|acc| acc.checked_add(geometry.per_expert_bytes));
                max_tensor_slice = max_tensor_slice.max(geometry.per_expert_bytes);
            }
        } else if !tensor.name.starts_with("token_embd.") {
            output_bytes = output_bytes.saturating_add(bytes);
            output_aligned = output_aligned.saturating_add(aligned);
            output_count = output_count.saturating_add(1);
        }
    }

    // Native MoE cache groups layers by expert-tensor layout and allocates a
    // separate shared slot bank per group. Derive the layout signature from
    // the routed tensor types/shapes/suffixes already validated above.
    let mut routed_layout_sigs: BTreeMap<u32, BTreeSet<String>> = BTreeMap::new();
    for tensor in &model.tensors {
        if !tensor.name.ends_with("_exps.weight") {
            continue;
        }
        let Some(layer) = layer_from_tensor_name(&tensor.name) else {
            continue;
        };
        let prefix = format!("blk.{layer}.");
        let suffix = tensor.name.strip_prefix(&prefix).unwrap_or(&tensor.name);
        routed_layout_sigs.entry(layer).or_default().insert(format!(
            "{suffix}|{}|{:?}|{}",
            tensor.ggml_type.name(),
            tensor.dimensions,
            tensor.byte_length.unwrap_or(0)
        ));
    }
    let mut layout_ids: BTreeMap<Vec<String>, u32> = BTreeMap::new();
    let mut layer_layout_ids: BTreeMap<u32, u32> = BTreeMap::new();
    for (layer, signatures) in &routed_layout_sigs {
        let key: Vec<String> = signatures.iter().cloned().collect();
        let next_id = u32::try_from(layout_ids.len()).unwrap_or(u32::MAX);
        let layout_id = *layout_ids.entry(key).or_insert(next_id);
        layer_layout_ids.insert(*layer, layout_id);
    }

    let mut layers = Vec::with_capacity(transformer_layers as usize);
    for layer in 0..transformer_layers {
        let (
            tensor_count,
            tensor_bytes,
            aligned_bytes,
            routed_count,
            routed_bytes,
            routed_aligned_bytes,
            per_expert,
        ) = layer_acc.remove(&layer).unwrap_or((0, 0, 0, 0, 0, 0, None));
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
            routed_expert_aligned_bytes: routed_aligned_bytes,
            per_expert_slice_bytes: per_expert,
            routed_expert_layout_id: layer_layout_ids.get(&layer).copied(),
        });
    }
    if layers.iter().any(|layer| layer.tensor_count == 0) {
        return Err("one or more transformer layers have no tensors in the model".to_string());
    }

    let mut group_acc: BTreeMap<u32, (u32, u64, u64)> = BTreeMap::new();
    for layer in &layers {
        let Some(layout_id) = layer.routed_expert_layout_id else {
            continue;
        };
        let entry = group_acc.entry(layout_id).or_insert((0, 0, 0));
        entry.0 = entry.0.saturating_add(1);
        entry.1 = entry.1.max(layer.per_expert_slice_bytes.unwrap_or(0));
        entry.2 = entry.2.saturating_add(layer.routed_expert_bytes);
    }
    let routed_expert_layout_groups: Vec<GpuRoutedExpertLayoutGroup> = group_acc
        .into_iter()
        .map(
            |(layout_id, (layer_count, expert_slice_bytes, routed_expert_bytes))| {
                GpuRoutedExpertLayoutGroup {
                    layout_id,
                    layer_count,
                    expert_slice_bytes,
                    routed_expert_bytes,
                }
            },
        )
        .collect();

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
        routed_expert_layout_groups,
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
    project_gpu_offload_with_moe_only(geometry, requested_gpu_layers, &[])
}

/// Project a device split where `moe_only_transformer_layers` are assigned to
/// the native device suffix (so their routed experts use the native GPU MoE
/// cache and their state follows the native device assignment) while their
/// non-expert tensors remain host-file-backed.
pub fn project_gpu_offload_with_moe_only(
    geometry: &GpuModelGeometry,
    requested_gpu_layers: u32,
    moe_only_transformer_layers: &[u32],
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
    let moe_only_set: BTreeSet<u32> = moe_only_transformer_layers.iter().copied().collect();
    for layer in &moe_only_set {
        if !offloaded_transformer_layers.contains(layer) {
            return Err(format!(
                "moe-only layer {layer} is not part of the offloaded transformer layers {:?}",
                offloaded_transformer_layers
            ));
        }
    }
    let output_layer_on_gpu = true;
    let mut offloaded_layers = Vec::new();
    let mut model_bytes = 0u64;
    let mut routed_bytes = 0u64;
    let mut routed_aligned_bytes = 0u64;
    let mut resolved_moe_only = Vec::new();
    for layer_index in &offloaded_transformer_layers {
        let layer = geometry
            .layers
            .iter()
            .find(|layer| layer.layer == *layer_index)
            .ok_or_else(|| format!("layer {layer_index} missing from model geometry"))?;
        let moe_only = moe_only_set.contains(layer_index);
        if moe_only {
            resolved_moe_only.push(*layer_index);
        }
        // Routed-expert bytes are subtracted after projection as host-resident
        // expert bytes. For a MoE-only layer only routed-expert aligned bytes
        // and the conservative per-layer overhead remain in the projected
        // device model; its non-expert tensors stay host-file-backed.
        let admitted = if moe_only {
            layer
                .routed_expert_aligned_bytes
                .saturating_add(GPU_LAYER_OVERHEAD_BYTES)
        } else {
            layer.aligned_bytes.saturating_add(GPU_LAYER_OVERHEAD_BYTES)
        };
        model_bytes = model_bytes.saturating_add(admitted);
        routed_bytes = routed_bytes.saturating_add(layer.routed_expert_bytes);
        routed_aligned_bytes =
            routed_aligned_bytes.saturating_add(layer.routed_expert_aligned_bytes);
        offloaded_layers.push(GpuOffloadedLayerAccount {
            layer: layer.layer,
            is_output_layer: false,
            tensor_count: layer.tensor_count,
            tensor_bytes: layer.tensor_bytes,
            admitted_bytes: admitted,
            routed_expert_tensor_count: layer.routed_expert_tensor_count,
            routed_expert_bytes: layer.routed_expert_bytes,
            routed_expert_aligned_bytes: layer.routed_expert_aligned_bytes,
            moe_only,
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
            routed_expert_aligned_bytes: 0,
            moe_only: false,
        });
    }
    Ok(GpuOffloadProjection {
        requested_gpu_layers,
        total_model_layers: total_layers,
        offloaded_transformer_layers,
        output_layer_on_gpu,
        offloaded_model_bytes: model_bytes,
        offloaded_routed_expert_bytes: routed_bytes,
        offloaded_routed_expert_aligned_bytes: routed_aligned_bytes,
        offloaded_layers,
        moe_only_transformer_layers: resolved_moe_only,
    })
}

fn regex_escape_literal(value: &str) -> String {
    let mut escaped = String::with_capacity(value.len() + 8);
    for ch in value.chars() {
        if matches!(
            ch,
            '\\' | '.' | '+' | '*' | '?' | '(' | ')' | '|' | '[' | ']' | '{' | '}' | '^' | '$'
        ) {
            escaped.push('\\');
        }
        escaped.push(ch);
    }
    escaped
}

/// Routed-expert tensor names belonging to the offloaded transformer layers,
/// derived from validated GGUF descriptor geometry. Order is stable sorted.
pub fn host_resident_expert_tensor_names(
    model: &GgufModel,
    offloaded_transformer_layers: &[u32],
) -> Result<Vec<String>, String> {
    let geometry = gpu_model_geometry(model)?;
    let mut expected_count = 0u32;
    for layer in offloaded_transformer_layers {
        let entry = geometry
            .layers
            .iter()
            .find(|candidate| candidate.layer == *layer)
            .ok_or_else(|| format!("layer {layer} missing from model geometry"))?;
        expected_count = expected_count.saturating_add(entry.routed_expert_tensor_count);
    }
    let mut names = Vec::new();
    for tensor in &model.tensors {
        if !tensor.name.ends_with("_exps.weight") {
            continue;
        }
        let Some(layer) = layer_from_tensor_name(&tensor.name) else {
            continue;
        };
        if offloaded_transformer_layers.contains(&layer) {
            names.push(tensor.name.clone());
        }
    }
    names.sort();
    names.dedup();
    if names.len() as u32 != expected_count {
        return Err(format!(
            "routed expert tensor name discovery found {} tensors but geometry reports {} for offloaded layers {:?}",
            names.len(),
            expected_count,
            offloaded_transformer_layers
        ));
    }
    Ok(names)
}

fn exact_tensor_name_patterns(names: &[String]) -> Vec<String> {
    if names.is_empty() {
        return Vec::new();
    }
    let mut patterns = Vec::new();
    let mut chunk = Vec::new();
    let mut chunk_len = 0usize;
    let flush = |patterns: &mut Vec<String>, chunk: &mut Vec<String>, chunk_len: &mut usize| {
        if chunk.is_empty() {
            return;
        }
        patterns.push(format!("^(?:{})$", chunk.join("|")));
        chunk.clear();
        *chunk_len = 0;
    };
    for name in names {
        let escaped = regex_escape_literal(name);
        if !chunk.is_empty() && chunk_len + escaped.len() + 1 > 3600 {
            flush(&mut patterns, &mut chunk, &mut chunk_len);
        }
        chunk_len += escaped.len() + 1;
        chunk.push(escaped);
    }
    flush(&mut patterns, &mut chunk, &mut chunk_len);
    patterns
}

/// Generic exact-name regex patterns for `tensor_buft_overrides` that keep
/// routed expert tensors of the offloaded layers in host (CPU) memory.
pub fn host_resident_expert_patterns(
    model: &GgufModel,
    offloaded_transformer_layers: &[u32],
) -> Result<Vec<String>, String> {
    let names = host_resident_expert_tensor_names(model, offloaded_transformer_layers)?;
    Ok(exact_tensor_name_patterns(&names))
}

/// Tensor names of non-expert host tensors belonging to MoE-only device
/// layers. These layers stay assigned to the native device so their routed
/// experts use the GPU MoE cache, while their non-expert tensors are kept in
/// host file-backed memory through exact `tensor_buft_overrides`.
pub fn host_moe_only_tensor_names(
    model: &GgufModel,
    moe_only_transformer_layers: &[u32],
) -> Result<Vec<String>, String> {
    if moe_only_transformer_layers.is_empty() {
        return Ok(Vec::new());
    }
    let layer_set: BTreeSet<u32> = moe_only_transformer_layers.iter().copied().collect();
    let mut names = Vec::new();
    for tensor in &model.tensors {
        if tensor.name.ends_with("_exps.weight") {
            continue;
        }
        let Some(layer) = layer_from_tensor_name(&tensor.name) else {
            continue;
        };
        if layer_set.contains(&layer) {
            names.push(tensor.name.clone());
        }
    }
    names.sort();
    names.dedup();
    Ok(names)
}

/// Exact-name regex patterns for the non-expert host tensors of MoE-only
/// device layers.
pub fn host_moe_only_tensor_patterns(
    model: &GgufModel,
    moe_only_transformer_layers: &[u32],
) -> Result<Vec<String>, String> {
    let names = host_moe_only_tensor_names(model, moe_only_transformer_layers)?;
    Ok(exact_tensor_name_patterns(&names))
}

/// Verify post-load native tensor storage proves the offloaded routed expert
/// tensors stayed host-resident and file-backed, not in a CUDA model buffer.
pub fn verify_host_resident_expert_residency(
    storage: &[forge_core::TensorStorageInfo],
    expected_names: &[String],
    offloaded_routed_layers: &[u32],
) -> GpuHostResidentExpertResidencyReport {
    let mut tensor_count = 0u32;
    let mut tensor_bytes = 0u64;
    let mut all_host_resident = true;
    let mut all_file_backed = true;
    let mut all_not_cuda_device = true;
    let mut missing = Vec::new();
    let mut detail = Vec::new();
    for name in expected_names {
        let Some(entry) = storage.iter().find(|entry| &entry.name == name) else {
            missing.push(name.clone());
            all_host_resident = false;
            all_file_backed = false;
            all_not_cuda_device = false;
            continue;
        };
        tensor_count = tensor_count.saturating_add(1);
        tensor_bytes = tensor_bytes.saturating_add(entry.tensor_bytes);
        let buffer_type = entry.buffer_type.to_ascii_lowercase();
        let device_name = entry.device_name.to_ascii_lowercase();
        let cuda_device = buffer_type.contains("cuda") || device_name.contains("cuda");
        if !entry.is_host {
            all_host_resident = false;
            detail.push(format!(
                "tensor '{}' is not host-resident (buffer={} device={})",
                name, entry.buffer_type, entry.device_name
            ));
        }
        if !entry.file_backed {
            all_file_backed = false;
            detail.push(format!(
                "tensor '{}' is not file-backed (buffer={} device={})",
                name, entry.buffer_type, entry.device_name
            ));
        }
        if cuda_device {
            all_not_cuda_device = false;
            detail.push(format!(
                "tensor '{}' still uses a CUDA buffer/device ({}/{})",
                name, entry.buffer_type, entry.device_name
            ));
        }
    }
    if !missing.is_empty() {
        detail.push(format!(
            "{} expected host-resident routed expert tensors are missing from native storage: {:?}",
            missing.len(),
            missing
        ));
    }
    if expected_names.is_empty() {
        // An empty expected set proves nothing. Callers verifying a routed or
        // MoE-only host placement must supply the concrete tensor names; an
        // empty list is a discovery/configuration failure, never a pass.
        all_host_resident = false;
        all_file_backed = false;
        all_not_cuda_device = false;
        detail.push(
            "expected host-resident tensor list is empty; residency cannot be verified".to_string(),
        );
    }
    let verified = !expected_names.is_empty()
        && expected_names.len() == tensor_count as usize
        && missing.is_empty()
        && all_host_resident
        && all_file_backed
        && all_not_cuda_device;
    detail.insert(
        0,
        format!(
            "host-resident routed expert verification: tensors={} expected={} bytes={} host={} file_backed={} not_cuda_device={} verified={}",
            tensor_count,
            expected_names.len(),
            tensor_bytes,
            all_host_resident,
            all_file_backed,
            all_not_cuda_device,
            verified
        ),
    );
    GpuHostResidentExpertResidencyReport {
        schema_version: GPU_EXECUTION_SCHEMA_VERSION,
        offloaded_routed_layers: offloaded_routed_layers.to_vec(),
        tensor_count,
        tensor_bytes,
        all_host_resident,
        all_file_backed,
        all_not_cuda_device,
        verified,
        detail,
    }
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
            "policy: safety_headroom_bytes={} expert_device_budget_bytes={} expert_host_cache_bytes={} expert_host_staging_bytes={} host_runtime_allowance_bytes={} context_compute_allowance_bytes={} max_pending_expert_transfers={} require_expert_residency={} expert_residency_strategy={} moe_cache_bytes={} moe_cache_cpu_share={} layer_selection_mode={}",
            policy.safety_headroom_bytes,
            policy.expert_device_budget_bytes,
            policy.expert_host_cache_bytes,
            policy.expert_host_staging_bytes,
            policy.host_runtime_allowance_bytes,
            policy.context_compute_allowance_bytes,
            policy.max_pending_expert_transfers,
            policy.require_expert_residency,
            policy.expert_residency_strategy.label(),
            policy.moe_cache_bytes,
            policy.moe_cache_cpu_share,
            policy.layer_selection_mode.label()
        ));
        if policy.adaptive_residency.enabled {
            notes.push(format!(
                "policy adaptive residency: {}; runtime decisions are bounded per window and reported separately from admitted configuration",
                policy.adaptive_residency.describe()
            ));
        }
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
        projected_device_context_state_bytes: 0,
        projected_host_context_state_bytes: 0,
        context_state_placement: GpuContextStatePlacement::FullModelConservative,
        projected_compute_bytes: policy
            .map(|policy| policy.context_compute_allowance_bytes)
            .unwrap_or(0),
        max_prefill_ubatch_tokens: None,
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
        adaptive_residency: policy
            .map(|policy| policy.adaptive_residency)
            .unwrap_or_default(),
        require_expert_residency: policy
            .map(|policy| policy.require_expert_residency)
            .unwrap_or(false),
        expert_residency_strategy: policy
            .map(|policy| policy.expert_residency_strategy)
            .unwrap_or_default(),
        projected_model_bytes_before_host_residency: 0,
        host_resident_routed_expert_bytes: 0,
        host_resident_routed_layer_count: 0,
        projected_moe_cache_bytes: 0,
        moe_cache_required_bytes: 0,
        moe_cache_bytes_auto: policy.is_some_and(|policy| policy.moe_cache_bytes_auto),
        moe_cache_retention_target: false,
        moe_cache_priority: policy
            .map(|policy| policy.moe_cache_priority)
            .unwrap_or_default(),
        moe_cache_retention_target_completed: false,
        moe_cache_nonexpert_device_fraction_bps: 0,
        moe_cache_cpu_share: policy
            .map(|policy| policy.moe_cache_cpu_share)
            .unwrap_or(0.0),
        moe_only_transformer_layers: Vec::new(),
        offloaded_layers: Vec::new(),
        outcome: "rejected".to_string(),
        rejection: Some(GpuExecutionRejection { code, detail }),
        notes,
    }
}

/// Derive a conservative prompt-prefill ubatch bound for the native
/// host-resident MoE cache from the admitted cache budget and metadata-derived
/// expert geometry. The native cache shares its slot bank across the
/// offloaded host-resident routed layers, requires at least one extra bank
/// slot, and accepts a ubatch when each layer's selected experts fit its
/// slots: inside the graph up to 8 tokens, or through the host-side lookup
/// path up to the bounded RAMforge ceiling of 16 tokens. This single-group
/// conservative helper is retained for callers that only have the geometry;
/// admission uses the layout-group-aware bound for the actual projection.
/// Unknown geometry returns zero rather than a guess.
pub fn host_resident_moe_cache_safe_ubatch_tokens(
    policy: &GpuExecutionPolicy,
    geometry: &GpuModelGeometry,
    host_resident_routed_layer_count: u32,
) -> u32 {
    if host_resident_routed_layer_count == 0 {
        return 0;
    }
    let Some(experts_used) = geometry.expert_used_count.filter(|value| *value > 0) else {
        return 0;
    };
    let slot_bytes = geometry.max_layer_per_expert_bytes;
    if slot_bytes == 0 {
        return 0;
    }
    let slot_units = policy.moe_cache_bytes / slot_bytes;
    let slots_lower_bound = slot_units.saturating_sub(HOST_RESIDENT_MOE_CACHE_SLOT_MARGIN);
    if slots_lower_bound == 0 {
        return 0;
    }
    let cap = u64::from(HOST_RESIDENT_MOE_CACHE_MAX_HOST_UBATCH_TOKENS);
    let tokens = if geometry
        .expert_count
        .is_some_and(|count| count > 0 && slots_lower_bound >= u64::from(count))
    {
        cap
    } else {
        (slots_lower_bound / u64::from(experts_used)).min(cap)
    };
    u32::try_from(tokens).unwrap_or(0)
}

/// Group-aware conservative ubatch bound for the configured cache budget and
/// the actual offloaded layout groups. Native splits the cache across layout
/// groups by host expert bytes, so the safe bound is the minimum across groups
/// of the per-group slot lower bound divided by `expert_used` (or the host
/// lookup cap when the group can hold the model's entire expert set).
fn host_resident_moe_cache_safe_ubatch_tokens_for_projection(
    policy: &GpuExecutionPolicy,
    geometry: &GpuModelGeometry,
    projection: &GpuOffloadProjection,
) -> u32 {
    let Some(experts_used) = geometry.expert_used_count.filter(|value| *value > 0) else {
        return 0;
    };
    let groups = match host_resident_offloaded_group_stats(geometry, projection) {
        Ok(groups) if !groups.is_empty() => groups,
        _ => return 0,
    };
    let total_bytes = groups
        .iter()
        .fold(0u64, |acc, (_, bytes, _)| acc.saturating_add(*bytes));
    if total_bytes == 0 {
        return 0;
    }
    let cap = u64::from(HOST_RESIDENT_MOE_CACHE_MAX_HOST_UBATCH_TOKENS);
    let mut bound = cap;
    for (_, bytes, slice_bytes) in groups {
        if slice_bytes == 0 {
            return 0;
        }
        let group_budget = ((u128::from(policy.moe_cache_bytes) * u128::from(bytes))
            / u128::from(total_bytes)) as u64;
        let slot_units = group_budget / slice_bytes;
        let slots_lower_bound = slot_units.saturating_sub(HOST_RESIDENT_MOE_CACHE_SLOT_MARGIN);
        if slots_lower_bound == 0 {
            return 0;
        }
        let tokens = if geometry
            .expert_count
            .is_some_and(|count| count > 0 && slots_lower_bound >= u64::from(count))
        {
            cap
        } else {
            (slots_lower_bound / u64::from(experts_used)).min(cap)
        };
        bound = bound.min(tokens);
    }
    u32::try_from(bound).unwrap_or(0)
}

/// Structural batch/ubatch ceiling before model geometry is known. Geometry
/// admission narrows this further via `host_resident_moe_cache_safe_ubatch_tokens`.
fn structural_gpu_batch_limit(plan: &RuntimePlan, policy: &GpuExecutionPolicy) -> u32 {
    let host_resident_moe = policy.expert_residency_strategy
        == GpuExpertResidencyStrategy::HostResidentMoeCache
        && plan.architecture.as_ref().is_some_and(|architecture| {
            architecture.expert_count.unwrap_or(0) > 1
                && architecture.expert_used_count.unwrap_or(0) > 0
        });
    if host_resident_moe {
        HOST_RESIDENT_MOE_CACHE_MAX_HOST_UBATCH_TOKENS
    } else {
        1
    }
}

/// Offloaded routed-expert layout groups as `(layer_count, weight_bytes, expert_slice_bytes)`.
/// Native allocates one shared slot bank per layout group and splits the cache
/// budget across groups proportionally to host expert bytes.
fn host_resident_offloaded_group_stats(
    geometry: &GpuModelGeometry,
    projection: &GpuOffloadProjection,
) -> Result<Vec<(u32, u64, u64)>, String> {
    let mut group_layers: BTreeMap<u32, u32> = BTreeMap::new();
    let mut group_bytes: BTreeMap<u32, u64> = BTreeMap::new();
    let mut group_slice: BTreeMap<u32, u64> = BTreeMap::new();
    for account in &projection.offloaded_layers {
        if account.is_output_layer || account.routed_expert_tensor_count == 0 {
            continue;
        }
        let layer = geometry
            .layers
            .get(account.layer as usize)
            .ok_or_else(|| format!("offloaded layer {} missing from geometry", account.layer))?;
        let layout_id = layer.routed_expert_layout_id.ok_or_else(|| {
            format!(
                "offloaded routed layer {} has no expert layout group",
                account.layer
            )
        })?;
        *group_layers.entry(layout_id).or_default() += 1;
        let bytes = group_bytes.entry(layout_id).or_default();
        *bytes = bytes.saturating_add(layer.routed_expert_bytes);
        let slice = group_slice.entry(layout_id).or_default();
        *slice = (*slice).max(layer.per_expert_slice_bytes.unwrap_or(0));
    }
    let mut out = Vec::with_capacity(group_layers.len());
    for (layout_id, layers) in group_layers {
        let bytes = group_bytes.get(&layout_id).copied().unwrap_or(0);
        let slice = group_slice.get(&layout_id).copied().unwrap_or(0);
        if bytes == 0 || slice == 0 {
            return Err(format!(
                "MoE cache layout group {layout_id} lacks routed expert bytes or per-expert slice geometry"
            ));
        }
        out.push((layers, bytes, slice));
    }
    Ok(out)
}

/// Worst-case bytes the native shared MoE-cache slot bank needs for one
/// physical micro-batch: at most `min(expert_count, tokens * expert_used)`
/// distinct `(layer, expert)` selections per layer, plus the existing slot
/// safety margin. The native cache shares slots across routed layers and
/// evicts entries from other layers not selected in the current layer plan, so
/// the requirement is per layer, not `routed_layers * expert_used`.
fn host_resident_moe_cache_required_bytes(
    geometry: &GpuModelGeometry,
    projection: &GpuOffloadProjection,
    tokens: u32,
) -> Result<u64, String> {
    let experts = u64::from(geometry.expert_used_count.unwrap_or(0));
    let expert_count = u64::from(geometry.expert_count.unwrap_or(0));
    if experts == 0 || expert_count == 0 || geometry.max_layer_per_expert_bytes == 0 {
        return Err(
            "MoE cache sizing requires positive per-expert slice bytes, expert_count and expert_used_count"
                .to_string(),
        );
    }
    let selected = u64::from(tokens.max(1))
        .checked_mul(experts)
        .ok_or_else(|| "MoE cache selected-expert count overflowed".to_string())?;
    let distinct = geometry
        .expert_count
        .filter(|count| *count > 0)
        .map_or(selected, |count| selected.min(u64::from(count)));
    let slots_required = distinct
        .checked_add(HOST_RESIDENT_MOE_CACHE_SLOT_MARGIN)
        .ok_or_else(|| "MoE cache slot floor overflowed".to_string())?;

    // Native allocates one shared slot bank per routed-expert layout group
    // (for example different quantized expert tensor types) and splits the
    // configured cache budget across groups proportionally to host expert
    // bytes. For a group with n layers, its share of total offloaded expert
    // bytes is n * expert_count * expert_slice_bytes / total; requiring that
    // share to cover slots_required * expert_slice_bytes for every group gives
    // total_budget >= slots_required * total_bytes / (min_group_layers * expert_count).
    let groups = host_resident_offloaded_group_stats(geometry, projection)?;
    if groups.is_empty() {
        return Ok(0);
    }
    let total_routed_bytes = groups
        .iter()
        .fold(0u64, |acc, (_, bytes, _)| acc.saturating_add(*bytes));
    let min_group_layers = groups
        .iter()
        .map(|(layers, _, _)| *layers)
        .min()
        .unwrap_or(0);
    if min_group_layers == 0 {
        return Err("MoE cache layout group has zero offloaded layers".to_string());
    }
    let numerator = slots_required
        .checked_mul(total_routed_bytes)
        .ok_or_else(|| "MoE cache group slot floor overflowed".to_string())?;
    let denominator = u64::from(min_group_layers)
        .checked_mul(expert_count)
        .ok_or_else(|| "MoE cache group slot denominator overflowed".to_string())?;
    if denominator == 0 {
        return Err("MoE cache group slot denominator is zero".to_string());
    }
    Ok(numerator.div_ceil(denominator))
}

/// Cache bytes that retain one token's worst-case routed-expert selection
/// across every offloaded routed layer and layout group, plus the existing
/// slot safety margin. Native shares one slot bank across routed layers, so
/// one token needs `expert_used` slots per routed layer (split across groups
/// in proportion to host expert bytes).
fn host_resident_moe_cache_retention_bytes(
    geometry: &GpuModelGeometry,
    projection: &GpuOffloadProjection,
) -> Result<u64, String> {
    let experts = u64::from(geometry.expert_used_count.unwrap_or(0));
    let expert_count = u64::from(geometry.expert_count.unwrap_or(0));
    if experts == 0 || expert_count == 0 || geometry.max_layer_per_expert_bytes == 0 {
        return Err(
            "MoE cache retention sizing requires positive per-expert slice bytes, expert_count and expert_used_count"
                .to_string(),
        );
    }
    let groups = host_resident_offloaded_group_stats(geometry, projection)?;
    if groups.is_empty() {
        return Ok(0);
    }
    let total_routed_bytes = groups
        .iter()
        .fold(0u64, |acc, (_, bytes, _)| acc.saturating_add(*bytes));
    // Native splits the configured budget across layout groups in proportion
    // to each group's host routed-expert bytes. For every group, one token's
    // working set needs `layers * expert_used + margin` slots, and the group's
    // proportional share must cover `slots * slice_bytes`. Solve each group's
    // requirement for the total budget and take the maximum.
    let mut required_bytes = 0u64;
    for (layers, bytes, slice_bytes) in groups {
        let layer_slots = u64::from(layers)
            .checked_mul(experts)
            .ok_or_else(|| "MoE cache retention slots overflowed".to_string())?;
        let slots = layer_slots
            .checked_add(HOST_RESIDENT_MOE_CACHE_SLOT_MARGIN)
            .ok_or_else(|| "MoE cache retention slots overflowed".to_string())?;
        let group_share = slots
            .checked_mul(slice_bytes)
            .ok_or_else(|| "MoE cache retention group share overflowed".to_string())?;
        // The proportional-share solve multiplies by total routed bytes;
        // perform it in u128 so realistic MoE models (tens of GiB total
        // routed bytes) do not overflow u64 before dividing by group bytes.
        let numerator = u128::from(group_share).saturating_mul(u128::from(total_routed_bytes));
        let group_required_u128 = numerator.div_ceil(u128::from(bytes));
        let group_required = u64::try_from(group_required_u128)
            .map_err(|_| "MoE cache retention workspace overflowed".to_string())?;
        required_bytes = required_bytes.max(group_required);
    }
    Ok(required_bytes)
}

/// Projected GPU model bytes for a layout with native device layers starting
/// at `device_start` and full-GPU non-expert layers starting at
/// `full_gpu_start`. Layers in `device_start..full_gpu_start` are MoE-only
/// (only routed experts use the device cache; non-expert tensors stay host).
fn projected_model_bytes_for_gpu_layout(
    geometry: &GpuModelGeometry,
    device_start: u32,
    full_gpu_start: u32,
) -> u64 {
    let mut bytes = geometry
        .output_layer_aligned_bytes
        .saturating_add(GPU_LAYER_OVERHEAD_BYTES);
    for layer in &geometry.layers {
        if layer.layer < device_start {
            continue;
        }
        if layer.layer >= full_gpu_start {
            bytes = bytes
                .saturating_add(
                    layer
                        .aligned_bytes
                        .saturating_sub(layer.routed_expert_aligned_bytes),
                )
                .saturating_add(GPU_LAYER_OVERHEAD_BYTES);
        } else {
            bytes = bytes.saturating_add(GPU_LAYER_OVERHEAD_BYTES);
        }
    }
    bytes
}

struct BalancedMoePlacement {
    projection: GpuOffloadProjection,
    cache_bytes: u64,
    full_gpu_start: u32,
}

/// Resolve the auto placement that balances full GPU layers against a native
/// MoE cache sized to retain one token's routed-expert working set. Device
/// layers below `full_gpu_start` stay assigned to the native device for the
/// MoE cache, while their non-expert tensors remain on the host. The full GPU
/// layer count is reduced only while at least half of the model's eligible
/// non-expert device bytes remain on the device, preventing an auto placement
/// from moving most compute to the CPU on a low-memory host.
fn resolve_balanced_host_resident_moe_placement(
    model: &GgufModel,
    plan: &RuntimePlan,
    policy: &GpuExecutionPolicy,
    geometry: &GpuModelGeometry,
    projection_device: &GpuOffloadProjection,
    device_memory: Option<&GpuDeviceMemoryObservation>,
    host_available_bytes: Option<u64>,
) -> Option<BalancedMoePlacement> {
    if policy.expert_residency_strategy != GpuExpertResidencyStrategy::HostResidentMoeCache
        || !policy.moe_cache_bytes_auto
        || policy.layer_selection_mode != GpuLayerSelectionMode::Auto
        || geometry.routed_layer_count == 0
    {
        return None;
    }
    let memory = device_memory?;
    if memory.free_bytes == 0 {
        return None;
    }
    let _host_available = host_available_bytes?;
    let device_start = *projection_device.offloaded_transformer_layers.first()?;
    let earliest_routed = geometry
        .layers
        .iter()
        .filter(|layer| layer.routed_expert_tensor_count > 0)
        .map(|layer| layer.layer)
        .min()?;
    if device_start < earliest_routed {
        return None;
    }
    let mut requirements = model_requirements(
        model,
        ModelRequirementConfig {
            context_tokens: plan.effective.context_tokens,
            batch_tokens: plan.effective.batch_tokens,
            kv_bytes_per_element: 2,
        },
    );
    let kv_type_k = crate::context_config::KvCacheType::parse(&plan.effective.kv_type_k).ok()?;
    let kv_type_v = crate::context_config::KvCacheType::parse(&plan.effective.kv_type_v).ok()?;
    requirements
        .apply_kv_cache_types(kv_type_k, kv_type_v)
        .ok()?;
    let context_state_bytes = requirements.kv_cache_bytes.bytes.or_else(|| {
        requirements
            .state_breakdown
            .as_ref()
            .map(|state| state.total_state_bytes)
    })?;
    let mut device_state_bytes = context_state_bytes;
    let mut compute_allowance_bytes = policy.context_compute_allowance_bytes;
    match hybrid_state_placement_split(&requirements, plan, projection_device, kv_type_k, kv_type_v)
    {
        Ok(Some(split)) => {
            if split.total_state_bytes != context_state_bytes {
                return None;
            }
            device_state_bytes = split.device_state_bytes;
            compute_allowance_bytes = policy
                .context_compute_allowance_bytes
                .max(split.device_state_bytes);
        }
        Ok(None) => {}
        Err(_) => return None,
    }
    let tokens = plan
        .effective
        .batch_tokens
        .max(plan.effective.ubatch_tokens);
    let floor_bytes =
        host_resident_moe_cache_required_bytes(geometry, projection_device, tokens).ok()?;
    let retention_bytes =
        host_resident_moe_cache_retention_bytes(geometry, projection_device).ok()?;
    let target_cache_bytes = retention_bytes.max(floor_bytes);
    let total_nonexpert_bytes = projected_model_bytes_for_gpu_layout(geometry, 0, 0);

    // Preserve the existing full-device-placement behavior when it already fits.
    if projection_device.offloaded_transformer_layers.len() == geometry.transformer_layers as usize
    {
        let old_model_bytes = projected_model_bytes_for_gpu_layout(geometry, 0, 0);
        let old_cache_bytes =
            resolve_moe_cache_bytes(policy, geometry, projection_device, plan).ok()?;
        let old_total = old_model_bytes
            .saturating_add(device_state_bytes)
            .saturating_add(compute_allowance_bytes)
            .saturating_add(old_cache_bytes)
            .saturating_add(policy.safety_headroom_bytes);
        if old_total <= memory.free_bytes {
            return None;
        }
    }

    // Largest full-GPU start that keeps at least the policy's minimum share
    // of the model's eligible non-expert device bytes on the device. Balanced
    // preserves the FC-ASYNC-12 50% floor exactly; working-set-first relaxes
    // it to the explicit hard 25% floor so a small number of additional
    // MoE-only layers can complete the one-token working-set cache target.
    let min_nonexpert_bps = match policy.moe_cache_priority {
        GpuMoeCachePriority::Balanced => 5_000u32,
        GpuMoeCachePriority::WorkingSetFirst => GPU_EXECUTION_WORKING_SET_FIRST_MIN_NON_EXPERT_BPS,
    };
    let mut full_start_half_max = None;
    for full_start in device_start..=geometry.transformer_layers {
        let model_bytes = projected_model_bytes_for_gpu_layout(geometry, device_start, full_start);
        if u128::from(model_bytes).saturating_mul(10_000)
            >= u128::from(total_nonexpert_bytes).saturating_mul(u128::from(min_nonexpert_bps))
        {
            full_start_half_max = Some(full_start);
        }
    }
    let full_start_max = full_start_half_max?;

    // Prefer the most full GPU layers (smallest full_start) that can hold the
    // one-token working-set cache target. If that target does not fit even at
    // the maximum allowed CPU trade-off, use the largest allowed cache that
    // still satisfies the admission floor.
    let mut chosen: Option<(u32, u64)> = None;
    for full_start in device_start..=full_start_max {
        let model_bytes = projected_model_bytes_for_gpu_layout(geometry, device_start, full_start);
        let base = model_bytes
            .saturating_add(device_state_bytes)
            .saturating_add(compute_allowance_bytes)
            .saturating_add(policy.safety_headroom_bytes);
        if base > memory.free_bytes {
            continue;
        }
        let available = memory.free_bytes.saturating_sub(base);
        if available >= target_cache_bytes {
            chosen = Some((full_start, target_cache_bytes));
            break;
        }
    }
    if chosen.is_none() {
        let model_bytes =
            projected_model_bytes_for_gpu_layout(geometry, device_start, full_start_max);
        let base = model_bytes
            .saturating_add(device_state_bytes)
            .saturating_add(compute_allowance_bytes)
            .saturating_add(policy.safety_headroom_bytes);
        if base <= memory.free_bytes {
            let available = memory.free_bytes.saturating_sub(base);
            if available >= floor_bytes {
                chosen = Some((full_start_max, available.min(target_cache_bytes)));
            }
        }
    }
    let (full_gpu_start, cache_bytes) = chosen?;
    if full_gpu_start == device_start {
        // No non-expert layer needs host offload; keep the existing partial
        // placement contract and cache floor unchanged.
        return None;
    }
    let moe_only: Vec<u32> = (device_start..full_gpu_start).collect();
    let projection =
        project_gpu_offload_with_moe_only(geometry, plan.effective.gpu_layers, &moe_only).ok()?;
    let expected_model =
        projected_model_bytes_for_gpu_layout(geometry, device_start, full_gpu_start);
    if projection
        .offloaded_model_bytes
        .saturating_sub(projection.offloaded_routed_expert_aligned_bytes)
        != expected_model
    {
        return None;
    }
    Some(BalancedMoePlacement {
        projection,
        cache_bytes,
        full_gpu_start,
    })
}

/// Resolve the effective MoE cache budget for host-resident admission.
///
/// Explicit policy budgets are used unchanged. With auto sizing enabled, a
/// partial device placement (one or more transformer/output layers remain on
/// the host) uses the worst-case per-layer shared-slot requirement for the
/// planned batch/ubatch tokens:
/// `(min(expert_count, tokens * expert_used) + slot_margin) * slot_bytes`,
/// distributed across routed-expert layout groups. Native shares its slot bank
/// across routed layers and may evict other layers' entries, so a single
/// layer's worst-case selection is the conservative capacity floor; routed
/// layer counts do not multiply the partial-placement floor. Choosing the
/// minimum budget that satisfies this floor lets automatic layer selection fit
/// the largest device-resident placement allowed by actual free device memory.
///
/// When every transformer layer and the output layer fit on the device, there
/// are no further layers to gain by shrinking the cache. Auto sizing then
/// retains the conservative routed-layer and batch-slot floor as a cache
/// retention budget (preserving the FC-ASYNC-10 behavior for full placements)
/// so cross-layer expert reuse is not unnecessarily discarded.
fn resolve_moe_cache_bytes(
    policy: &GpuExecutionPolicy,
    geometry: &GpuModelGeometry,
    projection: &GpuOffloadProjection,
    plan: &RuntimePlan,
) -> Result<u64, String> {
    if !policy.moe_cache_bytes_auto {
        return Ok(policy.moe_cache_bytes);
    }
    let routed_layers = projection
        .offloaded_layers
        .iter()
        .filter(|layer| !layer.is_output_layer && layer.routed_expert_tensor_count > 0)
        .count() as u64;
    if routed_layers == 0 {
        return Ok(policy.moe_cache_bytes);
    }
    let tokens = plan
        .effective
        .batch_tokens
        .max(plan.effective.ubatch_tokens);
    let per_layer_floor = host_resident_moe_cache_required_bytes(geometry, projection, tokens)?;
    let full_device_placement = projection.offloaded_transformer_layers.len()
        == geometry.transformer_layers as usize
        && projection.output_layer_on_gpu;
    if !full_device_placement {
        return Ok(per_layer_floor);
    }
    let experts = u64::from(geometry.expert_used_count.unwrap_or(0));
    let slot_bytes = geometry.max_layer_per_expert_bytes;
    if experts == 0 || slot_bytes == 0 {
        return Err(
            "auto MoE cache sizing requires positive per-expert slice bytes and expert_used_count"
                .to_string(),
        );
    }
    let routed_floor = routed_layers
        .checked_mul(experts)
        .and_then(|slots| slots.checked_mul(slot_bytes))
        .ok_or_else(|| "auto MoE cache routed-layer floor overflowed".to_string())?;
    let batch_floor = u64::from(tokens.max(1))
        .checked_mul(experts)
        .and_then(|slots| slots.checked_add(HOST_RESIDENT_MOE_CACHE_SLOT_MARGIN))
        .and_then(|slots| slots.checked_mul(slot_bytes))
        .ok_or_else(|| "auto MoE cache batch slot floor overflowed".to_string())?;
    Ok(per_layer_floor.max(routed_floor).max(batch_floor))
}

fn hybrid_state_placement_split(
    requirements: &crate::model_requirements::ModelRequirements,
    plan: &RuntimePlan,
    projection: &GpuOffloadProjection,
    kv_type_k: crate::context_config::KvCacheType,
    kv_type_v: crate::context_config::KvCacheType,
) -> Result<Option<crate::kv_intel::architecture::HybridStatePlacementSplit>, String> {
    let Some(architecture_info) = requirements.architecture_info.as_ref() else {
        return Ok(None);
    };
    let layout = crate::kv_intel::architecture::KvArchitecture::from_architecture(
        architecture_info,
        requirements.model_fingerprint.clone(),
    )?;
    layout.estimate_hybrid_state_placement(
        kv_type_k,
        kv_type_v,
        u64::from(plan.effective.context_tokens),
        1,
        crate::kv_intel::architecture::KvSequenceMode::PerSequence,
        &projection.offloaded_transformer_layers,
    )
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
    let projection_device = match project_gpu_offload(&geometry, plan.effective.gpu_layers) {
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
    let balanced_placement = resolve_balanced_host_resident_moe_placement(
        model,
        plan,
        policy,
        &geometry,
        &projection_device,
        device_memory,
        host_available_bytes,
    );
    let (projection, balanced_cache_bytes, balanced_full_gpu_start, moe_cache_retention_target) =
        match balanced_placement {
            Some(balanced) => (
                balanced.projection,
                Some(balanced.cache_bytes),
                Some(balanced.full_gpu_start),
                true,
            ),
            None => (projection_device, None, None, false),
        };
    let auto_policy;
    let policy = if policy.moe_cache_bytes_auto {
        let bytes = if let Some(bytes) = balanced_cache_bytes {
            bytes
        } else {
            match resolve_moe_cache_bytes(policy, &geometry, &projection, plan) {
                Ok(bytes) => bytes,
                Err(error) => {
                    return rejected_decision(
                        plan,
                        Some(&geometry),
                        Some(policy),
                        device_memory,
                        host_available_bytes,
                        GpuExecutionRejectionCode::InvalidModelGeometry,
                        error,
                    )
                }
            }
        };
        auto_policy = {
            let mut resolved = policy.clone();
            resolved.moe_cache_bytes = bytes;
            resolved
        };
        &auto_policy
    } else {
        policy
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
    let strategy = policy.expert_residency_strategy;
    let host_resident = strategy == GpuExpertResidencyStrategy::HostResidentMoeCache;
    let offloaded_routed_layers: Vec<u32> = projection
        .offloaded_layers
        .iter()
        .filter(|layer| !layer.is_output_layer && layer.routed_expert_tensor_count > 0)
        .map(|layer| layer.layer)
        .collect();
    let offloaded_routed_layer_count = offloaded_routed_layers.len() as u32;
    let host_resident_routed_layer_count = if host_resident {
        offloaded_routed_layer_count
    } else {
        0
    };
    let host_resident_routed_expert_bytes = if host_resident && host_resident_routed_layer_count > 0
    {
        projection.offloaded_routed_expert_aligned_bytes
    } else {
        0
    };
    let projected_model_before_host_residency = projection.offloaded_model_bytes;
    let projected_model_bytes =
        projected_model_before_host_residency.saturating_sub(host_resident_routed_expert_bytes);
    let expert_device_budget = if is_moe && !host_resident {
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
    let moe_cache_required_bytes = if host_resident && host_resident_routed_layer_count > 0 {
        match host_resident_moe_cache_required_bytes(&geometry, &projection, 1) {
            Ok(bytes) => bytes,
            Err(error) => {
                return rejected_decision(
                    plan,
                    Some(&geometry),
                    Some(policy),
                    device_memory,
                    host_available_bytes,
                    GpuExecutionRejectionCode::ExpertLayoutUnsupported,
                    error,
                );
            }
        }
    } else {
        0
    };
    let projected_moe_cache_bytes = if host_resident && host_resident_routed_layer_count > 0 {
        policy.moe_cache_bytes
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
        if host_resident {
            if host_resident_routed_layer_count > 0
                && policy.moe_cache_bytes < moe_cache_required_bytes
            {
                return rejected_decision(
                    plan,
                    Some(&geometry),
                    Some(policy),
                    device_memory,
                    host_available_bytes,
                    GpuExecutionRejectionCode::MoeCacheBudgetTooSmall,
                    format!(
                        "native MoE cache budget {} bytes is smaller than the conservative shared-slot one-token floor {} bytes (min(expert_count={}, expert_used={}) + {} slot margin) * {} bytes per expert, distributed across layout groups)",
                        policy.moe_cache_bytes,
                        moe_cache_required_bytes,
                        geometry.expert_count.unwrap_or(0),
                        geometry.expert_used_count.unwrap_or(0),
                        HOST_RESIDENT_MOE_CACHE_SLOT_MARGIN,
                        geometry.max_layer_per_expert_bytes
                    ),
                );
            }
        } else if expert_window_bytes > expert_device_budget {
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
    let mut context_state_placement = GpuContextStatePlacement::FullModelConservative;
    let mut device_context_state_bytes = context_state_bytes;
    let mut host_context_state_bytes = 0u64;
    let mut hybrid_split = None;
    match hybrid_state_placement_split(&requirements, plan, &projection, kv_type_k, kv_type_v) {
        Ok(Some(split)) => {
            if split.total_state_bytes != context_state_bytes {
                return rejected_decision(
                    plan,
                    Some(&geometry),
                    Some(policy),
                    Some(device_memory),
                    host_available_bytes,
                    GpuExecutionRejectionCode::InvalidModelGeometry,
                    format!(
                        "layer-aware hybrid state split total {} bytes does not match context state estimate {} bytes",
                        split.total_state_bytes, context_state_bytes
                    ),
                );
            }
            context_state_placement = GpuContextStatePlacement::HybridLayerSplit;
            device_context_state_bytes = split.device_state_bytes;
            host_context_state_bytes = split.host_state_bytes;
            hybrid_split = Some(split);
        }
        Ok(None) => {}
        Err(error) => {
            return rejected_decision(
                plan,
                Some(&geometry),
                Some(policy),
                Some(device_memory),
                host_available_bytes,
                GpuExecutionRejectionCode::InvalidModelGeometry,
                format!("layer-aware hybrid state accounting failed: {error}"),
            );
        }
    }
    let device_compute_allowance = match context_state_placement {
        GpuContextStatePlacement::HybridLayerSplit => policy
            .context_compute_allowance_bytes
            .max(device_context_state_bytes),
        GpuContextStatePlacement::FullModelConservative => policy.context_compute_allowance_bytes,
    };
    let max_prefill_ubatch_tokens =
        if host_resident && is_moe && host_resident_routed_layer_count > 0 {
            Some(host_resident_moe_cache_safe_ubatch_tokens_for_projection(
                policy,
                &geometry,
                &projection,
            ))
        } else {
            None
        };
    if let Some(max_tokens) = max_prefill_ubatch_tokens {
        if max_tokens == 0
            || plan.effective.batch_tokens > max_tokens
            || plan.effective.ubatch_tokens > max_tokens
        {
            return rejected_decision(
                plan,
                Some(&geometry),
                Some(policy),
                Some(device_memory),
                host_available_bytes,
                GpuExecutionRejectionCode::PrefillBatchAboveMoeCacheLimit,
                format!(
                    "requested batch={} ubatch={} exceeds the conservative host-resident MoE cache prompt-prefill bound of {} token(s) (moe_cache_bytes={} slot_bytes={} expert_used={} expert_count={} routed_layers={})",
                    plan.effective.batch_tokens,
                    plan.effective.ubatch_tokens,
                    max_tokens,
                    policy.moe_cache_bytes,
                    geometry.max_layer_per_expert_bytes,
                    geometry.expert_used_count.unwrap_or(0),
                    geometry.expert_count.unwrap_or(0),
                    host_resident_routed_layer_count
                ),
            );
        }
    }
    let host_expert_cache = if !host_resident && is_moe && policy.require_expert_residency {
        policy.expert_host_cache_bytes
    } else {
        0
    };
    let host_staging = if host_resident {
        if host_resident_routed_layer_count > 0 {
            policy.expert_host_staging_bytes
        } else {
            0
        }
    } else if is_moe && policy.require_expert_residency {
        policy.expert_host_staging_bytes
    } else {
        0
    };
    let host_runtime_allowance = policy.host_runtime_allowance_bytes;
    // External-device mode: the cache manager budget covers reusable host
    // segments plus an equal read-workspace allowance and separate provider
    // pinned-staging reservations. Host-resident mode: only the native MoE
    // reader staging allowance is charged; file-backed mapped experts remain
    // reclaimable and are not counted as non-reclaimable anonymous memory.
    let host_cache_workspace = if !host_resident && is_moe && policy.require_expert_residency {
        host_staging
    } else {
        0
    };
    let host_required = host_expert_cache
        .saturating_add(host_cache_workspace)
        .saturating_add(host_staging)
        .saturating_add(host_runtime_allowance)
        .saturating_add(host_context_state_bytes)
        .saturating_add(policy.safety_headroom_bytes);
    let device_expert_allowance = if host_resident {
        projected_moe_cache_bytes
    } else {
        expert_device_budget
    };
    let projected_total_device = projected_model_bytes
        .saturating_add(device_context_state_bytes)
        .saturating_add(device_compute_allowance)
        .saturating_add(device_expert_allowance)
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
                "projected GPU requirement {} bytes exceeds observed free device memory {} bytes (model={} model_before_host_residency={} host_resident_routed_experts={} context_state_total={} context_state_device={} context_state_host={} compute={} moe_cache={} expert_device_budget={} headroom={})",
                projected_total_device,
                device_memory.free_bytes,
                projected_model_bytes,
                projected_model_before_host_residency,
                host_resident_routed_expert_bytes,
                context_state_bytes,
                device_context_state_bytes,
                host_context_state_bytes,
                device_compute_allowance,
                projected_moe_cache_bytes,
                expert_device_budget,
                policy.safety_headroom_bytes
            ),
        });
    } else if host_required > host_available {
        rejection = Some(GpuExecutionRejection {
            code: GpuExecutionRejectionCode::InsufficientHostMemory,
            detail: format!(
                "projected non-reclaimable host requirement {} bytes exceeds observed available host memory {} bytes (expert_cache={} cache_workspace={} staging={} runtime_allowance={} context_state_host={} headroom={})",
                host_required, host_available, host_expert_cache, host_cache_workspace, host_staging, host_runtime_allowance, host_context_state_bytes, policy.safety_headroom_bytes
            ),
        });
    }
    let mut notes = vec![
        "device admission uses actual observed free device memory; nominal VRAM capacity is not assumed".to_string(),
        "file-backed CPU-resident model weights are reclaimable and excluded from non-reclaimable host requirement; process/allocator overhead remains a separate observed fact".to_string(),
        "native placement readback and post-context memory breakdown are verified after load; admission alone is not a native allocation proof".to_string(),
    ];
    if let Some(split) = hybrid_split.as_ref() {
        notes.push(format!(
            "context/state placement hybrid-layer-split: full metadata-derived estimate {} bytes split by offloaded transformer layers {:?} into device {} bytes (attention_layers={} recurrent_layers={}) and host {} bytes (attention_layers={} recurrent_layers={}); device compute allowance = max(policy={}, device_state={}) = {} bytes; host requirement includes the host context/state bytes",
            context_state_bytes,
            projection.offloaded_transformer_layers,
            split.device_state_bytes,
            split.device_attention_layers,
            split.device_recurrent_layers,
            split.host_state_bytes,
            split.host_attention_layers,
            split.host_recurrent_layers,
            policy.context_compute_allowance_bytes,
            split.device_state_bytes,
            device_compute_allowance
        ));
    } else {
        notes.push(
            "context/state bytes are the full model metadata-derived estimate charged conservatively to device admission (no layer-aware split available for this layout)".to_string(),
        );
    }
    let mut moe_cache_retention_target_completed = false;
    let mut moe_cache_nonexpert_device_fraction_bps = 0u32;
    if host_resident {
        notes.push(format!(
            "expert residency strategy host-resident-moe-cache: offloaded routed expert tensors for layers {:?} remain host file-backed ({} aligned bytes removed from GPU model projection); native MoE cache budget {} bytes is admitted as device context memory; host requirement = native reader staging allowance + host_runtime_allowance_bytes + safety_headroom_bytes + host_resident_context_state_bytes",
            offloaded_routed_layers,
            host_resident_routed_expert_bytes,
            projected_moe_cache_bytes
        ));
        if policy.moe_cache_bytes_auto {
            notes.push(format!(
                "MoE cache budget auto-sized: projected_moe_cache_bytes={} bytes satisfies the geometry-derived per-layer batch/ubatch slot floor (routed_layers={} expert_used={} expert_count={} slot_bytes={} batch={} ubatch={}; slots are shared across routed layers, so routed-layer count does not multiply the partial-placement floor; full placement retains the conservative routed-layer and batch-slot floor)",
                policy.moe_cache_bytes,
                host_resident_routed_layer_count,
                geometry.expert_used_count.unwrap_or(0),
                geometry.expert_count.unwrap_or(0),
                geometry.max_layer_per_expert_bytes,
                plan.effective.batch_tokens,
                plan.effective.ubatch_tokens
            ));
        }
        if moe_cache_retention_target {
            let device_start = projection
                .offloaded_transformer_layers
                .first()
                .copied()
                .unwrap_or(0);
            let full_gpu_start = balanced_full_gpu_start.unwrap_or(device_start);
            let device_nonexpert_bytes =
                projected_model_bytes_for_gpu_layout(&geometry, device_start, full_gpu_start);
            let total_nonexpert_bytes = projected_model_bytes_for_gpu_layout(&geometry, 0, 0);
            let device_fraction_bps = if total_nonexpert_bytes > 0 {
                u32::try_from(
                    u128::from(device_nonexpert_bytes).saturating_mul(10_000)
                        / u128::from(total_nonexpert_bytes),
                )
                .unwrap_or(u32::MAX)
            } else {
                0
            };
            let policy_floor_bps = match policy.moe_cache_priority {
                GpuMoeCachePriority::Balanced => 5_000u32,
                GpuMoeCachePriority::WorkingSetFirst => {
                    GPU_EXECUTION_WORKING_SET_FIRST_MIN_NON_EXPERT_BPS
                }
            };
            let target_bytes =
                host_resident_moe_cache_retention_bytes(&geometry, &projection).unwrap_or(0);
            let target_completed = policy.moe_cache_bytes >= target_bytes;
            moe_cache_retention_target_completed = target_completed;
            moe_cache_nonexpert_device_fraction_bps = device_fraction_bps;
            notes.push(format!(
                "MoE cache auto-balanced placement (priority={}): target one-token routed-expert working-set cache budget {} bytes (admitted {} bytes; target_completed={}); full-GPU non-expert layers start at layer {}; MoE-only device layers {:?} keep non-expert tensors on host while their routed experts use the shared native GPU cache; non-expert device bytes {}/{} ({} bps; policy hard floor {} bps)",
                policy.moe_cache_priority.label(),
                target_bytes,
                policy.moe_cache_bytes,
                target_completed,
                full_gpu_start,
                projection.moe_only_transformer_layers,
                device_nonexpert_bytes,
                total_nonexpert_bytes,
                device_fraction_bps,
                policy_floor_bps,
            ));
        }
        if let Some(max_tokens) = max_prefill_ubatch_tokens {
            let lookup_window = if max_tokens > HOST_RESIDENT_MOE_CACHE_MAX_IN_GRAPH_UBATCH_TOKENS {
                format!(
                    "inside the admitted host-side MoE-cache lookup window of {} tokens (native in-graph limit {}; larger ubatches use the host slot-map path)",
                    HOST_RESIDENT_MOE_CACHE_MAX_HOST_UBATCH_TOKENS,
                    HOST_RESIDENT_MOE_CACHE_MAX_IN_GRAPH_UBATCH_TOKENS
                )
            } else {
                format!(
                    "inside the adopted native in-graph lookup window of {} tokens",
                    HOST_RESIDENT_MOE_CACHE_MAX_IN_GRAPH_UBATCH_TOKENS
                )
            };
            notes.push(format!(
                "host-resident MoE cache prompt-prefill bound = {} token(s): derived across layout groups from cache budget {} bytes, slot bytes {}, expert_used {}, expert_count {}, routed layers {}, {}",
                max_tokens,
                policy.moe_cache_bytes,
                geometry.max_layer_per_expert_bytes,
                geometry.expert_used_count.unwrap_or(0),
                geometry.expert_count.unwrap_or(0),
                host_resident_routed_layer_count,
                lookup_window
            ));
        }
    } else {
        notes.push(format!(
            "expert residency strategy device-model-external-residency: full offloaded routed expert tensors remain in device model memory ({} bytes) and callback-scoped provider async external residency is admitted with device budget {} bytes; host requirement = expert_host_cache_bytes {} + cache workspace {} + provider pinned staging {} + host_runtime_allowance_bytes {} + safety_headroom_bytes {}",
            projection.offloaded_routed_expert_aligned_bytes,
            expert_device_budget,
            host_expert_cache,
            host_cache_workspace,
            host_staging,
            host_runtime_allowance,
            policy.safety_headroom_bytes
        ));
    }
    if is_moe {
        if policy.adaptive_residency.enabled {
            notes.push(format!(
                "adaptive residency: {}; effective pending depth is chosen per window within these explicit bounds and the admitted staging byte budget, and is reported separately from the static/requested/admitted policy",
                policy.adaptive_residency.describe()
            ));
        }
        notes.push(format!(
            "routed expert geometry: layers={} tensors={} total_bytes={} max_per_expert_layer={} demand_window={} (used={}) offloaded_routed_layers={:?}",
            geometry.routed_layer_count,
            geometry.routed_tensor_count,
            geometry.routed_tensor_bytes,
            geometry.max_layer_per_expert_bytes,
            expert_window_bytes,
            geometry.expert_used_count.unwrap_or(0),
            offloaded_routed_layers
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
        projected_model_bytes,
        projected_context_state_bytes: context_state_bytes,
        projected_device_context_state_bytes: device_context_state_bytes,
        projected_host_context_state_bytes: host_context_state_bytes,
        context_state_placement,
        projected_compute_bytes: device_compute_allowance,
        max_prefill_ubatch_tokens,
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
        adaptive_residency: policy.adaptive_residency,
        require_expert_residency: policy.require_expert_residency,
        expert_residency_strategy: strategy,
        projected_model_bytes_before_host_residency: projected_model_before_host_residency,
        host_resident_routed_expert_bytes,
        host_resident_routed_layer_count,
        projected_moe_cache_bytes,
        moe_cache_required_bytes,
        moe_cache_bytes_auto: policy.moe_cache_bytes_auto,
        moe_cache_retention_target,
        moe_cache_priority: policy.moe_cache_priority,
        moe_cache_retention_target_completed,
        moe_cache_nonexpert_device_fraction_bps,
        moe_cache_cpu_share: policy.moe_cache_cpu_share,
        moe_only_transformer_layers: projection.moe_only_transformer_layers.clone(),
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
    if plan.effective.sequence_max != 1 {
        return Err(format!(
            "GPU MoE execution requires a single sequence (sequence_max=1); got {}",
            plan.effective.sequence_max
        ));
    }
    let batch_limit = structural_gpu_batch_limit(plan, policy);
    if plan.effective.batch_tokens == 0
        || plan.effective.ubatch_tokens == 0
        || plan.effective.batch_tokens > batch_limit
        || plan.effective.ubatch_tokens > batch_limit
    {
        return Err(format!(
            "GPU MoE execution requires sequence_max=1 with batch/ubatch in 1..={batch_limit} for this strategy/geometry; got sequence_max={} batch={} ubatch={}",
            plan.effective.sequence_max, plan.effective.batch_tokens, plan.effective.ubatch_tokens
        ));
    }
    if plan.effective.weight_repacking {
        return Err(
            "GPU MoE execution requires CPU weight repacking disabled (use --no-repack)"
                .to_string(),
        );
    }
    if policy.expert_residency_strategy == GpuExpertResidencyStrategy::HostResidentMoeCache
        && !matches!(
            plan.effective.load_mode.as_str(),
            "mmap" | "mmap-no-prefetch"
        )
    {
        return Err(format!(
            "host-resident-moe-cache requires file-backed mmap or mmap-no-prefetch load mode; got '{}'",
            plan.effective.load_mode
        ));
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
        assert!(
            geometry.layers[1].routed_expert_aligned_bytes > geometry.layers[1].routed_expert_bytes
        );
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
    fn routed_expert_layout_groups_split_cache_floor_and_bound_generically() {
        let mut model = synthetic_moe_model(4);
        // Give layer 3 a different routed-expert storage layout (Q8_0 with a
        // larger per-expert slice) so native allocates two shared slot banks.
        for tensor in &mut model.tensors {
            if tensor.name.starts_with("blk.3.") && tensor.name.ends_with("_exps.weight") {
                tensor.ggml_type = GgmlType::Q8_0;
                tensor.byte_length = Some(1024);
            }
        }
        let geometry = gpu_model_geometry(&model).expect("geometry");
        assert_eq!(geometry.routed_expert_layout_groups.len(), 2);
        assert_eq!(geometry.layers[3].routed_expert_layout_id, Some(1));
        assert_eq!(geometry.layers[1].routed_expert_layout_id, Some(0));
        assert_eq!(geometry.layers[2].routed_expert_layout_id, Some(0));
        assert_eq!(geometry.max_layer_per_expert_bytes, 256);

        let policy = GpuExecutionPolicy {
            safety_headroom_bytes: 1024,
            context_compute_allowance_bytes: 1024,
            require_expert_residency: true,
            expert_residency_strategy: GpuExpertResidencyStrategy::HostResidentMoeCache,
            moe_cache_bytes: 256,
            moe_cache_bytes_auto: true,
            ..GpuExecutionPolicy::default()
        };
        let architecture = crate::model_architecture::inspect_architecture(&model);
        let mut plan = base_plan();
        plan.architecture = Some(architecture);
        plan.effective.gpu_layers = 4; // partial: transformer layer 0 stays on host
        plan.effective.execution_mode = ExecutionMode::Hybrid;
        let device = GpuDeviceMemoryObservation {
            device_id: "cuda:0".to_string(),
            total_bytes: 1 << 40,
            free_bytes: 1 << 40,
            source: "test".to_string(),
        };
        let decision =
            evaluate_gpu_execution_admission(&model, &plan, &policy, Some(&device), Some(1 << 40));
        assert!(decision.is_admitted(), "{:?}", decision.rejection);
        // Group 0: 2 layers * 8 experts * 136 B = 2176 B. Group 1:
        // 1 layer * 8 experts * 256 B = 2048 B. The smaller group (1 layer)
        // needs 4 slot units (2 selected experts + 2 margin), so the total
        // budget must be ceil(4 * (2176 + 2048) / (1 * 8)) = 2112 B.
        assert_eq!(decision.projected_moe_cache_bytes, 2112);
        assert_eq!(decision.moe_cache_required_bytes, 2112);
        // Group 1 receives 2048/4224 of 2112 B = 1024 B = 4 slot units,
        // minus the 2-slot safety margin = 2 slots / 2 experts = 1 token.
        assert_eq!(decision.max_prefill_ubatch_tokens, Some(1));

        let mut tight = policy.clone();
        tight.moe_cache_bytes_auto = false;
        tight.moe_cache_bytes = 2048;
        let rejected =
            evaluate_gpu_execution_admission(&model, &plan, &tight, Some(&device), Some(1 << 40));
        assert!(!rejected.is_admitted());
        assert_eq!(
            rejected.rejection.unwrap().code,
            GpuExecutionRejectionCode::MoeCacheBudgetTooSmall
        );
    }

    #[test]
    fn moe_only_projection_and_patterns_account_host_tensors_exactly() {
        let model = synthetic_moe_model(4);
        let geometry = gpu_model_geometry(&model).expect("geometry");
        let full = project_gpu_offload(&geometry, 5).expect("full projection");
        let moe_only =
            project_gpu_offload_with_moe_only(&geometry, 5, &[1, 2]).expect("moe-only projection");
        assert_eq!(moe_only.moe_only_transformer_layers, vec![1, 2]);
        assert_eq!(
            moe_only.offloaded_routed_expert_aligned_bytes,
            full.offloaded_routed_expert_aligned_bytes
        );
        let full_model = full
            .offloaded_model_bytes
            .saturating_sub(full.offloaded_routed_expert_aligned_bytes);
        let moe_only_model = moe_only
            .offloaded_model_bytes
            .saturating_sub(moe_only.offloaded_routed_expert_aligned_bytes);
        let expected_saved: u64 = [1u32, 2]
            .iter()
            .map(|layer| {
                let entry = geometry.layers[*layer as usize].clone();
                entry
                    .aligned_bytes
                    .saturating_sub(entry.routed_expert_aligned_bytes)
            })
            .sum();
        assert_eq!(full_model - moe_only_model, expected_saved);
        let moe_only_accounted: Vec<u32> = moe_only
            .offloaded_layers
            .iter()
            .filter(|account| account.moe_only)
            .map(|account| account.layer)
            .collect();
        assert_eq!(moe_only_accounted, vec![1, 2]);
        assert!(moe_only
            .offloaded_layers
            .iter()
            .find(|account| account.is_output_layer)
            .is_some_and(|account| !account.moe_only));

        let names = host_moe_only_tensor_names(&model, &[1, 2]).expect("names");
        assert!(names.iter().any(|name| name == "blk.1.attn_q.weight"));
        assert!(names.iter().any(|name| name == "blk.2.attn_q.weight"));
        assert!(!names.iter().any(|name| name.ends_with("_exps.weight")));
        assert!(!names.iter().any(|name| name.starts_with("blk.0.")));
        let patterns = host_moe_only_tensor_patterns(&model, &[1, 2]).expect("patterns");
        assert!(!patterns.is_empty());
        assert!(patterns.iter().all(|pattern| pattern.starts_with("^(?:")));

        assert!(project_gpu_offload_with_moe_only(&geometry, 2, &[1]).is_err());
    }

    #[test]
    fn retention_target_covers_every_layout_group_one_token_working_set() {
        let mut model = synthetic_moe_model(8);
        for layer in 5..=7 {
            for tensor in &mut model.tensors {
                if tensor.name.starts_with(&format!("blk.{layer}."))
                    && tensor.name.ends_with("_exps.weight")
                {
                    tensor.ggml_type = GgmlType::Q8_0;
                    tensor.byte_length = Some(1024);
                }
            }
        }
        let geometry = gpu_model_geometry(&model).expect("geometry");
        assert_eq!(geometry.routed_expert_layout_groups.len(), 2);
        assert_eq!(geometry.routed_layer_count, 7);
        let projection = project_gpu_offload(&geometry, 8).expect("projection");
        let floor =
            host_resident_moe_cache_required_bytes(&geometry, &projection, 1).expect("floor");
        let target =
            host_resident_moe_cache_retention_bytes(&geometry, &projection).expect("target");
        // Group 0: 4 layers * 2 used + 2 margin = 10 slots * 136 B, group
        // bytes 4 * 8 * 136 = 4352 B, six? total group bytes = 4352 + 6144 =
        // 10496 B -> ceil(10 * 136 * 10496 / 4352) = 3280 B.
        // Group 1: (3 * 2 + 2) * 256 * 10496 / 6144 = ceil(3498.67) = 3499 B.
        assert_eq!(target, 3499);
        assert!(target > floor, "target {target} floor {floor}");
        assert_eq!(floor, 1750);
    }

    #[test]
    fn retention_target_does_not_overflow_on_large_projected_models() {
        let model = synthetic_moe_model(20);
        let mut geometry = gpu_model_geometry(&model).expect("geometry");
        // Scale only aggregate routed bytes while keeping slices consistent;
        // the old u64 proportional solve overflowed on realistic multi-GiB
        // MoE projections even though the ratio itself is well-defined.
        for layer in &mut geometry.layers {
            if layer.routed_expert_tensor_count > 0 {
                layer.routed_expert_bytes = 1_000_000_000_000_000;
                layer.routed_expert_aligned_bytes = 1_000_000_000_000_000;
            }
        }
        let projection = project_gpu_offload(&geometry, 20).expect("projection");
        let target =
            host_resident_moe_cache_retention_bytes(&geometry, &projection).expect("target");
        // One layout group: aggregate bytes cancel, so the target depends only
        // on the 19 routed layers, 2 used experts and 136-byte expert slice.
        assert_eq!(target, (19 * 2 + HOST_RESIDENT_MOE_CACHE_SLOT_MARGIN) * 136);
    }

    #[test]
    fn balanced_placement_preserves_full_placement_and_low_memory_fallback() {
        let model = synthetic_moe_model(4);
        let geometry = gpu_model_geometry(&model).expect("geometry");
        let policy = GpuExecutionPolicy {
            safety_headroom_bytes: 1024,
            context_compute_allowance_bytes: 1024,
            require_expert_residency: true,
            expert_residency_strategy: GpuExpertResidencyStrategy::HostResidentMoeCache,
            moe_cache_bytes: 256,
            moe_cache_bytes_auto: true,
            layer_selection_mode: GpuLayerSelectionMode::Auto,
            ..GpuExecutionPolicy::default()
        };
        let mut plan = base_plan();
        plan.architecture = Some(crate::model_architecture::inspect_architecture(&model));
        plan.effective.gpu_layers = 5;
        plan.effective.execution_mode = ExecutionMode::Hybrid;

        // Full placement (all transformer layers plus output) already fits:
        // balanced placement must not engage or change the retained cache.
        let large_device = GpuDeviceMemoryObservation {
            device_id: "cuda:0".to_string(),
            total_bytes: 1 << 40,
            free_bytes: 1 << 40,
            source: "test".to_string(),
        };
        let full = evaluate_gpu_execution_admission(
            &model,
            &plan,
            &policy,
            Some(&large_device),
            Some(1 << 40),
        );
        assert!(full.is_admitted(), "{:?}", full.rejection);
        assert!(!full.moe_cache_retention_target);
        assert!(full.moe_only_transformer_layers.is_empty());
        let legacy_full = resolve_moe_cache_bytes(
            &policy,
            &geometry,
            &project_gpu_offload(&geometry, 5).expect("full projection"),
            &plan,
        )
        .expect("legacy full cache");
        assert_eq!(full.projected_moe_cache_bytes, legacy_full);

        // Too little free device memory for the balanced target or the legacy
        // floor must fall back without panicking and fail closed at admission.
        let tiny_device = GpuDeviceMemoryObservation {
            device_id: "cuda:0".to_string(),
            total_bytes: 1 << 30,
            free_bytes: 1,
            source: "test".to_string(),
        };
        let tight = evaluate_gpu_execution_admission(
            &model,
            &plan,
            &policy,
            Some(&tiny_device),
            Some(1 << 40),
        );
        assert!(!tight.is_admitted());
        assert_eq!(
            tight.rejection.unwrap().code,
            GpuExecutionRejectionCode::InsufficientDeviceMemory
        );
        assert!(!tight.moe_cache_retention_target);
        assert!(tight.moe_only_transformer_layers.is_empty());
    }

    #[test]
    fn balanced_host_moe_auto_placement_targets_one_token_working_set_generically() {
        let model = synthetic_moe_model(20);
        let geometry = gpu_model_geometry(&model).expect("geometry");
        let policy = GpuExecutionPolicy {
            safety_headroom_bytes: 1024,
            context_compute_allowance_bytes: 1024,
            require_expert_residency: true,
            expert_residency_strategy: GpuExpertResidencyStrategy::HostResidentMoeCache,
            moe_cache_bytes: 256,
            moe_cache_bytes_auto: true,
            layer_selection_mode: GpuLayerSelectionMode::Auto,
            ..GpuExecutionPolicy::default()
        };
        let mut plan = base_plan();
        plan.architecture = Some(crate::model_architecture::inspect_architecture(&model));
        plan.effective.gpu_layers = 20;
        plan.effective.execution_mode = ExecutionMode::Hybrid;
        let projection_device = project_gpu_offload(&geometry, 20).expect("projection");
        assert_eq!(projection_device.offloaded_transformer_layers[0], 1);
        let total_nonexpert = projected_model_bytes_for_gpu_layout(&geometry, 0, 0);
        let mut full_start_max = None;
        for full_start in 1..=geometry.transformer_layers {
            let model_bytes = projected_model_bytes_for_gpu_layout(&geometry, 1, full_start);
            if model_bytes.saturating_mul(2) >= total_nonexpert {
                full_start_max = Some(full_start);
            }
        }
        let full_start_max = full_start_max.expect("half-non-expert placement exists");
        assert!(full_start_max > 1);

        let mut requirements = model_requirements(
            &model,
            ModelRequirementConfig {
                context_tokens: plan.effective.context_tokens,
                batch_tokens: plan.effective.batch_tokens,
                kv_bytes_per_element: 2,
            },
        );
        let kv_k =
            crate::context_config::KvCacheType::parse(&plan.effective.kv_type_k).expect("kv k");
        let kv_v =
            crate::context_config::KvCacheType::parse(&plan.effective.kv_type_v).expect("kv v");
        requirements
            .apply_kv_cache_types(kv_k, kv_v)
            .expect("apply kv");
        let split =
            hybrid_state_placement_split(&requirements, &plan, &projection_device, kv_k, kv_v)
                .expect("split")
                .expect("hybrid split");
        let state = split.device_state_bytes;
        let compute = policy.context_compute_allowance_bytes.max(state);
        let floor = host_resident_moe_cache_required_bytes(&geometry, &projection_device, 1)
            .expect("floor");
        let target = host_resident_moe_cache_retention_bytes(&geometry, &projection_device)
            .expect("target")
            .max(floor);
        let model_bytes = projected_model_bytes_for_gpu_layout(&geometry, 1, full_start_max);
        let free = model_bytes
            .saturating_add(state)
            .saturating_add(compute)
            .saturating_add(policy.safety_headroom_bytes)
            .saturating_add(target);
        let device = GpuDeviceMemoryObservation {
            device_id: "cuda:0".to_string(),
            total_bytes: free + (1 << 30),
            free_bytes: free,
            source: "test".to_string(),
        };
        let selection = select_gpu_layers(&model, &plan, &policy, &device, Some(1 << 40))
            .expect("auto selection");
        assert_eq!(selection.gpu_layers, 20);
        assert!(selection.admission.moe_cache_retention_target);
        assert_eq!(
            selection.admission.moe_only_transformer_layers,
            (1..full_start_max).collect::<Vec<_>>()
        );
        assert_eq!(selection.admission.projected_moe_cache_bytes, target);
        assert_eq!(selection.admission.projected_model_bytes, model_bytes);
        assert_eq!(
            selection.admission.max_prefill_ubatch_tokens,
            Some(HOST_RESIDENT_MOE_CACHE_MAX_HOST_UBATCH_TOKENS)
        );
        assert!(selection
            .admission
            .notes
            .iter()
            .any(|note| note.contains("MoE cache auto-balanced placement")));

        // Explicit layer selection keeps the legacy full-layer partial
        // placement and cache floor, even with auto cache sizing.
        let mut explicit_policy = policy.clone();
        explicit_policy.layer_selection_mode = GpuLayerSelectionMode::Explicit;
        let explicit_floor = host_resident_moe_cache_required_bytes(
            &geometry,
            &project_gpu_offload(&geometry, 20).expect("explicit projection"),
            1,
        )
        .expect("explicit floor");
        let explicit_model = projected_model_bytes_for_gpu_layout(&geometry, 1, 1);
        let explicit_free = explicit_model
            .saturating_add(state)
            .saturating_add(compute)
            .saturating_add(explicit_policy.safety_headroom_bytes)
            .saturating_add(explicit_floor);
        let explicit_device = GpuDeviceMemoryObservation {
            device_id: "cuda:0".to_string(),
            total_bytes: explicit_free + (1 << 30),
            free_bytes: explicit_free,
            source: "test".to_string(),
        };
        let mut explicit_plan = plan.clone();
        explicit_plan.effective.gpu_layers = 20;
        let explicit = evaluate_gpu_execution_admission(
            &model,
            &explicit_plan,
            &explicit_policy,
            Some(&explicit_device),
            Some(1 << 40),
        );
        assert!(explicit.is_admitted(), "{:?}", explicit.rejection);
        assert!(!explicit.moe_cache_retention_target);
        assert!(explicit.moe_only_transformer_layers.is_empty());
        assert_eq!(explicit.projected_moe_cache_bytes, explicit_floor);

        // Large group budgets must not overflow the proportional split.
        let mut huge_policy = policy.clone();
        huge_policy.moe_cache_bytes = u64::MAX;
        assert_eq!(
            host_resident_moe_cache_safe_ubatch_tokens_for_projection(
                &huge_policy,
                &geometry,
                &projection_device
            ),
            HOST_RESIDENT_MOE_CACHE_MAX_HOST_UBATCH_TOKENS
        );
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
            adaptive_residency: AdaptiveResidencyPolicy::default(),
            require_expert_residency: true,
            expert_residency_strategy: GpuExpertResidencyStrategy::DeviceModelExternalResidency,
            moe_cache_bytes: 0,
            moe_cache_bytes_auto: false,
            moe_cache_priority: GpuMoeCachePriority::Balanced,
            moe_cache_cpu_share: 0.0,
            layer_selection_mode: GpuLayerSelectionMode::Explicit,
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
        let device_state = probe.projected_device_context_state_bytes;
        let host_state = probe.projected_host_context_state_bytes;
        assert_eq!(
            probe.context_state_placement,
            GpuContextStatePlacement::HybridLayerSplit
        );
        assert_eq!(device_state + host_state, state);
        assert!(device_state > 0 && host_state > 0);
        assert_eq!(probe.projected_compute_bytes, 1024.max(device_state));
        let total = model_bytes + device_state + probe.projected_compute_bytes + 4096 + 1024;
        assert!(total > model_bytes + device_state);
        assert_eq!(probe.projected_total_device_bytes, total);
        let device = GpuDeviceMemoryObservation {
            device_id: "cuda:0".to_string(),
            total_bytes: total + 100,
            free_bytes: total + 100,
            source: "test".to_string(),
        };
        let decision = evaluate_gpu_execution_admission(
            &model,
            &plan,
            &policy,
            Some(&device),
            Some(100_000_000),
        );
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
        let rejected = evaluate_gpu_execution_admission(
            &model,
            &plan,
            &policy,
            Some(&tight),
            Some(100_000_000),
        );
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
        let mut policy = GpuExecutionPolicy {
            safety_headroom_bytes: 0,
            ..GpuExecutionPolicy::default()
        };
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
        policy.moe_cache_bytes = 1;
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
            GpuExecutionRejectionCode::MoeCacheBudgetTooSmall
        );
        let external_policy = GpuExecutionPolicy {
            safety_headroom_bytes: 0,
            expert_residency_strategy: GpuExpertResidencyStrategy::DeviceModelExternalResidency,
            moe_cache_bytes: 0,
            expert_device_budget_bytes: 1,
            ..GpuExecutionPolicy::default()
        };
        let decision = evaluate_gpu_execution_admission(
            &model,
            &plan_two,
            &external_policy,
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
            adaptive_residency: AdaptiveResidencyPolicy::default(),
            require_expert_residency: true,
            expert_residency_strategy: GpuExpertResidencyStrategy::DeviceModelExternalResidency,
            moe_cache_bytes: 0,
            moe_cache_bytes_auto: false,
            moe_cache_priority: GpuMoeCachePriority::Balanced,
            moe_cache_cpu_share: 0.0,
            layer_selection_mode: GpuLayerSelectionMode::Explicit,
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
                + probe_two.projected_device_context_state_bytes
                + probe_two.projected_compute_bytes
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

    #[test]
    fn host_resident_patterns_are_exact_and_residency_verification_is_fail_closed() {
        let model = synthetic_moe_model(4);
        let names = host_resident_expert_tensor_names(&model, &[3]).expect("names");
        assert_eq!(
            names,
            vec![
                "blk.3.ffn_down_exps.weight".to_string(),
                "blk.3.ffn_up_exps.weight".to_string()
            ]
        );
        let patterns = host_resident_expert_patterns(&model, &[3]).expect("patterns");
        assert_eq!(
            patterns,
            vec![r"^(?:blk\.3\.ffn_down_exps\.weight|blk\.3\.ffn_up_exps\.weight)$".to_string()]
        );
        let host_entry = |name: &str| forge_core::TensorStorageInfo {
            name: name.to_string(),
            buffer_type: "CPU_Mapped".to_string(),
            device_name: "CPU".to_string(),
            type_name: "MXFP4".to_string(),
            layer: Some(3),
            buffer_index: 0,
            is_host: true,
            file_backed: true,
            tensor_bytes: 544,
            tensor_offset: Some(0),
            buffer_bytes: 544,
        };
        let storage = vec![
            host_entry("blk.3.ffn_up_exps.weight"),
            host_entry("blk.3.ffn_down_exps.weight"),
        ];
        let report = verify_host_resident_expert_residency(&storage, &names, &[3]);
        assert!(report.verified, "{:?}", report.detail);
        assert_eq!(report.tensor_count, 2);
        assert_eq!(report.tensor_bytes, 1088);
        let mut cuda_storage = storage.clone();
        cuda_storage[0].buffer_type = "CUDA0".to_string();
        cuda_storage[0].device_name = "CUDA0".to_string();
        cuda_storage[0].is_host = false;
        cuda_storage[0].file_backed = false;
        let bad = verify_host_resident_expert_residency(&cuda_storage, &names, &[3]);
        assert!(!bad.verified);
        assert!(!bad.all_host_resident);
        assert!(!bad.all_file_backed);
        assert!(!bad.all_not_cuda_device);
        // Empty expected names are a fail-closed verification error, not a
        // vacuous pass for a non-empty host-placement layer list.
        let empty = verify_host_resident_expert_residency(&storage, &[], &[3]);
        assert!(!empty.verified);
        assert_eq!(empty.tensor_count, 0);
        assert!(!empty.all_host_resident);
    }

    #[test]
    fn host_resident_prefill_batch_bound_derives_from_cache_geometry_and_fails_closed() {
        let model = synthetic_moe_model(4);
        let geometry = gpu_model_geometry(&model).expect("geometry");
        let mut policy = GpuExecutionPolicy {
            safety_headroom_bytes: 1024,
            context_compute_allowance_bytes: 1024,
            require_expert_residency: true,
            expert_residency_strategy: GpuExpertResidencyStrategy::HostResidentMoeCache,
            moe_cache_bytes: 1024,
            ..GpuExecutionPolicy::default()
        };
        // 1024 / 136 = 7 slot units, minus 2 margin = 5 slots, / 2 experts = 2 tokens.
        assert_eq!(
            host_resident_moe_cache_safe_ubatch_tokens(&policy, &geometry, 3),
            2
        );
        // Once the slot lower bound reaches expert_count, every expert fits;
        // the bounded host-side lookup window of 16 tokens applies (native
        // in-graph limit is 8; host lookup is capped at 16).
        policy.moe_cache_bytes = 136 * 10;
        assert_eq!(
            host_resident_moe_cache_safe_ubatch_tokens(&policy, &geometry, 3),
            HOST_RESIDENT_MOE_CACHE_MAX_HOST_UBATCH_TOKENS
        );
        policy.moe_cache_bytes = 136;
        assert_eq!(
            host_resident_moe_cache_safe_ubatch_tokens(&policy, &geometry, 3),
            0
        );
        assert_eq!(
            host_resident_moe_cache_safe_ubatch_tokens(&policy, &geometry, 0),
            0
        );

        policy.moe_cache_bytes = 1024;
        let architecture = crate::model_architecture::inspect_architecture(&model);
        let mut plan = base_plan();
        plan.architecture = Some(architecture);
        plan.effective.gpu_layers = 4;
        plan.effective.execution_mode = ExecutionMode::Hybrid;
        plan.effective.batch_tokens = 2;
        plan.effective.ubatch_tokens = 2;
        validate_gpu_execution_plan(&plan, Some(&policy)).expect("batch 2 within derived bound");
        let device = GpuDeviceMemoryObservation {
            device_id: "cuda:0".to_string(),
            total_bytes: 1 << 40,
            free_bytes: 1 << 40,
            source: "test".to_string(),
        };
        let admitted =
            evaluate_gpu_execution_admission(&model, &plan, &policy, Some(&device), Some(1 << 30));
        assert!(admitted.is_admitted(), "{:?}", admitted.rejection);
        assert_eq!(admitted.max_prefill_ubatch_tokens, Some(2));

        plan.effective.batch_tokens = 3;
        plan.effective.ubatch_tokens = 3;
        validate_gpu_execution_plan(&plan, Some(&policy)).expect("structural bound allows 3");
        let rejected =
            evaluate_gpu_execution_admission(&model, &plan, &policy, Some(&device), Some(1 << 30));
        assert!(!rejected.is_admitted());
        assert_eq!(
            rejected.rejection.unwrap().code,
            GpuExecutionRejectionCode::PrefillBatchAboveMoeCacheLimit
        );

        let mut plan_nine = plan.clone();
        plan_nine.effective.batch_tokens = 9;
        plan_nine.effective.ubatch_tokens = 9;
        validate_gpu_execution_plan(&plan_nine, Some(&policy))
            .expect("structural bound allows the bounded host-side lookup window");
        let rejected_nine = evaluate_gpu_execution_admission(
            &model,
            &plan_nine,
            &policy,
            Some(&device),
            Some(1 << 30),
        );
        assert!(!rejected_nine.is_admitted());
        assert_eq!(
            rejected_nine.rejection.unwrap().code,
            GpuExecutionRejectionCode::PrefillBatchAboveMoeCacheLimit
        );

        let mut plan_seventeen = plan.clone();
        plan_seventeen.effective.batch_tokens = 17;
        plan_seventeen.effective.ubatch_tokens = 17;
        assert!(validate_gpu_execution_plan(&plan_seventeen, Some(&policy)).is_err());

        let mut external_policy = policy.clone();
        external_policy.expert_residency_strategy =
            GpuExpertResidencyStrategy::DeviceModelExternalResidency;
        assert!(validate_gpu_execution_plan(&plan, Some(&external_policy)).is_err());
    }

    #[test]
    fn auto_moe_cache_budget_uses_routed_floor_and_batch_slots_generically() {
        let model = synthetic_moe_model(4);
        let geometry = gpu_model_geometry(&model).expect("geometry");
        assert_eq!(geometry.routed_layer_count, 3);
        assert_eq!(geometry.expert_used_count, Some(2));
        assert_eq!(geometry.max_layer_per_expert_bytes, 136);
        let mut policy = GpuExecutionPolicy {
            safety_headroom_bytes: 1024,
            expert_device_budget_bytes: 8192,
            expert_host_cache_bytes: 2048,
            expert_host_staging_bytes: 512,
            host_runtime_allowance_bytes: 2048,
            context_compute_allowance_bytes: 1024,
            max_pending_expert_transfers: 2,
            adaptive_residency: AdaptiveResidencyPolicy::default(),
            require_expert_residency: true,
            expert_residency_strategy: GpuExpertResidencyStrategy::HostResidentMoeCache,
            moe_cache_bytes: 256, // explicit base budget is replaced by auto sizing
            moe_cache_bytes_auto: true,
            moe_cache_priority: GpuMoeCachePriority::Balanced,
            moe_cache_cpu_share: 0.0,
            layer_selection_mode: GpuLayerSelectionMode::Auto,
        };
        policy.validate().expect("auto host-resident policy");
        let architecture = crate::model_architecture::inspect_architecture(&model);
        let mut plan = base_plan();
        plan.architecture = Some(architecture);
        plan.effective.gpu_layers = 5;
        plan.effective.execution_mode = ExecutionMode::Hybrid;
        let device = GpuDeviceMemoryObservation {
            device_id: "cuda:0".to_string(),
            total_bytes: 1 << 40,
            free_bytes: 1 << 40,
            source: "test".to_string(),
        };

        // Partial placement (layer 0 remains on the host): the shared-slot
        // per-layer floor for batch/ubatch 1 is (1*2 + 2)*136 = 544 B.
        plan.effective.gpu_layers = 4;
        let partial =
            evaluate_gpu_execution_admission(&model, &plan, &policy, Some(&device), Some(1 << 40));
        assert!(partial.is_admitted(), "{:?}", partial.rejection);
        assert!(partial.moe_cache_bytes_auto);
        assert_eq!(partial.projected_moe_cache_bytes, 544);
        assert_eq!(partial.moe_cache_required_bytes, 544);
        assert_eq!(partial.max_prefill_ubatch_tokens, Some(1));
        assert!(partial
            .notes
            .iter()
            .any(|note| note.contains("MoE cache budget auto-sized")));

        // Full placement (all transformer layers + output): no further layers
        // can be gained by shrinking the cache, so auto sizing retains the
        // conservative routed-layer floor (3 routed layers * 2 experts * 136 B
        // = 816 B) over the batch=1 slot floor (544 B).
        plan.effective.gpu_layers = 5;
        let decision =
            evaluate_gpu_execution_admission(&model, &plan, &policy, Some(&device), Some(1 << 40));
        assert!(decision.is_admitted(), "{:?}", decision.rejection);
        assert!(decision.moe_cache_bytes_auto);
        assert_eq!(decision.projected_moe_cache_bytes, 816);
        assert_eq!(decision.moe_cache_required_bytes, 544);
        assert_eq!(decision.max_prefill_ubatch_tokens, Some(2));

        // Batch=4 needs (4*2 + 2)*136 = 1360 B slots; auto raises the budget
        // only as far as the batch/ubatch requirement demands.
        plan.effective.batch_tokens = 4;
        plan.effective.ubatch_tokens = 4;
        let batch_decision =
            evaluate_gpu_execution_admission(&model, &plan, &policy, Some(&device), Some(1 << 40));
        assert!(
            batch_decision.is_admitted(),
            "{:?}",
            batch_decision.rejection
        );
        assert_eq!(batch_decision.projected_moe_cache_bytes, 1360);
        // 8 slots reach the synthetic model's entire expert_count=8 set, so
        // the bounded host-side lookup cap of 16 tokens applies.
        assert_eq!(
            batch_decision.max_prefill_ubatch_tokens,
            Some(HOST_RESIDENT_MOE_CACHE_MAX_HOST_UBATCH_TOKENS)
        );
        assert!(batch_decision
            .notes
            .iter()
            .any(|note| note.contains("host-side MoE-cache lookup window")));

        // Batch=16 still fits the bounded host-side lookup window; auto sizing
        // raises the cache to (16*2+2)*136 = 4624 B, and a request above the
        // bounded cap fails closed at admission.
        plan.effective.batch_tokens = 16;
        plan.effective.ubatch_tokens = 16;
        let lookup_decision =
            evaluate_gpu_execution_admission(&model, &plan, &policy, Some(&device), Some(1 << 40));
        assert!(
            lookup_decision.is_admitted(),
            "{:?}",
            lookup_decision.rejection
        );
        assert_eq!(lookup_decision.projected_moe_cache_bytes, 4624);
        assert_eq!(
            lookup_decision.max_prefill_ubatch_tokens,
            Some(HOST_RESIDENT_MOE_CACHE_MAX_HOST_UBATCH_TOKENS)
        );
        plan.effective.batch_tokens = 17;
        plan.effective.ubatch_tokens = 17;
        assert!(validate_gpu_execution_plan(&plan, Some(&policy)).is_err());
        let above_lookup_cap =
            evaluate_gpu_execution_admission(&model, &plan, &policy, Some(&device), Some(1 << 40));
        assert!(!above_lookup_cap.is_admitted());
        assert_eq!(
            above_lookup_cap.rejection.unwrap().code,
            GpuExecutionRejectionCode::PrefillBatchAboveMoeCacheLimit
        );

        // Automatic layer selection picks the largest admitted count with the
        // auto-sized budget rather than a fixed cache budget.
        let mut selection_plan = base_plan();
        selection_plan.architecture = Some(crate::model_architecture::inspect_architecture(&model));
        selection_plan.effective.context_tokens = 64;
        let selection = select_gpu_layers(&model, &selection_plan, &policy, &device, Some(1 << 40))
            .expect("auto selection");
        assert_eq!(selection.gpu_layers, 5);
        assert_eq!(selection.admission.projected_moe_cache_bytes, 816);
        assert!(selection.admission.moe_cache_bytes_auto);

        // Explicit budget behavior is unchanged when auto sizing is disabled.
        plan.effective.batch_tokens = 1;
        plan.effective.ubatch_tokens = 1;
        policy.moe_cache_bytes_auto = false;
        policy.moe_cache_bytes = 1024;
        let explicit =
            evaluate_gpu_execution_admission(&model, &plan, &policy, Some(&device), Some(1 << 40));
        assert!(explicit.is_admitted());
        assert_eq!(explicit.projected_moe_cache_bytes, 1024);
        assert!(!explicit.moe_cache_bytes_auto);

        // Auto sizing is host-resident only and fails closed on invalid policy shape.
        policy.moe_cache_bytes_auto = true;
        policy.expert_residency_strategy = GpuExpertResidencyStrategy::DeviceModelExternalResidency;
        assert!(policy.validate().is_err());
        policy.expert_residency_strategy = GpuExpertResidencyStrategy::HostResidentMoeCache;
        policy.require_expert_residency = false;
        assert!(policy.validate().is_err());
    }

    #[test]
    fn host_resident_admission_removes_routed_experts_and_accounts_moe_cache() {
        let model = synthetic_moe_model(4);
        let mut plan = base_plan();
        plan.effective.gpu_layers = 4;
        plan.effective.execution_mode = ExecutionMode::Hybrid;
        let policy = GpuExecutionPolicy {
            safety_headroom_bytes: 1024,
            expert_device_budget_bytes: 8192,
            expert_host_cache_bytes: 2048,
            expert_host_staging_bytes: 512,
            host_runtime_allowance_bytes: 2048,
            context_compute_allowance_bytes: 1024,
            max_pending_expert_transfers: 2,
            adaptive_residency: AdaptiveResidencyPolicy::default(),
            require_expert_residency: true,
            expert_residency_strategy: GpuExpertResidencyStrategy::HostResidentMoeCache,
            moe_cache_bytes: 1024,
            moe_cache_bytes_auto: false,
            moe_cache_priority: GpuMoeCachePriority::Balanced,
            moe_cache_cpu_share: 0.0,
            layer_selection_mode: GpuLayerSelectionMode::Explicit,
        };
        let device = GpuDeviceMemoryObservation {
            device_id: "cuda:0".to_string(),
            total_bytes: 1 << 40,
            free_bytes: 1 << 40,
            source: "test".to_string(),
        };
        let decision =
            evaluate_gpu_execution_admission(&model, &plan, &policy, Some(&device), Some(1 << 30));
        assert!(decision.is_admitted(), "{:?}", decision.rejection);
        assert_eq!(
            decision.expert_residency_strategy,
            GpuExpertResidencyStrategy::HostResidentMoeCache
        );
        assert_eq!(decision.host_resident_routed_layer_count, 3);
        assert_eq!(decision.expert_device_budget_bytes, 0);
        assert_eq!(decision.projected_moe_cache_bytes, 1024);
        assert_eq!(decision.moe_cache_required_bytes, 4 * 136);
        assert!(decision.host_resident_routed_expert_bytes > 0);
        assert_eq!(
            decision.projected_model_bytes,
            decision.projected_model_bytes_before_host_residency
                - decision.host_resident_routed_expert_bytes
        );
        assert_eq!(decision.host_expert_cache_bytes, 0);
        assert_eq!(decision.host_cache_workspace_bytes, 0);
        assert_eq!(decision.host_expert_staging_bytes, 512);
        assert_eq!(
            decision.context_state_placement,
            GpuContextStatePlacement::HybridLayerSplit
        );
        assert_eq!(
            decision.projected_device_context_state_bytes
                + decision.projected_host_context_state_bytes,
            decision.projected_context_state_bytes
        );
        assert_eq!(
            decision.host_required_bytes,
            512 + 2048 + 1024 + decision.projected_host_context_state_bytes
        );
        assert_eq!(
            decision.projected_total_device_bytes,
            decision.projected_model_bytes
                + decision.projected_device_context_state_bytes
                + decision.projected_compute_bytes
                + 1024
                + 1024
        );
        assert_eq!(
            decision.max_prefill_ubatch_tokens,
            Some(host_resident_moe_cache_safe_ubatch_tokens(
                &policy,
                &gpu_model_geometry(&model).unwrap(),
                decision.host_resident_routed_layer_count,
            ))
        );

        let mut external_policy = policy.clone();
        external_policy.expert_residency_strategy =
            GpuExpertResidencyStrategy::DeviceModelExternalResidency;
        external_policy.moe_cache_bytes = 0;
        let external = evaluate_gpu_execution_admission(
            &model,
            &plan,
            &external_policy,
            Some(&device),
            Some(1 << 30),
        );
        assert!(external.is_admitted(), "{:?}", external.rejection);
        assert_eq!(external.host_resident_routed_expert_bytes, 0);
        assert_eq!(external.host_resident_routed_layer_count, 0);
        assert_eq!(external.projected_moe_cache_bytes, 0);
        assert_eq!(external.expert_device_budget_bytes, 8192);
        assert!(external.projected_model_bytes > decision.projected_model_bytes);
        assert!(external.host_required_bytes > decision.host_required_bytes);
    }

    #[test]
    fn working_set_first_cache_priority_completes_target_within_hard_floor() {
        let model = synthetic_moe_model(20);
        let geometry = gpu_model_geometry(&model).expect("geometry");
        let mut plan = base_plan();
        plan.architecture = Some(crate::model_architecture::inspect_architecture(&model));
        plan.effective.gpu_layers = 20;
        plan.effective.execution_mode = ExecutionMode::Hybrid;
        let policy = GpuExecutionPolicy {
            safety_headroom_bytes: 1024,
            context_compute_allowance_bytes: 1024,
            require_expert_residency: true,
            expert_residency_strategy: GpuExpertResidencyStrategy::HostResidentMoeCache,
            moe_cache_bytes: 256,
            moe_cache_bytes_auto: true,
            layer_selection_mode: GpuLayerSelectionMode::Auto,
            ..GpuExecutionPolicy::default()
        };
        let projection_device = project_gpu_offload(&geometry, 20).expect("projection");
        let device_start = projection_device.offloaded_transformer_layers[0];
        assert_eq!(device_start, 1);
        let total_nonexpert = projected_model_bytes_for_gpu_layout(&geometry, 0, 0);
        let mut balanced_max = None;
        let mut working_set_max = None;
        for full_start in device_start..=geometry.transformer_layers {
            let model_bytes =
                projected_model_bytes_for_gpu_layout(&geometry, device_start, full_start);
            if u128::from(model_bytes) * 2 >= u128::from(total_nonexpert) {
                balanced_max = Some(full_start);
            }
            if u128::from(model_bytes).saturating_mul(10_000)
                >= u128::from(total_nonexpert).saturating_mul(u128::from(
                    GPU_EXECUTION_WORKING_SET_FIRST_MIN_NON_EXPERT_BPS,
                ))
            {
                working_set_max = Some(full_start);
            }
        }
        let balanced_max = balanced_max.expect("balanced placement exists");
        let working_set_max = working_set_max.expect("working-set placement exists");
        assert!(working_set_max > balanced_max);

        let mut requirements = model_requirements(
            &model,
            ModelRequirementConfig {
                context_tokens: plan.effective.context_tokens,
                batch_tokens: plan.effective.batch_tokens,
                kv_bytes_per_element: 2,
            },
        );
        let kv_k =
            crate::context_config::KvCacheType::parse(&plan.effective.kv_type_k).expect("kv k");
        let kv_v =
            crate::context_config::KvCacheType::parse(&plan.effective.kv_type_v).expect("kv v");
        requirements
            .apply_kv_cache_types(kv_k, kv_v)
            .expect("apply kv");
        let split =
            hybrid_state_placement_split(&requirements, &plan, &projection_device, kv_k, kv_v)
                .expect("split")
                .expect("hybrid split");
        let state = split.device_state_bytes;
        let compute = policy.context_compute_allowance_bytes.max(state);
        let headroom = policy.safety_headroom_bytes;
        let base = |full_start: u32| {
            projected_model_bytes_for_gpu_layout(&geometry, device_start, full_start)
                .saturating_add(state)
                .saturating_add(compute)
                .saturating_add(headroom)
        };
        let floor = host_resident_moe_cache_required_bytes(&geometry, &projection_device, 1)
            .expect("floor");
        let target = host_resident_moe_cache_retention_bytes(&geometry, &projection_device)
            .expect("target")
            .max(floor);
        assert!(target > floor);

        // Just below the target at the balanced maximum: balanced cannot
        // complete the target within its 50% floor, while working-set-first
        // trades additional MoE-only layers to complete it.
        let free = base(balanced_max).saturating_add(target).saturating_sub(1);
        let device = GpuDeviceMemoryObservation {
            device_id: "cuda:0".to_string(),
            total_bytes: free + (1 << 30),
            free_bytes: free,
            source: "test".to_string(),
        };
        let balanced =
            evaluate_gpu_execution_admission(&model, &plan, &policy, Some(&device), Some(1 << 40));
        assert!(balanced.is_admitted(), "{:?}", balanced.rejection);
        assert_eq!(balanced.moe_cache_priority, GpuMoeCachePriority::Balanced);
        assert_eq!(balanced.projected_moe_cache_bytes, target - 1);
        assert!(balanced.moe_cache_retention_target);
        assert!(!balanced.moe_cache_retention_target_completed);
        assert!(balanced.moe_cache_nonexpert_device_fraction_bps > 0);
        assert!(balanced
            .notes
            .iter()
            .any(|note| note.contains("priority=balanced")
                && note.contains("target_completed=false")));

        let mut working_set_policy = policy.clone();
        working_set_policy.moe_cache_priority = GpuMoeCachePriority::WorkingSetFirst;
        working_set_policy
            .validate()
            .expect("working-set policy validates");
        let working_set = evaluate_gpu_execution_admission(
            &model,
            &plan,
            &working_set_policy,
            Some(&device),
            Some(1 << 40),
        );
        assert!(working_set.is_admitted(), "{:?}", working_set.rejection);
        assert_eq!(
            working_set.moe_cache_priority,
            GpuMoeCachePriority::WorkingSetFirst
        );
        assert_eq!(working_set.projected_moe_cache_bytes, target);
        assert!(working_set.moe_cache_retention_target_completed);
        assert!(
            working_set.moe_only_transformer_layers.len()
                > balanced.moe_only_transformer_layers.len()
        );
        assert!(working_set.notes.iter().any(|note| {
            note.contains("priority=working-set-first") && note.contains("target_completed=true")
        }));

        // Hard floor: when the target would require going below the 25%
        // non-expert device floor, working-set-first stops at that floor and
        // admits only the cache budget available there.
        let free_tight = base(working_set_max)
            .saturating_add(target)
            .saturating_sub(1);
        let device_tight = GpuDeviceMemoryObservation {
            device_id: "cuda:0".to_string(),
            total_bytes: free_tight + (1 << 30),
            free_bytes: free_tight,
            source: "test".to_string(),
        };
        let tight = evaluate_gpu_execution_admission(
            &model,
            &plan,
            &working_set_policy,
            Some(&device_tight),
            Some(1 << 40),
        );
        assert!(tight.is_admitted(), "{:?}", tight.rejection);
        assert_eq!(
            tight.moe_only_transformer_layers,
            (device_start..working_set_max).collect::<Vec<_>>()
        );
        assert_eq!(tight.projected_moe_cache_bytes, target - 1);
        assert!(!tight.moe_cache_retention_target_completed);
        assert!(tight
            .notes
            .iter()
            .any(|note| note.contains("target_completed=false")));

        // Validation is fail-closed outside the opt-in auto host-resident path.
        let mut invalid = policy.clone();
        invalid.moe_cache_priority = GpuMoeCachePriority::WorkingSetFirst;
        invalid.moe_cache_bytes_auto = false;
        assert!(invalid.validate().is_err());
        invalid.moe_cache_bytes_auto = true;
        invalid.layer_selection_mode = GpuLayerSelectionMode::Explicit;
        assert!(invalid.validate().is_err());
        invalid.layer_selection_mode = GpuLayerSelectionMode::Auto;
        invalid.expert_residency_strategy =
            GpuExpertResidencyStrategy::DeviceModelExternalResidency;
        assert!(invalid.validate().is_err());
        invalid.expert_residency_strategy = GpuExpertResidencyStrategy::HostResidentMoeCache;
        assert!(invalid.validate().is_ok());

        let mut serialized = serde_json::to_value(&working_set_policy).expect("serialize");
        assert_eq!(serialized["moe_cache_priority"], "working_set_first");
        serialized["moe_cache_priority"] = serde_json::json!("balanced");
        let roundtrip: GpuExecutionPolicy =
            serde_json::from_value(serialized).expect("deserialize");
        assert_eq!(roundtrip.moe_cache_priority, GpuMoeCachePriority::Balanced);
    }

    #[test]
    #[ignore = "requires FORGE_N3_9_NEMOCHONK=<path to NemoChonk GGUF metadata shard>"]
    fn actual_nemochonk_working_set_first_placement_metadata_only() {
        let Ok(path) = std::env::var("FORGE_N3_9_NEMOCHONK") else {
            eprintln!("SKIP: FORGE_N3_9_NEMOCHONK not set");
            return;
        };
        let source = ramforge_core::datasource::GgufDataSource::open(std::path::Path::new(&path))
            .expect("open model metadata");
        let model = source.model();
        let geometry = gpu_model_geometry(model).expect("geometry");
        let machine = crate::machine_profile::collect_machine_profile(
            &crate::machine_profile::MachineProfileConfig::default(),
        );
        let mut requirements = model_requirements(
            model,
            ModelRequirementConfig {
                context_tokens: 8192,
                batch_tokens: 8,
                kv_bytes_per_element: 2,
            },
        );
        requirements
            .apply_kv_cache_types(
                crate::context_config::KvCacheType::F16,
                crate::context_config::KvCacheType::F16,
            )
            .expect("apply kv");
        let context_config = crate::context_config::ContextConfig {
            kv_type_k: Some(crate::context_config::KvCacheType::F16),
            kv_type_v: Some(crate::context_config::KvCacheType::F16),
            batch_tokens: Some(8),
            ubatch_tokens: Some(8),
            sequence_max: Some(1),
            ..crate::context_config::ContextConfig::default()
        };
        let plan = RuntimePlan::resolve_with_context(
            &machine,
            &requirements,
            &path,
            crate::runtime_plan::RuntimeProfileKind::Balanced,
            &crate::runtime_plan::CustomRuntimeRequest {
                context_tokens: Some(8192),
                batch_tokens: Some(8),
                threads: Some(2),
                load_mode: Some("mmap-no-prefetch".to_string()),
                no_repack: Some(true),
                device: Some("gpu".to_string()),
                gpu_layers: Some(1),
            },
            &context_config,
        )
        .expect("resolve plan");
        let policy = GpuExecutionPolicy {
            safety_headroom_bytes: 256 * 1024 * 1024,
            context_compute_allowance_bytes: 64 * 1024 * 1024,
            require_expert_residency: true,
            expert_residency_strategy: GpuExpertResidencyStrategy::HostResidentMoeCache,
            moe_cache_bytes: 256 * 1024 * 1024,
            moe_cache_bytes_auto: true,
            layer_selection_mode: GpuLayerSelectionMode::Auto,
            ..GpuExecutionPolicy::default()
        };
        // FC-ASYNC-12 final target placement observed 3,722,772,480 B free.
        let device = GpuDeviceMemoryObservation {
            device_id: "forgecore/gpu/0/cuda0".to_string(),
            total_bytes: 3_974_103_040,
            free_bytes: 3_722_772_480,
            source: "FC-ASYNC-12 observed free bytes for metadata-only policy validation"
                .to_string(),
        };
        let balanced = select_gpu_layers(model, &plan, &policy, &device, Some(8_444_805_120))
            .expect("balanced auto selection");
        let mut working_set_policy = policy.clone();
        working_set_policy.moe_cache_priority = GpuMoeCachePriority::WorkingSetFirst;
        working_set_policy.validate().expect("ws policy validates");
        let working_set = select_gpu_layers(
            model,
            &plan,
            &working_set_policy,
            &device,
            Some(8_444_805_120),
        )
        .expect("working-set-first auto selection");
        assert_eq!(geometry.routed_layer_count, 28);
        assert_eq!(
            balanced.admission.moe_cache_priority,
            GpuMoeCachePriority::Balanced
        );
        assert_eq!(balanced.admission.projected_moe_cache_bytes, 801_743_232);
        assert_eq!(balanced.gpu_layers, 38);
        assert_eq!(balanced.admission.moe_only_transformer_layers.len(), 21);
        assert_eq!(
            working_set.admission.moe_cache_priority,
            GpuMoeCachePriority::WorkingSetFirst
        );
        assert_eq!(working_set.gpu_layers, 38);
        assert_eq!(working_set.admission.projected_moe_cache_bytes, 942_538_752);
        assert_eq!(working_set.admission.moe_only_transformer_layers.len(), 23);
        assert!(working_set.admission.moe_cache_retention_target_completed);
        assert_eq!(
            working_set
                .admission
                .moe_cache_nonexpert_device_fraction_bps,
            4_734
        );
        assert!(!balanced.admission.moe_cache_retention_target_completed);
        assert!(working_set.admission.is_admitted());
        assert!(working_set
            .admission
            .notes
            .iter()
            .any(|note| note.contains("priority=working-set-first")
                && note.contains("target_completed=true")));
        assert_eq!(
            working_set.admission.moe_only_transformer_layers,
            (3..26).collect::<Vec<_>>()
        );
        eprintln!(
            "{}",
            serde_json::json!({
                "balanced": {
                    "gpu_layers": balanced.gpu_layers,
                    "moe_cache_bytes": balanced.admission.projected_moe_cache_bytes,
                    "moe_only_layers": balanced.admission.moe_only_transformer_layers,
                    "projected_total_device_bytes": balanced.admission.projected_total_device_bytes,
                    "device_free_bytes": device.free_bytes,
                    "admitted": balanced.admission.is_admitted(),
                },
                "working_set_first": {
                    "gpu_layers": working_set.gpu_layers,
                    "moe_cache_bytes": working_set.admission.projected_moe_cache_bytes,
                    "moe_only_layers": working_set.admission.moe_only_transformer_layers,
                    "projected_total_device_bytes": working_set.admission.projected_total_device_bytes,
                    "device_free_bytes": device.free_bytes,
                    "admitted": working_set.admission.is_admitted(),
                    "notes": working_set.admission.notes.iter().filter(|n| n.contains("auto-balanced")).collect::<Vec<_>>(),
                }
            })
        );
    }

    #[test]
    fn layer_selection_mode_is_explicit_in_policy_serde_and_defaults_explicit() {
        let policy = GpuExecutionPolicy::default();
        assert_eq!(policy.layer_selection_mode, GpuLayerSelectionMode::Explicit);
        let mut auto = policy.clone();
        auto.layer_selection_mode = GpuLayerSelectionMode::Auto;
        let value = serde_json::to_value(&auto).expect("serialize policy");
        assert_eq!(value["layer_selection_mode"], "auto");
        let back: GpuExecutionPolicy = serde_json::from_value(value).expect("deserialize policy");
        assert_eq!(back.layer_selection_mode, GpuLayerSelectionMode::Auto);
    }
}

#[cfg(test)]
mod adaptive_residency_policy_tests {
    use super::*;

    #[test]
    fn adaptive_residency_is_opt_in_bounded_and_external_only() {
        let default = AdaptiveResidencyPolicy::default();
        assert!(!default.enabled);
        assert_eq!(default.min_pending_expert_transfers, 2);
        assert_eq!(default.max_pending_expert_transfers, 16);
        assert!(default.validate().is_ok());
        assert!(default.describe().contains("disabled"));

        let mut policy = GpuExecutionPolicy::default();
        assert!(policy.validate().is_ok());
        policy.adaptive_residency.enabled = true;
        // Default host-resident native MoE strategy does not submit provider
        // async jobs, so adaptive pending depth must fail closed.
        assert!(policy.validate().is_err());
        policy.expert_residency_strategy = GpuExpertResidencyStrategy::DeviceModelExternalResidency;
        assert!(policy.validate().is_ok());
        assert!(policy.adaptive_residency.describe().contains("2..=16"));

        let mut out_of_bounds = policy.clone();
        out_of_bounds.max_pending_expert_transfers = 17;
        assert!(out_of_bounds.validate().is_err());
        let mut below_min = policy.clone();
        below_min.max_pending_expert_transfers = 1;
        assert!(below_min.validate().is_err());
        let mut invalid_bounds = policy.clone();
        invalid_bounds
            .adaptive_residency
            .min_pending_expert_transfers = 0;
        assert!(invalid_bounds.validate().is_err());
        invalid_bounds
            .adaptive_residency
            .min_pending_expert_transfers = 9;
        invalid_bounds
            .adaptive_residency
            .max_pending_expert_transfers = 8;
        assert!(invalid_bounds.validate().is_err());
        invalid_bounds
            .adaptive_residency
            .max_pending_expert_transfers = 65;
        assert!(invalid_bounds.validate().is_err());
    }
}
