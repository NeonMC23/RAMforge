//! RAMforge's safe adapter for the verified ForgeCore API.
//!
//! RAMforge supplies model selection, token IDs, positions, and sampling
//! policy; ForgeCore owns model loading, context state, batch construction,
//! decode, device discovery, and native logits extraction. No llama.cpp/ggml
//! symbols or numerical model operations belong here. Current ForgeCore also
//! exposes static model offload options. This adapter now supports explicit
//! CPU or GPU model loading; every GPU request is verified by native effective
//! placement readback and never falls back silently to CPU.

use std::fmt;
use std::path::{Path, PathBuf};

use forge_core::{
    BatchBuilder, Context, ContextLifetimeState, ContextTraceOptions, DType, ExpertBindOutcome,
    ExpertBindingInfo, ExpertBoundaryEvent, ExpertBoundarySummary, ExpertDemandHandler,
    ExpertFallbackObservation, ExpertLifecycleState, ExpertRoutingObservation,
    ExpertRoutingOptions, ExpertRoutingSummary, ExpertSlice, ExpertSliceId, ExpertTensorInfo,
    FlashAttnType, GpuBuffer, GpuDeviceId, GpuError, GpuExpertBufferDescriptor,
    GpuExpertDemandHandler, GpuLayers, GpuPagedKvBlockDescriptor, GpuPagedKvBlockObservation,
    GpuPagedKvCopyOperation, GpuPagedKvCowDestination, GpuPagedKvCowReport, GpuPagedKvLayout,
    GpuPagedKvMirrorIntegrityObservation, GpuPagedKvScratchObservation,
    GpuPagedKvSequenceObservation, GpuPagedKvState,
    GpuRuntime, GpuStream, GpuStreamingSafetyObservation, MemoryMutationIntegrityObservation,
    Model, ModelExpertInfo, ModelLifetimeState, ModelLoadMode, ModelOptions, NativeStreamingLease,
    NativeStreamingObservation, NativeStreamingOperationLease, NativeStreamingReleaseCompletion,
    NativeStreamingReleaseOutcome, NativeStreamingResourceRef, NativeStreamingState,
    NodeDispatchEvent, NodeDispatchOptions, NodeDispatchSummary, PageReleaseResult, ResidencyError,
    SplitMode, StreamingBindOutcome, StreamingExecutionState, StreamingExpertHandler,
    StreamingResourceKind, StreamingResourceObservation, TensorMappingInfo, TraceEvent,
    TraceSummary,
};

use crate::context_config::{ContextConfig, FlashAttentionMode, KvCacheType};
use crate::execution::{
    CapabilityState, DeviceInfo, DeviceRegistry, DeviceSelection, DeviceSelectionError,
    ExecutionConfig, ExecutionConfigError,
};

/// Errors translated at the RAMforge/ForgeCore boundary.
///
/// ForgeCore currently exposes one string-backed error type. The adapter adds
/// the operation domain so callers can report model, context, batch, decode,
/// and logits failures without depending on ForgeCore's internal strings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ForgeCoreAdapterError {
    Configuration(String),
    DeviceSelection(String),
    UnsupportedDevice(String),
    Model(String),
    Context(String),
    Batch(String),
    Decode(String),
    Logits(String),
    Residency(String),
    State(String),
    Gpu(String),
    Tokenizer(String),
}

impl fmt::Display for ForgeCoreAdapterError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Configuration(message) => write!(formatter, "ForgeCore configuration: {message}"),
            Self::DeviceSelection(message) => {
                write!(formatter, "ForgeCore device selection: {message}")
            }
            Self::UnsupportedDevice(message) => {
                write!(formatter, "ForgeCore unsupported device: {message}")
            }
            Self::Model(message) => write!(formatter, "ForgeCore model: {message}"),
            Self::Context(message) => write!(formatter, "ForgeCore context: {message}"),
            Self::Batch(message) => write!(formatter, "ForgeCore batch: {message}"),
            Self::Decode(message) => write!(formatter, "ForgeCore decode: {message}"),
            Self::Logits(message) => write!(formatter, "ForgeCore logits: {message}"),
            Self::Residency(message) => write!(formatter, "ForgeCore residency: {message}"),
            Self::State(message) => write!(formatter, "ForgeCore state: {message}"),
            Self::Gpu(message) => write!(formatter, "ForgeCore GPU: {message}"),
            Self::Tokenizer(message) => write!(formatter, "ForgeCore tokenizer: {message}"),
        }
    }
}

impl std::error::Error for ForgeCoreAdapterError {}

fn map_residency_error(error: ResidencyError) -> ForgeCoreAdapterError {
    ForgeCoreAdapterError::Residency(error.to_string())
}

fn map_expert_error(error: forge_core::Error) -> ForgeCoreAdapterError {
    ForgeCoreAdapterError::Residency(error.to_string())
}

fn map_gpu_error(error: GpuError) -> ForgeCoreAdapterError {
    ForgeCoreAdapterError::Gpu(error.to_string())
}

fn map_tokenizer_error(error: forge_core::Error) -> ForgeCoreAdapterError {
    ForgeCoreAdapterError::Tokenizer(error.to_string())
}

/// Read-only metadata observed from the provider's native tokenizer for one
/// loaded model.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ForgeCoreTokenizerInfo {
    pub n_vocab: u32,
    pub vocab_type: String,
    pub adds_bos: bool,
    pub adds_eos: bool,
    pub bos_id: Option<u32>,
    pub eos_id: Option<u32>,
    pub eot_id: Option<u32>,
    pub sep_id: Option<u32>,
    pub nl_id: Option<u32>,
    pub pad_id: Option<u32>,
    pub mask_id: Option<u32>,
}

/// RAMforge-owned serializable mirror of the pinned provider's R15 safety
/// observations (context, model and process scopes). The provider owns the
/// underlying health/quarantine state; this snapshot only translates it into
/// generic diagnostics and fail-closed decisions without inventing recovery.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize, Default)]
pub struct ProviderSafetyObservation {
    pub context_id: Option<u64>,
    pub context_health: Option<String>,
    pub context_recovery: Option<String>,
    pub context_fault_epoch: Option<u64>,
    pub context_failure: Option<String>,
    pub quarantined_gpu_scopes: Option<u32>,
    pub context_can_decode: Option<bool>,
    pub context_can_destroy_cleanly: Option<bool>,
    pub context_failures_observed: Option<u64>,
    pub context_operations_retained: Option<u64>,
    pub context_resources_quarantined: Option<u64>,
    pub model_instance_id: Option<u64>,
    pub model_health: Option<String>,
    pub model_recovery: Option<String>,
    pub model_fault_epoch: Option<u64>,
    pub model_failure: Option<String>,
    pub quarantined_contexts: Option<u32>,
    pub model_can_open_context: Option<bool>,
    pub model_can_mutate_mappings: Option<bool>,
    pub model_can_destroy_cleanly: Option<bool>,
    pub process_restart_required: bool,
    pub process_fault_epoch: u64,
    pub process_failure: Option<String>,
    pub observations_unavailable: Vec<String>,
    pub sampled_at_unix_ms: Option<u64>,
}

impl ProviderSafetyObservation {
    /// True when the context/model scope observations needed for a safety
    /// decision are present. Missing observations fail closed in the gates
    /// below rather than being treated as healthy.
    pub fn context_observation_available(&self) -> bool {
        self.context_id.is_some()
            && self.context_health.is_some()
            && self.context_can_decode.is_some()
            && self.context_can_destroy_cleanly.is_some()
    }

    pub fn model_observation_available(&self) -> bool {
        self.model_health.is_some()
            && self.model_can_open_context.is_some()
            && self.model_can_destroy_cleanly.is_some()
    }

    /// True when the provider reports any scope that requires a fresh context
    /// or process restart rather than in-place reuse. Incomplete context
    /// observations for a live context also require recovery (fail closed).
    pub fn requires_recovery(&self) -> bool {
        self.process_restart_required
            || self.requires_process_restart()
            || (self.context_id.is_some()
                && (!self.context_observation_available()
                    || self.context_can_decode != Some(true)
                    || self.context_can_destroy_cleanly != Some(true)
                    || self.context_health.as_deref() != Some("healthy")))
            || self.model_can_open_context == Some(false)
            || matches!(
                self.context_health.as_deref(),
                Some("quarantined") | Some("shutdown")
            )
            || matches!(
                self.model_health.as_deref(),
                Some("quarantined") | Some("shutdown")
            )
    }

    /// True when opening a new context must be refused before native work.
    /// Unknown/incomplete model observations fail closed.
    pub fn blocks_new_context(&self) -> bool {
        self.process_restart_required
            || !self.model_observation_available()
            || self.model_can_open_context != Some(true)
            || self.model_can_destroy_cleanly != Some(true)
            || self.model_recovery.as_deref() == Some("process_restart")
            || matches!(
                self.model_health.as_deref(),
                Some("quarantined") | Some("shutdown")
            )
    }

    /// True when a fresh process/context is the only safe recovery path.
    pub fn requires_process_restart(&self) -> bool {
        self.process_restart_required
            || self.context_recovery.as_deref() == Some("process_restart")
            || self.model_recovery.as_deref() == Some("process_restart")
    }

    pub fn summary(&self) -> String {
        let mut parts = Vec::new();
        if let Some(health) = &self.context_health {
            parts.push(format!(
                "context_health={health} context_recovery={} can_decode={:?} can_destroy_cleanly={:?}",
                self.context_recovery.as_deref().unwrap_or("unknown"),
                self.context_can_decode,
                self.context_can_destroy_cleanly
            ));
        }
        if let Some(health) = &self.model_health {
            parts.push(format!(
                "model_health={health} model_recovery={} can_open_context={:?} can_destroy_cleanly={:?}",
                self.model_recovery.as_deref().unwrap_or("unknown"),
                self.model_can_open_context,
                self.model_can_destroy_cleanly
            ));
        }
        parts.push(format!(
            "process_restart_required={} process_fault_epoch={}",
            self.process_restart_required, self.process_fault_epoch
        ));
        if let Some(failure) = self
            .process_failure
            .as_ref()
            .or(self.context_failure.as_ref())
            .or(self.model_failure.as_ref())
        {
            parts.push(format!("failure={failure}"));
        }
        if !self.observations_unavailable.is_empty() {
            parts.push(format!(
                "observations_unavailable={}",
                self.observations_unavailable.join(",")
            ));
        }
        parts.join("; ")
    }
}

fn safety_health_label(health: &impl std::fmt::Debug) -> String {
    match format!("{health:?}").as_str() {
        "Healthy" => "healthy".to_string(),
        "Quarantined" => "quarantined".to_string(),
        "Shutdown" => "shutdown".to_string(),
        other => other.to_ascii_lowercase(),
    }
}

fn safety_recovery_label(recovery: &impl std::fmt::Debug) -> String {
    match format!("{recovery:?}").as_str() {
        "None" => "none".to_string(),
        "ProcessRestart" => "process_restart".to_string(),
        other => other.to_ascii_lowercase(),
    }
}

fn safety_failure_label(failure: Option<&forge_core::GpuFailure>) -> Option<String> {
    failure.map(|failure| {
        format!(
            "cause={:?}; source={:?}; message={}; fault_epoch={}; observed_at_ns={}",
            failure.cause,
            failure.source,
            failure.message,
            failure.fault_epoch,
            failure.observed_at_ns
        )
    })
}

fn apply_process_safety(
    observation: &mut ProviderSafetyObservation,
    process: forge_core::GpuProcessSafetyObservation,
) {
    observation.process_restart_required = process.restart_required;
    observation.process_fault_epoch = process.fault_epoch;
    observation.process_failure = safety_failure_label(process.failure.as_ref());
}

/// Read the provider's process-wide safety latch independently of a model or
/// session.
pub fn provider_process_safety_observation() -> ProviderSafetyObservation {
    let mut observation = ProviderSafetyObservation {
        sampled_at_unix_ms: crate::profiling::now_unix_ms(),
        ..ProviderSafetyObservation::default()
    };
    apply_process_safety(&mut observation, forge_core::process_safety_observation());
    observation
}

/// Model-loading options exposed by the RAMforge adapter.
#[derive(Debug, Clone, PartialEq)]
pub struct ForgeCoreModelOptions {
    /// Ask libllama to validate tensor payloads while loading.
    pub check_tensors: bool,
    /// Offloaded transformer layers. `0` keeps the model on CPU.
    pub gpu_layers: u32,
    /// Native registry index of the GPU device; required when `gpu_layers > 0`.
    pub gpu_device_index: Option<usize>,
    /// Additional device index exposed to the context without offloading any
    /// model layers. Used by graph-integrated staging so the context owns a
    /// CUDA backend for substituted layer tensors.
    pub extra_device_index: Option<usize>,
    /// How the model file is mapped. The adapter defaults to an explicit
    /// file-backed mapping so weight residency stays reclaimable by the OS.
    pub load_mode: ModelLoadMode,
    /// Let libllama build CPU-specific repacked weight buffers. Disabling
    /// this keeps quantized weights in the file-backed mapping and removes a
    /// large anonymous allocation, at the cost of slower generic kernels.
    pub use_extra_bufts: bool,
    /// Native registry indices for multi-device offload. Empty or one entry
    /// preserves the single-device path; two or more entries require
    /// `gpu_layers > 0` and a split mode supported by the backend.
    pub gpu_device_indices: Vec<usize>,
    /// How offloaded layers are distributed across `gpu_device_indices`.
    pub split_mode: SplitMode,
    /// Index into the device list for the whole model under `SplitMode::None`.
    pub main_gpu: usize,
    /// Optional per-device offload proportions. Length must be at least the
    /// number of selected devices; entries must be finite and non-negative.
    pub tensor_split: Option<Vec<f32>>,
    /// Regex patterns for model tensor names that must stay in host (CPU)
    /// file-backed memory instead of the offloaded device model buffer.
    /// Generic caller-owned placement, forwarded to forgeCORE's loader
    /// `tensor_buft_overrides`; empty preserves the original loader behavior.
    pub host_resident_tensor_patterns: Vec<String>,
}

impl Default for ForgeCoreModelOptions {
    fn default() -> Self {
        Self {
            check_tensors: false,
            gpu_layers: 0,
            gpu_device_index: None,
            extra_device_index: None,
            load_mode: ModelLoadMode::Mmap,
            use_extra_bufts: true,
            gpu_device_indices: Vec::new(),
            split_mode: SplitMode::None,
            main_gpu: 0,
            tensor_split: None,
            host_resident_tensor_patterns: Vec::new(),
        }
    }
}

impl ForgeCoreModelOptions {
    /// Declare an explicit multi-device placement. The caller must still pass
    /// `gpu_layers > 0` and a compatible native device selection.
    pub fn with_devices(
        mut self,
        indices: Vec<usize>,
        split_mode: SplitMode,
        tensor_split: Option<Vec<f32>>,
    ) -> Self {
        self.gpu_device_indices = indices;
        self.split_mode = split_mode;
        self.tensor_split = tensor_split;
        self
    }
}

impl ForgeCoreModelOptions {
    /// Select the documented mmap mode that skips whole-file prefaulting.
    pub fn with_no_prefetch(mut self) -> Self {
        self.load_mode = ModelLoadMode::MmapNoPrefetch;
        self
    }

    /// Keep tensors matching these regex patterns in host (CPU) memory.
    pub fn with_host_resident_tensor_patterns(mut self, patterns: Vec<String>) -> Self {
        self.host_resident_tensor_patterns = patterns;
        self
    }
}

impl ForgeCoreModelOptions {
    fn validate(&self) -> Result<(), ForgeCoreAdapterError> {
        if self.host_resident_tensor_patterns.len() > 4096 {
            return Err(ForgeCoreAdapterError::Configuration(format!(
                "host-resident tensor pattern list has {} entries; at most 4096 are supported",
                self.host_resident_tensor_patterns.len()
            )));
        }
        for (index, pattern) in self.host_resident_tensor_patterns.iter().enumerate() {
            if pattern.is_empty() || pattern.len() > 4096 || pattern.as_bytes().contains(&0) {
                return Err(ForgeCoreAdapterError::Configuration(format!(
                    "host-resident tensor pattern {index} must be non-empty, at most 4096 bytes and contain no interior NUL"
                )));
            }
        }
        if self.gpu_device_indices.len() > 1 {
            if self.gpu_layers == 0 {
                return Err(ForgeCoreAdapterError::Configuration(
                    "multiple GPU devices require at least one offloaded layer".to_string(),
                ));
            }
            let mut unique = self.gpu_device_indices.clone();
            unique.sort_unstable();
            unique.dedup();
            if unique.len() != self.gpu_device_indices.len() {
                return Err(ForgeCoreAdapterError::Configuration(
                    "GPU device indices must be unique".to_string(),
                ));
            }
            if self.split_mode == SplitMode::None {
                return Err(ForgeCoreAdapterError::Configuration(
                    "multiple GPU devices require a layer, row, or tensor split mode".to_string(),
                ));
            }
            if let Some(split) = self.tensor_split.as_deref() {
                if split.len() < self.gpu_device_indices.len() {
                    return Err(ForgeCoreAdapterError::Configuration(format!(
                        "tensor split has {} entries for {} devices",
                        split.len(),
                        self.gpu_device_indices.len()
                    )));
                }
                if split.iter().any(|value| !value.is_finite() || *value < 0.0) {
                    return Err(ForgeCoreAdapterError::Configuration(
                        "tensor split entries must be finite and non-negative".to_string(),
                    ));
                }
                if split.iter().all(|value| *value == 0.0) {
                    return Err(ForgeCoreAdapterError::Configuration(
                        "tensor split must contain at least one positive entry".to_string(),
                    ));
                }
            }
        }
        if self.main_gpu >= self.gpu_device_indices.len().max(1) {
            return Err(ForgeCoreAdapterError::Configuration(format!(
                "main_gpu {} is outside the selected device list",
                self.main_gpu
            )));
        }
        Ok(())
    }
}

/// Metadata copied from the ForgeCore model handle for RAMforge diagnostics
/// and compatibility checks. The values are observations from ForgeCore, not
/// a second execution configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ForgeCoreModelMetadata {
    pub n_params: u64,
    pub vocab_size: u32,
    pub size_bytes: u64,
    pub context_length: u32,
    pub embedding_length: u32,
    pub layer_count: u32,
    pub head_count: u32,
    pub kv_head_count: u32,
    pub load_mode: ModelLoadMode,
    pub use_extra_bufts: bool,
    /// Effective non-CPU layers (transformer + output) reported after load.
    pub effective_gpu_layers: u32,
    /// Transformer layers assigned to non-CPU devices.
    pub gpu_transformer_layers: u32,
    /// Transformer layers retained on CPU.
    pub cpu_transformer_layers: u32,
    /// Effective output-layer device type label.
    pub output_device_type: String,
    pub description: String,
}

impl ForgeCoreModelMetadata {
    pub fn load_mode_label(&self) -> &'static str {
        match self.load_mode {
            ModelLoadMode::Auto => "auto",
            ModelLoadMode::NoMmap => "none",
            ModelLoadMode::Mmap => "mmap",
            ModelLoadMode::MmapNoPrefetch => "mmap-no-prefetch",
            ModelLoadMode::Mlock => "mlock",
            ModelLoadMode::MmapMlock => "mmap+mlock",
        }
    }

    pub fn weight_repacking_label(&self) -> &'static str {
        if self.use_extra_bufts {
            "enabled (anonymous CPU repack buffers)"
        } else {
            "disabled (quantized weights stay file-backed)"
        }
    }
}

/// RAMforge-owned handle for one ForgeCore/libllama model.
///
/// The selected device is retained explicitly so diagnostics cannot confuse
/// selection with residency. Cloning this wrapper only shares ForgeCore's
/// native model; it does not copy weights.
#[derive(Debug, Clone)]
pub struct ForgeCoreModel {
    model: Model,
    path: PathBuf,
    metadata: ForgeCoreModelMetadata,
    device: DeviceInfo,
    execution: ExecutionConfig,
}

impl ForgeCoreModel {
    /// Load a model through ForgeCore/libllama using an explicit CPU load.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, ForgeCoreAdapterError> {
        Self::load_with_options(path, ForgeCoreModelOptions::default())
    }

    /// Load a model through ForgeCore with the adapter's default options.
    pub fn load_with_options(
        path: impl AsRef<Path>,
        options: ForgeCoreModelOptions,
    ) -> Result<Self, ForgeCoreAdapterError> {
        let mut execution = ExecutionConfig::cpu_default();
        execution.check_tensors = options.check_tensors;
        let registry = DeviceRegistry::cpu_only();
        let selected = registry
            .select(&DeviceSelection::Cpu)
            .map_err(|error| ForgeCoreAdapterError::DeviceSelection(error.to_string()))?;
        options.validate()?;
        Self::load_native(path, options, execution, selected.info().clone())
    }

    /// Load using an explicit static device selection. A non-selectable device
    /// fails explicitly rather than being initialized and silently run on CPU.
    pub fn load_for_execution(
        path: impl AsRef<Path>,
        execution: ExecutionConfig,
        registry: &DeviceRegistry,
    ) -> Result<Self, ForgeCoreAdapterError> {
        let check_tensors = execution.check_tensors;
        Self::load_for_execution_with_options(
            path,
            execution,
            registry,
            ForgeCoreModelOptions {
                check_tensors,
                ..ForgeCoreModelOptions::default()
            },
        )
    }

    /// Load with explicit adapter options while keeping the same device
    /// validation as [`Self::load_for_execution`].
    pub fn load_for_execution_with_options(
        path: impl AsRef<Path>,
        execution: ExecutionConfig,
        registry: &DeviceRegistry,
        options: ForgeCoreModelOptions,
    ) -> Result<Self, ForgeCoreAdapterError> {
        let selected = match execution.resolve(registry) {
            Ok(selected) => selected,
            Err(ExecutionConfigError::DeviceSelection(
                DeviceSelectionError::DeviceNotSelectable { id, reason },
            )) if !matches!(&execution.device, &DeviceSelection::Cpu) => {
                return Err(ForgeCoreAdapterError::UnsupportedDevice(format!(
                    "selected device {id} is not supported by RAMforge's current ForgeCore adapter: {reason}; no CPU fallback"
                )));
            }
            Err(ExecutionConfigError::DeviceSelection(error)) => {
                return Err(ForgeCoreAdapterError::DeviceSelection(error.to_string()));
            }
            Err(error) => return Err(ForgeCoreAdapterError::Configuration(error.to_string())),
        };
        if selected.info().capabilities.model_execution != CapabilityState::Supported {
            return Err(ForgeCoreAdapterError::UnsupportedDevice(format!(
                "selected {} ({}) is not enabled by RAMforge's ForgeCore adapter; no CPU fallback",
                selected.info().kind,
                selected.info().id
            )));
        }
        options.validate()?;
        // The resolved execution device must match the native placement we
        // will request; never silently load a CPU model for a GPU selection
        // (or a different GPU than the one that was validated).
        let selected_index = selected.info().registry_index;
        if options.gpu_layers == 0 {
            if !selected.info().is_cpu() {
                return Err(ForgeCoreAdapterError::Configuration(format!(
                    "execution selected non-CPU device {} but gpu_layers is 0; set gpu_layers > 0 for GPU execution or select the CPU device",
                    selected.info().id
                )));
            }
        } else {
            if selected.info().is_cpu() {
                return Err(ForgeCoreAdapterError::Configuration(format!(
                    "execution selected CPU device {} but gpu_layers is {}; select a GPU device or set gpu_layers to 0",
                    selected.info().id, options.gpu_layers
                )));
            }
            let selected_index = selected_index.ok_or_else(|| {
                ForgeCoreAdapterError::Configuration(format!(
                    "selected GPU device {} has no native registry index",
                    selected.info().id
                ))
            })?;
            let requested_indices = if options.gpu_device_indices.is_empty() {
                options
                    .gpu_device_index
                    .map(|index| vec![index])
                    .unwrap_or_default()
            } else {
                options.gpu_device_indices.clone()
            };
            if !requested_indices.contains(&selected_index) {
                return Err(ForgeCoreAdapterError::Configuration(format!(
                    "execution selected GPU registry index {selected_index} but model options requested device indices {requested_indices:?}"
                )));
            }
        }
        Self::load_native(path, options, execution, selected.info().clone())
    }

    fn load_native(
        path: impl AsRef<Path>,
        options: ForgeCoreModelOptions,
        execution: ExecutionConfig,
        device: DeviceInfo,
    ) -> Result<Self, ForgeCoreAdapterError> {
        let path = path.as_ref().to_path_buf();
        let mut model_options = ModelOptions::default();
        if options.gpu_layers == 0 {
            if options.gpu_device_index.is_some() {
                return Err(ForgeCoreAdapterError::Configuration(
                    "GPU device selected with zero offloaded layers".to_string(),
                ));
            }
            model_options.gpu_layers = GpuLayers::Cpu;
            // A CUDA-enabled build still prepares the default device list,
            // which can allocate CUDA compute buffers even with zero offloaded
            // layers. Pin the CPU device explicitly so a CPU plan is truly
            // CPU-only.
            let native_devices = forge_core::enumerate_devices();
            let native_cpu = native_devices
                .iter()
                .find(|candidate| candidate.device_type == forge_core::DeviceType::Cpu)
                .cloned()
                .ok_or_else(|| {
                    ForgeCoreAdapterError::DeviceSelection(
                        "CPU device disappeared from the native registry".to_string(),
                    )
                })?;
            let mut devices = vec![native_cpu];
            if let Some(extra) = options.extra_device_index {
                let extra_device = native_devices
                    .iter()
                    .find(|candidate| candidate.index == extra)
                    .cloned()
                    .ok_or_else(|| {
                        ForgeCoreAdapterError::DeviceSelection(format!(
                            "extra staging device index {extra} is unavailable"
                        ))
                    })?;
                if extra_device.device_type != forge_core::DeviceType::Cpu {
                    devices.push(extra_device);
                }
            }
            if devices.len() > 1 {
                model_options.split_mode = SplitMode::Layer;
            } else {
                model_options.split_mode = SplitMode::None;
            }
            model_options.main_gpu = 0;
            model_options.devices = Some(devices);
        } else {
            if device.is_cpu() {
                return Err(ForgeCoreAdapterError::Configuration(
                    "GPU layers requested on a CPU device".to_string(),
                ));
            }
            let selected_indices = if options.gpu_device_indices.is_empty() {
                vec![options.gpu_device_index.ok_or_else(|| {
                    ForgeCoreAdapterError::Configuration(
                        "GPU layers requested without a native device index".to_string(),
                    )
                })?]
            } else {
                options.gpu_device_indices.clone()
            };
            let registry = forge_core::enumerate_devices();
            let mut native_devices = Vec::with_capacity(selected_indices.len());
            for index in &selected_indices {
                let native_device = registry
                    .iter()
                    .find(|candidate| candidate.index == *index)
                    .cloned()
                    .ok_or_else(|| {
                        ForgeCoreAdapterError::DeviceSelection(format!(
                            "GPU registry index {index} is no longer available"
                        ))
                    })?;
                if matches!(native_device.device_type, forge_core::DeviceType::Cpu) {
                    return Err(ForgeCoreAdapterError::DeviceSelection(format!(
                        "registry index {index} is CPU, not an offload device"
                    )));
                }
                native_devices.push(native_device);
            }
            model_options.gpu_layers = GpuLayers::Count(options.gpu_layers);
            model_options.split_mode = if native_devices.len() > 1 {
                options.split_mode
            } else {
                SplitMode::None
            };
            model_options.main_gpu = options.main_gpu.min(native_devices.len().saturating_sub(1));
            model_options.tensor_split = options.tensor_split.clone();
            model_options.devices = Some(native_devices);
        }
        model_options.check_tensors = options.check_tensors;
        model_options.load_mode = options.load_mode;
        model_options.use_extra_bufts = Some(options.use_extra_bufts);
        model_options.host_resident_tensor_patterns = options.host_resident_tensor_patterns.clone();
        let model = Model::load_with_options(&path, &model_options)
            .map_err(|error| ForgeCoreAdapterError::Model(error.to_string()))?;

        let metadata = ForgeCoreModelMetadata {
            n_params: model.n_params(),
            vocab_size: model
                .vocab_size()
                .map_err(|error| ForgeCoreAdapterError::Model(error.to_string()))?,
            size_bytes: model.size_bytes(),
            context_length: model
                .n_ctx_train()
                .map_err(|error| ForgeCoreAdapterError::Model(error.to_string()))?,
            embedding_length: model
                .n_embd()
                .map_err(|error| ForgeCoreAdapterError::Model(error.to_string()))?,
            layer_count: model
                .n_layer()
                .map_err(|error| ForgeCoreAdapterError::Model(error.to_string()))?,
            head_count: model
                .n_head()
                .map_err(|error| ForgeCoreAdapterError::Model(error.to_string()))?,
            kv_head_count: model
                .n_head_kv()
                .map_err(|error| ForgeCoreAdapterError::Model(error.to_string()))?,
            load_mode: options.load_mode,
            use_extra_bufts: options.use_extra_bufts,
            description: model
                .description()
                .map_err(|error| ForgeCoreAdapterError::Model(error.to_string()))?,
            effective_gpu_layers: model
                .effective_gpu_layers()
                .map_err(|error| ForgeCoreAdapterError::Model(error.to_string()))?,
            gpu_transformer_layers: 0,
            cpu_transformer_layers: 0,
            output_device_type: format!(
                "{:?}",
                model
                    .output_device_type()
                    .map_err(|error| ForgeCoreAdapterError::Model(error.to_string()))?
            )
            .to_ascii_lowercase(),
        };

        let layer_count = metadata.layer_count;
        let mut gpu_transformer_layers = 0u32;
        for layer in 0..layer_count {
            let device_type = model
                .layer_device_type(layer)
                .map_err(|error| ForgeCoreAdapterError::Model(error.to_string()))?;
            if !matches!(device_type, forge_core::DeviceType::Cpu) {
                gpu_transformer_layers += 1;
            }
        }
        let cpu_transformer_layers = layer_count.saturating_sub(gpu_transformer_layers);
        let mut metadata = metadata;
        metadata.gpu_transformer_layers = gpu_transformer_layers;
        metadata.cpu_transformer_layers = cpu_transformer_layers;

        Ok(Self {
            model,
            path,
            metadata,
            device,
            execution,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn metadata(&self) -> &ForgeCoreModelMetadata {
        &self.metadata
    }

    /// Read-only tensor inventory for one `blk.N` layer.
    pub fn layer_staging_plan(
        &self,
        layer: u32,
    ) -> Result<forge_core::LayerStagingPlan, ForgeCoreAdapterError> {
        self.model
            .layer_staging_plan(layer)
            .map_err(|error| ForgeCoreAdapterError::Model(error.to_string()))
    }

    /// Native device label for one transformer layer.
    pub fn layer_device_label(&self, layer: u32) -> Result<String, ForgeCoreAdapterError> {
        Ok(format!(
            "{:?}",
            self.model
                .layer_device_type(layer)
                .map_err(|error| ForgeCoreAdapterError::Model(error.to_string()))?
        )
        .to_ascii_lowercase())
    }

    /// Whether the native model placed this transformer layer on CPU.
    pub fn layer_is_cpu(&self, layer: u32) -> Result<bool, ForgeCoreAdapterError> {
        self.model
            .layer_device_type(layer)
            .map(|device| matches!(device, forge_core::DeviceType::Cpu))
            .map_err(|error| ForgeCoreAdapterError::Model(error.to_string()))
    }

    /// Read a bounded byte range from a named model tensor. The caller must
    /// ensure no context is executing (this wrapper is quiescence-checked by
    /// the caller; the native read mutates no tensor storage).
    pub fn read_tensor_bytes(
        &self,
        name: &str,
        offset: u64,
        out: &mut [u8],
    ) -> Result<(), ForgeCoreAdapterError> {
        self.model
            .read_tensor_bytes(name, offset, out)
            .map_err(|error| ForgeCoreAdapterError::Model(error.to_string()))
    }

    /// Read-only tensor-to-buffer ownership for this loaded model.
    pub fn tensor_storage(
        &self,
    ) -> Result<Vec<forge_core::TensorStorageInfo>, ForgeCoreAdapterError> {
        self.model
            .tensor_storage()
            .map_err(|error| ForgeCoreAdapterError::Model(error.to_string()))
    }

    /// Native model-only allocation breakdown. Context/compute fields are zero.
    pub fn memory_breakdown(&self) -> Result<Vec<forge_core::BufferMemory>, ForgeCoreAdapterError> {
        self.model
            .memory_breakdown()
            .map_err(|error| ForgeCoreAdapterError::Model(error.to_string()))
    }

    /// Release resident pages from this model's file-backed mappings.
    ///
    /// Must not be called while a decode is in progress. This never unmaps
    /// memory or invalidates tensor pointers; later access refaults pages.
    pub fn release_mapping_pages(&mut self) -> Result<(), ForgeCoreAdapterError> {
        self.model
            .release_mapping_pages()
            .map_err(map_residency_error)
    }

    /// Owned tensor-to-mapping metadata for layer grouping/reporting.
    pub fn tensor_mappings(&self) -> Result<Vec<TensorMappingInfo>, ForgeCoreAdapterError> {
        self.model
            .tensor_mappings()
            .map_err(|error| ForgeCoreAdapterError::Model(error.to_string()))
    }

    /// Release pages for selected tensor indices. Shared pages are skipped by
    /// the native layer; this never unmaps or invalidates tensor pointers.
    pub fn release_tensor_pages(
        &mut self,
        indices: &[i32],
    ) -> Result<PageReleaseResult, ForgeCoreAdapterError> {
        self.model
            .release_tensor_pages(indices)
            .map_err(map_residency_error)
    }

    /// Best-effort page prefetch for selected tensor indices.
    pub fn prefetch_tensor_pages(&mut self, indices: &[i32]) -> Result<u64, ForgeCoreAdapterError> {
        self.model
            .prefetch_tensor_pages(indices)
            .map_err(|error| ForgeCoreAdapterError::Model(error.to_string()))
    }

    pub fn device(&self) -> &DeviceInfo {
        &self.device
    }

    pub fn execution_config(&self) -> &ExecutionConfig {
        &self.execution
    }

    pub fn native_contract_version() -> u32 {
        Model::residency_contract_version()
    }

    pub fn instance_id(&self) -> u64 {
        self.model.instance_id()
    }

    /// Borrow ForgeCore's native tokenizer over the loaded model.
    ///
    /// This is a read-only view of the immutable vocabulary/tokenizer state;
    /// it never executes model graphs or changes context state.
    pub fn open_tokenizer(&self) -> Result<forge_core::Tokenizer<'_>, ForgeCoreAdapterError> {
        forge_core::Tokenizer::open(&self.model).map_err(map_tokenizer_error)
    }

    /// Read-only metadata from the provider's native tokenizer.
    pub fn tokenizer_info(&self) -> Result<ForgeCoreTokenizerInfo, ForgeCoreAdapterError> {
        let tokenizer = self.open_tokenizer()?;
        let special = tokenizer.special_tokens();
        Ok(ForgeCoreTokenizerInfo {
            n_vocab: tokenizer.n_vocab(),
            vocab_type: format!("{:?}", tokenizer.vocab_type()),
            adds_bos: tokenizer.adds_bos(),
            adds_eos: tokenizer.adds_eos(),
            bos_id: special.bos,
            eos_id: special.eos,
            eot_id: special.eot,
            sep_id: special.sep,
            nl_id: special.nl,
            pad_id: special.pad,
            mask_id: special.mask,
        })
    }

    /// Encode text through the provider's native tokenizer.
    pub fn tokenize_text(
        &self,
        text: &str,
        add_special: bool,
        parse_special: bool,
    ) -> Result<Vec<u32>, ForgeCoreAdapterError> {
        let tokenizer = self.open_tokenizer()?;
        let mut options = forge_core::EncodeOptions::default();
        options.add_special = add_special;
        options.parse_special = parse_special;
        tokenizer
            .encode(text, &options)
            .map_err(map_tokenizer_error)
    }

    /// Decode token IDs through the provider's native tokenizer.
    pub fn detokenize_text(
        &self,
        tokens: &[u32],
        remove_special: bool,
        unparse_special: bool,
    ) -> Result<String, ForgeCoreAdapterError> {
        let tokenizer = self.open_tokenizer()?;
        let mut options = forge_core::DecodeOptions::default();
        options.remove_special = remove_special;
        options.unparse_special = unparse_special;
        tokenizer
            .decode(tokens, &options)
            .map_err(map_tokenizer_error)
    }

    /// Read-only MoE expert metadata and static binding generation.
    pub fn expert_info(&self) -> Result<ModelExpertInfo, ForgeCoreAdapterError> {
        self.model.expert_info().map_err(map_expert_error)
    }

    /// Routed and shared expert tensor descriptors with native layout facts.
    pub fn expert_tensors(&self) -> Result<Vec<ExpertTensorInfo>, ForgeCoreAdapterError> {
        self.model.expert_tensors().map_err(map_expert_error)
    }

    pub fn lifetime_state(&self) -> Result<ModelLifetimeState, ForgeCoreAdapterError> {
        self.model
            .lifetime_state()
            .map_err(|error| ForgeCoreAdapterError::Model(error.to_string()))
    }

    /// Read-only provider safety snapshot for this loaded model plus process
    /// latch. Never infers health from configuration; provider facts are
    /// copied as reported.
    pub fn provider_safety_observation(&self) -> ProviderSafetyObservation {
        let model = self.model.safety_observation();
        let process = forge_core::process_safety_observation();
        let mut observation = ProviderSafetyObservation {
            model_instance_id: Some(model.instance_id),
            model_health: Some(safety_health_label(&model.health)),
            model_recovery: Some(safety_recovery_label(&model.recovery)),
            model_fault_epoch: Some(model.fault_epoch),
            model_failure: safety_failure_label(model.failure.as_ref()),
            quarantined_contexts: Some(model.quarantined_contexts),
            model_can_open_context: Some(model.can_open_context),
            model_can_mutate_mappings: Some(model.can_mutate_mappings),
            model_can_destroy_cleanly: Some(model.can_destroy_cleanly),
            observations_unavailable: Vec::new(),
            sampled_at_unix_ms: crate::profiling::now_unix_ms(),
            ..ProviderSafetyObservation::default()
        };
        apply_process_safety(&mut observation, process);
        observation
    }

    /// Open a context using the selected execution configuration.
    /// Open a context with the explicit context policy. Earlier revisions
    /// silently used `ForgeCoreContextOptions::default()` here, which discarded
    /// the caller's batch, sequence, KV and flash-attention settings.
    pub fn open_selected_context(
        &self,
        config: &ContextConfig,
    ) -> Result<ForgeCoreSession, ForgeCoreAdapterError> {
        config
            .validate()
            .map_err(ForgeCoreAdapterError::Configuration)?;
        self.open_context(ForgeCoreContextOptions {
            n_ctx: self.execution.context_length,
            n_threads: self.execution.cpu_thread_count,
            n_threads_batch: config.threads_batch.map(|value| value as usize),
            n_batch: config.batch_tokens,
            n_ubatch: config.ubatch_tokens,
            n_seq_max: config.sequence_max,
            kv_unified: config.kv_unified,
            kv_type_k: config.kv_type_k.unwrap_or_default(),
            kv_type_v: config.kv_type_v.unwrap_or_default(),
            flash_attn: config.flash_attn.unwrap_or_default(),
            offload_kqv: config.offload_kqv,
            op_offload: config.op_offload,
            ..ForgeCoreContextOptions::default()
        })
    }

    /// Open a context. The returned session owns a shared model handle, so its
    /// lifetime is independent of this wrapper value.
    pub fn open_context(
        &self,
        options: ForgeCoreContextOptions,
    ) -> Result<ForgeCoreSession, ForgeCoreAdapterError> {
        options.validate()?;
        // ContextOptions is non-exhaustive in current ForgeCore: start from
        // its verified defaults and override every RAMforge-owned field.
        let mut context_options = forge_core::ContextOptions::default();
        context_options.n_ctx = options.n_ctx.unwrap_or(0);
        context_options.n_threads = u32::try_from(options.n_threads).map_err(|_| {
            ForgeCoreAdapterError::Configuration(format!(
                "CPU thread count {} exceeds ForgeCore's u32 limit",
                options.n_threads
            ))
        })?;
        if let Some(threads_batch) = options.n_threads_batch {
            context_options.n_threads_batch = u32::try_from(threads_batch).map_err(|_| {
                ForgeCoreAdapterError::Configuration(
                    "batch thread count exceeds ForgeCore's u32 limit".to_string(),
                )
            })?;
        }
        if let Some(batch) = options.n_batch {
            context_options.n_batch = batch;
        }
        if let Some(ubatch) = options.n_ubatch {
            context_options.n_ubatch = ubatch;
        }
        if let Some(sequences) = options.n_seq_max {
            context_options.n_seq_max = sequences;
        }
        if let Some(unified) = options.kv_unified {
            context_options.kv_unified = unified;
        }
        if let Some(outputs) = options.n_outputs_max {
            context_options.n_outputs_max = outputs;
        }
        if let Some(outputs) = options.n_outputs_max_per_seq {
            context_options.n_outputs_max_per_seq = outputs;
        }
        if let Some(offload) = options.offload_kqv {
            context_options.offload_kqv = offload;
        }
        if let Some(offload) = options.op_offload {
            context_options.op_offload = offload;
        }
        context_options.type_k = native_kv_type(options.kv_type_k);
        context_options.type_v = native_kv_type(options.kv_type_v);
        context_options.flash_attn = native_flash_attention(options.flash_attn);
        context_options.paged_kv = options.paged_kv;
        context_options.moe_cache_size = options.moe_cache_size;
        context_options.moe_cache_cpu_share = options.moe_cache_cpu_share;
        context_options.trace = options
            .trace_max_events
            .map(|max_events| ContextTraceOptions { max_events });
        context_options.routing = options.routing;
        let context = Context::open(&self.model, &context_options)
            .map_err(|error| ForgeCoreAdapterError::Context(error.to_string()))?;

        Ok(ForgeCoreSession {
            model: self.clone(),
            context,
            options,
            decode_successes: 0,
            decode_failures: 0,
        })
    }
}

/// Context options accepted by the RAMforge adapter.
///
/// `None` on an optional field preserves ForgeCore's verified default. Fields
/// are validated here before any native call and then forwarded explicitly;
/// the adapter never reports a requested value as effective without native
/// readback (batch, micro-batch, sequences, and threads are readable, KV
/// dtypes are not at the pinned revision).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ForgeCoreContextOptions {
    /// `None` selects the model's training context length. `Some(value)`
    /// requests that explicit length from ForgeCore.
    pub n_ctx: Option<u32>,
    /// CPU worker count forwarded to ForgeCore/libllama.
    pub n_threads: usize,
    /// Batch worker count. `None` follows `n_threads` natively.
    pub n_threads_batch: Option<usize>,
    /// Logical batch size. `None` preserves the native default.
    pub n_batch: Option<u32>,
    /// Physical micro-batch size. `None` preserves the native default.
    pub n_ubatch: Option<u32>,
    /// Maximum distinct sequences. `None` preserves the native default.
    pub n_seq_max: Option<u32>,
    /// Use one unified KV buffer across sequences. `None` preserves the native
    /// default (`false`: split per-sequence storage at the pinned revision).
    pub kv_unified: Option<bool>,
    /// Graph-sizing hint: maximum outputs per micro-batch.
    pub n_outputs_max: Option<u32>,
    /// Graph-sizing hint: maximum outputs per sequence. Multi-token
    /// verification requires this to be at least the batch length.
    pub n_outputs_max_per_seq: Option<u32>,
    /// K cache element type.
    pub kv_type_k: KvCacheType,
    /// V cache element type.
    pub kv_type_v: KvCacheType,
    /// Flash-attention selection.
    pub flash_attn: FlashAttentionMode,
    /// Permit KQV/KV buffers on a GPU. `None` preserves the native default.
    pub offload_kqv: Option<bool>,
    /// Permit scheduler op offload. `None` preserves the native default.
    pub op_offload: Option<bool>,
    /// Opt-in bounded scheduler eval trace size. `None` preserves the plain
    /// decode path with no callback installed.
    pub trace_max_events: Option<usize>,
    /// Opt-in read-only expert-routing observation. CPU model execution only.
    pub routing: Option<ExpertRoutingOptions>,
    /// Opt-in forgeCORE R12.4 paged-KV context mode. When true the context
    /// allocates no contiguous KV attention cache and requires explicit paged
    /// block/sequence tables before decode. Default false preserves existing
    /// contiguous-KV behavior.
    pub paged_kv: bool,
    /// Native device cache budget in bytes for routed experts kept in host
    /// memory (`0` disables). Forwarded to forgeCORE's context
    /// `moe_cache_size`; native allocates the cache per device and reports it
    /// in the context memory breakdown.
    pub moe_cache_size: usize,
    /// Share (`0.0..=1.0`) of MoE cache misses computed on the CPU instead of
    /// uploaded. `0.0` uploads every miss. Requires `moe_cache_size > 0`.
    pub moe_cache_cpu_share: f32,
}

impl Default for ForgeCoreContextOptions {
    fn default() -> Self {
        Self {
            n_ctx: None,
            n_threads: 1,
            n_threads_batch: None,
            n_batch: None,
            n_ubatch: None,
            n_seq_max: None,
            kv_unified: None,
            n_outputs_max: None,
            n_outputs_max_per_seq: None,
            kv_type_k: KvCacheType::F16,
            kv_type_v: KvCacheType::F16,
            flash_attn: FlashAttentionMode::Auto,
            offload_kqv: None,
            op_offload: None,
            trace_max_events: None,
            routing: None,
            paged_kv: false,
            moe_cache_size: 0,
            moe_cache_cpu_share: 0.0,
        }
    }
}

impl ForgeCoreContextOptions {
    fn validate(self) -> Result<(), ForgeCoreAdapterError> {
        if self.n_threads == 0 {
            return Err(ForgeCoreAdapterError::Configuration(
                "CPU thread count must be greater than zero".to_string(),
            ));
        }
        if self.n_threads > u32::MAX as usize {
            return Err(ForgeCoreAdapterError::Configuration(format!(
                "CPU thread count {} exceeds ForgeCore's u32 limit",
                self.n_threads
            )));
        }
        if let Some(threads) = self.n_threads_batch {
            if threads == 0 || threads > u32::MAX as usize {
                return Err(ForgeCoreAdapterError::Configuration(
                    "batch thread count must be between 1 and u32::MAX".to_string(),
                ));
            }
        }
        if self.n_batch == Some(0) {
            return Err(ForgeCoreAdapterError::Configuration(
                "batch tokens must be greater than zero".to_string(),
            ));
        }
        if self.n_ubatch == Some(0) {
            return Err(ForgeCoreAdapterError::Configuration(
                "micro-batch tokens must be greater than zero".to_string(),
            ));
        }
        if let (Some(batch), Some(ubatch)) = (self.n_batch, self.n_ubatch) {
            if ubatch > batch {
                return Err(ForgeCoreAdapterError::Configuration(format!(
                    "micro-batch {ubatch} exceeds batch {batch}"
                )));
            }
        }
        if let Some(sequences) = self.n_seq_max {
            if sequences == 0 || sequences > 256 {
                return Err(ForgeCoreAdapterError::Configuration(
                    "sequence count must be between 1 and 256".to_string(),
                ));
            }
        }
        if self.kv_type_v.is_quantized() && self.flash_attn == FlashAttentionMode::Disabled {
            return Err(ForgeCoreAdapterError::Configuration(
                "a quantized V cache requires flash attention".to_string(),
            ));
        }
        if self.n_ctx == Some(0) {
            return Err(ForgeCoreAdapterError::Configuration(
                "explicit context length must be greater than zero".to_string(),
            ));
        }
        if self.trace_max_events == Some(0) {
            return Err(ForgeCoreAdapterError::Configuration(
                "trace_max_events must be greater than zero".to_string(),
            ));
        }
        if !self.moe_cache_cpu_share.is_finite() || !(0.0..=1.0).contains(&self.moe_cache_cpu_share)
        {
            return Err(ForgeCoreAdapterError::Configuration(
                "moe_cache_cpu_share must be finite and in 0.0..=1.0".to_string(),
            ));
        }
        if self.moe_cache_size == 0 && self.moe_cache_cpu_share != 0.0 {
            return Err(ForgeCoreAdapterError::Configuration(
                "moe_cache_cpu_share requires moe_cache_size > 0".to_string(),
            ));
        }
        Ok(())
    }
}

fn native_kv_type(value: KvCacheType) -> DType {
    match value {
        KvCacheType::F32 => DType::F32,
        KvCacheType::F16 => DType::F16,
        KvCacheType::BF16 => DType::BF16,
        KvCacheType::Q8_0 => DType::Q8_0,
        KvCacheType::Q5_1 => DType::Q5_1,
        KvCacheType::Q5_0 => DType::Q5_0,
        KvCacheType::Q4_1 => DType::Q4_1,
        KvCacheType::Q4_0 => DType::Q4_0,
    }
}

fn native_flash_attention(value: FlashAttentionMode) -> FlashAttnType {
    match value {
        FlashAttentionMode::Auto => FlashAttnType::Auto,
        FlashAttentionMode::Enabled => FlashAttnType::Enabled,
        FlashAttentionMode::Disabled => FlashAttnType::Disabled,
    }
}

/// Requested context settings plus native readback for this live session.
///
/// KV dtypes have no native getter at the pinned revision, so they are
/// reported as requested-and-forwarded rather than independently verified.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ForgeCoreContextConfiguration {
    pub requested: ForgeCoreContextOptions,
    pub effective_context_tokens: u32,
    pub effective_batch_tokens: u32,
    pub effective_ubatch_tokens: u32,
    pub effective_sequence_max: u32,
    pub effective_threads: u32,
    pub effective_threads_batch: u32,
    pub kv_types_native_readback: bool,
}

/// Owned logits returned by a ForgeCore decode.
///
/// `values` is copied from ForgeCore's owned `Logits` object before the
/// adapter returns. RAMforge's sampler may therefore read it without holding
/// a native context borrow.
#[derive(Debug, Clone, PartialEq)]
pub struct ForgeCoreLogits {
    token_index: usize,
    values: Vec<f32>,
}

impl ForgeCoreLogits {
    pub fn token_index(&self) -> usize {
        self.token_index
    }

    pub fn values(&self) -> &[f32] {
        &self.values
    }

    pub fn n_vocab(&self) -> usize {
        self.values.len()
    }
}

/// One RAMforge-owned session over ForgeCore's model/context/batch/decode API.
#[derive(Debug)]
pub struct ForgeCoreSession {
    model: ForgeCoreModel,
    context: Context,
    options: ForgeCoreContextOptions,
    decode_successes: u64,
    decode_failures: u64,
}

/// One sequence contribution to a mixed continuous batch. A prefill step
/// carries several prompt tokens; a decode step carries the single next
/// token. `want_logits` requests the logits of this step's last token.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ForgeCoreContinuousStep {
    pub sequence: u32,
    pub tokens: Vec<u32>,
    pub start_position: u32,
    pub want_logits: bool,
}

impl ForgeCoreSession {
    pub fn model(&self) -> &ForgeCoreModel {
        &self.model
    }

    pub fn device(&self) -> &DeviceInfo {
        self.model.device()
    }

    pub fn execution_config(&self) -> &ExecutionConfig {
        self.model.execution_config()
    }

    pub fn context_options(&self) -> ForgeCoreContextOptions {
        self.options
    }

    /// Requested settings plus native readback for this live session.
    pub fn effective_context_configuration(&self) -> ForgeCoreContextConfiguration {
        ForgeCoreContextConfiguration {
            requested: self.options,
            effective_context_tokens: self.context.n_ctx(),
            effective_batch_tokens: self.context.n_batch(),
            effective_ubatch_tokens: self.context.n_ubatch(),
            effective_sequence_max: self.context.n_seq_max(),
            effective_threads: self.context.n_threads(),
            effective_threads_batch: self.context.n_threads_batch(),
            kv_types_native_readback: false,
        }
    }

    /// Provider-owned safety observation for this live context, its model and
    /// the process latch. Read-only; available after quarantine.
    pub fn provider_safety_observation(&self) -> ProviderSafetyObservation {
        let context = self.context.safety_observation();
        let model = self.model.provider_safety_observation();
        ProviderSafetyObservation {
            context_id: Some(context.context_id),
            context_health: Some(safety_health_label(&context.health)),
            context_recovery: Some(safety_recovery_label(&context.recovery)),
            context_fault_epoch: Some(context.fault_epoch),
            context_failure: safety_failure_label(context.failure.as_ref()),
            quarantined_gpu_scopes: Some(context.quarantined_gpu_scopes),
            context_can_decode: Some(context.can_decode),
            context_can_destroy_cleanly: Some(context.can_destroy_cleanly),
            context_failures_observed: Some(context.counters.failures_observed),
            context_operations_retained: Some(context.counters.operations_retained),
            context_resources_quarantined: Some(context.counters.resources_quarantined),
            sampled_at_unix_ms: crate::profiling::now_unix_ms(),
            ..model
        }
    }

    /// RAMforge adapter-boundary decode call accounting for this session.
    /// Counts native decode-batch invocations only; wrapper/observation work is
    /// measured separately by the service.
    pub fn decode_statistics(&self) -> (u64, u64) {
        (self.decode_successes, self.decode_failures)
    }

    fn decode_batch(&mut self, batch: &forge_core::Batch) -> Result<(), ForgeCoreAdapterError> {
        match self.context.decode(batch) {
            Ok(()) => {
                self.decode_successes = self.decode_successes.saturating_add(1);
                Ok(())
            }
            Err(error) => {
                self.decode_failures = self.decode_failures.saturating_add(1);
                Err(ForgeCoreAdapterError::Decode(error.to_string()))
            }
        }
    }

    /// Read-only provider mutation-integrity policy for this session's context.
    /// When a model-level CUDA paged-KV session is active, forgeCORE owns
    /// sequence/block state and generic `Context::memory()` mutations are
    /// refused; use the provider `gpu_paged_kv_*` APIs instead.
    pub fn memory_mutation_integrity(&self) -> MemoryMutationIntegrityObservation {
        self.context.memory_mutation_integrity()
    }

    /// True while forgeCORE requires provider-owned paged-KV mutations for this
    /// context (a model-level GPU paged-KV session is open).
    pub fn provider_owned_paged_kv_active(&self) -> bool {
        self.memory_mutation_integrity().provider_owned_mutations_required
    }

    fn ensure_native_kv_mutation_allowed(
        &self,
        operation: &str,
    ) -> Result<(), ForgeCoreAdapterError> {
        if self.provider_owned_paged_kv_active() {
            return Err(ForgeCoreAdapterError::State(format!(
                "{operation} refused before native mutation: provider-owned paged-KV is active; generic Memory/state mutations are rejected by forgeCORE and callers must use the provider gpu_paged_kv_* APIs"
            )));
        }
        Ok(())
    }

    /// Clear the KV cache while keeping the context and any staged layer
    /// allocations alive. Native memory objects are owned by the context.
    ///
    /// This compatibility wrapper never performs a generic `Memory::clear`
    /// when provider-owned paged-KV is active; use [`Self::try_clear_kv`] when
    /// the refusal must be observable.
    pub fn clear_kv(&mut self) {
        let _ = self.try_clear_kv();
    }

    /// Fallible KV clear. Refuses before calling generic `Memory::clear` when a
    /// model-level CUDA paged-KV session is active; provider-owned sequence
    /// cleanup must go through the provider paged-KV APIs.
    pub fn try_clear_kv(&mut self) -> Result<(), ForgeCoreAdapterError> {
        self.ensure_native_kv_mutation_allowed("clear KV")?;
        let Some(mut memory) = self.context.memory() else {
            return Ok(());
        };
        memory
            .try_clear(true)
            .map_err(|error| ForgeCoreAdapterError::Context(error.to_string()))
    }

    pub fn context_length(&self) -> u32 {
        self.context.n_ctx()
    }

    /// Effective per-sequence context length reported by the native context.
    pub fn context_length_per_sequence(&self) -> u32 {
        self.context.n_ctx_seq()
    }

    /// Allocate independent CUDA storage for one layer (before first graph).
    pub fn stage_layer_cuda(&self, layer: u32) -> Result<(), ForgeCoreAdapterError> {
        self.context
            .stage_layer_cuda(layer)
            .map_err(|error| ForgeCoreAdapterError::Context(error.to_string()))
    }

    /// Quiesce outstanding work and invalidate cached graph results and
    /// scheduler mappings before staged sources change.
    pub fn invalidate_graph(&self) -> Result<(), ForgeCoreAdapterError> {
        self.context
            .invalidate_graph()
            .map_err(|error| ForgeCoreAdapterError::Context(error.to_string()))
    }

    /// Release one staged layer after verified invalidation.
    pub fn evict_layer_cuda(&self, layer: u32) -> Result<(), ForgeCoreAdapterError> {
        self.context
            .evict_layer_cuda(layer)
            .map_err(|error| ForgeCoreAdapterError::Context(error.to_string()))
    }

    pub fn staging_state(
        &self,
    ) -> Result<forge_core::StagingLifecycleState, ForgeCoreAdapterError> {
        self.context
            .staging_state()
            .map_err(|error| ForgeCoreAdapterError::Context(error.to_string()))
    }

    pub fn staged_layer_count(&self) -> Result<u32, ForgeCoreAdapterError> {
        self.context
            .staged_layer_count()
            .map_err(|error| ForgeCoreAdapterError::Context(error.to_string()))
    }

    pub fn staged_layer_at(
        &self,
        index: u32,
    ) -> Result<forge_core::StagedLayerInfo, ForgeCoreAdapterError> {
        self.context
            .staged_layer_at(index)
            .map_err(|error| ForgeCoreAdapterError::Context(error.to_string()))
    }

    pub fn stage_layer_pending_cuda(&self, layer: u32) -> Result<(), ForgeCoreAdapterError> {
        self.context
            .stage_layer_pending_cuda(layer)
            .map_err(|error| ForgeCoreAdapterError::Context(error.to_string()))
    }

    pub fn pending_layer_info(
        &self,
        layer: u32,
    ) -> Result<forge_core::StagedLayerInfo, ForgeCoreAdapterError> {
        self.context
            .pending_layer_info(layer)
            .map_err(|error| ForgeCoreAdapterError::Context(error.to_string()))
    }

    pub fn pending_tensor_count(&self, layer: u32) -> Result<u32, ForgeCoreAdapterError> {
        self.context
            .pending_tensor_count(layer)
            .map_err(|error| ForgeCoreAdapterError::Context(error.to_string()))
    }

    pub fn pending_tensor_info(
        &self,
        layer: u32,
        index: u32,
    ) -> Result<forge_core::StagedTensorInfo, ForgeCoreAdapterError> {
        self.context
            .pending_tensor_info(layer, index)
            .map_err(|error| ForgeCoreAdapterError::Context(error.to_string()))
    }

    pub fn commit_pending_cuda(&self) -> Result<(), ForgeCoreAdapterError> {
        self.context
            .commit_pending_cuda()
            .map_err(|error| ForgeCoreAdapterError::Context(error.to_string()))
    }

    pub fn commit_pending_delta_cuda(
        &self,
        remove_layers: &[u32],
    ) -> Result<(), ForgeCoreAdapterError> {
        self.context
            .commit_pending_delta_cuda(remove_layers)
            .map_err(|error| ForgeCoreAdapterError::Context(error.to_string()))
    }

    pub fn discard_pending_cuda(&self) -> Result<(), ForgeCoreAdapterError> {
        self.context
            .discard_pending_cuda()
            .map_err(|error| ForgeCoreAdapterError::Context(error.to_string()))
    }

    pub fn set_staging_standby_limit(&self, bytes: u64) -> Result<(), ForgeCoreAdapterError> {
        self.context
            .set_staging_standby_limit(bytes)
            .map_err(|error| ForgeCoreAdapterError::Context(error.to_string()))
    }

    pub fn standby_layer_count(&self) -> Result<u32, ForgeCoreAdapterError> {
        self.context
            .standby_layer_count()
            .map_err(|error| ForgeCoreAdapterError::Context(error.to_string()))
    }

    pub fn standby_layer_at(
        &self,
        index: u32,
    ) -> Result<forge_core::StagedLayerInfo, ForgeCoreAdapterError> {
        self.context
            .standby_layer_at(index)
            .map_err(|error| ForgeCoreAdapterError::Context(error.to_string()))
    }

    pub fn set_staging_pool_limit(&self, bytes: u64) -> Result<(), ForgeCoreAdapterError> {
        self.context
            .set_staging_pool_limit(bytes)
            .map_err(|error| ForgeCoreAdapterError::Context(error.to_string()))
    }

    pub fn staged_layer_bytes(&self, layer: u32) -> Result<u64, ForgeCoreAdapterError> {
        self.context
            .staged_layer_bytes(layer)
            .map_err(|error| ForgeCoreAdapterError::Context(error.to_string()))
    }

    pub fn staged_layer_info(
        &self,
        layer: u32,
    ) -> Result<forge_core::StagedLayerInfo, ForgeCoreAdapterError> {
        self.context
            .staged_layer_info(layer)
            .map_err(|error| ForgeCoreAdapterError::Context(error.to_string()))
    }

    pub fn staged_tensor_count(&self, layer: u32) -> Result<u32, ForgeCoreAdapterError> {
        self.context
            .staged_tensor_count(layer)
            .map_err(|error| ForgeCoreAdapterError::Context(error.to_string()))
    }

    pub fn staged_tensor_info(
        &self,
        layer: u32,
        index: u32,
    ) -> Result<forge_core::StagedTensorInfo, ForgeCoreAdapterError> {
        self.context
            .staged_tensor_info(layer, index)
            .map_err(|error| ForgeCoreAdapterError::Context(error.to_string()))
    }

    /// Native model/context/compute byte breakdown grouped by buffer type.
    /// Values are a point-in-time native snapshot for this live session.
    pub fn memory_breakdown(&self) -> Result<Vec<forge_core::BufferMemory>, ForgeCoreAdapterError> {
        self.context
            .memory_breakdown()
            .map_err(|error| ForgeCoreAdapterError::Context(error.to_string()))
    }

    /// Effective logical batch limit reported by the live native context.
    pub fn effective_batch_tokens(&self) -> u32 {
        self.context.n_batch()
    }

    /// Effective physical micro-batch size reported by the live context.
    pub fn effective_ubatch_tokens(&self) -> u32 {
        self.context.n_ubatch()
    }

    /// Effective maximum distinct sequences.
    pub fn effective_sequence_max(&self) -> u32 {
        self.context.n_seq_max()
    }

    /// Effective generation thread count.
    pub fn effective_threads(&self) -> u32 {
        self.context.n_threads()
    }

    /// Effective batch thread count.
    pub fn effective_threads_batch(&self) -> u32 {
        self.context.n_threads_batch()
    }

    /// Native serialized state size. This is not allocated or resident memory.
    pub fn state_size(&mut self) -> Result<u64, ForgeCoreAdapterError> {
        self.ensure_native_kv_mutation_allowed("query whole-context KV state size")?;
        self.context
            .state_size()
            .map_err(|error| ForgeCoreAdapterError::Context(error.to_string()))
    }

    /// Exact serialized size of one sequence's native KV state snapshot.
    ///
    /// This is a serialization size, not allocated or resident memory.
    pub fn seq_state_size(&mut self, sequence: u32) -> Result<u64, ForgeCoreAdapterError> {
        self.ensure_native_kv_mutation_allowed("query sequence KV state size")?;
        self.context
            .seq_state_size(sequence)
            .map_err(|error| ForgeCoreAdapterError::State(error.to_string()))
    }

    /// Export one sequence's native KV state as an owned snapshot.
    ///
    /// The bytes are native-serialized KV cells for this model/cache geometry
    /// and are valid for `import_seq_state` on a compatible context.
    pub fn export_seq_state(
        &mut self,
        sequence: u32,
    ) -> Result<forge_core::SeqState, ForgeCoreAdapterError> {
        self.ensure_native_kv_mutation_allowed("export sequence KV state")?;
        self.context
            .export_seq_state(sequence)
            .map_err(|error| ForgeCoreAdapterError::State(error.to_string()))
    }

    /// Import a previously exported native sequence snapshot into `sequence`.
    ///
    /// Native validates structure/model/cache geometry and rejects corrupt,
    /// truncated or mismatched bytes. Callers that need a clean fallback on
    /// failure must clear the KV state themselves.
    pub fn import_seq_state(
        &mut self,
        sequence: u32,
        state: &forge_core::SeqState,
    ) -> Result<(), ForgeCoreAdapterError> {
        self.ensure_native_kv_mutation_allowed("import sequence KV state")?;
        self.context
            .import_seq_state(sequence, state)
            .map_err(|error| ForgeCoreAdapterError::State(error.to_string()))
    }

    pub fn lifetime_state(&self) -> Result<ContextLifetimeState, ForgeCoreAdapterError> {
        self.context
            .lifetime_state()
            .map_err(|error| ForgeCoreAdapterError::Context(error.to_string()))
    }

    pub fn model_lifetime_state(&self) -> Result<ModelLifetimeState, ForgeCoreAdapterError> {
        self.model.lifetime_state()
    }

    /// Wait for native work to complete. `decode_tokens` already reads
    /// logits through a synchronizing native getter; this is an explicit
    /// lifecycle boundary for residency code.
    pub fn synchronize(&mut self) {
        self.context.synchronize();
    }

    pub fn set_node_dispatch_observer(
        &mut self,
        options: Option<NodeDispatchOptions>,
    ) -> Result<(), ForgeCoreAdapterError> {
        self.context
            .set_dispatch_observer(options)
            .map_err(|error| ForgeCoreAdapterError::Context(error.to_string()))
    }

    pub fn node_dispatch_summary(&self) -> Option<NodeDispatchSummary> {
        self.context.dispatch_summary()
    }

    pub fn node_dispatch_events(&self) -> Vec<NodeDispatchEvent> {
        self.context.dispatch_events()
    }

    pub fn take_node_dispatch_events(&self) -> Vec<NodeDispatchEvent> {
        self.context.take_dispatch_events()
    }

    pub fn clear_node_dispatch_events(&self) {
        self.context.clear_dispatch_events();
    }

    pub fn trace_summary(&self) -> Option<TraceSummary> {
        self.context.trace_summary()
    }

    pub fn trace_events(&self) -> Vec<TraceEvent> {
        self.context.trace_events()
    }

    pub fn take_trace_events(&self) -> Vec<TraceEvent> {
        self.context.take_trace_events()
    }

    pub fn clear_trace(&self) {
        self.context.clear_trace();
    }

    /// Copy retained expert-routing observations. Empty unless observation was
    /// enabled at context open.
    pub fn routing_observations(&self) -> Vec<ExpertRoutingObservation> {
        self.context.routing_observations()
    }

    pub fn take_routing_observations(&self) -> Vec<ExpertRoutingObservation> {
        self.context.take_routing_observations()
    }

    pub fn clear_routing_observations(&self) {
        self.context.clear_routing_observations();
    }

    pub fn routing_summary(&self) -> Option<ExpertRoutingSummary> {
        self.context.routing_summary()
    }

    /// Install or replace the upper-layer pre-layer expert demand handler.
    pub fn set_expert_demand_handler(
        &mut self,
        handler: Box<dyn ExpertDemandHandler>,
    ) -> Result<(), ForgeCoreAdapterError> {
        self.context
            .set_expert_demand_handler(handler)
            .map_err(map_expert_error)
    }

    /// Remove the expert demand handler, if any.
    pub fn clear_expert_demand_handler(&mut self) -> Result<(), ForgeCoreAdapterError> {
        self.context
            .clear_expert_demand_handler()
            .map_err(map_expert_error)
    }

    /// Install the forgeCORE R11.8 callback-scoped streaming expert handler.
    /// This is mutually exclusive with the classic R11.4 expert demand handler.
    pub fn set_streaming_expert_demand_handler(
        &mut self,
        handler: Box<dyn StreamingExpertHandler>,
    ) -> Result<(), ForgeCoreAdapterError> {
        self.context
            .set_streaming_expert_demand_handler(handler)
            .map_err(|error| ForgeCoreAdapterError::Residency(error.to_string()))
    }

    pub fn clear_streaming_expert_demand_handler(&mut self) -> Result<(), ForgeCoreAdapterError> {
        self.context
            .clear_streaming_expert_demand_handler()
            .map_err(|error| ForgeCoreAdapterError::Residency(error.to_string()))
    }

    pub fn streaming_state(&self) -> Result<StreamingExecutionState, ForgeCoreAdapterError> {
        self.context
            .streaming_state()
            .map_err(|error| ForgeCoreAdapterError::Residency(error.to_string()))
    }

    pub fn streaming_resources(
        &self,
        kind: Option<StreamingResourceKind>,
    ) -> Result<Vec<StreamingResourceObservation>, ForgeCoreAdapterError> {
        self.context
            .streaming_resources(kind)
            .map_err(|error| ForgeCoreAdapterError::Residency(error.to_string()))
    }

    /// Query native model-storage fallback and external binding coverage
    /// observations for routed experts.
    pub fn expert_fallback_observation(
        &self,
    ) -> Result<ExpertFallbackObservation, ForgeCoreAdapterError> {
        self.context
            .expert_fallback_observation()
            .map_err(|error| ForgeCoreAdapterError::Residency(error.to_string()))
    }

    /// Retained Rust-side expert-boundary events.
    pub fn expert_boundary_events(&self) -> Vec<ExpertBoundaryEvent> {
        self.context.expert_boundary_events()
    }

    /// Take retained Rust-side expert-boundary events.
    pub fn take_expert_boundary_events(&self) -> Vec<ExpertBoundaryEvent> {
        self.context.take_expert_boundary_events()
    }

    /// Clear retained Rust-side expert-boundary events.
    pub fn clear_expert_boundary_events(&self) {
        self.context.clear_expert_boundary_events();
    }

    /// Summary of Rust-side expert-boundary events.
    pub fn expert_boundary_summary(&self) -> Option<ExpertBoundarySummary> {
        self.context.expert_boundary_summary()
    }

    /// Native context-level expert lifecycle counters and state.
    pub fn expert_lifecycle_state(&self) -> Result<ExpertLifecycleState, ForgeCoreAdapterError> {
        self.context
            .expert_lifecycle_state()
            .map_err(map_expert_error)
    }

    /// Atomically bind routed expert slices into native host slabs.
    pub fn bind_expert_slices(
        &self,
        expected_generation: u64,
        slices: &[ExpertSlice<'_>],
    ) -> Result<ExpertBindOutcome, ForgeCoreAdapterError> {
        self.context
            .bind_expert_slices(expected_generation, slices)
            .map_err(map_expert_error)
    }

    /// Atomically unbind selected expert slices.
    pub fn unbind_expert_slices(
        &self,
        expected_generation: u64,
        refs: &[ExpertSliceId],
    ) -> Result<ExpertBindOutcome, ForgeCoreAdapterError> {
        self.context
            .unbind_expert_slices(expected_generation, refs)
            .map_err(map_expert_error)
    }

    /// Atomically unbind all expert slices.
    pub fn unbind_all_experts(
        &self,
        expected_generation: u64,
    ) -> Result<ExpertBindOutcome, ForgeCoreAdapterError> {
        self.context
            .unbind_all_experts(expected_generation)
            .map_err(map_expert_error)
    }

    /// Current bound expert slices with placement and consumption counters.
    pub fn expert_bindings(&self) -> Result<Vec<ExpertBindingInfo>, ForgeCoreAdapterError> {
        self.context.expert_bindings().map_err(map_expert_error)
    }

    pub fn vocab_size(&self) -> u32 {
        self.context.n_vocab()
    }

    /// Open the forgeCORE R12.3 model-level CUDA external-expert streaming
    /// session on this GPU-offloaded context.
    pub fn gpu_expert_streaming_open(
        &mut self,
        runtime: &GpuRuntime,
        device: GpuDeviceId,
    ) -> Result<(), ForgeCoreAdapterError> {
        self.context
            .gpu_expert_streaming_open(runtime, device)
            .map_err(map_gpu_error)
    }

    /// Install the forgeCORE callback-scoped CUDA demand handler on a
    /// GPU-offloaded context. Requires `gpu_expert_streaming_open` first;
    /// mutually exclusive with classic and CPU streaming expert observers.
    pub fn set_gpu_expert_demand_handler(
        &mut self,
        handler: Box<dyn GpuExpertDemandHandler>,
    ) -> Result<(), ForgeCoreAdapterError> {
        self.context
            .set_gpu_expert_demand_handler(handler)
            .map_err(map_gpu_error)
    }

    pub fn clear_gpu_expert_demand_handler(&mut self) -> Result<(), ForgeCoreAdapterError> {
        self.context
            .clear_gpu_expert_demand_handler()
            .map_err(map_gpu_error)
    }

    pub fn gpu_expert_register_buffer(
        &mut self,
        buffer: GpuBuffer,
        descriptor: GpuExpertBufferDescriptor,
    ) -> Result<NativeStreamingObservation, ForgeCoreAdapterError> {
        self.context
            .gpu_expert_register_buffer(buffer, descriptor)
            .map_err(map_gpu_error)
    }

    pub fn gpu_expert_bind_group(
        &mut self,
        tensor_name: &str,
        resources: &[NativeStreamingResourceRef],
        expected_binding_generation: u64,
    ) -> Result<StreamingBindOutcome, ForgeCoreAdapterError> {
        self.context
            .gpu_expert_bind_group(tensor_name, resources, expected_binding_generation)
            .map_err(map_gpu_error)
    }

    pub fn gpu_expert_unbind_group(
        &mut self,
        tensor_name: &str,
        resources: &[NativeStreamingResourceRef],
        expected_binding_generation: u64,
    ) -> Result<StreamingBindOutcome, ForgeCoreAdapterError> {
        self.context
            .gpu_expert_unbind_group(tensor_name, resources, expected_binding_generation)
            .map_err(map_gpu_error)
    }

    pub fn gpu_expert_release_buffer_with_completion(
        &mut self,
        resource_id: u64,
        resource_generation: u64,
    ) -> Result<
        (
            NativeStreamingReleaseOutcome,
            NativeStreamingReleaseCompletion,
        ),
        ForgeCoreAdapterError,
    > {
        self.context
            .gpu_expert_release_buffer_with_completion(resource_id, resource_generation)
            .map_err(map_gpu_error)
    }

    pub fn gpu_expert_release_completion(
        &self,
        resource_id: u64,
        resource_generation: u64,
    ) -> Result<NativeStreamingReleaseCompletion, ForgeCoreAdapterError> {
        self.context
            .gpu_expert_release_completion(resource_id, resource_generation)
            .map_err(map_gpu_error)
    }

    pub fn gpu_expert_resources(
        &self,
    ) -> Result<Vec<NativeStreamingObservation>, ForgeCoreAdapterError> {
        self.context.gpu_expert_resources().map_err(map_gpu_error)
    }

    pub fn gpu_expert_state(&self) -> Result<NativeStreamingState, ForgeCoreAdapterError> {
        self.context.gpu_expert_state().map_err(map_gpu_error)
    }

    pub fn gpu_expert_bound_ids(
        &self,
        tensor_name: &str,
    ) -> Result<Vec<u32>, ForgeCoreAdapterError> {
        self.context
            .gpu_expert_bound_ids(tensor_name)
            .map_err(map_gpu_error)
    }

    /// Open the forgeCORE R12.4 model-level CUDA paged-KV session on this
    /// context. The context must have been opened with `paged_kv = true`.
    pub fn gpu_paged_kv_open(
        &mut self,
        runtime: &GpuRuntime,
        device: GpuDeviceId,
        layout: GpuPagedKvLayout,
    ) -> Result<(), ForgeCoreAdapterError> {
        self.context
            .gpu_paged_kv_open(runtime, device, layout)
            .map_err(map_gpu_error)
    }

    pub fn gpu_paged_kv_register_block(
        &mut self,
        k_buffer: GpuBuffer,
        v_buffer: GpuBuffer,
        descriptor: GpuPagedKvBlockDescriptor,
    ) -> Result<GpuPagedKvBlockObservation, ForgeCoreAdapterError> {
        self.context
            .gpu_paged_kv_register_block(k_buffer, v_buffer, descriptor)
            .map_err(map_gpu_error)
    }

    pub fn gpu_paged_kv_bind_sequence(
        &mut self,
        sequence: u32,
        generation: u64,
        expected_generation: u64,
        block_ids: &[u64],
        committed_tokens: u32,
    ) -> Result<GpuPagedKvSequenceObservation, ForgeCoreAdapterError> {
        self.context
            .gpu_paged_kv_bind_sequence(
                sequence,
                generation,
                expected_generation,
                block_ids,
                committed_tokens,
            )
            .map_err(map_gpu_error)
    }

    pub fn gpu_paged_kv_unbind_sequence(
        &mut self,
        sequence: u32,
        expected_generation: u64,
    ) -> Result<(), ForgeCoreAdapterError> {
        self.context
            .gpu_paged_kv_unbind_sequence(sequence, expected_generation)
            .map_err(map_gpu_error)
    }

    pub fn gpu_paged_kv_release_block(
        &mut self,
        resource_id: u64,
        generation: u64,
    ) -> Result<NativeStreamingReleaseOutcome, ForgeCoreAdapterError> {
        self.context
            .gpu_paged_kv_release_block(resource_id, generation)
            .map_err(map_gpu_error)
    }

    /// Request release and retain forgeCORE's exact `(resource_id, generation)`
    /// deferred-release completion handle.
    pub fn gpu_paged_kv_release_block_with_completion(
        &mut self,
        resource_id: u64,
        generation: u64,
    ) -> Result<
        (
            NativeStreamingReleaseOutcome,
            NativeStreamingReleaseCompletion,
        ),
        ForgeCoreAdapterError,
    > {
        self.context
            .gpu_paged_kv_release_block_with_completion(resource_id, generation)
            .map_err(map_gpu_error)
    }

    pub fn gpu_paged_kv_release_completion(
        &self,
        resource_id: u64,
        generation: u64,
    ) -> Result<NativeStreamingReleaseCompletion, ForgeCoreAdapterError> {
        self.context
            .gpu_paged_kv_release_completion(resource_id, generation)
            .map_err(map_gpu_error)
    }

    /// Submit a native R12.0/forgeCORE CUDA D2D copy between two registered
    /// paged-KV blocks.
    pub fn gpu_paged_kv_copy_block(
        &mut self,
        source_resource_id: u64,
        source_generation: u64,
        destination_resource_id: u64,
        destination_generation: u64,
        stream: &GpuStream,
    ) -> Result<GpuPagedKvCopyOperation, ForgeCoreAdapterError> {
        self.context
            .gpu_paged_kv_copy_block(
                source_resource_id,
                source_generation,
                destination_resource_id,
                destination_generation,
                stream,
            )
            .map_err(map_gpu_error)
    }

    /// Read-only accounting for the paged-KV transactional scratch pool.
    pub fn gpu_paged_kv_scratch_pool_observation(
        &self,
    ) -> Result<GpuPagedKvScratchObservation, ForgeCoreAdapterError> {
        self.context
            .gpu_paged_kv_scratch_pool_observation()
            .map_err(map_gpu_error)
    }

    /// Bound/trim retained idle paged-KV scratch buffers. Setting both limits
    /// to zero discards idle cached buffers immediately without touching active
    /// transaction leases.
    pub fn set_gpu_paged_kv_scratch_cache_limit(
        &mut self,
        max_cached_bytes: u64,
        max_cached_buffers: u32,
    ) -> Result<(), ForgeCoreAdapterError> {
        self.context
            .set_gpu_paged_kv_scratch_cache_limit(max_cached_bytes, max_cached_buffers)
            .map_err(map_gpu_error)
    }

    pub fn gpu_paged_kv_fork_sequence(
        &mut self,
        source_sequence: u32,
        destination_sequence: u32,
        destination_generation: u64,
        expected_destination_generation: u64,
    ) -> Result<GpuPagedKvSequenceObservation, ForgeCoreAdapterError> {
        self.context
            .gpu_paged_kv_fork_sequence(
                source_sequence,
                destination_sequence,
                destination_generation,
                expected_destination_generation,
            )
            .map_err(map_gpu_error)
    }

    pub fn gpu_paged_kv_cow_prepare_write(
        &mut self,
        sequence: u32,
        positions: &[i32],
        destinations: &[GpuPagedKvCowDestination],
        expected_sequence_generation: u64,
        stream: &GpuStream,
    ) -> Result<GpuPagedKvCowReport, ForgeCoreAdapterError> {
        self.context
            .gpu_paged_kv_cow_prepare_write(
                sequence,
                positions,
                destinations,
                expected_sequence_generation,
                stream,
            )
            .map_err(map_gpu_error)
    }

    pub fn gpu_paged_kv_shared_blocks(
        &self,
    ) -> Result<Vec<GpuPagedKvBlockObservation>, ForgeCoreAdapterError> {
        self.context
            .gpu_paged_kv_shared_blocks()
            .map_err(map_gpu_error)
    }

    /// Read-only provider native/mirror coherence observation for the active
    /// model-level paged-KV session. Returns a structured `Inconsistent`
    /// observation instead of fabricating a combined view.
    pub fn gpu_paged_kv_mirror_integrity(
        &self,
    ) -> Result<GpuPagedKvMirrorIntegrityObservation, ForgeCoreAdapterError> {
        self.context
            .gpu_paged_kv_mirror_integrity()
            .map_err(map_gpu_error)
    }

    /// Ask forgeCORE to reconcile decode-owned mirror `committed_tokens` lag
    /// from authoritative native sequence facts, refusing structural
    /// incoherence. This is an explicit provider operation and is not needed
    /// on every observation because provider fork/COW and sequence binding
    /// reconcile where their contracts require it.
    pub fn gpu_paged_kv_sync_mirror(
        &mut self,
    ) -> Result<GpuPagedKvMirrorIntegrityObservation, ForgeCoreAdapterError> {
        self.context
            .gpu_paged_kv_sync_mirror()
            .map_err(map_gpu_error)
    }

    /// Bounded provider safety observation for the context-attached paged-KV
    /// store (health/quarantine and retained-operation counters).
    pub fn gpu_paged_kv_safety_observation(
        &self,
    ) -> Result<GpuStreamingSafetyObservation, ForgeCoreAdapterError> {
        self.context
            .gpu_paged_kv_safety_observation()
            .map_err(map_gpu_error)
    }

    pub fn gpu_paged_kv_resource_observation(
        &self,
        resource_id: u64,
        generation: u64,
    ) -> Result<GpuPagedKvBlockObservation, ForgeCoreAdapterError> {
        self.context
            .gpu_paged_kv_resource_observation(resource_id, generation)
            .map_err(map_gpu_error)
    }

    pub fn gpu_paged_kv_resources(
        &self,
    ) -> Result<Vec<GpuPagedKvBlockObservation>, ForgeCoreAdapterError> {
        self.context.gpu_paged_kv_resources().map_err(map_gpu_error)
    }

    pub fn gpu_paged_kv_sequence(
        &self,
        sequence: u32,
    ) -> Result<GpuPagedKvSequenceObservation, ForgeCoreAdapterError> {
        self.context
            .gpu_paged_kv_sequence(sequence)
            .map_err(map_gpu_error)
    }

    pub fn gpu_paged_kv_sequences(
        &self,
    ) -> Result<Vec<GpuPagedKvSequenceObservation>, ForgeCoreAdapterError> {
        self.context.gpu_paged_kv_sequences().map_err(map_gpu_error)
    }

    pub fn gpu_paged_kv_state(&self) -> Result<GpuPagedKvState, ForgeCoreAdapterError> {
        self.context.gpu_paged_kv_state().map_err(map_gpu_error)
    }

    pub fn gpu_paged_kv_acquire_read_lease(
        &self,
        resource_id: u64,
        generation: u64,
    ) -> Result<NativeStreamingLease, ForgeCoreAdapterError> {
        self.context
            .gpu_paged_kv_acquire_read_lease(resource_id, generation)
            .map_err(map_gpu_error)
    }

    pub fn gpu_paged_kv_acquire_write_lease(
        &self,
        resource_id: u64,
        generation: u64,
    ) -> Result<NativeStreamingLease, ForgeCoreAdapterError> {
        self.context
            .gpu_paged_kv_acquire_write_lease(resource_id, generation)
            .map_err(map_gpu_error)
    }

    pub fn gpu_paged_kv_acquire_operation_lease(
        &self,
        resources: &[NativeStreamingResourceRef],
    ) -> Result<NativeStreamingOperationLease, ForgeCoreAdapterError> {
        self.context
            .gpu_paged_kv_acquire_operation_lease(resources)
            .map_err(map_gpu_error)
    }

    /// Build one token batch, decode it through ForgeCore, and copy the
    /// logits for the final token in the batch back to RAMforge.
    ///
    /// `start_position` is a llama sequence position, not a token ID. When the
    /// input exceeds the effective native batch limit, the adapter splits it
    /// into position-contiguous chunks and returns the logits of the final
    /// chunk. That keeps small configured batches usable for prompt
    /// processing without silently ignoring the limit.
    ///
    /// The adapter intentionally does not maintain or invent KV/residency
    /// policy; callers provide positions and ForgeCore validates native
    /// context state.
    pub fn decode_tokens(
        &mut self,
        tokens: &[u32],
        start_position: u32,
    ) -> Result<ForgeCoreLogits, ForgeCoreAdapterError> {
        if tokens.is_empty() {
            return Err(ForgeCoreAdapterError::Batch(
                "at least one token is required".to_string(),
            ));
        }

        let batch_limit = usize::try_from(self.context.n_batch()).unwrap_or(1).max(1);
        if tokens.len() <= batch_limit {
            return self.decode_chunk(tokens, start_position);
        }

        let mut offset = 0usize;
        let mut last = None;
        while offset < tokens.len() {
            let end = offset.saturating_add(batch_limit).min(tokens.len());
            let position = u32::try_from(offset)
                .ok()
                .and_then(|offset| start_position.checked_add(offset))
                .ok_or_else(|| {
                    ForgeCoreAdapterError::Batch("token position overflows u32".to_string())
                })?;
            last = Some(self.decode_chunk(&tokens[offset..end], position)?);
            offset = end;
        }
        last.ok_or_else(|| {
            ForgeCoreAdapterError::Batch("token batch produced no decoded chunk".to_string())
        })
    }

    fn decode_chunk(
        &mut self,
        tokens: &[u32],
        start_position: u32,
    ) -> Result<ForgeCoreLogits, ForgeCoreAdapterError> {
        debug_assert!(!tokens.is_empty());
        let mut builder = BatchBuilder::new(self.model.metadata.vocab_size);
        for (offset, &token) in tokens.iter().enumerate() {
            let offset = u32::try_from(offset).map_err(|_| {
                ForgeCoreAdapterError::Batch("batch offset exceeds u32".to_string())
            })?;
            let position = start_position.checked_add(offset).ok_or_else(|| {
                ForgeCoreAdapterError::Batch("token position overflows u32".to_string())
            })?;
            builder
                .push(token, position, offset as usize + 1 == tokens.len())
                .map_err(|error| ForgeCoreAdapterError::Batch(error.to_string()))?;
        }
        let token_index = u32::try_from(tokens.len() - 1).map_err(|_| {
            ForgeCoreAdapterError::Batch("batch logits index exceeds u32".to_string())
        })?;
        let batch = builder
            .build()
            .map_err(|error| ForgeCoreAdapterError::Batch(error.to_string()))?;

        self.decode_batch(&batch)?;
        self.logits(token_index)
    }

    /// Decode tokens on an explicit sequence id. This is the low-level
    /// primitive for multi-sequence diagnostics: it uses ForgeCore's public
    /// batch API and never bypasses the adapter.
    pub fn decode_sequence_tokens(
        &mut self,
        tokens: &[u32],
        start_position: u32,
        sequence: u32,
    ) -> Result<ForgeCoreLogits, ForgeCoreAdapterError> {
        if tokens.is_empty() {
            return Err(ForgeCoreAdapterError::Batch(
                "at least one token is required".to_string(),
            ));
        }
        if sequence >= self.context.n_seq_max() {
            return Err(ForgeCoreAdapterError::Configuration(format!(
                "sequence id {sequence} is outside n_seq_max {}",
                self.context.n_seq_max()
            )));
        }
        let batch_limit = usize::try_from(self.context.n_batch()).unwrap_or(1).max(1);
        let mut offset = 0usize;
        let mut last = None;
        while offset < tokens.len() {
            let end = offset.saturating_add(batch_limit).min(tokens.len());
            let mut builder = BatchBuilder::new(self.model.metadata.vocab_size);
            for (index, &token) in tokens[offset..end].iter().enumerate() {
                let position = u32::try_from(offset + index)
                    .ok()
                    .and_then(|index| start_position.checked_add(index))
                    .ok_or_else(|| {
                        ForgeCoreAdapterError::Batch("token position overflows u32".to_string())
                    })?;
                builder
                    .push_on_sequences(token, position, &[sequence], index + 1 == end - offset)
                    .map_err(|error| ForgeCoreAdapterError::Batch(error.to_string()))?;
            }
            let batch = builder
                .build()
                .map_err(|error| ForgeCoreAdapterError::Batch(error.to_string()))?;
            self.decode_batch(&batch)?;
            let token_index = u32::try_from(end - offset - 1).map_err(|_| {
                ForgeCoreAdapterError::Batch("batch logits index exceeds u32".to_string())
            })?;
            last = Some(self.logits(token_index)?);
            offset = end;
        }
        last.ok_or_else(|| {
            ForgeCoreAdapterError::Batch("sequence batch produced no logits".to_string())
        })
    }

    /// Decode one prefill batch containing several independent sequences.
    /// Each sequence contributes a contiguous token run and exactly its last
    /// token has a logits output. This is a real concurrent native prefill,
    /// not a sequential loop; it requires the context to have been opened with
    /// `n_seq_max >= sequences.len()`.
    pub fn decode_multi_sequence(
        &mut self,
        sequences: &[(u32, &[u32], u32)],
    ) -> Result<Vec<ForgeCoreLogits>, ForgeCoreAdapterError> {
        if sequences.is_empty() {
            return Err(ForgeCoreAdapterError::Batch(
                "at least one sequence is required".to_string(),
            ));
        }
        let mut builder = BatchBuilder::new(self.model.metadata.vocab_size);
        let mut logits_indices = Vec::with_capacity(sequences.len());
        let mut batch_index = 0usize;
        for (sequence, tokens, start_position) in sequences {
            if *sequence >= self.context.n_seq_max() {
                return Err(ForgeCoreAdapterError::Configuration(format!(
                    "sequence id {sequence} is outside n_seq_max {}",
                    self.context.n_seq_max()
                )));
            }
            if tokens.is_empty() {
                return Err(ForgeCoreAdapterError::Batch(
                    "each sequence needs at least one token".to_string(),
                ));
            }
            for (index, &token) in tokens.iter().enumerate() {
                let position = u32::try_from(index)
                    .ok()
                    .and_then(|index| start_position.checked_add(index))
                    .ok_or_else(|| {
                        ForgeCoreAdapterError::Batch("token position overflows u32".to_string())
                    })?;
                builder
                    .push_on_sequences(token, position, &[*sequence], index + 1 == tokens.len())
                    .map_err(|error| ForgeCoreAdapterError::Batch(error.to_string()))?;
                batch_index += 1;
            }
            logits_indices.push(batch_index - 1);
        }
        let batch = builder
            .build()
            .map_err(|error| ForgeCoreAdapterError::Batch(error.to_string()))?;
        self.decode_batch(&batch)?;
        let mut outputs = Vec::with_capacity(logits_indices.len());
        for index in logits_indices {
            let index = u32::try_from(index).map_err(|_| {
                ForgeCoreAdapterError::Batch("logits index exceeds u32".to_string())
            })?;
            outputs.push(self.logits(index)?);
        }
        Ok(outputs)
    }

    /// Decode one native batch assembled from independent sequence steps.
    ///
    /// This is the continuous-batching primitive: new sequences may contribute
    /// a prompt chunk while existing sequences contribute one decode token in
    /// the same `llama_batch`. Logits are returned aligned with `steps`
    /// (`Some` only where `want_logits` was set). The caller must keep total
    /// tokens within the native `n_batch`; this method validates that bound
    /// before reaching native code.
    pub fn decode_continuous_steps(
        &mut self,
        steps: &[ForgeCoreContinuousStep],
    ) -> Result<Vec<Option<ForgeCoreLogits>>, ForgeCoreAdapterError> {
        if steps.is_empty() {
            return Err(ForgeCoreAdapterError::Batch(
                "at least one continuous step is required".to_string(),
            ));
        }
        let batch_limit = self.context.n_batch();
        let mut total_tokens = 0usize;
        let mut builder = BatchBuilder::new(self.model.metadata.vocab_size);
        let mut logits_indices = Vec::with_capacity(steps.len());
        let mut batch_index = 0usize;
        for step in steps {
            if step.sequence >= self.context.n_seq_max() {
                return Err(ForgeCoreAdapterError::Configuration(format!(
                    "sequence id {} is outside n_seq_max {}",
                    step.sequence,
                    self.context.n_seq_max()
                )));
            }
            if step.tokens.is_empty() {
                return Err(ForgeCoreAdapterError::Batch(
                    "each continuous step needs at least one token".to_string(),
                ));
            }
            total_tokens = total_tokens.checked_add(step.tokens.len()).ok_or_else(|| {
                ForgeCoreAdapterError::Batch("continuous batch token count overflow".to_string())
            })?;
            if total_tokens > usize::try_from(batch_limit).unwrap_or(0) {
                return Err(ForgeCoreAdapterError::Configuration(format!(
                    "continuous batch has {total_tokens} tokens, above n_batch {batch_limit}"
                )));
            }
            for (index, &token) in step.tokens.iter().enumerate() {
                let position = u32::try_from(index)
                    .ok()
                    .and_then(|index| step.start_position.checked_add(index))
                    .ok_or_else(|| {
                        ForgeCoreAdapterError::Batch("token position overflows u32".to_string())
                    })?;
                let want_logits = step.want_logits && index + 1 == step.tokens.len();
                builder
                    .push_on_sequences(token, position, &[step.sequence], want_logits)
                    .map_err(|error| ForgeCoreAdapterError::Batch(error.to_string()))?;
                if want_logits {
                    logits_indices.push(Some(batch_index));
                }
                batch_index += 1;
            }
            if !step.want_logits {
                logits_indices.push(None);
            }
        }
        let batch = builder
            .build()
            .map_err(|error| ForgeCoreAdapterError::Batch(error.to_string()))?;
        self.decode_batch(&batch)?;
        let mut outputs = Vec::with_capacity(logits_indices.len());
        for index in logits_indices {
            match index {
                Some(index) => {
                    let index = u32::try_from(index).map_err(|_| {
                        ForgeCoreAdapterError::Batch("logits index exceeds u32".to_string())
                    })?;
                    outputs.push(Some(self.logits(index)?));
                }
                None => outputs.push(None),
            }
        }
        Ok(outputs)
    }

    /// Decode a multi-token batch and return logits for every position.
    ///
    /// Intended for speculative verification: the batch must fit in one native
    /// `n_batch` and the context must be opened with
    /// `n_outputs_max_per_seq >= tokens.len()`. No chunking is performed because
    /// a chunked verification would defeat the single-pass weight reuse.
    pub fn decode_tokens_all_logits(
        &mut self,
        tokens: &[u32],
        start_position: u32,
    ) -> Result<Vec<ForgeCoreLogits>, ForgeCoreAdapterError> {
        if tokens.is_empty() {
            return Err(ForgeCoreAdapterError::Batch(
                "at least one token is required".to_string(),
            ));
        }
        let batch_limit = usize::try_from(self.context.n_batch()).unwrap_or(1).max(1);
        if tokens.len() > batch_limit {
            return Err(ForgeCoreAdapterError::Batch(format!(
                "verification batch {} exceeds native n_batch {batch_limit}",
                tokens.len()
            )));
        }
        let mut builder = BatchBuilder::new(self.model.metadata.vocab_size);
        for (offset, &token) in tokens.iter().enumerate() {
            let offset = u32::try_from(offset).map_err(|_| {
                ForgeCoreAdapterError::Batch("batch offset exceeds u32".to_string())
            })?;
            let position = start_position.checked_add(offset).ok_or_else(|| {
                ForgeCoreAdapterError::Batch("token position overflows u32".to_string())
            })?;
            builder
                .push(token, position, true)
                .map_err(|error| ForgeCoreAdapterError::Batch(error.to_string()))?;
        }
        let batch = builder
            .build()
            .map_err(|error| ForgeCoreAdapterError::Batch(error.to_string()))?;
        self.decode_batch(&batch)?;
        let mut logits = Vec::with_capacity(tokens.len());
        for index in 0..tokens.len() {
            let index = u32::try_from(index)
                .map_err(|_| ForgeCoreAdapterError::Logits("index exceeds u32".to_string()))?;
            logits.push(self.logits(index)?);
        }
        Ok(logits)
    }

    /// Remove KV cells in `[start, end)` for one sequence. `end = None` removes
    /// the tail. Caller must not have an active graph on this context.
    pub fn remove_kv_range(
        &mut self,
        seq: u32,
        start: u32,
        end: Option<u32>,
    ) -> Result<(), ForgeCoreAdapterError> {
        self.ensure_native_kv_mutation_allowed("remove KV range")?;
        let mut memory = self.context.memory().ok_or_else(|| {
            ForgeCoreAdapterError::Context("context has no memory object".to_string())
        })?;
        memory
            .remove_range(seq, start, end)
            .map_err(|error| ForgeCoreAdapterError::Context(error.to_string()))
    }

    /// Copy logits for a position in the most recently decoded batch.
    ///
    /// This is intentionally a thin safe forwarding method: an unflagged or
    /// out-of-range index remains a ForgeCore logits error rather than being
    /// replaced with another position or an implicit fallback.
    pub fn logits(&mut self, token_index: u32) -> Result<ForgeCoreLogits, ForgeCoreAdapterError> {
        let logits = self
            .context
            .logits(token_index)
            .map_err(|error| ForgeCoreAdapterError::Logits(error.to_string()))?;
        Ok(ForgeCoreLogits {
            token_index: token_index as usize,
            values: logits.values().to_vec(),
        })
    }

    pub fn decode_token(
        &mut self,
        token: u32,
        position: u32,
    ) -> Result<ForgeCoreLogits, ForgeCoreAdapterError> {
        self.decode_tokens(&[token], position)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ramforge_core::{BackendId, ByteMeasurement, DeviceId};

    #[test]
    fn non_cpu_selection_is_rejected_before_model_load() {
        let gpu_id = DeviceId::new("test/gpu/0");
        let registry = DeviceRegistry::from_devices(vec![DeviceInfo {
            id: gpu_id.clone(),
            backend_id: BackendId::new("test-gpu"),
            kind: crate::execution::DeviceKind::Gpu,
            registry_index: Some(0),
            name: "test GPU".to_string(),
            description: "test GPU".to_string(),
            vendor: None,
            memory_total: ByteMeasurement::unknown("test"),
            memory_free: ByteMeasurement::unknown("test"),
            native_device_id: None,
            capabilities: crate::execution::DeviceCapabilities {
                native_async_compute: false,
                native_events: false,
                native_host_buffer: false,
                native_buffer_from_host_ptr: false,
                native_mmap: false,
                backend_initialization: crate::execution::CapabilityState::Supported,
                model_execution: crate::execution::CapabilityState::Unsupported,
                static_model_offload: crate::execution::CapabilityState::Unsupported,
                memory_reporting: crate::execution::CapabilityState::Unknown,
                cpu_thread_configuration: crate::execution::CapabilityState::Unsupported,
            },
            available: true,
            selectable: false,
            selection_unavailable_reason: Some("test GPU is not supported".to_string()),
        }]);
        let execution = ExecutionConfig::new(DeviceSelection::ById(gpu_id), 1, None, false)
            .expect("execution configuration syntax");
        let error = ForgeCoreModel::load_for_execution(
            "/definitely/not/a/model.gguf",
            execution,
            &registry,
        )
        .unwrap_err();
        assert!(matches!(error, ForgeCoreAdapterError::UnsupportedDevice(_)));
    }

    fn selectable_test_gpu_registry() -> (DeviceRegistry, DeviceId) {
        let gpu_id = DeviceId::new("test/gpu/0");
        let cpu = DeviceRegistry::cpu_only()
            .devices()
            .first()
            .cloned()
            .expect("built-in CPU device");
        let registry = DeviceRegistry::from_devices(vec![
            cpu,
            DeviceInfo {
                id: gpu_id.clone(),
                backend_id: BackendId::new("test-gpu"),
                kind: crate::execution::DeviceKind::Gpu,
                registry_index: Some(0),
                name: "test GPU".to_string(),
                description: "selectable test GPU".to_string(),
                vendor: None,
                memory_total: ByteMeasurement::unknown("test"),
                memory_free: ByteMeasurement::unknown("test"),
                native_device_id: None,
                capabilities: crate::execution::DeviceCapabilities {
                    native_async_compute: false,
                    native_events: false,
                    native_host_buffer: false,
                    native_buffer_from_host_ptr: false,
                    native_mmap: false,
                    backend_initialization: crate::execution::CapabilityState::Supported,
                    model_execution: crate::execution::CapabilityState::Supported,
                    static_model_offload: crate::execution::CapabilityState::Supported,
                    memory_reporting: crate::execution::CapabilityState::Unknown,
                    cpu_thread_configuration: crate::execution::CapabilityState::Unsupported,
                },
                available: true,
                selectable: true,
                selection_unavailable_reason: None,
            },
        ]);
        (registry, gpu_id)
    }

    #[test]
    fn gpu_selection_cannot_silently_load_cpu_or_mismatched_gpu_placement() {
        let (registry, gpu_id) = selectable_test_gpu_registry();
        let execution = ExecutionConfig::new(DeviceSelection::ById(gpu_id.clone()), 1, None, false)
            .expect("execution configuration");
        let error = ForgeCoreModel::load_for_execution(
            "/definitely/not/a/model.gguf",
            execution.clone(),
            &registry,
        )
        .expect_err("GPU selection with gpu_layers=0 must be rejected");
        assert!(
            matches!(error, ForgeCoreAdapterError::Configuration(_)),
            "expected configuration mismatch, got {error}"
        );

        let cpu_execution =
            ExecutionConfig::new(DeviceSelection::Cpu, 1, None, false).expect("cpu execution");
        let mut gpu_options = ForgeCoreModelOptions {
            gpu_layers: 2,
            gpu_device_index: Some(0),
            ..ForgeCoreModelOptions::default()
        };
        let error = ForgeCoreModel::load_for_execution_with_options(
            "/definitely/not/a/model.gguf",
            cpu_execution,
            &registry,
            gpu_options.clone(),
        )
        .expect_err("CPU selection with GPU layers must be rejected");
        assert!(matches!(error, ForgeCoreAdapterError::Configuration(_)));

        gpu_options.gpu_device_index = Some(5);
        let error = ForgeCoreModel::load_for_execution_with_options(
            "/definitely/not/a/model.gguf",
            execution,
            &registry,
            gpu_options,
        )
        .expect_err("mismatched GPU registry index must be rejected");
        assert!(matches!(error, ForgeCoreAdapterError::Configuration(_)));
    }

    #[test]
    fn multi_device_options_are_validated_before_loading() {
        let base = ForgeCoreModelOptions::default();
        let no_layers =
            base.clone()
                .with_devices(vec![0, 1], SplitMode::Layer, Some(vec![0.5, 0.5]));
        assert!(no_layers.validate().is_err());

        let mut no_split = base.clone().with_devices(vec![0, 1], SplitMode::None, None);
        no_split.gpu_layers = 8;
        assert!(no_split.validate().is_err());

        let mut wrong_split =
            base.clone()
                .with_devices(vec![0, 1], SplitMode::Layer, Some(vec![1.0]));
        wrong_split.gpu_layers = 8;
        assert!(wrong_split.validate().is_err());

        let mut duplicate =
            base.clone()
                .with_devices(vec![0, 0], SplitMode::Layer, Some(vec![0.5, 0.5]));
        duplicate.gpu_layers = 8;
        assert!(duplicate.validate().is_err());

        let mut valid = base.with_devices(vec![0, 1], SplitMode::Layer, Some(vec![0.6, 0.4]));
        valid.gpu_layers = 8;
        assert!(valid.validate().is_ok());
    }

    #[test]
    fn mmap_no_prefetch_is_opt_in() {
        let default = ForgeCoreModelOptions::default();
        assert_eq!(default.load_mode, ModelLoadMode::Mmap);
        let no_prefetch = default.with_no_prefetch();
        assert_eq!(no_prefetch.load_mode, ModelLoadMode::MmapNoPrefetch);
        assert_eq!(
            ForgeCoreModelMetadata {
                n_params: 0,
                vocab_size: 0,
                size_bytes: 0,
                context_length: 0,
                embedding_length: 0,
                layer_count: 0,
                head_count: 0,
                kv_head_count: 0,
                load_mode: ModelLoadMode::MmapNoPrefetch,
                use_extra_bufts: false,
                effective_gpu_layers: 0,
                gpu_transformer_layers: 0,
                cpu_transformer_layers: 0,
                output_device_type: "cpu".to_string(),
                description: String::new(),
            }
            .load_mode_label(),
            "mmap-no-prefetch"
        );
    }

    #[test]
    fn context_defaults_match_phase_two_cpu_contract() {
        let options = ForgeCoreContextOptions::default();
        assert_eq!(options.n_ctx, None);
        assert_eq!(options.n_threads, 1);
        assert!(!options.paged_kv);
        assert_eq!(options.moe_cache_size, 0);
        assert_eq!(options.moe_cache_cpu_share, 0.0);
        assert!(options.validate().is_ok());
    }

    #[test]
    fn context_options_reject_invalid_values_before_native_calls() {
        assert_eq!(
            ForgeCoreContextOptions {
                n_ctx: None,
                n_threads: 0,
                ..ForgeCoreContextOptions::default()
            }
            .validate()
            .unwrap_err(),
            ForgeCoreAdapterError::Configuration(
                "CPU thread count must be greater than zero".to_string()
            )
        );
        assert!(ForgeCoreContextOptions {
            n_ctx: Some(0),
            n_threads: 1,
            ..ForgeCoreContextOptions::default()
        }
        .validate()
        .is_err());
        assert!(ForgeCoreContextOptions {
            n_threads: 1,
            moe_cache_size: 1024,
            moe_cache_cpu_share: 1.5,
            ..ForgeCoreContextOptions::default()
        }
        .validate()
        .is_err());
        assert!(ForgeCoreContextOptions {
            n_threads: 1,
            moe_cache_size: 0,
            moe_cache_cpu_share: 0.5,
            ..ForgeCoreContextOptions::default()
        }
        .validate()
        .is_err());
        assert!(ForgeCoreContextOptions {
            n_threads: 1,
            moe_cache_size: 1024,
            moe_cache_cpu_share: 0.25,
            ..ForgeCoreContextOptions::default()
        }
        .validate()
        .is_ok());
        let mut model_options = ForgeCoreModelOptions::default();
        assert!(model_options.validate().is_ok());
        model_options.host_resident_tensor_patterns = vec!["".to_string()];
        assert!(model_options.validate().is_err());
        model_options.host_resident_tensor_patterns = vec!["bad\0pattern".to_string()];
        assert!(model_options.validate().is_err());
        model_options.host_resident_tensor_patterns =
            vec![r"^blk\.3\.ffn_.*_exps\.weight$".to_string()];
        assert!(model_options.validate().is_ok());
    }

    #[test]
    fn logits_are_owned_values() {
        let logits = ForgeCoreLogits {
            token_index: 2,
            values: vec![1.0, -2.0],
        };
        assert_eq!(logits.token_index(), 2);
        assert_eq!(logits.n_vocab(), 2);
        assert_eq!(logits.values(), &[1.0, -2.0]);
    }
}
