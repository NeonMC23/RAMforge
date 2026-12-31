//! Safe owner-thread adapter for forgeCORE's R12.0/R12.4 GPU APIs.
//!
//! All handles in this module are single-threaded (`!Send + !Sync` in
//! forgeCORE). RAMforge must create, use and release them on the thread that
//! owns the model context. R11.3 async workers remain host-I/O workers only
//! and never touch these handles.

use std::collections::BTreeSet;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use forge_core::{
    GpuBackend, GpuCapability, GpuDeviceCapabilities, GpuDeviceId, GpuDeviceInfo, GpuDeviceKind,
    GpuDeviceState, GpuError, GpuMemoryInfo, GpuPagedKv, GpuPagedKvLayout, GpuRuntime,
    GpuRuntimeStats,
};

pub const R12_GPU_ADAPTER_SCHEMA_VERSION: u32 = 1;

/// Reference CUDA artifact SHA-256 recorded for the clean 16-patch / 30-file
/// native build (`b13531` `517de4be...` + patches 0001–0016) on the RTX 3050
/// validation machine (CUDA 13.5.37, GNU 16.2.1). Pass `--expected-sha256` to
/// verify an independently rebuilt artifact in a different toolchain
/// environment; the runtime adapter does not reject another independently
/// rebuilt artifact by hash, while build verification records and checks the
/// actual artifact separately.
pub const R12_4_REFERENCE_CUDA_ARTIFACT_SHA256: &str =
    "f5d3ea1852b517ace68e3581a32ffb11ca637f17c0981c1353277dd2b27084c4";

pub const R12_4_NATIVE_UPSTREAM_PIN: &str = "517de4be6d22b2a9d6612a384d8d4520ba519cd5";
pub const R12_4_NATIVE_SERIES_PATCHES: u32 = 16;
pub const R12_4_NATIVE_SERIES_CHANGED_FILES: u32 = 30;
pub const R12_4_NATIVE_SERIES_MANIFEST_SHA256: &str =
    "68576294bbcb33e2da7085b8c35b5c8440b12112c481d86a3a1c942dce398c01";

/// forgeCORE dependency revision pinned by RAMforge (FC-PAGED-KV D08/D09/D10
/// plus FC-TRANSFER-LIFECYCLE, FC-TRANSFER-CANCELLATION, FC-TRANSFER-RETIREMENT,
/// FC-SESSION-RETIREMENT and FC-CONTEXT-RETIREMENT validation on the unchanged
/// native `b13531` + 16-patch/30-file manifest).
/// Benchmark report fields emit this current pin; historical campaign evidence
/// records the pin that each campaign actually executed (for example earlier
/// R12.4 M1 evidence at `c7d80731e0aabf830e402f87699c1d6dacb0509f`).
pub const R12_4_FORGECORE_REV: &str = "2be18b38a3416c02d064f03235defc17a16af0b1";

/// Required native procedure symbols for R12.2, R12.3 and R12.4.
pub const R12_NATIVE_REQUIRED_PROCS: &[&str] = &[
    "ggml_backend_cuda_buffer_from_device_ptr",
    "ggml_backend_cuda_buffer_from_expert_ptrs",
    "ggml_backend_cuda_buffer_get_expert_ptr",
    "ggml_cuda_paged_kv_store",
    "ggml_cuda_paged_kv_attn",
    "ggml_backend_cuda_paged_kv_store",
    "ggml_backend_cuda_paged_kv_attn",
];

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum GpuAdapterError {
    #[error("invalid GPU argument: {0}")]
    InvalidArgument(String),
    #[error("unsupported GPU operation: {0}")]
    Unsupported(String),
    #[error("GPU device unavailable: {0}")]
    DeviceUnavailable(String),
    #[error("GPU out of memory: {0}")]
    OutOfMemory(String),
    #[error("GPU busy: {0}")]
    Busy(String),
    #[error("stale GPU generation: {0}")]
    StaleGeneration(String),
    #[error("GPU resource not found: {0}")]
    NotFound(String),
    #[error("device memory budget: {0}")]
    Budget(String),
    #[error("GPU operation failed: {0}")]
    Internal(String),
    #[error("GPU runtime has been shut down")]
    Shutdown,
    #[error("invalid GPU state: {0}")]
    InvalidState(String),
}

impl From<GpuError> for GpuAdapterError {
    fn from(error: GpuError) -> Self {
        match error {
            GpuError::InvalidArgument(message) => Self::InvalidArgument(message),
            GpuError::NotFound(message) => Self::NotFound(message),
            GpuError::StaleGeneration(message) => Self::StaleGeneration(message),
            GpuError::Unsupported(message) => Self::Unsupported(message),
            GpuError::DeviceUnavailable(message) | GpuError::DeviceNotInitialized(message) => {
                Self::DeviceUnavailable(message)
            }
            GpuError::OutOfMemory(message) => Self::OutOfMemory(message),
            GpuError::Busy(message) => Self::Busy(message),
            GpuError::Misaligned(message)
            | GpuError::SizeMismatch(message)
            | GpuError::NotHostAccessible(message)
            | GpuError::NotDeviceAccessible(message) => Self::InvalidArgument(message),
            GpuError::Cuda(message)
            | GpuError::Internal(message)
            | GpuError::NotReady(message)
            | GpuError::Io(message) => Self::Internal(message),
            GpuError::CancellationUnsupported(message) => Self::Unsupported(message),
            GpuError::AlreadyReleased(message) => Self::InvalidArgument(message),
            GpuError::InvalidState(message) => Self::InvalidState(message),
            GpuError::Shutdown => Self::Shutdown,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum R12CapabilityState {
    Supported,
    Unsupported,
    #[default]
    RequiresProbe,
    Unavailable,
}

impl R12CapabilityState {
    pub fn label(self) -> &'static str {
        match self {
            Self::Supported => "supported",
            Self::Unsupported => "unsupported",
            Self::RequiresProbe => "requires_probe",
            Self::Unavailable => "unavailable",
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuDeviceCapabilitiesSnapshot {
    pub bits: u64,
    pub host_pageable: bool,
    pub host_pinned: bool,
    pub device_memory: bool,
    pub async_transfers: bool,
    pub device_to_device: bool,
    pub streams: bool,
    pub events: bool,
    pub host_registration: bool,
    pub device_registration: bool,
    pub peer_to_peer: bool,
    pub unified_memory: bool,
    pub host_to_host: bool,
}

impl From<GpuDeviceCapabilities> for GpuDeviceCapabilitiesSnapshot {
    fn from(capabilities: GpuDeviceCapabilities) -> Self {
        Self {
            bits: capabilities.bits(),
            host_pageable: capabilities.contains(GpuCapability::HostPageable),
            host_pinned: capabilities.contains(GpuCapability::HostPinned),
            device_memory: capabilities.contains(GpuCapability::DeviceMemory),
            async_transfers: capabilities.contains(GpuCapability::AsyncTransfers),
            device_to_device: capabilities.contains(GpuCapability::DeviceToDevice),
            streams: capabilities.contains(GpuCapability::Streams),
            events: capabilities.contains(GpuCapability::Events),
            host_registration: capabilities.contains(GpuCapability::HostRegistration),
            device_registration: capabilities.contains(GpuCapability::DeviceRegistration),
            peer_to_peer: capabilities.contains(GpuCapability::PeerToPeer),
            unified_memory: capabilities.contains(GpuCapability::UnifiedMemory),
            host_to_host: capabilities.contains(GpuCapability::HostToHost),
        }
    }
}

fn gpu_device_state_label(state: GpuDeviceState) -> &'static str {
    match state {
        GpuDeviceState::Discovered => "discovered",
        GpuDeviceState::Initialized => "initialized",
        GpuDeviceState::Available => "available",
        GpuDeviceState::Unavailable => "unavailable",
        GpuDeviceState::Faulted => "faulted",
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuDeviceSnapshot {
    pub index: u32,
    pub ordinal: u32,
    pub backend: String,
    pub kind: String,
    pub name: String,
    pub backend_name: String,
    pub uuid: String,
    pub total_bytes: u64,
    pub free_bytes: u64,
    pub compute_major: u32,
    pub compute_minor: u32,
    pub driver_version: i32,
    pub initialized: bool,
    pub available: bool,
    pub healthy: bool,
    pub last_error: String,
    #[serde(default)]
    pub state: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub capabilities: GpuDeviceCapabilitiesSnapshot,
}

impl GpuDeviceSnapshot {
    fn from_info(info: &GpuDeviceInfo) -> Self {
        Self {
            index: info.id.index(),
            ordinal: info.ordinal,
            backend: format!("{:?}", info.backend).to_ascii_lowercase(),
            kind: format!("{:?}", info.kind).to_ascii_lowercase(),
            name: info.name.clone(),
            backend_name: info.backend_name.clone(),
            uuid: info.uuid.clone(),
            total_bytes: info.total_bytes,
            free_bytes: info.free_bytes,
            compute_major: info.compute_major,
            compute_minor: info.compute_minor,
            driver_version: info.driver_version,
            initialized: info.initialized,
            available: info.available,
            healthy: info.healthy,
            last_error: info.last_error.clone(),
            state: gpu_device_state_label(info.state).to_string(),
            description: info.description.clone(),
            capabilities: info.capabilities.into(),
        }
    }

    /// Match the same safe public selector forms as `R12GpuRuntime::open`
    /// (`cuda:N`, ordinal/index, name/UUID/backend substring, or generic).
    pub fn matches_selector(&self, value: &str) -> bool {
        let value = value.trim();
        if value.is_empty()
            || value.eq_ignore_ascii_case("auto")
            || value.eq_ignore_ascii_case("cuda")
            || value.eq_ignore_ascii_case("gpu")
        {
            return true;
        }
        let lower = value.to_ascii_lowercase();
        let numeric = lower
            .strip_prefix("cuda:")
            .or_else(|| lower.strip_prefix("gpu:"))
            .unwrap_or(&lower)
            .parse::<u32>()
            .ok();
        numeric.is_some_and(|index| self.index == index || self.ordinal == index)
            || self.name.to_ascii_lowercase().contains(&lower)
            || (!self.uuid.is_empty() && self.uuid.to_ascii_lowercase().contains(&lower))
            || self.backend_name.eq_ignore_ascii_case(value)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuMemorySnapshot {
    pub free_bytes: u64,
    pub total_bytes: u64,
}

impl From<GpuMemoryInfo> for GpuMemorySnapshot {
    fn from(info: GpuMemoryInfo) -> Self {
        Self {
            free_bytes: info.free_bytes,
            total_bytes: info.total_bytes,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuRuntimeStatsSnapshot {
    pub allocation_requests: u64,
    pub allocation_successes: u64,
    pub allocation_failures: u64,
    pub releases: u64,
    pub current_owned_bytes: u64,
    pub high_water_owned_bytes: u64,
    pub current_registered_bytes: u64,
    pub high_water_registered_bytes: u64,
    pub current_device_bytes: u64,
    pub current_pinned_bytes: u64,
    pub current_pageable_bytes: u64,
    pub transfer_requests: u64,
    pub transfer_completed: u64,
    pub transfer_failed: u64,
    pub transfer_bytes: u64,
    pub active_leases: u64,
    pub active_bindings: u64,
    pub inflight_operations: u64,
    pub host_write_bytes: u64,
    pub host_read_bytes: u64,
    pub driver_available: bool,
    pub driver_version: i32,
}

impl From<GpuRuntimeStats> for GpuRuntimeStatsSnapshot {
    fn from(stats: GpuRuntimeStats) -> Self {
        Self {
            allocation_requests: stats.allocation_requests,
            allocation_successes: stats.allocation_successes,
            allocation_failures: stats.allocation_failures,
            releases: stats.releases,
            current_owned_bytes: stats.current_owned_bytes,
            high_water_owned_bytes: stats.high_water_owned_bytes,
            current_registered_bytes: stats.current_registered_bytes,
            high_water_registered_bytes: stats.high_water_registered_bytes,
            current_device_bytes: stats.current_device_bytes,
            current_pinned_bytes: stats.current_pinned_bytes,
            current_pageable_bytes: stats.current_pageable_bytes,
            transfer_requests: stats.transfer_requests,
            transfer_completed: stats.transfer_completed,
            transfer_failed: stats.transfer_failed,
            transfer_bytes: stats.transfer_bytes,
            active_leases: stats.active_leases,
            active_bindings: stats.active_bindings,
            inflight_operations: stats.inflight_operations,
            host_write_bytes: stats.host_write_bytes,
            host_read_bytes: stats.host_read_bytes,
            driver_available: stats.driver_available,
            driver_version: stats.driver_version,
        }
    }
}

/// Read-only R12 GPU device/driver discovery result. This never initializes a
/// device or opens a native object; runtime_initialized/execution_usable stay
/// false and R12.4 paged-KV capability remains `requires_probe` until an
/// explicit live runtime probe succeeds.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct R12GpuDiscoveryReport {
    pub schema_version: u32,
    pub selector: Option<String>,
    pub driver_available: bool,
    pub driver_version: i32,
    pub runtime_contract_version: u32,
    pub cuda_device_count: u32,
    pub cuda_devices: Vec<GpuDeviceSnapshot>,
    pub selected_device: Option<GpuDeviceSnapshot>,
    pub selection_error: Option<String>,
    pub runtime_initialized: bool,
    pub execution_usable: bool,
    pub native_paged_kv_capability: R12CapabilityState,
    pub native_paged_kv_reason: String,
    pub loaded_cuda_library_paths: Vec<String>,
    pub loaded_cuda_library_sha256: Option<String>,
    pub notes: Vec<String>,
}

/// Discover CUDA devices/driver facts through forgeCORE's safe public runtime
/// API without calling `initialize_device`, `GpuPagedKv::open` or any probe that
/// mutates device state.
pub fn discover_r12_gpu(selector: Option<&str>) -> Result<R12GpuDiscoveryReport, GpuAdapterError> {
    let runtime = GpuRuntime::new().map_err(GpuAdapterError::from)?;
    let driver = runtime.driver_info().map_err(GpuAdapterError::from)?;
    let devices = runtime.devices().map_err(GpuAdapterError::from)?;
    let cuda_devices = devices
        .into_iter()
        .filter(|device| {
            matches!(device.backend, GpuBackend::Cuda)
                && matches!(
                    device.kind,
                    GpuDeviceKind::Gpu | GpuDeviceKind::IntegratedGpu
                )
        })
        .map(|device| GpuDeviceSnapshot::from_info(&device))
        .collect::<Vec<_>>();
    let wanted = selector.map(str::trim).filter(|value| !value.is_empty());
    let (selected_device, selection_error) = if cuda_devices.is_empty() {
        (
            None,
            Some("no CUDA device is exposed by forgeCORE's R12.0 GPU runtime".to_string()),
        )
    } else {
        match wanted {
            None | Some("auto") | Some("cuda") | Some("gpu") => (
                cuda_devices
                    .iter()
                    .find(|device| device.available && device.healthy)
                    .or_else(|| cuda_devices.first())
                    .cloned(),
                None,
            ),
            Some(value) => {
                let mut found = cuda_devices
                    .iter()
                    .filter(|device| device.matches_selector(value));
                let first = found.next().cloned();
                match first {
                    None => (
                        None,
                        Some(format!(
                            "CUDA device selector '{value}' matched no R12.0 CUDA device"
                        )),
                    ),
                    Some(device) => {
                        if found.next().is_some() {
                            (
                                None,
                                Some(format!(
                                    "CUDA device selector '{value}' is ambiguous; use cuda:N"
                                )),
                            )
                        } else {
                            (Some(device), None)
                        }
                    }
                }
            }
        }
    };
    let paths = loaded_cuda_library_paths();
    let sha256 = paths.first().and_then(|path| sha256_file(path).ok());
    let native_paged_kv_capability = if selected_device.is_some() {
        R12CapabilityState::RequiresProbe
    } else {
        R12CapabilityState::Unavailable
    };
    let native_paged_kv_reason = if selected_device.is_some() {
        "device discovery alone does not establish R12.4 paged-KV procedure support; an explicit initialized runtime probe is required"
            .to_string()
    } else {
        selection_error
            .clone()
            .unwrap_or_else(|| "no selected CUDA device".to_string())
    };
    Ok(R12GpuDiscoveryReport {
        schema_version: R12_GPU_ADAPTER_SCHEMA_VERSION,
        selector: wanted.map(str::to_string),
        driver_available: driver.available,
        driver_version: driver.version,
        runtime_contract_version: GpuRuntime::contract_version(),
        cuda_device_count: cuda_devices.len() as u32,
        cuda_devices,
        selected_device,
        selection_error,
        runtime_initialized: false,
        execution_usable: false,
        native_paged_kv_capability,
        native_paged_kv_reason,
        loaded_cuda_library_paths: paths,
        loaded_cuda_library_sha256: sha256,
        notes: vec![
            "Read-only forgeCORE device discovery: no device initialization, allocation or native paged-KV probe was performed."
                .to_string(),
            "Discovery does not imply execution usability or R12.4 native procedure support."
                .to_string(),
        ],
    })
}

/// Result of an actual R12.4 paged-KV native procedure probe.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct R12PagedKvProbeResult {
    pub schema_version: u32,
    pub state: R12CapabilityState,
    pub runtime_contract_version: u32,
    pub device: GpuDeviceSnapshot,
    pub paged_kv_contract_version: Option<u32>,
    pub error: Option<String>,
    pub loaded_cuda_library_paths: Vec<String>,
    pub loaded_cuda_library_sha256: Option<String>,
    #[serde(default)]
    pub session_retirement_contract_version: Option<u32>,
    #[serde(default)]
    pub session_retirement_pending_handles: Option<u32>,
    #[serde(default)]
    pub session_retirement_clear: Option<bool>,
    #[serde(default)]
    pub session_shutdown_gate: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct R12GpuRuntimeReport {
    pub schema_version: u32,
    pub runtime_contract_version: u32,
    pub device: GpuDeviceSnapshot,
    pub device_memory: GpuMemorySnapshot,
    pub stats: GpuRuntimeStatsSnapshot,
    pub loaded_cuda_library_paths: Vec<String>,
    pub loaded_cuda_library_sha256: Option<String>,
}

/// Owner of the forgeCORE R12.0 GPU runtime and selected CUDA device.
pub struct R12GpuRuntime {
    runtime: Arc<GpuRuntime>,
    device: GpuDeviceInfo,
}

impl R12GpuRuntime {
    /// Open the R12.0 GPU runtime and select/initialize one CUDA device.
    ///
    /// `selector` accepts `None`/`auto`, `cuda`, `cuda:N`, a numeric
    /// runtime/ordinal index, or a unique substring of the device name/UUID.
    pub fn open(selector: Option<&str>) -> Result<Self, GpuAdapterError> {
        let runtime = GpuRuntime::new().map_err(GpuAdapterError::from)?;
        let devices = runtime.devices().map_err(GpuAdapterError::from)?;
        let cuda_devices = devices
            .into_iter()
            .filter(|device| {
                matches!(device.backend, GpuBackend::Cuda)
                    && matches!(
                        device.kind,
                        GpuDeviceKind::Gpu | GpuDeviceKind::IntegratedGpu
                    )
            })
            .collect::<Vec<_>>();
        if cuda_devices.is_empty() {
            return Err(GpuAdapterError::DeviceUnavailable(
                "no CUDA device is exposed by forgeCORE's R12.0 GPU runtime".to_string(),
            ));
        }
        let wanted = selector.map(str::trim).filter(|value| !value.is_empty());
        let selected = match wanted {
            None | Some("auto") | Some("cuda") | Some("gpu") => cuda_devices
                .iter()
                .find(|device| device.available && device.healthy)
                .or_else(|| cuda_devices.first())
                .cloned()
                .ok_or_else(|| {
                    GpuAdapterError::DeviceUnavailable("no CUDA device selected".to_string())
                })?,
            Some(value) => {
                let mut found = cuda_devices
                    .iter()
                    .filter(|device| GpuDeviceSnapshot::from_info(device).matches_selector(value));
                let first = found.next().cloned().ok_or_else(|| {
                    GpuAdapterError::DeviceUnavailable(format!(
                        "CUDA device selector '{value}' matched no R12.0 CUDA device"
                    ))
                })?;
                if found.next().is_some() {
                    return Err(GpuAdapterError::InvalidArgument(format!(
                        "CUDA device selector '{value}' is ambiguous; use cuda:N"
                    )));
                }
                first
            }
        };
        let initialized = runtime
            .initialize_device(selected.id)
            .map_err(GpuAdapterError::from)?;
        if !initialized.initialized || !initialized.available || !initialized.healthy {
            return Err(GpuAdapterError::DeviceUnavailable(format!(
                "CUDA device {} ({}) is not initialized/available/healthy (state={}): {}",
                initialized.id.index(),
                initialized.name,
                gpu_device_state_label(initialized.state),
                initialized.last_error
            )));
        }
        Ok(Self {
            runtime: Arc::new(runtime),
            device: initialized,
        })
    }

    pub fn runtime(&self) -> &GpuRuntime {
        &self.runtime
    }

    pub fn runtime_arc(&self) -> Arc<GpuRuntime> {
        Arc::clone(&self.runtime)
    }

    pub fn device(&self) -> &GpuDeviceInfo {
        &self.device
    }

    pub fn device_id(&self) -> GpuDeviceId {
        self.device.id
    }

    pub fn device_snapshot(&self) -> GpuDeviceSnapshot {
        GpuDeviceSnapshot::from_info(&self.device)
    }

    pub fn device_memory(&self) -> Result<GpuMemorySnapshot, GpuAdapterError> {
        self.runtime
            .device_memory(self.device.id)
            .map(Into::into)
            .map_err(GpuAdapterError::from)
    }

    pub fn stats(&self) -> Result<GpuRuntimeStatsSnapshot, GpuAdapterError> {
        self.runtime
            .stats()
            .map(Into::into)
            .map_err(GpuAdapterError::from)
    }

    pub fn report(&self) -> Result<R12GpuRuntimeReport, GpuAdapterError> {
        let memory = self.device_memory()?;
        let stats = self.stats()?;
        let paths = loaded_cuda_library_paths();
        let sha256 = paths.first().and_then(|path| sha256_file(path).ok());
        Ok(R12GpuRuntimeReport {
            schema_version: R12_GPU_ADAPTER_SCHEMA_VERSION,
            runtime_contract_version: GpuRuntime::contract_version(),
            device: self.device_snapshot(),
            device_memory: memory,
            stats,
            loaded_cuda_library_paths: paths,
            loaded_cuda_library_sha256: sha256,
        })
    }

    /// Explicitly probe the R12.4 paged-KV procedures by opening the public
    /// standalone `GpuPagedKv` session and shutting it down immediately.
    ///
    /// Generic CUDA availability is not treated as proof of R12.4 support.
    pub fn probe_cuda_paged_kv(&self) -> R12PagedKvProbeResult {
        let layout = GpuPagedKvLayout {
            n_layer: 1,
            n_head: 1,
            n_head_kv: 1,
            head_dim_k: 1,
            head_dim_v: 1,
            block_tokens: 1,
            dtype_k: forge_core::DType::F32,
            dtype_v: forge_core::DType::F32,
        };
        let paths = loaded_cuda_library_paths();
        let sha256 = paths.first().and_then(|path| sha256_file(path).ok());
        let result = GpuPagedKv::open(&self.runtime, self.device.id, layout).and_then(
            |mut paged| {
                let retirement = paged.retirement_observation()?;
                let state = paged.try_shutdown()?;
                Ok((state, retirement))
            },
        );
        match result {
            Ok((state, retirement)) => R12PagedKvProbeResult {
                schema_version: R12_GPU_ADAPTER_SCHEMA_VERSION,
                state: R12CapabilityState::Supported,
                runtime_contract_version: GpuRuntime::contract_version(),
                device: self.device_snapshot(),
                paged_kv_contract_version: Some(state.contract_version),
                error: None,
                loaded_cuda_library_paths: paths,
                loaded_cuda_library_sha256: sha256,
                session_retirement_contract_version: Some(retirement.contract_version),
                session_retirement_pending_handles: Some(retirement.pending),
                session_retirement_clear: Some(retirement.is_clear()),
                session_shutdown_gate: "clear".to_string(),
            },
            Err(error) => {
                let gate = match &error {
                    GpuError::Busy(_) => "busy_pending_owner_thread_drain",
                    GpuError::DeviceUnavailable(_) => "failed_retained_restart_required",
                    GpuError::InvalidState(_) => "invalid_state",
                    _ => "error",
                }
                .to_string();
                R12PagedKvProbeResult {
                    schema_version: R12_GPU_ADAPTER_SCHEMA_VERSION,
                    state: R12CapabilityState::Unsupported,
                    runtime_contract_version: GpuRuntime::contract_version(),
                    device: self.device_snapshot(),
                    paged_kv_contract_version: None,
                    error: Some(error.to_string()),
                    loaded_cuda_library_paths: paths,
                    loaded_cuda_library_sha256: sha256,
                    session_retirement_contract_version: Some(
                        forge_core::GPU_SESSION_RETIREMENT_CONTRACT_VERSION,
                    ),
                    session_retirement_pending_handles: None,
                    session_retirement_clear: None,
                    session_shutdown_gate: gate,
                }
            }
        }
    }

    /// Eagerly shut down the R12.0 runtime after all resources are released.
    /// Returns `Busy` if native streaming resources still keep the runtime
    /// alive; that is a lifecycle error, not a cleanup bypass.
    pub fn shutdown(&self) -> Result<(), GpuAdapterError> {
        self.runtime.shutdown().map_err(GpuAdapterError::from)
    }
}

/// Return loaded native CUDA library paths from `/proc/self/maps`.
pub fn loaded_cuda_library_paths() -> Vec<String> {
    let Ok(maps) = std::fs::read_to_string("/proc/self/maps") else {
        return Vec::new();
    };
    let mut paths = BTreeSet::new();
    for line in maps.lines() {
        let Some(path) = line.split_whitespace().last() else {
            continue;
        };
        if path.starts_with('/') && path.contains("libggml-cuda.so") {
            paths.insert(path.to_string());
        }
    }
    paths.into_iter().collect()
}

/// Compute SHA-256 with the system `sha256sum` utility for evidence/diagnostics.
pub fn sha256_file(path: &str) -> Result<String, String> {
    let output = std::process::Command::new("sha256sum")
        .arg(path)
        .output()
        .map_err(|error| format!("run sha256sum: {error}"))?;
    if !output.status.success() {
        return Err(format!(
            "sha256sum failed for {path}: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    let text = String::from_utf8_lossy(&output.stdout);
    text.split_whitespace()
        .next()
        .map(str::to_string)
        .ok_or_else(|| format!("sha256sum produced no digest for {path}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capability_states_are_explicit() {
        assert_eq!(R12CapabilityState::RequiresProbe.label(), "requires_probe");
        assert_eq!(R12CapabilityState::Supported.label(), "supported");
        assert_ne!(
            R12CapabilityState::RequiresProbe,
            R12CapabilityState::Supported
        );
    }

    #[test]
    fn gpu_error_mapping_preserves_typed_domains() {
        let error: GpuAdapterError =
            GpuError::Unsupported("missing patch 0011 proc".to_string()).into();
        assert!(matches!(error, GpuAdapterError::Unsupported(_)));
        let error: GpuAdapterError = GpuError::Busy("mapped block".to_string()).into();
        assert!(matches!(error, GpuAdapterError::Busy(_)));
        let error: GpuAdapterError = GpuError::StaleGeneration("old table".to_string()).into();
        assert!(matches!(error, GpuAdapterError::StaleGeneration(_)));
        let error: GpuAdapterError = GpuError::OutOfMemory("device alloc".to_string()).into();
        assert!(matches!(error, GpuAdapterError::OutOfMemory(_)));
    }

    #[test]
    fn required_proc_list_covers_r12_2_through_r12_4() {
        assert!(R12_NATIVE_REQUIRED_PROCS.contains(&"ggml_backend_cuda_buffer_from_device_ptr"));
        assert!(R12_NATIVE_REQUIRED_PROCS.contains(&"ggml_backend_cuda_buffer_from_expert_ptrs"));
        assert!(R12_NATIVE_REQUIRED_PROCS.contains(&"ggml_backend_cuda_paged_kv_attn"));
        assert_eq!(R12_NATIVE_REQUIRED_PROCS.len(), 7);
    }
}
