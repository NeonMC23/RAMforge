//! Versioned operational execution-plan contract.
//!
//! Plans are resolved into a concrete CPU runtime configuration and explicitly
//! report which fields were applied, constrained, advisory, unsupported, or
//! unknown. Nothing in this module authorizes reclamation or automatic profile
//! switching.

use serde::{Deserialize, Serialize};

use crate::context_config::ContextConfig;
use crate::machine_profile::MachineProfile;
use crate::model_requirements::ModelRequirements;

pub const RUNTIME_PLAN_SCHEMA_VERSION: u32 = 3;

/// Execution mode represented by a plan. CPU, GPU, and hybrid placement are
/// forwarded to native; the service confirms effective placement by readback
/// after load and never falls back silently.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionMode {
    Cpu,
    Gpu,
    Hybrid,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RuntimeProfileKind {
    MaximumPerformance,
    Balanced,
    Background,
    Custom,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FieldStatus {
    /// The value is forwarded and has a native readback or direct effect.
    Applied,
    /// The value was requested but constrained by model or machine limits.
    Constrained,
    /// The value is forwarded but has no native getter at the pinned revision.
    Forwarded,
    /// The value is planning-only and not applied by the executor.
    Advisory,
    /// The value cannot be applied at all.
    Unsupported,
    /// The value is unknown because the required observation is unavailable.
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanField {
    pub field: String,
    pub status: FieldStatus,
    pub requested: Option<String>,
    pub effective: Option<String>,
    pub reason: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EffectiveRuntimeConfig {
    pub execution_mode: ExecutionMode,
    pub backend: String,
    pub device_id: String,
    pub gpu_layers: u32,
    pub context_tokens: u32,
    pub batch_tokens: u32,
    pub ubatch_tokens: u32,
    pub sequence_max: u32,
    /// Native unified KV storage request. The pinned runtime has no public
    /// getter for the effective mode, so this is a requested value unless the
    /// allocation observation confirms its effect.
    #[serde(default)]
    pub kv_unified: bool,
    pub threads: u32,
    pub threads_batch: u32,
    pub load_mode: String,
    pub weight_repacking: bool,
    pub kv_type_k: String,
    pub kv_type_v: String,
    pub flash_attn: String,
    pub offload_kqv: bool,
    pub op_offload: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimePlan {
    pub schema_version: u32,
    pub profile: RuntimeProfileKind,
    pub model_path: String,
    pub model_fingerprint: Option<String>,
    pub architecture: Option<crate::model_architecture::ModelArchitecture>,
    pub requested_device: Option<String>,
    pub requested_gpu_layers: Option<u32>,
    pub effective: EffectiveRuntimeConfig,
    pub fields: Vec<PlanField>,
    pub warnings: Vec<String>,
    pub observation_only: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CustomRuntimeRequest {
    pub context_tokens: Option<u32>,
    pub batch_tokens: Option<u32>,
    pub threads: Option<u32>,
    pub load_mode: Option<String>,
    pub no_repack: Option<bool>,
    /// `cpu`, `auto`, a backend name, or a discovered device id.
    pub device: Option<String>,
    /// Requested offloaded transformer layers. `0` means CPU.
    pub gpu_layers: Option<u32>,
}

impl RuntimePlan {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != RUNTIME_PLAN_SCHEMA_VERSION {
            return Err(format!(
                "unsupported runtime plan schema {}",
                self.schema_version
            ));
        }
        if self.effective.context_tokens == 0
            || self.effective.batch_tokens == 0
            || self.effective.ubatch_tokens == 0
            || self.effective.threads == 0
        {
            return Err("effective runtime values must be greater than zero".to_string());
        }
        if self.effective.batch_tokens > self.effective.context_tokens {
            return Err("effective batch exceeds effective context".to_string());
        }
        if self.effective.ubatch_tokens > self.effective.batch_tokens {
            return Err("effective micro-batch exceeds effective batch".to_string());
        }
        if self.effective.sequence_max == 0 {
            return Err("effective sequence count must be greater than zero".to_string());
        }
        if !matches!(
            self.effective.load_mode.as_str(),
            "mmap" | "mmap-no-prefetch"
        ) {
            return Err(format!(
                "unsupported runtime load_mode '{}'; this adapter currently forwards only 'mmap' or 'mmap-no-prefetch'",
                self.effective.load_mode
            ));
        }
        match self.effective.execution_mode {
            ExecutionMode::Cpu if self.effective.gpu_layers != 0 => {
                return Err("CPU plan carries a non-zero GPU layer count".to_string())
            }
            ExecutionMode::Gpu | ExecutionMode::Hybrid if self.effective.gpu_layers == 0 => {
                return Err("GPU plan has no offloaded layers".to_string())
            }
            _ => {}
        }
        Ok(())
    }

    pub fn to_json(&self) -> Result<serde_json::Value, String> {
        serde_json::to_value(self).map_err(|error| error.to_string())
    }
}

fn push(
    fields: &mut Vec<PlanField>,
    field: &str,
    status: FieldStatus,
    requested: Option<String>,
    effective: Option<String>,
    reason: Option<String>,
) {
    fields.push(PlanField {
        field: field.to_string(),
        status,
        requested,
        effective,
        reason,
    });
}

impl RuntimePlan {
    /// Resolve a profile request against observed machine/model constraints.
    /// This does not load the model; the service reads back native values later.
    pub fn resolve(
        machine: &MachineProfile,
        requirements: &ModelRequirements,
        model_path: &str,
        profile: RuntimeProfileKind,
        custom: &CustomRuntimeRequest,
    ) -> Result<Self, String> {
        Self::resolve_with_context(
            machine,
            requirements,
            model_path,
            profile,
            custom,
            &ContextConfig::default(),
        )
    }

    /// Resolve the explicit bounded CPU execution contract.
    ///
    /// The returned plan is CPU-only, file-backed `mmap-no-prefetch`, disables
    /// CPU weight repacking, uses one sequence and requests no KQV/op offload.
    /// Admission is a separate step: this plan does not imply that host memory
    /// is sufficient.
    pub fn resolve_bounded_cpu(
        machine: &MachineProfile,
        requirements: &ModelRequirements,
        model_path: &str,
        request: &crate::bounded_cpu::BoundedCpuRequest,
    ) -> Result<Self, String> {
        request.validate()?;
        let custom = CustomRuntimeRequest {
            context_tokens: Some(request.context_tokens),
            batch_tokens: Some(request.batch_tokens),
            threads: Some(request.threads),
            load_mode: Some("mmap-no-prefetch".to_string()),
            no_repack: Some(true),
            device: Some("cpu".to_string()),
            gpu_layers: Some(0),
        };
        let context = ContextConfig {
            kv_type_k: request.kv_type_k,
            kv_type_v: request.kv_type_v,
            batch_tokens: Some(request.batch_tokens),
            ubatch_tokens: request.ubatch_tokens,
            sequence_max: Some(1),
            threads_batch: Some(request.threads),
            offload_kqv: Some(false),
            op_offload: Some(false),
            ..ContextConfig::default()
        };
        let mut plan = Self::resolve_with_context(
            machine,
            requirements,
            model_path,
            RuntimeProfileKind::Custom,
            &custom,
            &context,
        )?;
        plan.warnings.push(
            "bounded CPU contract: CPU-only, file-backed mmap-no-prefetch, CPU repacking disabled, single sequence; separate admission must pass before load/context allocation"
                .to_string(),
        );
        Ok(plan)
    }

    /// Resolve a plan with explicit context settings (KV dtype, flash
    /// attention, batch, micro-batch, sequences, offload).
    pub fn resolve_with_context(
        machine: &MachineProfile,
        requirements: &ModelRequirements,
        model_path: &str,
        profile: RuntimeProfileKind,
        custom: &CustomRuntimeRequest,
        context_config: &ContextConfig,
    ) -> Result<Self, String> {
        if model_path.is_empty() {
            return Err("model path is empty".to_string());
        }
        context_config.validate()?;
        let available = machine
            .cpu
            .available_threads
            .as_ref()
            .copied()
            .unwrap_or(1)
            .max(1);
        // CPU inference is usually fastest at physical-core count; logical SMT
        // siblings add contention. Fall back to available threads when the
        // topology is unknown.
        let physical = machine
            .cpu
            .hardware_physical_cores
            .as_ref()
            .copied()
            .unwrap_or(available)
            .clamp(1, available);
        let model_max = requirements
            .model_max_context_tokens
            .and_then(|value| u32::try_from(value).ok());
        let requested_context = custom
            .context_tokens
            .or(match profile {
                RuntimeProfileKind::MaximumPerformance => model_max.map(|value| value.min(8192)),
                RuntimeProfileKind::Balanced => model_max.map(|value| value.min(4096)),
                RuntimeProfileKind::Background => model_max.map(|value| value.min(2048)),
                RuntimeProfileKind::Custom => model_max,
            })
            .unwrap_or(2048)
            .max(1);
        let context = model_max
            .map(|max| requested_context.min(max))
            .unwrap_or(requested_context);
        let requested_batch = context_config
            .batch_tokens
            .or(custom.batch_tokens)
            .unwrap_or_else(|| context.min(2048))
            .max(1);
        let batch = requested_batch.min(context);
        let requested_ubatch = context_config
            .ubatch_tokens
            .unwrap_or_else(|| batch.min(512))
            .max(1);
        let ubatch = requested_ubatch.min(batch);
        let sequence_max = context_config.sequence_max.unwrap_or(1);
        let kv_unified = context_config.kv_unified.unwrap_or(false);
        let requested_threads = custom.threads.unwrap_or(match profile {
            RuntimeProfileKind::MaximumPerformance => physical,
            RuntimeProfileKind::Balanced => physical,
            RuntimeProfileKind::Background => 1,
            RuntimeProfileKind::Custom => physical,
        });
        let threads = requested_threads.min(available).max(1);
        let requested_threads_batch = context_config.threads_batch.unwrap_or(threads).max(1);
        let threads_batch = requested_threads_batch.min(available).max(1);
        let kv_type_k = context_config.kv_type_k.unwrap_or_default();
        let kv_type_v = context_config.kv_type_v.unwrap_or(kv_type_k);
        if requirements
            .architecture
            .as_deref()
            .is_some_and(|architecture| architecture.contains("deepseek"))
            && kv_type_k != kv_type_v
        {
            return Err(
                "MLA architectures require matching K and V cache types; set both to the same dtype"
                    .to_string(),
            );
        }
        let flash_attn = context_config.flash_attn.unwrap_or_default();
        let offload_kqv = context_config.offload_kqv.unwrap_or(true);
        let op_offload = context_config.op_offload.unwrap_or(true);
        let load_mode = custom.load_mode.clone().unwrap_or_else(|| match profile {
            RuntimeProfileKind::MaximumPerformance => "mmap".to_string(),
            RuntimeProfileKind::Balanced => "mmap".to_string(),
            RuntimeProfileKind::Background => "mmap-no-prefetch".to_string(),
            RuntimeProfileKind::Custom => "mmap".to_string(),
        });
        let no_repack = custom.no_repack.unwrap_or(matches!(
            profile,
            RuntimeProfileKind::Balanced | RuntimeProfileKind::Background
        ));
        let weight_repacking = !no_repack;

        let requested_device = custom.device.clone();
        let requested_gpu_layers = custom.gpu_layers;
        let device_requests_gpu = requested_device
            .as_deref()
            .is_some_and(|device| !device.eq_ignore_ascii_case("cpu"));
        let wants_gpu = device_requests_gpu || requested_gpu_layers.unwrap_or(0) > 0;
        let (execution_mode, gpu_layers, effective_device) = if wants_gpu {
            if !machine.backend_inventory.gpu_offload_available {
                let detail = if machine.backend_inventory.notes.is_empty() {
                    "no GPU backend/device is registered in this process".to_string()
                } else {
                    machine.backend_inventory.notes.join("; ")
                };
                return Err(format!(
                    "GPU execution requested but unavailable: {detail}. Use --device cpu."
                ));
            }
            let gpu_devices = machine
                .devices
                .iter()
                .filter(|device| device.kind != "cpu")
                .collect::<Vec<_>>();
            let device = match requested_device.as_deref() {
                None | Some("auto") | Some("gpu") | Some("cuda") => gpu_devices
                    .first()
                    .map(|device| device.id.clone())
                    .ok_or_else(|| {
                        "GPU execution requested but no GPU device was enumerated".to_string()
                    })?,
                Some(requested) => gpu_devices
                    .iter()
                    .find(|device| device.id == requested || device.backend_id == requested)
                    .map(|device| device.id.clone())
                    .ok_or_else(|| {
                        format!("requested GPU device '{requested}' was not enumerated")
                    })?,
            };
            let layer_total = requirements
                .architecture_info
                .as_ref()
                .and_then(|architecture| architecture.layer_count)
                .and_then(|count| u32::try_from(count).ok())
                .ok_or_else(|| {
                    "GPU planning requires architecture layer metadata; refusing to guess"
                        .to_string()
                })?;
            let total_with_output = layer_total.saturating_add(1);
            let requested_layers = requested_gpu_layers.ok_or_else(|| {
                "GPU device requested without --gpu-layers; specify a layer count".to_string()
            })?;
            let effective_layers = requested_layers.min(total_with_output);
            let mode = if effective_layers >= total_with_output {
                ExecutionMode::Gpu
            } else {
                ExecutionMode::Hybrid
            };
            (mode, effective_layers, device)
        } else {
            (ExecutionMode::Cpu, 0, "cpu".to_string())
        };

        let mut fields = Vec::new();
        let gpu_status = FieldStatus::Applied;
        push(
            &mut fields,
            "backend",
            gpu_status,
            requested_device.clone(),
            Some(match execution_mode {
                ExecutionMode::Cpu => "cpu".to_string(),
                ExecutionMode::Gpu => "gpu".to_string(),
                ExecutionMode::Hybrid => "hybrid".to_string(),
            }),
            Some(
                "forwarded to forgeCORE; effective placement is confirmed by native readback after load"
                    .to_string(),
            ),
        );
        push(
            &mut fields,
            "device",
            gpu_status,
            requested_device.clone(),
            Some(effective_device.clone()),
            None,
        );
        push(
            &mut fields,
            "gpu_layers",
            gpu_status,
            requested_gpu_layers.map(|value| value.to_string()),
            Some(gpu_layers.to_string()),
            (execution_mode != ExecutionMode::Cpu).then(|| {
                "effective layers will be confirmed by native readback after load".to_string()
            }),
        );
        push(
            &mut fields,
            "context_tokens",
            if context == requested_context {
                FieldStatus::Applied
            } else {
                FieldStatus::Constrained
            },
            Some(requested_context.to_string()),
            Some(context.to_string()),
            (context != requested_context)
                .then(|| "requested context exceeds model maximum".to_string()),
        );
        push(
            &mut fields,
            "batch_tokens",
            if batch == requested_batch {
                FieldStatus::Applied
            } else {
                FieldStatus::Constrained
            },
            Some(requested_batch.to_string()),
            Some(batch.to_string()),
            (batch != requested_batch)
                .then(|| "batch clamped to context".to_string())
                .or_else(|| Some("forwarded; native readback after load".to_string())),
        );
        push(
            &mut fields,
            "ubatch_tokens",
            if ubatch == requested_ubatch {
                FieldStatus::Applied
            } else {
                FieldStatus::Constrained
            },
            Some(requested_ubatch.to_string()),
            Some(ubatch.to_string()),
            (ubatch != requested_ubatch)
                .then(|| "micro-batch clamped to batch".to_string())
                .or_else(|| Some("forwarded; native readback after load".to_string())),
        );
        push(
            &mut fields,
            "kv_unified",
            FieldStatus::Applied,
            context_config.kv_unified.map(|value| value.to_string()),
            Some(kv_unified.to_string()),
            Some(
                "forwarded to forgeCORE; the pinned runtime has no effective-mode getter"
                    .to_string(),
            ),
        );
        push(
            &mut fields,
            "sequence_max",
            FieldStatus::Applied,
            Some(sequence_max.to_string()),
            Some(sequence_max.to_string()),
            Some("forwarded; native readback after load".to_string()),
        );
        push(
            &mut fields,
            "threads",
            if threads == requested_threads {
                FieldStatus::Applied
            } else {
                FieldStatus::Constrained
            },
            Some(requested_threads.to_string()),
            Some(threads.to_string()),
            (threads != requested_threads)
                .then(|| "thread count exceeds process-visible CPUs".to_string()),
        );
        push(
            &mut fields,
            "threads_batch",
            if threads_batch == requested_threads_batch {
                FieldStatus::Applied
            } else {
                FieldStatus::Constrained
            },
            Some(requested_threads_batch.to_string()),
            Some(threads_batch.to_string()),
            (threads_batch != requested_threads_batch)
                .then(|| "batch thread count exceeds process-visible CPUs".to_string()),
        );
        push(
            &mut fields,
            "load_mode",
            FieldStatus::Applied,
            None,
            Some(load_mode.clone()),
            None,
        );
        push(
            &mut fields,
            "weight_repacking",
            FieldStatus::Applied,
            None,
            Some(weight_repacking.to_string()),
            None,
        );
        push(
            &mut fields,
            "ram_budget",
            FieldStatus::Advisory,
            Some("user-provided or profile-derived".to_string()),
            None,
            Some("no hard cgroup enforcement is implied by a plan".to_string()),
        );
        push(
            &mut fields,
            "kv_type_k",
            FieldStatus::Forwarded,
            Some(kv_type_k.label().to_string()),
            Some(kv_type_k.label().to_string()),
            Some(
                "forwarded to the native context; no native KV dtype getter at the pinned revision"
                    .to_string(),
            ),
        );
        push(
            &mut fields,
            "kv_type_v",
            FieldStatus::Forwarded,
            Some(kv_type_v.label().to_string()),
            Some(kv_type_v.label().to_string()),
            Some(
                "forwarded to the native context; no native KV dtype getter at the pinned revision"
                    .to_string(),
            ),
        );
        push(
            &mut fields,
            "flash_attn",
            FieldStatus::Forwarded,
            Some(flash_attn.label().to_string()),
            Some(flash_attn.label().to_string()),
            Some("forwarded to the native context; resolved mode is backend-owned".to_string()),
        );
        push(
            &mut fields,
            "offload_kqv",
            FieldStatus::Applied,
            Some(offload_kqv.to_string()),
            Some(offload_kqv.to_string()),
            None,
        );
        push(
            &mut fields,
            "op_offload",
            FieldStatus::Applied,
            Some(op_offload.to_string()),
            Some(op_offload.to_string()),
            None,
        );
        let mut warnings = Vec::new();
        if machine.cpu.hardware_physical_cores.as_ref().is_none() {
            warnings
                .push("physical CPU topology unavailable; using logical availability".to_string());
        }
        if machine.memory.cgroup.limit_bytes.as_ref().is_none() {
            warnings
                .push("no finite cgroup memory limit observed; RAM budget is advisory".to_string());
        }
        if execution_mode != ExecutionMode::Cpu {
            warnings.push(
                "GPU/hybrid placement is requested; native effective placement must be confirmed after load"
                    .to_string(),
            );
        } else if machine.devices.iter().any(|device| device.kind != "cpu") {
            warnings
                .push("non-CPU devices exist but are not selected by this CPU plan".to_string());
        }
        let plan = Self {
            schema_version: RUNTIME_PLAN_SCHEMA_VERSION,
            profile,
            model_path: model_path.to_string(),
            model_fingerprint: requirements.model_fingerprint.clone(),
            architecture: requirements.architecture_info.clone(),
            requested_device,
            requested_gpu_layers,
            effective: EffectiveRuntimeConfig {
                execution_mode,
                backend: match execution_mode {
                    ExecutionMode::Cpu => "cpu".to_string(),
                    ExecutionMode::Gpu => "gpu".to_string(),
                    ExecutionMode::Hybrid => "hybrid".to_string(),
                },
                device_id: effective_device,
                gpu_layers,
                context_tokens: context,
                batch_tokens: batch,
                ubatch_tokens: ubatch,
                sequence_max,
                kv_unified,
                threads,
                threads_batch,
                load_mode,
                weight_repacking,
                kv_type_k: kv_type_k.label().to_string(),
                kv_type_v: kv_type_v.label().to_string(),
                flash_attn: flash_attn.label().to_string(),
                offload_kqv,
                op_offload,
            },
            fields,
            warnings,
            observation_only: true,
        };
        plan.validate()?;
        Ok(plan)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::machine_profile::{collect_machine_profile, MachineProfileConfig};
    use crate::model_requirements::RequirementBytes;

    fn requirements(max_context: Option<u64>) -> ModelRequirements {
        ModelRequirements {
            schema_version: crate::model_requirements::MODEL_REQUIREMENTS_SCHEMA_VERSION,
            model_fingerprint: Some("fnv:test".to_string()),
            model_name: Some("test".to_string()),
            architecture: Some("llama".to_string()),
            architecture_info: None,
            quantization: Some("q4".to_string()),
            tensor_count: 1,
            file_bytes: RequirementBytes::exact(100, "test"),
            tensor_payload_bytes: RequirementBytes::exact(100, "test"),
            fully_resident_weight_bytes: RequirementBytes::exact(100, "test"),
            kv_cache_bytes: RequirementBytes::estimated(10, "test"),
            state_breakdown: None,
            context_tokens: 256,
            batch_tokens: 1,
            model_max_context_tokens: max_context,
            resident_weights_plus_kv_bytes: RequirementBytes::estimated(110, "test"),
            mapped_weights_plus_kv_bytes: RequirementBytes::estimated(10, "test"),
            unknown_requirements: Vec::new(),
            assumptions: Vec::new(),
        }
    }

    #[test]
    fn profiles_resolve_distinct_effective_configurations() {
        let machine = collect_machine_profile(&MachineProfileConfig::default());
        let requirements = requirements(Some(4096));
        let maximum = RuntimePlan::resolve(
            &machine,
            &requirements,
            "/m",
            RuntimeProfileKind::MaximumPerformance,
            &CustomRuntimeRequest::default(),
        )
        .unwrap();
        let background = RuntimePlan::resolve(
            &machine,
            &requirements,
            "/m",
            RuntimeProfileKind::Background,
            &CustomRuntimeRequest::default(),
        )
        .unwrap();
        assert!(maximum.effective.threads >= background.effective.threads);
        assert_eq!(background.effective.load_mode, "mmap-no-prefetch");
        assert!(!background.effective.weight_repacking);
        assert_eq!(maximum.effective.context_tokens, 4096);
    }

    #[test]
    fn custom_values_are_clamped_and_marked_constrained() {
        let machine = collect_machine_profile(&MachineProfileConfig::default());
        let requirements = requirements(Some(512));
        let plan = RuntimePlan::resolve(
            &machine,
            &requirements,
            "/m",
            RuntimeProfileKind::Custom,
            &CustomRuntimeRequest {
                context_tokens: Some(4096),
                batch_tokens: Some(2048),
                threads: Some(9999),
                ..CustomRuntimeRequest::default()
            },
        )
        .unwrap();
        assert_eq!(plan.effective.context_tokens, 512);
        assert_eq!(plan.effective.batch_tokens, 512);
        assert!(plan.fields.iter().any(|field| {
            field.field == "context_tokens" && field.status == FieldStatus::Constrained
        }));
        assert!(plan.fields.iter().any(|field| {
            field.field == "gpu_layers"
                && field.status == FieldStatus::Applied
                && field.effective.as_deref() == Some("0")
        }));
    }

    #[test]
    fn gpu_request_fails_when_no_gpu_backend_is_registered() {
        let machine = collect_machine_profile(&MachineProfileConfig::default());
        if machine.backend_inventory.gpu_offload_available {
            return; // physical GPU environment; covered by hardware validation
        }
        let error = RuntimePlan::resolve(
            &machine,
            &requirements(Some(512)),
            "/m",
            RuntimeProfileKind::Custom,
            &CustomRuntimeRequest {
                device: Some("auto".to_string()),
                gpu_layers: Some(4),
                ..CustomRuntimeRequest::default()
            },
        )
        .unwrap_err();
        assert!(
            error.contains("GPU execution requested") && error.contains("no GPU backend"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn synthetic_gpu_plan_marks_layers_for_native_confirmation() {
        let mut machine = collect_machine_profile(&MachineProfileConfig::default());
        machine.backend_inventory.gpu_offload_available = true;
        machine
            .backend_inventory
            .registered
            .push(crate::machine_profile::RegisteredBackend {
                name: "CUDA".to_string(),
                device_count: 1,
            });
        machine.devices.push(crate::machine_profile::DeviceProfile {
            id: "forgecore/gpu/0/synthetic".to_string(),
            backend_id: "cuda".to_string(),
            kind: "gpu".to_string(),
            name: "Synthetic GPU".to_string(),
            description: "test fixture".to_string(),
            available: true,
            selectable: true,
            native_device_id: None,
            native_async_compute: false,
            native_events: false,
            native_host_buffer: false,
            native_buffer_from_host_ptr: false,
            native_mmap: false,
            memory_total_bytes: crate::machine_profile::Observed::known(
                8 * 1024 * 1024 * 1024,
                crate::machine_profile::Provenance::NativeBackend,
                crate::machine_profile::Freshness::Stable,
                1,
            ),
            memory_free_bytes: crate::machine_profile::Observed::known(
                6 * 1024 * 1024 * 1024,
                crate::machine_profile::Provenance::NativeBackend,
                crate::machine_profile::Freshness::Dynamic,
                1,
            ),
            backend_initialization: "supported".to_string(),
            model_execution: "unknown".to_string(),
            static_model_offload: "supported".to_string(),
            memory_reporting: "supported".to_string(),
            cpu_thread_configuration: "unsupported".to_string(),
            unavailable_reason: None,
        });
        let mut requirements = requirements(Some(4096));
        requirements.architecture_info = Some(crate::model_architecture::ModelArchitecture {
            kind: crate::model_architecture::ArchitectureKind::Dense,
            architecture: Some("llama".to_string()),
            layer_count: Some(4),
            nextn_predict_layers: None,
            head_count: Some(4),
            head_count_kv: Some(4),
            embedding_length: Some(64),
            context_max: Some(4096),
            expert_count: None,
            expert_used_count: None,
            routed_expert_fraction_bps: None,
            provenance: "test".to_string(),
            notes: Vec::new(),
            head_count_kv_per_layer: None,
            head_count_per_layer: None,
            key_length: None,
            value_length: None,
            sliding_window: None,
            non_kv_state: Vec::new(),
            limitations: Vec::new(),
        });
        let plan = RuntimePlan::resolve(
            &machine,
            &requirements,
            "/m",
            RuntimeProfileKind::Custom,
            &CustomRuntimeRequest {
                device: Some("forgecore/gpu/0/synthetic".to_string()),
                gpu_layers: Some(2),
                ..CustomRuntimeRequest::default()
            },
        )
        .unwrap();
        assert_eq!(plan.effective.execution_mode, ExecutionMode::Hybrid);
        assert_eq!(plan.effective.gpu_layers, 2);
        assert_eq!(plan.effective.device_id, "forgecore/gpu/0/synthetic");
        assert!(plan
            .fields
            .iter()
            .any(|field| { field.field == "gpu_layers" && field.status == FieldStatus::Applied }));
        assert!(plan.warnings.iter().any(|warning| {
            warning.contains("native effective placement must be confirmed after load")
        }));
    }

    #[test]
    fn context_overrides_are_applied_and_reported() {
        let machine = collect_machine_profile(&MachineProfileConfig::default());
        let plan = RuntimePlan::resolve_with_context(
            &machine,
            &requirements(Some(8192)),
            "/m",
            RuntimeProfileKind::Custom,
            &CustomRuntimeRequest {
                context_tokens: Some(4096),
                threads: Some(2),
                ..CustomRuntimeRequest::default()
            },
            &ContextConfig {
                kv_type_k: Some(crate::context_config::KvCacheType::Q8_0),
                kv_type_v: Some(crate::context_config::KvCacheType::Q8_0),
                flash_attn: Some(crate::context_config::FlashAttentionMode::Enabled),
                batch_tokens: Some(256),
                ubatch_tokens: Some(64),
                sequence_max: Some(2),
                ..ContextConfig::default()
            },
        )
        .unwrap();
        assert_eq!(plan.effective.batch_tokens, 256);
        assert_eq!(plan.effective.ubatch_tokens, 64);
        assert_eq!(plan.effective.sequence_max, 2);
        assert_eq!(plan.effective.kv_type_k, "q8_0");
        assert_eq!(plan.effective.kv_type_v, "q8_0");
        assert_eq!(plan.effective.flash_attn, "enabled");
        assert!(plan
            .fields
            .iter()
            .any(|field| { field.field == "kv_type_k" && field.status == FieldStatus::Forwarded }));
    }

    #[test]
    fn invalid_context_override_is_rejected_before_execution() {
        let machine = collect_machine_profile(&MachineProfileConfig::default());
        let error = RuntimePlan::resolve_with_context(
            &machine,
            &requirements(Some(4096)),
            "/m",
            RuntimeProfileKind::Custom,
            &CustomRuntimeRequest::default(),
            &ContextConfig {
                batch_tokens: Some(32),
                ubatch_tokens: Some(64),
                ..ContextConfig::default()
            },
        )
        .unwrap_err();
        assert!(error.contains("micro-batch"));
    }

    #[test]
    fn mla_architecture_rejects_mismatched_kv_types() {
        let machine = collect_machine_profile(&MachineProfileConfig::default());
        let mut requirements = requirements(Some(4096));
        requirements.architecture = Some("deepseek2".to_string());
        let error = RuntimePlan::resolve_with_context(
            &machine,
            &requirements,
            "/m",
            RuntimeProfileKind::Custom,
            &CustomRuntimeRequest::default(),
            &ContextConfig {
                kv_type_k: Some(crate::context_config::KvCacheType::Q8_0),
                kv_type_v: Some(crate::context_config::KvCacheType::F16),
                ..ContextConfig::default()
            },
        )
        .unwrap_err();
        assert!(error.contains("MLA"));
    }

    #[test]
    fn plan_serializes_and_validates() {
        let machine = collect_machine_profile(&MachineProfileConfig::default());
        let plan = RuntimePlan::resolve(
            &machine,
            &requirements(None),
            "/m",
            RuntimeProfileKind::Balanced,
            &CustomRuntimeRequest::default(),
        )
        .unwrap();
        let json = serde_json::to_string(&plan).unwrap();
        let decoded: RuntimePlan = serde_json::from_str(&json).unwrap();
        assert_eq!(plan, decoded);
        decoded.validate().unwrap();
    }
}
