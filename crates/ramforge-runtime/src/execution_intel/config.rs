//! Versioned executable configuration and field capability classification.

use serde::{Deserialize, Serialize};

use crate::profiling::{HardwareProfile, ModelProfile};
use crate::runtime_plan::RuntimePlan;

pub const EXECUTION_CONFIG_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FieldCapability {
    SupportedObservable,
    SupportedUnobservable,
    LoadTimeOnly,
    ContextTimeOnly,
    Advisory,
    Unsupported,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConfigFieldPhase {
    ModelLoad,
    ContextCreation,
    Generation,
    Planning,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FieldStatus {
    Requested,
    Accepted,
    Applied,
    Verified,
    Defaulted,
    Rejected,
    Unknown,
    Unsupported,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConfigField {
    pub name: String,
    pub requested: Option<String>,
    pub effective: Option<String>,
    pub capability: FieldCapability,
    pub phase: ConfigFieldPhase,
    pub verifiable: bool,
    pub status: FieldStatus,
    pub source: String,
    pub note: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecutableConfiguration {
    pub schema_version: u32,
    pub config_id: String,
    pub model_fingerprint: Option<String>,
    pub hardware_fingerprint: String,
    pub runtime_schema: u32,
    pub backend: String,
    pub device_id: String,
    pub threads: u32,
    pub threads_batch: u32,
    pub gpu_layers: u32,
    pub context_tokens: u32,
    pub batch_tokens: u32,
    pub ubatch_tokens: u32,
    pub sequence_max: u32,
    #[serde(default)]
    pub kv_unified: bool,
    pub kv_type_k: String,
    pub kv_type_v: String,
    pub load_mode: String,
    pub no_repack: bool,
    pub offload_kqv: bool,
    pub op_offload: bool,
    pub flash_attn: String,
    pub max_tokens: u32,
    pub fields: Vec<ConfigField>,
}

impl ExecutableConfiguration {
    #[allow(clippy::too_many_arguments)]
    pub fn from_runtime_plan(
        plan: &RuntimePlan,
        model: &ModelProfile,
        hardware: &HardwareProfile,
        max_tokens: u32,
    ) -> Self {
        let effective = &plan.effective;
        let mut fields = Vec::new();
        let mut push = |name: &str,
                        value: String,
                        capability: FieldCapability,
                        phase: ConfigFieldPhase,
                        verifiable: bool,
                        note: &str| {
            fields.push(ConfigField {
                name: name.to_string(),
                requested: Some(value),
                effective: None,
                capability,
                phase,
                verifiable,
                status: FieldStatus::Requested,
                source: "compiled runtime plan".to_string(),
                note: note.to_string(),
            });
        };
        push(
            "backend",
            effective.backend.clone(),
            FieldCapability::SupportedObservable,
            ConfigFieldPhase::ModelLoad,
            true,
            "reported by runtime status after load",
        );
        push(
            "device_id",
            effective.device_id.clone(),
            FieldCapability::SupportedObservable,
            ConfigFieldPhase::ModelLoad,
            true,
            "native placement readback",
        );
        push(
            "threads_batch",
            effective.threads_batch.to_string(),
            FieldCapability::SupportedObservable,
            ConfigFieldPhase::ContextCreation,
            true,
            "effective batch thread readback",
        );
        push(
            "threads",
            effective.threads.to_string(),
            FieldCapability::SupportedObservable,
            ConfigFieldPhase::ContextCreation,
            true,
            "context effective thread getter",
        );
        push(
            "gpu_layers",
            effective.gpu_layers.to_string(),
            FieldCapability::SupportedObservable,
            ConfigFieldPhase::ModelLoad,
            true,
            "effective GPU layer readback",
        );
        push(
            "context_tokens",
            effective.context_tokens.to_string(),
            FieldCapability::SupportedObservable,
            ConfigFieldPhase::ContextCreation,
            true,
            "context length readback",
        );
        push(
            "batch_tokens",
            effective.batch_tokens.to_string(),
            FieldCapability::SupportedObservable,
            ConfigFieldPhase::ContextCreation,
            true,
            "effective batch readback",
        );
        push(
            "ubatch_tokens",
            effective.ubatch_tokens.to_string(),
            FieldCapability::SupportedObservable,
            ConfigFieldPhase::ContextCreation,
            true,
            "effective microbatch readback",
        );
        push(
            "sequence_max",
            effective.sequence_max.to_string(),
            FieldCapability::SupportedObservable,
            ConfigFieldPhase::ContextCreation,
            true,
            "effective sequence readback",
        );
        push(
            "kv_type_k",
            effective.kv_type_k.clone(),
            FieldCapability::SupportedUnobservable,
            ConfigFieldPhase::ContextCreation,
            false,
            "no native KV dtype getter at the pinned revision",
        );
        push(
            "kv_type_v",
            effective.kv_type_v.clone(),
            FieldCapability::SupportedUnobservable,
            ConfigFieldPhase::ContextCreation,
            false,
            "no native KV dtype getter at the pinned revision",
        );
        push(
            "load_mode",
            effective.load_mode.clone(),
            FieldCapability::SupportedUnobservable,
            ConfigFieldPhase::ModelLoad,
            false,
            "requested load mode is not reported back by the runtime",
        );
        push(
            "no_repack",
            (!effective.weight_repacking).to_string(),
            FieldCapability::SupportedUnobservable,
            ConfigFieldPhase::ModelLoad,
            false,
            "repack behavior has no native readback",
        );
        push(
            "offload_kqv",
            effective.offload_kqv.to_string(),
            FieldCapability::SupportedUnobservable,
            ConfigFieldPhase::ContextCreation,
            false,
            "forwarded to native context; no getter",
        );
        push(
            "op_offload",
            effective.op_offload.to_string(),
            FieldCapability::SupportedUnobservable,
            ConfigFieldPhase::ContextCreation,
            false,
            "forwarded to native context; no getter",
        );
        push(
            "flash_attn",
            effective.flash_attn.clone(),
            FieldCapability::SupportedUnobservable,
            ConfigFieldPhase::ContextCreation,
            false,
            "forwarded flash-attention mode; no native getter",
        );
        push(
            "max_tokens",
            max_tokens.to_string(),
            FieldCapability::SupportedObservable,
            ConfigFieldPhase::Generation,
            true,
            "bounded by generation loop",
        );
        let mut config = Self {
            schema_version: EXECUTION_CONFIG_SCHEMA_VERSION,
            config_id: String::new(),
            model_fingerprint: model.fingerprint.clone(),
            hardware_fingerprint: hardware.fingerprint.clone(),
            runtime_schema: plan.schema_version,
            backend: effective.backend.clone(),
            device_id: effective.device_id.clone(),
            threads: effective.threads,
            threads_batch: effective.threads_batch,
            gpu_layers: effective.gpu_layers,
            context_tokens: effective.context_tokens,
            batch_tokens: effective.batch_tokens,
            ubatch_tokens: effective.ubatch_tokens,
            sequence_max: effective.sequence_max,
            kv_unified: effective.kv_unified,
            kv_type_k: effective.kv_type_k.clone(),
            kv_type_v: effective.kv_type_v.clone(),
            load_mode: effective.load_mode.clone(),
            no_repack: !effective.weight_repacking,
            offload_kqv: effective.offload_kqv,
            op_offload: effective.op_offload,
            flash_attn: effective.flash_attn.clone(),
            max_tokens,
            fields,
        };
        config.config_id = config.identity_key();
        config
    }

    pub fn identity_key(&self) -> String {
        let mut text = format!(
            "{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}",
            self.model_fingerprint.as_deref().unwrap_or(""),
            self.hardware_fingerprint,
            self.runtime_schema,
            self.backend,
            self.device_id,
            self.threads,
            self.threads_batch,
            self.gpu_layers,
            self.context_tokens,
            self.batch_tokens,
            self.ubatch_tokens,
            self.sequence_max,
            self.kv_type_k,
            self.kv_type_v,
            self.load_mode,
            self.no_repack,
            self.offload_kqv,
            self.op_offload,
            self.flash_attn,
            self.max_tokens,
            self.schema_version,
        );
        text.push('\u{1f}');
        format!("exec-{}", fnv_hex(text.as_bytes()))
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != EXECUTION_CONFIG_SCHEMA_VERSION {
            return Err(format!(
                "unsupported execution config schema {}",
                self.schema_version
            ));
        }
        if self.model_fingerprint.is_none() {
            return Err("execution config has no model fingerprint".to_string());
        }
        if self.hardware_fingerprint.is_empty() {
            return Err("execution config has no hardware fingerprint".to_string());
        }
        if self.threads == 0
            || self.context_tokens == 0
            || self.batch_tokens == 0
            || self.ubatch_tokens == 0
            || self.sequence_max == 0
        {
            return Err("execution config has zero-valued limits".to_string());
        }
        if self.batch_tokens > self.context_tokens || self.ubatch_tokens > self.batch_tokens {
            return Err("execution config batch/context ordering is invalid".to_string());
        }
        if self.max_tokens == 0 || self.max_tokens > 4096 {
            return Err("execution config output budget is invalid".to_string());
        }
        Ok(())
    }

    pub fn field(&self, name: &str) -> Option<&ConfigField> {
        self.fields.iter().find(|field| field.name == name)
    }

    pub fn requested(&self, name: &str) -> Option<&str> {
        self.field(name)
            .and_then(|field| field.requested.as_deref())
    }

    /// Fill the effective value from runtime readback. Only fields with a real
    /// readback should call this; unobservable fields stay unknown.
    pub fn set_effective(&mut self, name: &str, value: Option<String>, status: FieldStatus) {
        if let Some(field) = self.fields.iter_mut().find(|field| field.name == name) {
            field.effective = value;
            field.status = status;
        }
    }
}

fn fnv_hex(bytes: &[u8]) -> String {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime_plan::{EffectiveRuntimeConfig, ExecutionMode, RuntimeProfileKind};

    fn plan() -> RuntimePlan {
        RuntimePlan {
            schema_version: 3,
            profile: RuntimeProfileKind::MaximumPerformance,
            model_path: "/tmp/m.gguf".to_string(),
            model_fingerprint: Some("m".to_string()),
            architecture: None,
            requested_device: Some("cpu".to_string()),
            requested_gpu_layers: Some(0),
            effective: EffectiveRuntimeConfig {
                execution_mode: ExecutionMode::Cpu,
                backend: "cpu".to_string(),
                device_id: "cpu".to_string(),
                gpu_layers: 0,
                context_tokens: 256,
                batch_tokens: 64,
                ubatch_tokens: 64,
                sequence_max: 1,
                kv_unified: false,
                threads: 4,
                threads_batch: 4,
                load_mode: "mmap".to_string(),
                weight_repacking: true,
                kv_type_k: "f16".to_string(),
                kv_type_v: "f16".to_string(),
                flash_attn: "auto".to_string(),
                offload_kqv: true,
                op_offload: true,
            },
            fields: Vec::new(),
            warnings: Vec::new(),
            observation_only: true,
        }
    }

    fn model() -> ModelProfile {
        use crate::model_architecture::ArchitectureKind;
        ModelProfile {
            schema_version: 4,
            fingerprint: Some("m".to_string()),
            path: None,
            architecture: Some("qwen2".to_string()),
            kind: ArchitectureKind::Dense,
            parameters: Some(1),
            file_bytes: 1,
            tensor_payload_bytes: Some(1),
            tensor_count: 1,
            layer_count: Some(10),
            embedding_length: Some(64),
            head_count: Some(4),
            head_count_kv: Some(2),
            head_count_kv_per_layer: None,
            head_count_per_layer: None,
            key_length: None,
            value_length: None,
            sliding_window: None,
            non_kv_state: Vec::new(),
            context_max: Some(4096),
            vocab_size: Some(100),
            tokenizer_model: Some("gpt2".to_string()),
            expert_count: None,
            expert_used_count: None,
            quantization: Some("Q4_0".to_string()),
            quantization_mix: Vec::new(),
            legacy_execution_supported: true,
            forgecore_execution_supported: true,
            unsupported_tensor_formats: Vec::new(),
            routed_expert_bytes: None,
            estimated_active_weight_bytes: None,
            notes: Vec::new(),
        }
    }

    fn hardware() -> HardwareProfile {
        crate::onboarding::hardware::validate_hardware(
            &crate::profiling::HardwareProfile {
                schema_version: 4,
                fingerprint: "hw".to_string(),
                cpu_model: Some("cpu".to_string()),
                physical_cores: Some(4),
                logical_cpus: Some(8),
                total_ram_bytes: Some(1024),
                available_ram_bytes: Some(512),
                os: "linux".to_string(),
                kernel: None,
                gpus: Vec::new(),
                backends: vec!["cpu".to_string()],
                storage_kind: None,
                storage_read_bytes_per_second: None,
                cgroup_limit_bytes: None,
                execution_environment: crate::adaptive::environment::ExecutionEnvironment {
                    schema_version: 1,
                    os: "linux".to_string(),
                    kernel: None,
                    ramforge_version: "test".to_string(),
                    native_contract_version: 1,
                    native_revision: None,
                    backend_build: "cpu".to_string(),
                    gpu_driver_version: None,
                    cpu_feature_fingerprint: None,
                    fingerprint: "env".to_string(),
                },
                notes: Vec::new(),
            },
            Some(1),
            Some(2),
        )
        .profile
    }

    #[test]
    fn config_identity_changes_with_execution_fields() {
        let model = model();
        let hardware = hardware();
        let first = ExecutableConfiguration::from_runtime_plan(&plan(), &model, &hardware, 16);
        let mut second = plan();
        second.effective.context_tokens = 512;
        let second = ExecutableConfiguration::from_runtime_plan(&second, &model, &hardware, 16);
        assert_ne!(first.config_id, second.config_id);
    }

    #[test]
    fn config_validates() {
        let config = ExecutableConfiguration::from_runtime_plan(&plan(), &model(), &hardware(), 16);
        assert!(config.validate().is_ok());
        assert_eq!(
            config.field("kv_type_k").unwrap().status,
            FieldStatus::Requested
        );
    }
}
