//! Preflight constraints for executable configurations.

use serde::{Deserialize, Serialize};

use crate::memory_intel::{MemoryEstimate, MemoryPressure, MemoryPressureState};
use crate::profiling::{HardwareProfile, ModelProfile};
use crate::validation::QualityEvidenceStatus;

use super::config::ExecutableConfiguration;

pub const PREFLIGHT_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckStatus {
    Passed,
    Failed,
    Warning,
    Unknown,
    Unsupported,
}

impl CheckStatus {
    pub fn label(self) -> &'static str {
        match self {
            Self::Passed => "passed",
            Self::Failed => "failed",
            Self::Warning => "warning",
            Self::Unknown => "unknown",
            Self::Unsupported => "unsupported",
        }
    }

    fn severity(self) -> u8 {
        match self {
            Self::Passed => 0,
            Self::Warning => 1,
            Self::Unknown => 2,
            Self::Failed => 3,
            Self::Unsupported => 4,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreflightCheck {
    pub name: String,
    pub status: CheckStatus,
    pub detail: String,
    pub consequence: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreflightPolicy {
    pub strict: bool,
    pub allow_unknown: bool,
    pub require_quality: bool,
    pub min_headroom_bytes: u64,
}

impl Default for PreflightPolicy {
    fn default() -> Self {
        Self {
            strict: true,
            allow_unknown: false,
            require_quality: false,
            min_headroom_bytes: 256 * 1024 * 1024,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreflightResult {
    pub schema_version: u32,
    pub overall: CheckStatus,
    pub checks: Vec<PreflightCheck>,
    pub strict_ok: bool,
    pub permissive_ok: bool,
    pub warnings: Vec<String>,
    pub required_actions: Vec<String>,
}

#[allow(clippy::too_many_arguments)]
pub fn preflight(
    config: &ExecutableConfiguration,
    estimate: &MemoryEstimate,
    hardware: &HardwareProfile,
    model: &ModelProfile,
    pressure: Option<&MemoryPressure>,
    quality: QualityEvidenceStatus,
    policy: &PreflightPolicy,
) -> PreflightResult {
    let mut checks = Vec::new();
    let mut push = |name: &str, status: CheckStatus, detail: String, consequence: &str| {
        checks.push(PreflightCheck {
            name: name.to_string(),
            status,
            detail,
            consequence: consequence.to_string(),
        });
    };

    if model.fingerprint.is_some() {
        push(
            "model-identity",
            CheckStatus::Passed,
            "model fingerprint is present".to_string(),
            "exact evidence can be associated",
        );
    } else {
        push(
            "model-identity",
            CheckStatus::Failed,
            "model fingerprint is unavailable".to_string(),
            "exact measurement and evidence promotion are unsafe",
        );
    }

    if model.forgecore_execution_supported {
        push(
            "architecture-support",
            CheckStatus::Passed,
            "forgeCORE registry reports the architecture as supported".to_string(),
            "model load may proceed",
        );
    } else {
        push(
            "architecture-support",
            CheckStatus::Unsupported,
            "architecture is not supported by the current forgeCORE registry".to_string(),
            "execution must be refused",
        );
    }

    if config.batch_tokens > config.context_tokens {
        push(
            "batch-context",
            CheckStatus::Failed,
            "batch exceeds context".to_string(),
            "native context creation would fail or clamp",
        );
    } else if config.ubatch_tokens > config.batch_tokens {
        push(
            "ubatch-batch",
            CheckStatus::Failed,
            "micro-batch exceeds batch".to_string(),
            "configuration is invalid",
        );
    } else {
        push(
            "batch-context",
            CheckStatus::Passed,
            "context/batch/ubatch ordering is valid".to_string(),
            "no action",
        );
    }

    if let Some(max_context) = model.context_max {
        if u64::from(config.context_tokens) > max_context {
            push(
                "training-context",
                CheckStatus::Failed,
                format!(
                    "requested context {} exceeds model maximum {}",
                    config.context_tokens, max_context
                ),
                "reduce context or choose a different model",
            );
        } else {
            push(
                "training-context",
                CheckStatus::Passed,
                "context is within model metadata maximum".to_string(),
                "no action",
            );
        }
    } else {
        push(
            "training-context",
            CheckStatus::Unknown,
            "model maximum context is unknown".to_string(),
            "context validation is incomplete",
        );
    }

    if config.gpu_layers > 0 {
        match hardware.best_executable_gpu() {
            Some(gpu) => {
                let free = gpu.free_bytes;
                let required = estimate
                    .vram_required_bytes
                    .saturating_add(policy.min_headroom_bytes);
                match free {
                    Some(free) if free >= required => push(
                        "vram",
                        CheckStatus::Passed,
                        format!("free VRAM {free} >= required {required}"),
                        "GPU placement is feasible by point-in-time memory",
                    ),
                    Some(free) => push(
                        "vram",
                        CheckStatus::Failed,
                        format!("free VRAM {free} < required {required}"),
                        "reduce GPU layers, context, or KV memory",
                    ),
                    None => push(
                        "vram",
                        CheckStatus::Unknown,
                        "free VRAM is not observable".to_string(),
                        "strict policy must refuse",
                    ),
                }
            }
            None => push(
                "vram",
                CheckStatus::Unsupported,
                "GPU layers requested but no executable GPU is registered".to_string(),
                "use CPU or a supported backend",
            ),
        }
    } else {
        push(
            "vram",
            CheckStatus::Passed,
            "CPU placement does not require VRAM".to_string(),
            "no action",
        );
    }

    let host_available = hardware.available_ram_bytes.or(hardware.total_ram_bytes);
    let host_required = estimate
        .host_required_bytes
        .saturating_add(policy.min_headroom_bytes);
    match host_available {
        Some(available) if available >= host_required => push(
            "host-ram",
            CheckStatus::Passed,
            format!("available RAM {available} >= required {host_required}"),
            "host placement is feasible by point-in-time memory",
        ),
        Some(available) => push(
            "host-ram",
            CheckStatus::Failed,
            format!("available RAM {available} < required {host_required}"),
            "reduce context/weights or choose a smaller model",
        ),
        None => push(
            "host-ram",
            CheckStatus::Unknown,
            "available host RAM is not observable".to_string(),
            "strict policy must refuse",
        ),
    }

    if config.threads == 0 {
        push(
            "threads",
            CheckStatus::Failed,
            "thread count is zero".to_string(),
            "configuration is invalid",
        );
    } else {
        push(
            "threads",
            CheckStatus::Passed,
            format!("{} threads requested", config.threads),
            "no action",
        );
    }

    if let Some(pressure) = pressure {
        let status = match pressure.state {
            MemoryPressureState::Normal => CheckStatus::Passed,
            MemoryPressureState::Elevated => CheckStatus::Warning,
            MemoryPressureState::High | MemoryPressureState::Critical => CheckStatus::Failed,
            MemoryPressureState::Unknown => CheckStatus::Unknown,
        };
        push(
            "memory-pressure",
            status,
            format!("pressure state is {}", pressure.state.label()),
            "high or critical pressure may cause allocation failure",
        );
    } else {
        push(
            "memory-pressure",
            CheckStatus::Unknown,
            "pressure was not sampled".to_string(),
            "strict policy treats this as unknown",
        );
    }

    if policy.require_quality {
        match quality {
            QualityEvidenceStatus::Passed => push(
                "quality",
                CheckStatus::Passed,
                "quality evidence exists and passed".to_string(),
                "quality requirement is satisfied",
            ),
            QualityEvidenceStatus::NotRequested | QualityEvidenceStatus::NotEvaluated => push(
                "quality",
                CheckStatus::Unknown,
                "quality was not evaluated".to_string(),
                "strict quality policy must refuse until validated",
            ),
            QualityEvidenceStatus::Inconclusive => push(
                "quality",
                CheckStatus::Unknown,
                "quality evidence is inconclusive".to_string(),
                "strict quality policy must refuse",
            ),
            QualityEvidenceStatus::Failed
            | QualityEvidenceStatus::PromptIncompatible
            | QualityEvidenceStatus::Unsupported => push(
                "quality",
                CheckStatus::Failed,
                format!("quality status is {}", quality.label()),
                "cannot promote or apply as quality-validated",
            ),
        }
    } else {
        push(
            "quality",
            CheckStatus::Passed,
            "quality is not required by this policy".to_string(),
            "quality remains unknown",
        );
    }

    let overall = checks
        .iter()
        .map(|check| check.status)
        .max_by_key(|status| status.severity())
        .unwrap_or(CheckStatus::Unknown);
    let strict_ok = !checks.iter().any(|check| {
        matches!(
            check.status,
            CheckStatus::Failed | CheckStatus::Unknown | CheckStatus::Unsupported
        )
    });
    let permissive_ok = !checks
        .iter()
        .any(|check| matches!(check.status, CheckStatus::Failed | CheckStatus::Unsupported));
    let warnings = checks
        .iter()
        .filter(|check| check.status == CheckStatus::Warning)
        .map(|check| check.detail.clone())
        .collect();
    let required_actions = checks
        .iter()
        .filter(|check| {
            matches!(
                check.status,
                CheckStatus::Failed | CheckStatus::Unknown | CheckStatus::Unsupported
            )
        })
        .map(|check| check.consequence.clone())
        .collect();
    let strict_ok = strict_ok || (policy.allow_unknown && permissive_ok);
    let strict_ok = strict_ok
        && (!policy.strict
            || !checks
                .iter()
                .any(|check| check.status == CheckStatus::Warning));
    PreflightResult {
        schema_version: PREFLIGHT_SCHEMA_VERSION,
        overall,
        checks,
        strict_ok,
        permissive_ok,
        warnings,
        required_actions,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution_intel::config::ExecutableConfiguration;
    use crate::memory_intel::MemoryEstimate;
    use crate::profiling::HardwareProfile;

    fn estimate(host: u64, vram: u64) -> MemoryEstimate {
        MemoryEstimate {
            schema_version: 1,
            model_fingerprint: Some("m".to_string()),
            context_tokens: 256,
            batch_tokens: 64,
            sequences: 1,
            kv_type_k: "f16".to_string(),
            kv_type_v: "f16".to_string(),
            gpu_layers: 0,
            total_layers: 10,
            weights_bytes: 1,
            kv_cache_bytes: 1,
            compute_bytes: 1,
            runtime_overhead_bytes: 1,
            repack_overhead_bytes: 0,
            staging_bytes: 0,
            host_required_bytes: host,
            vram_required_bytes: vram,
            per_layer_weight_bytes: 1,
            confidence_bps: 7_000,
            assumptions: Vec::new(),
            unknowns: Vec::new(),
        }
    }

    fn config(gpu_layers: u32) -> ExecutableConfiguration {
        ExecutableConfiguration {
            schema_version: 1,
            config_id: "c".to_string(),
            model_fingerprint: Some("m".to_string()),
            hardware_fingerprint: "hw".to_string(),
            runtime_schema: 3,
            backend: "cpu".to_string(),
            device_id: "cpu".to_string(),
            threads: 4,
            threads_batch: 4,
            gpu_layers,
            context_tokens: 256,
            batch_tokens: 64,
            ubatch_tokens: 64,
            sequence_max: 1,
            kv_unified: false,
            kv_type_k: "f16".to_string(),
            kv_type_v: "f16".to_string(),
            load_mode: "mmap".to_string(),
            no_repack: false,
            offload_kqv: true,
            op_offload: true,
            flash_attn: "auto".to_string(),
            max_tokens: 16,
            fields: Vec::new(),
        }
    }

    fn model() -> crate::profiling::ModelProfile {
        let mut model = crate::profiling::ModelProfile {
            schema_version: 4,
            fingerprint: Some("m".to_string()),
            path: None,
            architecture: Some("qwen2".to_string()),
            kind: crate::model_architecture::ArchitectureKind::Dense,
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
        };
        model
    }

    fn hardware(host_available: u64, gpu_free: Option<u64>) -> HardwareProfile {
        use crate::profiling::GpuProfile;
        HardwareProfile {
            schema_version: 4,
            fingerprint: "hw".to_string(),
            cpu_model: Some("cpu".to_string()),
            physical_cores: Some(4),
            logical_cpus: Some(8),
            total_ram_bytes: Some(host_available + 1),
            available_ram_bytes: Some(host_available),
            os: "linux".to_string(),
            kernel: None,
            gpus: gpu_free
                .map(|free| {
                    vec![GpuProfile {
                        id: "gpu".to_string(),
                        backend: "cuda".to_string(),
                        name: "gpu".to_string(),
                        total_bytes: Some(1_000_000),
                        free_bytes: Some(free),
                        selectable: true,
                    }]
                })
                .unwrap_or_default(),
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
        }
    }

    #[test]
    fn passing_cpu_preflight() {
        let result = preflight(
            &config(0),
            &estimate(100, 0),
            &hardware(1_000_000_000, None),
            &model(),
            None,
            QualityEvidenceStatus::NotRequested,
            &PreflightPolicy::default(),
        );
        assert!(result.permissive_ok);
        assert!(!result.strict_ok); // pressure unknown
    }

    #[test]
    fn vram_constraint_fails() {
        let result = preflight(
            &config(20),
            &estimate(100, 1_000),
            &hardware(1_000, Some(500)),
            &model(),
            None,
            QualityEvidenceStatus::NotRequested,
            &PreflightPolicy {
                allow_unknown: true,
                ..PreflightPolicy::default()
            },
        );
        assert!(!result.permissive_ok);
    }
}
