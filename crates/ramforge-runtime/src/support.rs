//! Explicit model and quantization capability registry.
//!
//! GGUF parsing/inspection is architecture-neutral. Execution support is
//! deliberately narrower and must never be inferred from a similar name.
//!
//! Two execution backends are tracked separately:
//!
//! * the **legacy** RAMforge executor implements a small, RAMforge-owned
//!   transformer subset (`llama`, `qwen2`) with managed out-of-core residency;
//! * the **forgeCORE/libllama** backend delegates execution to upstream
//!   llama.cpp and therefore covers the architectures that the pinned native
//!   revision genuinely implements.
//!
//! A `forgecore_run = yes` claim requires real-model execution evidence. It is
//! not inferred from an architecture identifier merely being present in
//! upstream dispatch tables.

use ramforge_core::{model::GgufModel, types::GgmlType};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunSupport {
    Supported,
    #[default]
    NotYet,
}

impl RunSupport {
    pub fn label(self) -> &'static str {
        match self {
            Self::Supported => "yes",
            Self::NotYet => "not-yet",
        }
    }

    pub fn is_supported(self) -> bool {
        self == Self::Supported
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArchitectureCapability {
    pub name: &'static str,
    pub aliases: &'static [&'static str],
    pub inspect: bool,
    pub plan: bool,
    pub tokenizer: &'static str,
    /// Architecture-specific metadata validation/traceability is established.
    pub metadata_validation: RunSupport,
    /// Model load eligibility for the forgeCORE/libllama backend, established
    /// independently of inference execution.
    pub forgecore_model_load: RunSupport,
    /// Context construction eligibility for the forgeCORE/libllama backend,
    /// established independently of inference execution.
    pub forgecore_context: RunSupport,
    /// Authoritative tokenizer availability for the provider-native backend.
    pub forgecore_tokenizer: RunSupport,
    /// RAMforge's own managed-memory executor (inference execution).
    pub legacy_run: RunSupport,
    /// forgeCORE/libllama inference execution, only after real-model
    /// decoding/generation validation. Model load/context success does not
    /// imply inference execution support.
    pub forgecore_run: RunSupport,
    /// Bounded CPU inference execution under an attached `BoundedCpuPolicy`
    /// (CPU-only, mmap-no-prefetch, no repacking, single sequence, greedy
    /// requests, measured host-memory admission). This is independent from
    /// general/GPU forgeCORE execution support.
    pub forgecore_bounded_cpu_run: RunSupport,
    /// GPU/MoE execution (including partial layer offload and callback-scoped
    /// expert residency) under an attached `GpuExecutionPolicy`.
    pub forgecore_gpu_run: RunSupport,
    pub notes: &'static str,
}

pub const ARCHITECTURES: &[ArchitectureCapability] = &[
    ArchitectureCapability {
        name: "llama",
        aliases: &[],
        inspect: true,
        plan: true,
        tokenizer: "sentencepiece/bpe",
        metadata_validation: RunSupport::Supported,
        forgecore_model_load: RunSupport::Supported,
        forgecore_context: RunSupport::Supported,
        forgecore_tokenizer: RunSupport::Supported,
        legacy_run: RunSupport::Supported,
        forgecore_run: RunSupport::Supported,
        forgecore_bounded_cpu_run: RunSupport::Supported,
        forgecore_gpu_run: RunSupport::Supported,
        notes: "dense llama-compatible transformer; validated on both backends",
    },
    ArchitectureCapability {
        name: "qwen2",
        aliases: &["qwen2.5"],
        inspect: true,
        plan: true,
        tokenizer: "bpe",
        metadata_validation: RunSupport::Supported,
        forgecore_model_load: RunSupport::Supported,
        forgecore_context: RunSupport::Supported,
        forgecore_tokenizer: RunSupport::Supported,
        legacy_run: RunSupport::Supported,
        forgecore_run: RunSupport::Supported,
        forgecore_bounded_cpu_run: RunSupport::Supported,
        forgecore_gpu_run: RunSupport::Supported,
        notes: "dense qwen2 transformer (including qwen2.5), including validated Q/K/V biases",
    },
    ArchitectureCapability {
        name: "gptneox",
        aliases: &["gpt_neox"],
        inspect: true,
        plan: true,
        tokenizer: "bpe",
        metadata_validation: RunSupport::Supported,
        forgecore_model_load: RunSupport::Supported,
        forgecore_context: RunSupport::Supported,
        forgecore_tokenizer: RunSupport::Supported,
        legacy_run: RunSupport::NotYet,
        forgecore_run: RunSupport::Supported,
        forgecore_bounded_cpu_run: RunSupport::Supported,
        forgecore_gpu_run: RunSupport::Supported,
        notes: "GPT-NeoX/Pythia parallel-residual transformer; executed through forgeCORE/libllama (use --backend forgecore)",
    },
    ArchitectureCapability {
        name: "deepseek2",
        aliases: &["deepseek_v2", "deepseek-v2"],
        inspect: true,
        plan: true,
        tokenizer: "bpe",
        metadata_validation: RunSupport::Supported,
        forgecore_model_load: RunSupport::Supported,
        forgecore_context: RunSupport::Supported,
        forgecore_tokenizer: RunSupport::Supported,
        legacy_run: RunSupport::NotYet,
        forgecore_run: RunSupport::Supported,
        forgecore_bounded_cpu_run: RunSupport::Supported,
        forgecore_gpu_run: RunSupport::Supported,
        notes: "DeepSeek-V2/Coder-V2 MoE transformer; executed through forgeCORE/libllama (use --backend forgecore); validated on the 15.7B/64-expert Q4_K_M model",
    },
    ArchitectureCapability {
        name: "nemochonk",
        aliases: &[],
        inspect: true,
        plan: true,
        tokenizer: "provider-native tekken-num3",
        metadata_validation: RunSupport::Supported,
        forgecore_model_load: RunSupport::Supported,
        forgecore_context: RunSupport::Supported,
        forgecore_tokenizer: RunSupport::Supported,
        legacy_run: RunSupport::NotYet,
        forgecore_run: RunSupport::NotYet,
        forgecore_bounded_cpu_run: RunSupport::Supported,
        forgecore_gpu_run: RunSupport::Supported,
        notes: "NemoChonk hybrid attention/SSM/indexer MoE architecture; metadata validation, model load, context construction, provider-native tekken-num3 tokenizer, bounded CPU inference and partial GPU MoE execution with callback-scoped expert residency and provider async H2D transfers are validated on the target; general/unbounded execution remains fail-closed",
    },
    ArchitectureCapability {
        name: "mistral",
        aliases: &[],
        inspect: true,
        plan: true,
        tokenizer: "sentencepiece",
        metadata_validation: RunSupport::NotYet,
        forgecore_model_load: RunSupport::NotYet,
        forgecore_context: RunSupport::NotYet,
        forgecore_tokenizer: RunSupport::NotYet,
        legacy_run: RunSupport::NotYet,
        forgecore_run: RunSupport::NotYet,
        forgecore_bounded_cpu_run: RunSupport::NotYet,
        forgecore_gpu_run: RunSupport::NotYet,
        notes: "Mistral GGUFs normally declare general.architecture=llama; a literal 'mistral' tag has no validated execution path",
    },
    ArchitectureCapability {
        name: "qwen3",
        aliases: &[],
        inspect: true,
        plan: true,
        tokenizer: "inspect-only",
        metadata_validation: RunSupport::NotYet,
        forgecore_model_load: RunSupport::NotYet,
        forgecore_context: RunSupport::NotYet,
        forgecore_tokenizer: RunSupport::NotYet,
        legacy_run: RunSupport::NotYet,
        forgecore_run: RunSupport::NotYet,
        forgecore_bounded_cpu_run: RunSupport::NotYet,
        forgecore_gpu_run: RunSupport::NotYet,
        notes: "inspect/plan only; forgeCORE/libllama execution has not been validated",
    },
    ArchitectureCapability {
        name: "qwen35",
        aliases: &["qwen3.5", "qwen3_5"],
        inspect: true,
        plan: true,
        tokenizer: "inspect-only",
        metadata_validation: RunSupport::NotYet,
        forgecore_model_load: RunSupport::NotYet,
        forgecore_context: RunSupport::NotYet,
        forgecore_tokenizer: RunSupport::NotYet,
        legacy_run: RunSupport::NotYet,
        forgecore_run: RunSupport::NotYet,
        forgecore_bounded_cpu_run: RunSupport::NotYet,
        forgecore_gpu_run: RunSupport::NotYet,
        notes: "hybrid attention/SSM architecture; intentionally not aliased to qwen2",
    },
    ArchitectureCapability {
        name: "gemma",
        aliases: &["gemma2", "gemma3"],
        inspect: true,
        plan: true,
        tokenizer: "inspect-only",
        metadata_validation: RunSupport::NotYet,
        forgecore_model_load: RunSupport::NotYet,
        forgecore_context: RunSupport::NotYet,
        forgecore_tokenizer: RunSupport::NotYet,
        legacy_run: RunSupport::NotYet,
        forgecore_run: RunSupport::NotYet,
        forgecore_bounded_cpu_run: RunSupport::NotYet,
        forgecore_gpu_run: RunSupport::NotYet,
        notes: "inspect/plan only; forgeCORE/libllama execution has not been validated",
    },
    ArchitectureCapability {
        name: "phi",
        aliases: &["phi2", "phi3", "phi4"],
        inspect: true,
        plan: true,
        tokenizer: "inspect-only",
        metadata_validation: RunSupport::NotYet,
        forgecore_model_load: RunSupport::NotYet,
        forgecore_context: RunSupport::NotYet,
        forgecore_tokenizer: RunSupport::NotYet,
        legacy_run: RunSupport::NotYet,
        forgecore_run: RunSupport::NotYet,
        forgecore_bounded_cpu_run: RunSupport::NotYet,
        forgecore_gpu_run: RunSupport::NotYet,
        notes: "inspect/plan only; forgeCORE/libllama execution has not been validated",
    },
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuantizationCapability {
    pub name: &'static str,
    pub inference: bool,
}

pub const QUANTIZATIONS: &[QuantizationCapability] = &[
    QuantizationCapability {
        name: "F32",
        inference: true,
    },
    QuantizationCapability {
        name: "F16",
        inference: true,
    },
    QuantizationCapability {
        name: "BF16",
        inference: true,
    },
    QuantizationCapability {
        name: "Q4_0",
        inference: true,
    },
    QuantizationCapability {
        name: "Q5_0",
        inference: true,
    },
    QuantizationCapability {
        name: "Q8_0",
        inference: true,
    },
    QuantizationCapability {
        name: "Q2_K",
        inference: true,
    },
    QuantizationCapability {
        name: "Q3_K",
        inference: true,
    },
    QuantizationCapability {
        name: "Q4_K",
        inference: true,
    },
    QuantizationCapability {
        name: "Q5_K",
        inference: true,
    },
    QuantizationCapability {
        name: "Q6_K",
        inference: true,
    },
    QuantizationCapability {
        name: "Q8_K",
        inference: true,
    },
    QuantizationCapability {
        name: "other GGUF types",
        inference: false,
    },
];

pub fn architecture_capability(name: &str) -> Option<&'static ArchitectureCapability> {
    let normalized = name.to_ascii_lowercase();
    ARCHITECTURES.iter().find(|capability| {
        capability.name == normalized.as_str() || capability.aliases.contains(&normalized.as_str())
    })
}

/// Architectures executable by RAMforge's legacy managed-memory executor.
pub fn execution_architectures() -> Vec<&'static str> {
    ARCHITECTURES
        .iter()
        .filter(|capability| capability.legacy_run.is_supported())
        .map(|capability| capability.name)
        .collect()
}

/// Architectures with validated forgeCORE/libllama execution.
pub fn forgecore_execution_architectures() -> Vec<&'static str> {
    ARCHITECTURES
        .iter()
        .filter(|capability| capability.forgecore_run.is_supported())
        .map(|capability| capability.name)
        .collect()
}

/// Architectures with validated inference execution under the bounded CPU
/// service contract.
pub fn bounded_cpu_execution_architectures() -> Vec<&'static str> {
    ARCHITECTURES
        .iter()
        .filter(|capability| capability.forgecore_bounded_cpu_run.is_supported())
        .map(|capability| capability.name)
        .collect()
}

/// Architectures with validated GPU/MoE execution under `GpuExecutionPolicy`.
pub fn gpu_execution_architectures() -> Vec<&'static str> {
    ARCHITECTURES
        .iter()
        .filter(|capability| capability.forgecore_gpu_run.is_supported())
        .map(|capability| capability.name)
        .collect()
}

/// Preflight used only by the legacy executor.
///
/// When an architecture is valid through the ForgeCore/libllama backend, the
/// error names that backend explicitly instead of implying that no execution
/// path exists. It never switches backends on the caller's behalf.
pub fn ensure_execution_supported(architecture: &str) -> Result<(), String> {
    let Some(capability) = architecture_capability(architecture) else {
        return Err(format!(
            "unsupported execution architecture '{}': inspection=true planning=true legacy-execution=not-yet forgecore-execution=not-yet (unknown execution architecture); currently supported legacy execution architectures: [{}]. GGUF inspection and planning remain available even when execution is unsupported",
            architecture,
            execution_architectures().join(", ")
        ));
    };

    if capability.legacy_run.is_supported() {
        return Ok(());
    }

    let detail = format!(
        "inspection={} planning={} metadata-validation={} forgecore-model-load={} forgecore-context={} forgecore-tokenizer={} legacy-execution={} forgecore-execution={} ({})",
        capability.inspect,
        capability.plan,
        capability.metadata_validation.label(),
        capability.forgecore_model_load.label(),
        capability.forgecore_context.label(),
        capability.forgecore_tokenizer.label(),
        capability.legacy_run.label(),
        capability.forgecore_run.label(),
        capability.notes
    );

    if capability.forgecore_run.is_supported() {
        return Err(format!(
            "architecture '{}' is not supported by RAMforge's legacy executor, but it is validated for execution through the forgeCORE/libllama backend: {}; re-run with `--backend forgecore`. Legacy execution architectures: [{}]. GGUF inspection and planning remain available",
            architecture,
            detail,
            execution_architectures().join(", ")
        ));
    }

    let bounded_note = if capability.forgecore_bounded_cpu_run.is_supported() {
        "; bounded CPU inference is available only through the bounded CPU service contract (for example `serve --bounded-cpu` with BoundedCpuPolicy), not the legacy executor"
    } else if capability.forgecore_gpu_run.is_supported() {
        "; GPU/MoE execution is available only through the explicit GpuExecutionPolicy contract (serve --gpu-expert-residency), not the legacy executor"
    } else {
        ""
    };
    Err(format!(
        "unsupported execution architecture '{}': {}; currently supported legacy execution architectures: [{}]. GGUF inspection and planning remain available even when execution is unsupported{}",
        architecture,
        detail,
        execution_architectures().join(", "),
        bounded_note
    ))
}

/// Reject inference execution for architectures whose registered capability
/// does not include validated forgeCORE/libllama execution. Load, context and
/// tokenizer stages are reported explicitly and never imply inference support.
pub fn ensure_forgecore_inference_supported(architecture: &str) -> Result<(), String> {
    match architecture_capability(architecture) {
        Some(capability) if capability.forgecore_run.is_supported() => Ok(()),
        Some(capability) => {
            let bounded_note = if capability.forgecore_bounded_cpu_run.is_supported() {
                "; bounded CPU inference is available under the bounded CPU service contract (BoundedCpuPolicy/serve --bounded-cpu) only"
            } else if capability.forgecore_gpu_run.is_supported() {
                "; GPU/MoE execution is available under the explicit GpuExecutionPolicy contract (serve --gpu-expert-residency) only"
            } else {
                ""
            };
            Err(format!(
                "architecture '{}' is not validated for general forgeCORE/libllama inference execution: metadata-validation={} forgecore-model-load={} forgecore-context={} forgecore-tokenizer={} forgecore-inference={} ({}); model load/context/tokenizer support does not imply decode or generation support{}",
                architecture,
                capability.metadata_validation.label(),
                capability.forgecore_model_load.label(),
                capability.forgecore_context.label(),
                capability.forgecore_tokenizer.label(),
                capability.forgecore_run.label(),
                capability.notes,
                bounded_note
            ))
        }
        None => Err(format!(
            "architecture '{}' is not registered in RAMforge's capability registry; forgeCORE/libllama inference execution is not validated or claimed",
            architecture
        )),
    }
}

/// Return the explicit inference rejection for a registered architecture that
/// lacks validated inference execution. `None` is returned for supported
/// architectures and for unregistered names (callers may preserve their
/// existing unknown-architecture warning behavior).
pub fn registered_forgecore_inference_reason(architecture: &str) -> Option<String> {
    architecture_capability(architecture)
        .filter(|capability| !capability.forgecore_run.is_supported())
        .map(|_| {
            ensure_forgecore_inference_supported(architecture)
                .expect_err("unvalidated registered architecture must be rejected")
        })
}

/// Reject bounded CPU inference for architectures whose registered capability
/// does not include validated bounded CPU execution. Callers must still attach
/// a `BoundedCpuPolicy` and validate the concrete plan/metadata envelope.
pub fn ensure_bounded_cpu_inference_supported(architecture: &str) -> Result<(), String> {
    match architecture_capability(architecture) {
        Some(capability) if capability.forgecore_bounded_cpu_run.is_supported() => Ok(()),
        Some(capability) => Err(format!(
            "architecture '{}' is not validated for bounded CPU inference: metadata-validation={} forgecore-model-load={} forgecore-context={} forgecore-tokenizer={} forgecore-bounded-cpu-inference={} ({}); bounded CPU coverage requires validated metadata, model load, context and tokenizer stages",
            architecture,
            capability.metadata_validation.label(),
            capability.forgecore_model_load.label(),
            capability.forgecore_context.label(),
            capability.forgecore_tokenizer.label(),
            capability.forgecore_bounded_cpu_run.label(),
            capability.notes
        )),
        None => Err(format!(
            "architecture '{}' is not registered in RAMforge's capability registry; bounded CPU inference is not validated or claimed",
            architecture
        )),
    }
}

/// Reject GPU execution for architectures whose registered capability does not
/// include validated GPU/MoE execution. Callers must still attach a
/// `GpuExecutionPolicy` and pass actual-device-memory admission.
pub fn ensure_gpu_inference_supported(architecture: &str) -> Result<(), String> {
    match architecture_capability(architecture) {
        Some(capability) if capability.forgecore_gpu_run.is_supported() => Ok(()),
        Some(capability) => Err(format!(
            "architecture '{}' is not validated for GPU/MoE inference execution: metadata-validation={} forgecore-model-load={} forgecore-context={} forgecore-tokenizer={} forgecore-gpu-inference={} ({}); GPU execution requires validated metadata, model load, context and tokenizer stages",
            architecture,
            capability.metadata_validation.label(),
            capability.forgecore_model_load.label(),
            capability.forgecore_context.label(),
            capability.forgecore_tokenizer.label(),
            capability.forgecore_gpu_run.label(),
            capability.notes
        )),
        None => Err(format!(
            "architecture '{}' is not registered in RAMforge's capability registry; GPU/MoE inference execution is not validated or claimed",
            architecture
        )),
    }
}

pub fn ggml_type_supported_for_inference(ggml_type: GgmlType) -> bool {
    matches!(
        ggml_type,
        GgmlType::F32
            | GgmlType::F16
            | GgmlType::BF16
            | GgmlType::Q4_0
            | GgmlType::Q5_0
            | GgmlType::Q8_0
            | GgmlType::Q2_K
            | GgmlType::Q3_K
            | GgmlType::Q4_K
            | GgmlType::Q5_K
            | GgmlType::Q6_K
            | GgmlType::Q8_K
    )
}

/// Names of the tensor formats the legacy runtime can execute. This is the
/// single source of truth used by both the registry and model-aware checks.
pub fn supported_inference_format_names() -> Vec<&'static str> {
    QUANTIZATIONS
        .iter()
        .filter(|capability| capability.inference)
        .map(|capability| capability.name)
        .collect()
}

/// Unique tensor formats in `model` that the legacy runtime cannot execute.
/// Ordering follows the tensor order in the GGUF file for stable diagnostics.
pub fn unsupported_inference_tensor_formats(model: &GgufModel) -> Vec<String> {
    let mut unsupported = Vec::new();
    for tensor in &model.tensors {
        if !ggml_type_supported_for_inference(tensor.ggml_type) {
            let name = tensor.ggml_type.name();
            if !unsupported.contains(&name) {
                unsupported.push(name);
            }
        }
    }
    unsupported
}

/// Model-specific execution support. Architecture-level registry answers are
/// not enough: a legacy-supported architecture can still contain a tensor
/// format the legacy runtime cannot decode.
///
/// `unsupported_tensor_formats` is a legacy-executor concept. The
/// forgeCORE/libllama backend delegates tensor-type support to the pinned
/// native runtime and must not be labelled unsupported from this list.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelExecutionSupport {
    pub architecture: Option<String>,
    pub legacy_run: RunSupport,
    pub forgecore_run: RunSupport,
    #[serde(default)]
    pub bounded_cpu_run: RunSupport,
    #[serde(default)]
    pub gpu_run: RunSupport,
    pub unsupported_tensor_formats: Vec<String>,
}

impl ModelExecutionSupport {
    /// Legacy backend + every tensor format decodable by RAMforge's kernels.
    pub fn is_legacy_supported(&self) -> bool {
        self.legacy_run == RunSupport::Supported && self.unsupported_tensor_formats.is_empty()
    }

    /// Architecture-level claim for forgeCORE/libllama. Tensor-type support is
    /// the pinned native backend's responsibility, not this registry's.
    pub fn is_forgecore_supported(&self) -> bool {
        self.forgecore_run == RunSupport::Supported
    }

    /// Validated bounded CPU inference support under `BoundedCpuPolicy`.
    pub fn is_bounded_cpu_supported(&self) -> bool {
        self.bounded_cpu_run == RunSupport::Supported
    }

    /// Validated GPU/MoE inference support under `GpuExecutionPolicy`.
    pub fn is_gpu_supported(&self) -> bool {
        self.gpu_run == RunSupport::Supported
    }

    /// Legacy label retained for existing inspect/plan JSON consumers.
    pub fn label(&self) -> &'static str {
        if self.is_legacy_supported() {
            "yes"
        } else {
            "no"
        }
    }
}

pub fn model_execution_support(model: &GgufModel) -> ModelExecutionSupport {
    let architecture = model.info().architecture;
    let capability = architecture.as_deref().and_then(architecture_capability);
    ModelExecutionSupport {
        architecture,
        legacy_run: capability
            .map(|capability| capability.legacy_run)
            .unwrap_or(RunSupport::NotYet),
        forgecore_run: capability
            .map(|capability| capability.forgecore_run)
            .unwrap_or(RunSupport::NotYet),
        bounded_cpu_run: capability
            .map(|capability| capability.forgecore_bounded_cpu_run)
            .unwrap_or(RunSupport::NotYet),
        gpu_run: capability
            .map(|capability| capability.forgecore_gpu_run)
            .unwrap_or(RunSupport::NotYet),
        unsupported_tensor_formats: unsupported_inference_tensor_formats(model),
    }
}

/// Preflight used by the legacy execution path. It fails before any tensor
/// payload is read when the architecture or a tensor format is unsupported.
pub fn ensure_model_execution_supported(model: &GgufModel) -> Result<(), String> {
    let architecture = model
        .info()
        .architecture
        .unwrap_or_else(|| "unknown".to_string());
    ensure_execution_supported(&architecture)?;

    let unsupported = unsupported_inference_tensor_formats(model);
    if !unsupported.is_empty() {
        return Err(format!(
            "unsupported tensor type(s) for legacy execution: {} (supported: {})",
            unsupported.join(", "),
            supported_inference_format_names().join(", ")
        ));
    }
    Ok(())
}

pub const CAPABILITY_ASSESSMENT_SCHEMA_VERSION: u32 = 1;

/// Capability stages for one execution backend.
///
/// `implemented` and `validated` are deliberately separate fields: registry
/// entries currently only claim implementations that also have validation
/// evidence, but future entries can preserve the distinction. Model preflight
/// is a per-model metadata check and is not a native load or execution claim.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackendCapabilityAssessment {
    pub implemented: bool,
    pub validated: bool,
    pub model_preflight_available: bool,
    pub model_preflight_reasons: Vec<String>,
}

/// Explicit staged runtime capability assessment. Each stage is independent:
/// metadata validation, model load eligibility, context construction
/// eligibility and tokenizer availability do not imply inference execution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapabilityStages {
    pub architecture_recognition: bool,
    pub metadata_validation: bool,
    pub metadata_validation_reasons: Vec<String>,
    pub forgecore_model_load_eligible: bool,
    pub forgecore_context_construction_eligible: bool,
    pub tokenizer_available: bool,
    pub tokenizer_kind: Option<String>,
    pub legacy_inference_execution_supported: bool,
    pub forgecore_inference_execution_supported: bool,
    #[serde(default)]
    pub bounded_cpu_inference_execution_supported: bool,
    #[serde(default)]
    pub gpu_inference_execution_supported: bool,
}

/// Explicit distinction between metadata recognition, generic planning,
/// architecture registration, backend implementation/validation claims and
/// model-level execution preflight.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelCapabilityAssessment {
    pub schema_version: u32,
    pub architecture: Option<String>,
    pub metadata_recognized: bool,
    pub architecture_registered: bool,
    pub generic_planning_supported: bool,
    pub planning_scope: String,
    pub stages: CapabilityStages,
    pub legacy: BackendCapabilityAssessment,
    pub forgecore: BackendCapabilityAssessment,
    pub limitations: Vec<String>,
}

/// Assess a parsed model without loading payloads or touching the native
/// backend. This is metadata-only and never upgrades an architecture into an
/// execution or validation claim.
pub fn capability_assessment(model: &GgufModel) -> ModelCapabilityAssessment {
    let architecture = model.info().architecture;
    let metadata_recognized = architecture
        .as_deref()
        .is_some_and(|name| !name.trim().is_empty());
    let capability = architecture.as_deref().and_then(architecture_capability);
    let architecture_registered = capability.is_some();
    let unsupported_formats = unsupported_inference_tensor_formats(model);
    let mut limitations = Vec::new();
    if !metadata_recognized {
        limitations.push(
            "general.architecture metadata is absent or empty; only generic GGUF metadata handling is available"
                .to_string(),
        );
    }
    if !architecture_registered {
        if let Some(name) = architecture.as_deref() {
            limitations.push(format!(
                "architecture '{name}' is not registered in RAMforge's capability registry; generic metadata inspection/planning remain available, but execution implementation and validation are not claimed"
            ));
        }
    }
    let legacy_implemented = capability.is_some_and(|entry| entry.legacy_run.is_supported());
    let legacy_validated = legacy_implemented;
    let forgecore_implemented = capability.is_some_and(|entry| entry.forgecore_run.is_supported());
    let forgecore_validated = forgecore_implemented;

    let mut metadata_validation_reasons = Vec::new();
    let metadata_validation = match architecture.as_deref() {
        Some("nemochonk") => {
            let metadata = crate::model_architecture::inspect_architecture(model);
            match crate::kv_intel::architecture::HybridStateLayout::from_architecture(&metadata) {
                Ok(Some(_)) => true,
                Ok(None) => {
                    metadata_validation_reasons
                        .push("NemoChonk metadata validator returned no hybrid layout".to_string());
                    false
                }
                Err(reason) => {
                    metadata_validation_reasons.push(format!(
                        "NemoChonk metadata validation failed for this model variant: {reason}"
                    ));
                    false
                }
            }
        }
        Some(name) => {
            let supported =
                capability.is_some_and(|entry| entry.metadata_validation.is_supported());
            if !supported {
                metadata_validation_reasons.push(format!(
                    "architecture '{name}' is registered for inspection/planning only; architecture-specific metadata validation is not established"
                ));
            }
            supported
        }
        None => {
            metadata_validation_reasons.push(
                "general.architecture metadata is absent; architecture-specific metadata validation cannot run"
                    .to_string(),
            );
            false
        }
    };
    let tokenizer_metadata_present = model
        .get_metadata("tokenizer.ggml.tokens")
        .and_then(|value| value.as_array())
        .is_some_and(|array| !array.values.is_empty());
    let tokenizer_stage_supported =
        capability.is_some_and(|entry| entry.forgecore_tokenizer.is_supported());
    let tokenizer_available = tokenizer_stage_supported && tokenizer_metadata_present;
    let forgecore_model_load = capability
        .is_some_and(|entry| entry.forgecore_model_load.is_supported())
        && metadata_validation;
    let forgecore_context = capability.is_some_and(|entry| entry.forgecore_context.is_supported())
        && metadata_validation;
    let bounded_cpu_inference_execution_supported = capability
        .is_some_and(|entry| entry.forgecore_bounded_cpu_run.is_supported())
        && metadata_validation
        && forgecore_model_load
        && forgecore_context
        && capability.is_some_and(|entry| entry.forgecore_tokenizer.is_supported());
    let gpu_inference_execution_supported = capability
        .is_some_and(|entry| entry.forgecore_gpu_run.is_supported())
        && metadata_validation
        && forgecore_model_load
        && forgecore_context
        && capability.is_some_and(|entry| entry.forgecore_tokenizer.is_supported());
    let tokenizer_kind = capability.map(|entry| entry.tokenizer.to_string());
    if tokenizer_stage_supported && !tokenizer_metadata_present {
        metadata_validation_reasons.push(
            "tokenizer.ggml.tokens metadata is absent or empty; tokenizer availability is unverified"
                .to_string(),
        );
    }
    if capability.is_some()
        && !forgecore_implemented
        && forgecore_model_load
        && forgecore_context
        && tokenizer_available
    {
        if bounded_cpu_inference_execution_supported || gpu_inference_execution_supported {
            limitations.push(format!(
                "architecture '{}' is validated for metadata, model load, context construction and tokenizer availability, but general/unbounded inference/decode execution is not validated; load/context success does not imply inference support for general execution. Bounded CPU inference is gated by BoundedCpuPolicy and GPU/MoE execution is gated by the attached GpuExecutionPolicy contract",
                architecture.as_deref().unwrap_or("unknown")
            ));
        } else {
            limitations.push(format!(
                "architecture '{}' is validated for metadata, model load, context construction and tokenizer availability, but inference/decode execution is not validated; load/context success does not imply inference support",
                architecture.as_deref().unwrap_or("unknown")
            ));
        }
    }
    if bounded_cpu_inference_execution_supported && !forgecore_implemented {
        limitations.push(format!(
            "architecture '{}' supports bounded CPU inference only through the attached BoundedCpuPolicy/serve --bounded-cpu contract (CPU-only, mmap-no-prefetch, repacking disabled, single sequence, greedy requests, measured host-memory admission); general/unbounded execution is not promoted by this capability",
            architecture.as_deref().unwrap_or("unknown")
        ));
    }
    if gpu_inference_execution_supported && !forgecore_implemented {
        limitations.push(format!(
            "architecture '{}' supports GPU/MoE execution only through the attached GpuExecutionPolicy/serve --gpu-expert-residency contract (partial GPU layer offload, actual-device-memory admission, explicit expert residency strategy: host-resident native MoE cache or callback-scoped external device residency with bounded provider H2D transfers, single-sequence); full-GPU/general execution is not promoted by this capability",
            architecture.as_deref().unwrap_or("unknown")
        ));
    }
    for reason in &metadata_validation_reasons {
        if !limitations.contains(reason) {
            limitations.push(reason.clone());
        }
    }

    let mut legacy_reasons = Vec::new();
    match architecture.as_deref() {
        Some(name) => {
            if let Err(reason) = ensure_execution_supported(name) {
                legacy_reasons.push(reason);
            }
        }
        None => legacy_reasons.push(
            "general.architecture metadata is absent; legacy execution preflight cannot select an executor architecture"
                .to_string(),
        ),
    }
    if !unsupported_formats.is_empty() {
        legacy_reasons.push(format!(
            "legacy executor does not support tensor format(s): {}; supported formats: {}",
            unsupported_formats.join(", "),
            supported_inference_format_names().join(", ")
        ));
    }
    let legacy_preflight_available = legacy_reasons.is_empty();

    let mut forgecore_reasons = Vec::new();
    match capability {
        Some(entry) if entry.forgecore_run.is_supported() => {}
        Some(entry) => forgecore_reasons.push(format!(
            "forgeCORE/libllama execution is not validated for architecture '{}': {}",
            entry.name, entry.notes
        )),
        None => forgecore_reasons.push(
            "architecture is not in RAMforge's validated forgeCORE/libllama capability registry; native implementation/validation are not claimed"
                .to_string(),
        ),
    }
    let forgecore_preflight_available = forgecore_reasons.is_empty();
    if forgecore_preflight_available {
        limitations.push(
            "forgeCORE/libllama preflight is architecture-level metadata admission only; tensor-type support is delegated to the pinned native backend and no native model load was performed"
                .to_string(),
        );
    }
    if !unsupported_formats.is_empty() {
        limitations.push(format!(
            "legacy-incompatible tensor format(s) reported: {}; forgeCORE/libllama tensor-type support is not inferred from RAMforge's legacy format list",
            unsupported_formats.join(", ")
        ));
    }

    ModelCapabilityAssessment {
        schema_version: CAPABILITY_ASSESSMENT_SCHEMA_VERSION,
        architecture,
        metadata_recognized,
        architecture_registered,
        generic_planning_supported: true,
        planning_scope:
            "generic GGUF metadata planning only; execution preflight, implementation and validation are separate stages and estimates are not native allocations"
                .to_string(),
        stages: CapabilityStages {
            architecture_recognition: metadata_recognized && architecture_registered,
            metadata_validation,
            metadata_validation_reasons,
            forgecore_model_load_eligible: forgecore_model_load,
            forgecore_context_construction_eligible: forgecore_context,
            tokenizer_available,
            tokenizer_kind,
            legacy_inference_execution_supported: legacy_implemented,
            forgecore_inference_execution_supported: forgecore_implemented,
            bounded_cpu_inference_execution_supported,
            gpu_inference_execution_supported,
        },
        legacy: BackendCapabilityAssessment {
            implemented: legacy_implemented,
            validated: legacy_validated,
            model_preflight_available: legacy_preflight_available,
            model_preflight_reasons: legacy_reasons,
        },
        forgecore: BackendCapabilityAssessment {
            implemented: forgecore_implemented,
            validated: forgecore_validated,
            model_preflight_available: forgecore_preflight_available,
            model_preflight_reasons: forgecore_reasons,
        },
        limitations,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::path::PathBuf;

    use ramforge_core::{MetadataValue, TensorDescriptor};

    use super::*;

    fn model_with_tensor_type(architecture: &str, ggml_type: GgmlType) -> GgufModel {
        let mut metadata = BTreeMap::new();
        metadata.insert(
            "general.architecture".to_string(),
            MetadataValue::String(architecture.to_string()),
        );
        let byte_length = match ggml_type {
            GgmlType::Q4_1 => Some(80),
            GgmlType::Q5_0 => Some(88),
            _ => Some(128),
        };
        GgufModel {
            path: PathBuf::from("/models/tiny.gguf"),
            file_size: byte_length.unwrap_or(0),
            version: 3,
            metadata,
            tensors: vec![TensorDescriptor {
                name: "blk.0.ffn_gate.weight".to_string(),
                dimensions: vec![8, 16],
                ggml_type,
                offset: 0,
                file_offset: 0,
                byte_length,
                num_elements: 128,
            }],
            alignment: 32,
            data_start_offset: 0,
        }
    }

    #[test]
    fn test_supported_execution_architectures() {
        assert!(ensure_execution_supported("llama").is_ok());
        assert!(ensure_execution_supported("qwen2").is_ok());
        assert_eq!(execution_architectures(), vec!["llama", "qwen2"]);
    }

    #[test]
    fn test_gptneox_registry_separates_legacy_from_forgecore() {
        let capability = architecture_capability("gptneox").unwrap();
        assert!(capability.inspect);
        assert!(capability.plan);
        assert_eq!(capability.legacy_run, RunSupport::NotYet);
        assert_eq!(capability.forgecore_run, RunSupport::Supported);
        assert!(forgecore_execution_architectures().contains(&"gptneox"));

        let model = model_with_tensor_type("gptneox", GgmlType::Q8_0);
        let support = model_execution_support(&model);
        assert!(!support.is_legacy_supported());
        assert!(support.is_forgecore_supported());
        assert_eq!(support.label(), "no");

        let error = ensure_execution_supported("gptneox").unwrap_err();
        assert!(error.contains("forgeCORE/libllama"));
        assert!(error.contains("--backend forgecore"));
        assert!(error.contains("legacy-execution=not-yet"));
        assert!(error.contains("forgecore-execution=yes"));
        // The message must still contain the phrase handled by the smoke
        // harness's unsupported-architecture classifier.
        assert!(error.contains("not supported by RAMforge's legacy executor"));
    }

    #[test]
    fn test_deepseek2_is_validated_on_forgecore_only() {
        let capability = architecture_capability("deepseek2").unwrap();
        assert!(capability.inspect);
        assert!(capability.plan);
        assert_eq!(capability.legacy_run, RunSupport::NotYet);
        assert_eq!(capability.forgecore_run, RunSupport::Supported);
        assert!(forgecore_execution_architectures().contains(&"deepseek2"));

        let model = model_with_tensor_type("deepseek2", GgmlType::Q4_K);
        let support = model_execution_support(&model);
        assert!(!support.is_legacy_supported());
        assert!(support.is_forgecore_supported());

        let error = ensure_execution_supported("deepseek2").unwrap_err();
        assert!(error.contains("forgeCORE/libllama"));
        assert!(error.contains("--backend forgecore"));
    }

    #[test]
    fn test_gpt_neox_alias_resolves_to_the_same_capability() {
        assert_eq!(
            architecture_capability("gpt_neox").map(|capability| capability.name),
            Some("gptneox")
        );
    }

    #[test]
    fn test_qwen35_is_inspectable_but_not_runnable() {
        let capability = architecture_capability("qwen3.5").unwrap();
        assert!(capability.inspect);
        assert!(capability.plan);
        assert_eq!(capability.legacy_run, RunSupport::NotYet);
        assert_eq!(capability.forgecore_run, RunSupport::NotYet);
        let error = ensure_execution_supported("qwen35").unwrap_err();
        assert!(error.contains("hybrid attention/SSM"));
        assert!(error.contains("inspection=true"));
        assert!(error.contains("currently supported legacy execution architectures"));
    }

    #[test]
    fn test_mistral_literal_tag_is_not_claimed_runnable() {
        let capability = architecture_capability("mistral").unwrap();
        assert_eq!(capability.legacy_run, RunSupport::NotYet);
        assert_eq!(capability.forgecore_run, RunSupport::NotYet);
        assert!(ensure_execution_supported("mistral").is_err());
    }

    #[test]
    fn test_quantization_registry_matches_runtime_types() {
        assert!(ggml_type_supported_for_inference(GgmlType::Q4_K));
        assert!(ggml_type_supported_for_inference(GgmlType::F32));
        assert!(ggml_type_supported_for_inference(GgmlType::Q5_0));
        assert!(!ggml_type_supported_for_inference(GgmlType::Q4_1));
    }

    #[test]
    fn test_supported_format_names_match_registry() {
        let names = supported_inference_format_names();
        assert!(names.contains(&"Q4_0"));
        assert!(names.contains(&"Q5_0"));
        assert!(names.contains(&"Q5_K"));
        assert!(!names.contains(&"Q4_1"));
        assert!(!names.contains(&"other GGUF types"));
    }

    #[test]
    fn test_model_specific_execution_rejects_unsupported_tensor_format() {
        let model = model_with_tensor_type("llama", GgmlType::Q4_1);
        let support = model_execution_support(&model);
        assert!(!support.is_legacy_supported());
        assert_eq!(support.legacy_run, RunSupport::Supported);
        assert_eq!(support.unsupported_tensor_formats, vec!["Q4_1"]);
        let error = ensure_model_execution_supported(&model).unwrap_err();
        assert!(error.contains("Q4_1"));
        assert!(error.contains("supported: F32"));
    }

    #[test]
    fn test_supported_architecture_and_tensor_format_is_executable() {
        let model = model_with_tensor_type("qwen2", GgmlType::Q5_0);
        let support = model_execution_support(&model);
        assert!(support.is_legacy_supported());
        assert!(support.is_forgecore_supported());
        assert_eq!(support.label(), "yes");
        assert!(ensure_model_execution_supported(&model).is_ok());
    }

    #[test]
    fn test_capability_assessment_separates_recognition_planning_preflight_and_validation() {
        let executable = model_with_tensor_type("qwen2", GgmlType::Q5_0);
        let assessment = capability_assessment(&executable);
        assert!(assessment.metadata_recognized);
        assert!(assessment.architecture_registered);
        assert!(assessment.generic_planning_supported);
        assert!(assessment.legacy.implemented);
        assert!(assessment.legacy.validated);
        assert!(assessment.legacy.model_preflight_available);
        assert!(assessment.forgecore.implemented);
        assert!(assessment.forgecore.validated);
        assert!(assessment.forgecore.model_preflight_available);

        // Architecture-level validation is distinct from per-model preflight.
        let unsupported_format = model_with_tensor_type("llama", GgmlType::Q4_1);
        let assessment = capability_assessment(&unsupported_format);
        assert!(assessment.architecture_registered);
        assert!(assessment.legacy.implemented);
        assert!(assessment.legacy.validated);
        assert!(!assessment.legacy.model_preflight_available);
        assert!(assessment
            .legacy
            .model_preflight_reasons
            .iter()
            .any(|reason| reason.contains("Q4_1")));
        assert!(assessment.forgecore.model_preflight_available);

        // Validated only through forgeCORE/libllama.
        let gptneox = model_with_tensor_type("gptneox", GgmlType::Q8_0);
        let assessment = capability_assessment(&gptneox);
        assert!(!assessment.legacy.implemented);
        assert!(!assessment.legacy.validated);
        assert!(!assessment.legacy.model_preflight_available);
        assert!(assessment.forgecore.implemented);
        assert!(assessment.forgecore.validated);
        assert!(assessment.forgecore.model_preflight_available);

        // Unknown architecture: metadata recognized/generically plannable, but
        // no implementation, validation, or execution preflight is claimed.
        let unknown = model_with_tensor_type("totally_unknown_arch", GgmlType::MXFP4);
        let assessment = capability_assessment(&unknown);
        assert!(assessment.metadata_recognized);
        assert!(!assessment.architecture_registered);
        assert!(assessment.generic_planning_supported);
        assert!(!assessment.legacy.implemented);
        assert!(!assessment.legacy.validated);
        assert!(!assessment.legacy.model_preflight_available);
        assert!(!assessment.forgecore.implemented);
        assert!(!assessment.forgecore.validated);
        assert!(!assessment.forgecore.model_preflight_available);
        assert!(assessment
            .limitations
            .iter()
            .any(|note| note.contains("not registered")));
        assert!(!model_execution_support(&unknown).is_legacy_supported());
        assert!(!model_execution_support(&unknown).is_forgecore_supported());
    }

    fn nemochonk_target_like_model() -> GgufModel {
        use ramforge_core::types::{ArrayValue, GgufValueType};

        let mut model = model_with_tensor_type("nemochonk", GgmlType::MXFP4);
        for (key, value) in [
            ("nemochonk.block_count", 40),
            ("nemochonk.context_length", 1_048_576),
            ("nemochonk.embedding_length", 3072),
            ("nemochonk.attention.head_count", 16),
            ("nemochonk.attention.key_length", 256),
            ("nemochonk.attention.value_length", 256),
            ("nemochonk.ssm.conv_kernel", 4),
            ("nemochonk.ssm.group_count", 24),
            ("nemochonk.ssm.inner_size", 1536),
            ("nemochonk.ssm.state_size", 128),
            ("nemochonk.ssm.time_step_rank", 24),
            ("nemochonk.attention.indexer.head_count", 4),
            ("nemochonk.attention.indexer.key_length", 128),
            ("nemochonk.attention.indexer.top_k", 2048),
        ] {
            model
                .metadata
                .insert(key.to_string(), MetadataValue::UInt64(value));
        }
        let per_layer: Vec<MetadataValue> = (0..40)
            .map(|layer| {
                MetadataValue::UInt32(if matches!(layer, 3 | 7 | 12 | 17 | 22 | 27 | 32 | 36) {
                    1
                } else {
                    0
                })
            })
            .collect();
        model.metadata.insert(
            "nemochonk.attention.head_count_kv".to_string(),
            MetadataValue::Array(ArrayValue {
                element_type: GgufValueType::UInt32,
                values: per_layer,
            }),
        );
        model.metadata.insert(
            "tokenizer.ggml.model".to_string(),
            MetadataValue::String("gpt2".to_string()),
        );
        model.metadata.insert(
            "tokenizer.ggml.tokens".to_string(),
            MetadataValue::Array(ArrayValue {
                element_type: GgufValueType::String,
                values: vec![MetadataValue::String("token".to_string())],
            }),
        );
        model
    }

    #[test]
    fn test_nemochonk_registration_distinguishes_stages_and_inference() {
        let capability = architecture_capability("nemochonk").unwrap();
        assert!(capability.inspect);
        assert!(capability.plan);
        assert_eq!(capability.metadata_validation, RunSupport::Supported);
        assert_eq!(capability.forgecore_model_load, RunSupport::Supported);
        assert_eq!(capability.forgecore_context, RunSupport::Supported);
        assert_eq!(capability.forgecore_tokenizer, RunSupport::Supported);
        assert_eq!(capability.legacy_run, RunSupport::NotYet);
        assert_eq!(capability.forgecore_run, RunSupport::NotYet);
        assert_eq!(capability.forgecore_bounded_cpu_run, RunSupport::Supported);
        assert!(!forgecore_execution_architectures().contains(&"nemochonk"));
        assert!(bounded_cpu_execution_architectures().contains(&"nemochonk"));
        assert!(ensure_bounded_cpu_inference_supported("nemochonk").is_ok());
        let error = ensure_forgecore_inference_supported("nemochonk").unwrap_err();
        assert!(error.contains("forgecore-model-load=yes"));
        assert!(error.contains("forgecore-context=yes"));
        assert!(error.contains("forgecore-tokenizer=yes"));
        assert!(error.contains("forgecore-inference=not-yet"));
        assert!(error.contains("bounded CPU inference"));
        assert!(registered_forgecore_inference_reason("nemochonk").is_some());

        let model = nemochonk_target_like_model();
        let assessment = capability_assessment(&model);
        assert!(assessment.architecture_registered);
        assert!(assessment.stages.architecture_recognition);
        assert!(assessment.stages.metadata_validation);
        assert!(assessment.stages.forgecore_model_load_eligible);
        assert!(assessment.stages.forgecore_context_construction_eligible);
        assert!(assessment.stages.tokenizer_available);
        assert!(!assessment.stages.forgecore_inference_execution_supported);
        assert!(assessment.stages.bounded_cpu_inference_execution_supported);
        assert!(!assessment.stages.legacy_inference_execution_supported);
        assert!(!assessment.forgecore.implemented);
        assert!(!assessment.forgecore.model_preflight_available);
        assert!(assessment
            .limitations
            .iter()
            .any(|note| note.contains("does not imply inference support")));
        assert!(assessment
            .limitations
            .iter()
            .any(|note| note.contains("supports bounded CPU inference only")));
        assert!(!model_execution_support(&model).is_forgecore_supported());
        assert!(model_execution_support(&model).is_bounded_cpu_supported());

        // Unsupported NemoChonk metadata variants remain registered but are not
        // eligible for load/context/bounded execution.
        let mut invalid = model.clone();
        invalid.metadata.insert(
            "nemochonk.ssm.state_size".to_string(),
            MetadataValue::UInt64(8),
        );
        let assessment = capability_assessment(&invalid);
        assert!(assessment.architecture_registered);
        assert!(!assessment.stages.metadata_validation);
        assert!(!assessment.stages.forgecore_model_load_eligible);
        assert!(!assessment.stages.forgecore_context_construction_eligible);
        assert!(!assessment.stages.bounded_cpu_inference_execution_supported);
        assert!(assessment
            .limitations
            .iter()
            .any(|note| note.contains("metadata validation failed")));
    }
}
