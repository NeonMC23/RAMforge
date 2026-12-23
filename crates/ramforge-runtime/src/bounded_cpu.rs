//! Bounded CPU execution contract: fail-closed host-memory admission,
//! explicit file-backed/no-repack/no-prefetch assumptions, and residency checks.
//!
//! This module owns RAMforge policy only. It does not allocate native memory,
//! load models, or claim that an admitted plan is a native allocation proof.
//! File-backed model pages are reclaimable and are therefore reported separately
//! from non-reclaimable/anonymous host requirements. Missing KV or non-KV state
//! accounting is never converted to zero: the decision explicitly rejects until
//! the required facts are known.

use serde::{Deserialize, Serialize};

use crate::context_config::KvCacheType;
use crate::machine_profile::MachineProfile;
use crate::memory_intel::estimate_memory;
use crate::model_requirements::{ModelRequirements, RequirementCertainty};
use crate::profiling::ModelProfile;
use crate::runtime_plan::{ExecutionMode, RuntimePlan};

pub const BOUNDED_CPU_SCHEMA_VERSION: u32 = 1;
pub const BOUNDED_CPU_DEFAULT_HEADROOM_BYTES: u64 = 256 * 1024 * 1024;
pub const BOUNDED_CPU_DEFAULT_MAX_HOST_UTILIZATION_BPS: u32 = 8_000;
pub const BOUNDED_CPU_DEFAULT_MAX_CONTEXT_TOKENS: u32 = 4_096;
pub const BOUNDED_CPU_DEFAULT_MAX_SEQUENCES: u32 = 1;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoundedCpuPolicy {
    /// Safety headroom kept free in addition to estimated anonymous host use.
    pub safety_headroom_bytes: u64,
    /// Maximum fraction of observed available host memory used by estimates +
    /// headroom (basis points; 8,000 = 80%).
    pub max_host_utilization_bps: u32,
    /// Hard upper bound on context tokens for this bounded policy.
    pub max_context_tokens: u32,
    /// Hard upper bound on sequence count for this bounded policy.
    pub max_sequences: u32,
}

impl Default for BoundedCpuPolicy {
    fn default() -> Self {
        Self {
            safety_headroom_bytes: BOUNDED_CPU_DEFAULT_HEADROOM_BYTES,
            max_host_utilization_bps: BOUNDED_CPU_DEFAULT_MAX_HOST_UTILIZATION_BPS,
            max_context_tokens: BOUNDED_CPU_DEFAULT_MAX_CONTEXT_TOKENS,
            max_sequences: BOUNDED_CPU_DEFAULT_MAX_SEQUENCES,
        }
    }
}

impl BoundedCpuPolicy {
    pub fn validate(&self) -> Result<(), String> {
        if self.max_host_utilization_bps == 0 || self.max_host_utilization_bps > 10_000 {
            return Err("max_host_utilization_bps must be between 1 and 10000".to_string());
        }
        if self.max_context_tokens == 0 {
            return Err("max_context_tokens must be greater than zero".to_string());
        }
        if self.max_sequences == 0 {
            return Err("max_sequences must be greater than zero".to_string());
        }
        Ok(())
    }
}

/// Validate that a runtime plan may use the generic bounded CPU inference
/// path. Decisions come from the architecture descriptor, model metadata
/// validator and attached policy; no model name or target fingerprint bypass
/// is consulted.
pub fn validate_bounded_cpu_inference_plan(
    plan: &RuntimePlan,
    policy: Option<&BoundedCpuPolicy>,
) -> Result<(), String> {
    plan.validate()?;
    let policy = policy.ok_or_else(|| {
        "bounded CPU inference requires an attached BoundedCpuPolicy (serve --bounded-cpu or InferenceService::with_bounded_cpu)".to_string()
    })?;
    policy.validate()?;
    let architecture = plan.architecture.as_ref().ok_or_else(|| {
        "bounded CPU inference requires full architecture metadata in the runtime plan".to_string()
    })?;
    let architecture_name = architecture.architecture.as_deref().ok_or_else(|| {
        "bounded CPU inference requires general.architecture metadata in the runtime plan"
            .to_string()
    })?;
    crate::support::ensure_bounded_cpu_inference_supported(architecture_name)?;
    let capability = crate::support::architecture_capability(architecture_name).ok_or_else(|| {
        format!("architecture '{architecture_name}' is not registered in RAMforge's capability registry")
    })?;
    if !capability.metadata_validation.is_supported()
        || !capability.forgecore_model_load.is_supported()
        || !capability.forgecore_context.is_supported()
        || !capability.forgecore_tokenizer.is_supported()
    {
        return Err(format!(
            "bounded CPU inference requires validated metadata/model-load/context/tokenizer stages for architecture '{architecture_name}'"
        ));
    }
    match crate::kv_intel::architecture::HybridStateLayout::from_architecture(architecture) {
        Ok(Some(_)) => {}
        Ok(None) => {}
        Err(reason) => {
            return Err(format!(
                "bounded CPU inference rejected by architecture metadata validation: {reason}"
            ))
        }
    }
    let effective = &plan.effective;
    if effective.execution_mode != ExecutionMode::Cpu
        || effective.backend != "cpu"
        || effective.device_id != "cpu"
        || effective.gpu_layers != 0
    {
        return Err(
            "bounded CPU inference requires CPU-only placement with zero GPU layers".to_string(),
        );
    }
    if effective.load_mode != "mmap-no-prefetch" || effective.weight_repacking {
        return Err(
            "bounded CPU inference requires mmap-no-prefetch and CPU repacking disabled"
                .to_string(),
        );
    }
    if effective.offload_kqv || effective.op_offload {
        return Err(
            "bounded CPU inference requires offload_kqv=false and op_offload=false".to_string(),
        );
    }
    if effective.sequence_max != 1 || effective.kv_unified {
        return Err(format!(
            "bounded CPU inference requires single-sequence non-unified KV (sequence_max=1, kv_unified=false); got sequence_max={} kv_unified={}",
            effective.sequence_max, effective.kv_unified
        ));
    }
    if effective.batch_tokens != 1 || effective.ubatch_tokens != 1 {
        return Err(format!(
            "bounded CPU inference requires batch_tokens=1 and ubatch_tokens=1; got batch={} ubatch={}",
            effective.batch_tokens, effective.ubatch_tokens
        ));
    }
    if effective.context_tokens > policy.max_context_tokens
        || effective.sequence_max > policy.max_sequences
    {
        return Err(format!(
            "bounded CPU plan exceeds policy limits: context={} max_context_tokens={} sequence_max={} max_sequences={}",
            effective.context_tokens,
            policy.max_context_tokens,
            effective.sequence_max,
            policy.max_sequences
        ));
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoundedCpuRequest {
    pub context_tokens: u32,
    pub batch_tokens: u32,
    pub ubatch_tokens: Option<u32>,
    pub threads: u32,
    pub kv_type_k: Option<KvCacheType>,
    pub kv_type_v: Option<KvCacheType>,
}

impl BoundedCpuRequest {
    pub fn validate(&self) -> Result<(), String> {
        if self.context_tokens == 0 {
            return Err("context_tokens must be greater than zero".to_string());
        }
        if self.batch_tokens == 0 {
            return Err("batch_tokens must be greater than zero".to_string());
        }
        if self.threads == 0 {
            return Err("threads must be greater than zero".to_string());
        }
        if self.ubatch_tokens == Some(0) {
            return Err("ubatch_tokens must be greater than zero".to_string());
        }
        Ok(())
    }
}

/// Requested and native-accepted effective values for the bounded context.
///
/// Upstream may pad `n_ctx`/`n_ctx_seq` and scale `n_seq_max`; these values are
/// read back after `Context::open` and checked against the active bounded
/// policy before the context is retained.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoundedCpuEffectiveConfiguration {
    pub requested_context_tokens: u32,
    pub requested_sequence_max: u32,
    pub effective_context_tokens: u32,
    pub effective_context_tokens_per_sequence: u32,
    pub effective_sequence_max: u32,
    pub effective_batch_tokens: u32,
    pub effective_ubatch_tokens: u32,
}

impl BoundedCpuEffectiveConfiguration {
    pub fn summary(&self) -> String {
        format!(
            "requested n_ctx={} requested n_seq_max={} effective n_ctx={} effective n_ctx_seq={} effective n_seq_max={} effective n_batch={} effective n_ubatch={}",
            self.requested_context_tokens,
            self.requested_sequence_max,
            self.effective_context_tokens,
            self.effective_context_tokens_per_sequence,
            self.effective_sequence_max,
            self.effective_batch_tokens,
            self.effective_ubatch_tokens
        )
    }
}

/// Validate native effective context/sequence configuration against policy.
///
/// Requested values are checked before context creation; this boundary checks
/// the actual values accepted by the backend so padding or normalization cannot
/// silently exceed `max_context_tokens` or `max_sequences`.
pub fn validate_bounded_cpu_effective_configuration(
    policy: &BoundedCpuPolicy,
    effective: &BoundedCpuEffectiveConfiguration,
) -> Result<(), BoundedCpuRejection> {
    if let Err(error) = policy.validate() {
        return Err(BoundedCpuRejection::new(
            BoundedCpuRejectionCode::InvalidPolicy,
            error,
        ));
    }
    if effective.effective_context_tokens == 0
        || effective.effective_context_tokens_per_sequence == 0
        || effective.effective_sequence_max == 0
        || effective.effective_batch_tokens == 0
        || effective.effective_ubatch_tokens == 0
    {
        return Err(BoundedCpuRejection::new(
            BoundedCpuRejectionCode::InvalidPlan,
            format!(
                "native context reported invalid effective configuration: {}",
                effective.summary()
            ),
        ));
    }
    if effective.effective_context_tokens_per_sequence > effective.effective_context_tokens
        || effective.effective_batch_tokens > effective.effective_context_tokens
        || effective.effective_ubatch_tokens > effective.effective_batch_tokens
    {
        return Err(BoundedCpuRejection::new(
            BoundedCpuRejectionCode::InvalidPlan,
            format!(
                "native context reported inconsistent effective configuration: {}",
                effective.summary()
            ),
        ));
    }
    if effective.effective_context_tokens > policy.max_context_tokens
        || effective.effective_context_tokens_per_sequence > policy.max_context_tokens
    {
        return Err(BoundedCpuRejection::new(
            BoundedCpuRejectionCode::ContextLimitExceeded,
            format!(
                "bounded CPU policy allows at most {} context tokens, but native context accepted effective n_ctx={} and effective n_ctx_seq={} for requested context {} ({})",
                policy.max_context_tokens,
                effective.effective_context_tokens,
                effective.effective_context_tokens_per_sequence,
                effective.requested_context_tokens,
                effective.summary()
            ),
        ));
    }
    if effective.effective_sequence_max > policy.max_sequences {
        return Err(BoundedCpuRejection::new(
            BoundedCpuRejectionCode::MultipleSequencesNotAllowed,
            format!(
                "bounded CPU policy allows at most {} sequence(s), but native context accepted effective n_seq_max={} for requested sequence count {} ({})",
                policy.max_sequences,
                effective.effective_sequence_max,
                effective.requested_sequence_max,
                effective.summary()
            ),
        ));
    }
    Ok(())
}

/// Clone requirements with the native-accepted effective context and batch
/// values so admission uses the post-normalization resource estimate instead of
/// the requested minimum.
pub fn effective_bounded_cpu_requirements(
    requirements: &ModelRequirements,
    effective_context_tokens: u32,
    effective_batch_tokens: u32,
) -> Result<ModelRequirements, BoundedCpuRejection> {
    if effective_context_tokens == 0 || effective_batch_tokens == 0 {
        return Err(BoundedCpuRejection::new(
            BoundedCpuRejectionCode::InvalidPlan,
            format!(
                "cannot re-admit bounded CPU requirements with effective context={} batch={}",
                effective_context_tokens, effective_batch_tokens
            ),
        ));
    }
    let mut effective = requirements.clone();
    effective.context_tokens = effective_context_tokens;
    effective.batch_tokens = effective_batch_tokens;
    if let Err(error) = effective.validate() {
        return Err(BoundedCpuRejection::new(
            BoundedCpuRejectionCode::InvalidPlan,
            format!("effective bounded CPU requirements are invalid: {error}"),
        ));
    }
    Ok(effective)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BoundedCpuMemoryClass {
    /// Bytes in the file-backed model mapping. Reclaimable page cache; not
    /// counted as anonymous/non-reclaimable host memory.
    FileBackedModel,
    /// Estimated or known anonymous host allocation required for execution.
    HostAnonymous,
    /// Policy safety headroom subtracted from available host memory.
    HostHeadroom,
    /// Missing or unestablished requirement that must not become zero.
    Unknown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BoundedCpuAdmissionOutcome {
    Admitted,
    Rejected,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BoundedCpuRejectionCode {
    InvalidPolicy,
    InvalidPlan,
    NotCpuOnly,
    PrefetchNotDisabled,
    RepackEnabled,
    MultipleSequencesNotAllowed,
    ContextLimitExceeded,
    InvalidKvConfiguration,
    RequiredResourcesUnknown,
    HostMemoryUnavailable,
    InsufficientHostMemory,
    HostUtilizationExceeded,
    ResidencyNotFileBacked,
    ResidencyNotHostOnly,
    MeasuredContextExceedsAdmission,
}

impl BoundedCpuRejectionCode {
    pub fn label(self) -> &'static str {
        match self {
            Self::InvalidPolicy => "invalid_policy",
            Self::InvalidPlan => "invalid_plan",
            Self::NotCpuOnly => "not_cpu_only",
            Self::PrefetchNotDisabled => "prefetch_not_disabled",
            Self::RepackEnabled => "repack_enabled",
            Self::MultipleSequencesNotAllowed => "multiple_sequences_not_allowed",
            Self::ContextLimitExceeded => "context_limit_exceeded",
            Self::InvalidKvConfiguration => "invalid_kv_configuration",
            Self::RequiredResourcesUnknown => "required_resources_unknown",
            Self::HostMemoryUnavailable => "host_memory_unavailable",
            Self::InsufficientHostMemory => "insufficient_host_memory",
            Self::HostUtilizationExceeded => "host_utilization_exceeded",
            Self::ResidencyNotFileBacked => "residency_not_file_backed",
            Self::ResidencyNotHostOnly => "residency_not_host_only",
            Self::MeasuredContextExceedsAdmission => "measured_context_exceeds_admission",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoundedCpuRejection {
    pub code: BoundedCpuRejectionCode,
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoundedCpuComponent {
    pub name: String,
    pub bytes: Option<u64>,
    pub certainty: RequirementCertainty,
    pub class: BoundedCpuMemoryClass,
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoundedCpuAdmissionDecision {
    pub schema_version: u32,
    pub model_fingerprint: Option<String>,
    pub outcome: BoundedCpuAdmissionOutcome,
    pub rejection: Option<BoundedCpuRejection>,
    pub policy: BoundedCpuPolicy,
    pub model_file_bytes: Option<u64>,
    pub model_payload_bytes: Option<u64>,
    pub file_backed_model_bytes: Option<u64>,
    /// Known/estimated anonymous host requirement excluding safety headroom.
    /// `None` when any required component is unknown.
    pub host_anonymous_required_bytes: Option<u64>,
    /// Sum of known anonymous components (useful even when an unknown exists).
    pub known_host_anonymous_lower_bound_bytes: u64,
    pub safety_headroom_bytes: u64,
    /// Anonymous requirement including safety headroom. `None` if unknown.
    pub host_required_with_headroom_bytes: Option<u64>,
    pub host_available_bytes: Option<u64>,
    pub os_available_bytes: Option<u64>,
    pub cgroup_limit_bytes: Option<u64>,
    pub cgroup_current_bytes: Option<u64>,
    pub cgroup_available_bytes: Option<u64>,
    pub swap_total_bytes: Option<u64>,
    pub swap_free_bytes: Option<u64>,
    pub host_remaining_after_admission_bytes: Option<u64>,
    pub components: Vec<BoundedCpuComponent>,
    pub assumptions: Vec<String>,
    pub unknowns: Vec<String>,
    pub observed_at_unix_ms: Option<u64>,
    pub observation_sequence: Option<u64>,
}

impl BoundedCpuAdmissionDecision {
    pub fn is_admitted(&self) -> bool {
        self.outcome == BoundedCpuAdmissionOutcome::Admitted && self.rejection.is_none()
    }

    /// Produce a rejected copy of an existing decision (used when post-load
    /// residency verification finds a contract violation).
    pub fn with_rejection(
        mut self,
        code: BoundedCpuRejectionCode,
        detail: impl Into<String>,
    ) -> Self {
        self.outcome = BoundedCpuAdmissionOutcome::Rejected;
        self.rejection = Some(BoundedCpuRejection {
            code,
            detail: detail.into(),
        });
        self
    }
}

impl BoundedCpuRejection {
    fn new(code: BoundedCpuRejectionCode, detail: impl Into<String>) -> Self {
        Self {
            code,
            detail: detail.into(),
        }
    }
}

fn base_decision(
    policy: &BoundedCpuPolicy,
    machine: &MachineProfile,
    requirements: &ModelRequirements,
    model: &ModelProfile,
) -> BoundedCpuAdmissionDecision {
    BoundedCpuAdmissionDecision {
        schema_version: BOUNDED_CPU_SCHEMA_VERSION,
        model_fingerprint: requirements
            .model_fingerprint
            .clone()
            .or_else(|| model.fingerprint.clone()),
        outcome: BoundedCpuAdmissionOutcome::Admitted,
        rejection: None,
        policy: policy.clone(),
        model_file_bytes: requirements.file_bytes.bytes,
        model_payload_bytes: requirements.tensor_payload_bytes.bytes,
        file_backed_model_bytes: requirements.file_bytes.bytes,
        host_anonymous_required_bytes: None,
        known_host_anonymous_lower_bound_bytes: 0,
        safety_headroom_bytes: policy.safety_headroom_bytes,
        host_required_with_headroom_bytes: None,
        host_available_bytes: None,
        os_available_bytes: machine.memory.os_available_bytes.as_ref().copied(),
        cgroup_limit_bytes: machine.memory.cgroup.limit_bytes.as_ref().copied(),
        cgroup_current_bytes: machine.memory.cgroup.current_bytes.as_ref().copied(),
        cgroup_available_bytes: None,
        swap_total_bytes: machine.memory.swap_total_bytes.as_ref().copied(),
        swap_free_bytes: machine.memory.swap_free_bytes.as_ref().copied(),
        host_remaining_after_admission_bytes: None,
        components: Vec::new(),
        assumptions: vec![
            "file-backed mmap-no-prefetch weights are treated as reclaimable page cache and excluded from anonymous host requirements; this is not a residency guarantee".to_string(),
            "bounded CPU contract requires CPU-only placement, mmap-no-prefetch, and CPU repacking disabled".to_string(),
            "unknown KV or non-KV state requirements are preserved and reject admission rather than being replaced with zero".to_string(),
            "swap is reported for diagnostics but is not counted as available anonymous host memory".to_string(),
        ],
        unknowns: Vec::new(),
        observed_at_unix_ms: crate::profiling::now_unix_ms(),
        observation_sequence: Some(machine.collection_sequence),
    }
}

fn reject(
    mut decision: BoundedCpuAdmissionDecision,
    code: BoundedCpuRejectionCode,
    detail: impl Into<String>,
) -> BoundedCpuAdmissionDecision {
    decision.outcome = BoundedCpuAdmissionOutcome::Rejected;
    decision.rejection = Some(BoundedCpuRejection::new(code, detail));
    decision
}

/// Evaluate a bounded CPU execution admission decision from current machine
/// observations, model metadata requirements and a concrete runtime plan.
///
/// This is a pure policy/admission function: it performs no allocation, load,
/// pinning or native call. The returned decision is point-in-time and must be
/// re-evaluated before later allocation boundaries (for example, context open).
pub fn evaluate_bounded_cpu_admission(
    machine: &MachineProfile,
    model: &ModelProfile,
    requirements: &ModelRequirements,
    plan: &RuntimePlan,
    policy: &BoundedCpuPolicy,
) -> BoundedCpuAdmissionDecision {
    let mut decision = base_decision(policy, machine, requirements, model);

    if let Err(error) = policy.validate() {
        return reject(decision, BoundedCpuRejectionCode::InvalidPolicy, error);
    }
    if let Err(error) = plan.validate() {
        return reject(decision, BoundedCpuRejectionCode::InvalidPlan, error);
    }
    if plan.effective.execution_mode != ExecutionMode::Cpu
        || plan.effective.gpu_layers != 0
        || plan.effective.device_id != "cpu"
    {
        return reject(
            decision,
            BoundedCpuRejectionCode::NotCpuOnly,
            format!(
                "bounded CPU contract requires execution_mode=cpu, gpu_layers=0 and device_id=cpu; plan has mode={:?}, gpu_layers={}, device_id={}",
                plan.effective.execution_mode, plan.effective.gpu_layers, plan.effective.device_id
            ),
        );
    }
    if plan.effective.load_mode != "mmap-no-prefetch" {
        return reject(
            decision,
            BoundedCpuRejectionCode::PrefetchNotDisabled,
            format!(
                "bounded CPU contract requires load_mode=mmap-no-prefetch; plan requests '{}'",
                plan.effective.load_mode
            ),
        );
    }
    if plan.effective.weight_repacking {
        return reject(
            decision,
            BoundedCpuRejectionCode::RepackEnabled,
            "bounded CPU contract requires CPU weight repacking disabled",
        );
    }
    if plan.effective.sequence_max > policy.max_sequences {
        return reject(
            decision,
            BoundedCpuRejectionCode::MultipleSequencesNotAllowed,
            format!(
                "bounded CPU contract allows at most {} sequence(s); plan requests {}",
                policy.max_sequences, plan.effective.sequence_max
            ),
        );
    }
    if plan.effective.context_tokens > policy.max_context_tokens {
        return reject(
            decision,
            BoundedCpuRejectionCode::ContextLimitExceeded,
            format!(
                "bounded CPU contract allows at most {} context tokens; plan requests {}",
                policy.max_context_tokens, plan.effective.context_tokens
            ),
        );
    }

    let kv_type_k = match KvCacheType::parse(&plan.effective.kv_type_k) {
        Ok(value) => value,
        Err(error) => {
            return reject(
                decision,
                BoundedCpuRejectionCode::InvalidKvConfiguration,
                format!("invalid K cache type: {error}"),
            )
        }
    };
    let kv_type_v = match KvCacheType::parse(&plan.effective.kv_type_v) {
        Ok(value) => value,
        Err(error) => {
            return reject(
                decision,
                BoundedCpuRejectionCode::InvalidKvConfiguration,
                format!("invalid V cache type: {error}"),
            )
        }
    };
    let mut requirements = requirements.clone();
    if let Err(error) = requirements.apply_kv_cache_types(kv_type_k, kv_type_v) {
        return reject(
            decision,
            BoundedCpuRejectionCode::InvalidKvConfiguration,
            format!("KV cache accounting failed: {error}"),
        );
    }

    let estimate = estimate_memory(model, &requirements, 0, false, 1);
    let mut components = Vec::new();

    let mut push_component = |name: &str,
                              bytes: Option<u64>,
                              certainty: RequirementCertainty,
                              class: BoundedCpuMemoryClass,
                              detail: String| {
        if class == BoundedCpuMemoryClass::Unknown || certainty == RequirementCertainty::Unknown {
            decision.unknowns.push(format!("{name}: {detail}"));
        }
        components.push(BoundedCpuComponent {
            name: name.to_string(),
            bytes,
            certainty,
            class,
            detail,
        });
    };

    let file_certainty = requirements.file_bytes.certainty;
    let file_class = if file_certainty == RequirementCertainty::Unknown
        || requirements.file_bytes.bytes.is_none()
    {
        BoundedCpuMemoryClass::Unknown
    } else {
        BoundedCpuMemoryClass::FileBackedModel
    };
    push_component(
        "model-file",
        requirements.file_bytes.bytes,
        file_certainty,
        file_class,
        "GGUF file mapping; file-backed pages are reclaimable and excluded from anonymous host requirement".to_string(),
    );

    let payload_certainty = requirements.tensor_payload_bytes.certainty;
    let payload_class = if payload_certainty == RequirementCertainty::Unknown
        || requirements.tensor_payload_bytes.bytes.is_none()
    {
        BoundedCpuMemoryClass::Unknown
    } else {
        BoundedCpuMemoryClass::FileBackedModel
    };
    push_component(
        "model-payload",
        requirements.tensor_payload_bytes.bytes,
        payload_certainty,
        payload_class,
        "GGUF tensor payload inside the file mapping; not added to anonymous host requirement"
            .to_string(),
    );

    let kv_certainty = requirements.kv_cache_bytes.certainty;
    let kv_class = if kv_certainty == RequirementCertainty::Unknown
        || requirements.kv_cache_bytes.bytes.is_none()
    {
        BoundedCpuMemoryClass::Unknown
    } else {
        BoundedCpuMemoryClass::HostAnonymous
    };
    let kv_detail = requirements
        .kv_cache_bytes
        .detail
        .clone()
        .unwrap_or_else(|| requirements.kv_cache_bytes.provenance.clone());
    if let Some(breakdown) = requirements.state_breakdown.as_ref() {
        push_component(
            "kv-cache",
            Some(breakdown.attention_kv_bytes),
            kv_certainty,
            BoundedCpuMemoryClass::HostAnonymous,
            "attention KV cache component of architecture-derived hybrid state estimate; source-derived, not a native measured allocation".to_string(),
        );
        push_component(
            "indexer-cache",
            Some(breakdown.indexer_cache_bytes),
            kv_certainty,
            BoundedCpuMemoryClass::HostAnonymous,
            "indexer key-cache component of architecture-derived hybrid state estimate; source-derived, not a native measured allocation".to_string(),
        );
        push_component(
            "non-kv-state:ssm",
            Some(breakdown.recurrent_state_bytes),
            kv_certainty,
            BoundedCpuMemoryClass::HostAnonymous,
            "recurrent/SSM F32 state component of architecture-derived hybrid state estimate; source-derived, not a native measured allocation".to_string(),
        );
        decision.assumptions.push(
            "hybrid state components are derived from GGUF metadata and the adopted native layout; native context memory breakdown verification remains required after context creation"
                .to_string(),
        );
    } else {
        push_component(
            "kv-cache",
            requirements.kv_cache_bytes.bytes,
            kv_certainty,
            kv_class,
            kv_detail,
        );
    }

    if let Some(architecture) = requirements.architecture_info.as_ref() {
        for state in &architecture.non_kv_state {
            if requirements.state_breakdown.is_some()
                && matches!(state.kind.as_str(), "ssm" | "indexer")
            {
                continue;
            }
            push_component(
                &format!("non-kv-state:{}", state.kind),
                None,
                RequirementCertainty::Unknown,
                BoundedCpuMemoryClass::Unknown,
                format!(
                    "non-KV state '{}' metadata is present but its byte layout/size is not established",
                    state.kind
                ),
            );
        }
    }

    push_component(
        "compute-buffers",
        Some(estimate.compute_bytes),
        RequirementCertainty::Estimated,
        BoundedCpuMemoryClass::HostAnonymous,
        "conservative planning estimate for native compute/graph buffers; not a measured allocation".to_string(),
    );
    push_component(
        "runtime-overhead",
        Some(estimate.runtime_overhead_bytes),
        RequirementCertainty::Estimated,
        BoundedCpuMemoryClass::HostAnonymous,
        "conservative planning allowance for backend/context/runtime buffers; not measured"
            .to_string(),
    );
    push_component(
        "safety-headroom",
        Some(policy.safety_headroom_bytes),
        RequirementCertainty::Estimated,
        BoundedCpuMemoryClass::HostHeadroom,
        "policy safety headroom kept free in available host memory".to_string(),
    );

    for note in &requirements.unknown_requirements {
        if !decision.unknowns.contains(note) {
            decision.unknowns.push(note.clone());
        }
    }

    let known_anonymous: u64 = components
        .iter()
        .filter(|component| component.class == BoundedCpuMemoryClass::HostAnonymous)
        .filter_map(|component| component.bytes)
        .fold(0u64, u64::saturating_add);
    let known_headroom: u64 = components
        .iter()
        .filter(|component| component.class == BoundedCpuMemoryClass::HostHeadroom)
        .filter_map(|component| component.bytes)
        .fold(0u64, u64::saturating_add);
    let has_unknown_required = components
        .iter()
        .any(|component| component.class == BoundedCpuMemoryClass::Unknown)
        || requirements.kv_cache_bytes.certainty == RequirementCertainty::Unknown
        || !requirements.unknown_requirements.is_empty();
    let known_total = known_anonymous.saturating_add(known_headroom);

    decision.known_host_anonymous_lower_bound_bytes = known_anonymous;
    decision.host_anonymous_required_bytes = if has_unknown_required {
        None
    } else {
        Some(known_anonymous)
    };
    decision.host_required_with_headroom_bytes = if has_unknown_required {
        None
    } else {
        Some(known_total)
    };

    let os_available = machine.memory.os_available_bytes.as_ref().copied();
    let cgroup_limit = machine.memory.cgroup.limit_bytes.as_ref().copied();
    let cgroup_current = machine.memory.cgroup.current_bytes.as_ref().copied();
    let cgroup_usage_unknown = cgroup_limit.is_some() && cgroup_current.is_none();
    let cgroup_available = match (cgroup_limit, cgroup_current) {
        (Some(limit), Some(current)) => Some(limit.saturating_sub(current)),
        _ => None,
    };
    let host_available = if cgroup_usage_unknown {
        None
    } else {
        match (os_available, cgroup_available) {
            (Some(os), Some(cgroup)) => Some(os.min(cgroup)),
            (Some(os), None) => Some(os),
            (None, Some(cgroup)) => Some(cgroup),
            (None, None) => None,
        }
    };
    decision.cgroup_available_bytes = cgroup_available;
    decision.host_available_bytes = host_available;
    decision.components = components;
    if cgroup_usage_unknown {
        decision.unknowns.push(
            "cgroup memory limit is present but current cgroup usage is unavailable; effective host headroom cannot be bounded"
                .to_string(),
        );
    }
    if let Some(available) = host_available {
        if let Some(required) = decision.host_required_with_headroom_bytes {
            decision.host_remaining_after_admission_bytes =
                Some(available.saturating_sub(required));
        }
    }

    if has_unknown_required {
        let detail = format!(
            "required host resources are unknown ({})",
            decision.unknowns.join("; ")
        );
        return reject(
            decision,
            BoundedCpuRejectionCode::RequiredResourcesUnknown,
            detail,
        );
    }

    match host_available {
        None => reject(
            decision,
            BoundedCpuRejectionCode::HostMemoryUnavailable,
            if cgroup_usage_unknown {
                "cgroup memory limit is known but current usage is unavailable".to_string()
            } else {
                "available host memory is unknown (OS MemAvailable and cgroup headroom unavailable)"
                    .to_string()
            },
        ),
        Some(available) => {
            let required = decision
                .host_required_with_headroom_bytes
                .unwrap_or(known_total);
            if required > available {
                return reject(
                    decision,
                    BoundedCpuRejectionCode::InsufficientHostMemory,
                    format!(
                        "bounded CPU requirement {} bytes (anonymous + {} byte headroom) exceeds available host memory {} bytes",
                        required, policy.safety_headroom_bytes, available
                    ),
                );
            }
            let limit = available
                .saturating_mul(u64::from(policy.max_host_utilization_bps))
                .checked_div(10_000)
                .unwrap_or(0);
            if required > limit {
                return reject(
                    decision,
                    BoundedCpuRejectionCode::HostUtilizationExceeded,
                    format!(
                        "bounded CPU requirement {} bytes exceeds {} bps of available host memory ({} bytes; limit {} bytes)",
                        required, policy.max_host_utilization_bps, available, limit
                    ),
                );
            }
            decision
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoundedCpuResidencyReport {
    pub schema_version: u32,
    pub tensor_count: usize,
    pub host_tensor_count: usize,
    pub non_host_tensor_count: usize,
    pub file_backed_tensor_count: usize,
    pub non_file_backed_tensor_count: usize,
    pub model_tensor_bytes: u64,
    pub file_backed_tensor_bytes: u64,
    pub non_file_backed_tensor_bytes: u64,
    pub file_backed_verified: bool,
    pub host_only_verified: bool,
    /// Observed host-resident context bytes from native context breakdown.
    pub observed_host_context_bytes: Option<u64>,
    /// Observed host-resident compute bytes from native context breakdown.
    pub observed_host_compute_bytes: Option<u64>,
    /// Whether observed context+compute bytes remained within the admitted
    /// anonymous requirement (excluding safety headroom).
    pub observed_context_within_admission: Option<bool>,
    pub post_context_sampled_at_unix_ms: Option<u64>,
    pub detail: Vec<String>,
}

impl BoundedCpuResidencyReport {
    pub fn is_verified(&self) -> bool {
        self.tensor_count > 0 && self.file_backed_verified && self.host_only_verified
    }
}

/// Verify that a loaded model reports all tensors host-resident and file-backed.
///
/// This checks native tensor-storage ownership facts only; it does not claim
/// that all pages are resident in RAM or that page faults cannot occur.
pub fn verify_bounded_cpu_tensor_residency(
    tensors: &[forge_core::TensorStorageInfo],
) -> BoundedCpuResidencyReport {
    let mut report = BoundedCpuResidencyReport {
        schema_version: BOUNDED_CPU_SCHEMA_VERSION,
        tensor_count: tensors.len(),
        host_tensor_count: 0,
        non_host_tensor_count: 0,
        file_backed_tensor_count: 0,
        non_file_backed_tensor_count: 0,
        model_tensor_bytes: 0,
        file_backed_tensor_bytes: 0,
        non_file_backed_tensor_bytes: 0,
        file_backed_verified: false,
        host_only_verified: false,
        observed_host_context_bytes: None,
        observed_host_compute_bytes: None,
        observed_context_within_admission: None,
        post_context_sampled_at_unix_ms: None,
        detail: Vec::new(),
    };
    for tensor in tensors {
        report.model_tensor_bytes = report
            .model_tensor_bytes
            .saturating_add(tensor.tensor_bytes);
        if tensor.is_host {
            report.host_tensor_count += 1;
        } else {
            report.non_host_tensor_count += 1;
        }
        if tensor.file_backed {
            report.file_backed_tensor_count += 1;
            report.file_backed_tensor_bytes = report
                .file_backed_tensor_bytes
                .saturating_add(tensor.tensor_bytes);
        } else {
            report.non_file_backed_tensor_count += 1;
            report.non_file_backed_tensor_bytes = report
                .non_file_backed_tensor_bytes
                .saturating_add(tensor.tensor_bytes);
        }
    }
    report.host_only_verified = report.tensor_count > 0 && report.non_host_tensor_count == 0;
    report.file_backed_verified =
        report.tensor_count > 0 && report.non_file_backed_tensor_count == 0;
    report.detail.push(format!(
        "tensors={} host={} non_host={} file_backed={} non_file_backed={} model_bytes={} file_backed_bytes={} non_file_backed_bytes={}",
        report.tensor_count,
        report.host_tensor_count,
        report.non_host_tensor_count,
        report.file_backed_tensor_count,
        report.non_file_backed_tensor_count,
        report.model_tensor_bytes,
        report.file_backed_tensor_bytes,
        report.non_file_backed_tensor_bytes
    ));
    if report.tensor_count == 0 {
        report.detail.push(
            "native tensor storage returned no tensors; file-backed residency is unverified"
                .to_string(),
        );
    }
    if report.non_host_tensor_count > 0 {
        report.detail.push(
            "one or more model tensors are not host-resident; bounded CPU requires CPU-only placement"
                .to_string(),
        );
    }
    if report.non_file_backed_tensor_count > 0 {
        report.detail.push(
            "one or more model tensors are not file-backed; bounded CPU requires mmap-no-prefetch without repacking"
                .to_string(),
        );
    }
    report
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::machine_profile::{collect_machine_profile, MachineProfileConfig};
    use crate::model_architecture::ArchitectureKind;
    use crate::model_requirements::RequirementBytes;
    use crate::runtime_plan::{CustomRuntimeRequest, RuntimeProfileKind};

    fn model_profile(file_bytes: u64, payload_bytes: u64) -> ModelProfile {
        ModelProfile {
            schema_version: 4,
            fingerprint: Some("fnv:test".to_string()),
            path: None,
            architecture: Some("llama".to_string()),
            kind: ArchitectureKind::Dense,
            parameters: Some(1),
            file_bytes,
            tensor_payload_bytes: Some(payload_bytes),
            tensor_count: 1,
            layer_count: Some(2),
            embedding_length: Some(64),
            head_count: Some(4),
            head_count_kv: Some(2),
            head_count_kv_per_layer: None,
            head_count_per_layer: None,
            key_length: None,
            value_length: None,
            sliding_window: None,
            non_kv_state: Vec::new(),
            context_max: Some(1024),
            vocab_size: Some(100),
            tokenizer_model: Some("gpt2".to_string()),
            expert_count: None,
            expert_used_count: None,
            quantization: Some("q4".to_string()),
            quantization_mix: Vec::new(),
            legacy_execution_supported: true,
            forgecore_execution_supported: true,
            unsupported_tensor_formats: Vec::new(),
            routed_expert_bytes: None,
            estimated_active_weight_bytes: None,
            notes: Vec::new(),
        }
    }

    fn architecture(known_kv: bool) -> crate::model_architecture::ModelArchitecture {
        crate::model_architecture::ModelArchitecture {
            kind: ArchitectureKind::Dense,
            architecture: Some("llama".to_string()),
            layer_count: Some(2),
            nextn_predict_layers: None,
            head_count: Some(4),
            head_count_kv: known_kv.then_some(2),
            head_count_kv_per_layer: (!known_kv).then_some(vec![1, 0]),
            head_count_per_layer: None,
            key_length: Some(32),
            value_length: Some(32),
            sliding_window: None,
            non_kv_state: Vec::new(),
            embedding_length: Some(64),
            context_max: Some(1024),
            expert_count: None,
            expert_used_count: None,
            routed_expert_fraction_bps: None,
            provenance: "test metadata".to_string(),
            notes: Vec::new(),
            limitations: Vec::new(),
        }
    }

    fn requirements(context_tokens: u32, known_kv: bool) -> ModelRequirements {
        let kv = if known_kv {
            RequirementBytes::estimated(1_000, "test KV")
        } else {
            RequirementBytes::unknown("KV unknown for test")
        };
        ModelRequirements {
            schema_version: crate::model_requirements::MODEL_REQUIREMENTS_SCHEMA_VERSION,
            model_fingerprint: Some("fnv:test".to_string()),
            model_name: Some("test".to_string()),
            architecture: Some("llama".to_string()),
            architecture_info: Some(architecture(known_kv)),
            quantization: Some("q4".to_string()),
            tensor_count: 1,
            file_bytes: RequirementBytes::exact(10_000, "test file"),
            tensor_payload_bytes: RequirementBytes::exact(9_000, "test payload"),
            fully_resident_weight_bytes: RequirementBytes::estimated(9_000, "test resident"),
            kv_cache_bytes: kv,
            state_breakdown: None,
            context_tokens,
            batch_tokens: 1,
            model_max_context_tokens: Some(1024),
            resident_weights_plus_kv_bytes: RequirementBytes::unknown("test sum"),
            mapped_weights_plus_kv_bytes: RequirementBytes::unknown("test sum"),
            unknown_requirements: Vec::new(),
            assumptions: Vec::new(),
        }
    }

    fn machine(
        available: u64,
        cgroup_limit: Option<u64>,
        cgroup_current: Option<u64>,
    ) -> MachineProfile {
        let mut machine = collect_machine_profile(&MachineProfileConfig::default());
        machine.memory.os_available_bytes = crate::machine_profile::Observed::known(
            available,
            crate::machine_profile::Provenance::OperatingSystem,
            crate::machine_profile::Freshness::Dynamic,
            1,
        );
        machine.memory.cgroup.limit_bytes = match cgroup_limit {
            Some(value) => crate::machine_profile::Observed::known(
                value,
                crate::machine_profile::Provenance::OperatingSystem,
                crate::machine_profile::Freshness::Dynamic,
                1,
            ),
            None => crate::machine_profile::Observed::unavailable("none", 1),
        };
        machine.memory.cgroup.current_bytes = match cgroup_current {
            Some(value) => crate::machine_profile::Observed::known(
                value,
                crate::machine_profile::Provenance::OperatingSystem,
                crate::machine_profile::Freshness::Dynamic,
                1,
            ),
            None => crate::machine_profile::Observed::unavailable("none", 1),
        };
        machine
    }

    fn bounded_plan(requirements: &ModelRequirements, machine: &MachineProfile) -> RuntimePlan {
        bounded_plan_with_context(requirements, machine, 128)
    }

    fn bounded_plan_with_context(
        requirements: &ModelRequirements,
        machine: &MachineProfile,
        context_tokens: u32,
    ) -> RuntimePlan {
        RuntimePlan::resolve_bounded_cpu(
            machine,
            requirements,
            "/not/loaded.gguf",
            &BoundedCpuRequest {
                context_tokens,
                batch_tokens: 1,
                ubatch_tokens: Some(1),
                threads: 2,
                kv_type_k: Some(KvCacheType::F16),
                kv_type_v: Some(KvCacheType::F16),
            },
        )
        .expect("plan")
    }

    fn effective_config(
        requested_context: u32,
        requested_sequences: u32,
        effective_context: u32,
        effective_context_per_sequence: u32,
        effective_sequences: u32,
        effective_batch: u32,
        effective_ubatch: u32,
    ) -> BoundedCpuEffectiveConfiguration {
        BoundedCpuEffectiveConfiguration {
            requested_context_tokens: requested_context,
            requested_sequence_max: requested_sequences,
            effective_context_tokens: effective_context,
            effective_context_tokens_per_sequence: effective_context_per_sequence,
            effective_sequence_max: effective_sequences,
            effective_batch_tokens: effective_batch,
            effective_ubatch_tokens: effective_ubatch,
        }
    }

    #[test]
    fn admitted_plan_excludes_file_backed_weights_and_includes_non_model_reserve() {
        let requirement = requirements(128, true);
        let model = model_profile(10_000, 9_000);
        let machine = machine(8 * 1024 * 1024 * 1024, None, None);
        let plan = bounded_plan(&requirement, &machine);
        let decision = evaluate_bounded_cpu_admission(
            &machine,
            &model,
            &requirement,
            &plan,
            &BoundedCpuPolicy::default(),
        );
        assert!(decision.is_admitted(), "{decision:?}");
        assert_eq!(decision.file_backed_model_bytes, Some(10_000));
        assert_eq!(
            decision.host_anonymous_required_bytes,
            Some(decision.known_host_anonymous_lower_bound_bytes)
        );
        assert!(decision.host_anonymous_required_bytes.unwrap() >= 768 * 1024 * 1024);
        assert!(
            decision.host_required_with_headroom_bytes.unwrap()
                >= decision.host_anonymous_required_bytes.unwrap()
                    + BOUNDED_CPU_DEFAULT_HEADROOM_BYTES
        );
        assert!(decision
            .components
            .iter()
            .any(|component| component.name == "model-file"
                && component.class == BoundedCpuMemoryClass::FileBackedModel));
        // File-backed model bytes must not be added to anonymous requirement.
        assert!(decision.host_anonymous_required_bytes.unwrap() < 1_000_000_000);
    }

    #[test]
    fn unknown_kv_or_non_kv_state_is_rejected_not_zeroed() {
        let requirement = requirements(128, false);
        let model = model_profile(10_000, 9_000);
        let machine = machine(8 * 1024 * 1024 * 1024, None, None);
        let plan = bounded_plan(&requirement, &machine);
        let decision = evaluate_bounded_cpu_admission(
            &machine,
            &model,
            &requirement,
            &plan,
            &BoundedCpuPolicy::default(),
        );
        assert!(!decision.is_admitted());
        assert_eq!(
            decision.rejection.unwrap().code,
            BoundedCpuRejectionCode::RequiredResourcesUnknown
        );
        assert_eq!(decision.host_anonymous_required_bytes, None);
        assert!(decision.unknowns.iter().any(|note| note.contains("KV")));

        let mut with_non_kv = requirements(128, true);
        with_non_kv
            .architecture_info
            .as_mut()
            .unwrap()
            .non_kv_state
            .push(crate::model_architecture::NonKvStateMetadata {
                kind: "ssm".to_string(),
                parameters: std::collections::BTreeMap::new(),
            });
        let decision = evaluate_bounded_cpu_admission(
            &machine,
            &model,
            &with_non_kv,
            &bounded_plan(&with_non_kv, &machine),
            &BoundedCpuPolicy::default(),
        );
        assert_eq!(
            decision.rejection.unwrap().code,
            BoundedCpuRejectionCode::RequiredResourcesUnknown
        );
        assert!(decision
            .unknowns
            .iter()
            .any(|note| note.contains("non-kv-state:ssm")));
    }

    #[test]
    fn non_bounded_plan_env_contract_is_rejected() {
        let requirement = requirements(128, true);
        let model = model_profile(10_000, 9_000);
        let machine = machine(8 * 1024 * 1024 * 1024, None, None);
        let plan = RuntimePlan::resolve(
            &machine,
            &requirement,
            "/not/loaded.gguf",
            RuntimeProfileKind::Balanced,
            &CustomRuntimeRequest::default(),
        )
        .unwrap();
        let decision = evaluate_bounded_cpu_admission(
            &machine,
            &model,
            &requirement,
            &plan,
            &BoundedCpuPolicy::default(),
        );
        let code = decision.rejection.unwrap().code;
        assert!(matches!(
            code,
            BoundedCpuRejectionCode::PrefetchNotDisabled | BoundedCpuRejectionCode::RepackEnabled
        ));
    }

    #[test]
    fn insufficient_host_memory_and_utilization_are_typed_rejections() {
        let requirement = requirements(128, true);
        let model = model_profile(10_000, 9_000);
        let plan_machine = machine(8 * 1024 * 1024 * 1024, None, None);
        let plan = bounded_plan(&requirement, &plan_machine);
        let low = machine(600 * 1024 * 1024, None, None);
        let decision = evaluate_bounded_cpu_admission(
            &low,
            &model,
            &requirement,
            &plan,
            &BoundedCpuPolicy::default(),
        );
        assert_eq!(
            decision.rejection.unwrap().code,
            BoundedCpuRejectionCode::InsufficientHostMemory
        );

        let tight = machine(1150 * 1024 * 1024, None, None);
        let decision = evaluate_bounded_cpu_admission(
            &tight,
            &model,
            &requirement,
            &plan,
            &BoundedCpuPolicy::default(),
        );
        assert_eq!(
            decision.rejection.unwrap().code,
            BoundedCpuRejectionCode::HostUtilizationExceeded
        );
    }

    #[test]
    fn cgroup_headroom_participates_and_unknown_cgroup_usage_fails_closed() {
        let requirement = requirements(128, true);
        let model = model_profile(10_000, 9_000);
        let plan_machine = machine(8 * 1024 * 1024 * 1024, None, None);
        let plan = bounded_plan(&requirement, &plan_machine);
        let cgroup_low = machine(
            8 * 1024 * 1024 * 1024,
            Some(1024 * 1024 * 1024),
            Some(600 * 1024 * 1024),
        );
        let decision = evaluate_bounded_cpu_admission(
            &cgroup_low,
            &model,
            &requirement,
            &plan,
            &BoundedCpuPolicy::default(),
        );
        assert_eq!(decision.host_available_bytes, Some(424 * 1024 * 1024));
        assert_eq!(
            decision.rejection.unwrap().code,
            BoundedCpuRejectionCode::InsufficientHostMemory
        );

        let unknown_cgroup = machine(8 * 1024 * 1024 * 1024, Some(4 * 1024 * 1024 * 1024), None);
        let decision = evaluate_bounded_cpu_admission(
            &unknown_cgroup,
            &model,
            &requirement,
            &plan,
            &BoundedCpuPolicy::default(),
        );
        assert_eq!(
            decision.rejection.unwrap().code,
            BoundedCpuRejectionCode::HostMemoryUnavailable
        );
    }

    #[test]
    fn effective_context_padding_cannot_bypass_policy() {
        let policy = BoundedCpuPolicy {
            max_context_tokens: 128,
            ..BoundedCpuPolicy::default()
        };
        let padded = effective_config(64, 1, 256, 256, 1, 16, 16);
        let rejection = validate_bounded_cpu_effective_configuration(&policy, &padded).unwrap_err();
        assert_eq!(
            rejection.code,
            BoundedCpuRejectionCode::ContextLimitExceeded
        );
        assert!(rejection.detail.contains("effective n_ctx=256"));
        assert!(rejection.detail.contains("effective n_ctx_seq=256"));
        assert!(rejection.detail.contains("requested context 64"));
        assert!(rejection.detail.contains("at most 128"));

        let boundary = effective_config(64, 1, 128, 128, 1, 16, 16);
        assert!(validate_bounded_cpu_effective_configuration(&policy, &boundary).is_ok());

        let default_policy = BoundedCpuPolicy::default();
        let padded_within_default = effective_config(64, 1, 256, 256, 1, 16, 16);
        assert!(validate_bounded_cpu_effective_configuration(
            &default_policy,
            &padded_within_default
        )
        .is_ok());
    }

    #[test]
    fn effective_sequence_configuration_cannot_exceed_policy() {
        let policy = BoundedCpuPolicy {
            max_context_tokens: 4_096,
            max_sequences: 1,
            ..BoundedCpuPolicy::default()
        };
        let scaled = effective_config(64, 1, 512, 256, 2, 16, 16);
        let rejection = validate_bounded_cpu_effective_configuration(&policy, &scaled).unwrap_err();
        assert_eq!(
            rejection.code,
            BoundedCpuRejectionCode::MultipleSequencesNotAllowed
        );
        assert!(rejection.detail.contains("effective n_seq_max=2"));
        assert!(rejection.detail.contains("requested sequence count 1"));
        assert!(rejection.detail.contains("at most 1 sequence"));

        let allowed = BoundedCpuPolicy {
            max_context_tokens: 4_096,
            max_sequences: 2,
            ..BoundedCpuPolicy::default()
        };
        assert!(validate_bounded_cpu_effective_configuration(&allowed, &scaled).is_ok());
    }

    #[test]
    fn effective_invalid_or_inconsistent_limits_fail_closed_as_invalid_plan() {
        let policy = BoundedCpuPolicy::default();
        for invalid in [
            effective_config(64, 1, 0, 256, 1, 16, 16),
            effective_config(64, 1, 256, 0, 1, 16, 16),
            effective_config(64, 1, 256, 256, 0, 16, 16),
            effective_config(64, 1, 256, 256, 1, 0, 16),
            effective_config(64, 1, 256, 256, 1, 16, 0),
            effective_config(64, 1, 256, 257, 1, 16, 16),
            effective_config(64, 1, 256, 256, 1, 257, 16),
            effective_config(64, 1, 256, 256, 1, 16, 17),
        ] {
            let rejection =
                validate_bounded_cpu_effective_configuration(&policy, &invalid).unwrap_err();
            assert_eq!(rejection.code, BoundedCpuRejectionCode::InvalidPlan);
        }
    }

    #[test]
    fn post_normalization_requirements_are_re_admitted_or_rejected_safely() {
        let requirement = requirements(256, true);
        let model = model_profile(10_000, 9_000);
        let generous = machine(8 * 1024 * 1024 * 1024, None, None);
        let plan = bounded_plan_with_context(&requirement, &generous, 256);
        let policy = BoundedCpuPolicy::default();
        let requested =
            evaluate_bounded_cpu_admission(&generous, &model, &requirement, &plan, &policy);
        assert!(requested.is_admitted(), "{requested:?}");

        let effective_requirement =
            effective_bounded_cpu_requirements(&requirement, 512, 1).unwrap();
        assert_eq!(effective_requirement.context_tokens, 512);
        let effective = evaluate_bounded_cpu_admission(
            &generous,
            &model,
            &effective_requirement,
            &plan,
            &policy,
        );
        assert!(effective.is_admitted(), "{effective:?}");
        let kv_component = |decision: &BoundedCpuAdmissionDecision| {
            decision
                .components
                .iter()
                .find(|component| component.name == "kv-cache")
                .and_then(|component| component.bytes)
                .unwrap()
        };
        assert!(kv_component(&effective) > kv_component(&requested));
        assert!(
            effective.host_anonymous_required_bytes.unwrap()
                > requested.host_anonymous_required_bytes.unwrap()
        );

        let requested_required_with_headroom = requested.host_required_with_headroom_bytes.unwrap();
        let tight = machine(requested_required_with_headroom, None, None);
        let full_utilization_policy = BoundedCpuPolicy {
            max_host_utilization_bps: 10_000,
            ..BoundedCpuPolicy::default()
        };
        let requested_tight = evaluate_bounded_cpu_admission(
            &tight,
            &model,
            &requirement,
            &plan,
            &full_utilization_policy,
        );
        assert!(requested_tight.is_admitted(), "{requested_tight:?}");
        let effective_tight = evaluate_bounded_cpu_admission(
            &tight,
            &model,
            &effective_requirement,
            &plan,
            &full_utilization_policy,
        );
        assert!(!effective_tight.is_admitted());
        assert_eq!(
            effective_tight.rejection.unwrap().code,
            BoundedCpuRejectionCode::InsufficientHostMemory
        );

        let rejection = effective_bounded_cpu_requirements(&requirement, 0, 1).unwrap_err();
        assert_eq!(rejection.code, BoundedCpuRejectionCode::InvalidPlan);
    }

    #[test]
    fn tensor_residency_requires_host_and_file_backed_tensors() {
        let tensor = |name: &str, is_host: bool, file_backed: bool, bytes: u64| {
            forge_core::TensorStorageInfo {
                name: name.to_string(),
                buffer_type: "CPU".to_string(),
                device_name: "CPU".to_string(),
                type_name: "F32".to_string(),
                layer: None,
                buffer_index: 0,
                is_host,
                file_backed,
                tensor_bytes: bytes,
                tensor_offset: Some(0),
                buffer_bytes: bytes,
            }
        };
        let verified = verify_bounded_cpu_tensor_residency(&[
            tensor("a", true, true, 100),
            tensor("b", true, true, 200),
        ]);
        assert!(verified.is_verified());
        assert_eq!(verified.file_backed_tensor_bytes, 300);

        let non_file_backed = verify_bounded_cpu_tensor_residency(&[
            tensor("a", true, true, 100),
            tensor("b", true, false, 200),
        ]);
        assert!(!non_file_backed.is_verified());
        assert_eq!(non_file_backed.non_file_backed_tensor_bytes, 200);

        let non_host = verify_bounded_cpu_tensor_residency(&[tensor("a", false, true, 100)]);
        assert!(!non_host.is_verified());
        assert!(!non_host.host_only_verified);

        let empty = verify_bounded_cpu_tensor_residency(&[]);
        assert!(!empty.is_verified());
    }

    #[test]
    fn hybrid_state_breakdown_admits_without_unknown_requirement() {
        use ramforge_core::types::{ArrayValue, GgufValueType};
        use ramforge_core::{GgmlType, GgufModel, MetadataValue, TensorDescriptor};

        fn u64_array(values: &[u64]) -> MetadataValue {
            MetadataValue::Array(ArrayValue {
                element_type: GgufValueType::UInt64,
                values: values
                    .iter()
                    .map(|value| MetadataValue::UInt64(*value))
                    .collect(),
            })
        }

        let mut metadata = std::collections::BTreeMap::new();
        metadata.insert(
            "general.architecture".to_string(),
            MetadataValue::String("nemochonk".to_string()),
        );
        metadata.insert(
            "nemochonk.block_count".to_string(),
            MetadataValue::UInt64(40),
        );
        metadata.insert(
            "nemochonk.context_length".to_string(),
            MetadataValue::UInt64(1_048_576),
        );
        metadata.insert(
            "nemochonk.embedding_length".to_string(),
            MetadataValue::UInt64(3072),
        );
        metadata.insert(
            "nemochonk.attention.head_count".to_string(),
            MetadataValue::UInt64(16),
        );
        let mut head_count_kv = vec![0u64; 40];
        for layer in [3usize, 7, 12, 17, 22, 27, 32, 36] {
            head_count_kv[layer] = 1;
        }
        metadata.insert(
            "nemochonk.attention.head_count_kv".to_string(),
            u64_array(&head_count_kv),
        );
        metadata.insert(
            "nemochonk.attention.key_length".to_string(),
            MetadataValue::UInt64(256),
        );
        metadata.insert(
            "nemochonk.attention.value_length".to_string(),
            MetadataValue::UInt64(256),
        );
        for (key, value) in [
            ("nemochonk.ssm.conv_kernel", 4u64),
            ("nemochonk.ssm.group_count", 24),
            ("nemochonk.ssm.inner_size", 1536),
            ("nemochonk.ssm.state_size", 128),
            ("nemochonk.ssm.time_step_rank", 24),
            ("nemochonk.attention.indexer.head_count", 4),
            ("nemochonk.attention.indexer.key_length", 128),
            ("nemochonk.attention.indexer.top_k", 2048),
        ] {
            metadata.insert(key.to_string(), MetadataValue::UInt64(value));
        }
        let gguf = GgufModel {
            path: std::path::PathBuf::from("/models/synthetic-nemochonk.gguf"),
            file_size: 4096,
            version: 3,
            metadata,
            tensors: vec![TensorDescriptor {
                name: "a".to_string(),
                dimensions: vec![16, 16],
                ggml_type: GgmlType::F16,
                offset: 0,
                file_offset: 0,
                byte_length: Some(100),
                num_elements: 256,
            }],
            alignment: 32,
            data_start_offset: 0,
        };
        let requirements = crate::model_requirements::model_requirements(
            &gguf,
            crate::model_requirements::ModelRequirementConfig {
                context_tokens: 64,
                batch_tokens: 1,
                kv_bytes_per_element: 2,
            },
        );
        assert!(requirements.unknown_requirements.is_empty());
        let model = crate::profiling::model_profile(&gguf);
        let machine = machine(8 * 1024 * 1024 * 1024, None, None);
        let plan = bounded_plan_with_context(&requirements, &machine, 64);
        let decision = evaluate_bounded_cpu_admission(
            &machine,
            &model,
            &requirements,
            &plan,
            &BoundedCpuPolicy::default(),
        );
        assert!(decision.is_admitted(), "{decision:?}");
        assert!(decision.unknowns.is_empty());
        assert!(!decision
            .components
            .iter()
            .any(|component| component.class == BoundedCpuMemoryClass::Unknown));
        let component = |name: &str| {
            decision
                .components
                .iter()
                .find(|component| component.name == name)
                .unwrap_or_else(|| panic!("missing component {name}"))
        };
        assert_eq!(component("kv-cache").bytes, Some(2_097_152));
        assert_eq!(component("indexer-cache").bytes, Some(524_288));
        assert_eq!(component("non-kv-state:ssm").bytes, Some(56_819_712));
        assert!(decision.host_anonymous_required_bytes.unwrap() >= 59_441_152);
    }
}
