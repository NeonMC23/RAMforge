//! Narrowly scoped N3 first-inference experiment activation, observation and
//! reporting. This module does not make NemoChonk generally executable: it
//! validates an explicit target-scoped authorization and executes only the
//! bounded CPU-only experiment envelope requested by the user.

use std::sync::atomic::{AtomicBool, Ordering};

use serde::{Deserialize, Serialize};

use crate::bounded_cpu::{
    BoundedCpuAdmissionDecision, BoundedCpuPolicy, BoundedCpuResidencyReport,
};
use crate::forgecore::ForgeCoreTokenizerInfo;
use crate::inference_service::{
    BoundedCpuServiceContract, GenerationOptions, GenerationReport, InferenceService,
    ServiceCapabilities, ServiceState, ServiceStatus, ServiceUnloadReport, TokenGenerationOptions,
};
use crate::memory_intel::RuntimeMemoryObservation;
use crate::page_residency::MappingResidency;
use crate::runtime_plan::RuntimePlan;

pub const N3_EXPERIMENT_SCHEMA_VERSION: u32 = 1;
pub const N3_TARGET_ARCHITECTURE: &str = "nemochonk";
pub const N3_TARGET_MODEL_FINGERPRINT: &str = "fnv1a64:55398542d5526abb:size=53382844864";
pub const N3_MAX_GENERATED_TOKENS: u32 = 2;
pub const N3_MAX_PROMPT_TOKENS: u32 = 8;
pub const N3_REQUIRED_CONTEXT_TOKENS: u32 = 64;
pub const N3_REQUIRED_BATCH_TOKENS: u32 = 1;
pub const N3_REQUIRED_UBATCH_TOKENS: u32 = 1;
pub const N3_REQUIRED_SEQUENCE_MAX: u32 = 1;
pub const N3_REQUIRED_THREADS: u32 = 2;
pub const N3_AVAILABLE_MEMORY_STOP_BYTES: u64 = 512 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum N3ExperimentInputMode {
    ExplicitTokens,
    TextPromptStreaming,
}

impl N3ExperimentInputMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::ExplicitTokens => "explicit_tokens",
            Self::TextPromptStreaming => "text_prompt_streaming",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct N3ExperimentAuthorization {
    pub schema_version: u32,
    pub experiment_id: String,
    pub target_model_fingerprint: String,
    pub input_mode: N3ExperimentInputMode,
    pub max_generated_tokens: u32,
    pub max_prompt_tokens: u32,
}

impl N3ExperimentAuthorization {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != N3_EXPERIMENT_SCHEMA_VERSION {
            return Err(format!(
                "unsupported N3 experiment authorization schema {} (expected {})",
                self.schema_version, N3_EXPERIMENT_SCHEMA_VERSION
            ));
        }
        if self.experiment_id.trim().is_empty() || self.experiment_id.len() > 128 {
            return Err(
                "N3 experiment authorization id must be non-empty and at most 128 bytes"
                    .to_string(),
            );
        }
        if self.target_model_fingerprint != N3_TARGET_MODEL_FINGERPRINT {
            return Err(format!(
                "N3 experiment authorization target fingerprint mismatch: expected exact target {}",
                N3_TARGET_MODEL_FINGERPRINT
            ));
        }
        if self.max_generated_tokens == 0 || self.max_generated_tokens > N3_MAX_GENERATED_TOKENS {
            return Err(format!(
                "N3 experiment max_generated_tokens must be in 1..={}",
                N3_MAX_GENERATED_TOKENS
            ));
        }
        if self.max_prompt_tokens == 0 || self.max_prompt_tokens > N3_MAX_PROMPT_TOKENS {
            return Err(format!(
                "N3 experiment max_prompt_tokens must be in 1..={}",
                N3_MAX_PROMPT_TOKENS
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct N3ExperimentRequest {
    pub input_mode: N3ExperimentInputMode,
    pub prompt: Option<String>,
    pub prompt_tokens: Option<Vec<u32>>,
    pub max_tokens: u32,
    pub repeat_determinism: bool,
}

impl N3ExperimentRequest {
    pub fn validate(&self) -> Result<(), String> {
        if self.max_tokens == 0 || self.max_tokens > N3_MAX_GENERATED_TOKENS {
            return Err(format!(
                "N3 experiment request max_tokens must be in 1..={}",
                N3_MAX_GENERATED_TOKENS
            ));
        }
        match self.input_mode {
            N3ExperimentInputMode::ExplicitTokens => {
                if self.prompt.is_some() {
                    return Err(
                        "explicit-token N3 experiment must not include a text prompt".to_string(),
                    );
                }
                let tokens = self.prompt_tokens.as_ref().ok_or_else(|| {
                    "explicit-token N3 experiment requires prompt_tokens".to_string()
                })?;
                if tokens.is_empty() || tokens.len() > N3_MAX_PROMPT_TOKENS as usize {
                    return Err(format!(
                        "explicit-token N3 experiment prompt must contain 1..={} tokens",
                        N3_MAX_PROMPT_TOKENS
                    ));
                }
            }
            N3ExperimentInputMode::TextPromptStreaming => {
                if self.prompt_tokens.is_some() {
                    return Err(
                        "text-prompt N3 experiment must not include explicit prompt_tokens"
                            .to_string(),
                    );
                }
                let prompt = self
                    .prompt
                    .as_deref()
                    .ok_or_else(|| "text-prompt N3 experiment requires prompt text".to_string())?;
                if prompt.is_empty() {
                    return Err("text-prompt N3 experiment prompt is empty".to_string());
                }
            }
        }
        Ok(())
    }
}

/// Explicit activation validation used by both authorization and every
/// authorized generation call. Only the exact target, bounded defaults and
/// approved experimental CPU configuration pass.
pub fn validate_n3_activation(
    plan: &RuntimePlan,
    policy: Option<&BoundedCpuPolicy>,
    authorization: &N3ExperimentAuthorization,
) -> Result<(), String> {
    authorization.validate()?;
    let architecture = plan
        .architecture
        .as_ref()
        .ok_or_else(|| "N3 activation requires full plan architecture metadata".to_string())?;
    if architecture.architecture.as_deref() != Some(N3_TARGET_ARCHITECTURE) {
        return Err(format!(
            "N3 activation applies only to architecture '{N3_TARGET_ARCHITECTURE}', got {:?}",
            architecture.architecture
        ));
    }
    match crate::kv_intel::architecture::HybridStateLayout::from_architecture(architecture) {
        Ok(Some(_)) => {}
        Ok(None) => {
            return Err(
                "N3 activation target lacks a validated NemoChonk hybrid layout".to_string(),
            )
        }
        Err(reason) => {
            return Err(format!(
                "N3 activation rejected by NemoChonk metadata validation: {reason}"
            ))
        }
    }
    if plan.model_fingerprint.as_deref() != Some(N3_TARGET_MODEL_FINGERPRINT) {
        return Err(format!(
            "N3 activation requires exact target model fingerprint {}, plan has {:?}",
            N3_TARGET_MODEL_FINGERPRINT, plan.model_fingerprint
        ));
    }
    let capability = crate::support::architecture_capability(N3_TARGET_ARCHITECTURE)
        .ok_or_else(|| "NemoChonk capability registration is missing".to_string())?;
    if !capability.metadata_validation.is_supported()
        || !capability.forgecore_model_load.is_supported()
        || !capability.forgecore_context.is_supported()
        || !capability.forgecore_tokenizer.is_supported()
    {
        return Err(
            "N3 activation requires validated metadata/model-load/context/tokenizer capability stages"
                .to_string(),
        );
    }
    if capability.forgecore_run.is_supported() {
        return Err(
            "N3 experiment authorization is unnecessary because forgeCORE inference execution is already validated; refusing experimental activation"
                .to_string(),
        );
    }
    let policy = policy
        .ok_or_else(|| "N3 activation requires an attached bounded CPU policy".to_string())?;
    if policy != &BoundedCpuPolicy::default() {
        return Err(format!(
            "N3 activation requires default bounded CPU policy, got {policy:?}"
        ));
    }
    policy.validate()?;
    let effective = &plan.effective;
    if effective.execution_mode != crate::runtime_plan::ExecutionMode::Cpu
        || effective.backend != "cpu"
        || effective.device_id != "cpu"
        || effective.gpu_layers != 0
    {
        return Err("N3 activation requires CPU-only placement with zero GPU layers".to_string());
    }
    if effective.load_mode != "mmap-no-prefetch" || effective.weight_repacking {
        return Err(
            "N3 activation requires mmap-no-prefetch and CPU repacking disabled".to_string(),
        );
    }
    if effective.offload_kqv || effective.op_offload {
        return Err("N3 activation requires offload_kqv=false and op_offload=false".to_string());
    }
    if effective.context_tokens != N3_REQUIRED_CONTEXT_TOKENS
        || effective.batch_tokens != N3_REQUIRED_BATCH_TOKENS
        || effective.ubatch_tokens != N3_REQUIRED_UBATCH_TOKENS
        || effective.sequence_max != N3_REQUIRED_SEQUENCE_MAX
        || effective.kv_unified
    {
        return Err(format!(
            "N3 activation requires context={} batch={} ubatch={} sequence={} kv_unified=false; got context={} batch={} ubatch={} sequence={} kv_unified={}",
            N3_REQUIRED_CONTEXT_TOKENS,
            N3_REQUIRED_BATCH_TOKENS,
            N3_REQUIRED_UBATCH_TOKENS,
            N3_REQUIRED_SEQUENCE_MAX,
            effective.context_tokens,
            effective.batch_tokens,
            effective.ubatch_tokens,
            effective.sequence_max,
            effective.kv_unified
        ));
    }
    if effective.threads != N3_REQUIRED_THREADS || effective.threads_batch != N3_REQUIRED_THREADS {
        return Err(format!(
            "N3 activation requires threads={} and threads_batch={}",
            N3_REQUIRED_THREADS, N3_REQUIRED_THREADS
        ));
    }
    if !effective.kv_type_k.eq_ignore_ascii_case("f16")
        || !effective.kv_type_v.eq_ignore_ascii_case("f16")
    {
        return Err(format!(
            "N3 activation requires F16/F16 KV cache, got {}/{}",
            effective.kv_type_k, effective.kv_type_v
        ));
    }
    if !effective.flash_attn.eq_ignore_ascii_case("auto") {
        return Err(format!(
            "N3 activation requires flash_attn=auto, got {}",
            effective.flash_attn
        ));
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct N3DecodeObservation {
    pub schema_version: u32,
    pub step: u32,
    pub phase: String,
    pub tokens_decoded: u32,
    pub start_position: u32,
    pub elapsed_ns: u64,
    pub logits_len: usize,
    pub logits_copy_bytes: u64,
    pub finite_logits_ok: bool,
    pub finite_logits_check: String,
    pub argmax_token: Option<u32>,
    pub logits_checksum_fnv1a64: String,
    pub logits_min: Option<f32>,
    pub logits_max: Option<f32>,
    pub process_rss_bytes: Option<u64>,
    pub process_pss_bytes: Option<u64>,
    pub process_anonymous_bytes: Option<u64>,
    pub native_model_bytes: Option<u64>,
    pub native_context_bytes: Option<u64>,
    pub native_compute_bytes: Option<u64>,
}

pub fn logits_checksum(values: &[f32]) -> String {
    let mut hash = 0xcbf29ce484222325u64;
    for value in values {
        for byte in value.to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x100000001b3);
        }
    }
    format!("{hash:016x}")
}

pub fn finite_logits_summary(values: &[f32]) -> (bool, String) {
    match crate::sampling::validate_finite_logits(values) {
        Ok(()) => (true, "passed".to_string()),
        Err(error) => (false, error),
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct N3ResourceSnapshot {
    pub process_vm_rss_bytes: Option<u64>,
    pub process_vm_hwm_bytes: Option<u64>,
    pub process_rss_anon_bytes: Option<u64>,
    pub process_rss_file_bytes: Option<u64>,
    pub process_rss_shmem_bytes: Option<u64>,
    pub process_pss_bytes: Option<u64>,
    pub process_pss_anon_bytes: Option<u64>,
    pub process_pss_file_bytes: Option<u64>,
    pub process_anonymous_bytes: Option<u64>,
    pub process_swap_bytes: Option<u64>,
    pub host_mem_total_bytes: Option<u64>,
    pub host_mem_available_bytes: Option<u64>,
    pub host_swap_total_bytes: Option<u64>,
    pub host_swap_free_bytes: Option<u64>,
    pub loadavg: Option<String>,
}

fn parse_proc_kb_fields(text: &str, keys: &[&str]) -> std::collections::BTreeMap<String, u64> {
    let mut out = std::collections::BTreeMap::new();
    for line in text.lines() {
        let Some((key, rest)) = line.split_once(':') else {
            continue;
        };
        let key = key.trim();
        if !keys.contains(&key) {
            continue;
        }
        let Some(value) = rest
            .split_whitespace()
            .next()
            .and_then(|value| value.parse::<u64>().ok())
        else {
            continue;
        };
        out.insert(key.to_string(), value.saturating_mul(1024));
    }
    out
}

pub fn capture_n3_resource_snapshot() -> N3ResourceSnapshot {
    let mut snapshot = N3ResourceSnapshot::default();
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        let fields = parse_proc_kb_fields(
            &status,
            &["VmRSS", "VmHWM", "RssAnon", "RssFile", "RssShmem", "VmSwap"],
        );
        snapshot.process_vm_rss_bytes = fields.get("VmRSS").copied();
        snapshot.process_vm_hwm_bytes = fields.get("VmHWM").copied();
        snapshot.process_rss_anon_bytes = fields.get("RssAnon").copied();
        snapshot.process_rss_file_bytes = fields.get("RssFile").copied();
        snapshot.process_rss_shmem_bytes = fields.get("RssShmem").copied();
        snapshot.process_swap_bytes = fields.get("VmSwap").copied();
    }
    if let Ok(rollup) = std::fs::read_to_string("/proc/self/smaps_rollup") {
        let fields = parse_proc_kb_fields(&rollup, &["Pss", "Pss_Anon", "Pss_File", "Anonymous"]);
        snapshot.process_pss_bytes = fields.get("Pss").copied();
        snapshot.process_pss_anon_bytes = fields.get("Pss_Anon").copied();
        snapshot.process_pss_file_bytes = fields.get("Pss_File").copied();
        snapshot.process_anonymous_bytes = fields.get("Anonymous").copied();
    }
    if let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") {
        let fields = parse_proc_kb_fields(
            &meminfo,
            &["MemTotal", "MemAvailable", "SwapTotal", "SwapFree"],
        );
        snapshot.host_mem_total_bytes = fields.get("MemTotal").copied();
        snapshot.host_mem_available_bytes = fields.get("MemAvailable").copied();
        snapshot.host_swap_total_bytes = fields.get("SwapTotal").copied();
        snapshot.host_swap_free_bytes = fields.get("SwapFree").copied();
    }
    if let Ok(loadavg) = std::fs::read_to_string("/proc/loadavg") {
        snapshot.loadavg = loadavg.lines().next().map(|line| line.trim().to_string());
    }
    snapshot
}

/// Bounded resource guard used before/after decode steps. File-backed pages
/// are reported separately through mapping residency; this guard stops on
/// exhausted host availability or anonymous growth approaching/exceeding the
/// admitted anonymous allowance.
pub fn check_n3_resource_guard(
    snapshot: &N3ResourceSnapshot,
    admitted_anonymous_bytes: Option<u64>,
    stage: &str,
) -> Result<(), String> {
    if let Some(available) = snapshot.host_mem_available_bytes {
        if available < N3_AVAILABLE_MEMORY_STOP_BYTES {
            return Err(format!(
                "host available memory {} bytes fell below safety threshold {} bytes at stage {stage}",
                available, N3_AVAILABLE_MEMORY_STOP_BYTES
            ));
        }
    }
    if let (Some(anonymous), Some(limit)) =
        (snapshot.process_rss_anon_bytes, admitted_anonymous_bytes)
    {
        let approach_limit = limit.saturating_mul(9) / 10;
        if anonymous > approach_limit {
            return Err(format!(
                "anonymous process memory {} bytes approached/exceeded admitted anonymous allowance {} bytes (guard threshold {}) at stage {stage}",
                anonymous, limit, approach_limit
            ));
        }
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct N3StageSnapshot {
    pub stage: String,
    pub resource: N3ResourceSnapshot,
    pub mapping_residency: Option<MappingResidency>,
    pub native_memory: Option<RuntimeMemoryObservation>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct N3ExperimentRun {
    pub run_index: u32,
    pub fresh_context: bool,
    pub prompt_tokens: Option<Vec<u32>>,
    pub prompt_encoding_error: Option<String>,
    pub prompt_tokens_match_generation: Option<bool>,
    pub generation: Option<GenerationReport>,
    pub generation_error: Option<String>,
    pub guard_stop_reason: Option<String>,
    pub streamed_text: String,
    pub stream_sink_pieces: Vec<String>,
    pub streaming_matches_report_text: Option<bool>,
    pub non_streaming_text: Option<String>,
    pub non_streaming_text_error: Option<String>,
    pub non_streaming_matches_report_text: Option<bool>,
    pub decode_observations: Vec<N3DecodeObservation>,
    pub success: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct N3DeterminismReport {
    pub runs_compared: u32,
    pub token_ids_equal: bool,
    pub logits_checksums_equal: bool,
    pub first_run_token_ids: Vec<u32>,
    pub second_run_token_ids: Vec<u32>,
    pub first_run_logit_checksums: Vec<String>,
    pub second_run_logit_checksums: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct N3ExperimentReport {
    pub schema_version: u32,
    pub authorization: N3ExperimentAuthorization,
    pub request: N3ExperimentRequest,
    pub service_capabilities_before: Option<ServiceCapabilities>,
    pub bounded_cpu_contract: Option<BoundedCpuServiceContract>,
    pub service_status_after_context: Option<ServiceStatus>,
    pub provider_tokenizer: Option<ForgeCoreTokenizerInfo>,
    pub admission_load: Option<BoundedCpuAdmissionDecision>,
    pub admission_context: Option<BoundedCpuAdmissionDecision>,
    pub bounded_residency: Option<BoundedCpuResidencyReport>,
    pub runs: Vec<N3ExperimentRun>,
    pub determinism: Option<N3DeterminismReport>,
    pub stages: Vec<N3StageSnapshot>,
    pub unload_report: Option<ServiceUnloadReport>,
    pub service_status_after_unload: Option<ServiceStatus>,
    pub success: bool,
    pub error: Option<String>,
    pub stop_reason: Option<String>,
}

fn snapshot_stage(
    service: &InferenceService,
    stage: &str,
    native_memory: Option<RuntimeMemoryObservation>,
) -> N3StageSnapshot {
    N3StageSnapshot {
        stage: stage.to_string(),
        resource: capture_n3_resource_snapshot(),
        mapping_residency: service.mapping_residency_observation(),
        native_memory,
    }
}

fn finish_n3_report(
    mut service: InferenceService,
    mut report: N3ExperimentReport,
    error: String,
) -> N3ExperimentReport {
    report.error = Some(error);
    report.unload_report = Some(service.unload_with_report());
    report.service_status_after_unload = Some(service.status());
    report
        .stages
        .push(snapshot_stage(&service, "after_unload", None));
    drop(service);
    report.stages.push(N3StageSnapshot {
        stage: "after_drop".to_string(),
        resource: capture_n3_resource_snapshot(),
        mapping_residency: None,
        native_memory: None,
    });
    report
}

/// Execute one narrowly authorized bounded N3 experiment. The service must be
/// constructed with the validated bounded CPU plan and default bounded policy;
/// authorization is validated again before load and before every decode call.
pub fn run_n3_bounded_cpu_experiment(
    mut service: InferenceService,
    authorization: N3ExperimentAuthorization,
    request: N3ExperimentRequest,
    cancel: &AtomicBool,
) -> N3ExperimentReport {
    let mut report = N3ExperimentReport {
        schema_version: N3_EXPERIMENT_SCHEMA_VERSION,
        authorization: authorization.clone(),
        request: request.clone(),
        service_capabilities_before: None,
        bounded_cpu_contract: None,
        service_status_after_context: None,
        provider_tokenizer: None,
        admission_load: None,
        admission_context: None,
        bounded_residency: None,
        runs: Vec::new(),
        determinism: None,
        stages: Vec::new(),
        unload_report: None,
        service_status_after_unload: None,
        success: false,
        error: None,
        stop_reason: None,
    };

    report
        .stages
        .push(snapshot_stage(&service, "before_load", None));
    if let Err(error) = request.validate() {
        return finish_n3_report(service, report, error);
    }
    if request.input_mode != authorization.input_mode {
        return finish_n3_report(
            service,
            report,
            format!(
                "N3 authorization input mode {} does not match request input mode {}",
                authorization.input_mode.label(),
                request.input_mode.label()
            ),
        );
    }
    if request.max_tokens > authorization.max_generated_tokens {
        return finish_n3_report(
            service,
            report,
            format!(
                "N3 request max_tokens {} exceeds authorization max_generated_tokens {}",
                request.max_tokens, authorization.max_generated_tokens
            ),
        );
    }
    if let Some(tokens) = request.prompt_tokens.as_ref() {
        if tokens.len() > authorization.max_prompt_tokens as usize {
            return finish_n3_report(
                service,
                report,
                format!(
                    "N3 request prompt token count {} exceeds authorization max_prompt_tokens {}",
                    tokens.len(),
                    authorization.max_prompt_tokens
                ),
            );
        }
    }
    if let Err(error) = service.authorize_n3_bounded_cpu_experiment(authorization.clone()) {
        return finish_n3_report(service, report, error.to_string());
    }

    report.service_capabilities_before = Some(service.capabilities());
    report.bounded_cpu_contract = Some(service.bounded_cpu_service_contract());

    if let Err(error) = service.load() {
        report.error = Some(format!("model load failed: {error}"));
        report.admission_load = service.bounded_cpu_admission().cloned();
        report
            .stages
            .push(snapshot_stage(&service, "after_load_error", None));
        report.unload_report = Some(service.unload_with_report());
        report.service_status_after_unload = Some(service.status());
        report
            .stages
            .push(snapshot_stage(&service, "after_unload", None));
        drop(service);
        report.stages.push(N3StageSnapshot {
            stage: "after_drop".to_string(),
            resource: capture_n3_resource_snapshot(),
            mapping_residency: None,
            native_memory: None,
        });
        return report;
    }
    report.admission_load = service.bounded_cpu_admission().cloned();
    report.provider_tokenizer = service.provider_tokenizer_info().cloned();
    let after_load_native = service.memory_observation().ok();
    let after_load = snapshot_stage(&service, "after_load", after_load_native);
    let load_admitted_anonymous = report
        .admission_load
        .as_ref()
        .and_then(|decision| decision.host_anonymous_required_bytes);
    let load_guard =
        check_n3_resource_guard(&after_load.resource, load_admitted_anonymous, "after_load");
    report.stages.push(after_load);
    if let Err(reason) = load_guard {
        report.error = Some(reason.clone());
        report.stop_reason = Some(reason);
        report.unload_report = Some(service.unload_with_report());
        report.service_status_after_unload = Some(service.status());
        report
            .stages
            .push(snapshot_stage(&service, "after_unload", None));
        drop(service);
        report.stages.push(N3StageSnapshot {
            stage: "after_drop".to_string(),
            resource: capture_n3_resource_snapshot(),
            mapping_residency: None,
            native_memory: None,
        });
        return report;
    }

    if let Err(error) = service.create_session() {
        report.error = Some(format!("context construction failed: {error}"));
        report.admission_context = service.bounded_cpu_admission().cloned();
        report.bounded_residency = service.bounded_cpu_residency().cloned();
        report
            .stages
            .push(snapshot_stage(&service, "after_context_error", None));
        report.unload_report = Some(service.unload_with_report());
        report.service_status_after_unload = Some(service.status());
        report
            .stages
            .push(snapshot_stage(&service, "after_unload", None));
        drop(service);
        report.stages.push(N3StageSnapshot {
            stage: "after_drop".to_string(),
            resource: capture_n3_resource_snapshot(),
            mapping_residency: None,
            native_memory: None,
        });
        return report;
    }
    report.admission_context = service.bounded_cpu_admission().cloned();
    report.bounded_residency = service.bounded_cpu_residency().cloned();
    report.service_status_after_context = Some(service.status());
    report.provider_tokenizer = service.provider_tokenizer_info().cloned();
    let after_context_native = service.memory_observation().ok();
    let after_context = snapshot_stage(&service, "after_context", after_context_native);
    report.stages.push(after_context);

    let admitted_anonymous = report
        .admission_context
        .as_ref()
        .and_then(|decision| decision.host_anonymous_required_bytes);
    if let Err(reason) = check_n3_resource_guard(
        &report.stages.last().expect("after_context").resource,
        admitted_anonymous,
        "after_context",
    ) {
        report.error = Some(reason.clone());
        report.stop_reason = Some(reason);
        report.unload_report = Some(service.unload_with_report());
        report.service_status_after_unload = Some(service.status());
        report
            .stages
            .push(snapshot_stage(&service, "after_unload", None));
        drop(service);
        report.stages.push(N3StageSnapshot {
            stage: "after_drop".to_string(),
            resource: capture_n3_resource_snapshot(),
            mapping_residency: None,
            native_memory: None,
        });
        return report;
    }

    let runs_requested = if request.repeat_determinism { 2 } else { 1 };
    for run_index in 1..=runs_requested {
        let fresh_context = run_index > 1;
        if fresh_context {
            if let Err(error) = service.create_session() {
                report.error = Some(format!(
                    "determinism repeat fresh context construction failed: {error}"
                ));
                break;
            }
            report.stages.push(snapshot_stage(
                &service,
                &format!("after_repeat_context_run{run_index}"),
                service.memory_observation().ok(),
            ));
        }
        let before_decode_stage = snapshot_stage(
            &service,
            &format!("before_decode_run{run_index}"),
            service.memory_observation().ok(),
        );
        if let Err(reason) = check_n3_resource_guard(
            &before_decode_stage.resource,
            admitted_anonymous,
            &before_decode_stage.stage,
        ) {
            report.error = Some(reason.clone());
            report.stop_reason = Some(reason);
            report.stages.push(before_decode_stage);
            break;
        }
        report.stages.push(before_decode_stage);

        let prompt_tokens = match request.input_mode {
            N3ExperimentInputMode::ExplicitTokens => {
                let tokens = request.prompt_tokens.clone().unwrap_or_default();
                (Some(tokens), None)
            }
            N3ExperimentInputMode::TextPromptStreaming => {
                let prompt = request.prompt.as_deref().unwrap_or_default();
                match service.encode_prompt_ids(prompt) {
                    Ok(tokens) => (Some(tokens), None),
                    Err(error) => (None, Some(error.to_string())),
                }
            }
        };
        let mut run = N3ExperimentRun {
            run_index,
            fresh_context,
            prompt_tokens: prompt_tokens.0.clone(),
            prompt_encoding_error: prompt_tokens.1,
            prompt_tokens_match_generation: None,
            generation: None,
            generation_error: None,
            guard_stop_reason: None,
            streamed_text: String::new(),
            stream_sink_pieces: Vec::new(),
            streaming_matches_report_text: None,
            non_streaming_text: None,
            non_streaming_text_error: None,
            non_streaming_matches_report_text: None,
            decode_observations: Vec::new(),
            success: false,
        };
        if run.prompt_tokens.is_none() {
            report.error = Some(format!(
                "provider prompt encoding failed: {}",
                run.prompt_encoding_error.clone().unwrap_or_default()
            ));
            report.runs.push(run);
            break;
        }
        if run.prompt_tokens.as_ref().map(Vec::len).unwrap_or(0)
            > authorization.max_prompt_tokens as usize
        {
            report.error = Some(format!(
                "tokenized prompt has {} tokens, above authorization max_prompt_tokens {}",
                run.prompt_tokens.as_ref().map(Vec::len).unwrap_or(0),
                authorization.max_prompt_tokens
            ));
            report.runs.push(run);
            break;
        }

        let observation_start = service.n3_decode_observations().len();
        let mut streamed_text = String::new();
        let mut sink_pieces = Vec::new();
        let mut guard_stop: Option<String> = None;
        let mut sink = |piece: &str| -> Result<(), String> {
            streamed_text.push_str(piece);
            sink_pieces.push(piece.to_string());
            let snapshot = capture_n3_resource_snapshot();
            if let Err(reason) =
                check_n3_resource_guard(&snapshot, admitted_anonymous, "stream_sink")
            {
                guard_stop = Some(reason.clone());
                cancel.store(true, Ordering::Relaxed);
                return Err(reason);
            }
            Ok(())
        };

        let generation_result = match request.input_mode {
            N3ExperimentInputMode::ExplicitTokens => service.generate_from_tokens(
                &TokenGenerationOptions {
                    prompt_tokens: run.prompt_tokens.clone().unwrap_or_default(),
                    max_tokens: request.max_tokens,
                    temperature: 0.0,
                    top_k: None,
                    top_p: None,
                },
                cancel,
                &mut sink,
            ),
            N3ExperimentInputMode::TextPromptStreaming => service.generate(
                &GenerationOptions {
                    prompt: request.prompt.clone().unwrap_or_default(),
                    max_tokens: request.max_tokens,
                    temperature: 0.0,
                    top_k: None,
                    top_p: None,
                },
                cancel,
                &mut sink,
            ),
        };
        run.decode_observations = service.n3_decode_observations()[observation_start..].to_vec();
        run.streamed_text = streamed_text;
        run.stream_sink_pieces = sink_pieces;
        run.guard_stop_reason = guard_stop;
        match generation_result {
            Ok(generation) => {
                if let Some(prompt_ids) = run.prompt_tokens.as_ref() {
                    run.prompt_tokens_match_generation =
                        Some(generation.stats.prompt_tokens == prompt_ids.len() as u64);
                }
                run.streaming_matches_report_text = Some(run.streamed_text == generation.text);
                match service.decode_token_ids_with_provider_tokenizer(&generation.token_ids) {
                    Ok(non_streaming) => {
                        run.non_streaming_matches_report_text =
                            Some(non_streaming == generation.text);
                        run.non_streaming_text = Some(non_streaming);
                    }
                    Err(error) => run.non_streaming_text_error = Some(error.to_string()),
                }
                let bounded_decode_ok = generation.stats.generated_tokens
                    == u64::from(request.max_tokens)
                    && generation.stats.stop_reason == "max_tokens"
                    && run.decode_observations.len() == request.max_tokens as usize
                    && run.decode_observations.iter().all(|observation| {
                        observation.finite_logits_ok && observation.logits_len > 0
                    });
                run.generation = Some(generation);
                run.success = run.guard_stop_reason.is_none()
                    && run.streaming_matches_report_text == Some(true)
                    && run.non_streaming_matches_report_text == Some(true)
                    && run.prompt_tokens_match_generation == Some(true)
                    && bounded_decode_ok;
                if !run.success && report.error.is_none() {
                    report.error = Some(format!(
                        "N3 run {run_index} output consistency check failed: stream_match={:?} non_stream_match={:?} prompt_match={:?} bounded_decode_ok={bounded_decode_ok} guard={:?}",
                        run.streaming_matches_report_text,
                        run.non_streaming_matches_report_text,
                        run.prompt_tokens_match_generation,
                        run.guard_stop_reason
                    ));
                }
                report.runs.push(run);
                report.stages.push(snapshot_stage(
                    &service,
                    &format!("after_decode_run{run_index}"),
                    service.memory_observation().ok(),
                ));
                if let Err(reason) = check_n3_resource_guard(
                    &report.stages.last().expect("after_decode").resource,
                    admitted_anonymous,
                    &format!("after_decode_run{run_index}"),
                ) {
                    report.stop_reason = Some(reason.clone());
                    if report.error.is_none() {
                        report.error = Some(reason);
                    }
                    break;
                }
            }
            Err(error) => {
                let message = error.to_string();
                run.generation_error = Some(message.clone());
                run.success = false;
                report.runs.push(run);
                report.stages.push(snapshot_stage(
                    &service,
                    &format!("after_decode_error_run{run_index}"),
                    service.memory_observation().ok(),
                ));
                if report.stop_reason.is_none() {
                    report.stop_reason = report
                        .runs
                        .last()
                        .and_then(|run| run.guard_stop_reason.clone());
                }
                report.error = Some(format!("N3 run {run_index} generation failed: {message}"));
                break;
            }
        }
        cancel.store(false, Ordering::Relaxed);
    }

    if report.runs.len() == 2 && report.runs.iter().all(|run| run.success) {
        let first = &report.runs[0];
        let second = &report.runs[1];
        let first_tokens = first
            .generation
            .as_ref()
            .map(|generation| generation.token_ids.clone())
            .unwrap_or_default();
        let second_tokens = second
            .generation
            .as_ref()
            .map(|generation| generation.token_ids.clone())
            .unwrap_or_default();
        let first_checksums = first
            .decode_observations
            .iter()
            .map(|observation| observation.logits_checksum_fnv1a64.clone())
            .collect::<Vec<_>>();
        let second_checksums = second
            .decode_observations
            .iter()
            .map(|observation| observation.logits_checksum_fnv1a64.clone())
            .collect::<Vec<_>>();
        report.determinism = Some(N3DeterminismReport {
            runs_compared: 2,
            token_ids_equal: first_tokens == second_tokens,
            logits_checksums_equal: first_checksums == second_checksums,
            first_run_token_ids: first_tokens,
            second_run_token_ids: second_tokens,
            first_run_logit_checksums: first_checksums,
            second_run_logit_checksums: second_checksums,
        });
    }

    report.unload_report = Some(service.unload_with_report());
    report.service_status_after_unload = Some(service.status());
    report
        .stages
        .push(snapshot_stage(&service, "after_unload", None));
    if let Some(unload) = report.unload_report.as_ref() {
        let mapping_ok = unload
            .mapping_after
            .as_ref()
            .is_some_and(|mapping| mapping.mapping_count == 0 && mapping.mapped_bytes == 0);
        if (!mapping_ok
            || unload.state_after != ServiceState::Terminated
            || !unload.errors.is_empty())
            && report.error.is_none()
        {
            report.error = Some(format!(
                "N3 unload verification failed: state={:?} mapping_after={:?} errors={:?}",
                unload.state_after, unload.mapping_after, unload.errors
            ));
        }
    }
    drop(service);
    report.stages.push(N3StageSnapshot {
        stage: "after_drop".to_string(),
        resource: capture_n3_resource_snapshot(),
        mapping_residency: None,
        native_memory: None,
    });
    report.success = report.error.is_none()
        && report.runs.len() == runs_requested as usize
        && report.runs.iter().all(|run| run.success)
        && report.unload_report.as_ref().is_some_and(|unload| {
            unload.state_after == ServiceState::Terminated && unload.errors.is_empty()
        });
    report
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resource_guard_rejects_low_available_and_anonymous_growth() {
        let mut snapshot = N3ResourceSnapshot {
            host_mem_available_bytes: Some(N3_AVAILABLE_MEMORY_STOP_BYTES + 1),
            process_rss_anon_bytes: Some(100 * 1024 * 1024),
            ..N3ResourceSnapshot::default()
        };
        assert!(check_n3_resource_guard(&snapshot, Some(800 * 1024 * 1024), "test").is_ok());
        snapshot.host_mem_available_bytes = Some(N3_AVAILABLE_MEMORY_STOP_BYTES - 1);
        assert!(check_n3_resource_guard(&snapshot, Some(800 * 1024 * 1024), "test").is_err());
        snapshot.host_mem_available_bytes = Some(N3_AVAILABLE_MEMORY_STOP_BYTES + 1);
        snapshot.process_rss_anon_bytes = Some(800 * 1024 * 1024);
        assert!(check_n3_resource_guard(&snapshot, Some(800 * 1024 * 1024), "test").is_err());
    }

    #[test]
    fn authorization_validation_enforces_exact_target_schema_and_bounds() {
        let base = N3ExperimentAuthorization {
            schema_version: N3_EXPERIMENT_SCHEMA_VERSION,
            experiment_id: "n3-unit".to_string(),
            target_model_fingerprint: N3_TARGET_MODEL_FINGERPRINT.to_string(),
            input_mode: N3ExperimentInputMode::ExplicitTokens,
            max_generated_tokens: 2,
            max_prompt_tokens: 8,
        };
        assert!(base.validate().is_ok());
        let mut wrong_schema = base.clone();
        wrong_schema.schema_version += 1;
        assert!(wrong_schema.validate().is_err());
        let mut empty_id = base.clone();
        empty_id.experiment_id = "   ".to_string();
        assert!(empty_id.validate().is_err());
        let mut wrong_target = base.clone();
        wrong_target.target_model_fingerprint = "fnv1a64:0000000000000000:size=1".to_string();
        assert!(wrong_target.validate().is_err());
        let mut zero_tokens = base.clone();
        zero_tokens.max_generated_tokens = 0;
        assert!(zero_tokens.validate().is_err());
        let mut too_many_tokens = base.clone();
        too_many_tokens.max_generated_tokens = N3_MAX_GENERATED_TOKENS + 1;
        assert!(too_many_tokens.validate().is_err());
        let mut zero_prompt = base.clone();
        zero_prompt.max_prompt_tokens = 0;
        assert!(zero_prompt.validate().is_err());
        let mut too_many_prompt = base;
        too_many_prompt.max_prompt_tokens = N3_MAX_PROMPT_TOKENS + 1;
        assert!(too_many_prompt.validate().is_err());
    }

    #[test]
    fn request_validation_enforces_mode_specific_prompt_and_token_budget() {
        let explicit = N3ExperimentRequest {
            input_mode: N3ExperimentInputMode::ExplicitTokens,
            prompt: None,
            prompt_tokens: Some(vec![1, 2]),
            max_tokens: 2,
            repeat_determinism: false,
        };
        assert!(explicit.validate().is_ok());
        let mut with_text = explicit.clone();
        with_text.prompt = Some("text".to_string());
        assert!(with_text.validate().is_err());
        let mut no_tokens = explicit.clone();
        no_tokens.prompt_tokens = None;
        assert!(no_tokens.validate().is_err());
        let mut empty_tokens = explicit.clone();
        empty_tokens.prompt_tokens = Some(Vec::new());
        assert!(empty_tokens.validate().is_err());
        let mut too_many_prompt_tokens = explicit.clone();
        too_many_prompt_tokens.prompt_tokens = Some((0..N3_MAX_PROMPT_TOKENS + 1).collect());
        assert!(too_many_prompt_tokens.validate().is_err());
        let mut zero_max = explicit.clone();
        zero_max.max_tokens = 0;
        assert!(zero_max.validate().is_err());
        let mut too_many_max = explicit;
        too_many_max.max_tokens = N3_MAX_GENERATED_TOKENS + 1;
        assert!(too_many_max.validate().is_err());

        let text = N3ExperimentRequest {
            input_mode: N3ExperimentInputMode::TextPromptStreaming,
            prompt: Some("Hello, world!".to_string()),
            prompt_tokens: None,
            max_tokens: 2,
            repeat_determinism: true,
        };
        assert!(text.validate().is_ok());
        let mut text_with_ids = text.clone();
        text_with_ids.prompt_tokens = Some(vec![1]);
        assert!(text_with_ids.validate().is_err());
        let mut empty_text = text.clone();
        empty_text.prompt = Some(String::new());
        assert!(empty_text.validate().is_err());
        let mut missing_text = text;
        missing_text.prompt = None;
        assert!(missing_text.validate().is_err());
    }

    #[test]
    fn resource_guard_allows_unobserved_and_boundary_values() {
        let mut snapshot = N3ResourceSnapshot::default();
        assert!(check_n3_resource_guard(&snapshot, None, "empty").is_ok());
        snapshot.host_mem_available_bytes = Some(N3_AVAILABLE_MEMORY_STOP_BYTES);
        snapshot.process_rss_anon_bytes = Some(720 * 1024 * 1024);
        assert!(check_n3_resource_guard(&snapshot, Some(800 * 1024 * 1024), "boundary").is_ok());
        snapshot.process_rss_anon_bytes = Some(720 * 1024 * 1024 + 1);
        assert!(check_n3_resource_guard(&snapshot, Some(800 * 1024 * 1024), "boundary").is_err());
    }

    #[test]
    fn finite_summary_and_logits_checksum_are_deterministic() {
        let values = [0.25f32, -1.5f32, 3.0f32];
        assert_eq!(finite_logits_summary(&values), (true, "passed".to_string()));
        assert_eq!(logits_checksum(&values), logits_checksum(&values));
        assert_ne!(
            logits_checksum(&values),
            logits_checksum(&[0.25, -1.5, 3.5])
        );
        let (ok, reason) = finite_logits_summary(&[f32::NAN]);
        assert!(!ok);
        assert!(reason.contains("NaN"));
        let (ok, reason) = finite_logits_summary(&[f32::INFINITY]);
        assert!(!ok);
        assert!(reason.contains("+Inf"));
    }
}
