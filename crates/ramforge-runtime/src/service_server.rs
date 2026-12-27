//! Minimal local JSON-lines transport over the inference service.
//!
//! This is intentionally transport-independent in its core: the same
//! `InferenceService` can be driven by a TUI, GUI, or a future HTTP adapter.
//! The stdio adapter exists so the service contract is executable today without
//! adding a network dependency or an unvalidated public server.

use std::io::{BufRead, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};

use serde::Deserialize;

use crate::bounded_generation::{
    BoundedGenerationRequest, ContextReusePolicy, GenerationOutcome, GenerationResourceLimits,
};
use crate::execution_session::{
    ExecutionSession, ExecutionSessionBudgetStatus, ExecutionSessionPolicy,
    ExecutionSessionSnapshot, ExecutionSessionState, SessionRequestOutcome,
};
use crate::inference_service::{
    GenerationControls, GenerationOptions, InferenceService, ServiceError, ServiceState,
    ServiceUnloadReport, TokenGenerationOptions,
};
use crate::machine_profile::{collect_machine_profile, MachineProfileConfig};
use crate::memory_hierarchy::{
    build_memory_hierarchy, build_placement_model_for_plan, evaluate_hierarchy_feasibility,
};
use crate::model_requirements::{model_requirements, ModelRequirementConfig};
use crate::performance::ObservationProfile;
use crate::staging_plan::{StagingRequest, DEFAULT_STAGING_SAFETY_MARGIN_BYTES};

#[derive(Debug, Deserialize)]
struct LineRequest {
    #[serde(default)]
    id: Option<u64>,
    command: String,
    #[serde(default)]
    prompt: String,
    /// Explicit prompt token IDs. Mutually exclusive with a non-empty `prompt`.
    #[serde(default)]
    prompt_tokens: Option<Vec<u32>>,
    #[serde(default = "default_max_tokens")]
    max_tokens: u32,
    /// Optional bounded-request token limit alias (`generate_bounded`).
    #[serde(default)]
    max_generated_tokens: Option<u32>,
    #[serde(default)]
    max_prompt_tokens: Option<u32>,
    #[serde(default)]
    temperature: f32,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    top_p: Option<f32>,
    /// Optional deterministic sampling seed (`generate` and `generate_bounded`).
    #[serde(default)]
    seed: Option<u64>,
    /// Optional explicit stop token IDs (`generate` and `generate_bounded`).
    #[serde(default)]
    stop_tokens: Vec<u32>,
    /// Bounded-request timeout and resource guards (`generate_bounded` only).
    #[serde(default)]
    timeout_ms: Option<u64>,
    #[serde(default)]
    resource_limits: Option<GenerationResourceLimits>,
    #[serde(default)]
    context_reuse: ContextReusePolicy,
    #[serde(default)]
    observation_profile: ObservationProfile,
    /// Session protocol identifier (`session_*` commands except `session_open`).
    #[serde(default)]
    session_id: Option<u64>,
    /// Explicit execution-session policy (`session_open`; defaults to
    /// `ExecutionSessionPolicy::default()` when omitted).
    #[serde(default)]
    session_policy: Option<ExecutionSessionPolicy>,
    /// Optional staged-layer pipeline request fields (`stage_prepare`).
    #[serde(default)]
    layers: Vec<u32>,
    #[serde(default)]
    budget_bytes: Option<u64>,
    #[serde(default)]
    auto: bool,
    #[serde(default)]
    safety_margin_bytes: Option<u64>,
}

fn default_max_tokens() -> u32 {
    32
}

#[derive(Debug)]
pub enum ServiceServerError {
    Io(String),
    Service(ServiceError),
}

impl std::fmt::Display for ServiceServerError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(message) => write!(formatter, "service transport I/O: {message}"),
            Self::Service(error) => write!(formatter, "service: {error}"),
        }
    }
}

impl std::error::Error for ServiceServerError {}

const MAX_SESSION_PROTOCOL_REQUESTS: u32 = 4096;

#[allow(clippy::large_enum_variant)]
enum ServerOwner {
    Direct(InferenceService),
    Session(ActiveSession),
}

struct ActiveSession {
    session_id: u64,
    session: ExecutionSession,
}

#[allow(clippy::large_enum_variant)]
enum SessionLookup<'a> {
    Found(&'a mut ActiveSession),
    MissingId,
    NoActive,
    InvalidId {
        active_session_id: u64,
        snapshot: ExecutionSessionSnapshot,
        budget: ExecutionSessionBudgetStatus,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SessionProtocolErrorCode {
    MissingSessionId,
    NoActiveSession,
    InvalidSessionId,
    SessionActive,
    InvalidSessionPolicy,
    InvalidSessionTransition,
    SessionOpenFailed,
    SessionRejected,
    SessionOperationFailed,
    SessionCleanupFailed,
    InternalState,
}

impl SessionProtocolErrorCode {
    fn label(self) -> &'static str {
        match self {
            Self::MissingSessionId => "missing_session_id",
            Self::NoActiveSession => "no_active_session",
            Self::InvalidSessionId => "invalid_session_id",
            Self::SessionActive => "session_active",
            Self::InvalidSessionPolicy => "invalid_session_policy",
            Self::InvalidSessionTransition => "invalid_session_transition",
            Self::SessionOpenFailed => "session_open_failed",
            Self::SessionRejected => "session_rejected",
            Self::SessionOperationFailed => "session_operation_failed",
            Self::SessionCleanupFailed => "session_cleanup_failed",
            Self::InternalState => "internal_state",
        }
    }
}

fn validate_protocol_session_policy(policy: &ExecutionSessionPolicy) -> Result<(), String> {
    policy.validate()?;
    if policy.max_requests > MAX_SESSION_PROTOCOL_REQUESTS {
        return Err(format!(
            "session max_requests {} exceeds the local service protocol bound {}",
            policy.max_requests, MAX_SESSION_PROTOCOL_REQUESTS
        ));
    }
    Ok(())
}

fn owner_service(owner: &Option<ServerOwner>) -> &InferenceService {
    match owner {
        Some(ServerOwner::Direct(service)) => service,
        Some(ServerOwner::Session(active)) => active.session.service(),
        None => unreachable!("service owner is always present"),
    }
}

#[allow(clippy::result_large_err)]
fn direct_service_mut<'a, W: Write>(
    owner: &'a mut Option<ServerOwner>,
    output: &mut W,
    id: u64,
) -> Result<Option<&'a mut InferenceService>, ServiceServerError> {
    match owner.as_mut() {
        Some(ServerOwner::Direct(service)) => Ok(Some(service)),
        Some(ServerOwner::Session(active)) => {
            write_session_active_error(output, id, active)?;
            Ok(None)
        }
        None => {
            write_session_protocol_error(
                output,
                id,
                SessionProtocolErrorCode::InternalState,
                "service owner unavailable",
            )?;
            Ok(None)
        }
    }
}

fn lookup_session<'a>(
    owner: &'a mut Option<ServerOwner>,
    requested_session_id: Option<u64>,
) -> SessionLookup<'a> {
    let Some(session_id) = requested_session_id else {
        return SessionLookup::MissingId;
    };
    match owner.as_mut() {
        Some(ServerOwner::Session(active)) => {
            if active.session_id == session_id {
                SessionLookup::Found(active)
            } else {
                SessionLookup::InvalidId {
                    active_session_id: active.session_id,
                    snapshot: active.session.snapshot(),
                    budget: active.session.budget_status(),
                }
            }
        }
        _ => SessionLookup::NoActive,
    }
}

#[allow(clippy::result_large_err)]
fn require_active_session<'a, W: Write>(
    owner: &'a mut Option<ServerOwner>,
    output: &mut W,
    id: u64,
    requested_session_id: Option<u64>,
) -> Result<Option<&'a mut ActiveSession>, ServiceServerError> {
    match lookup_session(owner, requested_session_id) {
        SessionLookup::Found(active) => Ok(Some(active)),
        SessionLookup::MissingId => {
            write_session_protocol_error(
                output,
                id,
                SessionProtocolErrorCode::MissingSessionId,
                "session_id is required for this session command",
            )?;
            Ok(None)
        }
        SessionLookup::NoActive => {
            write_session_protocol_error(
                output,
                id,
                SessionProtocolErrorCode::NoActiveSession,
                "no active execution session; send session_open first",
            )?;
            Ok(None)
        }
        SessionLookup::InvalidId {
            active_session_id,
            snapshot,
            budget,
        } => {
            write_event(
                output,
                serde_json::json!({
                    "id": id,
                    "event": "error",
                    "kind": SessionProtocolErrorCode::InvalidSessionId.label(),
                    "error": format!(
                        "session_id {} does not match the active session {}",
                        requested_session_id.unwrap_or_default(),
                        active_session_id
                    ),
                    "requested_session_id": requested_session_id,
                    "active_session_id": active_session_id,
                    "session": snapshot,
                    "budget": budget,
                }),
            )?;
            Ok(None)
        }
    }
}

#[allow(clippy::result_large_err)]
fn write_session_protocol_error<W: Write>(
    output: &mut W,
    id: u64,
    code: SessionProtocolErrorCode,
    message: impl Into<String>,
) -> Result<(), ServiceServerError> {
    write_event(
        output,
        serde_json::json!({
            "id": id,
            "event": "error",
            "kind": code.label(),
            "error": message.into(),
        }),
    )
}

#[allow(clippy::result_large_err)]
fn write_session_active_error<W: Write>(
    output: &mut W,
    id: u64,
    active: &ActiveSession,
) -> Result<(), ServiceServerError> {
    write_event(
        output,
        serde_json::json!({
            "id": id,
            "event": "error",
            "kind": SessionProtocolErrorCode::SessionActive.label(),
            "error": format!(
                "execution session {} is active; use session_* commands or session_complete/session_cancel before direct service commands",
                active.session_id
            ),
            "active_session_id": active.session_id,
            "session_state": active.session.state(),
            "session_health": active.session.health(),
            "budget": active.session.budget_status(),
        }),
    )
}

fn session_unload_cleanup_ok(report: &ServiceUnloadReport) -> bool {
    report.state_after == ServiceState::Terminated
        && report.errors.is_empty()
        && !report.model_present_after
        && !report.session_present_after
        && !report.tokenizer_present_after
        && report
            .mapping_after
            .as_ref()
            .is_none_or(|mapping| mapping.mapping_count == 0 && mapping.mapped_bytes == 0)
}

/// Serve JSON-lines over stdin/stdout. The caller owns the loaded service.
///
/// A client sends one JSON object per line. Generation streams `token` events
/// followed by `done` or `error`. A line containing exactly
/// `{"command":"cancel"}` sets the shared cooperative cancellation flag, which
/// is checked between token decodes.
///
/// One explicit execution session may be active at a time (`session_open`).
/// While it is active, session-scoped commands use the existing
/// `ExecutionSession` budget/admission/cleanup machinery; mutating direct
/// service commands are rejected with `session_active` so session limits
/// cannot be bypassed. Existing clients that never open a session retain the
/// prior direct service behavior.
pub fn serve_stdio(service: InferenceService) -> Result<(), ServiceServerError> {
    let mut owner: Option<ServerOwner> = Some(ServerOwner::Direct(service));
    let mut next_session_id: u64 = 1;
    let cancel = Arc::new(AtomicBool::new(false));
    let (sender, receiver) = mpsc::channel::<String>();
    let reader_cancel = Arc::clone(&cancel);
    std::thread::spawn(move || {
        let stdin = std::io::stdin();
        for line in stdin.lock().lines() {
            let Ok(line) = line else { break };
            if line.trim() == r#"{"command":"cancel"}"# || line.trim() == "cancel" {
                reader_cancel.store(true, Ordering::Relaxed);
            }
            if sender.send(line).is_err() {
                break;
            }
        }
    });

    let stdout = std::io::stdout();
    let mut output = stdout.lock();
    for line in receiver {
        if line.trim().is_empty() {
            continue;
        }
        let request: LineRequest = match serde_json::from_str(&line) {
            Ok(request) => request,
            Err(error) => {
                write_event(
                    &mut output,
                    serde_json::json!({
                        "id": serde_json::Value::Null,
                        "event": "error",
                        "kind": "invalid_request",
                        "error": error.to_string(),
                    }),
                )?;
                continue;
            }
        };
        let id = request.id.unwrap_or(0);
        match request.command.as_str() {
            "capabilities" => write_event(
                &mut output,
                serde_json::json!({
                    "id": id,
                    "event": "result",
                    "capabilities": owner_service(&owner).capabilities(),
                }),
            )?,
            "status" => write_event(
                &mut output,
                serde_json::json!({
                    "id": id,
                    "event": "result",
                    "status": owner_service(&owner).status(),
                }),
            )?,
            "bounded_cpu" => write_event(
                &mut output,
                serde_json::json!({
                    "id": id,
                    "event": "result",
                    "contract": owner_service(&owner).bounded_cpu_service_contract(),
                    "admission": owner_service(&owner).bounded_cpu_admission(),
                    "residency": owner_service(&owner).bounded_cpu_residency(),
                    "last_unload_report": owner_service(&owner).last_unload_report(),
                }),
            )?,
            "gpu_execution" => write_event(
                &mut output,
                serde_json::json!({
                    "id": id,
                    "event": "result",
                    "contract": owner_service(&owner).gpu_execution_service_contract(),
                    "admission": owner_service(&owner).gpu_execution_admission(),
                    "residency": owner_service(&owner).current_gpu_execution_residency(),
                    "last_unload_report": owner_service(&owner).last_unload_report(),
                }),
            )?,
            "execution_policy" => write_event(
                &mut output,
                serde_json::json!({
                    "id": id,
                    "event": "result",
                    "execution_policy": owner_service(&owner).execution_policy_report(),
                }),
            )?,
            "provider_safety" => write_event(
                &mut output,
                serde_json::json!({
                    "id": id,
                    "event": "result",
                    "provider_safety": owner_service(&owner).provider_safety_observation(),
                    "cuda_dynamic_expert_residual_state": owner_service(&owner).cuda_dynamic_expert_residual_state(),
                }),
            )?,
            "hybrid_pipeline" => write_event(
                &mut output,
                serde_json::json!({
                    "id": id,
                    "event": "result",
                    "hybrid_pipeline": owner_service(&owner).hybrid_pipeline_report(),
                }),
            )?,
            "stage_prepare" => {
                let Some(service) = direct_service_mut(&mut owner, &mut output, id)? else {
                    continue;
                };
                let staging_request = StagingRequest {
                    layers: request.layers.clone(),
                    budget_bytes: request.budget_bytes,
                    auto: request.auto,
                    safety_margin_bytes: request
                        .safety_margin_bytes
                        .unwrap_or(DEFAULT_STAGING_SAFETY_MARGIN_BYTES),
                };
                match service.prepare_staged_pipeline(staging_request) {
                    Ok(plan) => write_event(
                        &mut output,
                        serde_json::json!({
                            "id": id,
                            "event": "result",
                            "plan": plan,
                            "status": service.status(),
                            "hybrid_pipeline": service.hybrid_pipeline_report(),
                        }),
                    )?,
                    Err(error) => write_event(
                        &mut output,
                        serde_json::json!({
                            "id": id,
                            "event": "error",
                            "kind": error_kind(&error),
                            "error": error.to_string(),
                            "state": service.state(),
                            "hybrid_pipeline": service.hybrid_pipeline_report(),
                        }),
                    )?,
                }
            }
            "stage_commit" => {
                let Some(service) = direct_service_mut(&mut owner, &mut output, id)? else {
                    continue;
                };
                match service.commit_staged_pipeline() {
                    Ok(report) => write_event(
                        &mut output,
                        serde_json::json!({
                            "id": id,
                            "event": "result",
                            "commit_report": report,
                            "status": service.status(),
                            "hybrid_pipeline": service.hybrid_pipeline_report(),
                        }),
                    )?,
                    Err(error) => write_event(
                        &mut output,
                        serde_json::json!({
                            "id": id,
                            "event": "error",
                            "kind": error_kind(&error),
                            "error": error.to_string(),
                            "state": service.state(),
                            "hybrid_pipeline": service.hybrid_pipeline_report(),
                        }),
                    )?,
                }
            }
            "stage_abort" => {
                let Some(service) = direct_service_mut(&mut owner, &mut output, id)? else {
                    continue;
                };
                match service.abort_staged_pipeline() {
                    Ok(()) => write_event(
                        &mut output,
                        serde_json::json!({
                            "id": id,
                            "event": "result",
                            "status": service.status(),
                            "hybrid_pipeline": service.hybrid_pipeline_report(),
                        }),
                    )?,
                    Err(error) => write_event(
                        &mut output,
                        serde_json::json!({
                            "id": id,
                            "event": "error",
                            "kind": error_kind(&error),
                            "error": error.to_string(),
                            "state": service.state(),
                            "hybrid_pipeline": service.hybrid_pipeline_report(),
                        }),
                    )?,
                }
            }
            "memory" => match owner_service(&owner).memory_observability() {
                Ok(observability) => write_event(
                    &mut output,
                    serde_json::json!({
                        "id": id,
                        "event": "result",
                        "gpu_observability": observability,
                    }),
                )?,
                Err(error) => write_event(
                    &mut output,
                    serde_json::json!({
                        "id": id,
                        "event": "error",
                        "kind": error_kind(&error),
                        "error": error.to_string(),
                    }),
                )?,
            },
            "architecture" => write_event(
                &mut output,
                serde_json::json!({
                    "id": id,
                    "event": "result",
                    "architecture": owner_service(&owner).plan().architecture,
                    "provenance": "GGUF metadata captured in the resolved runtime plan",
                }),
            )?,
            "hierarchy" => {
                let machine = collect_machine_profile(&MachineProfileConfig::default());
                let hierarchy = build_memory_hierarchy(&machine);
                let plan = owner_service(&owner).plan();
                let placement = build_placement_model_for_plan(plan, None);
                let (feasibility, requirements_note) = match ramforge_core::discover_model_set(
                    Path::new(&plan.model_path),
                ) {
                    Ok(set) => {
                        let mut requirements = model_requirements(
                            &set.merged_model(),
                            ModelRequirementConfig {
                                context_tokens: plan.effective.context_tokens,
                                batch_tokens: plan.effective.batch_tokens,
                                kv_bytes_per_element: 2,
                            },
                        );
                        let mut note = None;
                        match (
                            crate::context_config::KvCacheType::parse(&plan.effective.kv_type_k),
                            crate::context_config::KvCacheType::parse(&plan.effective.kv_type_v),
                        ) {
                            (Ok(kv_k), Ok(kv_v)) => {
                                if let Err(error) = requirements.apply_kv_cache_types(kv_k, kv_v) {
                                    note = Some(format!(
                                            "planned KV type could not be sized; KV memory is unknown: {error}"
                                        ));
                                }
                            }
                            _ => {
                                note = Some(
                                    "planned KV type is not recognized; KV memory is unknown"
                                        .to_string(),
                                );
                            }
                        }
                        if note.is_some() {
                            // Never silently report an f16-sized KV estimate
                            // for a plan that asked for another dtype.
                            requirements.kv_cache_bytes =
                                crate::model_requirements::RequirementBytes::unknown(
                                    note.clone().unwrap_or_default(),
                                );
                            requirements.resident_weights_plus_kv_bytes = requirements
                                .fully_resident_weight_bytes
                                .checked_add(&requirements.kv_cache_bytes);
                            requirements.mapped_weights_plus_kv_bytes = requirements
                                .tensor_payload_bytes
                                .checked_add(&requirements.kv_cache_bytes);
                        }
                        (
                            Some(evaluate_hierarchy_feasibility(
                                &machine,
                                &requirements,
                                plan,
                            )),
                            note,
                        )
                    }
                    Err(error) => (
                        None,
                        Some(format!("model requirements unavailable: {error}")),
                    ),
                };
                write_event(
                    &mut output,
                    serde_json::json!({
                        "id": id,
                        "event": "result",
                        "memory_hierarchy": hierarchy,
                        "placement": placement,
                        "feasibility": feasibility,
                        "requirements_note": requirements_note,
                        "note": "fresh OS observation; not a snapshot captured at model load and does not include the original RAM budget; KV uses the planned dtype-aware estimate",
                    }),
                )?;
            }
            "load" => {
                let Some(service) = direct_service_mut(&mut owner, &mut output, id)? else {
                    continue;
                };
                let result = match service.load() {
                    Ok(()) => service.create_session(),
                    Err(error) => Err(error),
                };
                let service_ref: &InferenceService = service;
                write_service_result(&mut output, id, result, service_ref)?;
            }
            "session" => {
                let Some(service) = direct_service_mut(&mut owner, &mut output, id)? else {
                    continue;
                };
                let result = service.create_session();
                let service_ref: &InferenceService = service;
                write_service_result(&mut output, id, result, service_ref)?;
            }
            "unload" => {
                let Some(service) = direct_service_mut(&mut owner, &mut output, id)? else {
                    continue;
                };
                service.unload();
                write_event(
                    &mut output,
                    serde_json::json!({
                        "id": id,
                        "event": "result",
                        "status": service.status(),
                        "unload_report": service.last_unload_report(),
                    }),
                )?;
            }
            "generate" => {
                cancel.store(false, Ordering::Relaxed);
                let Some(service) = direct_service_mut(&mut owner, &mut output, id)? else {
                    continue;
                };
                if let Some(message) = legacy_generate_rejects_bounded_only(&request) {
                    write_event(
                        &mut output,
                        serde_json::json!({
                            "id": id,
                            "event": "error",
                            "kind": "invalid_request",
                            "error": message,
                        }),
                    )?;
                    continue;
                }
                let request_started = std::time::Instant::now();
                let mut sink_error = None;
                let controls = GenerationControls {
                    seed: request.seed,
                    stop_tokens: request.stop_tokens.clone(),
                };
                let result = if let Some(prompt_tokens) = request.prompt_tokens {
                    if !request.prompt.is_empty() {
                        write_event(
                            &mut output,
                            serde_json::json!({
                                "id": id,
                                "event": "error",
                                "kind": "invalid_request",
                                "error": "supply either 'prompt' or 'prompt_tokens', not both",
                            }),
                        )?;
                        continue;
                    }
                    let options = TokenGenerationOptions {
                        prompt_tokens,
                        max_tokens: request.max_tokens,
                        temperature: request.temperature,
                        top_k: request.top_k,
                        top_p: request.top_p,
                    };
                    service.generate_from_tokens_with_controls(
                        &options,
                        &controls,
                        &cancel,
                        |piece| {
                            if let Err(error) = write_event(
                                &mut output,
                                serde_json::json!({
                                    "id": id,
                                    "event": "token",
                                    "text": piece,
                                }),
                            ) {
                                sink_error = Some(error);
                                return Err("transport closed".to_string());
                            }
                            Ok(())
                        },
                    )
                } else {
                    let options = GenerationOptions {
                        prompt: request.prompt,
                        max_tokens: request.max_tokens,
                        temperature: request.temperature,
                        top_k: request.top_k,
                        top_p: request.top_p,
                    };
                    service.generate_with_controls(&options, &controls, &cancel, |piece| {
                        if let Err(error) = write_event(
                            &mut output,
                            serde_json::json!({
                                "id": id,
                                "event": "token",
                                "text": piece,
                            }),
                        ) {
                            sink_error = Some(error);
                            return Err("transport closed".to_string());
                        }
                        Ok(())
                    })
                };
                match result {
                    Ok(report) => write_event(
                        &mut output,
                        serde_json::json!({
                            "id": id,
                            "event": "done",
                            "text": report.text,
                            "token_ids": report.token_ids,
                            "stats": report.stats,
                            "effective_context_tokens": report.effective_context_tokens,
                            "effective_batch_tokens": report.effective_batch_tokens,
                            "effective_ubatch_tokens": report.effective_ubatch_tokens,
                            "effective_threads": report.effective_threads,
                            "effective_sequence_max": report.effective_sequence_max,
                            "request_elapsed_ns": request_started.elapsed().as_nanos() as u64,
                        }),
                    )?,
                    Err(ServiceError::Cancelled) => write_event(
                        &mut output,
                        serde_json::json!({
                            "id": id,
                            "event": "cancelled",
                        }),
                    )?,
                    Err(ServiceError::Sink(_)) => {
                        if let Some(error) = sink_error {
                            return Err(ServiceServerError::Io(error.to_string()));
                        }
                        write_event(
                            &mut output,
                            serde_json::json!({
                                "id": id,
                                "event": "error",
                                "kind": "transport",
                            }),
                        )?;
                    }
                    Err(error) => write_event(
                        &mut output,
                        serde_json::json!({
                            "id": id,
                            "event": "error",
                            "kind": error_kind(&error),
                            "error": error.to_string(),
                        }),
                    )?,
                }
            }
            "generate_bounded" => {
                cancel.store(false, Ordering::Relaxed);
                let Some(service) = direct_service_mut(&mut owner, &mut output, id)? else {
                    continue;
                };
                let request_started = std::time::Instant::now();
                let bounded_request = match bounded_request_from_line(&request) {
                    Ok(request) => request,
                    Err(error) => {
                        write_event(
                            &mut output,
                            serde_json::json!({
                                "id": id,
                                "event": "error",
                                "kind": "invalid_request",
                                "error": error,
                            }),
                        )?;
                        continue;
                    }
                };
                let mut sink_error = None;
                let report = service.generate_bounded(&bounded_request, &cancel, |piece| {
                    if let Err(error) = write_event(
                        &mut output,
                        serde_json::json!({
                            "id": id,
                            "event": "token",
                            "text": piece,
                        }),
                    ) {
                        sink_error = Some(error);
                        return Err("transport closed".to_string());
                    }
                    Ok(())
                });
                if let Some(error) = sink_error {
                    return Err(ServiceServerError::Io(error.to_string()));
                }
                let text = report
                    .generation
                    .as_ref()
                    .map(|generation| generation.text.clone())
                    .unwrap_or_else(|| report.partial_text.clone().unwrap_or_default());
                let token_ids = report
                    .generation
                    .as_ref()
                    .map(|generation| generation.token_ids.clone())
                    .unwrap_or_else(|| report.partial_token_ids.clone());
                let stats = report
                    .generation
                    .as_ref()
                    .map(|generation| generation.stats.clone());
                let outcome = report.outcome;
                let stop_reason = report.stop_reason.label();
                let error_detail = report.error.clone();
                let successful = report.successful;
                let state = service.state();
                let request_elapsed_ns = request_started.elapsed().as_nanos() as u64;
                match outcome {
                    GenerationOutcome::Completed => write_event(
                        &mut output,
                        serde_json::json!({
                            "id": id,
                            "event": "done",
                            "text": text,
                            "token_ids": token_ids,
                            "stats": stats,
                            "successful": successful,
                            "bounded": report,
                            "request_elapsed_ns": request_elapsed_ns,
                        }),
                    )?,
                    GenerationOutcome::Cancelled => write_event(
                        &mut output,
                        serde_json::json!({
                            "id": id,
                            "event": "cancelled",
                            "text": text,
                            "token_ids": token_ids,
                            "successful": successful,
                            "bounded": report,
                            "request_elapsed_ns": request_elapsed_ns,
                        }),
                    )?,
                    _ => write_event(
                        &mut output,
                        serde_json::json!({
                            "id": id,
                            "event": "error",
                            "kind": stop_reason,
                            "error": error_detail.unwrap_or_else(|| stop_reason.to_string()),
                            "text": text,
                            "token_ids": token_ids,
                            "successful": successful,
                            "state": state,
                            "bounded": report,
                            "request_elapsed_ns": request_elapsed_ns,
                        }),
                    )?,
                }
            }
            "release_mapping_pages" => {
                let Some(service) = direct_service_mut(&mut owner, &mut output, id)? else {
                    continue;
                };
                match service.release_resident_mapping_pages() {
                    Ok(()) => write_event(
                        &mut output,
                        serde_json::json!({
                            "id": id,
                            "event": "result",
                            "status": service.status(),
                            "mapping_residency": service.mapping_residency_observation(),
                        }),
                    )?,
                    Err(error) => write_event(
                        &mut output,
                        serde_json::json!({
                            "id": id,
                            "event": "error",
                            "kind": error_kind(&error),
                            "error": error.to_string(),
                            "state": service.state(),
                        }),
                    )?,
                }
            }
            "session_open" => {
                if let Some(ServerOwner::Session(active)) = owner.as_ref() {
                    write_session_active_error(&mut output, id, active)?;
                    continue;
                }
                if request.session_id.is_some() {
                    write_event(
                        &mut output,
                        serde_json::json!({
                            "id": id,
                            "event": "error",
                            "kind": "invalid_request",
                            "error": "session_open allocates a new session_id; omit session_id",
                        }),
                    )?;
                    continue;
                }
                let policy = request.session_policy.clone().unwrap_or_default();
                if let Err(error) = validate_protocol_session_policy(&policy) {
                    write_session_protocol_error(
                        &mut output,
                        id,
                        SessionProtocolErrorCode::InvalidSessionPolicy,
                        error,
                    )?;
                    continue;
                }
                let Some(next_id) = next_session_id.checked_add(1) else {
                    write_session_protocol_error(
                        &mut output,
                        id,
                        SessionProtocolErrorCode::InternalState,
                        "session id space exhausted",
                    )?;
                    continue;
                };
                let Some(ServerOwner::Direct(service)) = owner.take() else {
                    write_session_protocol_error(
                        &mut output,
                        id,
                        SessionProtocolErrorCode::InternalState,
                        "direct service unavailable for session_open",
                    )?;
                    continue;
                };
                let session_id = next_session_id;
                next_session_id = next_id;
                let session = ExecutionSession::open(service, policy);
                let snapshot = session.snapshot();
                let budget = session.budget_status();
                let state = session.state();
                let open_error = snapshot.last_error.clone();
                owner = Some(ServerOwner::Session(ActiveSession {
                    session_id,
                    session,
                }));
                if state != ExecutionSessionState::Ready {
                    write_event(
                        &mut output,
                        serde_json::json!({
                            "id": id,
                            "event": "error",
                            "kind": SessionProtocolErrorCode::SessionOpenFailed.label(),
                            "error": open_error.unwrap_or_else(|| {
                                format!("session open ended in state {:?}", state)
                            }),
                            "session_id": session_id,
                            "session": snapshot,
                            "budget": budget,
                        }),
                    )?;
                } else {
                    write_event(
                        &mut output,
                        serde_json::json!({
                            "id": id,
                            "event": "result",
                            "session_id": session_id,
                            "session": snapshot,
                            "budget": budget,
                        }),
                    )?;
                }
            }
            "session_status" => {
                let Some(active) =
                    require_active_session(&mut owner, &mut output, id, request.session_id)?
                else {
                    continue;
                };
                let session_id = active.session_id;
                let snapshot = active.session.snapshot();
                let budget = active.session.budget_status();
                write_event(
                    &mut output,
                    serde_json::json!({
                        "id": id,
                        "event": "result",
                        "session_id": session_id,
                        "session": snapshot,
                        "budget": budget,
                    }),
                )?;
            }
            "session_request" => {
                let Some(active) =
                    require_active_session(&mut owner, &mut output, id, request.session_id)?
                else {
                    continue;
                };
                let session_id = active.session_id;
                let request_started = std::time::Instant::now();
                let bounded_request = match bounded_request_from_line(&request) {
                    Ok(request) => request,
                    Err(error) => {
                        write_event(
                            &mut output,
                            serde_json::json!({
                                "id": id,
                                "event": "error",
                                "kind": "invalid_request",
                                "error": error,
                                "session_id": session_id,
                            }),
                        )?;
                        continue;
                    }
                };
                cancel.store(false, Ordering::Relaxed);
                let mut sink_error = None;
                let outcome = active
                    .session
                    .execute_bounded(bounded_request, &cancel, |piece| {
                        if let Err(error) = write_event(
                            &mut output,
                            serde_json::json!({
                                "id": id,
                                "event": "token",
                                "session_id": session_id,
                                "text": piece,
                            }),
                        ) {
                            sink_error = Some(error);
                            return Err("transport closed".to_string());
                        }
                        Ok(())
                    });
                if let Some(error) = sink_error {
                    return Err(ServiceServerError::Io(error.to_string()));
                }
                let request_elapsed_ns = request_started.elapsed().as_nanos() as u64;
                let budget = active.session.budget_status();
                let SessionRequestOutcome {
                    sequence,
                    accepted,
                    rejection,
                    bounded,
                    record,
                    state_after,
                    health_after,
                    session_elapsed_ms,
                } = outcome;
                if !accepted {
                    let detail = rejection
                        .as_ref()
                        .map(|rejection| rejection.detail.clone())
                        .unwrap_or_else(|| "session request rejected".to_string());
                    write_event(
                        &mut output,
                        serde_json::json!({
                            "id": id,
                            "event": "error",
                            "kind": SessionProtocolErrorCode::SessionRejected.label(),
                            "error": detail,
                            "session_id": session_id,
                            "sequence": sequence,
                            "accepted": false,
                            "rejection": rejection,
                            "record": record,
                            "budget": budget,
                            "state_after": state_after,
                            "health_after": health_after,
                            "session_elapsed_ms": session_elapsed_ms,
                            "request_elapsed_ns": request_elapsed_ns,
                        }),
                    )?;
                    continue;
                }
                let text = record.text.clone();
                let token_ids = record.token_ids.clone();
                let stats = bounded
                    .as_ref()
                    .and_then(|report| report.generation.as_ref())
                    .map(|generation| generation.stats.clone());
                let successful = record.successful;
                let stop_reason = record.stop_reason;
                let error_detail = record
                    .error
                    .clone()
                    .or_else(|| bounded.as_ref().and_then(|report| report.error.clone()));
                match record.outcome {
                    Some(GenerationOutcome::Completed) => write_event(
                        &mut output,
                        serde_json::json!({
                            "id": id,
                            "event": "done",
                            "session_id": session_id,
                            "sequence": sequence,
                            "accepted": true,
                            "successful": successful,
                            "text": text,
                            "token_ids": token_ids,
                            "stats": stats,
                            "bounded": bounded,
                            "record": record,
                            "budget": budget,
                            "state_after": state_after,
                            "health_after": health_after,
                            "session_elapsed_ms": session_elapsed_ms,
                            "request_elapsed_ns": request_elapsed_ns,
                        }),
                    )?,
                    Some(GenerationOutcome::Cancelled) => write_event(
                        &mut output,
                        serde_json::json!({
                            "id": id,
                            "event": "cancelled",
                            "session_id": session_id,
                            "sequence": sequence,
                            "accepted": true,
                            "successful": successful,
                            "text": text,
                            "token_ids": token_ids,
                            "bounded": bounded,
                            "record": record,
                            "budget": budget,
                            "state_after": state_after,
                            "health_after": health_after,
                            "session_elapsed_ms": session_elapsed_ms,
                            "request_elapsed_ns": request_elapsed_ns,
                        }),
                    )?,
                    _ => {
                        let kind = stop_reason
                            .map(|reason| reason.label())
                            .unwrap_or("other_error");
                        write_event(
                            &mut output,
                            serde_json::json!({
                                "id": id,
                                "event": "error",
                                "kind": kind,
                                "error": error_detail.unwrap_or_else(|| kind.to_string()),
                                "session_id": session_id,
                                "sequence": sequence,
                                "accepted": true,
                                "successful": successful,
                                "text": text,
                                "token_ids": token_ids,
                                "stats": stats,
                                "bounded": bounded,
                                "record": record,
                                "budget": budget,
                                "state_after": state_after,
                                "health_after": health_after,
                                "session_elapsed_ms": session_elapsed_ms,
                                "request_elapsed_ns": request_elapsed_ns,
                            }),
                        )?;
                    }
                }
            }
            "session_reset_context" => {
                let Some(active) =
                    require_active_session(&mut owner, &mut output, id, request.session_id)?
                else {
                    continue;
                };
                let session_id = active.session_id;
                let state = active.session.state();
                if !matches!(
                    state,
                    ExecutionSessionState::Ready | ExecutionSessionState::NeedsContextReset
                ) {
                    let snapshot = active.session.snapshot();
                    let budget = active.session.budget_status();
                    write_event(
                        &mut output,
                        serde_json::json!({
                            "id": id,
                            "event": "error",
                            "kind": SessionProtocolErrorCode::InvalidSessionTransition.label(),
                            "error": format!(
                                "context reset is not allowed in session state {:?}; use session_complete/session_cancel to close the session",
                                state
                            ),
                            "session_id": session_id,
                            "session": snapshot,
                            "budget": budget,
                        }),
                    )?;
                    continue;
                }
                let report = active.session.reset_context();
                let report_success = report.success;
                let report_error = report.error.clone();
                let snapshot = active.session.snapshot();
                let budget = active.session.budget_status();
                if report_success {
                    write_event(
                        &mut output,
                        serde_json::json!({
                            "id": id,
                            "event": "result",
                            "session_id": session_id,
                            "report": report,
                            "session": snapshot,
                            "budget": budget,
                        }),
                    )?;
                } else {
                    write_event(
                        &mut output,
                        serde_json::json!({
                            "id": id,
                            "event": "error",
                            "kind": SessionProtocolErrorCode::SessionOperationFailed.label(),
                            "error": report_error.unwrap_or_else(|| "context reset failed".to_string()),
                            "session_id": session_id,
                            "report": report,
                            "session": snapshot,
                            "budget": budget,
                        }),
                    )?;
                }
            }
            "session_release_mapping_pages" => {
                let Some(active) =
                    require_active_session(&mut owner, &mut output, id, request.session_id)?
                else {
                    continue;
                };
                let session_id = active.session_id;
                let state = active.session.state();
                if state != ExecutionSessionState::Ready {
                    let snapshot = active.session.snapshot();
                    let budget = active.session.budget_status();
                    write_event(
                        &mut output,
                        serde_json::json!({
                            "id": id,
                            "event": "error",
                            "kind": SessionProtocolErrorCode::InvalidSessionTransition.label(),
                            "error": format!(
                                "mapping page release is not allowed in session state {:?}; use session_reset_context when requires_reset or session_complete/session_cancel",
                                state
                            ),
                            "session_id": session_id,
                            "session": snapshot,
                            "budget": budget,
                        }),
                    )?;
                    continue;
                }
                let report = active.session.release_resident_mapping_pages();
                let report_success = report.success;
                let report_error = report.error.clone();
                let snapshot = active.session.snapshot();
                let budget = active.session.budget_status();
                if report_success {
                    write_event(
                        &mut output,
                        serde_json::json!({
                            "id": id,
                            "event": "result",
                            "session_id": session_id,
                            "report": report,
                            "session": snapshot,
                            "budget": budget,
                        }),
                    )?;
                } else {
                    write_event(
                        &mut output,
                        serde_json::json!({
                            "id": id,
                            "event": "error",
                            "kind": SessionProtocolErrorCode::SessionOperationFailed.label(),
                            "error": report_error.unwrap_or_else(|| "mapping page release failed".to_string()),
                            "session_id": session_id,
                            "report": report,
                            "session": snapshot,
                            "budget": budget,
                        }),
                    )?;
                }
            }
            "session_complete" | "session_cancel" => {
                let session_id = {
                    let Some(active) =
                        require_active_session(&mut owner, &mut output, id, request.session_id)?
                    else {
                        continue;
                    };
                    active.session_id
                };
                let Some(ServerOwner::Session(mut active)) = owner.take() else {
                    write_session_protocol_error(
                        &mut output,
                        id,
                        SessionProtocolErrorCode::InternalState,
                        "active session unavailable during cleanup",
                    )?;
                    continue;
                };
                let terminal_reason = if request.command.as_str() == "session_complete" {
                    "completed"
                } else {
                    "cancelled"
                };
                let unload_report = active.session.unload();
                let cleanup_ok = session_unload_cleanup_ok(&unload_report);
                let cleanup_error = if cleanup_ok {
                    None
                } else {
                    Some(format!(
                        "session cleanup verification failed: state_after={:?} model_present_after={} session_present_after={} tokenizer_present_after={} errors={:?}",
                        unload_report.state_after,
                        unload_report.model_present_after,
                        unload_report.session_present_after,
                        unload_report.tokenizer_present_after,
                        unload_report.errors
                    ))
                };
                let snapshot = active.session.snapshot();
                let budget = active.session.budget_status();
                let service = active.session.into_service();
                owner = Some(ServerOwner::Direct(service));
                if cleanup_ok {
                    write_event(
                        &mut output,
                        serde_json::json!({
                            "id": id,
                            "event": "result",
                            "session_id": session_id,
                            "terminal_reason": terminal_reason,
                            "cleanup_ok": true,
                            "unload_report": unload_report,
                            "session": snapshot,
                            "budget": budget,
                        }),
                    )?;
                } else {
                    write_event(
                        &mut output,
                        serde_json::json!({
                            "id": id,
                            "event": "error",
                            "kind": SessionProtocolErrorCode::SessionCleanupFailed.label(),
                            "error": cleanup_error.unwrap_or_else(|| {
                                "session cleanup verification failed".to_string()
                            }),
                            "session_id": session_id,
                            "terminal_reason": terminal_reason,
                            "cleanup_ok": false,
                            "unload_report": unload_report,
                            "session": snapshot,
                            "budget": budget,
                        }),
                    )?;
                }
            }
            "cancel" => {
                cancel.store(true, Ordering::Relaxed);
                write_event(
                    &mut output,
                    serde_json::json!({
                        "id": id,
                        "event": "result",
                        "cancelled": true,
                    }),
                )?;
            }
            _ => write_event(
                &mut output,
                serde_json::json!({
                    "id": id,
                    "event": "error",
                    "kind": "unknown_command",
                    "error": format!("unknown command '{}'", request.command),
                }),
            )?,
        }
    }
    Ok(())
}

fn bounded_request_from_line(request: &LineRequest) -> Result<BoundedGenerationRequest, String> {
    let prompt = if request.prompt.is_empty() {
        None
    } else {
        Some(request.prompt.clone())
    };
    let prompt_tokens = request.prompt_tokens.clone();
    if prompt.is_some() && prompt_tokens.is_some() {
        return Err("supply either 'prompt' or 'prompt_tokens', not both".to_string());
    }
    if prompt.is_none() && prompt_tokens.is_none() {
        return Err(
            "bounded request requires exactly one of 'prompt' or 'prompt_tokens'".to_string(),
        );
    }
    let bounded = BoundedGenerationRequest {
        prompt,
        prompt_tokens,
        max_generated_tokens: request.max_generated_tokens.unwrap_or(request.max_tokens),
        max_prompt_tokens: request.max_prompt_tokens,
        temperature: request.temperature,
        top_k: request.top_k,
        top_p: request.top_p,
        seed: request.seed,
        stop_tokens: request.stop_tokens.clone(),
        timeout_ms: request.timeout_ms,
        resource_limits: request.resource_limits.clone().unwrap_or_default(),
        context_reuse: request.context_reuse,
        observation_profile: request.observation_profile,
    };
    bounded.validate()?;
    Ok(bounded)
}

fn legacy_generate_rejects_bounded_only(request: &LineRequest) -> Option<String> {
    if request.max_generated_tokens.is_some()
        || request.max_prompt_tokens.is_some()
        || request.timeout_ms.is_some()
        || request.resource_limits.is_some()
        || request.context_reuse != ContextReusePolicy::ServiceDefault
        || request.observation_profile != ObservationProfile::Full
    {
        Some(
            "bounded-only fields (max_generated_tokens, max_prompt_tokens, timeout_ms, resource_limits, context_reuse, observation_profile) require command 'generate_bounded'"
                .to_string(),
        )
    } else {
        None
    }
}

fn write_service_result<W: Write>(
    output: &mut W,
    id: u64,
    result: Result<(), ServiceError>,
    service: &InferenceService,
) -> Result<(), ServiceServerError> {
    match result {
        Ok(()) => write_event(
            output,
            serde_json::json!({
                "id": id,
                "event": "result",
                "status": service.status(),
            }),
        ),
        Err(error) => write_event(
            output,
            serde_json::json!({
                "id": id,
                "event": "error",
                "kind": error_kind(&error),
                "error": error.to_string(),
                "state": service.state(),
            }),
        ),
    }
}

fn write_event<W: Write>(
    output: &mut W,
    value: serde_json::Value,
) -> Result<(), ServiceServerError> {
    serde_json::to_writer(&mut *output, &value)
        .map_err(|error| ServiceServerError::Io(error.to_string()))?;
    output
        .write_all(b"\n")
        .map_err(|error| ServiceServerError::Io(error.to_string()))?;
    output
        .flush()
        .map_err(|error| ServiceServerError::Io(error.to_string()))
}

fn error_kind(error: &ServiceError) -> &'static str {
    match error {
        ServiceError::InvalidState { .. } => "invalid_state",
        ServiceError::Configuration(_) => "configuration",
        ServiceError::Model(_) => "model",
        ServiceError::Tokenizer(_) => "tokenizer",
        ServiceError::Context(_) => "context",
        ServiceError::Execution(_) => "execution",
        ServiceError::UnsupportedExecution(_) => "unsupported_execution",
        ServiceError::Replacement { .. } => "replacement",
        ServiceError::Cancelled => "cancelled",
        ServiceError::Sink(_) => "transport",
        ServiceError::Operational(_) => "operational",
        ServiceError::AdmissionRejected(_) => "admission_rejected",
        ServiceError::BoundedCpuAdmissionRejected(_) => "bounded_cpu_admission_rejected",
        ServiceError::GpuExecutionAdmissionRejected(_) => "gpu_execution_admission_rejected",
    }
}

/// True when the service has a reusable context in a testable state.
pub fn is_ready(service: &InferenceService) -> bool {
    service.state() == ServiceState::Ready
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_defaults_are_bounded() {
        let request: LineRequest =
            serde_json::from_str(r#"{"command":"generate","prompt":"x"}"#).unwrap();
        assert_eq!(request.max_tokens, 32);
        assert_eq!(request.temperature, 0.0);
        assert!(request.prompt_tokens.is_none());
        assert!(request.seed.is_none());
        assert!(request.stop_tokens.is_empty());
        assert_eq!(request.context_reuse, ContextReusePolicy::ServiceDefault);
        assert_eq!(request.observation_profile, ObservationProfile::Full);
        assert!(request.session_id.is_none());
        assert!(request.session_policy.is_none());
    }

    #[test]
    fn session_open_request_parses_policy_and_session_request_reuses_bounded_fields() {
        let open: LineRequest = serde_json::from_str(
            r#"{"command":"session_open","session_policy":{"max_requests":4,"max_total_generated_tokens":16,"max_session_duration_ms":60000,"resource_limits":{"max_anonymous_bytes":4096},"context_reuse":"allow_prefix_reuse"}}"#,
        )
        .unwrap();
        let policy = open.session_policy.expect("session policy");
        assert_eq!(policy.max_requests, 4);
        assert_eq!(policy.max_total_generated_tokens, Some(16));
        assert_eq!(policy.max_session_duration_ms, Some(60000));
        assert_eq!(policy.resource_limits.max_anonymous_bytes, Some(4096));
        assert!(validate_protocol_session_policy(&policy).is_ok());
        let request: LineRequest = serde_json::from_str(
            r#"{"command":"session_request","session_id":7,"prompt_tokens":[1,2],"max_generated_tokens":3,"seed":9,"stop_tokens":[4]}"#,
        )
        .unwrap();
        assert_eq!(request.session_id, Some(7));
        let bounded = bounded_request_from_line(&request).unwrap();
        assert_eq!(bounded.max_generated_tokens, 3);
        assert_eq!(bounded.seed, Some(9));
        assert_eq!(bounded.stop_tokens, vec![4]);
    }

    #[test]
    fn protocol_session_policy_bound_is_enforced() {
        let policy = ExecutionSessionPolicy::default();
        assert!(validate_protocol_session_policy(&policy).is_ok());
        let mut too_many = policy.clone();
        too_many.max_requests = MAX_SESSION_PROTOCOL_REQUESTS + 1;
        assert!(validate_protocol_session_policy(&too_many).is_err());
        let mut zero_requests = policy;
        zero_requests.max_requests = 0;
        assert!(validate_protocol_session_policy(&zero_requests).is_err());
    }

    #[test]
    fn session_cleanup_verification_detects_errors_and_residual_state() {
        let clean: ServiceUnloadReport = serde_json::from_value(serde_json::json!({
            "schema_version": 1,
            "previous_state": "ready",
            "model_instance_id": null,
            "context_id": null,
            "model_lifetime": null,
            "context_lifetime": null,
            "mapping_paths": [],
            "mapping_before": null,
            "mapping_after": {
                "mapping_count": 0,
                "mapped_bytes": 0,
                "rss_bytes": 0,
                "pss_bytes": 0,
                "shared_clean_bytes": 0,
                "private_clean_bytes": 0,
                "private_dirty_bytes": 0,
                "anonymous_bytes": 0
            },
            "process_rss_before_bytes": null,
            "process_rss_after_bytes": null,
            "process_pss_before_bytes": null,
            "process_pss_after_bytes": null,
            "process_anonymous_before_bytes": null,
            "process_anonymous_after_bytes": null,
            "model_present_after": false,
            "session_present_after": false,
            "tokenizer_present_after": false,
            "state_after": "terminated",
            "errors": [],
            "notes": []
        }))
        .expect("clean unload report fixture");
        assert!(session_unload_cleanup_ok(&clean));

        let mut with_error = clean.clone();
        with_error.errors.push("cleanup error".to_string());
        assert!(!session_unload_cleanup_ok(&with_error));

        let mut model_present = clean.clone();
        model_present.model_present_after = true;
        assert!(!session_unload_cleanup_ok(&model_present));

        let mut session_present = clean.clone();
        session_present.session_present_after = true;
        assert!(!session_unload_cleanup_ok(&session_present));

        let mut tokenizer_present = clean.clone();
        tokenizer_present.tokenizer_present_after = true;
        assert!(!session_unload_cleanup_ok(&tokenizer_present));

        let mut mapping_residual = clean.clone();
        mapping_residual
            .mapping_after
            .as_mut()
            .expect("mapping")
            .mapping_count = 1;
        assert!(!session_unload_cleanup_ok(&mapping_residual));

        let mut mapped_residual = clean.clone();
        mapped_residual
            .mapping_after
            .as_mut()
            .expect("mapping")
            .mapped_bytes = 4096;
        assert!(!session_unload_cleanup_ok(&mapped_residual));

        let mut not_terminated = clean;
        not_terminated.state_after = ServiceState::Ready;
        assert!(!session_unload_cleanup_ok(&not_terminated));
    }

    #[test]
    fn session_protocol_error_codes_are_stable() {
        assert_eq!(
            SessionProtocolErrorCode::MissingSessionId.label(),
            "missing_session_id"
        );
        assert_eq!(
            SessionProtocolErrorCode::NoActiveSession.label(),
            "no_active_session"
        );
        assert_eq!(
            SessionProtocolErrorCode::InvalidSessionId.label(),
            "invalid_session_id"
        );
        assert_eq!(
            SessionProtocolErrorCode::SessionActive.label(),
            "session_active"
        );
        assert_eq!(
            SessionProtocolErrorCode::InvalidSessionPolicy.label(),
            "invalid_session_policy"
        );
        assert_eq!(
            SessionProtocolErrorCode::InvalidSessionTransition.label(),
            "invalid_session_transition"
        );
        assert_eq!(
            SessionProtocolErrorCode::SessionRejected.label(),
            "session_rejected"
        );
        assert_eq!(
            SessionProtocolErrorCode::SessionCleanupFailed.label(),
            "session_cleanup_failed"
        );
    }

    #[test]
    fn bounded_request_maps_service_fields_and_validates_exclusivity() {
        let request: LineRequest = serde_json::from_str(
            r#"{"command":"generate_bounded","prompt_tokens":[1,2],"max_generated_tokens":7,"seed":42,"stop_tokens":[3],"timeout_ms":1000,"context_reuse":"full_kv_reset","observation_profile":"performance","resource_limits":{"max_anonymous_bytes":4096}}"#,
        )
        .unwrap();
        let bounded = bounded_request_from_line(&request).unwrap();
        assert_eq!(bounded.prompt_tokens, Some(vec![1, 2]));
        assert_eq!(bounded.max_generated_tokens, 7);
        assert_eq!(bounded.seed, Some(42));
        assert_eq!(bounded.stop_tokens, vec![3]);
        assert_eq!(bounded.timeout_ms, Some(1000));
        assert_eq!(bounded.context_reuse, ContextReusePolicy::FullKvReset);
        assert_eq!(bounded.observation_profile, ObservationProfile::Performance);
        assert_eq!(bounded.resource_limits.max_anonymous_bytes, Some(4096));
        let both: LineRequest = serde_json::from_str(
            r#"{"command":"generate_bounded","prompt":"x","prompt_tokens":[1]}"#,
        )
        .unwrap();
        assert!(bounded_request_from_line(&both).is_err());
        let neither: LineRequest =
            serde_json::from_str(r#"{"command":"generate_bounded"}"#).unwrap();
        assert!(bounded_request_from_line(&neither).is_err());
    }

    #[test]
    fn legacy_generate_rejects_bounded_only_fields() {
        let plain: LineRequest = serde_json::from_str(
            r#"{"command":"generate","prompt":"x","seed":7,"stop_tokens":[2]}"#,
        )
        .unwrap();
        assert!(legacy_generate_rejects_bounded_only(&plain).is_none());
        let guarded: LineRequest =
            serde_json::from_str(r#"{"command":"generate","prompt":"x","timeout_ms":1000}"#)
                .unwrap();
        assert!(legacy_generate_rejects_bounded_only(&guarded).is_some());
    }

    #[test]
    fn request_accepts_stage_pipeline_fields() {
        let request: LineRequest = serde_json::from_str(
            r#"{"command":"stage_prepare","layers":[0,1],"budget_bytes":1048576,"auto":false,"safety_margin_bytes":4096}"#,
        )
        .unwrap();
        assert_eq!(request.layers, vec![0, 1]);
        assert_eq!(request.budget_bytes, Some(1_048_576));
        assert!(!request.auto);
        assert_eq!(request.safety_margin_bytes, Some(4096));
    }

    #[test]
    fn request_accepts_explicit_prompt_tokens() {
        let request: LineRequest = serde_json::from_str(
            r#"{"command":"generate","prompt_tokens":[1,2,3],"max_tokens":2}"#,
        )
        .unwrap();
        assert_eq!(request.prompt_tokens, Some(vec![1, 2, 3]));
        assert_eq!(request.max_tokens, 2);
    }

    #[test]
    fn error_kinds_are_explicit() {
        assert_eq!(error_kind(&ServiceError::Cancelled), "cancelled");
        assert_eq!(
            error_kind(&ServiceError::Execution("x".to_string())),
            "execution"
        );
    }
}
