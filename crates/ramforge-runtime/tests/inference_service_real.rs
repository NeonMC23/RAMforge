//! Real CPU inference-service validation. Requires FORGE_TEST_MODEL and native.

use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

use ramforge_runtime::{
    collect_machine_profile, model_requirements, BoundedGenerationRequest, ContextReusePolicy,
    CustomRuntimeRequest, ExecutionSession, ExecutionSessionHealth, ExecutionSessionPolicy,
    ExecutionSessionState, GenerationContextDisposition, GenerationOptions, GenerationOutcome,
    GenerationResourceLimits, GenerationStopReason, HybridPipelineStage, InferenceService,
    MachineProfileConfig, ModelRequirementConfig, ObservationProfile, RuntimePlan,
    RuntimeProfileKind, ServiceError, ServiceState, SessionContextReusePolicy,
    TokenGenerationOptions,
};

fn fixture() -> Option<PathBuf> {
    let path = PathBuf::from(std::env::var_os("FORGE_TEST_MODEL")?);
    path.is_file().then_some(path)
}

fn service_for(path: &std::path::Path, context: u32, prefix_reuse: bool) -> InferenceService {
    service_for_threads(path, context, prefix_reuse, 4)
}

fn service_for_threads(
    path: &std::path::Path,
    context: u32,
    prefix_reuse: bool,
    threads: u32,
) -> InferenceService {
    let model_set = ramforge_core::discover_model_set(path).expect("model set");
    let gguf = model_set.merged_model();
    let requirements = model_requirements(
        &gguf,
        ModelRequirementConfig {
            context_tokens: context,
            batch_tokens: 1,
            kv_bytes_per_element: 2,
        },
    );
    let machine = collect_machine_profile(&MachineProfileConfig {
        model_path: Some(path.to_path_buf()),
        ram_budget_bytes: Some(2 * 1024 * 1024 * 1024),
        ..MachineProfileConfig::default()
    });
    let plan = RuntimePlan::resolve(
        &machine,
        &requirements,
        path.to_string_lossy().as_ref(),
        RuntimeProfileKind::Custom,
        &CustomRuntimeRequest {
            context_tokens: Some(context),
            batch_tokens: Some(1),
            threads: Some(threads),
            load_mode: Some("mmap".to_string()),
            no_repack: Some(true),
            device: Some("cpu".to_string()),
            gpu_layers: Some(0),
        },
    )
    .expect("plan");
    let mut service = InferenceService::new(plan)
        .expect("service")
        .with_prefix_reuse(prefix_reuse);
    service.load().expect("load");
    service.create_session().expect("session");
    service
}

fn generate_ids(service: &mut InferenceService, prompt: &str, max_tokens: u32) -> (Vec<u32>, u64) {
    let cancel = AtomicBool::new(false);
    let report = service
        .generate(
            &GenerationOptions {
                prompt: prompt.to_string(),
                max_tokens,
                temperature: 0.0,
                top_k: None,
                top_p: None,
            },
            &cancel,
            |_| Ok(()),
        )
        .expect("generation");
    (report.token_ids, report.stats.prompt_reused_tokens)
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL and a native build"]
fn prefix_reuse_matches_fresh_generation() {
    let Some(path) = fixture() else {
        eprintln!("SKIP: FORGE_TEST_MODEL not set");
        return;
    };
    let first = "The capital of France is";
    let second = "The capital of France is Paris. The capital of Germany is";
    let mut reused_service = service_for(&path, 256, true);
    let _ = generate_ids(&mut reused_service, first, 4);
    let (reused_ids, reused_tokens) = generate_ids(&mut reused_service, second, 4);
    let mut fresh_service = service_for(&path, 256, false);
    let (fresh_ids, fresh_reused) = generate_ids(&mut fresh_service, second, 4);
    assert_eq!(fresh_reused, 0);
    assert!(reused_tokens > 0, "common prefix should be reused");
    assert_eq!(
        reused_ids, fresh_ids,
        "prefix reuse must not change greedy tokens"
    );
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL and a native build"]
fn service_executes_streams_and_reports_throughput() {
    let Some(path) = fixture() else {
        eprintln!("SKIP: FORGE_TEST_MODEL not set");
        return;
    };
    let model_set = ramforge_core::discover_model_set(&path).expect("model set");
    let gguf = model_set.merged_model();
    let requirements = model_requirements(
        &gguf,
        ModelRequirementConfig {
            context_tokens: 128,
            batch_tokens: 1,
            kv_bytes_per_element: 2,
        },
    );
    let machine = collect_machine_profile(&MachineProfileConfig {
        model_path: Some(path.clone()),
        ram_budget_bytes: Some(1024 * 1024 * 1024),
        ..MachineProfileConfig::default()
    });
    let plan = RuntimePlan::resolve(
        &machine,
        &requirements,
        path.to_string_lossy().as_ref(),
        RuntimeProfileKind::Custom,
        &CustomRuntimeRequest {
            context_tokens: Some(128),
            batch_tokens: Some(1),
            threads: Some(2),
            load_mode: Some("mmap".to_string()),
            no_repack: Some(true),
            device: None,
            gpu_layers: None,
        },
    )
    .expect("plan");
    let mut service = InferenceService::new(plan).expect("service");
    service.load().expect("load");
    service.create_session().expect("session");
    let status = service.status();
    assert!(status.effective_context_tokens.is_some());
    assert!(status.effective_batch_tokens.is_some());
    let cancel = AtomicBool::new(false);
    let mut pieces = String::new();
    let report = service
        .generate(
            &GenerationOptions {
                prompt: "The capital of France is".to_string(),
                max_tokens: 2,
                temperature: 0.0,
                top_k: None,
                top_p: None,
            },
            &cancel,
            |piece| {
                pieces.push_str(piece);
                Ok(())
            },
        )
        .expect("generation");
    assert!(report.stats.prompt_tokens > 0);
    assert!(report.stats.generated_tokens > 0);
    assert!(report.stats.generation_tokens_per_second > 0.0);
    assert!(report.stats.time_to_first_token_ns.is_some());
    assert_eq!(report.text, pieces);
    eprintln!(
        "service_generation prompt_tokens={} generated={} ttft_ns={:?} decode_ns={:?} decode_tps={:?}",
        report.stats.prompt_tokens,
        report.stats.generated_tokens,
        report.stats.time_to_first_token_ns,
        report.stats.decode_ns,
        report.stats.decode_tokens_per_second
    );
    service.unload();
}

fn bounded_request(
    prompt: Option<&str>,
    prompt_tokens: Option<Vec<u32>>,
    max_tokens: u32,
) -> BoundedGenerationRequest {
    BoundedGenerationRequest {
        prompt: prompt.map(str::to_string),
        prompt_tokens,
        max_generated_tokens: max_tokens,
        max_prompt_tokens: Some(16),
        temperature: 0.0,
        top_k: None,
        top_p: None,
        seed: None,
        stop_tokens: Vec::new(),
        timeout_ms: Some(60_000),
        resource_limits: GenerationResourceLimits {
            min_host_available_bytes: Some(128 * 1024 * 1024),
            max_anonymous_bytes: Some(4 * 1024 * 1024 * 1024),
            max_anonymous_growth_bytes: None,
            max_file_backed_resident_bytes: None,
            max_file_backed_growth_bytes: None,
        },
        context_reuse: ramforge_runtime::ContextReusePolicy::ServiceDefault,
        observation_profile: ObservationProfile::Full,
    }
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL and a native build"]
fn bounded_generation_fixture_contract() {
    let Some(path) = fixture() else {
        eprintln!("SKIP: FORGE_TEST_MODEL not set");
        return;
    };
    let mut service = service_for(&path, 256, true);
    let cancel = AtomicBool::new(false);
    let request = bounded_request(Some("The capital of France is"), None, 4);
    let mut streamed = String::new();
    let first = service.generate_bounded(&request, &cancel, |piece| {
        streamed.push_str(piece);
        Ok(())
    });
    assert!(first.successful, "failure: {:?}", first.error);
    assert_eq!(first.outcome, GenerationOutcome::Completed);
    assert_eq!(first.stop_reason, GenerationStopReason::MaxTokens);
    assert_eq!(first.state_after, ServiceState::Ready);
    assert_eq!(
        first.context_disposition,
        GenerationContextDisposition::Reusable
    );
    assert!(
        first.observation_errors.is_empty(),
        "observation errors: {:?}",
        first.observation_errors
    );
    let generation = first.generation.as_ref().expect("generation report");
    let prompt_len = first.prompt_tokens.as_ref().expect("prompt tokens").len() as u32;
    assert!(
        prompt_len >= 2,
        "fixture prompt should tokenize to at least two tokens"
    );
    assert_eq!(first.prompt_tokens_decoded, prompt_len);
    assert_eq!(first.continuation_tokens_decoded, 3);
    assert_eq!(first.observations.len() as u32, prompt_len + 3);
    assert_eq!(generation.token_ids.len(), 4);
    assert_eq!(generation.stats.generated_tokens, 4);
    assert_eq!(generation.stats.prompt_tokens, prompt_len as u64);
    assert_eq!(generation.stats.prompt_reused_tokens, 0);
    assert_eq!(generation.stats.stop_reason, "max_tokens");
    assert_eq!(generation.text, streamed);
    let non_streaming = service
        .decode_token_ids_with_provider_tokenizer(&generation.token_ids)
        .expect("provider decode");
    assert_eq!(non_streaming, generation.text);
    assert!(first.peaks.peak_anonymous_footprint_bytes.is_some());
    assert!(first.peaks.min_host_available_bytes.is_some());
    assert_eq!(first.emission_summary.sampled_tokens, 4);
    assert_eq!(first.emission_summary.emission_events, 5);
    assert!(first.emission_summary.finish_event_present);
    assert_eq!(first.emission_summary.sink_accepted_text, generation.text);
    assert_eq!(first.emissions.len(), 5);
    assert!(first
        .emissions
        .iter()
        .any(|event| event.source == ramforge_runtime::GenerationEmissionSource::Finish));
    for observation in &first.observations {
        assert!(observation.finite_logits_ok);
        assert!(observation.logits_len > 0);
    }
    // The observation progression is contiguous from position 0.
    let first_checksums: Vec<String> = first
        .observations
        .iter()
        .map(|observation| observation.logits_checksum_fnv1a64.clone())
        .collect();
    let first_tokens = generation.token_ids.clone();
    let first_text = generation.text.clone();

    // Same-context repeat with prefix reuse: prompt prefix is reused, token
    // IDs/text and the trailing observation checksums match the first run.
    let mut streamed_repeat = String::new();
    let repeat = service.generate_bounded(&request, &cancel, |piece| {
        streamed_repeat.push_str(piece);
        Ok(())
    });
    assert!(repeat.successful, "repeat failure: {:?}", repeat.error);
    let repeat_generation = repeat.generation.as_ref().expect("repeat generation");
    assert!(repeat_generation.stats.prompt_reused_tokens > 0);
    assert_eq!(repeat_generation.token_ids, first_tokens);
    assert_eq!(repeat_generation.text, first_text);
    assert_eq!(repeat_generation.text, streamed_repeat);
    assert_eq!(
        repeat.context_disposition,
        GenerationContextDisposition::Reusable
    );
    let tail = first_checksums.len().min(repeat.observations.len());
    let first_tail = &first_checksums[first_checksums.len() - tail..];
    let repeat_tail: Vec<String> = repeat
        .observations
        .iter()
        .take(tail)
        .map(|observation| observation.logits_checksum_fnv1a64.clone())
        .collect();
    assert_eq!(first_tail, repeat_tail.as_slice());

    // Fresh context: full observation checksums and tokens match again.
    service.create_session().expect("fresh context");
    let fresh = service.generate_bounded(&request, &cancel, |_| Ok(()));
    assert!(fresh.successful, "fresh failure: {:?}", fresh.error);
    assert_eq!(
        fresh
            .generation
            .as_ref()
            .expect("fresh generation")
            .token_ids,
        first_tokens
    );
    assert_eq!(
        fresh.generation.as_ref().expect("fresh generation").text,
        first_text
    );
    assert_eq!(
        fresh
            .observations
            .iter()
            .map(|observation| observation.logits_checksum_fnv1a64.clone())
            .collect::<Vec<_>>(),
        first_checksums
    );

    // Extra stop token: deterministic derived from the known continuation.
    let stop_token = first_tokens.get(1).copied().expect("second token");
    let mut stop_request = request.clone();
    stop_request.stop_tokens = vec![stop_token];
    let stopped = service.generate_bounded(&stop_request, &cancel, |_| Ok(()));
    assert!(stopped.successful, "stop failure: {:?}", stopped.error);
    assert_eq!(stopped.outcome, GenerationOutcome::Completed);
    assert_eq!(stopped.stop_reason, GenerationStopReason::StopToken);
    assert_eq!(
        stopped
            .generation
            .as_ref()
            .expect("stopped generation")
            .token_ids,
        first_tokens[..1]
    );

    // Pre-cancel: no native decode, unchanged context, zero prompt tokens
    // decoded; existing context remains reusable.
    let pre_cancel = AtomicBool::new(true);
    let cancelled = service.generate_bounded(&request, &pre_cancel, |_| Ok(()));
    assert_eq!(cancelled.outcome, GenerationOutcome::Cancelled);
    assert_eq!(cancelled.stop_reason, GenerationStopReason::Cancelled);
    assert_eq!(cancelled.prompt_tokens_decoded, 0);
    assert!(cancelled.observations.is_empty());
    assert_eq!(
        cancelled.context_disposition,
        GenerationContextDisposition::Unchanged
    );
    assert_eq!(cancelled.state_after, ServiceState::Ready);
    let after_pre_cancel = service.generate_bounded(&request, &cancel, |_| Ok(()));
    assert!(after_pre_cancel.successful);

    // Cancel during token generation: sink requests cancellation after the
    // first emitted piece; partial token is reported, KV is cleared and the
    // context remains reusable.
    let gen_cancel = AtomicBool::new(false);
    let mut pieces = 0usize;
    let mut cancel_request = request.clone();
    cancel_request.max_generated_tokens = 5;
    let cancelled_gen = service.generate_bounded(&cancel_request, &gen_cancel, |_| {
        pieces += 1;
        gen_cancel.store(true, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    });
    assert_eq!(cancelled_gen.outcome, GenerationOutcome::Cancelled);
    assert_eq!(cancelled_gen.stop_reason, GenerationStopReason::Cancelled);
    assert_eq!(
        cancelled_gen.context_disposition,
        GenerationContextDisposition::ReusableAfterKvClear
    );
    assert_eq!(cancelled_gen.state_after, ServiceState::Ready);
    assert_eq!(pieces, 1);
    assert_eq!(cancelled_gen.partial_token_ids, first_tokens[..1]);
    let after_cancel = service.generate_bounded(&request, &cancel, |_| Ok(()));
    assert!(
        after_cancel.successful,
        "post-cancel failure: {:?}",
        after_cancel.error
    );

    // Sink failure: partial token is reported, KV is cleared, context reusable.
    let mut sink_pieces = 0usize;
    let sink_failed = service.generate_bounded(&cancel_request, &cancel, |_| {
        sink_pieces += 1;
        Err("simulated sink failure".to_string())
    });
    assert_eq!(sink_failed.outcome, GenerationOutcome::Failed);
    assert_eq!(sink_failed.stop_reason, GenerationStopReason::SinkError);
    assert_eq!(
        sink_failed.context_disposition,
        GenerationContextDisposition::ReusableAfterKvClear
    );
    assert_eq!(sink_failed.partial_token_ids, first_tokens[..1]);
    assert_eq!(sink_pieces, 1);
    let after_sink = service.generate_bounded(&request, &cancel, |_| Ok(()));
    assert!(
        after_sink.successful,
        "post-sink failure: {:?}",
        after_sink.error
    );

    // Immediate resource-limit rejection before native decode; next request
    // succeeds with normal limits.
    let mut guard_request = request.clone();
    guard_request.resource_limits.min_host_available_bytes = Some(u64::MAX / 2);
    let resource_stop = service.generate_bounded(&guard_request, &cancel, |_| Ok(()));
    assert_eq!(resource_stop.outcome, GenerationOutcome::ResourceLimit);
    assert_eq!(
        resource_stop.stop_reason,
        GenerationStopReason::ResourceLimit
    );
    assert_eq!(resource_stop.prompt_tokens_decoded, 0);
    assert_eq!(
        resource_stop.context_disposition,
        GenerationContextDisposition::Unchanged
    );
    assert_eq!(resource_stop.state_after, ServiceState::Ready);
    let after_guard = service.generate_bounded(&request, &cancel, |_| Ok(()));
    assert!(
        after_guard.successful,
        "post-guard failure: {:?}",
        after_guard.error
    );

    // Prompt-processing timeout: a 200-token explicit prompt with a 1 ms
    // timeout must stop during prompt processing, clear KV and remain reusable.
    let timeout_request = BoundedGenerationRequest {
        prompt: None,
        prompt_tokens: Some(vec![1; 200]),
        max_generated_tokens: 2,
        max_prompt_tokens: Some(256),
        temperature: 0.0,
        top_k: None,
        top_p: None,
        seed: None,
        stop_tokens: Vec::new(),
        timeout_ms: Some(50),
        resource_limits: GenerationResourceLimits {
            min_host_available_bytes: Some(128 * 1024 * 1024),
            max_anonymous_bytes: Some(4 * 1024 * 1024 * 1024),
            max_anonymous_growth_bytes: None,
            max_file_backed_resident_bytes: None,
            max_file_backed_growth_bytes: None,
        },
        context_reuse: ramforge_runtime::ContextReusePolicy::ServiceDefault,
        observation_profile: ObservationProfile::Full,
    };
    let timed_out = service.generate_bounded(&timeout_request, &cancel, |_| Ok(()));
    assert_eq!(timed_out.outcome, GenerationOutcome::TimedOut);
    assert_eq!(timed_out.stop_reason, GenerationStopReason::Timeout);
    assert!(timed_out.prompt_tokens_decoded < 200);
    if timed_out.prompt_tokens_decoded == 0 {
        assert_eq!(
            timed_out.context_disposition,
            GenerationContextDisposition::Unchanged
        );
    } else {
        assert_eq!(
            timed_out.context_disposition,
            GenerationContextDisposition::ReusableAfterKvClear
        );
        assert_eq!(
            timed_out.observations.len() as u32,
            timed_out.prompt_tokens_decoded
        );
    }
    assert_eq!(timed_out.state_after, ServiceState::Ready);
    let after_timeout = service.generate_bounded(&request, &cancel, |_| Ok(()));
    assert!(
        after_timeout.successful,
        "post-timeout failure: {:?}",
        after_timeout.error
    );

    let unload = service.unload_with_report();
    assert_eq!(unload.state_after, ServiceState::Terminated);
    assert!(unload.errors.is_empty());
    assert!(!unload.model_present_after);
    assert!(!unload.session_present_after);
    assert!(!unload.tokenizer_present_after);
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL and a native build"]
fn bounded_generation_fixture_context_length_stop() {
    let Some(path) = fixture() else {
        eprintln!("SKIP: FORGE_TEST_MODEL not set");
        return;
    };
    let mut service = service_for(&path, 64, false);
    let cancel = AtomicBool::new(false);
    let request = BoundedGenerationRequest {
        prompt: None,
        prompt_tokens: Some(vec![1]),
        max_generated_tokens: 300,
        max_prompt_tokens: Some(16),
        temperature: 0.0,
        top_k: None,
        top_p: None,
        seed: None,
        stop_tokens: Vec::new(),
        timeout_ms: Some(60_000),
        resource_limits: GenerationResourceLimits {
            min_host_available_bytes: Some(128 * 1024 * 1024),
            max_anonymous_bytes: Some(4 * 1024 * 1024 * 1024),
            max_anonymous_growth_bytes: None,
            max_file_backed_resident_bytes: None,
            max_file_backed_growth_bytes: None,
        },
        context_reuse: ramforge_runtime::ContextReusePolicy::ServiceDefault,
        observation_profile: ObservationProfile::Full,
    };
    let report = service.generate_bounded(&request, &cancel, |_| Ok(()));
    assert!(report.successful, "failure: {:?}", report.error);
    assert_eq!(report.stop_reason, GenerationStopReason::ContextLength);
    let generation = report.generation.as_ref().expect("generation");
    assert!(generation.token_ids.len() < 300);
    assert!(generation.token_ids.len() <= generation.effective_context_tokens as usize);
    assert_eq!(report.state_after, ServiceState::Ready);
    service.unload();
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL and a native build"]
fn bounded_generation_fixture_mid_decode_resource_guard_and_invalid_input() {
    let Some(path) = fixture() else {
        eprintln!("SKIP: FORGE_TEST_MODEL not set");
        return;
    };
    let mut service = service_for(&path, 256, false);
    let cancel = AtomicBool::new(false);
    // Invalid explicit token is rejected before native decode.
    let invalid = BoundedGenerationRequest {
        prompt: None,
        prompt_tokens: Some(vec![u32::MAX]),
        max_generated_tokens: 2,
        max_prompt_tokens: Some(16),
        temperature: 0.0,
        top_k: None,
        top_p: None,
        seed: None,
        stop_tokens: Vec::new(),
        timeout_ms: Some(60_000),
        resource_limits: GenerationResourceLimits {
            min_host_available_bytes: Some(128 * 1024 * 1024),
            max_anonymous_bytes: Some(4 * 1024 * 1024 * 1024),
            max_anonymous_growth_bytes: None,
            max_file_backed_resident_bytes: None,
            max_file_backed_growth_bytes: None,
        },
        context_reuse: ramforge_runtime::ContextReusePolicy::ServiceDefault,
        observation_profile: ObservationProfile::Full,
    };
    let rejected = service.generate_bounded(&invalid, &cancel, |_| Ok(()));
    assert_eq!(rejected.outcome, GenerationOutcome::Failed);
    assert_eq!(rejected.stop_reason, GenerationStopReason::InvalidRequest);
    assert_eq!(
        rejected.context_disposition,
        GenerationContextDisposition::Unchanged
    );
    assert_eq!(rejected.prompt_tokens_decoded, 0);
    assert!(rejected.observations.is_empty());
    assert_eq!(rejected.state_after, ServiceState::Ready);

    // An impossible anonymous limit stops before native decode in a
    // deterministic way; the context is unchanged and remains reusable.
    let mut guarded = invalid;
    guarded.prompt_tokens = Some(vec![1, 1, 1, 1]);
    guarded.resource_limits.max_anonymous_bytes = Some(1);
    let limited = service.generate_bounded(&guarded, &cancel, |_| Ok(()));
    assert_eq!(limited.outcome, GenerationOutcome::ResourceLimit);
    assert_eq!(limited.stop_reason, GenerationStopReason::ResourceLimit);
    assert_eq!(limited.prompt_tokens_decoded, 0);
    assert_eq!(limited.state_after, ServiceState::Ready);
    assert_eq!(
        limited.context_disposition,
        GenerationContextDisposition::Unchanged
    );
    assert!(limited.observations.is_empty());
    assert!(limited.peaks.peak_anonymous_footprint_bytes.unwrap_or(0) > 1);

    // Context remains reusable after the guard stop.
    let normal = service.generate_bounded(
        &BoundedGenerationRequest {
            prompt: None,
            prompt_tokens: Some(vec![1]),
            max_generated_tokens: 2,
            max_prompt_tokens: Some(16),
            temperature: 0.0,
            top_k: None,
            top_p: None,
            seed: None,
            stop_tokens: Vec::new(),
            timeout_ms: Some(60_000),
            resource_limits: GenerationResourceLimits {
                min_host_available_bytes: Some(128 * 1024 * 1024),
                max_anonymous_bytes: Some(4 * 1024 * 1024 * 1024),
                max_anonymous_growth_bytes: None,
                max_file_backed_resident_bytes: None,
                max_file_backed_growth_bytes: None,
            },
            context_reuse: ramforge_runtime::ContextReusePolicy::ServiceDefault,
            observation_profile: ObservationProfile::Full,
        },
        &cancel,
        |_| Ok(()),
    );
    assert!(normal.successful, "post-guard failure: {:?}", normal.error);
    service.unload();
}

fn session_policy(
    max_requests: u32,
    max_total_generated_tokens: Option<u64>,
    context_reuse: SessionContextReusePolicy,
) -> ExecutionSessionPolicy {
    ExecutionSessionPolicy {
        max_requests,
        max_total_generated_tokens,
        max_session_duration_ms: None,
        resource_limits: GenerationResourceLimits {
            min_host_available_bytes: Some(128 * 1024 * 1024),
            max_anonymous_bytes: Some(4 * 1024 * 1024 * 1024),
            max_anonymous_growth_bytes: Some(512 * 1024 * 1024),
            max_file_backed_resident_bytes: None,
            max_file_backed_growth_bytes: None,
        },
        context_reuse,
        checkpoint_cache: None,
    }
}

fn session_text_request(
    prompt: &str,
    max_tokens: u32,
    reuse: ContextReusePolicy,
) -> BoundedGenerationRequest {
    BoundedGenerationRequest {
        prompt: Some(prompt.to_string()),
        prompt_tokens: None,
        max_generated_tokens: max_tokens,
        max_prompt_tokens: Some(16),
        temperature: 0.0,
        top_k: None,
        top_p: None,
        seed: None,
        stop_tokens: Vec::new(),
        timeout_ms: Some(60_000),
        resource_limits: GenerationResourceLimits {
            min_host_available_bytes: Some(128 * 1024 * 1024),
            max_anonymous_bytes: Some(4 * 1024 * 1024 * 1024),
            max_anonymous_growth_bytes: None,
            max_file_backed_resident_bytes: None,
            max_file_backed_growth_bytes: None,
        },
        context_reuse: reuse,
        observation_profile: ObservationProfile::Full,
    }
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL and a native build"]
fn execution_session_fixture_sustained_lifecycle_and_context_reuse() {
    let Some(path) = fixture() else {
        eprintln!("SKIP: FORGE_TEST_MODEL not set");
        return;
    };
    let service = service_for(&path, 256, true);
    let mut session = ExecutionSession::open(
        service,
        session_policy(20, None, SessionContextReusePolicy::AllowPrefixReuse),
    );
    assert_eq!(
        session.state(),
        ExecutionSessionState::Ready,
        "{:?}",
        session.snapshot().last_error
    );
    assert_eq!(session.health(), ExecutionSessionHealth::Healthy);
    assert!(
        session
            .capabilities()
            .context_reuse
            .prefix_kv_reuse_supported
    );
    let cancel = AtomicBool::new(false);

    let mut streamed = String::new();
    let first = session.execute_bounded(
        session_text_request(
            "The capital of France is",
            4,
            ContextReusePolicy::ServiceDefault,
        ),
        &cancel,
        |piece| {
            streamed.push_str(piece);
            Ok(())
        },
    );
    assert!(
        first.accepted && first.record.successful,
        "{:?}",
        first.record.error
    );
    let generation = first
        .bounded
        .as_ref()
        .expect("bounded")
        .generation
        .as_ref()
        .expect("generation");
    let first_tokens = generation.token_ids.clone();
    let first_text = generation.text.clone();
    let first_checksums: Vec<String> = first
        .bounded
        .as_ref()
        .expect("bounded")
        .observations
        .iter()
        .map(|observation| observation.logits_checksum_fnv1a64.clone())
        .collect();
    assert_eq!(streamed, first_text);
    assert_eq!(
        first
            .bounded
            .as_ref()
            .expect("bounded")
            .emission_summary
            .sink_accepted_text,
        first_text
    );
    assert!(
        first
            .bounded
            .as_ref()
            .expect("bounded")
            .emission_summary
            .finish_event_present
    );
    assert_eq!(first.record.prefix_reused_tokens, 0);
    assert_eq!(session.state(), ExecutionSessionState::Ready);

    // Same-context prefix reuse (dense fixture) succeeds and preserves output.
    let reused = session.execute_bounded(
        session_text_request(
            "The capital of France is",
            4,
            ContextReusePolicy::PrefixReuse,
        ),
        &cancel,
        |_| Ok(()),
    );
    assert!(
        reused.accepted && reused.record.successful,
        "{:?}",
        reused.record.error
    );
    assert!(reused.record.prefix_reused_tokens > 0);
    assert!(!reused.record.prefix_trim_fallback);
    assert_eq!(reused.record.token_ids, first_tokens);
    assert_eq!(reused.record.text, first_text);
    let reused_bounded = reused.bounded.as_ref().expect("reused bounded");
    assert!(
        reused_bounded
            .observations
            .iter()
            .any(|observation| observation.logits_checksum_fnv1a64
                == *first_checksums.last().unwrap())
    );

    // Fresh context reconstruction resets the context id and preserves output.
    let context_before = session.snapshot().context_id;
    let reset = session.reset_context();
    assert!(reset.success, "{:?}", reset.error);
    assert_eq!(session.state(), ExecutionSessionState::Ready);
    assert_ne!(session.snapshot().context_id, context_before);
    let fresh = session.execute_bounded(
        session_text_request(
            "The capital of France is",
            4,
            ContextReusePolicy::FullKvReset,
        ),
        &cancel,
        |_| Ok(()),
    );
    assert!(fresh.accepted && fresh.record.successful);
    assert_eq!(fresh.record.token_ids, first_tokens);
    assert_eq!(fresh.record.text, first_text);
    assert_eq!(
        fresh
            .bounded
            .as_ref()
            .expect("fresh bounded")
            .observations
            .iter()
            .map(|observation| observation.logits_checksum_fnv1a64.clone())
            .collect::<Vec<_>>(),
        first_checksums
    );

    // Pre-cancel, sink failure and request-level resource guard preserve the
    // session for subsequent requests.
    let pre_cancel = AtomicBool::new(true);
    let cancelled = session.execute_bounded(
        session_text_request(
            "The capital of France is",
            2,
            ContextReusePolicy::FullKvReset,
        ),
        &pre_cancel,
        |_| Ok(()),
    );
    assert!(cancelled.accepted);
    assert_eq!(
        cancelled
            .bounded
            .as_ref()
            .expect("cancelled bounded")
            .outcome,
        GenerationOutcome::Cancelled
    );
    assert_eq!(session.state(), ExecutionSessionState::Ready);

    let mut pieces = 0usize;
    let sink_failed = session.execute_bounded(
        session_text_request(
            "The capital of France is",
            4,
            ContextReusePolicy::FullKvReset,
        ),
        &cancel,
        |_| {
            pieces += 1;
            Err("simulated session sink failure".to_string())
        },
    );
    assert_eq!(
        sink_failed
            .bounded
            .as_ref()
            .expect("sink bounded")
            .stop_reason,
        GenerationStopReason::SinkError
    );
    assert_eq!(pieces, 1);
    assert_eq!(session.state(), ExecutionSessionState::Ready);

    let mut guard_request = session_text_request(
        "The capital of France is",
        2,
        ContextReusePolicy::FullKvReset,
    );
    guard_request.resource_limits.min_host_available_bytes = Some(u64::MAX / 2);
    let guarded = session.execute_bounded(guard_request, &cancel, |_| Ok(()));
    assert_eq!(
        guarded.bounded.as_ref().expect("guarded bounded").outcome,
        GenerationOutcome::ResourceLimit
    );
    assert_eq!(session.state(), ExecutionSessionState::Ready);

    let recovered = session.execute_bounded(
        session_text_request(
            "The capital of France is",
            2,
            ContextReusePolicy::FullKvReset,
        ),
        &cancel,
        |_| Ok(()),
    );
    assert!(recovered.accepted && recovered.record.successful);

    // Provider-safe mapping page release keeps the session usable.
    let release = session.release_resident_mapping_pages();
    assert!(release.success, "{:?}", release.error);
    assert_eq!(session.state(), ExecutionSessionState::Ready);
    let after_release = session.execute_bounded(
        session_text_request(
            "The capital of France is",
            2,
            ContextReusePolicy::FullKvReset,
        ),
        &cancel,
        |_| Ok(()),
    );
    assert!(after_release.accepted && after_release.record.successful);

    let snapshot = session.snapshot();
    assert_eq!(snapshot.accepted_requests, 8);
    assert_eq!(snapshot.completed_requests, 5);
    assert_eq!(snapshot.cancelled_requests, 1);
    assert_eq!(snapshot.resource_limit_requests, 1);
    assert_eq!(snapshot.failed_requests, 1);
    assert_eq!(snapshot.rejected_requests, 0);
    assert!(snapshot.resource_trend.len() >= 8);
    assert!(snapshot.last_mapping_release.is_some());
    let unload = session.unload();
    assert_eq!(unload.state_after, ServiceState::Terminated);
    assert!(unload.errors.is_empty());
    assert_eq!(session.snapshot().state, ExecutionSessionState::Terminated);
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL and a native build"]
fn execution_session_fixture_budgets_reuse_rejection_and_open_failures() {
    let Some(path) = fixture() else {
        eprintln!("SKIP: FORGE_TEST_MODEL not set");
        return;
    };
    // Token budget, request limit/exhaustion and unsupported prefix request.
    let service = service_for(&path, 256, false);
    let mut session = ExecutionSession::open(
        service,
        session_policy(4, Some(5), SessionContextReusePolicy::FullKvResetPerRequest),
    );
    assert_eq!(session.state(), ExecutionSessionState::Ready);
    assert!(
        !session
            .capabilities()
            .context_reuse
            .prefix_kv_reuse_supported
    );
    let cancel = AtomicBool::new(false);
    let first = session.execute_bounded(
        session_text_request(
            "The capital of France is",
            3,
            ContextReusePolicy::ServiceDefault,
        ),
        &cancel,
        |_| Ok(()),
    );
    assert!(first.accepted && first.record.successful);
    assert_eq!(
        first.record.effective_context_reuse,
        Some(ContextReusePolicy::FullKvReset)
    );
    let too_big = session.execute_bounded(
        session_text_request(
            "The capital of France is",
            3,
            ContextReusePolicy::FullKvReset,
        ),
        &cancel,
        |_| Ok(()),
    );
    assert!(!too_big.accepted);
    assert_eq!(
        too_big.rejection.as_ref().map(|rejection| rejection.code),
        Some(ramforge_runtime::SessionRequestRejectionCode::TokenBudget)
    );
    assert_eq!(session.state(), ExecutionSessionState::Ready);
    let unsupported = session.execute_bounded(
        session_text_request(
            "The capital of France is",
            1,
            ContextReusePolicy::PrefixReuse,
        ),
        &cancel,
        |_| Ok(()),
    );
    assert!(!unsupported.accepted);
    assert_eq!(
        unsupported
            .rejection
            .as_ref()
            .map(|rejection| rejection.code),
        Some(ramforge_runtime::SessionRequestRejectionCode::UnsupportedContextReuse)
    );
    assert_eq!(session.state(), ExecutionSessionState::Ready);
    let fills = session.execute_bounded(
        session_text_request(
            "The capital of France is",
            2,
            ContextReusePolicy::FullKvReset,
        ),
        &cancel,
        |_| Ok(()),
    );
    assert!(fills.accepted && fills.record.successful);
    assert_eq!(session.state(), ExecutionSessionState::Exhausted);
    assert!(session.snapshot().exhaustion.is_some());
    let rejected = session.execute_bounded(
        session_text_request(
            "The capital of France is",
            1,
            ContextReusePolicy::FullKvReset,
        ),
        &cancel,
        |_| Ok(()),
    );
    assert!(!rejected.accepted);
    assert_eq!(
        rejected.rejection.as_ref().map(|rejection| rejection.code),
        Some(ramforge_runtime::SessionRequestRejectionCode::Exhausted)
    );
    let reset = session.reset_context();
    assert!(!reset.success);
    let unload = session.unload();
    assert_eq!(unload.state_after, ServiceState::Terminated);
    assert!(unload.errors.is_empty());

    // Policy requesting prefix reuse on an unsupported service fails open.
    let service = service_for(&path, 256, false);
    let mut failed = ExecutionSession::open(
        service,
        session_policy(2, None, SessionContextReusePolicy::AllowPrefixReuse),
    );
    assert_eq!(failed.state(), ExecutionSessionState::Failed);
    assert!(failed
        .snapshot()
        .last_error
        .unwrap_or_default()
        .contains("prefix"));
    let unload = failed.unload();
    assert_eq!(unload.state_after, ServiceState::Terminated);

    // Policy resource limit rejected before load fails open without panic.
    let service = service_for(&path, 256, false);
    let mut policy = session_policy(2, None, SessionContextReusePolicy::FullKvResetPerRequest);
    policy.resource_limits.min_host_available_bytes = Some(u64::MAX / 2);
    let mut failed = ExecutionSession::open(service, policy);
    assert_eq!(failed.state(), ExecutionSessionState::Failed);
    assert!(failed
        .snapshot()
        .last_error
        .unwrap_or_default()
        .contains("resource policy"));
    let unload = failed.unload();
    assert_eq!(unload.state_after, ServiceState::Terminated);
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL and a native build"]
fn execution_session_fixture_performance_profile_and_timing_breakdown() {
    let Some(path) = fixture() else {
        eprintln!("SKIP: FORGE_TEST_MODEL not set");
        return;
    };
    let service = service_for(&path, 256, false);
    let mut session = ExecutionSession::open(
        service,
        session_policy(4, None, SessionContextReusePolicy::FullKvResetPerRequest),
    );
    assert_eq!(session.state(), ExecutionSessionState::Ready);
    let cancel = AtomicBool::new(false);

    let mut full_request = session_text_request(
        "The capital of France is",
        4,
        ContextReusePolicy::FullKvReset,
    );
    full_request.observation_profile = ObservationProfile::Full;
    let mut full_stream = String::new();
    let full = session.execute_bounded(full_request, &cancel, |piece| {
        full_stream.push_str(piece);
        Ok(())
    });
    assert!(
        full.accepted && full.record.successful,
        "{:?}",
        full.record.error
    );
    let full_bounded = full.bounded.as_ref().expect("full bounded report");
    assert_eq!(full_bounded.observation_profile, ObservationProfile::Full);
    assert!(full_bounded.timing_breakdown.total_request_ns > 0);
    assert!(full_bounded.timing_breakdown.prompt_tokenization_ns > 0);
    assert!(full_bounded.timing_breakdown.prompt_decode_ns > 0);
    assert!(full_bounded.timing_breakdown.continuation_decode_ns > 0);
    assert!(full_bounded.timing_breakdown.decode_observation_ns > 0);
    assert!(full_bounded.timing_breakdown.checkpoint_observation_ns > 0);
    assert!(full_bounded.timing_breakdown.decode_resource_observation_ns > 0);
    assert_eq!(
        full_bounded.timing_breakdown.prompt_decode_ns,
        full_bounded.timing_breakdown.prompt_provider_decode_call_ns
            + full_bounded.timing_breakdown.prompt_provider_synchronize_ns
    );
    assert_eq!(
        full_bounded.timing_breakdown.continuation_decode_ns,
        full_bounded
            .timing_breakdown
            .continuation_provider_decode_call_ns
            + full_bounded
                .timing_breakdown
                .continuation_provider_synchronize_ns
    );
    assert!(full_bounded.timing_breakdown.provider_decode_call_ns() > 0);
    assert!(
        !full_bounded
            .performance_summary
            .provider_timing
            .provider_timing_available
    );
    assert!(full_bounded
        .performance_summary
        .provider_timing
        .provider_native_compute_ns
        .is_none());
    assert!(full_bounded
        .performance_summary
        .provider_timing
        .unavailable_reason
        .is_some());
    assert_eq!(
        full_bounded
            .performance_summary
            .provider_timing
            .provider_decode_call_wrapper_ns,
        full_bounded.timing_breakdown.provider_decode_call_ns()
    );
    assert_eq!(
        full_bounded.checkpoint_observation_policy,
        ramforge_runtime::CheckpointObservationPolicy::default()
    );
    assert_eq!(
        full_bounded.checkpoint_observation_policy.observation_kind,
        ramforge_runtime::ResourceObservationKind::FullSample
    );
    assert!(
        !full_bounded
            .checkpoint_observation_policy
            .reuse_mapping_within_validity
    );
    assert!(
        full_bounded
            .checkpoint_observation_stats
            .full_diagnostic_snapshots
            > 0
    );
    assert_eq!(
        full_bounded
            .checkpoint_observation_stats
            .safety_guard_snapshots,
        0
    );
    assert_eq!(
        full_bounded
            .checkpoint_observation_stats
            .mapping_reused_samples,
        0
    );
    assert!(
        full_bounded
            .checkpoint_observation_stats
            .mapping_fresh_samples
            > 0
    );
    assert_eq!(
        full_bounded
            .checkpoint_observation_stats
            .guard_observation_unavailable_breaches,
        0
    );
    assert!(full_bounded
        .resource_observations
        .iter()
        .all(|observation| {
            observation.observation_kind == ramforge_runtime::ResourceObservationKind::FullSample
                && !observation.mapping_reused
        }));
    assert!(full_bounded
        .resource_observations
        .iter()
        .any(|observation| observation.guard_evaluated));
    assert_eq!(
        full_bounded.performance_summary.inter_token_latency.samples,
        3
    );
    assert!(full_bounded
        .observations
        .iter()
        .any(|observation| observation.process_rss_bytes.is_some()));
    let full_generation = full_bounded.generation.as_ref().expect("full generation");
    assert_eq!(full_stream, full_generation.text);
    let full_tokens = full_generation.token_ids.clone();
    let full_text = full_generation.text.clone();
    let full_checksums: Vec<String> = full_bounded
        .observations
        .iter()
        .map(|observation| observation.logits_checksum_fnv1a64.clone())
        .collect();

    let mut performance_request = session_text_request(
        "The capital of France is",
        4,
        ContextReusePolicy::FullKvReset,
    );
    performance_request.observation_profile = ObservationProfile::Performance;
    // Keep an active file-backed limit so the Performance policy still exercises
    // bounded mapping residency reuse at its required safety boundary.
    performance_request
        .resource_limits
        .max_file_backed_resident_bytes = Some(1024 * 1024 * 1024);
    let mut performance_stream = String::new();
    let performance = session.execute_bounded(performance_request, &cancel, |piece| {
        performance_stream.push_str(piece);
        Ok(())
    });
    assert!(
        performance.accepted && performance.record.successful,
        "{:?}",
        performance.record.error
    );
    let performance_bounded = performance
        .bounded
        .as_ref()
        .expect("performance bounded report");
    assert_eq!(
        performance_bounded.observation_profile,
        ObservationProfile::Performance
    );
    assert_eq!(
        performance_bounded.performance_summary.observation_profile,
        ObservationProfile::Performance
    );
    assert_eq!(
        performance_bounded
            .checkpoint_observation_policy
            .observation_kind,
        ramforge_runtime::ResourceObservationKind::SafetyGuardSample
    );
    assert!(
        performance_bounded
            .checkpoint_observation_policy
            .reuse_mapping_within_validity
    );
    assert!(
        performance_bounded
            .checkpoint_observation_policy
            .mapping_sample_max_age_ns
            > 0
    );
    assert!(
        performance_bounded
            .checkpoint_observation_policy
            .mapping_max_reuses_without_refresh
            > 0
    );
    assert!(
        performance_bounded
            .checkpoint_observation_policy
            .skip_mapping_without_active_file_limit
    );
    assert!(
        performance_bounded
            .checkpoint_observation_stats
            .safety_guard_snapshots
            > 0
    );
    assert_eq!(
        performance_bounded
            .checkpoint_observation_stats
            .full_diagnostic_snapshots,
        0
    );
    assert!(
        performance_bounded
            .checkpoint_observation_stats
            .mapping_fresh_samples
            > 0
    );
    assert!(
        performance_bounded
            .checkpoint_observation_stats
            .mapping_reused_samples
            > 0
    );
    assert_eq!(
        performance_bounded
            .checkpoint_observation_stats
            .mapping_unavailable,
        0
    );
    assert_eq!(
        performance_bounded
            .checkpoint_observation_stats
            .guard_observation_unavailable_breaches,
        0
    );
    assert!(
        performance_bounded
            .timing_breakdown
            .provider_decode_call_ns()
            > 0
    );
    assert!(
        !performance_bounded
            .performance_summary
            .provider_timing
            .provider_timing_available
    );
    assert!(performance_bounded
        .resource_observations
        .iter()
        .any(|observation| observation.guard_evaluated
            && observation.observation_kind
                == ramforge_runtime::ResourceObservationKind::SafetyGuardSample
            && observation.mapping_reused
            && observation.mapping_sample_age_ns.is_some()));
    assert_eq!(
        performance_bounded
            .resource_observations
            .first()
            .map(|o| o.observation_kind),
        Some(ramforge_runtime::ResourceObservationKind::FullSample)
    );
    assert_eq!(
        performance_bounded
            .resource_observations
            .last()
            .map(|o| o.observation_kind),
        Some(ramforge_runtime::ResourceObservationKind::FullSample)
    );
    assert_eq!(
        performance_bounded
            .timing_breakdown
            .decode_resource_observation_ns,
        0
    );
    assert!(
        performance_bounded
            .timing_breakdown
            .decode_resource_observation_ns
            <= full_bounded.timing_breakdown.decode_resource_observation_ns
    );
    assert!(performance_bounded.timing_breakdown.total_request_ns > 0);
    assert!(performance_bounded.timing_breakdown.decode_observation_ns > 0);
    assert!(
        performance_bounded
            .timing_breakdown
            .checkpoint_observation_ns
            > 0
    );
    assert_eq!(
        performance_bounded.observations.len(),
        full_bounded.observations.len()
    );
    assert!(performance_bounded.observations.iter().all(|observation| {
        observation.process_rss_bytes.is_none()
            && observation.process_pss_bytes.is_none()
            && observation.process_anonymous_bytes.is_none()
            && observation.native_model_bytes.is_none()
            && observation.host_mem_available_bytes.is_none()
            && observation.mapping_resident_bytes.is_none()
            && observation.mapping_mapped_bytes.is_none()
            && observation.finite_logits_ok
    }));
    assert_eq!(
        performance_bounded
            .observations
            .iter()
            .map(|observation| observation.logits_checksum_fnv1a64.clone())
            .collect::<Vec<_>>(),
        full_checksums
    );
    let performance_generation = performance_bounded
        .generation
        .as_ref()
        .expect("performance generation");
    assert_eq!(performance_generation.token_ids, full_tokens);
    assert_eq!(performance_generation.text, full_text);
    assert_eq!(performance_stream, full_text);
    assert_eq!(
        performance_bounded
            .performance_summary
            .inter_token_latency
            .samples,
        3
    );
    assert_eq!(session.state(), ExecutionSessionState::Ready);

    let snapshot = session.snapshot();
    let configuration = snapshot
        .execution_configuration
        .as_ref()
        .expect("execution configuration");
    assert_eq!(configuration.threads_requested, 4);
    assert!(configuration.threads_effective.is_some());
    assert!(configuration.effective_configuration_verified);
    assert!(configuration.verification_issues.is_empty());
    assert_eq!(configuration.gpu_placement_verified, None);
    assert_eq!(configuration.gpu_strategy_native_verified, None);
    assert_eq!(configuration.gpu_residency_verified, None);
    assert_eq!(configuration.requested_layer_selection_mode, None);
    assert!(!configuration.bounded_cpu_policy_attached);
    assert!(configuration.architecture.is_some());
    let performance_summary = snapshot.performance_summary;
    assert_eq!(performance_summary.accepted_requests, 2);
    assert_eq!(performance_summary.completed_requests, 2);
    assert_eq!(performance_summary.generated_tokens, 8);
    assert_eq!(performance_summary.full_observation_requests, 1);
    assert_eq!(performance_summary.performance_observation_requests, 1);
    assert!(performance_summary.timing_totals.total_request_ns > 0);
    assert_eq!(performance_summary.requests, 2);
    assert_eq!(performance_summary.inter_token_latency.samples, 6);
    assert!(performance_summary.generation_tokens_per_second.is_some());
    assert!(
        !performance_summary
            .provider_timing
            .provider_timing_available
    );
    assert!(
        performance_summary
            .provider_timing
            .provider_decode_call_wrapper_ns
            > 0
    );
    assert!(configuration
        .requested_gpu_layers
        .is_none_or(|layers| layers == 0));
    assert!(configuration
        .effective_gpu_layers
        .is_none_or(|layers| layers == 0));
    assert_eq!(configuration.expert_residency_strategy, None);
    assert_eq!(configuration.gpu_within_admission, None);
    let execution_policy = snapshot
        .execution_policy
        .as_ref()
        .expect("execution policy report");
    assert_eq!(execution_policy.schema_version, 1);
    assert_eq!(execution_policy.requested_strategy, None);
    assert_eq!(execution_policy.admitted_strategy, None);
    assert_eq!(execution_policy.effective_strategy, None);
    assert_eq!(
        execution_policy.fallback_policy,
        ramforge_runtime::FallbackPolicy::ExplicitSelectionOnlyNoSilentSwitch
    );
    assert!(!execution_policy.automatic_strategy_switching);
    assert!(
        !execution_policy
            .performance_policy
            .automatic_strategy_selection_enabled
    );
    assert!(
        !execution_policy
            .performance_policy
            .automatic_thread_selection_enabled
    );
    assert_eq!(execution_policy.strategy_candidates.len(), 3);
    assert!(execution_policy
        .strategy_candidates
        .iter()
        .all(|candidate| !candidate.selected && candidate.admission.admitted.is_none()));
    let cpu_candidate = execution_policy
        .strategy_candidates
        .iter()
        .find(|candidate| candidate.kind == ramforge_runtime::ExecutionStrategyKind::CpuBounded)
        .expect("cpu candidate");
    assert!(cpu_candidate.supported);
    assert!(!cpu_candidate.policy_attached);
    assert_eq!(
        cpu_candidate.state,
        ramforge_runtime::ExecutionStrategyState::Unavailable
    );
    for candidate in execution_policy
        .strategy_candidates
        .iter()
        .filter(|candidate| candidate.kind != ramforge_runtime::ExecutionStrategyKind::CpuBounded)
    {
        assert!(!candidate.supported);
        assert_eq!(
            candidate.state,
            ramforge_runtime::ExecutionStrategyState::Unsupported
        );
        assert!(candidate
            .notes
            .iter()
            .any(|note| note.contains("no routed experts")));
    }
    assert_eq!(
        execution_policy.model_requirements.architecture.as_deref(),
        Some("gptneox")
    );
    assert_eq!(
        execution_policy
            .model_requirements
            .architecture_kind
            .as_deref(),
        Some("dense")
    );
    assert!(execution_policy.model_requirements.layer_count.is_some());
    assert_eq!(execution_policy.model_requirements.expert_count, None);
    assert!(!execution_policy.model_requirements.has_non_kv_state);
    assert_eq!(
        execution_policy
            .provider_capabilities
            .architecture
            .as_deref(),
        Some("gptneox")
    );
    assert!(
        execution_policy
            .provider_capabilities
            .general_inference_supported
    );
    assert!(execution_policy.provider_capabilities.bounded_cpu_supported);
    assert!(
        execution_policy
            .provider_capabilities
            .gpu_inference_supported
    );
    assert!(execution_policy.cpu_bounded_fallback_available);
    assert_eq!(execution_policy.native_effective_strategy, None);
    assert_eq!(execution_policy.effective_strategy, None);
    assert!(execution_policy.native_execution.execution_observed);
    assert!(execution_policy.native_execution.successful_decode_batches > 0);
    assert_eq!(
        execution_policy.native_execution.source,
        "ramforge_adapter_decode_call_counter"
    );
    assert!(execution_policy.placement.provider_async_experts.is_none());
    assert!(execution_policy
        .placement
        .observed_gpu_total_bytes
        .is_none());
    assert!(!execution_policy.provider_safety.process_restart_required);
    assert_eq!(
        execution_policy.provider_safety.context_health.as_deref(),
        Some("healthy")
    );
    assert_eq!(
        execution_policy.provider_safety.context_can_decode,
        Some(true)
    );
    assert_eq!(
        execution_policy.provider_safety.context_can_destroy_cleanly,
        Some(true)
    );
    assert_eq!(
        execution_policy.provider_safety.model_can_open_context,
        Some(true)
    );
    assert!(snapshot
        .execution_policy
        .as_ref()
        .unwrap()
        .provider_safety
        .context_failure
        .is_none());

    let unload = session.unload();
    assert_eq!(unload.state_after, ServiceState::Terminated);
    assert!(unload.errors.is_empty());
    let safety_before = unload
        .provider_safety_before_unload
        .as_ref()
        .expect("provider safety before unload");
    assert!(!safety_before.process_restart_required);
    assert_eq!(safety_before.context_can_destroy_cleanly, Some(true));
    let safety_after = unload
        .provider_safety_after_unload
        .as_ref()
        .expect("provider safety after unload");
    assert!(!safety_after.process_restart_required);
    assert_eq!(safety_after.context_health, None);
    assert_eq!(safety_after.model_health, None);
    assert!(unload.cuda_dynamic_expert_residual_state.is_none());
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL and a native build"]
fn execution_session_fixture_performance_skips_optional_mapping_without_file_limit() {
    let Some(path) = fixture() else {
        eprintln!("SKIP: FORGE_TEST_MODEL not set");
        return;
    };
    let mut service = service_for(&path, 256, false);
    let cancel = AtomicBool::new(false);
    let mut baseline: Option<(Vec<u32>, String)> = None;
    for _ in 0..2 {
        let mut request = bounded_request(Some("The capital of France is"), None, 4);
        request.observation_profile = ObservationProfile::Performance;
        assert_eq!(request.resource_limits.max_file_backed_resident_bytes, None);
        let report = service.generate_bounded(&request, &cancel, |_| Ok(()));
        assert!(report.successful, "failure: {:?}", report.error);
        let generation = report.generation.as_ref().expect("generation");
        let pair = (generation.token_ids.clone(), generation.text.clone());
        if let Some(expected) = baseline.as_ref() {
            assert_eq!(&pair, expected);
        } else {
            baseline = Some(pair);
        }
        let stats = report.checkpoint_observation_stats;
        assert_eq!(stats.mapping_observations_skipped_without_active_limit, 12);
        assert_eq!(stats.mapping_fresh_samples, 0);
        assert_eq!(stats.mapping_unavailable, 0);
        assert_eq!(stats.guard_observation_unavailable_breaches, 0);
        assert!(report
            .resource_observations
            .iter()
            .filter(|observation| observation.guard_evaluated)
            .all(|observation| observation.mapping_residency.is_none()
                && observation.observation_kind
                    == ramforge_runtime::ResourceObservationKind::SafetyGuardSample));
        // Performance boundary observations also use the cheap guard snapshot
        // (no optional smaps/native diagnostics) when no file-backed limit is
        // active; required process/host guard fields remain present.
        assert!(report
            .resource_observations
            .iter()
            .filter(|observation| !observation.guard_evaluated)
            .all(|observation| {
                observation.observation_kind
                    == ramforge_runtime::ResourceObservationKind::SafetyGuardSample
                    && observation.mapping_residency.is_none()
                    && observation.resource.host_mem_available_bytes.is_some()
                    && observation.resource.anonymous_footprint_bytes().is_some()
            }));
    }
    let status = service.status();
    assert_eq!(
        status.provider_safety.context_health.as_deref(),
        Some("healthy")
    );
    assert_eq!(status.provider_safety.context_can_decode, Some(true));
    assert!(!status.provider_safety.process_restart_required);
    service.unload();
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL and a native build"]
fn execution_session_fixture_thread_and_observation_profile_matrix() {
    let Some(path) = fixture() else {
        eprintln!("SKIP: FORGE_TEST_MODEL not set");
        return;
    };
    let prompt = "The capital of France is";
    for threads in [1u32, 2, 4] {
        for profile in [ObservationProfile::Full, ObservationProfile::Performance] {
            let service = service_for_threads(&path, 256, false, threads);
            let mut session = ExecutionSession::open(
                service,
                session_policy(6, None, SessionContextReusePolicy::FullKvResetPerRequest),
            );
            assert_eq!(session.state(), ExecutionSessionState::Ready);
            let cancel = AtomicBool::new(false);
            let mut baseline: Option<(Vec<u32>, String, Vec<String>)> = None;
            let mut samples: Vec<serde_json::Value> = Vec::new();
            for index in 0..6 {
                let mut request = session_text_request(prompt, 4, ContextReusePolicy::FullKvReset);
                request.observation_profile = profile;
                let outcome = session.execute_bounded(request, &cancel, |_| Ok(()));
                assert!(outcome.accepted && outcome.record.successful);
                let bounded = outcome.bounded.as_ref().expect("bounded report");
                let generation = bounded.generation.as_ref().expect("generation");
                let checksums: Vec<String> = bounded
                    .observations
                    .iter()
                    .map(|observation| observation.logits_checksum_fnv1a64.clone())
                    .collect();
                if let Some((tokens, text, expected_checksums)) = baseline.as_ref() {
                    assert_eq!(generation.token_ids, *tokens);
                    assert_eq!(generation.text, *text);
                    assert_eq!(checksums, *expected_checksums);
                } else {
                    baseline = Some((
                        generation.token_ids.clone(),
                        generation.text.clone(),
                        checksums,
                    ));
                }
                let timing = &bounded.timing_breakdown;
                let stats = &generation.stats;
                samples.push(serde_json::json!({
                    "index": index,
                    "prompt_tokenization_ns": timing.prompt_tokenization_ns,
                    "prompt_decode_ns": timing.prompt_decode_ns,
                    "continuation_decode_ns": timing.continuation_decode_ns,
                    "sampling_ns": timing.sampling_ns,
                    "tokenizer_decode_ns": timing.tokenizer_decode_ns,
                    "sink_ns": timing.sink_ns,
                    "checkpoint_observation_ns": timing.checkpoint_observation_ns,
                    "decode_observation_ns": timing.decode_observation_ns,
                    "decode_resource_observation_ns": timing.decode_resource_observation_ns,
                    "token_io_observation_ns": timing.token_io_observation_ns,
                    "total_request_ns": timing.total_request_ns,
                    "prompt_processing_ns": stats.prompt_processing_ns,
                    "time_to_first_token_ns": stats.time_to_first_token_ns,
                    "decode_ns": stats.decode_ns,
                    "total_generation_ns": stats.total_generation_ns,
                    "prompt_tokens_per_second": stats.prompt_tokens_per_second,
                    "generation_tokens_per_second": stats.generation_tokens_per_second,
                    "decode_tokens_per_second": stats.decode_tokens_per_second,
                    "observation_overhead_ns": timing.observation_overhead_ns(),
                    "prompt_provider_decode_call_ns": timing.prompt_provider_decode_call_ns,
                    "prompt_provider_synchronize_ns": timing.prompt_provider_synchronize_ns,
                    "continuation_provider_decode_call_ns": timing.continuation_provider_decode_call_ns,
                    "continuation_provider_synchronize_ns": timing.continuation_provider_synchronize_ns,
                    "provider_decode_call_ns": timing.provider_decode_call_ns(),
                    "provider_synchronize_ns": timing.provider_synchronize_ns(),
                    "ramforge_observed_stage_ns": timing.ramforge_observed_stage_ns(),
                    "unattributed_request_ns": timing.unattributed_request_ns(),
                    "provider_native_compute_available": bounded.performance_summary.provider_timing.provider_timing_available,
                    "checkpoint_guard_checks": bounded.checkpoint_observation_stats.guard_checks,
                    "checkpoint_full_snapshots": bounded.checkpoint_observation_stats.full_diagnostic_snapshots,
                    "checkpoint_safety_snapshots": bounded.checkpoint_observation_stats.safety_guard_snapshots,
                    "mapping_fresh_samples": bounded.checkpoint_observation_stats.mapping_fresh_samples,
                    "mapping_reused_samples": bounded.checkpoint_observation_stats.mapping_reused_samples,
                    "mapping_unavailable": bounded.checkpoint_observation_stats.mapping_unavailable,
                    "mapping_observations_skipped_without_active_limit": bounded.checkpoint_observation_stats.mapping_observations_skipped_without_active_limit,
                    "guard_observation_unavailable_breaches": bounded.checkpoint_observation_stats.guard_observation_unavailable_breaches,
                    "inter_token_samples": bounded.performance_summary.inter_token_latency.samples,
                }));
            }
            let configuration = session
                .snapshot()
                .execution_configuration
                .expect("configuration");
            println!(
                "PERF_MATRIX {}",
                serde_json::json!({
                    "architecture": configuration.architecture,
                    "threads_requested": threads,
                    "threads_effective": configuration.threads_effective,
                    "threads_batch_effective": configuration.threads_batch_effective,
                    "observation_profile": profile,
                    "token_ids": baseline.as_ref().map(|value| value.0.clone()),
                    "text": baseline.as_ref().map(|value| value.1.clone()),
                    "samples": samples,
                })
            );
            let unload = session.unload();
            assert_eq!(unload.state_after, ServiceState::Terminated);
            assert!(unload.errors.is_empty());
        }
    }
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL and a native build"]
fn execution_session_fixture_hybrid_pipeline_report_and_lifecycle() {
    let Some(path) = fixture() else {
        eprintln!("SKIP: FORGE_TEST_MODEL not set");
        return;
    };
    let mut service = service_for(&path, 256, false);
    let initial = service.status().hybrid_pipeline;
    assert_eq!(
        initial.backend,
        ramforge_runtime::PipelineResidencyBackend::Unmanaged
    );
    assert_eq!(initial.stage, HybridPipelineStage::Ready);
    assert!(initial.strategy.is_none());
    assert!(!initial.residency.notes.is_empty());
    assert!(!initial.cache.telemetry_available);
    assert!(initial.cache.unavailable_reason.is_some());
    assert!(!initial.transfers.provider_async_available);
    assert!(initial.provider_safety_ok);
    assert!(!initial.provider_safety_requires_recovery);
    assert_eq!(initial.lifecycle.context_ready_operations, 1);
    assert_eq!(initial.lifecycle.context_generation, 1);
    assert!(initial.coordinator.events_total >= 1);
    assert_eq!(
        service.execution_policy_report().hybrid_pipeline.stage,
        initial.stage
    );

    let cancel = AtomicBool::new(false);
    let request = bounded_request(Some("The capital of France is"), None, 4);
    let report = service.generate_bounded(&request, &cancel, |_| Ok(()));
    assert!(report.successful, "failure: {:?}", report.error);
    let request_pipeline = report
        .hybrid_pipeline
        .expect("bounded request pipeline report");
    assert_eq!(request_pipeline.outcome, "completed");
    assert_eq!(
        request_pipeline.decision,
        ramforge_runtime::PipelineSchedulingDecision::Admit
    );
    assert!(!request_pipeline.pending_pipeline_overlap);
    assert_eq!(request_pipeline.backpressure_waits, 0);
    let after_request = service.status().hybrid_pipeline;
    assert_eq!(after_request.scheduling.requests_started, 1);
    assert_eq!(after_request.scheduling.requests_admitted, 1);
    assert_eq!(after_request.scheduling.requests_completed, 1);
    assert!(after_request.native_execution_observed);
    assert!(after_request.native_execution_successful_batches > 0);
    assert_eq!(after_request.stage, HybridPipelineStage::Ready);
    let status_pipeline = service.status().hybrid_pipeline;
    let policy_pipeline = service.execution_policy_report().hybrid_pipeline;
    assert_eq!(status_pipeline.stage, policy_pipeline.stage);
    assert_eq!(
        status_pipeline.scheduling.requests_completed,
        policy_pipeline.scheduling.requests_completed
    );
    assert_eq!(
        status_pipeline.residency.backend,
        policy_pipeline.residency.backend
    );

    // Predecode rejection is distinct from an admitted failure.
    let mut invalid = bounded_request(Some("The capital of France is"), None, 4);
    invalid.max_generated_tokens = 0;
    let rejected = service.generate_bounded(&invalid, &cancel, |_| Ok(()));
    assert!(!rejected.successful);
    let rejected_pipeline = rejected.hybrid_pipeline.expect("rejected pipeline report");
    assert_eq!(rejected_pipeline.outcome, "rejected");
    assert_eq!(
        rejected_pipeline.decision,
        ramforge_runtime::PipelineSchedulingDecision::Reject
    );
    assert_eq!(
        rejected_pipeline.failure_kind.as_deref(),
        Some("predecode_rejected")
    );
    let after_rejection = service.status().hybrid_pipeline;
    assert_eq!(after_rejection.scheduling.requests_rejected, 1);

    // Cancellation has its own outcome and decision.
    let cancel_now = AtomicBool::new(true);
    let cancelled = service.generate_bounded(&request, &cancel_now, |_| Ok(()));
    assert!(!cancelled.successful);
    let cancelled_pipeline = cancelled
        .hybrid_pipeline
        .expect("cancelled pipeline report");
    assert_eq!(cancelled_pipeline.outcome, "cancelled");
    assert_eq!(
        cancelled_pipeline.decision,
        ramforge_runtime::PipelineSchedulingDecision::Cancel
    );
    let after_cancel = service.status().hybrid_pipeline;
    assert_eq!(after_cancel.scheduling.requests_cancelled, 1);

    // Context replacement reconciles pipeline/residency and resets native execution observation.
    let context_before = service.status().context_id;
    service.create_session().expect("context reset");
    let after_reset = service.status();
    assert_ne!(after_reset.context_id, context_before);
    let reset_pipeline = after_reset.hybrid_pipeline;
    assert_eq!(reset_pipeline.stage, HybridPipelineStage::Ready);
    assert_eq!(reset_pipeline.lifecycle.context_reset_operations, 1);
    assert_eq!(reset_pipeline.lifecycle.context_generation, 2);
    assert!(!reset_pipeline.native_execution_observed);
    assert_eq!(reset_pipeline.native_execution_successful_batches, 0);
    assert!(reset_pipeline.coordinator.events.iter().any(|event| event
        .detail
        .as_deref()
        .unwrap_or("")
        .contains("reconciled")));

    // Unload releases the pipeline and reports cleanup; reload reconciles fresh residency.
    let unload = service.unload_with_report();
    assert!(unload.errors.is_empty());
    assert_eq!(unload.state_after, ServiceState::Terminated);
    let unload_pipeline = unload.hybrid_pipeline.expect("unload pipeline snapshot");
    assert_eq!(unload_pipeline.stage, HybridPipelineStage::Released);
    assert_eq!(unload_pipeline.lifecycle.unload_operations, 1);
    assert_eq!(unload_pipeline.lifecycle.last_cleanup_ok, Some(true));
    let after_unload = service.status().hybrid_pipeline;
    assert_eq!(after_unload.stage, HybridPipelineStage::Released);
    assert_eq!(after_unload.residency.entries_total, 0);
    assert_eq!(after_unload.context_id, None);

    service.load().expect("reload");
    service.create_session().expect("reload session");
    let after_reload = service.status().hybrid_pipeline;
    assert_eq!(after_reload.stage, HybridPipelineStage::Ready);
    assert!(after_reload.lifecycle.reload_operations >= 1);
    assert_eq!(after_reload.lifecycle.context_generation, 3);
    assert!(!after_reload.native_execution_observed);
    assert!(after_reload.service_state.as_deref() == Some("ready"));
    let report = service.generate_bounded(&request, &cancel, |_| Ok(()));
    assert!(report.successful, "post-reload failure: {:?}", report.error);
    assert_eq!(
        service
            .status()
            .hybrid_pipeline
            .native_execution_successful_batches
            > 0,
        true
    );
    service.unload();

    // ExecutionSession exposes the same pipeline report in session snapshots and
    // reconciles it across request, context reset and unload.
    let mut session = ExecutionSession::open(
        service_for(&path, 256, false),
        session_policy(2, None, SessionContextReusePolicy::FullKvResetPerRequest),
    );
    let session_cancel = AtomicBool::new(false);
    let outcome = session.execute_bounded(
        session_text_request(
            "The capital of France is",
            2,
            ContextReusePolicy::FullKvReset,
        ),
        &session_cancel,
        |_| Ok(()),
    );
    assert!(outcome.accepted);
    assert!(outcome.record.successful);
    let snap = session.snapshot();
    let session_pipeline = snap
        .hybrid_pipeline
        .as_ref()
        .expect("session hybrid pipeline report");
    assert_eq!(session_pipeline.stage, HybridPipelineStage::Ready);
    assert!(session_pipeline.scheduling.requests_completed >= 1);
    assert_eq!(
        snap.execution_policy
            .as_ref()
            .expect("execution policy")
            .hybrid_pipeline
            .stage,
        session_pipeline.stage
    );
    let reset = session.reset_context();
    assert!(reset.success);
    let snap = session.snapshot();
    let reset_pipeline = snap
        .hybrid_pipeline
        .as_ref()
        .expect("reset pipeline report");
    assert_eq!(reset_pipeline.lifecycle.context_reset_operations, 1);
    assert_eq!(reset_pipeline.stage, HybridPipelineStage::Ready);
    let session_unload = session.unload();
    assert_eq!(session_unload.state_after, ServiceState::Terminated);
    let snap = session.snapshot();
    assert_eq!(
        snap.hybrid_pipeline.expect("unload pipeline").stage,
        HybridPipelineStage::Released
    );

    // Unmanaged legacy path still records request lifecycle and honest unavailable telemetry.
    let mut legacy = service_for(&path, 256, false);
    let _ = generate_ids(&mut legacy, "The capital of France is", 2);
    let legacy_pipeline = legacy.status().hybrid_pipeline;
    assert_eq!(
        legacy_pipeline.backend,
        ramforge_runtime::PipelineResidencyBackend::Unmanaged
    );
    assert_eq!(legacy_pipeline.scheduling.requests_started, 1);
    assert_eq!(legacy_pipeline.scheduling.requests_completed, 1);
    assert!(legacy_pipeline.native_execution_observed);
    assert!(!legacy_pipeline.cache.telemetry_available);
    assert!(!legacy_pipeline.transfers.provider_async_available);
    assert!(!legacy_pipeline.residency.notes.is_empty());
    legacy.unload();
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL and a native build"]
fn execution_session_fixture_session_time_limit_exhaustion() {
    let Some(path) = fixture() else {
        eprintln!("SKIP: FORGE_TEST_MODEL not set");
        return;
    };
    let service = service_for(&path, 256, false);
    let mut policy = session_policy(4, None, SessionContextReusePolicy::FullKvResetPerRequest);
    policy.max_session_duration_ms = Some(1);
    let mut session = ExecutionSession::open(service, policy);
    assert_eq!(session.state(), ExecutionSessionState::Ready);
    std::thread::sleep(std::time::Duration::from_millis(2));
    let cancel = AtomicBool::new(false);
    let rejected = session.execute_bounded(
        session_text_request(
            "The capital of France is",
            1,
            ContextReusePolicy::FullKvReset,
        ),
        &cancel,
        |_| Ok(()),
    );
    assert!(!rejected.accepted);
    assert_eq!(
        rejected.rejection.as_ref().map(|rejection| rejection.code),
        Some(ramforge_runtime::SessionRequestRejectionCode::Exhausted)
    );
    assert_eq!(session.state(), ExecutionSessionState::Exhausted);
    assert_eq!(
        session
            .snapshot()
            .exhaustion
            .as_ref()
            .map(|exhaustion| exhaustion.reason),
        Some(ramforge_runtime::SessionExhaustionReason::TimeLimit)
    );
    let unload = session.unload();
    assert_eq!(unload.state_after, ServiceState::Terminated);
    assert!(unload.errors.is_empty());
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL and a native build"]
fn service_cancellation_is_explicit() {
    let Some(path) = fixture() else {
        eprintln!("SKIP: FORGE_TEST_MODEL not set");
        return;
    };
    let model_set = ramforge_core::discover_model_set(&path).expect("model set");
    let gguf = model_set.merged_model();
    let requirements = model_requirements(
        &gguf,
        ModelRequirementConfig {
            context_tokens: 128,
            batch_tokens: 1,
            kv_bytes_per_element: 2,
        },
    );
    let machine = collect_machine_profile(&MachineProfileConfig::default());
    let plan = RuntimePlan::resolve(
        &machine,
        &requirements,
        path.to_string_lossy().as_ref(),
        RuntimeProfileKind::Custom,
        &CustomRuntimeRequest {
            context_tokens: Some(128),
            batch_tokens: Some(1),
            threads: Some(1),
            load_mode: Some("mmap".to_string()),
            no_repack: Some(true),
            device: None,
            gpu_layers: None,
        },
    )
    .expect("plan");
    let mut service = InferenceService::new(plan).expect("service");
    service.load().expect("load");
    service.create_session().expect("session");
    let cancel = AtomicBool::new(true);
    let error = service
        .generate(
            &GenerationOptions {
                prompt: "test".to_string(),
                max_tokens: 2,
                ..GenerationOptions::default()
            },
            &cancel,
            |_| Ok(()),
        )
        .unwrap_err();
    assert!(matches!(error, ServiceError::Cancelled));
    assert_eq!(service.state(), ServiceState::Ready);
    let explicit_error = service
        .generate_from_tokens(
            &TokenGenerationOptions {
                prompt_tokens: vec![1],
                max_tokens: 1,
                ..TokenGenerationOptions::default()
            },
            &cancel,
            |_| Ok(()),
        )
        .unwrap_err();
    assert!(matches!(explicit_error, ServiceError::Cancelled));
    assert_eq!(service.state(), ServiceState::Ready);
    // A pre-cancelled request must not run a prompt decode, and an
    // out-of-range explicit token must be rejected before touching native
    // session state; the ready context must remain usable afterward.
    let out_of_range = service
        .generate_from_tokens(
            &TokenGenerationOptions {
                prompt_tokens: vec![u32::MAX],
                max_tokens: 1,
                ..TokenGenerationOptions::default()
            },
            &AtomicBool::new(false),
            |_| Ok(()),
        )
        .unwrap_err();
    assert!(matches!(out_of_range, ServiceError::Configuration(_)));
    assert_eq!(service.state(), ServiceState::Ready);
    let report = service
        .generate(
            &GenerationOptions {
                prompt: "test".to_string(),
                max_tokens: 1,
                temperature: 0.0,
                top_k: None,
                top_p: None,
            },
            &AtomicBool::new(false),
            |_| Ok(()),
        )
        .expect("context remains usable after pre-cancel and rejected input");
    assert_eq!(report.stats.generated_tokens, 1);
    assert!(report.stats.generated_tokens > 0);
    let after_cancel = service
        .memory_observability()
        .expect("post-cancel snapshot");
    assert!(!after_cancel.buffers.is_empty());
    service.unload();
    let after_unload = service
        .memory_observability()
        .expect("post-unload snapshot");
    assert!(after_unload.buffers.is_empty());
}

fn gpu_plan(path: &std::path::Path, gpu_layers: u32) -> Option<RuntimePlan> {
    let model_set = ramforge_core::discover_model_set(path).expect("model set");
    let gguf = model_set.merged_model();
    let requirements = model_requirements(
        &gguf,
        ModelRequirementConfig {
            context_tokens: 128,
            batch_tokens: 1,
            kv_bytes_per_element: 2,
        },
    );
    let machine = collect_machine_profile(&MachineProfileConfig::default());
    if !machine
        .devices
        .iter()
        .any(|device| device.kind != "cpu" && device.selectable)
    {
        eprintln!("SKIP: no selectable CUDA device");
        return None;
    }
    Some(
        RuntimePlan::resolve(
            &machine,
            &requirements,
            path.to_string_lossy().as_ref(),
            RuntimeProfileKind::Custom,
            &CustomRuntimeRequest {
                context_tokens: Some(128),
                batch_tokens: Some(1),
                threads: Some(2),
                load_mode: Some("mmap".to_string()),
                no_repack: Some(true),
                device: Some("auto".to_string()),
                gpu_layers: Some(gpu_layers),
            },
        )
        .expect("GPU plan"),
    )
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL and a CUDA native build"]
fn service_runs_on_cuda_with_native_placement() {
    let Some(path) = fixture() else {
        eprintln!("SKIP: FORGE_TEST_MODEL not set");
        return;
    };
    let Some(plan) = gpu_plan(&path, 8) else {
        return;
    };
    let expected_device = plan.effective.device_id.clone();
    let mut service = InferenceService::new(plan).expect("service");
    service.load().expect("GPU model load");
    let load_only = service
        .memory_observability()
        .expect("load-only observability");
    eprintln!("load_only buffers: {:?}", load_only.buffers);
    assert!(load_only
        .buffers
        .iter()
        .any(|buffer| buffer.model_bytes > 0));
    assert!(load_only
        .buffers
        .iter()
        .all(|buffer| buffer.context_bytes == 0));
    service.create_session().expect("session");
    let status = service.status();
    assert_ne!(status.execution_mode, ramforge_runtime::ExecutionMode::Cpu);
    assert_eq!(status.requested_gpu_layers, Some(8));
    let effective = status.effective_gpu_layers.expect("readback");
    assert!(effective >= 1, "expected GPU layers, got {effective}");
    assert!(status.gpu_transformer_layers.unwrap() >= 1);
    assert_eq!(status.output_device_type.as_deref(), Some("gpu"));
    assert_eq!(
        status.device_id, expected_device,
        "status device must match the plan"
    );
    let observability = service
        .memory_observability()
        .expect("memory observability");
    observability.validate().expect("schema");
    assert!(observability
        .devices
        .iter()
        .any(|device| device.kind != "cpu" && device.used_bytes.is_some()));
    assert!(observability
        .buffers
        .iter()
        .any(|buffer| { buffer.device_name.contains("CUDA0") && buffer.model_bytes > 0 }));
    assert!(observability
        .observations
        .iter()
        .any(|observation| observation.category == "kv_cache"));
    assert_eq!(
        observability.transfers.state,
        ramforge_runtime::MemoryObservationState::Unsupported
    );
    let cancel = AtomicBool::new(false);
    let report = service
        .generate(
            &GenerationOptions {
                prompt: "The capital of France is".to_string(),
                max_tokens: 4,
                temperature: 0.0,
                top_k: None,
                top_p: None,
            },
            &cancel,
            |_| Ok(()),
        )
        .expect("GPU generation");
    assert!(report.stats.generated_tokens > 0);
    assert!(report.stats.generation_tokens_per_second > 0.0);
    eprintln!(
        "cuda_generation requested=8 effective={} gpu_transformer={} tps={:.2}",
        effective,
        status.gpu_transformer_layers.unwrap(),
        report.stats.generation_tokens_per_second
    );
    service.unload();
    assert!(service.status().effective_gpu_layers.is_none());
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL and a CUDA native build"]
fn service_cancellation_works_on_cuda() {
    let Some(path) = fixture() else {
        eprintln!("SKIP: FORGE_TEST_MODEL not set");
        return;
    };
    let Some(plan) = gpu_plan(&path, 8) else {
        return;
    };
    let mut service = InferenceService::new(plan).expect("service");
    service.load().expect("GPU model load");
    service.create_session().expect("session");
    let cancel = AtomicBool::new(false);
    let error = service
        .generate(
            &GenerationOptions {
                prompt: "Write a detailed essay about the history of computing.".to_string(),
                max_tokens: 512,
                ..GenerationOptions::default()
            },
            &cancel,
            |_| {
                cancel.store(true, std::sync::atomic::Ordering::Relaxed);
                Ok(())
            },
        )
        .unwrap_err();
    assert!(matches!(error, ServiceError::Cancelled));
    service.unload();
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL and a CUDA native build"]
fn repeated_gpu_load_unload_does_not_grow_buffers_unboundedly() {
    let Some(path) = fixture() else {
        eprintln!("SKIP: FORGE_TEST_MODEL not set");
        return;
    };
    let Some(plan) = gpu_plan(&path, 8) else {
        return;
    };
    let mut baseline_free: Option<u64> = None;
    let mut previous_unload_free: Option<u64> = None;
    for cycle in 0..3 {
        let mut service = InferenceService::new(plan.clone()).expect("service");
        service.load().expect("load");
        service.create_session().expect("session");
        let loaded = service.memory_observability().expect("loaded snapshot");
        let cuda_device = loaded
            .devices
            .iter()
            .find(|device| device.kind != "cpu")
            .expect("CUDA device");
        let loaded_free = cuda_device.free_bytes.expect("free");
        baseline_free.get_or_insert(cuda_device.total_bytes.expect("total"));
        assert!(loaded.buffers.iter().any(|buffer| buffer.model_bytes > 0));
        assert!(loaded
            .observations
            .iter()
            .any(|observation| observation.category == "compute_graph"));
        service.unload();
        let unloaded = service.memory_observability().expect("unloaded snapshot");
        assert!(unloaded.buffers.is_empty());
        let unloaded_free = unloaded
            .devices
            .iter()
            .find(|device| device.kind != "cpu")
            .and_then(|device| device.free_bytes)
            .expect("free");
        assert!(
            unloaded_free > loaded_free,
            "cycle {cycle}: unload did not release VRAM ({loaded_free} -> {unloaded_free})"
        );
        if let Some(previous) = previous_unload_free {
            let difference = previous.abs_diff(unloaded_free);
            assert!(
                difference < 256 * 1024 * 1024,
                "cycle {cycle}: free memory drift {difference} bytes"
            );
            eprintln!("cycle {cycle}: unload free={unloaded_free}, drift={difference}");
        }
        previous_unload_free = Some(unloaded_free);
    }
    assert!(baseline_free.is_some());
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL and a CUDA native build"]
fn observability_sampling_overhead_is_bounded() {
    let Some(path) = fixture() else {
        eprintln!("SKIP: FORGE_TEST_MODEL not set");
        return;
    };
    let Some(plan) = gpu_plan(&path, 8) else {
        return;
    };
    let mut service = InferenceService::new(plan).expect("service");
    service.load().expect("load");
    service.create_session().expect("session");
    let started = std::time::Instant::now();
    for _ in 0..100 {
        service.memory_observability().expect("snapshot");
    }
    let elapsed = started.elapsed();
    let average = elapsed / 100;
    eprintln!("observability: 100 snapshots in {elapsed:?}, average {average:?}");
    assert!(
        average < std::time::Duration::from_millis(5),
        "observability snapshot too slow: {average:?}"
    );
    service.unload();
}

#[test]
#[ignore = "requires FORGE_TEST_MODEL and a native build"]
fn execution_session_fixture_sustained_workload_matrix() {
    let Some(path) = fixture() else {
        eprintln!("SKIP: FORGE_TEST_MODEL not set");
        return;
    };
    let prompt = "The capital of France is";
    for profile in [ObservationProfile::Performance, ObservationProfile::Full] {
        let service = service_for_threads(&path, 256, false, 2);
        let mut session = ExecutionSession::open(
            service,
            session_policy(24, None, SessionContextReusePolicy::FullKvResetPerRequest),
        );
        assert_eq!(session.state(), ExecutionSessionState::Ready);
        let cancel = AtomicBool::new(false);
        let mut samples: Vec<serde_json::Value> = Vec::new();
        let mut expected: Option<(Vec<u32>, String, Vec<String>)> = None;
        let mut reset_report = serde_json::Value::Null;
        let total_requests = 10u32;
        let warmup_requests = 2u32;
        for index in 0..total_requests {
            if index == warmup_requests + 4 {
                let reset = session.reset_context();
                assert!(reset.success, "reset failed: {:?}", reset.error);
                reset_report = serde_json::json!({
                    "success": reset.success,
                    "elapsed_ms": reset.elapsed_ms,
                    "context_id_before": reset.context_id_before,
                    "context_id_after": reset.context_id_after,
                });
            }
            let mut request = session_text_request(prompt, 4, ContextReusePolicy::FullKvReset);
            request.observation_profile = profile;
            let outcome = session.execute_bounded(request, &cancel, |_| Ok(()));
            assert!(outcome.accepted && outcome.record.successful);
            let bounded = outcome.bounded.as_ref().expect("bounded report");
            let generation = bounded.generation.as_ref().expect("generation");
            let checksums: Vec<String> = bounded
                .observations
                .iter()
                .map(|observation| observation.logits_checksum_fnv1a64.clone())
                .collect();
            if let Some((tokens, text, hashes)) = expected.as_ref() {
                assert_eq!(&generation.token_ids, tokens);
                assert_eq!(&generation.text, text);
                assert_eq!(&checksums, hashes);
            } else {
                expected = Some((
                    generation.token_ids.clone(),
                    generation.text.clone(),
                    checksums.clone(),
                ));
            }
            let timing = &bounded.timing_breakdown;
            let stats = &generation.stats;
            let pipeline = bounded
                .hybrid_pipeline
                .as_ref()
                .expect("bounded pipeline report");
            let warmup = index < warmup_requests;
            if warmup {
                continue;
            }
            samples.push(serde_json::json!({
                "measured_index": index - warmup_requests,
                "total_request_ns": timing.total_request_ns,
                "preflight_ns": timing.preflight_ns,
                "hybrid_pipeline_ns": timing.hybrid_pipeline_ns,
                "checkpoint_observation_ns": timing.checkpoint_observation_ns,
                "decode_observation_ns": timing.decode_observation_ns,
                "decode_resource_observation_ns": timing.decode_resource_observation_ns,
                "token_io_observation_ns": timing.token_io_observation_ns,
                "observation_overhead_ns": timing.observation_overhead_ns(),
                "provider_decode_call_ns": timing.provider_decode_call_ns(),
                "provider_synchronize_ns": timing.provider_synchronize_ns(),
                "ramforge_observed_stage_ns": timing.ramforge_observed_stage_ns(),
                "unattributed_request_ns": timing.unattributed_request_ns(),
                "prompt_tokens": stats.prompt_tokens,
                "generated_tokens": stats.generated_tokens,
                "time_to_first_token_ns": stats.time_to_first_token_ns,
                "decode_ns": stats.decode_ns,
                "generation_tokens_per_second": stats.generation_tokens_per_second,
                "storage_read_bytes": stats.storage_read_bytes,
                "minor_faults": stats.minor_faults,
                "major_faults": stats.major_faults,
                "anonymous_bytes": stats.anonymous_bytes,
                "rss_after_bytes": stats.rss_after_bytes,
                "pipeline_outcome": pipeline.outcome,
                "pipeline_decision": pipeline.decision,
                "pipeline_backpressure_waits": pipeline.backpressure_waits,
            }));
        }
        let snapshot = session.snapshot();
        let performance = snapshot.performance_summary.clone();
        let pipeline = snapshot.hybrid_pipeline.clone().expect("pipeline snapshot");
        let unload = session.unload();
        assert_eq!(unload.state_after, ServiceState::Terminated);
        assert!(unload.errors.is_empty());
        println!(
            "SUSTAINED_MATRIX {}",
            serde_json::json!({
                "profile": profile,
                "threads_requested": 2,
                "total_requests": total_requests,
                "warmup_requests": warmup_requests,
                "measured_requests": samples.len(),
                "token_ids": expected.as_ref().map(|value| value.0.clone()),
                "text": expected.as_ref().map(|value| value.1.clone()),
                "context_reset": reset_report,
                "samples": samples,
                "session_performance": {
                    "requests": performance.requests,
                    "accepted_requests": performance.accepted_requests,
                    "completed_requests": performance.completed_requests,
                    "generation_tokens_per_second": performance.generation_tokens_per_second,
                    "request_total_latency": performance.request_total_latency,
                    "time_to_first_token_latency": performance.time_to_first_token_latency,
                    "decode_latency": performance.decode_latency,
                    "generation_latency": performance.generation_latency,
                    "timing_totals": performance.timing_totals,
                    "storage_read_bytes": performance.storage_read_bytes,
                    "major_faults": performance.major_faults,
                    "minor_faults": performance.minor_faults,
                },
                "peaks": snapshot.peaks,
                "pipeline_scheduling": pipeline.scheduling,
                "pipeline_lifecycle": pipeline.lifecycle,
                "unload_state_after": unload.state_after,
                "unload_errors": unload.errors,
            })
        );
    }
}
