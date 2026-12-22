//! Bounded CPU admission and lifecycle regressions using a metadata-only
//! synthetic fixture. No native model load or inference is performed.

use std::io::Write;
use std::sync::atomic::AtomicBool;

use ramforge_core::parse_gguf_file;
use ramforge_runtime::{
    collect_machine_profile, effective_bounded_cpu_requirements, evaluate_bounded_cpu_admission,
    model_requirements, validate_bounded_cpu_effective_configuration,
    BoundedCpuEffectiveConfiguration, BoundedCpuPolicy, BoundedCpuRejectionCode, BoundedCpuRequest,
    CustomRuntimeRequest, InferenceService, MachineProfileConfig, ModelRequirementConfig,
    RuntimePlan, RuntimeProfileKind, ServiceError, ServiceState, TokenGenerationOptions,
};
use tempfile::NamedTempFile;

fn write_string(buffer: &mut Vec<u8>, value: &str) {
    buffer.extend_from_slice(&(value.len() as u64).to_le_bytes());
    buffer.extend_from_slice(value.as_bytes());
}

fn write_u32(buffer: &mut Vec<u8>, value: u32) {
    buffer.extend_from_slice(&value.to_le_bytes());
}

fn write_u64(buffer: &mut Vec<u8>, value: u64) {
    buffer.extend_from_slice(&value.to_le_bytes());
}

fn write_kv_string(buffer: &mut Vec<u8>, key: &str, value: &str) {
    write_string(buffer, key);
    write_u32(buffer, 8);
    write_string(buffer, value);
}

fn write_kv_u64(buffer: &mut Vec<u8>, key: &str, value: u64) {
    write_string(buffer, key);
    write_u32(buffer, 10);
    write_u64(buffer, value);
}

fn write_kv_u64_array(buffer: &mut Vec<u8>, key: &str, values: &[u64]) {
    write_string(buffer, key);
    write_u32(buffer, 9);
    write_u32(buffer, 10);
    write_u64(buffer, values.len() as u64);
    for value in values {
        write_u64(buffer, *value);
    }
}

/// Synthetic `nemochonk`-shaped metadata with zero/one per-layer KV and both
/// SSM and indexer metadata. Payload bytes are zero placeholders and are never
/// loaded by these tests.
fn synthetic_unexecutable_fixture() -> NamedTempFile {
    let mut buffer = Vec::new();
    buffer.extend_from_slice(b"GGUF");
    write_u32(&mut buffer, 3);
    write_u64(&mut buffer, 4);
    write_u64(&mut buffer, 14);

    write_kv_string(&mut buffer, "general.architecture", "nemochonk");
    write_kv_string(&mut buffer, "general.name", "synthetic bounded cpu fixture");
    write_kv_u64(&mut buffer, "nemochonk.block_count", 4);
    write_kv_u64(&mut buffer, "nemochonk.context_length", 1024);
    write_kv_u64(&mut buffer, "nemochonk.embedding_length", 64);
    write_kv_u64(&mut buffer, "nemochonk.attention.head_count", 4);
    write_kv_u64_array(
        &mut buffer,
        "nemochonk.attention.head_count_kv",
        &[1, 0, 1, 0],
    );
    write_kv_u64(&mut buffer, "nemochonk.attention.key_length", 16);
    write_kv_u64(&mut buffer, "nemochonk.attention.value_length", 16);
    write_kv_u64(&mut buffer, "nemochonk.expert_count", 4);
    write_kv_u64(&mut buffer, "nemochonk.expert_used_count", 2);
    write_kv_u64(&mut buffer, "nemochonk.ssm.inner_size", 32);
    write_kv_u64(&mut buffer, "nemochonk.ssm.state_size", 8);
    write_kv_u64(&mut buffer, "nemochonk.attention.indexer.top_k", 16);

    let tensors: [(&str, &[u64], u32, u64); 4] = [
        ("blk.0.ffn_down_exps.weight", &[32, 8, 4, 1], 39, 0),
        ("blk.0.ffn_up_exps.weight", &[8, 32, 4, 1], 39, 544),
        ("blk.3.attn_q.weight", &[16, 16], 0, 1088),
        ("token_embd.weight", &[64, 16], 0, 2112),
    ];
    for (name, dimensions, type_id, offset) in tensors {
        write_string(&mut buffer, name);
        write_u32(&mut buffer, dimensions.len() as u32);
        for dimension in dimensions {
            write_u64(&mut buffer, *dimension);
        }
        write_u32(&mut buffer, type_id);
        write_u64(&mut buffer, offset);
    }
    let position = buffer.len() as u64;
    let aligned = position.div_ceil(32) * 32;
    buffer.extend(vec![0u8; (aligned - position) as usize]);
    buffer.extend(vec![0u8; 6208]);
    let mut file = NamedTempFile::new().unwrap();
    file.write_all(&buffer).unwrap();
    file.flush().unwrap();
    file
}

fn plan_for(
    path: &std::path::Path,
    requirements: &ramforge_runtime::ModelRequirements,
    machine: &ramforge_runtime::MachineProfile,
) -> RuntimePlan {
    RuntimePlan::resolve_bounded_cpu(
        machine,
        requirements,
        path.to_string_lossy().as_ref(),
        &BoundedCpuRequest {
            context_tokens: 64,
            batch_tokens: 1,
            ubatch_tokens: Some(1),
            threads: 2,
            kv_type_k: Some(ramforge_runtime::KvCacheType::F16),
            kv_type_v: Some(ramforge_runtime::KvCacheType::F16),
        },
    )
    .expect("bounded plan")
}

#[test]
fn bounded_plan_builder_enforces_file_backed_cpu_no_repack_no_prefetch() {
    let fixture = synthetic_unexecutable_fixture();
    let model = parse_gguf_file(fixture.path()).unwrap();
    let requirements = model_requirements(
        &model,
        ModelRequirementConfig {
            context_tokens: 64,
            batch_tokens: 1,
            kv_bytes_per_element: 2,
        },
    );
    let machine = collect_machine_profile(&MachineProfileConfig::default());
    let plan = plan_for(fixture.path(), &requirements, &machine);
    assert_eq!(
        plan.effective.execution_mode,
        ramforge_runtime::ExecutionMode::Cpu
    );
    assert_eq!(plan.effective.gpu_layers, 0);
    assert_eq!(plan.effective.device_id, "cpu");
    assert_eq!(plan.effective.load_mode, "mmap-no-prefetch");
    assert!(!plan.effective.weight_repacking);
    assert_eq!(plan.effective.sequence_max, 1);
    assert!(!plan.effective.offload_kqv);
    assert!(!plan.effective.op_offload);
    assert!(plan
        .warnings
        .iter()
        .any(|warning| warning.contains("bounded CPU")));
}

#[test]
fn effective_native_configuration_is_policy_checked_for_bounded_plans() {
    let policy = BoundedCpuPolicy {
        max_context_tokens: 128,
        max_sequences: 1,
        ..BoundedCpuPolicy::default()
    };
    let padded = BoundedCpuEffectiveConfiguration {
        requested_context_tokens: 64,
        requested_sequence_max: 1,
        effective_context_tokens: 256,
        effective_context_tokens_per_sequence: 256,
        effective_sequence_max: 1,
        effective_batch_tokens: 16,
        effective_ubatch_tokens: 16,
    };
    let rejection = validate_bounded_cpu_effective_configuration(&policy, &padded).unwrap_err();
    assert_eq!(
        rejection.code,
        BoundedCpuRejectionCode::ContextLimitExceeded
    );
    assert!(rejection.detail.contains("effective n_ctx=256"));

    let default_policy = BoundedCpuPolicy::default();
    assert!(validate_bounded_cpu_effective_configuration(&default_policy, &padded).is_ok());
    let scaled_sequences = BoundedCpuEffectiveConfiguration {
        effective_sequence_max: 2,
        ..padded
    };
    let rejection =
        validate_bounded_cpu_effective_configuration(&default_policy, &scaled_sequences)
            .unwrap_err();
    assert_eq!(
        rejection.code,
        BoundedCpuRejectionCode::MultipleSequencesNotAllowed
    );

    let fixture = synthetic_unexecutable_fixture();
    let model = parse_gguf_file(fixture.path()).unwrap();
    let requirements = model_requirements(
        &model,
        ModelRequirementConfig {
            context_tokens: 64,
            batch_tokens: 1,
            kv_bytes_per_element: 2,
        },
    );
    let effective = effective_bounded_cpu_requirements(&requirements, 256, 16).unwrap();
    assert_eq!(effective.context_tokens, 256);
    assert_eq!(effective.batch_tokens, 16);
    let zero = effective_bounded_cpu_requirements(&requirements, 0, 1).unwrap_err();
    assert_eq!(zero.code, BoundedCpuRejectionCode::InvalidPlan);
}

#[test]
fn synthetic_unexecutable_target_is_typed_rejected_before_any_native_load() {
    let fixture = synthetic_unexecutable_fixture();
    let model = parse_gguf_file(fixture.path()).unwrap();
    let requirements = model_requirements(
        &model,
        ModelRequirementConfig {
            context_tokens: 64,
            batch_tokens: 1,
            kv_bytes_per_element: 2,
        },
    );
    let machine = collect_machine_profile(&MachineProfileConfig::default());
    let plan = plan_for(fixture.path(), &requirements, &machine);
    let profile = ramforge_runtime::model_profile(&model);
    let decision = evaluate_bounded_cpu_admission(
        &machine,
        &profile,
        &requirements,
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
    assert!(decision
        .unknowns
        .iter()
        .any(|note| note.contains("non-kv-state")));

    let mut service = InferenceService::new(plan)
        .unwrap()
        .with_bounded_cpu(BoundedCpuPolicy::default())
        .unwrap();
    let error = match service.load() {
        Ok(()) => panic!("synthetic target must not load"),
        Err(error) => error,
    };
    assert!(matches!(
        error,
        ServiceError::BoundedCpuAdmissionRejected(_)
    ));
    assert_eq!(service.state(), ServiceState::Empty);
    assert!(service.status().model_instance_id.is_none());
    assert!(service.status().effective_context_tokens.is_none());
    let decision = service.bounded_cpu_admission().unwrap();
    assert_eq!(
        decision.rejection.as_ref().unwrap().code,
        BoundedCpuRejectionCode::RequiredResourcesUnknown
    );
    assert!(service.bounded_cpu_residency().is_none());

    service.unload();
    assert_eq!(service.state(), ServiceState::Terminated);
    assert!(service.bounded_cpu_admission().is_none());
    assert!(service.bounded_cpu_residency().is_none());
    assert!(service.bounded_cpu_policy().is_some());
}

#[test]
fn non_bounded_plan_is_rejected_before_tokenizer_or_native_work() {
    let fixture = synthetic_unexecutable_fixture();
    let model = parse_gguf_file(fixture.path()).unwrap();
    let requirements = model_requirements(
        &model,
        ModelRequirementConfig {
            context_tokens: 64,
            batch_tokens: 1,
            kv_bytes_per_element: 2,
        },
    );
    let machine = collect_machine_profile(&MachineProfileConfig::default());
    let plan = RuntimePlan::resolve(
        &machine,
        &requirements,
        fixture.path().to_string_lossy().as_ref(),
        RuntimeProfileKind::Custom,
        &CustomRuntimeRequest {
            context_tokens: Some(64),
            batch_tokens: Some(1),
            threads: Some(2),
            load_mode: Some("mmap".to_string()),
            no_repack: Some(true),
            device: Some("cpu".to_string()),
            gpu_layers: Some(0),
        },
    )
    .unwrap();
    let mut service = InferenceService::new(plan)
        .unwrap()
        .with_bounded_cpu(BoundedCpuPolicy::default())
        .unwrap();
    let error = service.load().unwrap_err();
    assert!(matches!(
        error,
        ServiceError::BoundedCpuAdmissionRejected(_)
    ));
    let decision = service.bounded_cpu_admission().unwrap();
    assert_eq!(
        decision.rejection.as_ref().unwrap().code,
        BoundedCpuRejectionCode::PrefetchNotDisabled
    );
    assert_eq!(service.state(), ServiceState::Empty);
}

#[test]
fn explicit_token_generation_is_not_available_before_ready_and_never_tokenizes() {
    let fixture = synthetic_unexecutable_fixture();
    let model = parse_gguf_file(fixture.path()).unwrap();
    let requirements = model_requirements(
        &model,
        ModelRequirementConfig {
            context_tokens: 64,
            batch_tokens: 1,
            kv_bytes_per_element: 2,
        },
    );
    let machine = collect_machine_profile(&MachineProfileConfig::default());
    let plan = plan_for(fixture.path(), &requirements, &machine);
    let mut service = InferenceService::new(plan).unwrap();
    let cancel = AtomicBool::new(false);
    let error = service
        .generate_from_tokens(
            &TokenGenerationOptions {
                prompt_tokens: vec![1, 2],
                max_tokens: 1,
                ..TokenGenerationOptions::default()
            },
            &cancel,
            |_| Ok(()),
        )
        .unwrap_err();
    assert!(matches!(error, ServiceError::InvalidState { .. }));
}
