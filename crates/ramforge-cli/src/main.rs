#![recursion_limit = "512"]

use anyhow::Context;
use clap::{Parser, Subcommand, ValueEnum};
use ramforge_core::{
    discover_model_set, parse_memory_size, ChatMessage, ChatTemplate, GgufModel, GgufModelSet,
    Tokenizer,
};
use ramforge_runtime::execution_profile::{
    inspect_profile, load_profile, ExecutionProfile, ProfileIdentity,
};
use ramforge_runtime::graph_manifest::{GraphManifest, LastUseStatus};
use ramforge_runtime::memory_ledger::MemoryLedger;
use ramforge_runtime::memory_report::{process_rss, ForgeCoreMemoryReport};
use ramforge_runtime::page_residency::{
    correlate_prefetch_residency, evict_file_cache, model_mapping_residency,
    observe_page_residency, observe_page_residency_targeted, PageObservationConfig, PageRange,
    PageResidencySnapshot, PrefetchCorrelationReport,
};
use ramforge_runtime::prediction::{
    load_prediction_history, predict_from_profile, PredictionConfig, PredictionHistory,
    PredictionMetrics, PredictionSet,
};
use ramforge_runtime::prediction_planner::{
    evaluate_predictions, execute_staging, plan_predictions, PredictionPlan, StagingExecution,
};
use ramforge_runtime::residency_engine::process_faults;
use ramforge_runtime::residency_engine::{
    AdmissionDecision, AdmissionOutcome, DecisionAction, ExecutionTiming, ManagerError,
    ModelGeneration, ModelId, NodeDispatchObservation, OperationContext, OperationTiming,
    ResidencyCapabilities, ResidencyManager, ResidencyPlan, ResidencyPolicy, ResidencyPolicyMode,
    ResidencyReport, ResidencySnapshot, ResourceInventory, StagingPlan, StagingResult,
};
use ramforge_runtime::{
    assess_storage, build_attribution, build_calibration, build_memory_hierarchy,
    build_placement_model, candidate_plans, collect_machine_profile, compare_plans,
    compare_plans_with_evidence, copy_model_verified, evaluate_hierarchy_feasibility,
    model_requirements, run_benchmark, run_profile_optimization, serve_stdio, BenchmarkConfig,
    CandidateRequest, CompatibilityTarget, CpuRuntimeSettings, DeviceRegistry, DeviceSelection,
    ExecutionConfig, ForgeCoreContextOptions, ForgeCoreLogits, ForgeCoreModel,
    ForgeCoreModelOptions, ForgeCoreSession, LifecycleRecorder, LifecycleStage,
    MachineProfileConfig, ModelRequirementConfig, NodeDispatchOptions, NodeSamplingStrategy,
    ObservationConditions, Observed, OptimizationConfig, PageSampleStatus, RuntimeCalibration,
    RuntimeConfiguration, RuntimePlan, RuntimeProfileKind, SchedulerObservation,
    StorageBenchmarkConfig, KV_TYPE_SOURCE_ADAPTER_DEFAULT,
};
use std::io::{self, Write};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

#[derive(Parser)]
#[command(
    name = "ramforge",
    version,
    about = "RAMforge – usable, profiled out-of-core GGUF inference"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

/// Context settings shared by commands that open a native context.
#[derive(clap::Args, Debug, Clone)]
struct ContextArgs {
    /// CPU threads (0 = physical cores)
    #[arg(long, default_value_t = 0)]
    threads: u32,

    /// Logical batch size (default: native, up to context)
    #[arg(long)]
    batch: Option<u32>,

    /// Physical micro-batch size (default: native, up to batch)
    #[arg(long)]
    ubatch: Option<u32>,

    /// K cache type: f32, f16, bf16, q8_0, q5_1, q5_0, q4_1, q4_0
    #[arg(long, default_value = "f16")]
    kv_type_k: String,

    /// V cache type: f32, f16, bf16, q8_0, q5_1, q5_0, q4_1, q4_0
    #[arg(long, default_value = "f16")]
    kv_type_v: String,

    /// Flash attention: auto, on, off
    #[arg(long, default_value = "auto")]
    flash_attn: String,

    /// Maximum distinct sequences (1-256)
    #[arg(long)]
    sequence_max: Option<u32>,

    /// Use one unified KV buffer across sequences instead of native split KV
    #[arg(long)]
    kv_unified: bool,

    /// Disable KQV/KV buffer GPU offload
    #[arg(long)]
    no_kv_offload: bool,

    /// Disable scheduler operator offload
    #[arg(long)]
    no_op_offload: bool,
}

impl ContextArgs {
    fn config(&self) -> anyhow::Result<ramforge_runtime::ContextConfig> {
        let config = ramforge_runtime::ContextConfig {
            kv_type_k: Some(
                ramforge_runtime::KvCacheType::parse(&self.kv_type_k)
                    .map_err(|error| anyhow::anyhow!(error))?,
            ),
            kv_type_v: Some(
                ramforge_runtime::KvCacheType::parse(&self.kv_type_v)
                    .map_err(|error| anyhow::anyhow!(error))?,
            ),
            flash_attn: Some(
                ramforge_runtime::FlashAttentionMode::parse(&self.flash_attn)
                    .map_err(|error| anyhow::anyhow!(error))?,
            ),
            batch_tokens: self.batch,
            ubatch_tokens: self.ubatch,
            sequence_max: self.sequence_max,
            kv_unified: self.kv_unified.then_some(true),
            threads_batch: None,
            offload_kqv: Some(!self.no_kv_offload),
            op_offload: Some(!self.no_op_offload),
        };
        config.validate().map_err(|error| anyhow::anyhow!(error))?;
        Ok(config)
    }
}

/// Resolve `0` to the machine's physical-core count, matching the runtime
/// plan default. The logical count is the fallback when topology is unknown.
fn resolve_thread_count(requested: u32) -> anyhow::Result<u32> {
    if requested > 0 {
        return Ok(requested);
    }
    let machine = collect_machine_profile(&MachineProfileConfig::default());
    let available = machine
        .cpu
        .available_threads
        .as_ref()
        .copied()
        .or_else(|| {
            std::thread::available_parallelism()
                .ok()
                .and_then(|value| u32::try_from(value.get()).ok())
        })
        .unwrap_or(1)
        .max(1);
    let physical = machine
        .cpu
        .hardware_physical_cores
        .as_ref()
        .copied()
        .unwrap_or(available)
        .clamp(1, available);
    Ok(physical)
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum InferenceBackend {
    /// Existing RAMforge custom CPU engine; retained as the default reference path.
    Legacy,
    /// ForgeCore/libllama model/context/batch/decode/logits path; CPU, GPU, or hybrid placement via --device/--gpu-layers.
    #[value(name = "forgecore", alias = "forge-core")]
    ForgeCore,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum ResidencyPolicyArg {
    Off,
    Observe,
    Conservative,
    MemoryBound,
    ReuseAware,
    Active,
}

impl ResidencyPolicyArg {
    fn mode(self) -> ResidencyPolicyMode {
        match self {
            Self::Off => ResidencyPolicyMode::Off,
            Self::Observe => ResidencyPolicyMode::Observe,
            Self::Conservative => ResidencyPolicyMode::Conservative,
            Self::MemoryBound => ResidencyPolicyMode::MemoryBound,
            Self::ReuseAware => ResidencyPolicyMode::ReuseAware,
            Self::Active => ResidencyPolicyMode::Active,
        }
    }

    fn applies(self) -> bool {
        matches!(
            self,
            Self::Conservative | Self::MemoryBound | Self::ReuseAware | Self::Active
        )
    }
}

#[allow(clippy::large_enum_variant)]
#[derive(Subcommand)]
enum KvCommands {
    /// Inspect model KV architecture, sequence mode and format capabilities
    Inspect {
        model: PathBuf,
        #[arg(long, default_value_t = 256)]
        context: u64,
        #[arg(long, default_value_t = 1)]
        sequences: u64,
        /// Model unified KV storage instead of native split per-sequence storage
        #[arg(long)]
        kv_unified: bool,
        #[arg(long, value_name = "PATH")]
        performance_profile: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Estimate KV memory across formats and contexts without loading the model
    Estimate {
        model: PathBuf,
        #[arg(long, default_value_t = 256)]
        context: u64,
        #[arg(long, default_value_t = 1)]
        sequences: u64,
        #[arg(long, default_value = "f16,bf16,q8_0,q5_1,q5_0,q4_1,q4_0")]
        formats: String,
        #[arg(long)]
        kv_unified: bool,
        #[arg(long)]
        json: bool,
    },
    /// Measure native KV allocation, placement and sequence mode
    Allocation {
        model: PathBuf,
        #[arg(long, default_value_t = 256)]
        context: u32,
        #[arg(long, default_value_t = 1)]
        sequences: u32,
        #[arg(long, default_value = "f16")]
        kv_type_k: String,
        #[arg(long, default_value = "f16")]
        kv_type_v: String,
        #[arg(long, default_value = "auto")]
        flash_attn: String,
        #[arg(long, default_value_t = 64)]
        batch: u32,
        #[arg(long, default_value_t = 64)]
        ubatch: u32,
        /// Use one unified KV buffer across sequences
        #[arg(long)]
        kv_unified: bool,
        /// Disable GPU placement of KQV/KV buffers
        #[arg(long)]
        no_kv_offload: bool,
        #[arg(long, default_value = "cpu")]
        device: String,
        #[arg(long, default_value_t = 0)]
        gpu_layers: u32,
        #[arg(long, value_name = "PATH")]
        performance_profile: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Compare reference and candidate KV formats over one or more prompts
    Quality {
        model: PathBuf,
        #[arg(long, default_value_t = 256)]
        context: u32,
        #[arg(long, default_value_t = 1)]
        sequences: u32,
        #[arg(long, default_value = "cpu")]
        device: String,
        #[arg(long, default_value_t = 0)]
        gpu_layers: u32,
        #[arg(long, default_value = "f16")]
        reference_format: String,
        #[arg(long)]
        reference_format_k: Option<String>,
        #[arg(long)]
        reference_format_v: Option<String>,
        #[arg(long, default_value = "q8_0")]
        candidate_format: String,
        #[arg(long)]
        candidate_format_k: Option<String>,
        #[arg(long)]
        candidate_format_v: Option<String>,
        #[arg(long, default_value = "auto")]
        flash_attn: String,
        #[arg(long, default_value_t = 64)]
        batch: u32,
        #[arg(long, default_value_t = 64)]
        ubatch: u32,
        #[arg(long)]
        kv_unified: bool,
        /// Accept similarity-validated output as passing evidence
        #[arg(long)]
        allow_similar: bool,
        /// Prompt to compare; repeat the flag for a multi-prompt suite
        /// (at least two distinct prompts are required for admission)
        #[arg(
            long,
            default_values = ["The capital of France is", "Name three primary colors:"]
        )]
        prompt: Vec<String>,
        /// Optional expected substring for each prompt, in the same order
        #[arg(long)]
        expect: Vec<String>,
        #[arg(long, default_value_t = 32)]
        max_tokens: u32,
        #[arg(long, default_value_t = 2)]
        runs: u32,
        #[arg(long, default_value_t = 1)]
        warmup: u32,
        #[arg(long, value_name = "PATH")]
        performance_profile: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Plan the largest fitted context per format and sequence count
    Budget {
        model: PathBuf,
        #[arg(long)]
        ram: Option<String>,
        #[arg(long)]
        vram: Option<String>,
        #[arg(long, default_value = "1GiB")]
        reserve: String,
        #[arg(long, default_value = "f16,bf16,q8_0,q5_1,q5_0,q4_1,q4_0")]
        formats: String,
        #[arg(long, default_value = "1,2")]
        sequences: String,
        #[arg(long)]
        max_context: Option<u64>,
        /// Minimum requested context for max-sequences/min-memory objectives
        #[arg(long, default_value_t = 256)]
        min_context: u64,
        /// max-context, max-sequences, min-memory, or balanced
        #[arg(long, default_value = "max-context")]
        objective: String,
        /// Budget only KV bytes instead of weights+KV+compute+overhead
        #[arg(long)]
        kv_only: bool,
        #[arg(long)]
        kv_unified: bool,
        #[arg(long, default_value = "cpu")]
        device: String,
        #[arg(long, default_value_t = 0)]
        gpu_layers: u32,
        #[arg(long, value_name = "PATH")]
        performance_profile: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Measure prompt-prefix reuse with and without resident KV reuse
    Reuse {
        model: PathBuf,
        #[arg(long, default_value_t = 256)]
        context: u32,
        #[arg(long, default_value_t = 1)]
        sequences: u32,
        #[arg(long, default_value = "cpu")]
        device: String,
        #[arg(long, default_value_t = 0)]
        gpu_layers: u32,
        #[arg(long, default_value = "f16")]
        kv_type_k: String,
        #[arg(long, default_value = "f16")]
        kv_type_v: String,
        #[arg(long, default_value = "auto")]
        flash_attn: String,
        #[arg(long, default_value_t = 64)]
        batch: u32,
        #[arg(long, default_value_t = 64)]
        ubatch: u32,
        #[arg(long)]
        kv_unified: bool,
        /// Prompt to measure; repeat the flag for multiple prompt pairs
        #[arg(long, default_value = "The capital of France is")]
        prompt: Vec<String>,
        #[arg(long, default_value_t = 8)]
        max_tokens: u32,
        #[arg(long, default_value_t = 3)]
        runs: u32,
        #[arg(long, default_value_t = 1)]
        warmup: u32,
        #[arg(long, value_name = "PATH")]
        performance_profile: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Probe real multi-sequence prefill in one native context
    Sequences {
        model: PathBuf,
        #[arg(long, default_value_t = 256)]
        context: u32,
        #[arg(long, default_value_t = 2)]
        sequences: u32,
        #[arg(long, default_value = "cpu")]
        device: String,
        #[arg(long, default_value_t = 0)]
        gpu_layers: u32,
        #[arg(long, default_value = "f16")]
        kv_type_k: String,
        #[arg(long, default_value = "f16")]
        kv_type_v: String,
        #[arg(long, default_value = "auto")]
        flash_attn: String,
        #[arg(long, default_value_t = 256)]
        batch: u32,
        #[arg(long, default_value_t = 256)]
        ubatch: u32,
        #[arg(long)]
        kv_unified: bool,
        /// Use one concurrent native batched prefill/decode instead of sequential
        #[arg(long)]
        batched: bool,
        /// Generate this many greedy tokens per sequence; 0 probes first-token logits only
        #[arg(long, default_value_t = 0)]
        generate: u32,
        /// Prompt for one sequence; repeat for multiple sequences
        #[arg(long, default_value = "The capital of France is")]
        prompt: Vec<String>,
        #[arg(long)]
        json: bool,
    },
    /// Show persisted KV allocation, quality and reuse evidence
    History {
        #[arg(long, value_name = "PATH")]
        performance_profile: PathBuf,
        #[arg(long, default_value_t = 20)]
        limit: usize,
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand)]
enum ScheduleCommands {
    /// Schedule and execute independent requests through one context
    Run {
        model: PathBuf,
        #[arg(long, default_value_t = 512)]
        context: u32,
        #[arg(long, default_value_t = 4096)]
        batch: u32,
        #[arg(long, default_value_t = 4096)]
        ubatch: u32,
        #[arg(long, default_value = "cpu")]
        device: String,
        #[arg(long, default_value_t = 0)]
        gpu_layers: u32,
        #[arg(long, default_value = "f16")]
        kv_type_k: String,
        #[arg(long, default_value = "f16")]
        kv_type_v: String,
        #[arg(long, default_value = "auto")]
        flash_attn: String,
        #[arg(long, default_value = "balanced")]
        policy: String,
        /// Comma-separated GPU layers to stage after load
        #[arg(long, default_value = "")]
        staged_layers: String,
        /// Device budget for staged layers
        #[arg(long)]
        staged_budget: Option<String>,
        /// Let the existing staging planner choose layers within the budget
        #[arg(long)]
        staged_auto: bool,
        #[arg(long, default_value_t = 4)]
        max_batch_requests: usize,
        #[arg(long, default_value_t = 64)]
        max_queue: usize,
        #[arg(long, default_value_t = 16)]
        max_tokens: u32,
        #[arg(long, default_value_t = 0)]
        priority: u8,
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        #[arg(long)]
        top_k: Option<u32>,
        #[arg(long)]
        top_p: Option<f32>,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Simple prompt; repeat for multiple requests
        #[arg(long)]
        request: Vec<String>,
        /// JSON array with prompt/max_tokens/priority/temperature/top_k/top_p/seed/stop_tokens/deadline_ms
        #[arg(long, value_name = "PATH")]
        requests_json: Option<PathBuf>,
        #[arg(long)]
        host_budget: Option<String>,
        #[arg(long)]
        vram_budget: Option<String>,
        #[arg(long, default_value = "256MiB")]
        headroom: String,
        #[arg(long, value_name = "PATH")]
        performance_profile: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Run a genuine iteration-level continuous session with arrivals during decode
    Continuous {
        model: PathBuf,
        #[arg(long, default_value_t = 512)]
        context: u32,
        #[arg(long, default_value_t = 4096)]
        batch: u32,
        #[arg(long, default_value_t = 4096)]
        ubatch: u32,
        #[arg(long, default_value = "cpu")]
        device: String,
        #[arg(long, default_value_t = 0)]
        gpu_layers: u32,
        #[arg(long, default_value = "f16")]
        kv_type_k: String,
        #[arg(long, default_value = "f16")]
        kv_type_v: String,
        #[arg(long, default_value = "auto")]
        flash_attn: String,
        #[arg(long, default_value = "balanced")]
        policy: String,
        #[arg(long, default_value_t = 4)]
        max_active: usize,
        #[arg(long, default_value_t = 64)]
        max_queue: usize,
        #[arg(long, default_value_t = 512)]
        max_batch_tokens: u32,
        #[arg(long, default_value_t = 256)]
        max_prefill_tokens: u32,
        #[arg(long, default_value_t = 100_000)]
        max_iterations: u64,
        #[arg(long, default_value_t = 16)]
        max_tokens: u32,
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        #[arg(long, default_value_t = 0)]
        priority: u8,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Simple prompt; repeat for multiple requests
        #[arg(long)]
        request: Vec<String>,
        /// JSON array with prompt/max_tokens/arrival_iteration/arrival_ms/...
        #[arg(long, value_name = "PATH")]
        requests_json: Option<PathBuf>,
        #[arg(long)]
        host_budget: Option<String>,
        #[arg(long)]
        vram_budget: Option<String>,
        #[arg(long, default_value = "64MiB")]
        headroom: String,
        /// Optional profile store for prediction evidence and promoted configs
        #[arg(long, value_name = "PATH")]
        performance_profile: Option<PathBuf>,
        /// Versioned live runtime configuration applied to this execution
        #[arg(long, value_name = "PATH")]
        runtime_config: Option<PathBuf>,
        /// Apply the promoted continuous configuration from the profile store
        #[arg(long)]
        use_promoted: bool,
        /// Required to authorize the continuous session
        #[arg(long)]
        confirm: bool,
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand)]
enum OptimizeCommands {
    /// Run a baseline/candidate continuous experiment and record the decision
    Cycle {
        model: PathBuf,
        #[arg(long, default_value_t = 512)]
        context: u32,
        #[arg(long, default_value_t = 512)]
        batch: u32,
        #[arg(long, default_value_t = 512)]
        ubatch: u32,
        #[arg(long, default_value = "cpu")]
        device: String,
        #[arg(long, default_value_t = 0)]
        gpu_layers: u32,
        #[arg(long, default_value = "f16")]
        kv_type_k: String,
        #[arg(long, default_value = "f16")]
        kv_type_v: String,
        #[arg(long, default_value = "auto")]
        flash_attn: String,
        #[arg(long, default_value = "balanced")]
        policy: String,
        #[arg(long, default_value_t = 2)]
        max_active: usize,
        #[arg(long, default_value_t = 32)]
        max_queue: usize,
        #[arg(long, default_value_t = 512)]
        max_batch_tokens: u32,
        #[arg(long, default_value_t = 256)]
        baseline_prefill: u32,
        #[arg(long, default_value_t = 64)]
        candidate_prefill: u32,
        #[arg(long)]
        candidate_active: Option<usize>,
        #[arg(long)]
        candidate_batch: Option<u32>,
        #[arg(long, default_value_t = 16)]
        max_tokens: u32,
        #[arg(long, default_value_t = 2)]
        trials: u32,
        #[arg(long, value_name = "PATH")]
        requests_json: PathBuf,
        #[arg(long)]
        host_budget: Option<String>,
        #[arg(long)]
        vram_budget: Option<String>,
        #[arg(long, default_value = "64MiB")]
        headroom: String,
        #[arg(long, value_name = "PATH")]
        performance_profile: Option<PathBuf>,
        /// Minimum median throughput improvement in basis points
        #[arg(long, default_value_t = 500)]
        min_improvement_bps: u32,
        /// Maximum allowed p95 completion-latency regression in basis points
        #[arg(long, default_value_t = 1000)]
        max_latency_regression_bps: u32,
        #[arg(long, default_value_t = 0)]
        min_promotion_interval_ms: u64,
        #[arg(long, default_value_t = 0)]
        min_experiment_interval_ms: u64,
        #[arg(long, default_value_t = 0)]
        min_rollback_interval_ms: u64,
        #[arg(long)]
        confirm: bool,
        #[arg(long)]
        json: bool,
    },
    /// Inspect the supported optimization parameter descriptors
    Dimensions {
        #[arg(long, default_value_t = 512)]
        native_batch: u32,
        #[arg(long)]
        json: bool,
    },
    /// Preview bounded multi-dimensional candidates without executing them
    Candidates {
        #[arg(long, default_value_t = 2)]
        max_active: usize,
        #[arg(long, default_value_t = 512)]
        max_batch_tokens: u32,
        #[arg(long, default_value_t = 256)]
        max_prefill_tokens: u32,
        #[arg(long, default_value = "balanced")]
        policy: String,
        #[arg(long, default_value_t = 6)]
        max_candidates: usize,
        #[arg(long, value_name = "PATH")]
        performance_profile: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Run a baseline/prefill-only/active-only/combined interaction experiment
    Interaction {
        model: PathBuf,
        #[arg(long, default_value_t = 512)]
        context: u32,
        #[arg(long, default_value_t = 512)]
        batch: u32,
        #[arg(long, default_value_t = 512)]
        ubatch: u32,
        #[arg(long, default_value = "cpu")]
        device: String,
        #[arg(long, default_value_t = 0)]
        gpu_layers: u32,
        #[arg(long, default_value = "f16")]
        kv_type_k: String,
        #[arg(long, default_value = "f16")]
        kv_type_v: String,
        #[arg(long, default_value = "auto")]
        flash_attn: String,
        #[arg(long, default_value = "balanced")]
        policy: String,
        #[arg(long, default_value_t = 2)]
        baseline_active: usize,
        #[arg(long, default_value_t = 3)]
        candidate_active: usize,
        #[arg(long, default_value_t = 16)]
        baseline_prefill: u32,
        #[arg(long, default_value_t = 128)]
        candidate_prefill: u32,
        #[arg(long, default_value_t = 512)]
        max_batch_tokens: u32,
        #[arg(long, default_value_t = 8)]
        max_tokens: u32,
        #[arg(long, default_value_t = 2)]
        trials: u32,
        #[arg(long, value_name = "PATH")]
        requests_json: PathBuf,
        #[arg(long)]
        host_budget: Option<String>,
        #[arg(long)]
        vram_budget: Option<String>,
        #[arg(long, default_value = "64MiB")]
        headroom: String,
        #[arg(long, value_name = "PATH")]
        performance_profile: Option<PathBuf>,
        #[arg(long, default_value_t = 500)]
        min_improvement_bps: u32,
        #[arg(long, default_value_t = 1000)]
        max_latency_regression_bps: u32,
        #[arg(long)]
        confirm: bool,
        #[arg(long)]
        json: bool,
    },
    /// Inspect runtime parameter mutability and supported application boundary
    Mutability {
        #[arg(long)]
        json: bool,
    },
    /// Evaluate bounded feedback between two real execution reports and optionally apply
    Feedback {
        #[arg(long, value_name = "PATH")]
        baseline: PathBuf,
        #[arg(long, value_name = "PATH")]
        candidate: PathBuf,
        #[arg(long, value_name = "PATH")]
        policy: Option<PathBuf>,
        #[arg(long, value_name = "PATH")]
        state: PathBuf,
        #[arg(long, value_name = "PATH")]
        bundle: Option<PathBuf>,
        #[arg(long, value_name = "PATH")]
        config: Option<PathBuf>,
        #[arg(long, value_name = "PATH")]
        journal: Option<PathBuf>,
        #[arg(long, default_value_t = 10_000_000_000)]
        host_budget: u64,
        #[arg(long, default_value_t = 0)]
        vram_budget: u64,
        #[arg(long)]
        apply: bool,
        #[arg(long)]
        confirm: bool,
        #[arg(long)]
        json: bool,
    },
    /// Evaluate predictive interval coverage and error on a JSON record set
    Calibration {
        #[arg(long, value_name = "PATH")]
        file: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// Chronologically validate persisted predictions without leakage
    Validation {
        #[arg(long, value_name = "PATH")]
        performance_profile: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// Inspect optimization versions, corrections, regressions and rollbacks
    History {
        #[arg(long, value_name = "PATH")]
        performance_profile: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// Measure the active configuration and apply policy-controlled recovery
    Monitor {
        model: PathBuf,
        #[arg(long, default_value_t = 512)]
        context: u32,
        #[arg(long, default_value_t = 512)]
        batch: u32,
        #[arg(long, default_value_t = 512)]
        ubatch: u32,
        #[arg(long, default_value = "cpu")]
        device: String,
        #[arg(long, default_value_t = 0)]
        gpu_layers: u32,
        #[arg(long, default_value = "f16")]
        kv_type_k: String,
        #[arg(long, default_value = "f16")]
        kv_type_v: String,
        #[arg(long, default_value = "auto")]
        flash_attn: String,
        #[arg(long, default_value_t = 8)]
        max_tokens: u32,
        #[arg(long, default_value_t = 2)]
        trials: u32,
        #[arg(long, value_name = "PATH")]
        requests_json: PathBuf,
        #[arg(long)]
        host_budget: Option<String>,
        #[arg(long)]
        vram_budget: Option<String>,
        #[arg(long, default_value = "64MiB")]
        headroom: String,
        #[arg(long, value_name = "PATH")]
        performance_profile: PathBuf,
        #[arg(long, default_value_t = 1000)]
        severity_bps: u32,
        #[arg(long, default_value_t = 2)]
        min_observations: u32,
        #[arg(long, default_value_t = 900000)]
        cooldown_ms: u64,
        #[arg(long)]
        enable_auto_recovery: bool,
        #[arg(long, default_value = "C")]
        autonomy: String,
        #[arg(long, default_value_t = 1)]
        max_automatic_recoveries: u32,
        #[arg(long)]
        confirm: bool,
        #[arg(long)]
        json: bool,
    },
    /// Roll back to the active version's parent and verify it through execution
    Rollback {
        model: PathBuf,
        #[arg(long, default_value_t = 512)]
        context: u32,
        #[arg(long, default_value_t = 512)]
        batch: u32,
        #[arg(long, default_value_t = 512)]
        ubatch: u32,
        #[arg(long, default_value = "cpu")]
        device: String,
        #[arg(long, default_value_t = 0)]
        gpu_layers: u32,
        #[arg(long, default_value = "f16")]
        kv_type_k: String,
        #[arg(long, default_value = "f16")]
        kv_type_v: String,
        #[arg(long, default_value = "auto")]
        flash_attn: String,
        #[arg(long, default_value_t = 8)]
        max_tokens: u32,
        #[arg(long, value_name = "PATH")]
        requests_json: PathBuf,
        #[arg(long)]
        host_budget: Option<String>,
        #[arg(long)]
        vram_budget: Option<String>,
        #[arg(long, default_value = "64MiB")]
        headroom: String,
        #[arg(long, value_name = "PATH")]
        performance_profile: PathBuf,
        #[arg(long, default_value = "regression or explicit rollback")]
        reason: String,
        #[arg(long, default_value_t = 0)]
        min_rollback_interval_ms: u64,
        #[arg(long)]
        confirm: bool,
        #[arg(long)]
        json: bool,
    },
    /// Atomically apply an arbitrated multi-parameter adaptation bundle
    Bundle {
        #[arg(long, value_name = "PATH")]
        file: PathBuf,
        #[arg(long, value_name = "PATH")]
        config: PathBuf,
        #[arg(long, value_name = "PATH")]
        journal: Option<PathBuf>,
        #[arg(long, default_value_t = 10_000_000_000)]
        host_budget: u64,
        #[arg(long, default_value_t = 0)]
        vram_budget: u64,
        #[arg(long, default_value_t = 0)]
        host_used: u64,
        #[arg(long, default_value_t = 0)]
        vram_used: u64,
        #[arg(long)]
        decode_latency_degraded: bool,
        /// Inject a failure after apply to verify bounded rollback
        #[arg(long)]
        fail_after_apply: bool,
        #[arg(long)]
        confirm: bool,
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand)]
enum SupervisorCommands {
    /// Inspect supervisor state, workloads and journal health without mutation
    Status {
        #[arg(long, value_name = "PATH")]
        state: PathBuf,
        #[arg(long, value_name = "PATH")]
        journal: PathBuf,
        #[arg(long, default_value_t = 20)]
        limit: usize,
        #[arg(long)]
        json: bool,
    },
    /// Initialize/recover and run bounded supervision ticks
    Run {
        #[arg(long, value_name = "PATH")]
        state: PathBuf,
        #[arg(long, value_name = "PATH")]
        journal: PathBuf,
        #[arg(long, value_name = "PATH")]
        workloads: PathBuf,
        #[arg(long, default_value = "512MiB")]
        host_budget: String,
        #[arg(long, default_value = "0")]
        vram_budget: String,
        /// Versioned live runtime configuration passed to executed workloads
        #[arg(long, value_name = "PATH")]
        runtime_config: Option<PathBuf>,
        #[arg(long, default_value_t = 2)]
        max_active: usize,
        #[arg(long, default_value_t = 1)]
        ticks: u32,
        /// Do not re-register workloads; run the persisted registry as-is
        #[arg(long)]
        skip_register: bool,
        #[arg(long)]
        execute: bool,
        #[arg(long)]
        confirm: bool,
        #[arg(long)]
        json: bool,
    },
    /// Gracefully stop the supervisor and persist the clean-shutdown marker
    Shutdown {
        #[arg(long, value_name = "PATH")]
        state: PathBuf,
        #[arg(long, value_name = "PATH")]
        journal: PathBuf,
        #[arg(long)]
        confirm: bool,
        #[arg(long)]
        json: bool,
    },
    /// Recover persisted intent conservatively without replaying uncertain work
    Recover {
        #[arg(long, value_name = "PATH")]
        state: PathBuf,
        #[arg(long, value_name = "PATH")]
        journal: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// Inspect durable journal records and integrity health
    Journal {
        #[arg(long, value_name = "PATH")]
        journal: PathBuf,
        #[arg(long, default_value_t = 50)]
        limit: usize,
        #[arg(long)]
        json: bool,
    },
    /// List registered workloads and their last observed state
    Workloads {
        #[arg(long, value_name = "PATH")]
        state: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// Report weighted service shares from persisted workload state
    Fairness {
        #[arg(long, value_name = "PATH")]
        state: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// Verify journal framing, checksums and sequence ordering
    JournalVerify {
        #[arg(long, value_name = "PATH")]
        journal: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// List durable global operations reconstructed from the journal
    Operations {
        #[arg(long, value_name = "PATH")]
        journal: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// Arbitrate a bounded set of adaptation candidates against hard budgets
    AdaptationCheck {
        #[arg(long, value_name = "PATH")]
        file: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// Materialize a compacted operation-registry snapshot at the journal boundary
    OperationsSnapshot {
        #[arg(long, value_name = "PATH")]
        journal: PathBuf,
        /// Inject a child-process exit at a registry snapshot phase
        #[arg(long)]
        fault_window: Option<String>,
        #[arg(long)]
        json: bool,
    },
    /// Inspect one durable global operation and registry verification
    OperationInspect {
        #[arg(long, value_name = "PATH")]
        journal: PathBuf,
        #[arg(long)]
        operation: String,
        #[arg(long)]
        json: bool,
    },
    /// Inspect cross-process journal lock ownership
    JournalLock {
        #[arg(long, value_name = "PATH")]
        journal: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// Compact records already covered by the durable snapshot
    JournalCompact {
        #[arg(long, value_name = "PATH")]
        state: PathBuf,
        #[arg(long, value_name = "PATH")]
        journal: PathBuf,
        #[arg(long)]
        confirm: bool,
        #[arg(long)]
        json: bool,
    },
    /// Classify compatibility between two persisted workload keys
    Compatibility {
        #[arg(long, value_name = "PATH")]
        source: PathBuf,
        #[arg(long, value_name = "PATH")]
        target: PathBuf,
        #[arg(long, default_value_t = 0)]
        evidence: u32,
        #[arg(long)]
        json: bool,
    },
    /// Inspect snapshot manifest and retained generations
    Snapshot {
        #[arg(long, value_name = "PATH")]
        state: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// Report derived operational health from actual subsystem observations
    Health {
        #[arg(long, value_name = "PATH")]
        state: PathBuf,
        #[arg(long, value_name = "PATH")]
        journal: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// Show durable output provenance for supervised workloads
    Provenance {
        #[arg(long, value_name = "PATH")]
        state: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// Record that persisted output was exposed to an external caller
    OutputExpose {
        #[arg(long, value_name = "PATH")]
        state: PathBuf,
        #[arg(long, value_name = "PATH")]
        journal: PathBuf,
        #[arg(long)]
        workload: String,
        #[arg(long)]
        tokens: u64,
        #[arg(long)]
        confirm: bool,
        #[arg(long)]
        json: bool,
    },
    /// Record caller acknowledgement of exposed output
    OutputAck {
        #[arg(long, value_name = "PATH")]
        state: PathBuf,
        #[arg(long, value_name = "PATH")]
        journal: PathBuf,
        #[arg(long)]
        workload: String,
        #[arg(long)]
        confirm: bool,
        #[arg(long)]
        json: bool,
    },
    /// Terminate this process at a controlled persistence boundary (fault injection)
    FaultInject {
        #[arg(long, value_name = "PATH")]
        state: PathBuf,
        #[arg(long, value_name = "PATH")]
        journal: PathBuf,
        #[arg(long, value_name = "PATH")]
        workloads: PathBuf,
        #[arg(long, default_value = "512MiB")]
        host_budget: String,
        #[arg(long, default_value_t = 1)]
        max_active: usize,
        #[arg(long, default_value = "after-intent")]
        window: String,
        /// Select a deterministic randomized window from the supported set
        #[arg(long, default_value_t = 0)]
        seed: u64,
        #[arg(long)]
        confirm: bool,
        #[arg(long)]
        json: bool,
    },
    /// Inspect, restart, abandon or require intervention for uncertain work
    RecoveryAuthorize {
        #[arg(long, value_name = "PATH")]
        state: PathBuf,
        #[arg(long, value_name = "PATH")]
        journal: PathBuf,
        #[arg(long)]
        workload: String,
        #[arg(long, default_value = "inspect")]
        mode: String,
        #[arg(long, default_value = "manual")]
        authorization: String,
        #[arg(long)]
        confirm: bool,
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand)]
enum ResidencyCommands {
    /// Print the native residency capability contracts
    Capabilities {
        #[arg(long)]
        json: bool,
    },
    /// Plan residency actions for a model and dual memory budget
    Plan {
        model: PathBuf,
        #[arg(long)]
        ram: Option<String>,
        #[arg(long)]
        vram: Option<String>,
        #[arg(long, default_value_t = 0)]
        gpu_layers: u32,
        #[arg(long, default_value_t = 512)]
        context: u32,
        #[arg(long, default_value = "f16")]
        kv_type_k: String,
        #[arg(long, default_value = "f16")]
        kv_type_v: String,
        #[arg(long, default_value = "balanced")]
        objective: String,
        #[arg(long, value_name = "PATH")]
        performance_profile: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Report MoE expert residency advice from metadata
    Moe {
        model: PathBuf,
        #[arg(long, default_value_t = 16)]
        capacity_slots: u32,
        #[arg(long)]
        json: bool,
    },
    /// Measure a real pinned/device transfer through forge-staging
    Transfer {
        #[arg(long, default_value = "64MiB")]
        bytes: String,
        #[arg(long, default_value_t = 5)]
        iterations: u32,
        #[arg(long, default_value_t = 3)]
        warmup: u32,
        #[arg(long, default_value = "pinned")]
        memory: String,
        #[arg(long, default_value = "both")]
        direction: String,
        #[arg(long, default_value_t = 0)]
        device_index: u32,
        #[arg(long, value_name = "PATH")]
        performance_profile: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand)]
enum IoCommands {
    /// Run a bounded concurrent read pipeline on a local file
    Bench {
        model: PathBuf,
        #[arg(long, default_value = "64MiB")]
        bytes: String,
        #[arg(long, default_value = "0")]
        offset: String,
        #[arg(long, default_value = "4MiB")]
        chunk: String,
        #[arg(long, default_value_t = 4)]
        queue: u32,
        #[arg(long, default_value_t = 2)]
        iterations: u32,
        #[arg(long, value_name = "PATH")]
        performance_profile: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Plan working-set placement and a bounded I/O pipeline
    Plan {
        model: PathBuf,
        #[arg(long)]
        ram: Option<String>,
        #[arg(long)]
        vram: Option<String>,
        #[arg(long, default_value_t = 0)]
        gpu_layers: u32,
        #[arg(long, default_value_t = 512)]
        context: u32,
        #[arg(long, default_value = "f16")]
        kv_type_k: String,
        #[arg(long, default_value = "f16")]
        kv_type_v: String,
        #[arg(long, default_value = "4MiB")]
        chunk: String,
        #[arg(long, default_value_t = 4)]
        queue: u32,
        #[arg(long)]
        read_bytes_per_second: Option<u64>,
        #[arg(long, default_value = "balanced")]
        objective: String,
        #[arg(long)]
        json: bool,
    },
    /// Show persisted R7-R9 scheduler, residency and I/O evidence
    History {
        #[arg(long, value_name = "PATH")]
        performance_profile: PathBuf,
        #[arg(long, default_value_t = 20)]
        limit: usize,
        #[arg(long)]
        json: bool,
    },
    /// Describe access mechanisms, movement capabilities and a controlled streaming plan
    Streaming {
        model: PathBuf,
        #[arg(long)]
        ram: Option<String>,
        #[arg(long)]
        vram: Option<String>,
        #[arg(long, default_value_t = 0)]
        gpu_layers: u32,
        #[arg(long, default_value_t = 512)]
        context: u32,
        #[arg(long, default_value = "f16")]
        kv_type_k: String,
        #[arg(long, default_value = "f16")]
        kv_type_v: String,
        #[arg(long, default_value = "4MiB")]
        chunk: String,
        #[arg(long, default_value_t = 4)]
        queue: u32,
        #[arg(long)]
        json: bool,
    },
    /// Measure serial versus bounded pipelined read/consume coordination
    Overlap {
        /// File to read; any regular local file is valid
        file: PathBuf,
        #[arg(long, default_value = "64MiB")]
        bytes: String,
        #[arg(long, default_value = "0")]
        offset: String,
        #[arg(long, default_value = "4MiB")]
        chunk: String,
        #[arg(long, default_value_t = 4)]
        queue: u32,
        #[arg(long, default_value_t = 4)]
        consumer_passes: u32,
        #[arg(long)]
        json: bool,
    },
    /// Measure real-model layer load/compute overlap in the legacy CPU engine
    OverlapModel {
        /// Path to the GGUF model file
        model: PathBuf,
        /// Hard host RAM budget for loading and streaming layers
        #[arg(long, default_value = "512MiB")]
        ram: String,
        /// CPU threads used by the compute backend
        #[arg(long)]
        threads: Option<usize>,
        /// Prompt whose first token is forwarded through both paths
        #[arg(long, default_value = "Hello")]
        prompt: String,
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand)]
enum OrchestrateCommands {
    /// Build a global plan in shadow mode; never applies or executes it
    Shadow {
        /// Path to the GGUF model file
        model: PathBuf,
        /// Hard host RAM budget for planning
        #[arg(long)]
        ram: String,
        /// Device VRAM budget; defaults to observed free memory for GPU modes
        #[arg(long)]
        vram: Option<String>,
        /// Context length used for KV and working-set accounting
        #[arg(long, default_value_t = 512)]
        context: u32,
        /// Maximum concurrent sequences considered by the planner
        #[arg(long, default_value_t = 1)]
        sequences: u32,
        /// Prompt tokens per request used for planning metrics
        #[arg(long, default_value_t = 16)]
        prompt_tokens: u64,
        /// Maximum generated tokens per request
        #[arg(long, default_value_t = 32)]
        max_tokens: u64,
        /// Backend scope for capability checks
        #[arg(long, value_enum, default_value_t = InferenceBackend::Legacy)]
        backend: InferenceBackend,
        /// Device scope: cpu, auto, or a device id
        #[arg(long, default_value = "cpu")]
        device: String,
        /// Requested static GPU layers for the placement alternatives
        #[arg(long, default_value_t = 0)]
        gpu_layers: u32,
        /// K cache type for KV accounting
        #[arg(long, default_value = "f16")]
        kv_type_k: String,
        /// V cache type for KV accounting
        #[arg(long, default_value = "f16")]
        kv_type_v: String,
        /// Global objective: max-throughput, min-ttft, min-latency,
        /// min-memory, max-capacity, balanced, or quality-constrained
        #[arg(long, default_value = "balanced")]
        objective: String,
        /// Reject unknown/stale evidence instead of allowing it as a limitation
        #[arg(long)]
        strict: bool,
        /// Minimum candidate confidence in basis points
        #[arg(long, default_value_t = 0)]
        min_confidence: u16,
        /// Optional persistent profile store for quality, prediction and shadow evidence
        #[arg(long, value_name = "PATH")]
        performance_profile: Option<PathBuf>,
        /// Output the complete shadow plan as JSON
        #[arg(long)]
        json: bool,
    },
    /// Build a plan, then execute it under controller authority; requires --confirm
    Execute {
        /// Path to the GGUF model file
        model: PathBuf,
        /// Hard host RAM budget for planning and the controller reservation
        #[arg(long)]
        ram: String,
        /// Device VRAM budget; defaults to observed free memory for GPU modes
        #[arg(long)]
        vram: Option<String>,
        /// Context length used for KV and working-set accounting
        #[arg(long, default_value_t = 512)]
        context: u32,
        /// Maximum concurrent sequences considered by the planner
        #[arg(long, default_value_t = 1)]
        sequences: u32,
        /// Prompt tokens per request used for planning metrics
        #[arg(long, default_value_t = 16)]
        prompt_tokens: u64,
        /// Maximum generated tokens for the real execution
        #[arg(long, default_value_t = 32)]
        max_tokens: u32,
        /// Backend scope for capability checks; only legacy CPU is executable
        #[arg(long, value_enum, default_value_t = InferenceBackend::Legacy)]
        backend: InferenceBackend,
        /// Device scope: cpu, auto, or a device id
        #[arg(long, default_value = "cpu")]
        device: String,
        /// Requested static GPU layers for the placement alternatives
        #[arg(long, default_value_t = 0)]
        gpu_layers: u32,
        /// K cache type for KV accounting
        #[arg(long, default_value = "f16")]
        kv_type_k: String,
        /// V cache type for KV accounting
        #[arg(long, default_value = "f16")]
        kv_type_v: String,
        /// Global objective: max-throughput, min-ttft, min-latency,
        /// min-memory, max-capacity, balanced, or quality-constrained
        #[arg(long, default_value = "balanced")]
        objective: String,
        /// Reject unknown/stale evidence instead of allowing it as a limitation
        #[arg(long)]
        strict: bool,
        /// Minimum candidate confidence in basis points
        #[arg(long, default_value_t = 0)]
        min_confidence: u16,
        /// Optional persistent profile store for planning evidence
        #[arg(long, value_name = "PATH")]
        performance_profile: Option<PathBuf>,
        /// Prompt text for the controlled execution
        #[arg(long, default_value = "The capital of France is")]
        prompt: String,
        /// CPU threads for the controlled execution; defaults to available parallelism
        #[arg(long)]
        threads: Option<usize>,
        /// Sampling temperature for the controlled execution
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        /// Optional top-k sampling bound
        #[arg(long)]
        top_k: Option<usize>,
        /// Optional nucleus sampling probability
        #[arg(long)]
        top_p: Option<f32>,
        /// Reservation lifetime in milliseconds; defaults to controller policy
        #[arg(long)]
        reservation_ttl_ms: Option<u64>,
        /// Required to authorize the controlled execution
        #[arg(long)]
        confirm: bool,
        /// Output the complete controller run as JSON
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand)]
enum ExecutionCommands {
    /// Compile an executable configuration from model/hardware/memory evidence
    Plan {
        model: PathBuf,
        #[arg(long)]
        ram: Option<String>,
        #[arg(long, default_value_t = 256)]
        context: u32,
        #[command(flatten)]
        context_args: ContextArgs,
        #[arg(long, default_value = "cpu")]
        device: String,
        #[arg(long, default_value_t = 0)]
        gpu_layers: u32,
        #[arg(long, value_name = "PATH")]
        performance_profile: Option<PathBuf>,
        #[arg(long, default_value = "balanced")]
        objective: String,
        #[arg(long)]
        max_ram: Option<String>,
        #[arg(long)]
        max_vram: Option<String>,
        #[arg(long, default_value_t = 32)]
        max_tokens: u32,
        /// Comma-separated KV formats to compare (default: context args KV types)
        #[arg(long)]
        kv_types: Option<String>,
        /// Maximum sequences per candidate
        #[arg(long, default_value_t = 1)]
        sequences: u32,
        #[arg(long)]
        json: bool,
    },
    /// Preflight, authorize, load, execute, reconcile and promote a plan
    Apply {
        plan_id: String,
        #[arg(long, value_name = "PATH")]
        performance_profile: PathBuf,
        #[arg(long)]
        confirm: bool,
        #[arg(long, default_value = "strict")]
        policy: String,
        #[arg(long, default_value = "The capital of France is")]
        prompt: String,
        #[arg(long, default_value_t = 16)]
        max_tokens: u32,
        #[arg(long, default_value_t = 2)]
        runs: u32,
        #[arg(long, default_value_t = 1)]
        warmup: u32,
        /// Optional expected substring used for a quality check on the execution output
        #[arg(long)]
        quality_expected: Option<String>,
        /// Reject evidence promotion unless the quality check passed
        #[arg(long)]
        require_quality: bool,
        /// Allow a bounded lower-GPU-layer fallback when best-effort preflight fails
        #[arg(long)]
        allow_fallback: bool,
        #[arg(long)]
        json: bool,
    },
    /// Inspect a persisted execution session
    Inspect {
        session_id: String,
        #[arg(long, value_name = "PATH")]
        performance_profile: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// List persisted execution sessions
    History {
        #[arg(long, value_name = "PATH")]
        performance_profile: PathBuf,
        #[arg(long, default_value_t = 20)]
        limit: usize,
        #[arg(long)]
        json: bool,
    },
    /// Compare two execution sessions
    Compare {
        a: String,
        b: String,
        #[arg(long, value_name = "PATH")]
        performance_profile: PathBuf,
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand)]
enum MemoryCommands {
    /// Load the model/context and record a measured memory snapshot
    Inspect {
        model: PathBuf,
        #[arg(long)]
        ram: Option<String>,
        #[arg(long, default_value_t = 256)]
        context: u32,
        #[command(flatten)]
        context_args: ContextArgs,
        #[arg(long, default_value = "cpu")]
        device: String,
        #[arg(long, default_value_t = 0)]
        gpu_layers: u32,
        #[arg(long, value_name = "PATH")]
        performance_profile: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Estimate memory from model metadata without loading the model
    Estimate {
        model: PathBuf,
        #[arg(long)]
        ram: Option<String>,
        #[arg(long, default_value_t = 256)]
        context: u32,
        #[command(flatten)]
        context_args: ContextArgs,
        #[arg(long, default_value_t = 0)]
        gpu_layers: u32,
        #[arg(long, default_value_t = 1)]
        sequences: u32,
        #[arg(long)]
        json: bool,
    },
    /// Build an explainable memory/residency plan from estimates and evidence
    Plan {
        model: PathBuf,
        #[arg(long)]
        ram: Option<String>,
        #[arg(long, default_value_t = 256)]
        context: u32,
        #[command(flatten)]
        context_args: ContextArgs,
        #[arg(long, default_value = "cpu")]
        device: String,
        #[arg(long, default_value_t = 0)]
        gpu_layers: u32,
        #[arg(long, value_name = "PATH")]
        performance_profile: Option<PathBuf>,
        #[arg(long, default_value = "balanced")]
        objective: String,
        #[arg(long)]
        max_ram: Option<String>,
        #[arg(long)]
        max_vram: Option<String>,
        #[arg(long)]
        json: bool,
    },
    /// Measure memory at one or more contexts
    Calibrate {
        model: PathBuf,
        #[arg(long)]
        ram: Option<String>,
        #[arg(long, default_value_t = 256)]
        context: u32,
        #[arg(long, default_value_t = 1)]
        max_contexts: u32,
        #[arg(long, default_value = "quick")]
        mode: String,
        #[command(flatten)]
        context_args: ContextArgs,
        #[arg(long, default_value = "cpu")]
        device: String,
        #[arg(long, default_value_t = 0)]
        gpu_layers: u32,
        #[arg(long, value_name = "PATH")]
        performance_profile: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Classify host/device memory pressure without loading a model
    Pressure {
        #[arg(long)]
        ram: Option<String>,
        #[arg(long)]
        json: bool,
    },
    /// Measure host-to-device and device-to-host tensor transfer primitives
    TransferBench {
        #[arg(long, default_value = "auto")]
        device: String,
        #[arg(long, default_value_t = 67108864)]
        bytes: usize,
        #[arg(long, default_value_t = 3)]
        iterations: u32,
        #[arg(long, value_name = "PATH")]
        performance_profile: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Show supported, restricted and unsupported residency operations
    Capabilities {
        #[arg(long)]
        json: bool,
    },
    /// Show a persisted memory plan
    Explain {
        plan_id: String,
        #[arg(long, value_name = "PATH")]
        performance_profile: PathBuf,
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand)]
enum MoeCommands {
    /// Inspect structural MoE expert layout without loading the model
    Inspect {
        model: PathBuf,
        #[arg(long, value_name = "PATH")]
        performance_profile: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Analyze a saved routing report and produce a hot/cold working set
    Profile {
        model: PathBuf,
        #[arg(long, value_name = "PATH")]
        routing_report: PathBuf,
        #[arg(long, default_value_t = 256)]
        capacity: u32,
        #[arg(long, value_name = "PATH")]
        performance_profile: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand)]
enum ScenarioCommands {
    /// List built-in and user-defined scenarios
    List {
        /// Persistent profile store (required to show user scenarios)
        #[arg(long, value_name = "PATH")]
        performance_profile: Option<PathBuf>,

        /// JSON output
        #[arg(long)]
        json: bool,
    },
    /// Show one scenario definition
    Show {
        /// Scenario id
        id: String,

        /// Persistent profile store
        #[arg(long, value_name = "PATH")]
        performance_profile: Option<PathBuf>,

        /// JSON output
        #[arg(long)]
        json: bool,
    },
    /// Add a user-defined scenario from JSON or flags
    Add {
        /// JSON scenario file
        #[arg(long, value_name = "PATH")]
        file: Option<PathBuf>,

        /// Stable scenario id
        #[arg(long)]
        id: Option<String>,

        /// Scenario name
        #[arg(long)]
        name: Option<String>,

        /// Prompt text
        #[arg(long)]
        prompt: Option<String>,

        /// Optional expected substring
        #[arg(long)]
        expected: Option<String>,

        /// Token budget
        #[arg(long, default_value_t = 32)]
        max_tokens: u32,

        /// Timeout in milliseconds
        #[arg(long, default_value_t = 60000)]
        timeout_ms: u64,

        /// Minimum output characters
        #[arg(long, default_value_t = 0)]
        min_chars: u32,

        /// Maximum output characters
        #[arg(long, default_value_t = 4096)]
        max_chars: u32,

        /// Repeated greedy runs
        #[arg(long, default_value_t = 1)]
        runs: u32,

        /// Replace an existing scenario with the same id/version
        #[arg(long)]
        replace: bool,

        /// Persistent profile store
        #[arg(long, value_name = "PATH")]
        performance_profile: PathBuf,

        /// JSON output
        #[arg(long)]
        json: bool,
    },
    /// Add a user-defined suite from a JSON file
    AddSuite {
        /// JSON suite file
        #[arg(long, value_name = "PATH")]
        file: PathBuf,

        /// Replace an existing suite with the same id/version
        #[arg(long)]
        replace: bool,

        /// Persistent profile store
        #[arg(long, value_name = "PATH")]
        performance_profile: PathBuf,

        /// JSON output
        #[arg(long)]
        json: bool,
    },
    /// Show one suite definition
    ShowSuite {
        /// Suite id
        id: String,

        /// Persistent profile store
        #[arg(long, value_name = "PATH")]
        performance_profile: Option<PathBuf>,

        /// JSON output
        #[arg(long)]
        json: bool,
    },
    /// Remove a user-defined scenario
    Remove {
        /// Scenario id
        id: String,

        /// Persistent profile store
        #[arg(long, value_name = "PATH")]
        performance_profile: PathBuf,

        /// JSON output
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand)]
enum Commands {
    /// Inspect a GGUF model file and report metadata
    Inspect {
        /// Path to the GGUF model file
        model: PathBuf,

        /// Output in JSON format
        #[arg(long)]
        json: bool,

        /// Show detailed tensor list (first N tensors)
        #[arg(long, default_value_t = 20)]
        max_tensors: usize,
    },
    /// Plan execution with a real RAM budget and file-backed access
    Plan {
        /// Path to the GGUF model file
        model: PathBuf,

        /// RAM budget (e.g. 8G, 8GiB, 8192M, 512MiB)
        #[arg(long)]
        ram: String,

        /// Context length used for KV accounting (default: 2048)
        #[arg(long)]
        context: Option<u32>,

        /// K cache type for KV accounting: f32, f16, q8_0, q4_0
        #[arg(long, default_value = "f16")]
        kv_type_k: String,

        /// V cache type for KV accounting: f32, f16, q8_0, q4_0
        #[arg(long, default_value = "f16")]
        kv_type_v: String,

        /// Output in JSON format
        #[arg(long)]
        json: bool,
    },
    /// Recommend an execution configuration from model, hardware, and measured profiles
    Recommend {
        /// Path to the GGUF model file
        model: PathBuf,

        /// Planning RAM budget (default: observed available memory)
        #[arg(long)]
        ram: Option<String>,

        /// Context length for the recommendation
        #[arg(long, default_value_t = 256)]
        context: u32,

        #[command(flatten)]
        context_args: ContextArgs,

        /// Optional compatible draft model
        #[arg(long, value_name = "PATH")]
        draft_model: Option<PathBuf>,

        /// Candidate draft length for the recommendation
        #[arg(long, default_value_t = 8, requires = "draft_model")]
        draft_tokens: u32,

        /// Optional performance profile store to consult
        #[arg(long, value_name = "PATH")]
        performance_profile: Option<PathBuf>,

        /// JSON output
        #[arg(long)]
        json: bool,
    },
    /// Build an explainable adaptive execution plan (never applied automatically)
    #[command(name = "adaptive-plan")]
    AdaptivePlan {
        /// Path to the GGUF model file
        model: PathBuf,

        /// Planning RAM budget (default: observed available memory)
        #[arg(long)]
        ram: Option<String>,

        /// Context length for the plan
        #[arg(long, default_value_t = 256)]
        context: u32,

        #[command(flatten)]
        context_args: ContextArgs,

        /// Optional compatible draft model
        #[arg(long, value_name = "PATH")]
        draft_model: Option<PathBuf>,

        /// Candidate draft length for the plan (0 = automatic)
        #[arg(long, default_value_t = 0, requires = "draft_model")]
        draft_tokens: u32,

        /// Optional performance profile store
        #[arg(long, value_name = "PATH")]
        performance_profile: Option<PathBuf>,

        /// Prompt used by the plan's verification workload
        #[arg(long, default_value = "The capital of France is")]
        prompt: String,

        /// Generated tokens for plan verification
        #[arg(long, default_value_t = 4)]
        max_tokens: u32,

        /// Measured runs for plan verification
        #[arg(long, default_value_t = 1)]
        runs: u32,

        /// Warmup runs for plan verification
        #[arg(long, default_value_t = 0)]
        warmup: u32,

        /// Write the plan JSON to this path
        #[arg(long, value_name = "PATH")]
        output: Option<PathBuf>,

        /// JSON output
        #[arg(long)]
        json: bool,
    },
    /// Run a bounded, explainable calibration sweep and persist measured evidence
    #[command(name = "adaptive-calibrate")]
    AdaptiveCalibrate {
        /// Path to the GGUF model file
        model: PathBuf,

        /// Planning RAM budget (default: observed available memory)
        #[arg(long)]
        ram: Option<String>,

        /// Context length for every candidate
        #[arg(long, default_value_t = 256)]
        context: u32,

        #[command(flatten)]
        context_args: ContextArgs,

        /// Optional compatible draft model
        #[arg(long, value_name = "PATH")]
        draft_model: Option<PathBuf>,

        /// Candidate draft length (0 = automatic; calibration sweeps K)
        #[arg(long, default_value_t = 0, requires = "draft_model")]
        draft_tokens: u32,

        /// Append completed measurements to this performance profile store
        #[arg(long, value_name = "PATH")]
        performance_profile: Option<PathBuf>,

        /// Write the calibration report JSON to this path
        #[arg(long, value_name = "PATH")]
        report: Option<PathBuf>,

        /// Objective preference: throughput, balanced, latency, memory
        #[arg(long, default_value = "balanced")]
        preference: String,

        /// Maximum candidates generated
        #[arg(long, default_value_t = 8)]
        max_candidates: usize,

        /// Maximum experiments executed (bounded)
        #[arg(long, default_value_t = 3)]
        max_experiments: usize,

        /// Generated tokens per measured run
        #[arg(long, default_value_t = 4)]
        max_tokens: u32,

        /// Measured runs per candidate
        #[arg(long, default_value_t = 2)]
        runs: u32,

        /// Warmup runs per candidate
        #[arg(long, default_value_t = 1)]
        warmup: u32,

        /// Prompt used for every candidate
        #[arg(long, default_value = "The capital of France is")]
        prompt: String,

        /// Allow candidates whose advisory budget is classified risky
        #[arg(long)]
        allow_risky: bool,

        /// JSON output
        #[arg(long)]
        json: bool,
    },
    /// Confirm, apply, and verify a saved adaptive plan
    #[command(name = "adaptive-apply")]
    AdaptiveApply {
        /// Plan JSON produced by adaptive-plan
        plan: PathBuf,

        /// Explicit confirmation is mandatory
        #[arg(long)]
        confirm: bool,

        /// Override the plan's performance profile store
        #[arg(long, value_name = "PATH")]
        performance_profile: Option<PathBuf>,

        /// Write the applied/verified report JSON to this path
        #[arg(long, value_name = "PATH")]
        output: Option<PathBuf>,

        /// JSON output
        #[arg(long)]
        json: bool,
    },
    /// Predict performance and resources for one configuration from measured evidence
    Forecast {
        /// Path to the GGUF model file
        model: PathBuf,

        /// Planning RAM budget (default: observed available memory)
        #[arg(long)]
        ram: Option<String>,

        /// Context length for the prediction
        #[arg(long, default_value_t = 256)]
        context: u32,

        /// Generated tokens used for latency prediction
        #[arg(long, default_value_t = 32)]
        max_tokens: u32,

        #[command(flatten)]
        context_args: ContextArgs,

        /// Execution device: cpu, auto, or a discovered device id
        #[arg(long, default_value = "cpu")]
        device: String,

        /// Requested GPU-offloaded layers (0 = CPU)
        #[arg(long, default_value_t = 0)]
        gpu_layers: u32,

        /// Measured performance profile store
        #[arg(long, value_name = "PATH")]
        performance_profile: Option<PathBuf>,

        /// JSON output
        #[arg(long)]
        json: bool,
    },
    /// Compare free-running outputs from two benchmark reports
    #[command(name = "quality-compare")]
    QualityCompare {
        /// Baseline benchmark JSON produced by `benchmark --json`
        baseline: PathBuf,

        /// Candidate benchmark JSON produced by `benchmark --json`
        candidate: PathBuf,

        /// Require exact greedy token identity
        #[arg(long)]
        strict: bool,

        /// Accept a top-level plan only if the similarity gate passed
        #[arg(long)]
        allow_similar: bool,

        /// JSON output
        #[arg(long)]
        json: bool,
    },
    /// Build an objective-aware plan from predictions, constraints, and quality
    #[command(name = "intelligence-plan")]
    IntelligencePlan {
        /// Path to the GGUF model file
        model: PathBuf,

        /// Planning RAM budget (default: observed available memory)
        #[arg(long)]
        ram: Option<String>,

        /// Context length for every candidate
        #[arg(long, default_value_t = 256)]
        context: u32,

        #[command(flatten)]
        context_args: ContextArgs,

        /// Requested execution device for the primary candidate
        #[arg(long, default_value = "cpu")]
        device: String,

        /// Requested GPU-offloaded layers for the primary candidate
        #[arg(long, default_value_t = 0)]
        gpu_layers: u32,

        /// Measured performance profile store
        #[arg(long, value_name = "PATH")]
        performance_profile: Option<PathBuf>,

        /// Objective: throughput, ttft, latency, memory, max-model, balanced, quality
        #[arg(long, default_value = "balanced")]
        objective: String,

        /// Quality requirement: none, exact, similar
        #[arg(long, default_value = "none")]
        quality: String,

        /// JSON map of candidate id to a QualityReport produced by quality-compare
        #[arg(long, value_name = "PATH")]
        quality_report: Option<PathBuf>,

        /// Hard RAM constraint for predicted peak RAM
        #[arg(long)]
        max_ram: Option<String>,

        /// Hard VRAM constraint for predicted peak VRAM
        #[arg(long)]
        max_vram: Option<String>,

        /// Hard TTFT constraint in milliseconds
        #[arg(long)]
        max_ttft_ms: Option<u64>,

        /// Minimum predicted decode throughput
        #[arg(long)]
        min_decode: Option<f64>,

        /// JSON output
        #[arg(long)]
        json: bool,
    },
    /// Propose the most informative bounded calibration experiments
    #[command(name = "calibration-advise")]
    CalibrationAdvise {
        /// Path to the GGUF model file
        model: PathBuf,

        /// Planning RAM budget (default: observed available memory)
        #[arg(long)]
        ram: Option<String>,

        /// Context length for every candidate
        #[arg(long, default_value_t = 256)]
        context: u32,

        #[command(flatten)]
        context_args: ContextArgs,

        /// Requested execution device for the primary candidate
        #[arg(long, default_value = "cpu")]
        device: String,

        /// Requested GPU-offloaded layers for the primary candidate
        #[arg(long, default_value_t = 0)]
        gpu_layers: u32,

        /// Measured performance profile store
        #[arg(long, value_name = "PATH")]
        performance_profile: Option<PathBuf>,

        /// Objective: throughput, ttft, latency, memory, max-model, balanced, quality
        #[arg(long, default_value = "balanced")]
        objective: String,

        /// Maximum experiments
        #[arg(long, default_value_t = 3)]
        max_experiments: u32,

        /// Maximum planning minutes
        #[arg(long, default_value_t = 20)]
        max_minutes: u32,

        /// JSON output
        #[arg(long)]
        json: bool,
    },
    /// Inspect and register a model; quality tests and calibration are opt-in
    Onboard {
        /// Path to the GGUF model file
        model: PathBuf,

        /// Planning RAM budget (default: observed available memory)
        #[arg(long)]
        ram: Option<String>,

        /// Context length for inspection and calibration
        #[arg(long, default_value_t = 256)]
        context: u32,

        #[command(flatten)]
        context_args: ContextArgs,

        /// Execution device for calibration: cpu, auto, or a discovered device id
        #[arg(long, default_value = "cpu")]
        device: String,

        /// Requested GPU-offloaded layers for calibration
        #[arg(long, default_value_t = 0)]
        gpu_layers: u32,

        /// Persistent profile store
        #[arg(long, value_name = "PATH")]
        performance_profile: Option<PathBuf>,

        /// Validation mode: none (default), quality-only, calibration-only, full
        #[arg(long, default_value = "none")]
        mode: String,

        /// Calibration level when calibration is requested: smoke, microbenchmark/quick, extended
        #[arg(long, default_value = "microbenchmark")]
        level: String,

        /// Maximum contexts for extended calibration
        #[arg(long, default_value_t = 1)]
        max_contexts: u32,

        /// Maximum calibration experiments
        #[arg(long, default_value_t = 1)]
        max_experiments: u32,

        /// Maximum calibration minutes
        #[arg(long, default_value_t = 10)]
        max_minutes: u32,

        /// Do not execute calibration; inspect and reuse only
        #[arg(long)]
        no_calibrate: bool,

        /// JSON output
        #[arg(long)]
        json: bool,
    },
    /// Inspect, prune, export or import the persistent calibration registry
    Profiles {
        /// Persistent profile store
        #[arg(long, value_name = "PATH")]
        performance_profile: PathBuf,

        /// Remove stale/surplus records before printing
        #[arg(long)]
        prune: bool,

        /// Maximum record age in days for pruning
        #[arg(long, default_value_t = 180)]
        max_age_days: u64,

        /// Maximum records retained after pruning
        #[arg(long, default_value_t = 20_000)]
        max_records: usize,

        /// Merge another store into this one
        #[arg(long, value_name = "PATH")]
        import: Option<PathBuf>,

        /// Write the resulting store to this path
        #[arg(long, value_name = "PATH")]
        export: Option<PathBuf>,

        /// JSON output
        #[arg(long)]
        json: bool,
    },
    /// Execute a manual, automatic, named-scenario or suite quality test
    Test {
        /// Path to the GGUF model file
        model: PathBuf,

        /// Planning RAM budget (default: observed available memory)
        #[arg(long)]
        ram: Option<String>,

        /// Context length for the test
        #[arg(long, default_value_t = 256)]
        context: u32,

        #[command(flatten)]
        context_args: ContextArgs,

        /// Execution device: cpu, auto, or a discovered device id
        #[arg(long, default_value = "cpu")]
        device: String,

        /// Requested GPU-offloaded layers
        #[arg(long, default_value_t = 0)]
        gpu_layers: u32,

        /// Persistent profile store
        #[arg(long, value_name = "PATH")]
        performance_profile: Option<PathBuf>,

        /// Inline manual prompt
        #[arg(long, conflicts_with_all = ["prompt_file", "scenario", "suite"])]
        prompt: Option<String>,

        /// Prompt file
        #[arg(long, value_name = "PATH", conflicts_with_all = ["prompt", "scenario", "suite"])]
        prompt_file: Option<PathBuf>,

        /// Named scenario id
        #[arg(long, conflicts_with_all = ["prompt", "prompt_file", "suite"])]
        scenario: Option<String>,

        /// Named suite id
        #[arg(long, conflicts_with_all = ["prompt", "prompt_file", "scenario"])]
        suite: Option<String>,

        /// Select a built-in scenario automatically
        #[arg(long)]
        automatic: bool,

        /// Optional expected substring for a manual prompt
        #[arg(long)]
        expected: Option<String>,

        /// Maximum generated tokens for a manual prompt
        #[arg(long, default_value_t = 64)]
        max_tokens: u32,

        /// Maximum scenarios in automatic selection
        #[arg(long, default_value_t = 2)]
        max_scenarios: u32,

        /// JSON output
        #[arg(long)]
        json: bool,
    },
    /// Report existing model, performance and quality evidence without executing
    Evidence {
        /// Path to the GGUF model file
        model: PathBuf,

        /// Planning RAM budget (default: observed available memory)
        #[arg(long)]
        ram: Option<String>,

        /// Context length for the target identity
        #[arg(long, default_value_t = 256)]
        context: u32,

        #[command(flatten)]
        context_args: ContextArgs,

        /// Execution device: cpu, auto, or a discovered device id
        #[arg(long, default_value = "cpu")]
        device: String,

        /// Requested GPU-offloaded layers
        #[arg(long, default_value_t = 0)]
        gpu_layers: u32,

        /// Persistent profile store
        #[arg(long, value_name = "PATH")]
        performance_profile: PathBuf,

        /// JSON output
        #[arg(long)]
        json: bool,
    },
    /// List, inspect, add or remove test scenarios
    Scenarios {
        #[command(subcommand)]
        command: ScenarioCommands,
    },
    /// Advanced KV architecture, allocation, quality and format intelligence
    Kv {
        #[command(subcommand)]
        command: KvCommands,
    },
    /// R7 multi-request scheduling and admission
    Schedule {
        #[command(subcommand)]
        command: ScheduleCommands,
    },
    /// R10.5 prediction, quality-gated experiments and promotion
    OptimizeContinuous {
        #[command(subcommand)]
        command: OptimizeCommands,
    },
    /// R10.8 persistent runtime supervisor and durable journal
    Supervisor {
        #[command(subcommand)]
        command: SupervisorCommands,
    },
    /// R8 residency capability, planning and real transfer diagnostics
    Residency {
        #[command(subcommand)]
        command: ResidencyCommands,
    },
    /// R9 storage, working-set and bounded I/O diagnostics
    Io {
        #[command(subcommand)]
        command: IoCommands,
    },
    /// R10 global execution planning (shadow mode only)
    Orchestrate {
        #[command(subcommand)]
        command: OrchestrateCommands,
    },
    /// Compile and apply adaptive execution configurations
    Execution {
        #[command(subcommand)]
        command: ExecutionCommands,
    },
    /// Unified memory estimation, snapshots, plans and transfer primitives
    Memory {
        #[command(subcommand)]
        command: MemoryCommands,
    },
    /// MoE expert layout and working-set analysis
    Moe {
        #[command(subcommand)]
        command: MoeCommands,
    },
    /// Show explicit architecture, tokenizer, and quantization capabilities
    Support,
    /// Run a controlled lifecycle calibration and compare estimates to observations
    Calibrate {
        /// GGUF model file
        model: PathBuf,

        /// RAM budget used for the calibration record
        #[arg(long)]
        ram: String,

        /// Requested context length
        #[arg(long, default_value_t = 256)]
        context: u32,

        /// CPU threads
        #[arg(long, default_value_t = 4)]
        threads: usize,

        /// Prompt used for prompt-processing measurement
        #[arg(long, default_value = "The capital of France is")]
        prompt: String,

        /// Number of measured decode steps
        #[arg(long, default_value_t = 4)]
        max_tokens: u32,

        /// Disable native CPU weight repacking
        #[arg(long)]
        no_repack: bool,

        /// Skip whole-file mmap prefaulting
        #[arg(long)]
        no_prefetch: bool,

        /// Print JSON instead of a text summary
        #[arg(long)]
        json: bool,

        /// Redact export-only fields (calibration contains no local paths)
        #[arg(long)]
        export: bool,

        /// Write the calibration JSON to this path
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Assess model storage destinations or explicitly copy and verify a model
    Storage {
        /// Source GGUF model
        model: PathBuf,

        /// Candidate destination directory (repeatable)
        #[arg(long = "dest")]
        destinations: Vec<PathBuf>,

        /// Perform an explicit verified copy
        #[arg(long)]
        copy: bool,

        /// Destination path used with --copy
        #[arg(long, requires = "copy")]
        destination: Option<PathBuf>,

        /// Confirm the copy operation
        #[arg(long, requires = "copy")]
        yes: bool,

        /// Allow replacing an existing destination file
        #[arg(long, requires = "copy")]
        overwrite: bool,

        /// JSON output
        #[arg(long)]
        json: bool,
    },
    /// Show a tier-aware residency plan (planning only; no allocation or I/O writes)
    ResidencyPlan {
        /// GGUF model file
        model: PathBuf,

        /// RAM budget used for admission
        #[arg(long)]
        ram: Option<String>,

        /// Context length used for the KV estimate
        #[arg(long, default_value_t = 128)]
        context: u32,

        /// CPU threads in the hypothetical plan
        #[arg(long, default_value_t = 6)]
        threads: u32,

        /// Requested offloaded layers in the hypothetical plan
        #[arg(long, default_value_t = 0)]
        gpu_layers: u32,

        /// Optional draft model whose file size participates in the budget
        #[arg(long)]
        draft_model: Option<PathBuf>,

        /// JSON output
        #[arg(long)]
        json: bool,
    },
    /// Compare runtime profiles using bounded measured generation
    Optimize {
        /// GGUF model file
        model: PathBuf,

        /// RAM budget used for machine observation
        #[arg(long)]
        ram: Option<String>,

        /// Prompt used for every measured run
        #[arg(long, default_value = "The capital of France is")]
        prompt: String,

        /// Generated tokens per measured run
        #[arg(long, default_value_t = 4)]
        max_tokens: u32,

        /// Measured runs per profile (1-3)
        #[arg(long, default_value_t = 2)]
        runs: u32,

        /// Warmup runs per profile (0-2)
        #[arg(long, default_value_t = 1)]
        warmup: u32,

        /// Context length
        #[arg(long, default_value_t = 256)]
        context: u32,

        /// Optional fixed CPU threads (0 = profile-selected)
        #[arg(long, default_value_t = 0)]
        threads: u32,

        /// Force repacking disabled for all candidates
        #[arg(long)]
        no_repack: bool,

        /// Force mmap-no-prefetch for all candidates
        #[arg(long)]
        no_prefetch: bool,

        /// JSON output
        #[arg(long)]
        json: bool,
    },
    /// Serve the local inference service over JSON-lines stdin/stdout
    Serve {
        /// GGUF model file
        model: PathBuf,

        /// Runtime profile: maximum-performance, balanced, background, custom
        #[arg(long, default_value = "balanced")]
        profile: String,

        /// RAM budget used for machine observation
        #[arg(long)]
        ram: Option<String>,

        /// Context length
        #[arg(long, default_value_t = 256)]
        context: u32,

        #[command(flatten)]
        context_args: ContextArgs,

        /// Execution device: cpu, auto, or a discovered device id
        #[arg(long, default_value = "cpu")]
        device: String,

        /// Requested GPU-offloaded layers (0 = CPU)
        #[arg(long, default_value_t = 0)]
        gpu_layers: u32,

        /// Explicit graph-integrated staged layer (repeatable)
        #[arg(long = "staged-layer", value_name = "N")]
        staged_layers: Vec<u32>,

        /// Hard staged-VRAM budget (e.g. 1G); required for --staged-auto
        #[arg(long)]
        staged_budget: Option<String>,

        /// Automatically select layers within the staged budget
        #[arg(long)]
        staged_auto: bool,

        /// Safety margin subtracted from observed free VRAM (default 256M)
        #[arg(long)]
        staged_margin: Option<String>,

        /// Disable CPU weight repacking
        #[arg(long)]
        no_repack: bool,

        /// Skip whole-file mmap prefaulting
        #[arg(long)]
        no_prefetch: bool,
    },
    /// Run bounded repeated generation and report measured tokens per second
    Benchmark {
        /// GGUF model file
        model: PathBuf,

        /// Runtime profile: maximum-performance, balanced, background, custom
        #[arg(long, default_value = "balanced")]
        profile: String,

        /// RAM budget used for machine observation and plan context
        #[arg(long)]
        ram: Option<String>,

        /// Prompt used for every run
        #[arg(long, default_value = "The capital of France is")]
        prompt: String,

        /// Generated tokens per measured run
        #[arg(long, default_value_t = 4)]
        max_tokens: u32,

        /// Measured runs
        #[arg(long, default_value_t = 3)]
        runs: u32,

        /// Warmup runs
        #[arg(long, default_value_t = 1)]
        warmup: u32,

        /// Context length
        #[arg(long, default_value_t = 256)]
        context: u32,

        #[command(flatten)]
        context_args: ContextArgs,

        /// Execution device: cpu, auto, or a discovered device id
        #[arg(long, default_value = "cpu")]
        device: String,

        /// Requested GPU-offloaded layers (0 = CPU)
        #[arg(long, default_value_t = 0)]
        gpu_layers: u32,

        /// Explicit graph-integrated staged layer (repeatable)
        #[arg(long = "staged-layer", value_name = "N")]
        staged_layers: Vec<u32>,

        /// Hard staged-VRAM budget (e.g. 1G); required for --staged-auto
        #[arg(long)]
        staged_budget: Option<String>,

        /// Automatically select layers within the staged budget
        #[arg(long)]
        staged_auto: bool,

        /// Dense residency policy: off or auto (enable bounded staging when the model exceeds RAM)
        #[arg(long, default_value = "off")]
        residency: String,

        /// Draft model for greedy speculative decoding
        #[arg(long, value_name = "PATH")]
        draft_model: Option<PathBuf>,

        /// Maximum draft tokens per speculative round
        #[arg(long, default_value_t = 4, requires = "draft_model")]
        draft_tokens: u32,

        /// Draft-model CPU threads (default: target threads)
        #[arg(long, requires = "draft_model")]
        draft_threads: Option<u32>,

        /// Adapt the draft length between rounds from measured acceptance
        #[arg(long, requires = "draft_model")]
        adaptive_k: bool,

        /// Lower bound for adaptive draft length
        #[arg(long, default_value_t = 1, requires = "draft_model")]
        min_draft_tokens: u32,

        /// Reuse the resident KV prefix for prompts sharing a prefix
        #[arg(long)]
        prefix_reuse: bool,

        /// Explicit ordered GPU device IDs for multi-device layer split
        /// (comma-separated; the first ID is the primary device)
        #[arg(long, value_name = "ID,ID")]
        multi_gpu: Option<String>,

        /// Per-device tensor split ratios for --multi-gpu (comma-separated)
        #[arg(long, value_name = "F,F", requires = "multi_gpu")]
        tensor_split: Option<String>,

        /// Multi-device split mode: layer, row, or tensor
        #[arg(long, default_value = "layer", requires = "multi_gpu")]
        split_mode: String,

        /// Append this benchmark's measured identity and result to a performance profile store
        #[arg(long, value_name = "PATH")]
        performance_profile: Option<PathBuf>,

        /// Safety margin subtracted from observed free VRAM (default 256M)
        #[arg(long)]
        staged_margin: Option<String>,

        /// Automatic residency ordering: ascending, smallest-first, largest-first, resident-first
        #[arg(long = "selection-policy")]
        selection_policy: Option<String>,

        /// Host staging path: copy (legacy) or direct (file to pinned)
        #[arg(long)]
        host_staging: Option<String>,

        /// Direct-read batching: tensor or coalesced
        #[arg(long)]
        read_batching: Option<String>,

        /// Bounded reusable pinned host memory
        #[arg(long)]
        pinned_pool: Option<String>,

        /// Bounded storage read concurrency (default 1)
        #[arg(long, default_value_t = 1)]
        storage_concurrency: usize,

        /// Maximum outstanding read bytes (0 = bounded only by concurrency)
        #[arg(long)]
        storage_max_bytes: Option<String>,

        /// Disable CPU weight repacking
        #[arg(long)]
        no_repack: bool,

        /// Skip whole-file mmap prefaulting
        #[arg(long)]
        no_prefetch: bool,

        /// JSON output
        #[arg(long)]
        json: bool,
    },
    /// Run a bounded hardware transfer calibration for a model
    #[command(name = "calibrate-hw")]
    HwCalibrate {
        /// GGUF model file
        model: PathBuf,

        /// CUDA device index
        #[arg(long, default_value_t = 0)]
        device: u32,

        /// Output calibration JSON (defaults next to the model)
        #[arg(long)]
        out: Option<PathBuf>,

        /// Replace an existing calibration file
        #[arg(long)]
        force: bool,

        /// Print the calibration record as JSON
        #[arg(long)]
        json: bool,
    },
    /// Validate same-context staged layer eviction and replacement
    StagingCycle {
        /// GGUF model file
        model: PathBuf,

        /// Runtime profile: maximum-performance, balanced, background, custom
        #[arg(long, default_value = "balanced")]
        profile: String,

        /// RAM budget used for machine observation
        #[arg(long)]
        ram: Option<String>,

        /// Context length
        #[arg(long, default_value_t = 128)]
        context: u32,

        /// CPU threads (0 = profile-selected)
        #[arg(long, default_value_t = 0)]
        threads: u32,

        /// Execution device for the staged context (CPU plan plus CUDA staging backend)
        #[arg(long, default_value = "cpu")]
        device: String,

        /// Requested static GPU-offloaded layers combined with dynamic staging (0 = CPU)
        #[arg(long, default_value_t = 0)]
        gpu_layers: u32,

        /// Initial explicit staged layer set (repeatable)
        #[arg(long = "staged-layer", value_name = "N")]
        staged_layers: Vec<u32>,

        /// Replacement staged layer set (repeatable)
        #[arg(long = "replace-layer", value_name = "N")]
        replace_layers: Vec<u32>,

        /// Hard staged-VRAM budget shared by the initial and replacement sets
        #[arg(long)]
        staged_budget: Option<String>,

        /// Automatically select the initial set within the staged budget
        #[arg(long)]
        staged_auto: bool,

        /// Safety margin subtracted from observed free VRAM (default 256M)
        #[arg(long)]
        staged_margin: Option<String>,

        /// Bound retained evicted CUDA buffers for reuse
        #[arg(long)]
        staged_pool: Option<String>,

        /// Prepare the next selection asynchronously while the current one runs
        #[arg(long)]
        pipeline: bool,

        /// Use the same batch staging path but commit before generation (no overlap)
        #[arg(long)]
        pipeline_sync: bool,

        /// Select transfer strategy from calibration and measured outcomes
        #[arg(long)]
        adaptive: bool,

        /// Calibration record for adaptive scheduling
        #[arg(long)]
        calibration: Option<PathBuf>,

        /// Explicit strategy override: sync or async
        #[arg(long)]
        strategy: Option<String>,

        /// Automatic residency ordering: ascending, smallest-first, largest-first, resident-first
        #[arg(long = "selection-policy")]
        selection_policy: Option<String>,

        /// Host staging path: copy (legacy) or direct (file to pinned)
        #[arg(long)]
        host_staging: Option<String>,

        /// Direct-read batching: tensor or coalesced
        #[arg(long)]
        read_batching: Option<String>,

        /// Bounded reusable pinned host memory
        #[arg(long)]
        pinned_pool: Option<String>,

        /// Bounded storage read concurrency (default 1)
        #[arg(long, default_value_t = 1)]
        storage_concurrency: usize,

        /// Maximum outstanding read bytes (0 = bounded only by concurrency)
        #[arg(long)]
        storage_max_bytes: Option<String>,

        /// Retain recently removed layers in VRAM for fast re-activation
        #[arg(long)]
        standby_limit: Option<String>,

        /// Overlap file-to-pinned reads with the active generation
        #[arg(long)]
        host_read_async: bool,

        /// Preserve shared active layers and stage only the residency delta
        #[arg(long)]
        partial_residency: bool,

        /// Use transition history to choose the next prefetch target
        #[arg(long)]
        predictive: bool,

        /// Replacement cycles (alternates replacement and initial sets)
        #[arg(long, default_value_t = 1)]
        cycles: u32,

        /// Prompt for every generation
        #[arg(long, default_value = "The capital of France is")]
        prompt: String,

        /// Generated tokens per generation
        #[arg(long, default_value_t = 8)]
        max_tokens: u32,

        /// Disable CPU weight repacking
        #[arg(long)]
        no_repack: bool,

        /// Skip whole-file mmap prefaulting
        #[arg(long)]
        no_prefetch: bool,

        /// JSON output
        #[arg(long)]
        json: bool,
    },
    /// Run the single-layer transfer/ownership prototype (not inference staging)
    StagingProbe {
        /// GGUF model file
        model: PathBuf,

        /// Transformer layer index (blk.N)
        #[arg(long, default_value_t = 0)]
        layer: u32,

        /// JSON output
        #[arg(long)]
        json: bool,
    },
    /// Inspect CPU, RAM, storage, devices, model requirements, and candidate plans
    Machine {
        /// Optional GGUF model to derive requirements and candidate plans
        #[arg(long)]
        model: Option<PathBuf>,

        /// Output JSON
        #[arg(long)]
        json: bool,

        /// Redact local paths from the JSON export
        #[arg(long)]
        export: bool,

        /// Storage path to inspect (repeatable); defaults to the model directory or cwd
        #[arg(long = "storage")]
        storage_paths: Vec<PathBuf>,

        /// RAM budget for candidate plans (e.g. 8G)
        #[arg(long)]
        ram: Option<String>,

        /// Optional calibration JSON used as plan evidence when compatible
        #[arg(long)]
        calibration: Option<PathBuf>,

        /// Candidate context size
        #[arg(long, default_value_t = 2048)]
        context: u32,

        /// Candidate batch size
        #[arg(long, default_value_t = 1)]
        batch: u32,

        /// Candidate CPU thread count (0 = process-visible count)
        #[arg(long, default_value_t = 0)]
        threads: u32,

        /// Candidate model load mode: mmap or mmap-no-prefetch
        #[arg(long)]
        no_prefetch: bool,

        /// Candidate repacking state (disabled when set)
        #[arg(long)]
        no_repack: bool,

        /// Candidate effective micro-batch size (0 = context size)
        #[arg(long, default_value_t = 0)]
        ubatch: u32,

        /// Candidate maximum sequence count
        #[arg(long, default_value_t = 1)]
        sequences: u32,

        /// Run a bounded storage read benchmark on the inspected path
        #[arg(long)]
        benchmark_storage: bool,

        /// Storage benchmark file size (e.g. 8M)
        #[arg(long, default_value = "8M")]
        benchmark_size: String,

        /// Storage benchmark block size (e.g. 64K)
        #[arg(long, default_value = "64K")]
        benchmark_block: String,

        /// Storage benchmark repetitions (1-10)
        #[arg(long, default_value_t = 3)]
        benchmark_runs: u32,
    },
    /// Inspect/validate a persisted execution profile
    Profile {
        /// Profile JSON path
        path: PathBuf,

        /// Model path used to validate model identity
        #[arg(long, value_name = "MODEL")]
        model: Option<PathBuf>,

        /// Inventory generation expected by the profile
        #[arg(long, default_value_t = 1)]
        inventory_generation: u64,

        /// Output in JSON format
        #[arg(long)]
        json: bool,
    },
    /// Run a deterministic prediction/residency simulation
    Simulate {
        /// Simulated memory budget
        #[arg(long, default_value = "12K")]
        budget: String,

        /// Simulated staging window
        #[arg(long, default_value = "8K")]
        window: String,

        /// Scenario: useful, already-resident, no-residency-effect, incorrect-prediction, all, ...
        #[arg(long, default_value = "useful")]
        scenario: String,

        /// Use the deliberately mismatched prediction scenario
        #[arg(long)]
        wrong_history: bool,

        /// Output in JSON format
        #[arg(long)]
        json: bool,
    },
    /// Run real inference; select legacy or explicit ForgeCore execution
    Run {
        /// Path to the GGUF model file
        model: PathBuf,

        /// RAM budget (e.g. 8G, 8GiB, 8192M, 512MiB)
        #[arg(long)]
        ram: String,

        /// Print existing performance/quality evidence before running (never executes tests)
        #[arg(long)]
        evidence: bool,

        /// Persistent profile store used only by --evidence
        #[arg(long, value_name = "PATH", requires = "evidence")]
        performance_profile: Option<PathBuf>,

        /// Prompt text
        #[arg(long)]
        prompt: String,

        /// Apply the model's tokenizer.chat_template to a single user message
        #[arg(long)]
        chat: bool,

        /// Optional system message used with --chat
        #[arg(long, requires = "chat")]
        system: Option<String>,

        /// Explicit inference backend; legacy remains the default comparison path
        #[arg(long, value_enum, default_value_t = InferenceBackend::Legacy)]
        backend: InferenceBackend,

        /// Static ForgeCore device: cpu, id:<device-id>, or backend:<backend-id>:<ForgeCore-registry-index>
        #[arg(long, default_value = "cpu")]
        device: String,

        /// Requested static GPU-offloaded layers (0 = CPU)
        #[arg(long, default_value_t = 0)]
        gpu_layers: u32,

        /// Context length override in tokens (ForgeCore only; default: min(training context, 4096))
        #[arg(long)]
        ctx: Option<u32>,

        #[command(flatten)]
        context_args: ContextArgs,

        /// Observe per-token MoE expert routing (read-only; CPU execution only)
        #[arg(long)]
        routing_observe: bool,

        /// Write the routing aggregate and observations as JSON to PATH
        #[arg(long, value_name = "PATH", requires = "routing_observe")]
        routing_report: Option<PathBuf>,

        /// Maximum retained routing observations
        #[arg(long, default_value_t = 65536, requires = "routing_observe")]
        routing_max_observations: usize,

        /// Draft model for greedy speculative decoding (compatible tokenizer)
        #[arg(long, value_name = "PATH")]
        draft_model: Option<PathBuf>,

        /// Maximum draft tokens per speculative round
        #[arg(long, default_value_t = 4, requires = "draft_model")]
        draft_tokens: u32,

        /// Draft-model CPU threads (default: target threads)
        #[arg(long, requires = "draft_model")]
        draft_threads: Option<u32>,

        /// Write speculative statistics JSON to PATH
        #[arg(long, value_name = "PATH", requires = "draft_model")]
        speculative_report: Option<PathBuf>,

        /// Disable llama.cpp CPU weight repacking; keeps quantized weights in the file-backed mapping
        #[arg(long)]
        no_repack: bool,

        /// Skip whole-file prefaulting of the model mapping (forgeCORE patched native mode)
        #[arg(long)]
        no_prefetch: bool,

        /// Release resident model-mapping pages after load (forgeCORE patched native mode)
        #[arg(long)]
        release_mapping_pages: bool,

        /// Print tensor-to-mapping ranges for layer N (blk.N.* tensor naming)
        #[arg(long, value_name = "N", conflicts_with_all = ["release_layer", "release_mapping_pages"])]
        inspect_layer: Option<u32>,

        /// Release eligible mapping pages for layer N (blk.N.* tensor naming)
        #[arg(long, value_name = "N", conflicts_with_all = ["inspect_layer", "release_mapping_pages"])]
        release_layer: Option<u32>,

        /// Residency policy: off, observe, conservative, memory-bound, reuse-aware, or active (compatibility)
        #[arg(long, value_enum, default_value_t = ResidencyPolicyArg::Off)]
        residency_policy: ResidencyPolicyArg,

        /// Soft residency target (default: --ram). Not a hard limit.
        #[arg(long, value_name = "SIZE")]
        residency_target: Option<String>,

        /// Safety reserve subtracted from the soft target
        #[arg(long, value_name = "SIZE")]
        residency_reserve: Option<String>,

        /// Print the structured residency inventory/plan/application report
        #[arg(long)]
        residency_report: bool,

        /// Write a versioned JSON residency report to PATH
        #[arg(long, value_name = "PATH")]
        residency_report_json: Option<PathBuf>,

        /// Load a validated execution profile from PATH (reuse-aware/staging input)
        #[arg(long, value_name = "PATH")]
        residency_profile_load: Option<PathBuf>,

        /// Save the current complete trace profile atomically to PATH
        #[arg(long, value_name = "PATH", requires = "graph_trace")]
        residency_profile_save: Option<PathBuf>,

        /// Observe bounded per-resource page residency with Linux mincore;
        /// predicted prefetch resources are sampled first
        #[arg(long)]
        residency_observe: bool,

        /// Maximum unique pages inspected per residency snapshot
        #[arg(
            long,
            value_name = "N",
            default_value_t = 4096,
            requires = "residency_observe"
        )]
        residency_observe_pages: usize,

        /// Best-effort bounded page prefetch budget (MADV_WILLNEED hint)
        #[arg(long, value_name = "SIZE", conflicts_with = "prediction")]
        residency_prefetch: Option<String>,

        /// Enable deterministic predictive staging from a loaded profile
        #[arg(long)]
        prediction: bool,

        /// Minimum prediction confidence (percent, 0-100)
        #[arg(long, value_name = "PERCENT", requires = "prediction")]
        prediction_min_confidence: Option<u8>,

        /// Bound on predicted page bytes considered for staging
        #[arg(long, value_name = "SIZE", requires = "prediction")]
        prediction_window: Option<String>,

        /// Portion of the staging window reserved for low-priority speculative hints
        #[arg(long, value_name = "SIZE", requires = "prediction")]
        prediction_speculative: Option<String>,

        /// Maximum configured in-flight staging operations (synchronous implementation executes one native call)
        #[arg(long, value_name = "N", default_value_t = 1, requires = "prediction")]
        prediction_max_inflight: u16,

        /// Load a validated prediction feedback history from PATH
        #[arg(long, value_name = "PATH", requires = "prediction")]
        prediction_history_load: Option<PathBuf>,

        /// Save prediction feedback history atomically to PATH (requires graph trace)
        #[arg(long, value_name = "PATH", requires_all = ["prediction", "graph_trace"])]
        prediction_history_save: Option<PathBuf>,

        /// Enable bounded scheduler graph tracing (adds per-node synchronization overhead)
        #[arg(long)]
        graph_trace: bool,

        /// Maximum retained graph trace events
        #[arg(long, default_value_t = 4096, requires = "graph_trace")]
        graph_trace_events: usize,

        /// Print individual graph trace events
        #[arg(long, requires = "graph_trace")]
        graph_trace_detail: bool,

        /// Observe CPU graph-node dispatch starts (diagnostic; not memory access)
        #[arg(long)]
        node_dispatch_observe: bool,

        /// Maximum retained CPU node-dispatch events
        #[arg(long, default_value_t = 4096, requires = "node_dispatch_observe")]
        node_dispatch_events: usize,

        /// Maximum file-backed pages sampled per merged dispatch range
        #[arg(long, default_value_t = 0, requires = "node_dispatch_observe")]
        node_dispatch_sample_pages: u64,

        /// Maximum fresh unique pages sampled per execution
        #[arg(long, default_value_t = 4096, requires = "node_dispatch_observe")]
        node_dispatch_sample_budget: u64,

        /// Sampling strategy: systematic, targeted, or adaptive
        #[arg(long, default_value = "targeted", requires = "node_dispatch_observe")]
        node_dispatch_sample_strategy: String,

        /// Cache capacity for adaptive complete-range observations
        #[arg(long, default_value_t = 1024, requires = "node_dispatch_observe")]
        node_dispatch_cache_capacity: usize,

        /// Freshness window for adaptive cache entries, in event sequences
        #[arg(long, default_value_t = 1024, requires = "node_dispatch_observe")]
        node_dispatch_cache_ttl: u64,

        /// Force systematic sampling without adaptive cache reuse
        #[arg(long, requires = "node_dispatch_observe")]
        node_dispatch_force_fresh: bool,

        /// Print individual CPU node-dispatch events
        #[arg(long, requires = "node_dispatch_observe")]
        node_dispatch_detail: bool,

        /// Enforce --ram as a hard cgroup v2 memory.max limit for the run
        #[arg(long)]
        enforce_ram: bool,

        /// Wall-clock timeout for an enforced run, in seconds
        #[arg(long, default_value_t = 900, requires = "enforce_ram")]
        enforce_timeout: u64,

        /// Maximum tokens to generate
        #[arg(long, default_value_t = 32)]
        max_tokens: usize,

        /// Temperature (0 = greedy)
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,

        /// Top-k sampling (optional)
        #[arg(long)]
        top_k: Option<usize>,

        /// Top-p sampling (optional)
        #[arg(long)]
        top_p: Option<f32>,

        /// Verbose diagnostics including residency stats
        #[arg(long)]
        verbose: bool,

        /// Measure generation I/O, layer, compute, allocation, and token timings
        #[arg(long)]
        profile: bool,

        /// Report RAMforge-managed, process RSS, and system memory separately
        #[arg(long)]
        memory_report: bool,

        /// Write R9 controlled-streaming evidence JSON for this legacy run
        #[arg(long, value_name = "PATH")]
        streaming_evidence: Option<PathBuf>,

        /// Earlier evidence JSON used to check generated-text equality
        #[arg(long, value_name = "PATH", requires = "streaming_evidence")]
        streaming_baseline: Option<PathBuf>,
    },
}

fn main() {
    let cli = Cli::parse();

    match cli.command {
        Commands::Inspect {
            model,
            json,
            max_tensors,
        } => {
            if let Err(e) = run_inspect(model, json, max_tensors) {
                eprintln!("Error: {}", e);
                std::process::exit(1);
            }
        }
        Commands::Plan {
            model,
            ram,
            context,
            kv_type_k,
            kv_type_v,
            json,
        } => {
            if let Err(e) = run_plan(model, ram, context, kv_type_k, kv_type_v, json) {
                eprintln!("Error: {}", e);
                std::process::exit(1);
            }
        }
        Commands::Recommend {
            model,
            ram,
            context,
            context_args,
            draft_model,
            draft_tokens,
            performance_profile,
            json,
        } => {
            if let Err(error) = run_recommend(
                model,
                ram,
                context,
                context_args,
                draft_model,
                draft_tokens,
                performance_profile,
                json,
            ) {
                eprintln!("Error: {error}");
                std::process::exit(1);
            }
        }
        Commands::AdaptivePlan {
            model,
            ram,
            context,
            context_args,
            draft_model,
            draft_tokens,
            performance_profile,
            prompt,
            max_tokens,
            runs,
            warmup,
            output,
            json,
        } => {
            if let Err(error) = run_adaptive_plan(
                model,
                ram,
                context,
                context_args,
                draft_model,
                draft_tokens,
                performance_profile,
                prompt,
                max_tokens,
                runs,
                warmup,
                output,
                json,
            ) {
                eprintln!("Error: {error}");
                std::process::exit(1);
            }
        }
        Commands::AdaptiveCalibrate {
            model,
            ram,
            context,
            context_args,
            draft_model,
            draft_tokens,
            performance_profile,
            report,
            preference,
            max_candidates,
            max_experiments,
            max_tokens,
            runs,
            warmup,
            prompt,
            allow_risky,
            json,
        } => {
            if let Err(error) = run_adaptive_calibrate(
                model,
                ram,
                context,
                context_args,
                draft_model,
                draft_tokens,
                performance_profile,
                report,
                preference,
                max_candidates,
                max_experiments,
                max_tokens,
                runs,
                warmup,
                prompt,
                allow_risky,
                json,
            ) {
                eprintln!("Error: {error}");
                std::process::exit(1);
            }
        }
        Commands::AdaptiveApply {
            plan,
            confirm,
            performance_profile,
            output,
            json,
        } => {
            if let Err(error) =
                run_adaptive_apply(plan, confirm, performance_profile, output, json)
            {
                eprintln!("Error: {error}");
                std::process::exit(1);
            }
        }
        Commands::Forecast {
            model,
            ram,
            context,
            max_tokens,
            context_args,
            device,
            gpu_layers,
            performance_profile,
            json,
        } => {
            if let Err(error) = run_forecast(
                model,
                ram,
                context,
                max_tokens,
                context_args,
                device,
                gpu_layers,
                performance_profile,
                json,
            ) {
                eprintln!("Error: {error}");
                std::process::exit(1);
            }
        }
        Commands::QualityCompare {
            baseline,
            candidate,
            strict,
            allow_similar,
            json,
        } => {
            if let Err(error) = run_quality_compare(baseline, candidate, strict, allow_similar, json)
            {
                eprintln!("Error: {error}");
                std::process::exit(1);
            }
        }
        Commands::IntelligencePlan {
            model,
            ram,
            context,
            context_args,
            device,
            gpu_layers,
            performance_profile,
            objective,
            quality,
            quality_report,
            max_ram,
            max_vram,
            max_ttft_ms,
            min_decode,
            json,
        } => {
            if let Err(error) = run_intelligence_plan(
                model,
                ram,
                context,
                context_args,
                device,
                gpu_layers,
                performance_profile,
                objective,
                quality,
                quality_report,
                max_ram,
                max_vram,
                max_ttft_ms,
                min_decode,
                json,
            ) {
                eprintln!("Error: {error}");
                std::process::exit(1);
            }
        }
        Commands::CalibrationAdvise {
            model,
            ram,
            context,
            context_args,
            device,
            gpu_layers,
            performance_profile,
            objective,
            max_experiments,
            max_minutes,
            json,
        } => {
            if let Err(error) = run_calibration_advise(
                model,
                ram,
                context,
                context_args,
                device,
                gpu_layers,
                performance_profile,
                objective,
                max_experiments,
                max_minutes,
                json,
            ) {
                eprintln!("Error: {error}");
                std::process::exit(1);
            }
        }
        Commands::Onboard {
            model,
            ram,
            context,
            context_args,
            device,
            gpu_layers,
            performance_profile,
            mode,
            level,
            max_contexts,
            max_experiments,
            max_minutes,
            no_calibrate,
            json,
        } => {
            if let Err(error) = run_onboard(
                model,
                ram,
                context,
                context_args,
                device,
                gpu_layers,
                performance_profile,
                mode,
                level,
                max_contexts,
                max_experiments,
                max_minutes,
                no_calibrate,
                json,
            ) {
                eprintln!("Error: {error}");
                std::process::exit(1);
            }
        }
        Commands::Profiles {
            performance_profile,
            prune,
            max_age_days,
            max_records,
            import,
            export,
            json,
        } => {
            if let Err(error) = run_profiles(
                performance_profile,
                prune,
                max_age_days,
                max_records,
                import,
                export,
                json,
            ) {
                eprintln!("Error: {error}");
                std::process::exit(1);
            }
        }
        Commands::Test {
            model,
            ram,
            context,
            context_args,
            device,
            gpu_layers,
            performance_profile,
            prompt,
            prompt_file,
            scenario,
            suite,
            automatic,
            expected,
            max_tokens,
            max_scenarios,
            json,
        } => {
            if let Err(error) = run_test(
                model,
                ram,
                context,
                context_args,
                device,
                gpu_layers,
                performance_profile,
                prompt,
                prompt_file,
                scenario,
                suite,
                automatic,
                expected,
                max_tokens,
                max_scenarios,
                json,
            ) {
                eprintln!("Error: {error}");
                std::process::exit(1);
            }
        }
        Commands::Evidence {
            model,
            ram,
            context,
            context_args,
            device,
            gpu_layers,
            performance_profile,
            json,
        } => {
            if let Err(error) = run_evidence(
                model,
                ram,
                context,
                context_args,
                device,
                gpu_layers,
                performance_profile,
                json,
            ) {
                eprintln!("Error: {error}");
                std::process::exit(1);
            }
        }
        Commands::Scenarios { command } => {
            if let Err(error) = run_scenarios(command) {
                eprintln!("Error: {error}");
                std::process::exit(1);
            }
        }
        Commands::Kv { command } => {
            if let Err(error) = run_kv(command) {
                eprintln!("Error: {error}");
                std::process::exit(1);
            }
        }
        Commands::Schedule { command } => {
            if let Err(error) = run_schedule(command) {
                eprintln!("Error: {error}");
                std::process::exit(1);
            }
        }
        Commands::OptimizeContinuous { command } => {
            if let Err(error) = run_optimize(command) {
                eprintln!("Error: {error}");
                std::process::exit(1);
            }
        }
        Commands::Supervisor { command } => {
            if let Err(error) = run_supervisor(command) {
                eprintln!("Error: {error}");
                std::process::exit(1);
            }
        }
        Commands::Residency { command } => {
            if let Err(error) = run_residency(command) {
                eprintln!("Error: {error}");
                std::process::exit(1);
            }
        }
        Commands::Io { command } => {
            if let Err(error) = run_io(command) {
                eprintln!("Error: {error}");
                std::process::exit(1);
            }
        }
        Commands::Orchestrate { command } => {
            if let Err(error) = run_orchestrate(command) {
                eprintln!("Error: {error}");
                std::process::exit(1);
            }
        }
        Commands::Execution { command } => {
            if let Err(error) = run_execution(command) {
                eprintln!("Error: {error}");
                std::process::exit(1);
            }
        }
        Commands::Memory { command } => {
            if let Err(error) = run_memory(command) {
                eprintln!("Error: {error}");
                std::process::exit(1);
            }
        }
        Commands::Moe { command } => {
            if let Err(error) = run_moe(command) {
                eprintln!("Error: {error}");
                std::process::exit(1);
            }
        }
        Commands::Support => output_support(),
        Commands::Calibrate {
            model,
            ram,
            context,
            threads,
            prompt,
            max_tokens,
            no_repack,
            no_prefetch,
            json,
            export,
            output,
        } => {
            if let Err(error) = run_calibration(
                model,
                ram,
                context,
                threads,
                prompt,
                max_tokens,
                no_repack,
                no_prefetch,
                json,
                export,
                output,
            ) {
                eprintln!("Error: {error}");
                std::process::exit(1);
            }
        }
        Commands::Storage {
            model,
            destinations,
            copy,
            destination,
            yes,
            overwrite,
            json,
        } => {
            if let Err(error) =
                run_storage(model, destinations, copy, destination, yes, overwrite, json)
            {
                eprintln!("Error: {error}");
                std::process::exit(1);
            }
        }
        Commands::ResidencyPlan {
            model,
            ram,
            context,
            threads,
            gpu_layers,
            draft_model,
            json,
        } => {
            if let Err(error) = run_residency_plan(
                model,
                ram,
                context,
                threads,
                gpu_layers,
                draft_model,
                json,
            ) {
                eprintln!("Error: {error}");
                std::process::exit(1);
            }
        }
        Commands::Optimize {
            model,
            ram,
            prompt,
            max_tokens,
            runs,
            warmup,
            context,
            threads,
            no_repack,
            no_prefetch,
            json,
        } => {
            if let Err(error) = run_optimization(
                model,
                ram,
                prompt,
                max_tokens,
                runs,
                warmup,
                context,
                threads,
                no_repack,
                no_prefetch,
                json,
            ) {
                eprintln!("Error: {error}");
                std::process::exit(1);
            }
        }
        Commands::Serve {
            model,
            profile,
            ram,
            context,
            context_args,
            device,
            gpu_layers,
            staged_layers,
            staged_budget,
            staged_auto,
            staged_margin,
            no_repack,
            no_prefetch,
        } => {
            if let Err(error) = run_service_stdio(
                model,
                profile,
                ram,
                context,
                context_args,
                device,
                gpu_layers,
                staged_layers,
                staged_budget,
                staged_auto,
                staged_margin,
                no_repack,
                no_prefetch,
            ) {
                eprintln!("Error: {error}");
                std::process::exit(1);
            }
        }
        Commands::Benchmark {
            model,
            profile,
            ram,
            prompt,
            max_tokens,
            runs,
            warmup,
            context,
            context_args,
            device,
            gpu_layers,
            staged_layers,
            staged_budget,
            staged_auto,
            residency,
            draft_model,
            draft_tokens,
            draft_threads,
            adaptive_k,
            min_draft_tokens,
            prefix_reuse,
            multi_gpu,
            tensor_split,
            split_mode,
            performance_profile,
            staged_margin,
            selection_policy,
            host_staging,
            read_batching,
            pinned_pool,
            storage_concurrency,
            storage_max_bytes,
            no_repack,
            no_prefetch,
            json,
        } => {
            if let Err(error) = run_throughput_benchmark(
                model,
                profile,
                ram,
                prompt,
                max_tokens,
                runs,
                warmup,
                context,
                context_args,
                device,
                gpu_layers,
                staged_layers,
                staged_budget,
                staged_auto,
                residency,
                draft_model,
                draft_tokens,
                draft_threads,
                adaptive_k,
                min_draft_tokens,
                prefix_reuse,
                multi_gpu,
                tensor_split,
                split_mode,
                performance_profile,
                staged_margin,
                selection_policy,
                host_staging,
                read_batching,
                pinned_pool,
                storage_concurrency,
                storage_max_bytes,
                no_repack,
                no_prefetch,
                json,
            ) {
                eprintln!("Error: {error}");
                std::process::exit(1);
            }
        }
        Commands::HwCalibrate {
            model,
            device,
            out,
            force,
            json,
        } => {
            if let Err(error) = run_calibrate(model, device, out, force, json) {
                eprintln!("Error: {error}");
                std::process::exit(1);
            }
        }
        Commands::StagingCycle {
            model,
            profile,
            ram,
            context,
            threads,
            device,
            gpu_layers,
            staged_layers,
            replace_layers,
            staged_budget,
            staged_auto,
            staged_margin,
            staged_pool,
            pipeline,
            pipeline_sync,
            adaptive,
            calibration,
            strategy,
            selection_policy,
            host_staging,
            read_batching,
            pinned_pool,
            storage_concurrency,
            storage_max_bytes,
            standby_limit,
            host_read_async,
            partial_residency,
            predictive,
            cycles,
            prompt,
            max_tokens,
            no_repack,
            no_prefetch,
            json,
        } => {
            if let Err(error) = run_staging_cycle(
                model,
                profile,
                ram,
                context,
                threads,
                device,
                gpu_layers,
                staged_layers,
                replace_layers,
                staged_budget,
                staged_auto,
                staged_margin,
                staged_pool,
                pipeline,
                pipeline_sync,
                adaptive,
                calibration,
                strategy,
                selection_policy,
                host_staging,
                read_batching,
                pinned_pool,
                storage_concurrency,
                storage_max_bytes,
                standby_limit,
                host_read_async,
                partial_residency,
                predictive,
                cycles,
                prompt,
                max_tokens,
                no_repack,
                no_prefetch,
                json,
            ) {
                eprintln!("Error: {error}");
                std::process::exit(1);
            }
        }
        Commands::StagingProbe { model, layer, json } => {
            if let Err(error) = run_staging_probe(model, layer, json) {
                eprintln!("Error: {error}");
                std::process::exit(1);
            }
        }
        Commands::Machine {
            model,
            json,
            export,
            storage_paths,
            ram,
            calibration,
            context,
            batch,
            threads,
            no_prefetch,
            no_repack,
            ubatch,
            sequences,
            benchmark_storage,
            benchmark_size,
            benchmark_block,
            benchmark_runs,
        } => {
            if let Err(error) = run_machine(
                model,
                json,
                export,
                storage_paths,
                ram,
                calibration,
                context,
                batch,
                threads,
                no_prefetch,
                no_repack,
                ubatch,
                sequences,
                benchmark_storage,
                &benchmark_size,
                &benchmark_block,
                benchmark_runs,
            ) {
                eprintln!("Error: {error}");
                std::process::exit(1);
            }
        }
        Commands::Profile {
            path,
            model,
            inventory_generation,
            json,
        } => {
            if let Err(error) =
                run_profile_inspect(&path, model.as_deref(), inventory_generation, json)
            {
                eprintln!("Error: {error}");
                std::process::exit(1);
            }
        }
        Commands::Simulate {
            budget,
            window,
            scenario,
            wrong_history,
            json,
        } => {
            if let Err(error) = run_simulation(&budget, &window, &scenario, wrong_history, json) {
                eprintln!("Error: {error}");
                std::process::exit(1);
            }
        }
        Commands::Run {
            model,
            ram,
            evidence,
            performance_profile,
            prompt,
            chat,
            system,
            backend,
            device,
            gpu_layers,
            ctx,
            context_args,
            routing_observe,
            routing_report,
            routing_max_observations,
            draft_model,
            draft_tokens,
            draft_threads,
            speculative_report,
            no_repack,
            no_prefetch,
            release_mapping_pages,
            inspect_layer,
            release_layer,
            residency_policy,
            residency_target,
            residency_reserve,
            residency_report,
            residency_report_json,
            residency_profile_load,
            residency_profile_save,
            residency_prefetch,
            residency_observe,
            residency_observe_pages,
            prediction,
            prediction_min_confidence,
            prediction_window,
            prediction_speculative,
            prediction_max_inflight,
            prediction_history_load,
            prediction_history_save,
            graph_trace,
            graph_trace_events,
            graph_trace_detail,
            node_dispatch_observe,
            node_dispatch_events,
            node_dispatch_sample_pages,
            node_dispatch_sample_budget,
            node_dispatch_sample_strategy,
            node_dispatch_cache_capacity,
            node_dispatch_cache_ttl,
            node_dispatch_force_fresh,
            node_dispatch_detail,
            enforce_ram,
            enforce_timeout,
            max_tokens,
            temperature,
            top_k,
            top_p,
            verbose,
            profile,
            memory_report,
            streaming_evidence,
            streaming_baseline,
        } => {
            if evidence {
                if let Some(profile) = performance_profile.as_ref() {
                    let evidence_context = ctx.unwrap_or(256);
                    if let Err(error) = run_evidence(
                        model.clone(),
                        Some(ram.clone()),
                        evidence_context,
                        context_args.clone(),
                        device.clone(),
                        gpu_layers,
                        profile.clone(),
                        false,
                    ) {
                        eprintln!("Evidence error: {error}");
                    }
                } else {
                    eprintln!("Evidence: --evidence requires --performance-profile");
                }
            }
            // The outer process creates the kernel limit and re-execs the same
            // command. The child sees RAMFORGE_SUPERVISED and runs normally.
            if enforce_ram && !ramforge_cli::supervisor::is_supervised() {
                let ram_bytes = match parse_memory_size(&ram) {
                    Ok(bytes) => bytes,
                    Err(error) => {
                        eprintln!("Error: invalid --ram '{}': {}", ram, error);
                        std::process::exit(1);
                    }
                };
                if enforce_timeout == 0 {
                    eprintln!("Error: --enforce-timeout must be greater than zero");
                    std::process::exit(2);
                }
                match ramforge_cli::supervisor::run_supervised(
                    ram_bytes,
                    Duration::from_secs(enforce_timeout),
                ) {
                    Ok(outcome) => {
                        ramforge_cli::supervisor::print_report(&outcome, ram_bytes);
                        std::process::exit(outcome.exit_code);
                    }
                    Err(error) => {
                        eprintln!("Error: {error}");
                        std::process::exit(1);
                    }
                }
            }
            if let Err(e) = run_inference(
                model,
                ram,
                prompt,
                chat,
                system,
                backend,
                device,
                gpu_layers,
                ctx,
                context_args,
                routing_observe,
                routing_report,
                routing_max_observations,
                draft_model,
                draft_tokens,
                draft_threads,
                speculative_report,
                no_repack,
                no_prefetch,
                release_mapping_pages,
                inspect_layer,
                release_layer,
                residency_policy,
                residency_target,
                residency_reserve,
                residency_report,
                residency_report_json,
                residency_profile_load,
                residency_profile_save,
                residency_prefetch,
                residency_observe,
                residency_observe_pages,
                prediction,
                prediction_min_confidence,
                prediction_window,
                prediction_speculative,
                prediction_max_inflight,
                prediction_history_load,
                prediction_history_save,
                graph_trace,
                graph_trace_events,
                graph_trace_detail,
                node_dispatch_observe,
                node_dispatch_events,
                node_dispatch_sample_pages,
                node_dispatch_sample_budget,
                node_dispatch_sample_strategy,
                node_dispatch_cache_capacity,
                node_dispatch_cache_ttl,
                node_dispatch_force_fresh,
                node_dispatch_detail,
                max_tokens,
                temperature,
                top_k,
                top_p,
                verbose,
                profile,
                memory_report,
                streaming_evidence,
                streaming_baseline,
            ) {
                eprintln!("Error: {}", e);
                std::process::exit(1);
            }
        }
    }
}

fn run_inspect(model_path: PathBuf, json_output: bool, max_tensors: usize) -> anyhow::Result<()> {
    let model_set = discover_model_set(&model_path).map_err(|e| anyhow::anyhow!(e))?;
    let gguf = model_set.merged_model();

    if json_output {
        output_json(&gguf, max_tensors, Some(&model_set))?;
    } else {
        output_human(&gguf, max_tensors, Some(&model_set));
    }

    Ok(())
}

fn run_storage(
    model_path: PathBuf,
    destinations: Vec<PathBuf>,
    copy: bool,
    destination: Option<PathBuf>,
    yes: bool,
    overwrite: bool,
    json: bool,
) -> anyhow::Result<()> {
    if copy {
        if !yes {
            return Err(anyhow::anyhow!(
                "explicit --yes is required to copy a model"
            ));
        }
        let destination =
            destination.ok_or_else(|| anyhow::anyhow!("--destination is required"))?;
        let report = copy_model_verified(&model_path, &destination, overwrite)
            .map_err(|error| anyhow::anyhow!(error))?;
        if json {
            let value = report.to_json().map_err(|error| anyhow::anyhow!(error))?;
            println!("{}", serde_json::to_string_pretty(&value)?);
        } else {
            println!(
                "Copied {} bytes from {} to {}; verified={} source_preserved={}",
                report.copied_bytes,
                report.source_path,
                report.destination_path,
                report.verified,
                report.source_preserved
            );
            println!("{}", report.notes.join("; "));
        }
        return Ok(());
    }
    let mut destinations = destinations;
    if destinations.is_empty() {
        destinations.push(
            model_path
                .parent()
                .map(PathBuf::from)
                .unwrap_or_else(std::env::temp_dir),
        );
    }
    let report =
        assess_storage(&model_path, &destinations, 1).map_err(|error| anyhow::anyhow!(error))?;
    if json {
        let value = report.to_json().map_err(|error| anyhow::anyhow!(error))?;
        println!("{}", serde_json::to_string_pretty(&value)?);
    } else {
        println!(
            "Model: {} ({} bytes); source filesystem={:?}",
            report.model_path, report.model_bytes, report.source.filesystem.value
        );
        for assessment in &report.destinations {
            println!(
                "Destination {}: available={:?} required={} recommended={} {}",
                assessment.path,
                assessment.available_bytes,
                assessment.required_bytes,
                assessment.recommended,
                assessment.reasons.join("; ")
            );
        }
        if let Some(recommended) = &report.recommended_destination {
            println!("Recommended destination: {recommended}");
        } else {
            println!("Recommended destination: none (insufficient or unknown evidence)");
        }
        println!("{}", report.limitations.join("; "));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_optimization(
    model_path: PathBuf,
    ram: Option<String>,
    prompt: String,
    max_tokens: u32,
    runs: u32,
    warmup: u32,
    context: u32,
    threads: u32,
    no_repack: bool,
    no_prefetch: bool,
    json: bool,
) -> anyhow::Result<()> {
    let ram_bytes = ram
        .as_deref()
        .map(parse_memory_size)
        .transpose()
        .map_err(|error| anyhow::anyhow!("invalid --ram: {error}"))?;
    let model_set = discover_model_set(&model_path).map_err(|error| anyhow::anyhow!(error))?;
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
        model_path: Some(model_path.clone()),
        ram_budget_bytes: ram_bytes,
        cpu: CpuRuntimeSettings {
            selected_threads: Some(if threads == 0 {
                std::thread::available_parallelism()
                    .map(|value| value.get() as u32)
                    .unwrap_or(1)
            } else {
                threads
            }),
            user_thread_limit: None,
        },
        ..MachineProfileConfig::default()
    });
    let report = run_profile_optimization(
        &machine,
        &requirements,
        model_path.to_string_lossy().as_ref(),
        OptimizationConfig {
            prompt,
            max_tokens,
            runs,
            warmup_runs: warmup,
            context_tokens: context,
            threads: (threads != 0).then_some(threads),
            no_repack: no_repack.then_some(true),
            load_mode: if no_prefetch {
                Some("mmap-no-prefetch".to_string())
            } else {
                None
            },
        },
    );
    report.validate().map_err(|error| anyhow::anyhow!(error))?;
    if json {
        let value = report.to_json().map_err(|error| anyhow::anyhow!(error))?;
        println!("{}", serde_json::to_string_pretty(&value)?);
    } else {
        println!("Measured profiles: {}", report.measurements.len());
        for measurement in &report.measurements {
            println!(
                "{}: generation tok/s median={:.2} decode={:?} ttft_ns={:?}",
                measurement.profile,
                measurement.benchmark.median_generation_tokens_per_second,
                measurement.benchmark.median_decode_tokens_per_second,
                measurement.benchmark.median_time_to_first_token_ns
            );
        }
        if let Some(recommendation) = &report.recommendation {
            println!(
                "Recommendation: {} ({:.2} tok/s); {}",
                recommendation.profile,
                recommendation.median_generation_tokens_per_second,
                recommendation.reasons.join("; ")
            );
        } else {
            println!("Recommendation: none (no reliable measurement)");
        }
        for failure in &report.failures {
            println!("Failure: {failure}");
        }
        println!("{}", report.limitations.join("; "));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cycle_generate(
    service: &mut ramforge_runtime::InferenceService,
    prompt: &str,
    max_tokens: u32,
) -> anyhow::Result<ramforge_runtime::GenerationReport> {
    let cancel = AtomicBool::new(false);
    service
        .generate(
            &ramforge_runtime::GenerationOptions {
                prompt: prompt.to_string(),
                max_tokens,
                ..Default::default()
            },
            &cancel,
            |_| Ok(()),
        )
        .map_err(|error| anyhow::anyhow!(error))
}

#[allow(clippy::too_many_arguments)]
fn parse_selection_policy(value: &str) -> anyhow::Result<ramforge_runtime::SelectionPolicy> {
    match value {
        "ascending" => Ok(ramforge_runtime::SelectionPolicy::Ascending),
        "smallest-first" => Ok(ramforge_runtime::SelectionPolicy::SmallestFirst),
        "largest-first" => Ok(ramforge_runtime::SelectionPolicy::LargestFirst),
        "resident-first" => Ok(ramforge_runtime::SelectionPolicy::ResidentFirst),
        other => Err(anyhow::anyhow!(
            "unknown selection policy '{other}' (ascending, smallest-first, largest-first, resident-first)"
        )),
    }
}

fn parse_host_staging(value: &str) -> anyhow::Result<ramforge_runtime::HostStagingMode> {
    match value {
        "copy" => Ok(ramforge_runtime::HostStagingMode::Copy),
        "direct" => Ok(ramforge_runtime::HostStagingMode::Direct),
        other => Err(anyhow::anyhow!(
            "unknown host staging mode '{other}' (copy, direct)"
        )),
    }
}

fn parse_read_batching(value: &str) -> anyhow::Result<ramforge_runtime::ReadBatching> {
    match value {
        "tensor" => Ok(ramforge_runtime::ReadBatching::Tensor),
        "coalesced" => Ok(ramforge_runtime::ReadBatching::Coalesced),
        other => Err(anyhow::anyhow!(
            "unknown read batching '{other}' (tensor, coalesced)"
        )),
    }
}

fn parse_pinned_pool(value: &str) -> anyhow::Result<u64> {
    if value == "0" {
        Ok(0)
    } else {
        parse_memory_size(value).map_err(|error| anyhow::anyhow!("invalid --pinned-pool: {error}"))
    }
}

fn parse_transfer_strategy(value: &str) -> anyhow::Result<ramforge_runtime::TransferStrategy> {
    match value {
        "sync" | "synchronous" => Ok(ramforge_runtime::TransferStrategy::SynchronousReplace),
        "async" | "prefetch" => Ok(ramforge_runtime::TransferStrategy::AsyncPrefetch),
        other => Err(anyhow::anyhow!("unknown strategy '{other}' (sync, async)")),
    }
}

fn run_calibrate(
    model: PathBuf,
    device: u32,
    out: Option<PathBuf>,
    force: bool,
    json: bool,
) -> anyhow::Result<()> {
    let out = out.unwrap_or_else(|| ramforge_runtime::default_calibration_path(&model));
    let record = ramforge_runtime::run_calibration(&model, device, &out, force)
        .map_err(|error| anyhow::anyhow!(error))?;
    if json {
        println!("{}", serde_json::to_string_pretty(&record)?);
    } else {
        let pinned = record
            .pinned
            .iter()
            .max_by_key(|sample| sample.payload_bytes);
        let pageable = record
            .pageable
            .iter()
            .max_by_key(|sample| sample.payload_bytes);
        println!("calibration: {}", out.display());
        println!(
            "device: {} (index {}, driver {}, backend {})",
            record.identity.device_name,
            record.identity.device_index,
            record.identity.driver_version,
            record.identity.native_backend
        );
        println!(
            "model: {} ({} bytes)",
            record.identity.model_path, record.identity.model_size_bytes
        );
        if let Some(sample) = pinned {
            println!(
                "pinned H2D: {:.2} GB/s at {} bytes ({} us, submit {} us)",
                sample.bandwidth_gbps,
                sample.payload_bytes,
                sample.duration_ns / 1000,
                sample.submit_ns / 1000
            );
        }
        if let Some(sample) = pageable {
            println!(
                "pageable H2D: {:.2} GB/s at {} bytes ({} us)",
                sample.bandwidth_gbps,
                sample.payload_bytes,
                sample.duration_ns / 1000
            );
        }
        for chunk in &record.chunks {
            println!(
                "chunk {} bytes in {} batches: {:.2} GB/s",
                chunk.chunk_bytes, chunk.batches, chunk.bandwidth_gbps
            );
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_staging_cycle(
    model_path: PathBuf,
    profile: String,
    ram: Option<String>,
    context: u32,
    threads: u32,
    device: String,
    gpu_layers: u32,
    staged_layers: Vec<u32>,
    replace_layers: Vec<u32>,
    staged_budget: Option<String>,
    staged_auto: bool,
    staged_margin: Option<String>,
    staged_pool: Option<String>,
    pipeline: bool,
    pipeline_sync: bool,
    adaptive: bool,
    calibration: Option<PathBuf>,
    strategy: Option<String>,
    selection_policy: Option<String>,
    host_staging: Option<String>,
    read_batching: Option<String>,
    pinned_pool: Option<String>,
    storage_concurrency: usize,
    storage_max_bytes: Option<String>,
    standby_limit: Option<String>,
    host_read_async: bool,
    partial_residency: bool,
    predictive: bool,
    cycles: u32,
    prompt: String,
    max_tokens: u32,
    no_repack: bool,
    no_prefetch: bool,
    json: bool,
) -> anyhow::Result<()> {
    if staged_layers.is_empty() && !staged_auto {
        anyhow::bail!("staging-cycle requires --staged-layer or --staged-auto");
    }
    if replace_layers.is_empty() {
        anyhow::bail!("staging-cycle requires at least one --replace-layer");
    }
    let ram_bytes = ram
        .as_deref()
        .map(parse_memory_size)
        .transpose()
        .map_err(|error| anyhow::anyhow!("invalid --ram: {error}"))?;
    let model_set = discover_model_set(&model_path).map_err(|error| anyhow::anyhow!(error))?;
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
        model_path: Some(model_path.clone()),
        ram_budget_bytes: ram_bytes,
        cpu: CpuRuntimeSettings {
            selected_threads: (threads != 0).then_some(threads),
            user_thread_limit: None,
        },
        ..MachineProfileConfig::default()
    });
    let plan = RuntimePlan::resolve(
        &machine,
        &requirements,
        model_path.to_string_lossy().as_ref(),
        parse_runtime_profile(&profile)?,
        &ramforge_runtime::CustomRuntimeRequest {
            context_tokens: Some(context),
            batch_tokens: Some(1),
            threads: (threads != 0).then_some(threads),
            load_mode: Some(
                if no_prefetch {
                    "mmap-no-prefetch"
                } else {
                    "mmap"
                }
                .to_string(),
            ),
            no_repack: Some(no_repack),
            device: Some(device),
            gpu_layers: Some(gpu_layers),
        },
    )
    .map_err(|error| anyhow::anyhow!(error))?;
    let staged_budget_bytes = staged_budget
        .as_deref()
        .map(parse_memory_size)
        .transpose()
        .map_err(|error| anyhow::anyhow!("invalid --staged-budget: {error}"))?;
    let staged_margin_bytes = staged_margin
        .as_deref()
        .map(parse_memory_size)
        .transpose()
        .map_err(|error| anyhow::anyhow!("invalid --staged-margin: {error}"))?
        .unwrap_or(ramforge_runtime::DEFAULT_STAGING_SAFETY_MARGIN_BYTES);
    let staged_pool_bytes = staged_pool
        .as_deref()
        .map(parse_memory_size)
        .transpose()
        .map_err(|error| anyhow::anyhow!("invalid --staged-pool: {error}"))?
        .unwrap_or(0);
    let selection_policy_kind = selection_policy
        .as_deref()
        .map(parse_selection_policy)
        .transpose()?
        .unwrap_or(ramforge_runtime::SelectionPolicy::Ascending);
    let host_staging_mode = host_staging
        .as_deref()
        .map(parse_host_staging)
        .transpose()?
        .unwrap_or(ramforge_runtime::HostStagingMode::Copy);
    let read_batching_kind = read_batching
        .as_deref()
        .map(parse_read_batching)
        .transpose()?
        .unwrap_or(ramforge_runtime::ReadBatching::Coalesced);
    let pinned_pool_bytes = pinned_pool
        .as_deref()
        .map(parse_pinned_pool)
        .transpose()?
        .unwrap_or(0);
    let storage_max_outstanding_bytes = storage_max_bytes
        .as_deref()
        .map(|value| {
            if value == "0" {
                Ok(0)
            } else {
                parse_memory_size(value)
                    .map_err(|error| anyhow::anyhow!("invalid --storage-max-bytes: {error}"))
            }
        })
        .transpose()?
        .unwrap_or(0);
    let standby_limit_bytes = standby_limit
        .as_deref()
        .map(|value| {
            if value == "0" {
                Ok(0)
            } else {
                parse_memory_size(value)
                    .map_err(|error| anyhow::anyhow!("invalid --standby-limit: {error}"))
            }
        })
        .transpose()?
        .unwrap_or(0);
    let strategy_override = strategy
        .as_deref()
        .map(parse_transfer_strategy)
        .transpose()?;
    let calibration_record = calibration
        .as_ref()
        .map(|path| ramforge_runtime::CalibrationRecord::load(path))
        .transpose()
        .map_err(|error| anyhow::anyhow!(error))?;
    let calibration_status = if let Some(record) = calibration_record.as_ref() {
        let engine =
            ramforge_runtime::staging::Engine::new(0).map_err(|error| anyhow::anyhow!(error))?;
        let identity =
            ramforge_runtime::hw_calibration::identity_for_model(&engine, 0, &model_path)
                .map_err(|error| anyhow::anyhow!(error))?;
        record.status_for(&identity)
    } else {
        ramforge_runtime::CalibrationStatus::Missing
    };

    let initial_request = ramforge_runtime::StagingRequest {
        layers: staged_layers,
        budget_bytes: staged_budget_bytes,
        auto: staged_auto,
        safety_margin_bytes: staged_margin_bytes,
    };
    let mut service = ramforge_runtime::InferenceService::new(plan)
        .map_err(|error| anyhow::anyhow!(error))?
        .with_staging_pool_limit(staged_pool_bytes)
        .with_staging_standby_limit(standby_limit_bytes)
        .with_selection_policy(selection_policy_kind)
        .with_host_staging(host_staging_mode, read_batching_kind, pinned_pool_bytes)
        .with_storage_pipeline(storage_concurrency, storage_max_outstanding_bytes)
        .with_async_host_read(host_read_async)
        .with_partial_residency(partial_residency)
        .with_staging_request(initial_request);
    service.load().map_err(|error| anyhow::anyhow!(error))?;
    service
        .create_session()
        .map_err(|error| anyhow::anyhow!(error))?;

    let initial_report = cycle_generate(&mut service, &prompt, max_tokens)?;
    let initial_status = service.status();
    let initial_layers: Vec<u32> = initial_status
        .staged_layers
        .iter()
        .map(|layer| layer.layer)
        .collect();
    if initial_layers.is_empty() {
        anyhow::bail!("initial staging produced no resident layers");
    }
    let mut predictor = ramforge_runtime::TransitionPredictor::new();
    predictor.observe(&initial_layers);
    let mut predictions_before: Vec<Option<Vec<u32>>> = Vec::new();
    let mut controller = ramforge_runtime::AdaptiveController::new();
    let mut last_compute_ns = initial_report.stats.total_generation_ns;
    let profile_kind = parse_runtime_profile(&profile)?;
    if adaptive {
        let mut warm_layers = initial_layers.clone();
        warm_layers.extend(replace_layers.iter().copied());
        warm_layers.sort_unstable();
        warm_layers.dedup();
        let warmed = service
            .warm_model_layers(&warm_layers)
            .map_err(|error| anyhow::anyhow!(error))?;
        if !json {
            eprintln!(
                "adaptive warmup: read {} MiB of file-backed layer tensors",
                warmed / (1024 * 1024)
            );
        }
    }

    if !json {
        println!(
            "initial: staged={:?} tokens={} text={:?}",
            initial_layers, initial_report.stats.generated_tokens, initial_report.text
        );
    }

    let mut cycle_reports = Vec::new();
    for index in 0..cycles {
        let cli_target = if index % 2 == 0 {
            replace_layers.clone()
        } else {
            initial_layers.clone()
        };
        let predicted = if predictive {
            predictor
                .next_prediction()
                .map(|prediction| prediction.layers.clone())
        } else {
            None
        };
        predictions_before.push(predicted.clone());
        let target_layers = predicted.clone().unwrap_or(cli_target);
        let request = ramforge_runtime::StagingRequest {
            layers: target_layers.clone(),
            budget_bytes: staged_budget_bytes,
            auto: false,
            safety_margin_bytes: staged_margin_bytes,
        };
        if adaptive {
            let preview = service
                .preview_staging_plan(request.clone())
                .map_err(|error| anyhow::anyhow!(error))?;
            let decision = controller.decide(&ramforge_runtime::DecisionContext {
                profile: profile_kind,
                calibration: calibration_record.as_ref(),
                calibration_status,
                pending_bytes: preview.planned_bytes,
                compute_estimate_ns: Some(last_compute_ns),
                host_prepare_estimate_ns: service
                    .status()
                    .host_staging
                    .last
                    .map(|report| report.prepare_ns),
                budget_bytes: staged_budget_bytes,
                user_override: strategy_override,
                allow_async: true,
            });
            let async_selected =
                decision.strategy == ramforge_runtime::TransferStrategy::AsyncPrefetch;
            let prepare_started = Instant::now();
            let prepared = service
                .prepare_staged_pipeline(request)
                .map_err(|error| anyhow::anyhow!(error))?;
            let prepare_ns =
                u64::try_from(prepare_started.elapsed().as_nanos()).unwrap_or(u64::MAX);
            let (commit, report, compute_ns, total_ns, mode) = if async_selected {
                let compute_started = Instant::now();
                let report = cycle_generate(&mut service, &prompt, max_tokens)?;
                let compute_ns =
                    u64::try_from(compute_started.elapsed().as_nanos()).unwrap_or(u64::MAX);
                let commit_started = Instant::now();
                let commit = service
                    .commit_staged_pipeline()
                    .map_err(|error| anyhow::anyhow!(error))?;
                let commit_ns =
                    u64::try_from(commit_started.elapsed().as_nanos()).unwrap_or(u64::MAX);
                (
                    Some(commit),
                    report,
                    compute_ns,
                    prepare_ns
                        .saturating_add(compute_ns)
                        .saturating_add(commit_ns),
                    "adaptive_async",
                )
            } else {
                let commit_started = Instant::now();
                let commit = service
                    .commit_staged_pipeline()
                    .map_err(|error| anyhow::anyhow!(error))?;
                let commit_ns =
                    u64::try_from(commit_started.elapsed().as_nanos()).unwrap_or(u64::MAX);
                let compute_started = Instant::now();
                let report = cycle_generate(&mut service, &prompt, max_tokens)?;
                let compute_ns =
                    u64::try_from(compute_started.elapsed().as_nanos()).unwrap_or(u64::MAX);
                (
                    Some(commit),
                    report,
                    compute_ns,
                    prepare_ns
                        .saturating_add(commit_ns)
                        .saturating_add(compute_ns),
                    "adaptive_sync",
                )
            };
            let effective_strategy = if async_selected {
                ramforge_runtime::TransferStrategy::AsyncPrefetch
            } else {
                ramforge_runtime::TransferStrategy::SynchronousReplace
            };
            controller.record(effective_strategy, total_ns);
            last_compute_ns = compute_ns;
            let status = service.status();
            let resident: Vec<u32> = status
                .staged_layers
                .iter()
                .map(|layer| layer.layer)
                .collect();
            if !json {
                println!(
                    "cycle {} {}: selected={} confidence={} reason={} target={:?} resident={:?} total_ms={:.2} compute_ms={:.2} tokens={} text={:?}",
                    index,
                    mode,
                    decision.strategy,
                    decision.confidence.name(),
                    decision.reason,
                    target_layers,
                    resident,
                    total_ns as f64 / 1_000_000.0,
                    compute_ns as f64 / 1_000_000.0,
                    report.stats.generated_tokens,
                    report.text
                );
            }
            cycle_reports.push(serde_json::json!({
                "cycle": index,
                "mode": mode,
                "target_layers": target_layers,
                "preview_plan": preview,
                "decision": decision,
                "prepared_plan": prepared,
                "effective_strategy": effective_strategy,
                "prepare_ns": prepare_ns,
                "compute_ns": compute_ns,
                "measured_total_ns": total_ns,
                "commit": commit,
                "report": report,
                "status": status,
            }));
        } else if pipeline_sync {
            let prepare_started = Instant::now();
            let prepared = service
                .prepare_staged_pipeline(request)
                .map_err(|error| anyhow::anyhow!(error))?;
            let prepare_ns =
                u64::try_from(prepare_started.elapsed().as_nanos()).unwrap_or(u64::MAX);
            let commit_started = Instant::now();
            let commit = service
                .commit_staged_pipeline()
                .map_err(|error| anyhow::anyhow!(error))?;
            let commit_ns = u64::try_from(commit_started.elapsed().as_nanos()).unwrap_or(u64::MAX);
            let compute_started = Instant::now();
            let report = cycle_generate(&mut service, &prompt, max_tokens)?;
            let compute_ns =
                u64::try_from(compute_started.elapsed().as_nanos()).unwrap_or(u64::MAX);
            let status = service.status();
            let resident: Vec<u32> = status
                .staged_layers
                .iter()
                .map(|layer| layer.layer)
                .collect();
            if !json {
                println!(
                    "cycle {} pipeline-sync: target={:?} resident={:?} prepare_ms={:.2} transfer_ms={:.2} wait_ms={:.2} compute_ms={:.2} tokens={} text={:?}",
                    index,
                    target_layers,
                    resident,
                    prepare_ns as f64 / 1_000_000.0,
                    commit.transfer_duration_ns as f64 / 1_000_000.0,
                    commit.transfer_wait_ns as f64 / 1_000_000.0,
                    compute_ns as f64 / 1_000_000.0,
                    report.stats.generated_tokens,
                    report.text
                );
            }
            cycle_reports.push(serde_json::json!({
                "cycle": index,
                "mode": "pipeline_sync",
                "target_layers": target_layers,
                "replacement_plan": prepared,
                "prepare_ns": prepare_ns,
                "commit_wall_ns": commit_ns,
                "compute_ns": compute_ns,
                "commit": commit,
                "overlap_estimate_ns": 0,
                "transfer_hidden_percent": 0.0,
                "report": report,
                "status": status,
            }));
        } else if pipeline {
            let prepare_started = Instant::now();
            let prepared = service
                .prepare_staged_pipeline(request)
                .map_err(|error| anyhow::anyhow!(error))?;
            let prepare_ns =
                u64::try_from(prepare_started.elapsed().as_nanos()).unwrap_or(u64::MAX);
            let compute_started = Instant::now();
            let prep_to_compute_ns =
                u64::try_from(compute_started.elapsed().as_nanos()).unwrap_or(u64::MAX);
            let report = cycle_generate(&mut service, &prompt, max_tokens)?;
            let compute_ns =
                u64::try_from(compute_started.elapsed().as_nanos()).unwrap_or(u64::MAX);
            let commit_started = Instant::now();
            let commit = service
                .commit_staged_pipeline()
                .map_err(|error| anyhow::anyhow!(error))?;
            let commit_ns = u64::try_from(commit_started.elapsed().as_nanos()).unwrap_or(u64::MAX);
            let status = service.status();
            let resident: Vec<u32> = status
                .staged_layers
                .iter()
                .map(|layer| layer.layer)
                .collect();
            // Transfer starts on device before compute and the compute interval
            // is measured with an explicit synchronize. The prepare->compute
            // gap is subtracted so the overlap estimate is conservative.
            let observed_overlap_ns = if commit.transfer_in_flight_at_commit {
                compute_ns
            } else {
                compute_ns.min(commit.transfer_duration_ns)
            };
            let hidden_ns = observed_overlap_ns.saturating_sub(prep_to_compute_ns);
            let transfer_hidden_pct = if commit.transfer_duration_ns == 0 {
                0.0
            } else {
                hidden_ns as f64 * 100.0 / commit.transfer_duration_ns as f64
            };
            if !json {
                println!(
                    "cycle {} pipeline: target={:?} resident={:?} plan={:?} compute_ms={:.2} transfer_ms={:.2} wait_ms={:.2} hidden_pct={:.1} tokens={} text={:?}",
                    index,
                    target_layers,
                    resident,
                    prepared.state,
                    compute_ns as f64 / 1_000_000.0,
                    commit.transfer_duration_ns as f64 / 1_000_000.0,
                    commit.transfer_wait_ns as f64 / 1_000_000.0,
                    transfer_hidden_pct,
                    report.stats.generated_tokens,
                    report.text
                );
            }
            cycle_reports.push(serde_json::json!({
                "cycle": index,
                "mode": "pipeline",
                "target_layers": target_layers,
                "replacement_plan": prepared,
                "prepare_ns": prepare_ns,
                "prep_to_compute_ns": prep_to_compute_ns,
                "compute_ns": compute_ns,
                "commit_wall_ns": commit_ns,
                "commit": commit,
                "overlap_estimate_ns": hidden_ns,
                "overlap_method": "transfer CUDA-event duration bounded by measured compute interval minus prepare-to-compute gap",
                "transfer_hidden_percent": transfer_hidden_pct,
                "report": report,
                "status": status,
            }));
        } else {
            let started = Instant::now();
            let replacement_plan = service
                .replace_staged_layers(request)
                .map_err(|error| anyhow::anyhow!(error))?;
            let replacement_ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
            let report = cycle_generate(&mut service, &prompt, max_tokens)?;
            let status = service.status();
            let resident: Vec<u32> = status
                .staged_layers
                .iter()
                .map(|layer| layer.layer)
                .collect();
            if !json {
                println!(
                    "cycle {}: target={:?} resident={:?} plan={:?} replacement_ms={:.2} tokens={} text={:?}",
                    index,
                    target_layers,
                    resident,
                    replacement_plan.state,
                    replacement_ns as f64 / 1_000_000.0,
                    report.stats.generated_tokens,
                    report.text
                );
            }
            cycle_reports.push(serde_json::json!({
                "cycle": index,
                "mode": "replace",
                "target_layers": target_layers,
                "predicted_before": predictions_before.last().cloned().flatten(),
                "replacement_plan": replacement_plan,
                "replacement_ns": replacement_ns,
                "report": report,
                "status": status,
            }));
        }
        let actual: Vec<u32> = service
            .status()
            .staged_layers
            .iter()
            .map(|layer| layer.layer)
            .collect();
        predictor.observe(&actual);
    }

    if json {
        let output = serde_json::json!({
            "schema_version": 1,
            "initial_layers": initial_layers,
            "initial_report": initial_report,
            "initial_status": initial_status,
            "prediction": predictor.status(),
            "adaptive": {
                "enabled": adaptive,
                "calibration_status": calibration_status,
                "sync_samples": controller.sync_samples(),
                "async_samples": controller.async_samples(),
                "measured_sync_median_ns": controller.sync_median_ns(),
                "measured_async_median_ns": controller.async_median_ns(),
            },
            "cycles": cycle_reports,
        });
        println!("{}", serde_json::to_string_pretty(&output)?);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_service_stdio(
    model_path: PathBuf,
    profile: String,
    ram: Option<String>,
    context: u32,
    context_args: ContextArgs,
    device: String,
    gpu_layers: u32,
    staged_layers: Vec<u32>,
    staged_budget: Option<String>,
    staged_auto: bool,
    staged_margin: Option<String>,
    no_repack: bool,
    no_prefetch: bool,
) -> anyhow::Result<()> {
    let ram_bytes = ram
        .as_deref()
        .map(parse_memory_size)
        .transpose()
        .map_err(|error| anyhow::anyhow!("invalid --ram: {error}"))?;
    let context_config = context_args.config()?;
    let threads = resolve_thread_count(context_args.threads)?;
    let model_set = discover_model_set(&model_path).map_err(|error| anyhow::anyhow!(error))?;
    let gguf = model_set.merged_model();
    let mut requirements = model_requirements(
        &gguf,
        ModelRequirementConfig {
            context_tokens: context,
            batch_tokens: 1,
            kv_bytes_per_element: 2,
        },
    );
    requirements
        .apply_kv_cache_types(
            context_config.kv_type_k.unwrap_or_default(),
            context_config.kv_type_v.unwrap_or_default(),
        )
        .map_err(|error| anyhow::anyhow!(error))?;
    let machine = collect_machine_profile(&MachineProfileConfig {
        model_path: Some(model_path.clone()),
        ram_budget_bytes: ram_bytes,
        cpu: CpuRuntimeSettings {
            selected_threads: Some(threads),
            user_thread_limit: None,
        },
        ..MachineProfileConfig::default()
    });
    let plan = RuntimePlan::resolve_with_context(
        &machine,
        &requirements,
        model_path.to_string_lossy().as_ref(),
        parse_runtime_profile(&profile)?,
        &ramforge_runtime::CustomRuntimeRequest {
            context_tokens: Some(context),
            batch_tokens: context_config.batch_tokens,
            threads: Some(threads),
            load_mode: Some(
                if no_prefetch {
                    "mmap-no-prefetch"
                } else {
                    "mmap"
                }
                .to_string(),
            ),
            no_repack: Some(no_repack),
            device: Some(device),
            gpu_layers: Some(gpu_layers),
        },
        &context_config,
    )
    .map_err(|error| anyhow::anyhow!(error))?;
    let staged_budget_bytes = staged_budget
        .as_deref()
        .map(parse_memory_size)
        .transpose()
        .map_err(|error| anyhow::anyhow!("invalid --staged-budget: {error}"))?;
    let staged_margin_bytes = staged_margin
        .as_deref()
        .map(parse_memory_size)
        .transpose()
        .map_err(|error| anyhow::anyhow!("invalid --staged-margin: {error}"))?
        .unwrap_or(ramforge_runtime::DEFAULT_STAGING_SAFETY_MARGIN_BYTES);
    let mut service = ramforge_runtime::InferenceService::new(plan)
        .map_err(|error| anyhow::anyhow!(error))?
        .with_staging_request(ramforge_runtime::StagingRequest {
            layers: staged_layers,
            budget_bytes: staged_budget_bytes,
            auto: staged_auto,
            safety_margin_bytes: staged_margin_bytes,
        });
    service.load().map_err(|error| anyhow::anyhow!(error))?;
    service
        .create_session()
        .map_err(|error| anyhow::anyhow!(error))?;
    serve_stdio(service).map_err(|error| anyhow::anyhow!(error))
}

fn parse_runtime_profile(value: &str) -> anyhow::Result<RuntimeProfileKind> {
    match value {
        "maximum-performance" | "performance" => Ok(RuntimeProfileKind::MaximumPerformance),
        "balanced" => Ok(RuntimeProfileKind::Balanced),
        "background" => Ok(RuntimeProfileKind::Background),
        "custom" => Ok(RuntimeProfileKind::Custom),
        other => Err(anyhow::anyhow!("unknown runtime profile '{other}'")),
    }
}

#[allow(clippy::too_many_arguments)]
fn run_throughput_benchmark(
    model_path: PathBuf,
    profile: String,
    ram: Option<String>,
    prompt: String,
    max_tokens: u32,
    runs: u32,
    warmup: u32,
    context: u32,
    context_args: ContextArgs,
    device: String,
    gpu_layers: u32,
    staged_layers: Vec<u32>,
    staged_budget: Option<String>,
    staged_auto: bool,
    residency: String,
    draft_model: Option<PathBuf>,
    draft_tokens: u32,
    draft_threads: Option<u32>,
    adaptive_k: bool,
    min_draft_tokens: u32,
    prefix_reuse: bool,
    multi_gpu: Option<String>,
    tensor_split: Option<String>,
    split_mode: String,
    performance_profile: Option<PathBuf>,
    staged_margin: Option<String>,
    selection_policy: Option<String>,
    host_staging: Option<String>,
    read_batching: Option<String>,
    pinned_pool: Option<String>,
    storage_concurrency: usize,
    storage_max_bytes: Option<String>,
    no_repack: bool,
    no_prefetch: bool,
    json: bool,
) -> anyhow::Result<()> {
    let multi_device_ids: Vec<String> = multi_gpu
        .as_deref()
        .map(|value| {
            value
                .split(',')
                .map(str::trim)
                .filter(|part| !part.is_empty())
                .map(str::to_string)
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    let tensor_split: Option<Vec<f32>> = tensor_split
        .as_deref()
        .map(|value| {
            value
                .split(',')
                .map(|part| {
                    part.trim()
                        .parse::<f32>()
                        .map_err(|error| anyhow::anyhow!("invalid --tensor-split: {error}"))
                })
                .collect::<anyhow::Result<Vec<f32>>>()
        })
        .transpose()?;
    if !multi_device_ids.is_empty() && multi_device_ids.len() < 2 {
        anyhow::bail!("--multi-gpu requires at least two device IDs");
    }
    let device = multi_device_ids
        .first()
        .cloned()
        .unwrap_or(device);
    let ram_bytes = ram
        .as_deref()
        .map(parse_memory_size)
        .transpose()
        .map_err(|error| anyhow::anyhow!("invalid --ram: {error}"))?;
    let context_config = context_args.config()?;
    let threads = resolve_thread_count(context_args.threads)?;
    let model_set = discover_model_set(&model_path).map_err(|error| anyhow::anyhow!(error))?;
    let gguf = model_set.merged_model();
    let mut requirements = model_requirements(
        &gguf,
        ModelRequirementConfig {
            context_tokens: context,
            batch_tokens: 1,
            kv_bytes_per_element: 2,
        },
    );
    if let Err(error) = requirements.apply_kv_cache_types(
        context_config.kv_type_k.unwrap_or_default(),
        context_config.kv_type_v.unwrap_or_default(),
    ) {
        eprintln!(
            "Warning: KV accounting unavailable for this model; retaining metadata estimates: {error}"
        );
    }
    let machine = collect_machine_profile(&MachineProfileConfig {
        model_path: Some(model_path.clone()),
        ram_budget_bytes: ram_bytes,
        cpu: CpuRuntimeSettings {
            selected_threads: Some(threads),
            user_thread_limit: None,
        },
        ..MachineProfileConfig::default()
    });
    let mut staged_auto = staged_auto;
    match residency.to_ascii_lowercase().as_str() {
        "off" => {}
        "auto" => {
            let model_bytes = model_set.total_file_bytes();
            let budget = ram_bytes.or_else(|| {
                machine.memory.os_available_bytes.as_ref().copied()
            });
            let Some(budget) = budget else {
                return Err(anyhow::anyhow!(
                    "--residency auto requires --ram or observable system memory"
                ));
            };
            let decision = ramforge_runtime::decide_dense_residency(
                model_bytes,
                budget,
                machine.backend_inventory.gpu_offload_available,
            );
            if !decision.feasible {
                return Err(anyhow::anyhow!(
                    "--residency auto: {} (model {}, RAM budget {})",
                    decision.reason,
                    format_bytes(model_bytes),
                    format_bytes(budget)
                ));
            }
            staged_auto = decision.stage_layers;
            eprintln!(
                "Residency auto: model {} / RAM budget {}; stage_layers={} ({})",
                format_bytes(model_bytes),
                format_bytes(budget),
                decision.stage_layers,
                decision.reason
            );
        }
        other => {
            return Err(anyhow::anyhow!(
                "unknown --residency '{other}' (expected off or auto)"
            ))
        }
    }
    let plan = RuntimePlan::resolve_with_context(
        &machine,
        &requirements,
        model_path.to_string_lossy().as_ref(),
        parse_runtime_profile(&profile)?,
        &ramforge_runtime::CustomRuntimeRequest {
            context_tokens: Some(context),
            batch_tokens: context_config.batch_tokens,
            threads: Some(threads),
            load_mode: Some(
                if no_prefetch {
                    "mmap-no-prefetch"
                } else {
                    "mmap"
                }
                .to_string(),
            ),
            no_repack: Some(no_repack),
            device: Some(device),
            gpu_layers: Some(gpu_layers),
        },
        &context_config,
    )
    .map_err(|error| anyhow::anyhow!(error))?;
    let staged_budget_bytes = staged_budget
        .as_deref()
        .map(parse_memory_size)
        .transpose()
        .map_err(|error| anyhow::anyhow!("invalid --staged-budget: {error}"))?;
    let staged_margin_bytes = staged_margin
        .as_deref()
        .map(parse_memory_size)
        .transpose()
        .map_err(|error| anyhow::anyhow!("invalid --staged-margin: {error}"))?
        .unwrap_or(ramforge_runtime::DEFAULT_STAGING_SAFETY_MARGIN_BYTES);
    let selection_policy_kind = selection_policy
        .as_deref()
        .map(parse_selection_policy)
        .transpose()?
        .unwrap_or(ramforge_runtime::SelectionPolicy::Ascending);
    let host_staging_mode = host_staging
        .as_deref()
        .map(parse_host_staging)
        .transpose()?
        .unwrap_or(ramforge_runtime::HostStagingMode::Copy);
    let read_batching_kind = read_batching
        .as_deref()
        .map(parse_read_batching)
        .transpose()?
        .unwrap_or(ramforge_runtime::ReadBatching::Coalesced);
    let pinned_pool_bytes = pinned_pool
        .as_deref()
        .map(parse_pinned_pool)
        .transpose()?
        .unwrap_or(0);
    let storage_max_outstanding_bytes = storage_max_bytes
        .as_deref()
        .map(|value| {
            if value == "0" {
                Ok(0)
            } else {
                parse_memory_size(value)
                    .map_err(|error| anyhow::anyhow!("invalid --storage-max-bytes: {error}"))
            }
        })
        .transpose()?
        .unwrap_or(0);
    let draft_path_for_profile = draft_model.clone();
    let report = run_benchmark(
        plan,
        BenchmarkConfig {
            runs,
            warmup_runs: warmup,
            prompt,
            max_tokens,
            staged_layers: staged_layers.to_vec(),
            staged_budget_bytes,
            staged_auto,
            staged_margin_bytes,
            selection_policy: selection_policy_kind,
            host_staging_mode,
            read_batching: read_batching_kind,
            pinned_pool_bytes,
            storage_concurrency,
            storage_max_outstanding_bytes,
            draft_model,
            draft_tokens,
            draft_threads: draft_threads.unwrap_or(0),
            adaptive_draft_tokens: adaptive_k,
            min_draft_tokens,
            prefix_reuse,
            multi_device_ids: multi_device_ids.clone(),
            tensor_split,
            split_mode,
        },
    )
    .map_err(|error| anyhow::anyhow!(error))?;
    if let Some(path) = performance_profile.as_ref() {
        let profile = ramforge_runtime::model_profile(&gguf);
        let hardware = ramforge_runtime::hardware_profile(&machine);
        let residency_label = if staged_auto {
            "staged"
        } else {
            residency.as_str()
        };
        let mut workload = ramforge_runtime::workload_from_plan(
            &report.plan,
            residency_label,
            draft_path_for_profile.as_ref().map(|_| draft_tokens),
            Some(report.max_tokens),
            ram_bytes,
        );
        if let Some(draft_path) = draft_path_for_profile.as_ref() {
            let draft_set =
                discover_model_set(draft_path).map_err(|error| anyhow::anyhow!(error))?;
            workload.draft_model_fingerprint =
                ramforge_runtime::model_profile(&draft_set.merged_model()).fingerprint;
        }
        let identity = ramforge_runtime::performance_identity_with_devices(
            &profile,
            &hardware,
            &workload,
            &report.plan,
            &multi_device_ids,
        );
        let record = ramforge_runtime::PerformanceRecord::from_benchmark(identity, &report);
        let mut store = ramforge_runtime::PerformanceProfileStore::load(path)
            .map_err(|error| anyhow::anyhow!(error))?;
        store.register_hardware(&hardware);
        store.insert(record);
        store.save(path).map_err(|error| anyhow::anyhow!(error))?;
        eprintln!("Performance profile updated: {}", path.display());
    }
    if json {
        let report_json = report.to_json().map_err(|error| anyhow::anyhow!(error))?;
        println!("{}", serde_json::to_string_pretty(&report_json)?);
    } else {
        println!(
            "profile={} runs={} max_tokens={}",
            report.profile, report.runs, report.max_tokens
        );
        println!(
            "execution={} backend={} device={} gpu_layers={} threads={}",
            format!("{:?}", report.plan.effective.execution_mode).to_ascii_lowercase(),
            report.plan.effective.backend,
            report.plan.effective.device_id,
            report.plan.effective.gpu_layers,
            report.plan.effective.threads,
        );
        println!(
            "generation tok/s median={:.2} min={:.2} max={:.2}",
            report.median_generation_tokens_per_second,
            report.min_generation_tokens_per_second,
            report.max_generation_tokens_per_second
        );
        println!(
            "decode tok/s median={:?}; TTFT median={:?} ns; context create={} ns; model load={} ns",
            report.median_decode_tokens_per_second,
            report.median_time_to_first_token_ns,
            report.median_context_create_ns,
            report.model_load_ns
        );
        println!(
            "context reuse: created_once={} reused_generations={} setup_read={:?} bytes setup_rchar={:?} bytes setup_faults={:?}/{:?}",
            report.context_create_ns.len(),
            report.context_reuse_count,
            report.context_setup_read_bytes,
            report.context_setup_rchar_bytes,
            report.context_setup_major_faults,
            report.context_setup_minor_faults,
        );
        println!("cpu: median_busy_bps={:?}", report.median_cpu_busy_bps);
        if let Some(speculative) = report
            .runs_detail
            .last()
            .and_then(|run| run.speculative.as_ref())
        {
            println!(
                "speculative: rounds={} drafts={} accepted={} rejected={} fallback={} acceptance_bps={} target_forwards={} target_ms={:.1} draft_ms={:.1}",
                speculative.rounds,
                speculative.draft_tokens_generated,
                speculative.accepted_tokens,
                speculative.rejected_tokens,
                speculative.fallback_tokens,
                speculative.acceptance_rate_bps,
                speculative.target_forwards,
                speculative.target_forward_ns as f64 / 1e6,
                speculative.draft_forward_ns as f64 / 1e6,
            );
            if !speculative.position_attempts.is_empty() {
                let rates: Vec<String> = speculative
                    .position_attempts
                    .iter()
                    .zip(speculative.position_accepts.iter())
                    .map(|(attempts, accepts)| {
                        if *attempts == 0 {
                            "-".to_string()
                        } else {
                            format!("{:.0}%", *accepts as f64 * 100.0 / *attempts as f64)
                        }
                    })
                    .collect();
                println!("speculative position acceptance: {}", rates.join(" "));
            }
        }
        println!(
            "mapping: mapped={:?} resident_before/load/after={:?}/{:?}/{:?} pss_after={:?}",
            report.mapping_mapped_bytes,
            report.mapping_resident_bytes_before,
            report.mapping_resident_bytes_after_load,
            report.mapping_resident_bytes_after_generation,
            report.mapping_pss_bytes_after_generation,
        );
        for run in &report.runs_detail {
            println!(
                "run {}: storage_read={:?} bytes rchar={:?} bytes faults={:?}/{:?} pss={:?} pss_file={:?} anon={:?} swap={:?}",
                run.index,
                run.storage_read_bytes,
                run.rchar_bytes,
                run.major_faults,
                run.minor_faults,
                run.pss_bytes,
                run.pss_file_bytes,
                run.anonymous_bytes,
                run.swap_bytes,
            );
            for token in &run.token_io {
                println!(
                    "  token {:?} {}: read={:?} rchar={:?} faults={:?}/{:?} elapsed_ms={:.1}",
                    token.phase,
                    token.token_index,
                    token.storage_read_bytes,
                    token.rchar_bytes,
                    token.major_faults,
                    token.minor_faults,
                    token.elapsed_ns as f64 / 1e6,
                );
            }
        }
        println!(
            "condition={} ({})",
            report.condition,
            report.limitations.join("; ")
        );
    }
    Ok(())
}

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf29ce484222325u64;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

fn run_staging_probe(model_path: PathBuf, layer: u32, json_output: bool) -> anyhow::Result<()> {
    use ramforge_runtime::staging::{Direction, Engine, MemoryType, StagingError};

    let model = ForgeCoreModel::load(&model_path).map_err(|error| anyhow::anyhow!(error))?;
    let lifetime = model
        .lifetime_state()
        .map_err(|error| anyhow::anyhow!(error))?;
    if !lifetime.quiescent || lifetime.active_contexts != 0 {
        anyhow::bail!("model is not quiescent; refusing to read tensor bytes");
    }
    let plan = model
        .layer_staging_plan(layer)
        .map_err(|error| anyhow::anyhow!(error))?;
    let engine = Engine::new(0).map_err(|error| match error {
        StagingError::Unsupported(reason) => anyhow::anyhow!("CUDA staging unavailable: {reason}"),
        other => anyhow::anyhow!(other),
    })?;
    let total = usize::try_from(plan.total_bytes).context("layer size exceeds usize")?;
    let mut source = vec![0u8; total];
    let mut offset = 0usize;
    for tensor in &plan.tensors {
        let length = usize::try_from(tensor.tensor_bytes).context("tensor size exceeds usize")?;
        model
            .read_tensor_bytes(&tensor.name, 0, &mut source[offset..offset + length])
            .map_err(|error| anyhow::anyhow!(error))?;
        offset += length;
    }
    let source_hash = fnv1a(&source);
    let mut host = engine
        .allocate(MemoryType::PinnedHost, plan.total_bytes)
        .map_err(|error| anyhow::anyhow!(error))?;
    let mut device = engine
        .allocate(MemoryType::Device, plan.total_bytes)
        .map_err(|error| anyhow::anyhow!(error))?;
    let mut readback = engine
        .allocate(MemoryType::PinnedHost, plan.total_bytes)
        .map_err(|error| anyhow::anyhow!(error))?;
    host.write_host(0, &source)
        .map_err(|error| anyhow::anyhow!(error))?;
    engine
        .submit(
            &host,
            0,
            &device,
            0,
            plan.total_bytes,
            Direction::HostToDevice,
        )
        .map_err(|error| anyhow::anyhow!(error))?;
    let h2d = engine.wait().map_err(|error| anyhow::anyhow!(error))?;
    engine
        .submit(
            &device,
            0,
            &readback,
            0,
            plan.total_bytes,
            Direction::DeviceToHost,
        )
        .map_err(|error| anyhow::anyhow!(error))?;
    let d2h = engine.wait().map_err(|error| anyhow::anyhow!(error))?;
    let mut received = vec![0u8; total];
    readback
        .read_host(0, &mut received)
        .map_err(|error| anyhow::anyhow!(error))?;
    let readback_hash = fnv1a(&received);
    let integrity_ok = received == source;
    host.release().map_err(|error| anyhow::anyhow!(error))?;
    device.release().map_err(|error| anyhow::anyhow!(error))?;
    readback.release().map_err(|error| anyhow::anyhow!(error))?;
    let stats = engine.stats().map_err(|error| anyhow::anyhow!(error))?;
    let info = engine.info().map_err(|error| anyhow::anyhow!(error))?;
    let sampled_at = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .ok()
        .and_then(|duration| u64::try_from(duration.as_millis()).ok());
    let staging = ramforge_runtime::StagingObservation {
        schema_version: 1,
        state: if stats.in_flight_operations > 0 {
            ramforge_runtime::StagingState::InFlight
        } else {
            ramforge_runtime::StagingState::Idle
        },
        reason: "staging probe engine attached; transfer-only, not inference staging".to_string(),
        counters: Some(ramforge_runtime::StagingCounters {
            allocation_requests: stats.allocation_requests,
            allocation_successes: stats.allocation_successes,
            allocation_failures: stats.allocation_failures,
            released: stats.released,
            current_bytes: stats.current_bytes,
            high_water_bytes: stats.high_water_bytes,
            transfer_requests: stats.transfer_requests,
            transfer_completed: stats.transfer_completed,
            transfer_failed: stats.transfer_failed,
            transfer_bytes: stats.transfer_bytes,
            submit_ns: stats.submit_ns,
            wait_ns: stats.wait_ns,
            last_duration_ns: stats.last_duration_ns,
            total_duration_ns: stats.total_duration_ns,
            in_flight_operations: stats.in_flight_operations,
            cancellation_requests: stats.cancellation_requests,
        }),
        sampled_at_unix_ms: sampled_at,
        collection_sequence: 1,
    };
    let report = serde_json::json!({
        "schema_version": 1,
        "kind": "ramforge.staging_probe",
        "layer": plan.layer,
        "tensor_count": plan.tensors.len(),
        "bytes": plan.total_bytes,
        "source_hash": format!("{source_hash:016x}"),
        "readback_hash": format!("{readback_hash:016x}"),
        "integrity_ok": integrity_ok,
        "h2d": {
            "bytes": h2d.bytes,
            "submit_ns": h2d.submit_ns,
            "wait_ns": h2d.wait_ns,
            "duration_ns": h2d.duration_ns,
            "gbps": h2d.bandwidth_gbps(),
        },
        "d2h": {
            "bytes": d2h.bytes,
            "submit_ns": d2h.submit_ns,
            "wait_ns": d2h.wait_ns,
            "duration_ns": d2h.duration_ns,
            "gbps": d2h.bandwidth_gbps(),
        },
        "engine": {
            "device_index": info.device_index,
            "device_name": info.device_name(),
            "driver_version": info.driver_version,
        },
        "stats": {
            "allocation_requests": stats.allocation_requests,
            "allocation_successes": stats.allocation_successes,
            "allocation_failures": stats.allocation_failures,
            "released": stats.released,
            "current_bytes": stats.current_bytes,
            "high_water_bytes": stats.high_water_bytes,
            "transfer_requests": stats.transfer_requests,
            "transfer_completed": stats.transfer_completed,
            "transfer_failed": stats.transfer_failed,
            "transfer_bytes": stats.transfer_bytes,
            "submit_ns": stats.submit_ns,
            "wait_ns": stats.wait_ns,
            "in_flight_operations": stats.in_flight_operations,
        },
        "staging_observability": staging,
        "inference_consumed_staged_data": false,
        "note": "transfer and ownership prototype only; llama.cpp inference did not consume the staged bytes",
    });
    if json_output {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!(
            "layer={} tensors={} bytes={} integrity={}",
            plan.layer,
            plan.tensors.len(),
            plan.total_bytes,
            integrity_ok
        );
        println!(
            "H2D {:.2} GB/s, D2H {:.2} GB/s, source_hash={:016x}",
            h2d.bandwidth_gbps().unwrap_or(0.0),
            d2h.bandwidth_gbps().unwrap_or(0.0),
            source_hash
        );
        println!("inference_consumed_staged_data=false (transfer/ownership prototype)");
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_calibration(
    model_path: PathBuf,
    ram: String,
    context: u32,
    threads: usize,
    prompt: String,
    max_tokens: u32,
    no_repack: bool,
    no_prefetch: bool,
    json: bool,
    export: bool,
    output: Option<PathBuf>,
) -> anyhow::Result<()> {
    let ram_bytes = parse_memory_size(&ram).map_err(|error| anyhow::anyhow!(error))?;
    if context == 0 {
        return Err(anyhow::anyhow!("--context must be greater than zero"));
    }
    if threads == 0 {
        return Err(anyhow::anyhow!("--threads must be greater than zero"));
    }
    let model_set = discover_model_set(&model_path).map_err(|error| anyhow::anyhow!(error))?;
    let gguf = model_set.merged_model();
    let tokenizer = Tokenizer::from_gguf(&gguf).map_err(|error| anyhow::anyhow!(error))?;
    let tokens = tokenizer.encode(&prompt, true);
    if tokens.is_empty() {
        return Err(anyhow::anyhow!("prompt tokenization produced no tokens"));
    }
    let requirements = model_requirements(
        &gguf,
        ModelRequirementConfig {
            context_tokens: context,
            batch_tokens: 1,
            kv_bytes_per_element: 2,
        },
    );
    let primary_path = model_set.primary_path().to_path_buf();
    let mut recorder = LifecycleRecorder::new(Some(primary_path.clone()), Some(ram_bytes));
    recorder.record(LifecycleStage::Baseline);
    recorder.record(LifecycleStage::ModelInspected);

    let execution = ExecutionConfig {
        device: DeviceSelection::Cpu,
        cpu_thread_count: threads,
        context_length: Some(context),
        check_tensors: false,
    };
    let registry = DeviceRegistry::cpu_only();
    let mut model_options = ForgeCoreModelOptions {
        use_extra_bufts: !no_repack,
        ..ForgeCoreModelOptions::default()
    };
    if no_prefetch {
        model_options = model_options.with_no_prefetch();
    }
    let model = ForgeCoreModel::load_for_execution_with_options(
        &primary_path,
        execution,
        &registry,
        model_options,
    )
    .map_err(|error| anyhow::anyhow!(error))?;
    recorder.set_model_instance_id(
        model
            .lifetime_state()
            .map_err(|error| anyhow::anyhow!(error))?
            .instance_id,
    );
    recorder.record(LifecycleStage::ModelLoaded);

    let mut session = model
        .open_context(ForgeCoreContextOptions {
            n_ctx: Some(context),
            n_threads: threads,
            ..ForgeCoreContextOptions::default()
        })
        .map_err(|error| anyhow::anyhow!(error))?;
    recorder.set_context_id(
        session
            .lifetime_state()
            .map_err(|error| anyhow::anyhow!(error))?
            .context_id,
    );
    recorder.record(LifecycleStage::ContextCreated);
    let state_size = session.state_size().ok();
    let effective_context = session.context_length();
    let effective_batch = session.effective_batch_tokens();
    let effective_ubatch = session.effective_ubatch_tokens();
    let effective_sequences = session.effective_sequence_max();
    let effective_threads = session.effective_threads();
    let effective_threads_batch = session.effective_threads_batch();

    session
        .decode_tokens(&tokens, 0)
        .map_err(|error| anyhow::anyhow!(error))?;
    session.synchronize();
    recorder.record(LifecycleStage::PromptProcessed);
    let mut position =
        u32::try_from(tokens.len()).map_err(|_| anyhow::anyhow!("prompt too long"))?;
    let decode_token = *tokens.last().unwrap_or(&0);
    for _ in 0..max_tokens {
        session
            .decode_tokens(&[decode_token], position)
            .map_err(|error| anyhow::anyhow!(error))?;
        session.synchronize();
        position = position.saturating_add(1);
    }
    recorder.record(LifecycleStage::DecodeSteady);
    drop(session);
    recorder.clear_context_id();
    recorder.record(LifecycleStage::ContextDestroyed);
    drop(model);
    recorder.record(LifecycleStage::ModelUnloaded);
    recorder.record(LifecycleStage::Final);

    let machine = collect_machine_profile(&MachineProfileConfig {
        model_path: Some(primary_path.clone()),
        ram_budget_bytes: Some(ram_bytes),
        cpu: CpuRuntimeSettings {
            selected_threads: Some(u32::try_from(threads).unwrap_or(u32::MAX)),
            user_thread_limit: None,
        },
        ..MachineProfileConfig::default()
    });
    machine.validate().map_err(|error| anyhow::anyhow!(error))?;
    let attribution = build_attribution(recorder.snapshots(), &requirements);
    let runtime = RuntimeConfiguration {
        backend: "cpu".to_string(),
        device_id: Some("cpu".to_string()),
        load_mode: Some(
            if no_prefetch {
                "mmap-no-prefetch"
            } else {
                "mmap"
            }
            .to_string(),
        ),
        weight_repacking: Some(if no_repack { "disabled" } else { "enabled" }.to_string()),
        requested_context_tokens: Some(context),
        effective_context_tokens: Some(effective_context),
        requested_batch_tokens: Some(1),
        effective_batch_tokens: Some(effective_batch),
        effective_ubatch_tokens: Some(effective_ubatch),
        effective_sequence_max: Some(effective_sequences),
        effective_threads: Some(effective_threads),
        effective_threads_batch: Some(effective_threads_batch),
        kv_type_k: "f16".to_string(),
        kv_type_v: "f16".to_string(),
        kv_type_source: KV_TYPE_SOURCE_ADAPTER_DEFAULT.to_string(),
        state_serialization_size_bytes: state_size,
        native_contract_version: Some(ForgeCoreModel::native_contract_version()),
    };
    let calibration = build_calibration(
        &machine,
        &requirements,
        runtime,
        recorder.snapshots().to_vec(),
        attribution,
    );
    calibration
        .validate()
        .map_err(|error| anyhow::anyhow!(error))?;
    let calibration = if export {
        calibration.redacted()
    } else {
        calibration
    };
    let json_value = calibration
        .to_json()
        .map_err(|error| anyhow::anyhow!(error))?;
    if let Some(path) = output {
        std::fs::write(&path, serde_json::to_string_pretty(&json_value)?)?;
        eprintln!("wrote calibration to {}", path.display());
    }
    if json {
        println!("{}", serde_json::to_string_pretty(&json_value)?);
        return Ok(());
    }
    println!(
        "Calibration schema {}: {} snapshots, model {}",
        calibration.schema_version,
        calibration.snapshots.len(),
        calibration.model.name.as_deref().unwrap_or("unknown")
    );
    println!(
        "Model load RSS delta: {:?} bytes",
        calibration.deltas.model_load_rss_bytes
    );
    println!(
        "Context create RSS delta: {:?} bytes",
        calibration.deltas.context_create_rss_bytes
    );
    println!(
        "Prompt RSS delta: {:?} bytes; decode RSS delta: {:?} bytes",
        calibration.deltas.prompt_rss_bytes, calibration.deltas.decode_rss_bytes
    );
    println!(
        "Predicted tensor bytes: {:?}; KV estimate: {:?}",
        calibration.predicted.tensor_payload_bytes.bytes,
        calibration.predicted.kv_cache_bytes.bytes
    );
    println!(
        "Effective context/batch/ubatch: {effective_context}/{effective_batch}/{effective_ubatch}"
    );
    for comparison in &calibration.comparisons {
        println!(
            "Comparison {}: valid={} predicted={:?} observed={:?} delta={:?}",
            comparison.label,
            comparison.valid,
            comparison.predicted.bytes,
            comparison.observed.value,
            comparison.absolute_difference
        );
    }
    println!("{}", calibration.attribution.note);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_machine(
    model_path: Option<PathBuf>,
    json_output: bool,
    export: bool,
    storage_paths: Vec<PathBuf>,
    ram: Option<String>,
    calibration: Option<PathBuf>,
    context: u32,
    batch: u32,
    threads: u32,
    no_prefetch: bool,
    no_repack: bool,
    ubatch: u32,
    sequences: u32,
    benchmark_storage: bool,
    benchmark_size: &str,
    benchmark_block: &str,
    benchmark_runs: u32,
) -> anyhow::Result<()> {
    let model_set = model_path
        .as_ref()
        .map(discover_model_set)
        .transpose()
        .map_err(|error| anyhow::anyhow!(error))?;
    let model = model_set.as_ref().map(|set| set.merged_model());
    let mut storage_paths = storage_paths;
    if storage_paths.is_empty() {
        if let Some(model) = &model {
            if let Some(parent) = model.path.parent() {
                storage_paths.push(parent.to_path_buf());
            }
        } else {
            storage_paths.push(std::env::current_dir()?);
        }
    }
    let ram_bytes = ram
        .as_deref()
        .map(parse_memory_size)
        .transpose()
        .map_err(|error| anyhow::anyhow!("invalid --ram: {error}"))?;
    let benchmark_bytes = parse_memory_size(benchmark_size)
        .map_err(|error| anyhow::anyhow!("invalid --benchmark-size: {error}"))?;
    let benchmark_block_bytes = parse_memory_size(benchmark_block)
        .map_err(|error| anyhow::anyhow!("invalid --benchmark-block: {error}"))?;
    let available_threads = std::thread::available_parallelism()
        .map(|value| value.get() as u32)
        .unwrap_or(1);
    let selected_threads = if threads == 0 {
        available_threads
    } else {
        threads
    };
    let config = MachineProfileConfig {
        model_path: model.as_ref().map(|model| model.path.clone()),
        storage_paths,
        cpu: CpuRuntimeSettings {
            selected_threads: Some(selected_threads),
            user_thread_limit: None,
        },
        ram_budget_bytes: ram_bytes,
        include_storage_benchmark: benchmark_storage,
        storage_benchmark: StorageBenchmarkConfig {
            file_size_bytes: benchmark_bytes,
            block_size_bytes: usize::try_from(benchmark_block_bytes)
                .map_err(|_| anyhow::anyhow!("benchmark block size exceeds usize"))?,
            runs: benchmark_runs,
        },
    };
    let profile = collect_machine_profile(&config);
    profile.validate().map_err(|error| anyhow::anyhow!(error))?;
    let requirements = model.as_ref().map(|model| {
        model_requirements(
            model,
            ModelRequirementConfig {
                context_tokens: context,
                batch_tokens: batch,
                kv_bytes_per_element: 2,
            },
        )
    });
    let plans = requirements.as_ref().map(|requirements| {
        candidate_plans(
            &profile,
            requirements,
            CandidateRequest {
                context_tokens: context,
                batch_tokens: batch,
                ram_budget_bytes: ram_bytes,
                vram_budget_bytes: None,
                selected_threads: Some(selected_threads),
            },
        )
    });
    let calibration_record = if let Some(path) = calibration.as_ref() {
        let bytes = std::fs::read(path)?;
        let value = serde_json::from_slice(&bytes)?;
        Some(RuntimeCalibration::from_json(value).map_err(|error| anyhow::anyhow!(error))?)
    } else {
        None
    };
    let pressure_class = profile
        .memory
        .pressure
        .as_ref()
        .map(|pressure| {
            let some = pressure.some_avg10.unwrap_or(0);
            if some <= 100 {
                "low"
            } else if some <= 500 {
                "elevated"
            } else {
                "high"
            }
        })
        .unwrap_or("unknown")
        .to_string();
    let current_observation = ObservationConditions {
        cache_condition: "warm-uncontrolled".to_string(),
        cache_condition_known: true,
        cgroup_limit_bytes: profile.memory.cgroup.limit_bytes.clone(),
        pressure_class,
        baseline_rss_bytes: Observed::unavailable("not captured at plan time", 0),
        snapshot_count: 0,
        missing_stages: Vec::new(),
        measurement_complete: true,
    };
    let now_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .ok()
        .and_then(|duration| u64::try_from(duration.as_millis()).ok());
    let mut compatibilities = Vec::new();
    let mut plan_evidence = Vec::new();
    if let (Some(calibration_record), Some(requirements), Some(plans)) = (
        calibration_record.as_ref(),
        requirements.as_ref(),
        plans.as_ref(),
    ) {
        for plan in plans {
            let target_runtime = RuntimeConfiguration {
                backend: match plan.backend {
                    ramforge_runtime::PlanBackend::Cpu => "cpu".to_string(),
                    ramforge_runtime::PlanBackend::Gpu => "gpu".to_string(),
                },
                device_id: plan.device_id.clone().or_else(|| Some("cpu".to_string())),
                load_mode: Some(
                    if no_prefetch {
                        "mmap-no-prefetch"
                    } else {
                        "mmap"
                    }
                    .to_string(),
                ),
                weight_repacking: Some(if no_repack { "disabled" } else { "enabled" }.to_string()),
                requested_context_tokens: Some(plan.context_tokens),
                effective_context_tokens: Some(plan.context_tokens),
                requested_batch_tokens: Some(plan.batch_tokens),
                effective_batch_tokens: Some(plan.context_tokens),
                effective_ubatch_tokens: Some(if ubatch == 0 {
                    plan.context_tokens
                } else {
                    ubatch
                }),
                effective_sequence_max: Some(sequences),
                effective_threads: Some(plan.cpu_threads),
                effective_threads_batch: Some(plan.cpu_threads),
                kv_type_k: "f16".to_string(),
                kv_type_v: "f16".to_string(),
                kv_type_source: KV_TYPE_SOURCE_ADAPTER_DEFAULT.to_string(),
                state_serialization_size_bytes: None,
                native_contract_version: Some(ForgeCoreModel::native_contract_version()),
            };
            let target = CompatibilityTarget {
                machine: profile.clone(),
                requirements: requirements.clone(),
                runtime: target_runtime,
                observation: current_observation.clone(),
                now_unix_ms: now_ms,
            };
            let (evidence, compatibility) = calibration_record.evidence_for(&target);
            compatibilities.push((plan.id.clone(), compatibility));
            plan_evidence.push(Some(evidence));
        }
    }
    let comparison = plans.as_ref().and_then(|plans| {
        requirements.as_ref().map(|requirements| {
            if calibration_record.is_some() {
                compare_plans_with_evidence(&profile, requirements, plans, &plan_evidence)
            } else {
                compare_plans(&profile, requirements, plans)
            }
        })
    });
    if json_output {
        let exported = if export {
            profile.redacted()
        } else {
            profile.clone()
        };
        let mut report = serde_json::json!({
            "schema_version": 1,
            "kind": "ramforge.machine_profile",
            "profile": exported.to_json().map_err(|error| anyhow::anyhow!(error))?,
        });
        if let Some(requirements) = &requirements {
            report["model_requirements"] = requirements
                .to_json()
                .map_err(|error| anyhow::anyhow!(error))?;
        }
        if let Some(plans) = &plans {
            report["candidate_plans"] =
                serde_json::to_value(plans).map_err(|error| anyhow::anyhow!(error))?;
        }
        if let Some(comparison) = &comparison {
            report["plan_comparison"] = comparison
                .to_json()
                .map_err(|error| anyhow::anyhow!(error))?;
        }
        let gpu_selectable = profile
            .devices
            .iter()
            .any(|device| device.kind != "cpu" && device.selectable);
        report["execution_readiness"] = serde_json::json!({
            "cpu_execution": true,
            "gpu_execution": gpu_selectable,
            "gpu_execution_reason": if gpu_selectable {
                "a registered GPU device is selectable; effective placement is verified after load"
            } else {
                "no selectable GPU device is registered in this process"
            },
            "selected_device": "cpu",
            "gpu_offload_available": profile.backend_inventory.gpu_offload_available,
            "registered_backends": profile.backend_inventory.registered,
            "gpu_devices": profile
                .devices
                .iter()
                .filter(|device| device.kind != "cpu")
                .collect::<Vec<_>>(),
            "notes": profile.backend_inventory.notes,
        });
        report["memory_hierarchy"] = build_memory_hierarchy(&profile)
            .to_json()
            .map_err(|error| anyhow::anyhow!(error))?;
        if let (Some(requirements), Some(plans)) = (&requirements, &plans) {
            let model_label = model
                .as_ref()
                .map(|model| model.path.to_string_lossy().to_string())
                .unwrap_or_default();
            let hierarchy = plans
                .iter()
                .map(|candidate| {
                    let (load_mode, no_repack, mut notes) = match candidate.mapping {
                        ramforge_runtime::MappingStrategy::FileBacked => ("mmap", true, Vec::new()),
                        ramforge_runtime::MappingStrategy::ResidentWeights => {
                            ("mmap", false, Vec::new())
                        }
                        ramforge_runtime::MappingStrategy::Streaming => (
                            "mmap",
                            true,
                            vec![
                                "candidate requests streaming; the pinned native backend has no controlled staging API, so execution is not verified"
                                    .to_string(),
                            ],
                        ),
                    };
                    if candidate.backend == ramforge_runtime::PlanBackend::Gpu {
                        notes.push(
                            "candidate requests a GPU backend; this build has no GPU backend and the operational adapter applies CPU only"
                                .to_string(),
                        );
                    }
                    let runtime_plan = RuntimePlan::resolve(
                        &profile,
                        requirements,
                        &model_label,
                        RuntimeProfileKind::Custom,
                        &ramforge_runtime::CustomRuntimeRequest {
                            context_tokens: Some(candidate.context_tokens),
                            batch_tokens: Some(candidate.batch_tokens),
                            threads: Some(candidate.cpu_threads),
                            load_mode: Some(load_mode.to_string()),
                            no_repack: Some(no_repack),
                            device: None,
                            gpu_layers: None,
                        },
                    );
                    match runtime_plan {
                        Ok(runtime_plan) => {
                            let mut feasibility = evaluate_hierarchy_feasibility(
                                &profile,
                                requirements,
                                &runtime_plan,
                            );
                            if candidate.mapping == ramforge_runtime::MappingStrategy::Streaming {
                                feasibility.status = ramforge_runtime::Feasibility::Unknown;
                                feasibility.reasons.push(
                                    "streaming is advisory; no native staging path is enabled"
                                        .to_string(),
                                );
                            }
                            if candidate.backend == ramforge_runtime::PlanBackend::Gpu {
                                feasibility.status = ramforge_runtime::Feasibility::Unknown;
                                feasibility
                                    .reasons
                                    .push("GPU backend is unavailable in this build".to_string());
                            }
                            let mut placement = build_placement_model(requirements, &runtime_plan);
                            if candidate.mapping == ramforge_runtime::MappingStrategy::Streaming {
                                for component in &mut placement.components {
                                    if component.component == "model_weights" {
                                        component.placement =
                                            ramforge_runtime::PlacementState::Unknown;
                                        component.confirmed = false;
                                        component.evidence = "no native controlled streaming path"
                                            .to_string();
                                    }
                                }
                            }
                            serde_json::json!({
                                "plan_id": candidate.id,
                                "requested": {
                                    "profile": candidate.profile,
                                    "backend": candidate.backend,
                                    "device_id": candidate.device_id,
                                    "mapping": candidate.mapping,
                                    "cpu_threads": candidate.cpu_threads,
                                    "context_tokens": candidate.context_tokens,
                                    "batch_tokens": candidate.batch_tokens,
                                },
                                "placement": placement,
                                "feasibility": feasibility,
                                "notes": notes,
                            })
                        }
                        Err(error) => serde_json::json!({
                            "plan_id": candidate.id,
                            "error": error,
                        }),
                    }
                })
                .collect::<Vec<_>>();
            report["plan_hierarchy"] = serde_json::json!(hierarchy);
        }
        if !compatibilities.is_empty() {
            report["calibration_compatibility"] = serde_json::json!(compatibilities
                .iter()
                .map(|(id, compatibility)| serde_json::json!({
                    "plan_id": id,
                    "result": compatibility,
                }))
                .collect::<Vec<_>>());
        }
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }
    println!(
        "CPU: {} logical, {} available, {} selected",
        profile
            .cpu
            .hardware_logical_cpus
            .as_ref()
            .map(u32::to_string)
            .unwrap_or_else(|| "unknown".to_string()),
        profile
            .cpu
            .available_threads
            .as_ref()
            .map(u32::to_string)
            .unwrap_or_else(|| "unknown".to_string()),
        selected_threads
    );
    if let Some(model) = profile.cpu.model.as_ref() {
        println!("CPU model: {model}");
    }
    println!(
        "RAM: total={} available={} budget={}",
        profile
            .memory
            .physical_total_bytes
            .as_ref()
            .map(u64::to_string)
            .unwrap_or_else(|| "unknown".to_string()),
        profile
            .memory
            .os_available_bytes
            .as_ref()
            .map(u64::to_string)
            .unwrap_or_else(|| "unknown".to_string()),
        ram_bytes
            .map(|value| value.to_string())
            .unwrap_or_else(|| "none".to_string())
    );
    for storage in &profile.storage {
        println!(
            "Storage: fs={} kind={:?} capacity={} available={} cache={}",
            storage
                .filesystem
                .as_ref()
                .map(String::as_str)
                .unwrap_or("unknown"),
            storage
                .storage_kind
                .as_ref()
                .map(|kind| format!("{kind:?}"))
                .unwrap_or_else(|| "unknown".to_string()),
            storage
                .capacity_bytes
                .as_ref()
                .map(u64::to_string)
                .unwrap_or_else(|| "unknown".to_string()),
            storage
                .available_bytes
                .as_ref()
                .map(u64::to_string)
                .unwrap_or_else(|| "unknown".to_string()),
            storage
                .benchmark
                .as_ref()
                .map(|benchmark| benchmark.cache_condition.as_str())
                .unwrap_or("unmeasured")
        );
    }
    println!("Devices: {}", profile.devices.len());
    if let Some(comparison) = comparison {
        for evaluation in &comparison.evaluations {
            println!(
                "Plan {}: {:?} (RAM {:?}, VRAM {:?})",
                evaluation.plan_id,
                evaluation.feasibility,
                evaluation.estimated_ram.bytes,
                evaluation.estimated_vram.bytes
            );
        }
        for (plan_id, compatibility) in &compatibilities {
            println!(
                "Calibration {}: {:?} ({:?}) {}",
                plan_id,
                compatibility.classification,
                compatibility.evidence_use,
                compatibility.reasons.join("; ")
            );
        }
        println!("{}", comparison.note);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_residency_plan(
    model_path: PathBuf,
    ram_str: Option<String>,
    context: u32,
    threads: u32,
    gpu_layers: u32,
    draft_model: Option<PathBuf>,
    json_output: bool,
) -> anyhow::Result<()> {
    let ram_bytes = ram_str
        .as_deref()
        .map(parse_memory_size)
        .transpose()
        .map_err(|error| anyhow::anyhow!("invalid --ram: {error}"))?;
    let model_set = discover_model_set(&model_path).map_err(|error| anyhow::anyhow!(error))?;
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
        model_path: Some(model_path.clone()),
        ram_budget_bytes: ram_bytes,
        cpu: CpuRuntimeSettings {
            selected_threads: Some(threads),
            user_thread_limit: None,
        },
        ..MachineProfileConfig::default()
    });
    let plan = RuntimePlan::resolve_with_context(
        &machine,
        &requirements,
        model_path.to_string_lossy().as_ref(),
        RuntimeProfileKind::MaximumPerformance,
        &ramforge_runtime::CustomRuntimeRequest {
            context_tokens: Some(context),
            batch_tokens: None,
            threads: Some(threads),
            load_mode: Some("mmap".to_string()),
            no_repack: Some(false),
            device: if gpu_layers > 0 {
                None
            } else {
                Some("cpu".to_string())
            },
            gpu_layers: Some(gpu_layers),
        },
        &ramforge_runtime::ContextConfig::default(),
    )
    .map_err(|error| anyhow::anyhow!(error))?;
    let draft_bytes = draft_model
        .as_ref()
        .and_then(|path| std::fs::metadata(path).ok())
        .map(|metadata| metadata.len());
    let measured_bps = machine
        .storage
        .first()
        .and_then(|storage| storage.benchmark.as_ref())
        .map(|benchmark| benchmark.median_bytes_per_second);
    let residency = ramforge_runtime::plan_residency(
        &machine,
        &requirements,
        &plan,
        draft_bytes,
        measured_bps,
    );
    if json_output {
        println!("{}", serde_json::to_string_pretty(&residency)?);
    } else {
        println!("model={}", residency.model_path);
        println!(
            "admission={:?} storage_tier={:?} gpu_layers={}",
            residency.admission, residency.storage_tier, residency.gpu_layers
        );
        if let (Some(required), Some(available)) = (
            residency.host_required_bytes,
            residency.host_available_bytes,
        ) {
            println!("host_required={required} host_available={available}");
        }
        if let (Some(required), Some(available)) = (
            residency.vram_required_bytes,
            residency.vram_available_bytes,
        ) {
            println!("vram_required={required} vram_available={available}");
        }
        if let Some(bytes) = residency.per_forward_storage_read_bytes {
            println!(
                "per_forward_storage_read_bytes={bytes} estimated_read_ms={} origin={}",
                residency
                    .estimated_forward_read_ns
                    .map(|ns| ns / 1_000_000)
                    .unwrap_or(0),
                residency.read_estimate_origin
            );
        }
        for tier in &residency.tiers {
            println!(
                "tier={:?} device={:?} assigned={} available={:?} state={:?}",
                tier.tier, tier.device, tier.assigned_bytes, tier.available_bytes, tier.data_state
            );
        }
        for assumption in &residency.assumptions {
            println!("assumption: {assumption}");
        }
        for unknown in &residency.unknowns {
            println!("unknown: {unknown}");
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_recommend(
    model_path: PathBuf,
    ram_str: Option<String>,
    context: u32,
    context_args: ContextArgs,
    draft_model: Option<PathBuf>,
    draft_tokens: u32,
    performance_profile: Option<PathBuf>,
    json_output: bool,
) -> anyhow::Result<()> {
    let ram_bytes = ram_str
        .as_deref()
        .map(parse_memory_size)
        .transpose()
        .map_err(|error| anyhow::anyhow!("invalid --ram: {error}"))?;
    let context_config = context_args.config()?;
    let threads = resolve_thread_count(context_args.threads)?;
    let model_set = discover_model_set(&model_path).map_err(|error| anyhow::anyhow!(error))?;
    let gguf = model_set.merged_model();
    let profile = ramforge_runtime::model_profile(&gguf);
    let mut requirements = model_requirements(
        &gguf,
        ModelRequirementConfig {
            context_tokens: context,
            batch_tokens: context_config.batch_tokens.unwrap_or(64),
            kv_bytes_per_element: 2,
        },
    );
    if let Err(error) = requirements.apply_kv_cache_types(
        context_config.kv_type_k.unwrap_or_default(),
        context_config.kv_type_v.unwrap_or_default(),
    ) {
        eprintln!("Warning: KV accounting unavailable: {error}");
    }
    let machine = collect_machine_profile(&MachineProfileConfig {
        model_path: Some(model_path.clone()),
        ram_budget_bytes: ram_bytes,
        cpu: CpuRuntimeSettings {
            selected_threads: Some(threads),
            user_thread_limit: None,
        },
        ..MachineProfileConfig::default()
    });
    let plan = RuntimePlan::resolve_with_context(
        &machine,
        &requirements,
        model_path.to_string_lossy().as_ref(),
        RuntimeProfileKind::MaximumPerformance,
        &ramforge_runtime::CustomRuntimeRequest {
            context_tokens: Some(context),
            batch_tokens: context_config.batch_tokens,
            threads: Some(threads),
            load_mode: Some("mmap".to_string()),
            no_repack: Some(false),
            device: Some("cpu".to_string()),
            gpu_layers: Some(0),
        },
        &context_config,
    )
    .map_err(|error| anyhow::anyhow!(error))?;
    let residency = "auto".to_string();
    let mut workload = ramforge_runtime::workload_from_plan(
        &plan,
        residency,
        draft_model.as_ref().map(|_| draft_tokens),
        None,
        ram_bytes,
    );
    let mut draft_compatible = None;
    let mut draft_bytes = None;
    if let Some(draft_path) = draft_model.as_ref() {
        let draft_set = discover_model_set(draft_path).map_err(|error| anyhow::anyhow!(error))?;
        let draft_gguf = draft_set.merged_model();
        let compatible = ramforge_runtime::draft_vocabulary_compatible(&draft_gguf, &gguf).is_ok();
        draft_compatible = Some(compatible);
        draft_bytes = Some(draft_gguf.file_size);
        workload.draft_model_fingerprint = ramforge_runtime::model_profile(&draft_gguf).fingerprint;
    }
    let hardware = ramforge_runtime::hardware_profile(&machine);
    let measured = if let Some(path) = performance_profile.as_ref() {
        let store = ramforge_runtime::PerformanceProfileStore::load(path)
            .map_err(|error| anyhow::anyhow!(error))?;
        store
            .best_for_model_hardware(profile.fingerprint.as_deref(), &hardware.fingerprint)
            .cloned()
    } else {
        None
    };
    let recommendation = ramforge_runtime::recommend(
        &profile,
        &hardware,
        &workload,
        draft_compatible,
        measured.as_ref(),
    );
    let environment = ramforge_runtime::ExecutionEnvironment::collect(&machine);
    let mut budget_workload = workload.clone();
    budget_workload.gpu_layers = recommendation.placement.gpu_layers;
    budget_workload.residency = if recommendation.residency.stage_layers {
        "staged".to_string()
    } else {
        "off".to_string()
    };
    let budget = ramforge_runtime::assess_budget(
        &profile,
        &hardware,
        &budget_workload,
        Some(&requirements),
        draft_bytes,
    );
    let mut compatibility_request =
        ramforge_runtime::CompatibilityRequest::from_workload(&budget_workload, draft_compatible);
    compatibility_request.speculative = recommendation.speculative.recommended;
    let compatibility = ramforge_runtime::resolve_compatibility_with_evidence(
        &profile,
        &hardware,
        &budget_workload,
        &compatibility_request,
        measured.as_ref(),
    );
    if json_output {
        let output = serde_json::json!({
            "model_profile": profile,
            "hardware_profile": hardware,
            "execution_environment": environment,
            "workload_profile": workload,
            "resource_budget": budget,
            "compatibility": compatibility,
            "recommendation": recommendation,
        });
        println!("{}", serde_json::to_string_pretty(&output)?);
    } else {
        println!(
            "Model: {} ({:?}, {:?}), parameters={:?}, file={}",
            profile.architecture.as_deref().unwrap_or("unknown"),
            profile.kind,
            profile.quantization,
            profile.parameters,
            format_bytes(profile.file_bytes)
        );
        println!(
            "Hardware: {:?} {}C/{}T, RAM={}, GPUs={}",
            hardware.cpu_model,
            hardware.physical_cores.unwrap_or(0),
            hardware.logical_cpus.unwrap_or(0),
            hardware
                .total_ram_bytes
                .map(format_bytes)
                .unwrap_or_else(|| "unknown".to_string()),
            hardware.gpus.len()
        );
        println!(
            "Placement: {} ({} GPU layers) — {}",
            recommendation.placement.mode,
            recommendation.placement.gpu_layers,
            recommendation.placement.reason
        );
        println!(
            "Residency: stage_layers={} budget={:?} — {}",
            recommendation.residency.stage_layers,
            recommendation.residency.budget_bytes.map(format_bytes),
            recommendation.residency.reason
        );
        println!(
            "Speculative: compatible={} recommended={} K={} — {}",
            recommendation.speculative.draft_compatible,
            recommendation.speculative.recommended,
            recommendation.speculative.draft_tokens,
            recommendation.speculative.reason
        );
        if let Some(measured) = recommendation.measured_best.as_ref() {
            println!(
                "Measured best: {:.4} tok/s decode={:?} acceptance={:?} condition={}",
                measured.generation_tokens_per_second,
                measured.decode_tokens_per_second,
                measured.acceptance_rate_bps,
                measured.condition
            );
        }
        println!(
            "Budget: {} (advisory, enforced={}); host_required={:?} vram_required={:?}",
            budget.admission.label(),
            budget.enforceable,
            budget.host_required_bytes,
            budget.vram_required_bytes
        );
        println!("Compatibility: {}", compatibility.overall.label());
        println!(
            "Environment: ramforge={} native_contract={} driver={:?}",
            environment.ramforge_version,
            environment.native_contract_version,
            environment.gpu_driver_version
        );
        println!("Evidence: {}", recommendation.evidence_quality);
        for note in &recommendation.notes {
            println!("  note: {note}");
        }
    }
    Ok(())
}

struct AdaptiveInputs {
    gguf: GgufModel,
    shard_paths: Vec<PathBuf>,
    model: ramforge_runtime::ModelProfile,
    machine: ramforge_runtime::MachineProfile,
    hardware: ramforge_runtime::HardwareProfile,
    environment: ramforge_runtime::ExecutionEnvironment,
    requirements: ramforge_runtime::model_requirements::ModelRequirements,
    ram_budget_bytes: Option<u64>,
    draft_path: Option<PathBuf>,
    draft_fingerprint: Option<String>,
    draft_bytes: Option<u64>,
    draft_compatible: Option<bool>,
}

#[allow(clippy::too_many_arguments)]
fn collect_adaptive_inputs(
    model_path: &PathBuf,
    ram_budget_bytes: Option<u64>,
    context: u32,
    batch_tokens: u32,
    threads: u32,
    context_config: &ramforge_runtime::ContextConfig,
    draft_model: Option<&PathBuf>,
) -> anyhow::Result<AdaptiveInputs> {
    let model_set = discover_model_set(model_path).map_err(|error| anyhow::anyhow!(error))?;
    let shard_paths: Vec<PathBuf> = model_set.shards.iter().map(|shard| shard.path.clone()).collect();
    let gguf = model_set.merged_model();
    let model = ramforge_runtime::model_profile(&gguf);
    let machine = collect_machine_profile(&MachineProfileConfig {
        model_path: Some(model_path.clone()),
        ram_budget_bytes,
        cpu: CpuRuntimeSettings {
            selected_threads: Some(threads),
            user_thread_limit: None,
        },
        ..MachineProfileConfig::default()
    });
    let hardware = ramforge_runtime::hardware_profile(&machine);
    let environment = ramforge_runtime::ExecutionEnvironment::collect(&machine);
    let mut requirements = model_requirements(
        &gguf,
        ModelRequirementConfig {
            context_tokens: context,
            batch_tokens,
            kv_bytes_per_element: 2,
        },
    );
    if let Err(error) = requirements.apply_kv_cache_types(
        context_config.kv_type_k.unwrap_or_default(),
        context_config.kv_type_v.unwrap_or_default(),
    ) {
        eprintln!("Warning: KV accounting unavailable: {error}");
    }
    let mut draft_path = None;
    let mut draft_fingerprint = None;
    let mut draft_bytes = None;
    let mut draft_compatible = None;
    if let Some(path) = draft_model {
        let draft_set = discover_model_set(path).map_err(|error| anyhow::anyhow!(error))?;
        let draft_gguf = draft_set.merged_model();
        let draft_profile = ramforge_runtime::model_profile(&draft_gguf);
        draft_path = Some(path.clone());
        draft_fingerprint = draft_profile.fingerprint;
        draft_bytes = Some(draft_gguf.file_size);
        draft_compatible =
            Some(ramforge_runtime::draft_vocabulary_compatible(&draft_gguf, &gguf).is_ok());
    }
    Ok(AdaptiveInputs {
        gguf,
        shard_paths,
        model,
        machine,
        hardware,
        environment,
        requirements,
        ram_budget_bytes,
        draft_path,
        draft_fingerprint,
        draft_bytes,
        draft_compatible,
    })
}

fn adaptive_requirements_for_strategy(
    inputs: &AdaptiveInputs,
    strategy: &ramforge_runtime::AdaptiveStrategy,
) -> anyhow::Result<(
    ramforge_runtime::model_requirements::ModelRequirements,
    Vec<String>,
)> {
    let mut notes = Vec::new();
    let mut requirements = model_requirements(
        &inputs.gguf,
        ModelRequirementConfig {
            context_tokens: strategy.context_tokens,
            batch_tokens: strategy.batch_tokens,
            kv_bytes_per_element: 2,
        },
    );
    let kv_type_k = ramforge_runtime::KvCacheType::parse(&strategy.kv_type_k)
        .map_err(|error| anyhow::anyhow!(error))?;
    let kv_type_v = ramforge_runtime::KvCacheType::parse(&strategy.kv_type_v)
        .map_err(|error| anyhow::anyhow!(error))?;
    if let Err(error) = requirements.apply_kv_cache_types(kv_type_k, kv_type_v) {
        notes.push(format!(
            "KV accounting unavailable for this candidate; retaining metadata estimates: {error}"
        ));
    }
    Ok((requirements, notes))
}

fn adaptive_context_config(
    base: &ramforge_runtime::ContextConfig,
    strategy: &ramforge_runtime::AdaptiveStrategy,
) -> anyhow::Result<ramforge_runtime::ContextConfig> {
    let mut config = base.clone();
    config.kv_type_k = Some(
        ramforge_runtime::KvCacheType::parse(&strategy.kv_type_k)
            .map_err(|error| anyhow::anyhow!(error))?,
    );
    config.kv_type_v = Some(
        ramforge_runtime::KvCacheType::parse(&strategy.kv_type_v)
            .map_err(|error| anyhow::anyhow!(error))?,
    );
    config.batch_tokens = Some(strategy.batch_tokens);
    config.ubatch_tokens = Some(strategy.ubatch_tokens);
    config.validate().map_err(|error| anyhow::anyhow!(error))?;
    Ok(config)
}

#[allow(clippy::too_many_arguments)]
fn execute_adaptive_strategy(
    inputs: &AdaptiveInputs,
    strategy: &ramforge_runtime::AdaptiveStrategy,
    base_context_config: &ramforge_runtime::ContextConfig,
    prompt: &str,
    max_tokens: u32,
    runs: u32,
    warmup: u32,
) -> anyhow::Result<(ramforge_runtime::BenchmarkReport, Vec<String>)> {
    let (requirements, notes) = adaptive_requirements_for_strategy(inputs, strategy)?;
    let context_config = adaptive_context_config(base_context_config, strategy)?;
    let device = if strategy.gpu_layers == 0 {
        "cpu".to_string()
    } else {
        strategy.device_id.clone()
    };
    let model_path = inputs.model.path.clone().unwrap_or_default();
    let plan = RuntimePlan::resolve_with_context(
        &inputs.machine,
        &requirements,
        model_path.as_str(),
        RuntimeProfileKind::MaximumPerformance,
        &ramforge_runtime::CustomRuntimeRequest {
            context_tokens: Some(strategy.context_tokens),
            batch_tokens: Some(strategy.batch_tokens),
            threads: Some(strategy.threads),
            load_mode: Some(strategy.load_mode.clone()),
            no_repack: Some(strategy.no_repack),
            device: Some(device),
            gpu_layers: Some(strategy.gpu_layers),
        },
        &context_config,
    )
    .map_err(|error| anyhow::anyhow!(error))?;
    let report = run_benchmark(
        plan,
        BenchmarkConfig {
            runs,
            warmup_runs: warmup,
            prompt: prompt.to_string(),
            max_tokens,
            staged_layers: strategy.staged_layers.clone(),
            staged_budget_bytes: strategy.staged_budget_bytes,
            staged_auto: strategy.staged_auto && strategy.residency != "off",
            staged_margin_bytes: ramforge_runtime::DEFAULT_STAGING_SAFETY_MARGIN_BYTES,
            selection_policy: ramforge_runtime::SelectionPolicy::Ascending,
            host_staging_mode: ramforge_runtime::HostStagingMode::Copy,
            read_batching: ramforge_runtime::ReadBatching::Coalesced,
            pinned_pool_bytes: 0,
            storage_concurrency: 1,
            storage_max_outstanding_bytes: 0,
            draft_model: strategy.draft_model_path.as_ref().map(PathBuf::from),
            draft_tokens: strategy.draft_tokens.unwrap_or(0),
            draft_threads: 0,
            adaptive_draft_tokens: strategy.adaptive_draft,
            min_draft_tokens: strategy.min_draft_tokens.max(1),
            prefix_reuse: false,
            multi_device_ids: Vec::new(),
            tensor_split: None,
            split_mode: "layer".to_string(),
        },
    )
    .map_err(|error| anyhow::anyhow!(error))?;
    Ok((report, notes))
}

fn adaptive_residency_label(strategy: &ramforge_runtime::AdaptiveStrategy) -> &str {
    if strategy.residency == "staged" || (strategy.staged_auto && strategy.residency != "off") {
        "staged"
    } else {
        strategy.residency.as_str()
    }
}

fn persist_adaptive_measurement(
    path: &std::path::Path,
    inputs: &AdaptiveInputs,
    strategy: &ramforge_runtime::AdaptiveStrategy,
    report: &ramforge_runtime::BenchmarkReport,
    quality: Option<&ramforge_runtime::intelligence::QualityReport>,
) -> anyhow::Result<()> {
    let mut workload = ramforge_runtime::workload_from_plan(
        &report.plan,
        adaptive_residency_label(strategy),
        strategy.draft_tokens,
        Some(report.max_tokens),
        inputs.ram_budget_bytes,
    );
    workload.draft_model_fingerprint = inputs.draft_fingerprint.clone();
    let identity = ramforge_runtime::performance_identity_with_plan(
        &inputs.model,
        &inputs.hardware,
        &workload,
        &report.plan,
    );
    let mut record = ramforge_runtime::PerformanceRecord::from_benchmark(identity, report);
    if let Some(quality) = quality {
        record.quality = Some(ramforge_runtime::QualityEvidence {
            status: quality.status.label().to_string(),
            prompts: quality.prompts,
            exact_matches: quality.exact_matches,
            detail: quality.reasons.clone(),
        });
    }
    let mut store = ramforge_runtime::PerformanceProfileStore::load(path)
        .map_err(|error| anyhow::anyhow!(error))?;
    store.register_hardware(&inputs.hardware);
    store.insert(record);
    store.save(path).map_err(|error| anyhow::anyhow!(error))?;
    Ok(())
}

fn adaptive_preliminary_workload(
    inputs: &AdaptiveInputs,
    context_config: &ramforge_runtime::ContextConfig,
    max_tokens: u32,
) -> anyhow::Result<ramforge_runtime::WorkloadProfile> {
    let plan = RuntimePlan::resolve_with_context(
        &inputs.machine,
        &inputs.requirements,
        inputs
            .model
            .path
            .as_deref()
            .unwrap_or_default()
            .to_string()
            .as_str(),
        RuntimeProfileKind::MaximumPerformance,
        &ramforge_runtime::CustomRuntimeRequest {
            context_tokens: Some(inputs.requirements.context_tokens),
            batch_tokens: Some(inputs.requirements.batch_tokens),
            threads: None,
            load_mode: Some("mmap".to_string()),
            no_repack: Some(false),
            device: Some("cpu".to_string()),
            gpu_layers: Some(0),
        },
        context_config,
    )
    .map_err(|error| anyhow::anyhow!(error))?;
    let mut workload = ramforge_runtime::workload_from_plan(
        &plan,
        "off",
        inputs.draft_path.as_ref().map(|_| 8),
        Some(max_tokens),
        inputs.ram_budget_bytes,
    );
    workload.draft_model_fingerprint = inputs.draft_fingerprint.clone();
    Ok(workload)
}

fn adaptive_strategy_from_recommendation(
    recommendation: &ramforge_runtime::AdaptiveRecommendation,
    inputs: &AdaptiveInputs,
    workload: &ramforge_runtime::WorkloadProfile,
    draft_tokens: u32,
) -> ramforge_runtime::AdaptiveStrategy {
    let mode = recommendation.placement.mode.as_str();
    let staged = recommendation.residency.stage_layers;
    let gpu_layers = if staged {
        0
    } else {
        recommendation.placement.gpu_layers
    };
    let device_id = if gpu_layers > 0 {
        inputs
            .hardware
            .gpus
            .iter()
            .find(|gpu| gpu.selectable)
            .map(|gpu| gpu.id.clone())
            .unwrap_or_else(|| "auto".to_string())
    } else {
        "cpu".to_string()
    };
    let mut strategy = ramforge_runtime::baseline_strategy(workload);
    strategy.label = "recommended".to_string();
    strategy.execution_mode = if staged {
        "hybrid".to_string()
    } else {
        mode.to_string()
    };
    strategy.device_id = device_id;
    strategy.gpu_layers = gpu_layers;
    strategy.residency = if staged {
        "staged".to_string()
    } else {
        "off".to_string()
    };
    strategy.staged_auto = staged;
    let constrained = staged
        || inputs.model.file_bytes.saturating_add(512 * 1024 * 1024)
            > inputs.hardware.available_ram_bytes.unwrap_or(u64::MAX);
    strategy.load_mode = if constrained {
        "mmap-no-prefetch".to_string()
    } else {
        "mmap".to_string()
    };
    strategy.no_repack = constrained;
    strategy.speculative = recommendation.speculative.recommended;
    strategy.draft_tokens = strategy
        .speculative
        .then_some(recommendation.speculative.draft_tokens.max(draft_tokens));
    strategy.draft_model_path = strategy
        .speculative
        .then(|| {
            inputs
                .draft_path
                .as_ref()
                .map(|path| path.display().to_string())
        })
        .flatten();
    strategy.adaptive_draft = false;
    strategy.min_draft_tokens = 4;
    strategy = strategy.with_identity();
    strategy
}

fn parse_objective_preference(
    value: &str,
) -> anyhow::Result<ramforge_runtime::ObjectivePreference> {
    match value.to_ascii_lowercase().as_str() {
        "throughput" => Ok(ramforge_runtime::ObjectivePreference::Throughput),
        "balanced" => Ok(ramforge_runtime::ObjectivePreference::Balanced),
        "latency" => Ok(ramforge_runtime::ObjectivePreference::Latency),
        "memory" => Ok(ramforge_runtime::ObjectivePreference::Memory),
        other => Err(anyhow::anyhow!(
            "unknown preference '{other}' (expected throughput, balanced, latency, or memory)"
        )),
    }
}

fn resolve_adaptive_draft_tokens(
    requested: u32,
    staged: bool,
    draft_bytes: Option<u64>,
    context: u32,
) -> u32 {
    let automatic = if staged {
        if draft_bytes.unwrap_or(u64::MAX) <= 2 * 1024 * 1024 * 1024 {
            // Measured on the 32B target under memory pressure: a 1.5B draft
            // needs K24 to reach three verification rounds for 32 tokens.
            24
        } else {
            // A 7B draft costs more per round and reaches three rounds at K20.
            20
        }
    } else {
        8
    };
    let selected = if requested == 0 { automatic } else { requested };
    selected.min(63).min(context.saturating_sub(1).max(1))
}

fn adaptive_recommendation(
    inputs: &AdaptiveInputs,
    workload: &ramforge_runtime::WorkloadProfile,
    performance_profile: Option<&PathBuf>,
) -> anyhow::Result<(
    ramforge_runtime::AdaptiveRecommendation,
    Option<ramforge_runtime::PerformanceRecord>,
)> {
    let measured = if let Some(path) = performance_profile {
        let store = ramforge_runtime::PerformanceProfileStore::load(path)
            .map_err(|error| anyhow::anyhow!(error))?;
        store
            .best_for_model_hardware(
                inputs.model.fingerprint.as_deref(),
                &inputs.hardware.fingerprint,
            )
            .cloned()
    } else {
        None
    };
    let recommendation = ramforge_runtime::recommend(
        &inputs.model,
        &inputs.hardware,
        workload,
        inputs.draft_compatible,
        measured.as_ref(),
    );
    Ok((recommendation, measured))
}

#[allow(clippy::too_many_arguments)]
fn run_adaptive_plan(
    model_path: PathBuf,
    ram_str: Option<String>,
    context: u32,
    context_args: ContextArgs,
    draft_model: Option<PathBuf>,
    draft_tokens: u32,
    performance_profile: Option<PathBuf>,
    prompt: String,
    max_tokens: u32,
    runs: u32,
    warmup: u32,
    output: Option<PathBuf>,
    json_output: bool,
) -> anyhow::Result<()> {
    if runs == 0 {
        return Err(anyhow::anyhow!("--runs must be greater than zero"));
    }
    let ram_bytes = ram_str
        .as_deref()
        .map(parse_memory_size)
        .transpose()
        .map_err(|error| anyhow::anyhow!("invalid --ram: {error}"))?;
    let context_config = context_args.config()?;
    let threads = resolve_thread_count(context_args.threads)?;
    let batch = context_config.batch_tokens.unwrap_or(64).max(1);
    let inputs = collect_adaptive_inputs(
        &model_path,
        ram_bytes,
        context,
        batch,
        threads,
        &context_config,
        draft_model.as_ref(),
    )?;
    let preliminary = adaptive_preliminary_workload(&inputs, &context_config, max_tokens)?;
    let (recommendation, measured) =
        adaptive_recommendation(&inputs, &preliminary, performance_profile.as_ref())?;
    let resolved_k = resolve_adaptive_draft_tokens(
        draft_tokens,
        recommendation.residency.stage_layers,
        inputs.draft_bytes,
        context,
    );
    let strategy =
        adaptive_strategy_from_recommendation(&recommendation, &inputs, &preliminary, resolved_k);
    strategy
        .validate()
        .map_err(|error| anyhow::anyhow!(error))?;
    let (requirements, kv_notes) = adaptive_requirements_for_strategy(&inputs, &strategy)?;
    let effective_context_config = adaptive_context_config(&context_config, &strategy)?;
    let device = if strategy.gpu_layers == 0 {
        "cpu".to_string()
    } else {
        strategy.device_id.clone()
    };
    let resolved = RuntimePlan::resolve_with_context(
        &inputs.machine,
        &requirements,
        model_path.to_string_lossy().as_ref(),
        RuntimeProfileKind::MaximumPerformance,
        &ramforge_runtime::CustomRuntimeRequest {
            context_tokens: Some(strategy.context_tokens),
            batch_tokens: Some(strategy.batch_tokens),
            threads: Some(strategy.threads),
            load_mode: Some(strategy.load_mode.clone()),
            no_repack: Some(strategy.no_repack),
            device: Some(device),
            gpu_layers: Some(strategy.gpu_layers),
        },
        &effective_context_config,
    )
    .map_err(|error| anyhow::anyhow!(error))?;
    let mut workload = ramforge_runtime::workload_from_plan(
        &resolved,
        adaptive_residency_label(&strategy),
        strategy.draft_tokens,
        Some(max_tokens),
        ram_bytes,
    );
    workload.draft_model_fingerprint = inputs.draft_fingerprint.clone();
    let budget = ramforge_runtime::assess_budget(
        &inputs.model,
        &inputs.hardware,
        &workload,
        Some(&requirements),
        inputs.draft_bytes,
    );
    let request =
        ramforge_runtime::CompatibilityRequest::from_workload(&workload, inputs.draft_compatible);
    let compatibility = ramforge_runtime::resolve_compatibility_with_evidence(
        &inputs.model,
        &inputs.hardware,
        &workload,
        &request,
        measured.as_ref(),
    );
    let mut plan = ramforge_runtime::build_plan(
        &inputs.model,
        &inputs.hardware,
        &inputs.environment,
        &workload,
        &strategy,
        &budget,
        &compatibility,
        inputs
            .draft_path
            .as_ref()
            .map(|path| path.display().to_string()),
        inputs.draft_fingerprint.clone(),
        performance_profile
            .as_ref()
            .map(|path| path.display().to_string()),
        prompt,
        max_tokens,
        runs,
        warmup,
    );
    plan.unknowns.extend(kv_notes);
    if let Some(record) = measured.as_ref() {
        plan.decisions.push(ramforge_runtime::PlanDecision {
            decision: "measured-baseline".to_string(),
            value: format!(
                "{:.4} tok/s, K={}",
                record.generation_tokens_per_second,
                record
                    .identity
                    .workload
                    .draft_tokens
                    .map(|value| value.to_string())
                    .unwrap_or_else(|| "none".to_string())
            ),
            evidence: vec![ramforge_runtime::Evidence::Measurement],
            explanation: "a persisted measurement matches this model and hardware; it informs the plan but does not prove the current workload is optimal"
                .to_string(),
            confidence: "measured".to_string(),
        });
    }
    plan.validate().map_err(|error| anyhow::anyhow!(error))?;
    if let Some(path) = output.as_ref() {
        let text = serde_json::to_string_pretty(&plan)?;
        std::fs::write(path, text).map_err(|error| anyhow::anyhow!(error))?;
        eprintln!("Adaptive plan written: {}", path.display());
    }
    if json_output {
        println!("{}", serde_json::to_string_pretty(&plan)?);
    } else {
        println!(
            "Plan {} ({}) for {}",
            plan.plan_id,
            plan.status.label(),
            plan.model_path
        );
        println!(
            "Strategy: {} mode={} device={} gpu_layers={} threads={} kv={}/{} residency={}",
            strategy.label,
            strategy.execution_mode,
            strategy.device_id,
            strategy.gpu_layers,
            strategy.threads,
            strategy.kv_type_k,
            strategy.kv_type_v,
            strategy.residency
        );
        println!(
            "Budget: {} (advisory, enforced={}); host_required={:?} vram_required={:?}",
            budget.admission.label(),
            budget.enforceable,
            budget.host_required_bytes,
            budget.vram_required_bytes
        );
        println!("Compatibility: {}", compatibility.overall.label());
        for decision in &plan.decisions {
            println!(
                "  {} = {} [{}] {}",
                decision.decision, decision.value, decision.confidence, decision.explanation
            );
        }
        println!(
            "Speculative: {}",
            if strategy.speculative {
                format!("greedy K={}", strategy.draft_tokens.unwrap_or(0))
            } else {
                "off".to_string()
            }
        );
        for risk in &plan.risks {
            println!("  risk: {risk}");
        }
        println!(
            "Confirmation required. Apply with: ramforge adaptive-apply <plan.json> --confirm"
        );
        println!(
            "Verification workload: runs={} warmup={} max_tokens={}",
            plan.runs, plan.warmup_runs, plan.max_tokens
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_adaptive_calibrate(
    model_path: PathBuf,
    ram_str: Option<String>,
    context: u32,
    context_args: ContextArgs,
    draft_model: Option<PathBuf>,
    draft_tokens: u32,
    performance_profile: Option<PathBuf>,
    report_path: Option<PathBuf>,
    preference: String,
    max_candidates: usize,
    max_experiments: usize,
    max_tokens: u32,
    runs: u32,
    warmup: u32,
    prompt: String,
    allow_risky: bool,
    json_output: bool,
) -> anyhow::Result<()> {
    if runs == 0 {
        return Err(anyhow::anyhow!("--runs must be greater than zero"));
    }
    let preference = parse_objective_preference(&preference)?;
    let ram_bytes = ram_str
        .as_deref()
        .map(parse_memory_size)
        .transpose()
        .map_err(|error| anyhow::anyhow!("invalid --ram: {error}"))?;
    let context_config = context_args.config()?;
    let threads = resolve_thread_count(context_args.threads)?;
    let batch = context_config.batch_tokens.unwrap_or(64).max(1);
    let inputs = collect_adaptive_inputs(
        &model_path,
        ram_bytes,
        context,
        batch,
        threads,
        &context_config,
        draft_model.as_ref(),
    )?;
    let preliminary = adaptive_preliminary_workload(&inputs, &context_config, max_tokens)?;
    let (recommendation, _measured) =
        adaptive_recommendation(&inputs, &preliminary, performance_profile.as_ref())?;
    let resolved_k = resolve_adaptive_draft_tokens(
        draft_tokens,
        recommendation.residency.stage_layers,
        inputs.draft_bytes,
        context,
    );
    let baseline =
        adaptive_strategy_from_recommendation(&recommendation, &inputs, &preliminary, resolved_k);
    let limits = ramforge_runtime::CandidateLimits {
        max_candidates,
        max_experiments,
        min_runs_for_selection: 2,
        min_improvement_bps: 500,
        max_variability_bps: 1_000,
    };
    limits.validate().map_err(|error| anyhow::anyhow!(error))?;
    let candidate_set = ramforge_runtime::generate_candidates(
        &inputs.model,
        &inputs.hardware,
        &preliminary,
        &baseline,
        Some(&inputs.requirements),
        inputs.draft_compatible,
        inputs.draft_bytes,
        &limits,
    );
    if candidate_set.candidates.is_empty() {
        return Err(anyhow::anyhow!(
            "no calibration candidates were generated: {}",
            candidate_set.notes.join("; ")
        ));
    }

    let mut experiments = Vec::new();
    let mut executed = 0usize;
    let mut persistence_notes = Vec::new();
    let mut baseline_quality_samples: Option<
        Vec<ramforge_runtime::intelligence::OutputSample>,
    > = None;
    for candidate in &candidate_set.candidates {
        let status = match &candidate.status {
            ramforge_runtime::CandidateStatus::Eligible => None,
            ramforge_runtime::CandidateStatus::EligibleWithRisk { reason } => {
                if allow_risky {
                    None
                } else {
                    Some((
                        ramforge_runtime::ExperimentStatus::Rejected,
                        format!("risky candidate rejected without --allow-risky: {reason}"),
                    ))
                }
            }
            ramforge_runtime::CandidateStatus::Unsupported { reason } => Some((
                ramforge_runtime::ExperimentStatus::Unsupported,
                reason.clone(),
            )),
            ramforge_runtime::CandidateStatus::Rejected { reason } => {
                Some((ramforge_runtime::ExperimentStatus::Rejected, reason.clone()))
            }
            ramforge_runtime::CandidateStatus::InsufficientInformation { reason } => {
                Some((ramforge_runtime::ExperimentStatus::Rejected, reason.clone()))
            }
        };
        if let Some((experiment_status, reason)) = status {
            experiments.push(ramforge_runtime::CalibrationExperiment::not_run(
                candidate.strategy.clone(),
                experiment_status,
                reason,
            ));
            continue;
        }
        if executed >= max_experiments {
            experiments.push(ramforge_runtime::CalibrationExperiment::not_run(
                candidate.strategy.clone(),
                ramforge_runtime::ExperimentStatus::Interrupted,
                "experiment budget exhausted",
            ));
            continue;
        }
        executed += 1;
        eprintln!(
            "Calibrating {}/{}: {}",
            executed, max_experiments, candidate.strategy.label
        );
        match execute_adaptive_strategy(
            &inputs,
            &candidate.strategy,
            &context_config,
            &prompt,
            max_tokens,
            runs,
            warmup,
        ) {
            Ok((report, notes)) => {
                let samples = report
                    .runs_detail
                    .iter()
                    .map(ramforge_runtime::intelligence::OutputSample::from_run)
                    .collect::<Vec<_>>();
                let mut quality = None;
                if candidate.strategy.id == candidate_set.baseline_id {
                    baseline_quality_samples = Some(samples);
                } else if let Some(baseline_samples) = baseline_quality_samples.as_ref() {
                    let report_quality = ramforge_runtime::intelligence::evaluate_quality(
                        baseline_samples,
                        &samples,
                        &ramforge_runtime::intelligence::QualityGateConfig::default(),
                    );
                    quality = Some(report_quality);
                }
                if let Some(path) = performance_profile.as_ref() {
                    if let Err(error) = persist_adaptive_measurement(
                        path,
                        &inputs,
                        &candidate.strategy,
                        &report,
                        quality.as_ref(),
                    ) {
                        persistence_notes.push(format!(
                            "performance record for {} was not persisted: {error}",
                            candidate.strategy.label
                        ));
                    }
                }
                let mut experiment = ramforge_runtime::CalibrationExperiment::completed(
                    candidate.strategy.clone(),
                    &report,
                );
                experiment.notes.extend(notes);
                if let Some(quality) = quality.as_ref() {
                    experiment.notes.push(format!(
                        "free-output quality: {} (agreement={} bps, edit={} bps, exact={}/{})",
                        quality.status.label(),
                        quality.mean_token_agreement_bps,
                        quality.mean_token_edit_similarity_bps,
                        quality.exact_matches,
                        quality.prompts
                    ));
                    if quality.status
                        == ramforge_runtime::intelligence::QualityStatus::RegressionDetected
                    {
                        experiment.status = ramforge_runtime::ExperimentStatus::Rejected;
                        experiment
                            .notes
                            .push("quality gate rejected this candidate".to_string());
                    }
                }
                experiments.push(experiment);
            }
            Err(error) => {
                experiments.push(ramforge_runtime::CalibrationExperiment::not_run(
                    candidate.strategy.clone(),
                    ramforge_runtime::ExperimentStatus::Failed,
                    error.to_string(),
                ));
            }
        }
    }

    let mut report = ramforge_runtime::build_calibration_report(
        &inputs.model,
        &inputs.hardware,
        inputs.environment.fingerprint.clone(),
        &candidate_set.baseline_id,
        experiments,
        preference,
        limits,
    );
    report.notes.extend(candidate_set.notes);
    report.notes.extend(persistence_notes);
    report.validate().map_err(|error| anyhow::anyhow!(error))?;
    if let Some(path) = report_path.as_ref() {
        let text = serde_json::to_string_pretty(&report)?;
        std::fs::write(path, text).map_err(|error| anyhow::anyhow!(error))?;
        eprintln!("Calibration report written: {}", path.display());
    }
    if json_output {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!(
            "Calibration: model={:?} hardware={} environment={} preference={}",
            report.model_fingerprint,
            report.hardware_fingerprint,
            report.environment_fingerprint,
            report.preference.label()
        );
        for experiment in &report.experiments {
            match &experiment.measurement {
                Some(measurement) => println!(
                    "  {:<28} {:?} {:.4} tok/s runs={} variability={:?} bps condition={}",
                    experiment.strategy.label,
                    experiment.status,
                    measurement.generation_tokens_per_second,
                    measurement.runs,
                    measurement.variability_bps,
                    measurement.condition
                ),
                None => println!(
                    "  {:<28} {:?} {}",
                    experiment.strategy.label,
                    experiment.status,
                    experiment.error.clone().unwrap_or_default()
                ),
            }
        }
        match &report.best {
            Some(best) => {
                println!(
                    "Best: {} confidence={} improvement={} bps",
                    best.strategy_id, best.confidence, best.improvement_bps
                );
                for tradeoff in &best.tradeoffs {
                    println!("  tradeoff: {tradeoff}");
                }
            }
            None => println!("Best: none (inconclusive or no valid candidate)"),
        }
        for note in &report.notes {
            println!("  note: {note}");
        }
        println!(
            "Results are scoped to this model, environment, and workload; nothing is applied automatically."
        );
    }
    Ok(())
}

fn run_adaptive_apply(
    plan_path: PathBuf,
    confirm: bool,
    performance_profile: Option<PathBuf>,
    output: Option<PathBuf>,
    json_output: bool,
) -> anyhow::Result<()> {
    if !confirm {
        return Err(anyhow::anyhow!(
            "explicit confirmation is required: re-run with --confirm after inspecting the plan"
        ));
    }
    let text = std::fs::read_to_string(&plan_path)
        .map_err(|error| anyhow::anyhow!("cannot read plan: {error}"))?;
    let plan: ramforge_runtime::AdaptivePlan = serde_json::from_str(&text)
        .map_err(|error| anyhow::anyhow!("cannot parse plan: {error}"))?;
    plan.validate().map_err(|error| anyhow::anyhow!(error))?;
    let model_path = PathBuf::from(&plan.model_path);
    let ram_bytes = plan.workload.ram_budget_bytes;
    let context = plan.strategy.context_tokens;
    let batch = plan.strategy.batch_tokens;
    let context_config = ramforge_runtime::ContextConfig {
        kv_type_k: Some(
            ramforge_runtime::KvCacheType::parse(&plan.strategy.kv_type_k)
                .map_err(|error| anyhow::anyhow!(error))?,
        ),
        kv_type_v: Some(
            ramforge_runtime::KvCacheType::parse(&plan.strategy.kv_type_v)
                .map_err(|error| anyhow::anyhow!(error))?,
        ),
        flash_attn: None,
        batch_tokens: Some(plan.strategy.batch_tokens),
        ubatch_tokens: Some(plan.strategy.ubatch_tokens),
        sequence_max: Some(plan.workload.sequence_max),
        kv_unified: None,
        threads_batch: None,
        offload_kqv: None,
        op_offload: None,
    };
    let draft_model = plan.draft_model_path.as_ref().map(PathBuf::from);
    let inputs = collect_adaptive_inputs(
        &model_path,
        ram_bytes,
        context,
        batch,
        plan.strategy.threads,
        &context_config,
        draft_model.as_ref(),
    )?;
    let validation = ramforge_runtime::revalidate_plan(
        &plan,
        &inputs.model,
        &inputs.hardware,
        &inputs.environment,
    );
    if !validation.valid {
        return Err(anyhow::anyhow!(
            "plan is stale or invalid; refusing to apply: {}",
            validation.reasons.join("; ")
        ));
    }
    let request = ramforge_runtime::CompatibilityRequest::from_workload(
        &plan.workload,
        inputs.draft_compatible,
    );
    let measured = performance_profile
        .clone()
        .or_else(|| plan.performance_profile.as_ref().map(PathBuf::from))
        .and_then(|path| {
            ramforge_runtime::PerformanceProfileStore::load(&path)
                .ok()
                .and_then(|store| {
                    store
                        .best_for_model_hardware(
                            inputs.model.fingerprint.as_deref(),
                            &inputs.hardware.fingerprint,
                        )
                        .cloned()
                })
        });
    let compatibility = ramforge_runtime::resolve_compatibility_with_evidence(
        &inputs.model,
        &inputs.hardware,
        &plan.workload,
        &request,
        measured.as_ref(),
    );
    if compatibility.overall == ramforge_runtime::SupportClass::Unsupported {
        return Err(anyhow::anyhow!(
            "plan is not supported in the current environment: {}",
            compatibility.reasons.join("; ")
        ));
    }

    let (report, execution_notes) = execute_adaptive_strategy(
        &inputs,
        &plan.strategy,
        &context_config,
        &plan.prompt,
        plan.max_tokens,
        plan.runs,
        plan.warmup_runs,
    )?;
    let observation = ramforge_runtime::RuntimeObservation::from_benchmark(&report);
    let applied = ramforge_runtime::applied_report_from_observation(&plan, &observation);
    let store_path = performance_profile
        .clone()
        .or_else(|| plan.performance_profile.as_ref().map(PathBuf::from));
    if let Some(path) = store_path.as_ref() {
        if let Err(error) =
            persist_adaptive_measurement(path, &inputs, &plan.strategy, &report, None)
        {
            eprintln!("Warning: measured record was not persisted: {error}");
        }
    }
    if let Some(path) = output.as_ref() {
        let text = serde_json::to_string_pretty(&applied)?;
        std::fs::write(path, text).map_err(|error| anyhow::anyhow!(error))?;
        eprintln!("Applied-plan report written: {}", path.display());
    }
    if json_output {
        println!("{}", serde_json::to_string_pretty(&applied)?);
    } else {
        println!(
            "Applied plan {}: status={}",
            applied.plan_id,
            applied.status.label()
        );
        for field in &applied.fields {
            println!(
                "  {:<18} requested={:<20} effective={:?} state={:?}",
                field.field, field.requested, field.effective, field.state
            );
        }
        if let Some(measurement) = applied.measurement.as_ref() {
            println!(
                "Measured: {:.4} tok/s TTFT={:?} acceptance={:?} bps",
                measurement.generation_tokens_per_second,
                measurement.time_to_first_token_ns,
                measurement.acceptance_rate_bps
            );
        }
        if let Some(resources) = applied.resource_comparison.as_ref() {
            println!(
                "Resources: host_estimate={:?} observed_pss={:?} error_bps={:?}; vram_estimate={:?} observed={:?} error_bps={:?}",
                resources.host_estimate_bytes,
                resources.host_observed_pss_bytes,
                resources.host_error_bps,
                resources.vram_estimate_bytes,
                resources.vram_observed_bytes,
                resources.vram_error_bps
            );
            for note in &resources.notes {
                println!("  resource note: {note}");
            }
        }
        for note in execution_notes.iter().chain(applied.notes.iter()) {
            println!("  note: {note}");
        }
        for limitation in &applied.limitations {
            println!("  limitation: {limitation}");
        }
    }
    if applied.status == ramforge_runtime::PlanStatus::Rejected {
        return Err(anyhow::anyhow!(
            "plan application was rejected by runtime readback"
        ));
    }
    Ok(())
}

fn run_plan(
    model_path: PathBuf,
    ram_str: String,
    context: Option<u32>,
    kv_type_k: String,
    kv_type_v: String,
    json_output: bool,
) -> anyhow::Result<()> {
    let ram_bytes = parse_memory_size(&ram_str)
        .map_err(|e| anyhow::anyhow!("invalid --ram '{}': {}", ram_str, e))?;

    let model_set = discover_model_set(&model_path).map_err(|e| anyhow::anyhow!(e))?;
    let gguf = model_set.merged_model();

    let plan =
        ramforge_runtime::plan::plan_model(&gguf, ram_bytes).map_err(|e| anyhow::anyhow!(e))?;

    let context_tokens = context.unwrap_or(2048);
    let kv_type_k =
        ramforge_runtime::KvCacheType::parse(&kv_type_k).map_err(|error| anyhow::anyhow!(error))?;
    let kv_type_v =
        ramforge_runtime::KvCacheType::parse(&kv_type_v).map_err(|error| anyhow::anyhow!(error))?;
    let mut requirements = model_requirements(
        &gguf,
        ModelRequirementConfig {
            context_tokens,
            batch_tokens: 1,
            kv_bytes_per_element: 2,
        },
    );
    requirements
        .apply_kv_cache_types(kv_type_k, kv_type_v)
        .map_err(|error| anyhow::anyhow!(error))?;
    let expert = ramforge_runtime::expert_accounting(&gguf);
    let expert_layout = ramforge_runtime::expert_layout(&gguf);

    if json_output {
        output_plan_json(
            &plan,
            &gguf,
            Some(&requirements),
            Some(&expert),
            Some(&expert_layout),
        )?;
    } else {
        output_plan_human(&plan, &gguf, &ram_str);
        println!(
            "KV capacity: type={}/{} context={} estimated={} bytes (block accounting; not a native allocation)",
            kv_type_k.label(),
            kv_type_v.label(),
            context_tokens,
            requirements
                .kv_cache_bytes
                .bytes
                .map(|value| value.to_string())
                .unwrap_or_else(|| "unknown".to_string())
        );
        if expert.routed_expert_bytes > 0 {
            println!(
                "Expert capacity: total={} routed={} shared={} other={} active_routed_estimate={} (metadata only; not residency)",
                expert.total_tensor_bytes,
                expert.routed_expert_bytes,
                expert.shared_expert_bytes,
                expert.other_tensor_bytes,
                expert
                    .estimated_active_expert_bytes
                    .map(|value| value.to_string())
                    .unwrap_or_else(|| "unknown".to_string())
            );
        }
    }

    Ok(())
}

fn emit_routing_report(
    gguf: &GgufModel,
    native_model: &ramforge_runtime::ForgeCoreModel,
    observations: &[ramforge_runtime::ExpertRoutingObservation],
    summary: Option<ramforge_runtime::ExpertRoutingSummary>,
    path: Option<&std::path::Path>,
) -> anyhow::Result<()> {
    let layout = ramforge_runtime::expert_layout(gguf);
    let capacities = [64u32, 128, 256, 512, 1024];
    let aggregate = ramforge_runtime::aggregate_routing(observations, Some(&layout), &capacities);
    if let Some(summary) = summary {
        eprintln!(
            "Routing summary: observations={} retained={} dropped={} complete_decode={} partial={} invalid={}",
            summary.observations,
            summary.retained_observations,
            summary.dropped_observations,
            summary.complete_decode_observations,
            summary.partial_observations,
            summary.invalid_indices
        );
    }
    if let Some(aggregate) = &aggregate {
        eprintln!(
            "Routing locality: complete_decode={} layers={} unique_experts={} consecutive_overlap={:?} mean_reuse_distance={:?}",
            aggregate.complete_decode_observations,
            aggregate.layers.len(),
            aggregate.unique_experts,
            aggregate.consecutive_overlap_bps,
            aggregate.mean_reuse_distance
        );
        for layer in aggregate.layers.iter().take(3) {
            eprintln!(
                "  layer {}: observations={} unique={} overlap_bps={:?} per_expert_bytes={:?} top={:?}",
                layer.layer,
                layer.observations,
                layer.unique_experts,
                layer.consecutive_overlap_bps,
                layer.per_expert_bytes,
                layer.top_experts.iter().take(5).collect::<Vec<_>>()
            );
        }
        let policy = ramforge_runtime::plan_expert_residency(aggregate, 256);
        eprintln!(
            "  expert policy: capacity_slots={} unique={} lru_hit_bps={:?} frequency_hit_bps={:?} executable={} blocker={}",
            policy.capacity_slots,
            policy.unique_experts,
            policy.predicted_lru_hit_rate_bps,
            policy.predicted_frequency_hit_rate_bps,
            policy.executable,
            policy.blocker
        );
        for expert in policy.hot_experts.iter().take(5) {
            eprintln!(
                "    hot layer={} expert={} selections={} share_bps={}",
                expert.layer, expert.expert, expert.selections, expert.share_bps
            );
        }
        for simulation in &aggregate.simulations {
            eprintln!(
                "  simulation {:?} capacity_slots={} hit_rate_bps={} hits={} misses={} avoided_bytes={}",
                simulation.policy,
                simulation.capacity_slots,
                simulation.hit_rate_bps,
                simulation.hits,
                simulation.misses,
                simulation.avoided_transfer_bytes
            );
        }
        if let Some(prefetch) = &aggregate.prefetch {
            eprintln!(
                "Prefetch assessment: previous_active={} bytes reuse_bps={:?} used={:?} wasted={:?} feasible={}",
                prefetch.previous_token_active_set_bytes,
                prefetch.expected_reuse_bps,
                prefetch.expected_used_bytes,
                prefetch.expected_wasted_bytes,
                prefetch.feasible
            );
        }
    } else {
        eprintln!(
            "Routing locality: no complete single-token observations were captured; prompt-only or too few tokens"
        );
    }
    if let Some(path) = path {
        let records: Vec<ramforge_runtime::RoutingObservationRecord> = observations
            .iter()
            .map(ramforge_runtime::RoutingObservationRecord::from)
            .collect();
        let sample_expert_ranges = aggregate.as_ref().and_then(|aggregate| {
            let layer = aggregate.layers.first()?;
            let expert = layer.top_experts.first()?.0;
            let mappings = native_model.tensor_mappings().ok()?;
            ramforge_runtime::expert_byte_ranges(gguf, &mappings, layer.layer, &[expert]).ok()
        });
        let output = serde_json::json!({
            "schema_version": 1,
            "scope": "read-only CPU ffn_moe_topk observation; no native execution change",
            "summary": summary.map(|summary| serde_json::json!({
                "executions": summary.executions,
                "observations": summary.observations,
                "dropped_observations": summary.dropped_observations,
                "max_observations": summary.max_observations,
                "retained_observations": summary.retained_observations,
                "complete_decode_observations": summary.complete_decode_observations,
                "partial_observations": summary.partial_observations,
                "invalid_indices": summary.invalid_indices,
            })),
            "layout": layout,
            "aggregate": aggregate,
            "sample_expert_ranges": sample_expert_ranges,
            "observations": records,
            "limitations": [
                "Only single-token decode observations are complete; prompt processing copies the first token row only.",
                "Cache simulations are theoretical and do not move data or prove expert residency.",
                "Native kv/ffn_moe_topk readback is CPU-only in this prototype."
            ],
        });
        std::fs::write(path, serde_json::to_string_pretty(&output)?)?;
        eprintln!("Routing report written: {}", path.display());
    }
    Ok(())
}

fn prepare_prompt(
    model: &GgufModel,
    prompt: String,
    chat: bool,
    system: Option<String>,
) -> anyhow::Result<String> {
    if !chat {
        if system.is_some() {
            return Err(anyhow::anyhow!("--system requires --chat"));
        }
        return Ok(prompt);
    }

    let template = ChatTemplate::from_gguf(model)
        .map_err(|error| anyhow::anyhow!("--chat requested but {error}"))?;
    let mut messages = Vec::new();
    if let Some(system) = system {
        messages.push(ChatMessage::system(system));
    }
    messages.push(ChatMessage::user(prompt));
    let rendered = template
        .render(&messages, true)
        .map_err(|error| anyhow::anyhow!("{error}"))?;
    if rendered.is_empty() {
        return Err(anyhow::anyhow!(
            "tokenizer.chat_template rendered an empty prompt"
        ));
    }
    Ok(rendered)
}

fn parse_sampling_strategy(value: &str) -> anyhow::Result<NodeSamplingStrategy> {
    match value {
        "systematic" => Ok(NodeSamplingStrategy::Systematic),
        "targeted" => Ok(NodeSamplingStrategy::Targeted),
        "adaptive" => Ok(NodeSamplingStrategy::Adaptive),
        other => Err(anyhow::anyhow!(
            "unknown --node-dispatch-sample-strategy '{other}'"
        )),
    }
}

#[allow(clippy::too_many_arguments)]
fn run_inference(
    model_path: PathBuf,
    ram_str: String,
    prompt: String,
    chat: bool,
    system: Option<String>,
    backend: InferenceBackend,
    device: String,
    gpu_layers: u32,
    ctx: Option<u32>,
    context_args: ContextArgs,
    routing_observe: bool,
    routing_report: Option<PathBuf>,
    routing_max_observations: usize,
    draft_model: Option<PathBuf>,
    draft_tokens: u32,
    draft_threads: Option<u32>,
    speculative_report: Option<PathBuf>,
    no_repack: bool,
    no_prefetch: bool,
    release_mapping_pages: bool,
    inspect_layer: Option<u32>,
    release_layer: Option<u32>,
    residency_policy: ResidencyPolicyArg,
    residency_target: Option<String>,
    residency_reserve: Option<String>,
    residency_report: bool,
    residency_report_json: Option<PathBuf>,
    residency_profile_load: Option<PathBuf>,
    residency_profile_save: Option<PathBuf>,
    residency_prefetch: Option<String>,
    residency_observe: bool,
    residency_observe_pages: usize,
    prediction: bool,
    prediction_min_confidence: Option<u8>,
    prediction_window: Option<String>,
    prediction_speculative: Option<String>,
    prediction_max_inflight: u16,
    prediction_history_load: Option<PathBuf>,
    prediction_history_save: Option<PathBuf>,
    graph_trace: bool,
    graph_trace_events: usize,
    graph_trace_detail: bool,
    node_dispatch_observe: bool,
    node_dispatch_events: usize,
    node_dispatch_sample_pages: u64,
    node_dispatch_sample_budget: u64,
    node_dispatch_sample_strategy: String,
    node_dispatch_cache_capacity: usize,
    node_dispatch_cache_ttl: u64,
    node_dispatch_force_fresh: bool,
    node_dispatch_detail: bool,
    max_tokens: usize,
    temperature: f32,
    top_k: Option<usize>,
    top_p: Option<f32>,
    verbose: bool,
    profile: bool,
    memory_report: bool,
    streaming_evidence: Option<PathBuf>,
    streaming_baseline: Option<PathBuf>,
) -> anyhow::Result<()> {
    let ram_bytes = parse_memory_size(&ram_str)
        .map_err(|e| anyhow::anyhow!("invalid --ram '{}': {}", ram_str, e))?;
    let residency_target_bytes = residency_target
        .as_deref()
        .map(parse_memory_size)
        .transpose()
        .map_err(|error| anyhow::anyhow!("invalid --residency-target: {error}"))?;
    let residency_reserve_bytes = residency_reserve
        .as_deref()
        .map(parse_memory_size)
        .transpose()
        .map_err(|error| anyhow::anyhow!("invalid --residency-reserve: {error}"))?
        .unwrap_or(0);
    let residency_prefetch_bytes = residency_prefetch
        .as_deref()
        .map(parse_memory_size)
        .transpose()
        .map_err(|error| anyhow::anyhow!("invalid --residency-prefetch: {error}"))?;
    if residency_prefetch_bytes == Some(0) {
        return Err(anyhow::anyhow!(
            "--residency-prefetch must be greater than zero"
        ));
    }
    if residency_target_bytes == Some(0) {
        return Err(anyhow::anyhow!(
            "--residency-target must be greater than zero"
        ));
    }
    let default_prediction = PredictionConfig::default();
    let prediction_min_bps = prediction_min_confidence
        .map(|percent| u16::from(percent).saturating_mul(100))
        .unwrap_or(default_prediction.min_confidence_bps);
    let prediction_window_bytes = prediction_window
        .as_deref()
        .map(parse_memory_size)
        .transpose()
        .map_err(|error| anyhow::anyhow!("invalid --prediction-window: {error}"))?
        .unwrap_or(default_prediction.staging_window_bytes);
    let prediction_speculative_bytes = prediction_speculative
        .as_deref()
        .map(parse_memory_size)
        .transpose()
        .map_err(|error| anyhow::anyhow!("invalid --prediction-speculative: {error}"))?
        .unwrap_or(default_prediction.speculative_budget_bytes);
    let prediction_config = PredictionConfig {
        enabled: prediction,
        min_confidence_bps: prediction_min_bps,
        staging_window_bytes: prediction_window_bytes,
        speculative_budget_bytes: prediction_speculative_bytes,
        max_in_flight: prediction_max_inflight,
        lookahead: default_prediction.lookahead,
    };
    prediction_config
        .validate()
        .map_err(|error| anyhow::anyhow!(error))?;
    if prediction && residency_profile_load.is_none() {
        return Err(anyhow::anyhow!(
            "--prediction requires --residency-profile-load"
        ));
    }
    if prediction && residency_prefetch_bytes.is_some() {
        return Err(anyhow::anyhow!(
            "--prediction and --residency-prefetch are mutually exclusive"
        ));
    }
    if let Some(target) = residency_target_bytes {
        if residency_reserve_bytes > target {
            return Err(anyhow::anyhow!(
                "--residency-reserve {} exceeds --residency-target {}",
                format_bytes(residency_reserve_bytes),
                format_bytes(target)
            ));
        }
    }
    if residency_policy == ResidencyPolicyArg::Off
        && !residency_report
        && residency_report_json.is_none()
        && (residency_target_bytes.is_some() || residency_reserve_bytes != 0)
    {
        return Err(anyhow::anyhow!(
            "--residency-target/--residency-reserve require --residency-policy observe|conservative|memory-bound|reuse-aware|active or --residency-report/--residency-report-json"
        ));
    }
    if graph_trace && graph_trace_events == 0 {
        return Err(anyhow::anyhow!(
            "--graph-trace-events must be greater than zero"
        ));
    }
    if node_dispatch_observe && node_dispatch_events == 0 {
        return Err(anyhow::anyhow!(
            "--node-dispatch-events must be greater than zero"
        ));
    }
    if node_dispatch_observe && node_dispatch_sample_pages > 4096 {
        return Err(anyhow::anyhow!(
            "--node-dispatch-sample-pages must be at most 4096"
        ));
    }
    if node_dispatch_observe && node_dispatch_sample_budget > 4096 {
        return Err(anyhow::anyhow!(
            "--node-dispatch-sample-budget must be at most 4096"
        ));
    }
    parse_sampling_strategy(&node_dispatch_sample_strategy)?;
    let device_selection = if matches!(
        device.to_ascii_lowercase().as_str(),
        "auto" | "gpu" | "cuda"
    ) {
        let registry = DeviceRegistry::discover();
        let gpu = registry
            .devices()
            .iter()
            .find(|candidate| !candidate.is_cpu() && candidate.selectable)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "--device '{}' requested but no selectable GPU device was enumerated",
                    device
                )
            })?;
        DeviceSelection::by_id(gpu.id.clone())
    } else {
        device
            .parse::<DeviceSelection>()
            .map_err(|error| anyhow::anyhow!(error))?
    };

    let residency_requested = residency_policy != ResidencyPolicyArg::Off
        || residency_target_bytes.is_some()
        || residency_reserve_bytes != 0
        || residency_report
        || residency_report_json.is_some()
        || residency_profile_load.is_some()
        || residency_profile_save.is_some()
        || residency_prefetch_bytes.is_some()
        || residency_observe
        || prediction
        || prediction_history_load.is_some()
        || prediction_history_save.is_some()
        || node_dispatch_observe;
    if residency_requested
        && (release_mapping_pages || inspect_layer.is_some() || release_layer.is_some())
    {
        return Err(anyhow::anyhow!(
            "manual mapping release/inspection cannot be combined with residency policy controls"
        ));
    }
    if graph_trace && !matches!(backend, InferenceBackend::ForgeCore) {
        return Err(anyhow::anyhow!(
            "--graph-trace is only supported with --backend forgecore"
        ));
    }
    if node_dispatch_observe && !matches!(backend, InferenceBackend::ForgeCore) {
        return Err(anyhow::anyhow!(
            "--node-dispatch-observe is only supported with --backend forgecore"
        ));
    }
    if streaming_evidence.is_some() && matches!(backend, InferenceBackend::ForgeCore) {
        return Err(anyhow::anyhow!(
            "--streaming-evidence is only supported with --backend legacy; ForgeCore has no controlled weight streaming"
        ));
    }
    if matches!(backend, InferenceBackend::ForgeCore) {
        return run_forgecore_inference(
            model_path,
            ram_str,
            ram_bytes,
            prompt,
            chat,
            system,
            device_selection.clone(),
            gpu_layers,
            ctx,
            context_args.clone(),
            routing_observe,
            routing_report.clone(),
            routing_max_observations,
            draft_model,
            draft_tokens,
            draft_threads,
            speculative_report,
            no_repack,
            no_prefetch,
            release_mapping_pages,
            inspect_layer,
            release_layer,
            residency_policy,
            residency_target_bytes,
            residency_reserve_bytes,
            residency_report,
            residency_report_json.clone(),
            residency_profile_load.clone(),
            residency_profile_save.clone(),
            residency_prefetch_bytes,
            residency_observe,
            residency_observe_pages,
            prediction_config,
            prediction,
            prediction_history_load.clone(),
            prediction_history_save.clone(),
            graph_trace,
            graph_trace_events,
            graph_trace_detail,
            node_dispatch_observe,
            node_dispatch_events,
            node_dispatch_sample_pages,
            node_dispatch_sample_budget,
            node_dispatch_sample_strategy,
            node_dispatch_cache_capacity,
            node_dispatch_cache_ttl,
            node_dispatch_force_fresh,
            node_dispatch_detail,
            max_tokens,
            temperature,
            top_k,
            top_p,
            verbose,
            profile,
            memory_report,
        );
    }
    if !matches!(device_selection, DeviceSelection::Cpu) {
        return Err(anyhow::anyhow!(
            "--device '{}' is only supported with --backend forgecore; legacy execution remains CPU-only",
            device
        ));
    }
    if context_args.threads != 0
        || context_args.batch.is_some()
        || context_args.ubatch.is_some()
        || context_args.sequence_max.is_some()
        || context_args.no_kv_offload
        || context_args.no_op_offload
        || context_args.kv_type_k != "f16"
        || context_args.kv_type_v != "f16"
        || context_args.flash_attn != "auto"
        || gpu_layers != 0
        || routing_observe
        || routing_report.is_some()
        || draft_model.is_some()
    {
        return Err(anyhow::anyhow!(
            "context configuration (--threads/--batch/--ubatch/--kv-type-*/--flash-attn/--sequence-max/offload flags) is only supported with --backend forgecore"
        ));
    }
    if ctx.is_some() {
        return Err(anyhow::anyhow!(
            "--ctx is only supported with --backend forgecore; the legacy executor uses the model's stored context length"
        ));
    }
    if no_repack {
        return Err(anyhow::anyhow!(
            "--no-repack is only supported with --backend forgecore"
        ));
    }
    if no_prefetch {
        return Err(anyhow::anyhow!(
            "--no-prefetch is only supported with --backend forgecore"
        ));
    }
    if release_mapping_pages {
        return Err(anyhow::anyhow!(
            "--release-mapping-pages is only supported with --backend forgecore"
        ));
    }
    if inspect_layer.is_some() || release_layer.is_some() {
        return Err(anyhow::anyhow!(
            "--inspect-layer and --release-layer are only supported with --backend forgecore"
        ));
    }
    let residency_requested = residency_policy != ResidencyPolicyArg::Off
        || residency_target_bytes.is_some()
        || residency_reserve_bytes != 0
        || residency_report
        || residency_report_json.is_some()
        || residency_profile_load.is_some()
        || residency_profile_save.is_some()
        || residency_prefetch_bytes.is_some()
        || residency_observe
        || prediction
        || prediction_history_load.is_some()
        || prediction_history_save.is_some();
    if residency_requested {
        return Err(anyhow::anyhow!(
            "residency policy, target, reserve, prefetch, and report controls are only supported with --backend forgecore"
        ));
    }
    if residency_requested
        && (release_mapping_pages || inspect_layer.is_some() || release_layer.is_some())
    {
        return Err(anyhow::anyhow!(
            "manual mapping release/inspection cannot be combined with residency policy controls"
        ));
    }

    // Diagnostics to stderr
    eprintln!("RAMforge – Usable Out-of-Core Inference");
    eprintln!("========================================================");
    eprintln!("Model: {}", model_path.display());
    if let Some(limit) = ramforge_cli::supervisor::enforced_budget_bytes() {
        eprintln!(
            "RAM budget: {} ({} bytes; ENFORCED cgroup v2 memory.max={} bytes)",
            ram_str, ram_bytes, limit
        );
    } else {
        eprintln!(
            "RAM budget: {} ({} bytes; managed budget; pass --enforce-ram for a hard OS cap)",
            ram_str, ram_bytes
        );
    }
    eprintln!("Max tokens: {}", max_tokens);
    eprintln!("Temperature: {}", temperature);
    if let Some(k) = top_k {
        eprintln!("Top-k: {}", k);
    }
    if let Some(p) = top_p {
        eprintln!("Top-p: {}", p);
    }
    eprintln!("Execution model: Layer-wise streaming (load one layer → compute → release)");
    eprintln!("Memory model: every weight/KV/temp allocation charged to the RAM budget");
    eprintln!();

    // Create inference engine – file-backed GgufDataSource + MemoryBudget
    eprintln!("Loading model (file-backed, persistent weights only)...");
    let model_load_started = Instant::now();
    let mut engine = ramforge_runtime::inference::InferenceEngine::new(
        model_path
            .to_str()
            .ok_or_else(|| anyhow::anyhow!("invalid model path"))?,
        ram_bytes,
    )
    .map_err(|e| anyhow::anyhow!(e))?;
    let model_load_elapsed = model_load_started.elapsed();
    engine.set_profiling(profile || streaming_evidence.is_some());
    let raw_prompt = prompt;
    let prompt = prepare_prompt(engine.data_source.model(), raw_prompt.clone(), chat, system)?;
    eprintln!("Prompt: {:?}", raw_prompt);
    if chat {
        eprintln!("Chat template: applied (rendered {} bytes)", prompt.len());
        eprintln!("Chat prompt: {:?}", prompt);
    }

    let detected_architecture = engine
        .data_source
        .model()
        .info()
        .architecture
        .unwrap_or_else(|| "unknown".to_string());
    eprintln!("Model config: arch={} vocab={}, context={}, embedding={}, layers={}, heads={}, kv_heads={}, ffn={}, head_dim={}",
        detected_architecture,
        engine.config().vocab_size,
        engine.config().context_length,
        engine.config().embedding_length,
        engine.config().block_count,
        engine.config().head_count,
        engine.config().head_count_kv,
        engine.config().feed_forward_length,
        engine.config().head_dim
    );
    eprintln!(
        "Tokenizer: model={}, vocab_size={}, bos={:?}, eos={:?}",
        engine.tokenizer.model,
        engine.tokenizer.vocab_size(),
        engine.tokenizer.bos_id,
        engine.tokenizer.eos_id
    );
    eprintln!(
        "Execution backend: CPU ({} mode)",
        ramforge_runtime::backend::ComputeBackend::name(&engine.backend)
    );
    eprintln!(
        "Memory budget: total={} used={} (resident weights) available={}",
        engine.budget.total_bytes(),
        engine.budget.used_bytes(),
        engine.budget.available_bytes()
    );
    eprintln!(
        "Total model weight bytes: {} (from descriptors)",
        engine.model.total_weight_bytes
    );
    eprintln!();

    let sampler = ramforge_runtime::sampling::Sampler::new(temperature, top_k, top_p);

    eprintln!("Generating with layer streaming...");
    let stdout = io::stdout();
    let mut stdout = stdout.lock();
    write!(stdout, "Assistant: ")?;
    stdout.flush()?;
    let generation = engine.generate_with_callback(&prompt, max_tokens, &sampler, |piece| {
        write!(stdout, "{}", piece).map_err(|error| error.to_string())?;
        stdout.flush().map_err(|error| error.to_string())
    });
    writeln!(stdout)?;
    stdout.flush()?;
    let outcome = generation.map_err(|e| anyhow::anyhow!(e))?;

    let eos_label = match outcome.eos_token_id {
        Some(id) => id.to_string(),
        None => "<unavailable>".to_string(),
    };
    eprintln!("Generated {} tokens", outcome.generated_token_ids.len());
    eprintln!(
        "Stop reason: {} (eos_id={}, eos_encountered={}, configured_max_tokens={}, context_length={})",
        outcome.stop_reason.label(),
        eos_label,
        outcome.eos_encountered,
        outcome.configured_max_tokens,
        outcome.context_length,
    );
    eprintln!(
        "State reset: kv_cache_reset={} token_history_reset={} sampler_stateless={}",
        outcome.kv_cache_reset, outcome.token_history_reset, outcome.sampler_is_stateless,
    );

    if verbose {
        eprintln!(
            "Budget after run: used={} available={} charges={:?}",
            engine.budget.used_bytes(),
            engine.budget.available_bytes(),
            engine.budget.allocations().keys().collect::<Vec<_>>()
        );
        let stats = &engine.residency_stats;
        eprintln!();
        eprintln!("Residency stats (verbose):");
        eprintln!(
            "  Total model weight bytes: {} ({:.2} MiB)",
            stats.total_model_weight_bytes,
            stats.total_model_weight_bytes as f64 / (1024.0 * 1024.0)
        );
        eprintln!(
            "  Current resident layer bytes: {}",
            stats.current_resident_layer_bytes
        );
        eprintln!(
            "  Peak resident layer bytes: {} ({:.2} MiB)",
            stats.peak_resident_layer_bytes,
            stats.peak_resident_layer_bytes as f64 / (1024.0 * 1024.0)
        );
        eprintln!(
            "  Peak managed bytes: {} ({:.2} MiB) / budget {} ({:.2} MiB)",
            stats.peak_managed_bytes,
            stats.peak_managed_bytes as f64 / (1024.0 * 1024.0),
            ram_bytes,
            ram_bytes as f64 / (1024.0 * 1024.0)
        );
        eprintln!("  Layer loads: {}", stats.num_layer_loads);
        eprintln!("  Layer releases: {}", stats.num_layer_releases);
        eprintln!(
            "  Cache placements (cumulative transitions): {}",
            stats.num_layer_cached
        );
        eprintln!(
            "  Current cached layers: {} ({} bytes)",
            stats.current_cached_layer_count, stats.current_cached_bytes
        );
        eprintln!(
            "  Peak cached layers: {} ({} bytes, {:.2} MiB)",
            stats.peak_cached_layer_count,
            stats.peak_cached_bytes,
            stats.peak_cached_bytes as f64 / (1024.0 * 1024.0)
        );
        eprintln!(
            "  Cache hits: {} misses: {} evictions: {}",
            stats.cache_hits, stats.cache_misses, stats.cache_evictions
        );
        eprintln!(
            "  Fits check: total {} > budget {} ? {}",
            stats.total_model_weight_bytes,
            ram_bytes,
            stats.total_model_weight_bytes > ram_bytes
        );
        eprintln!(
            "  Peak layer < total ? {}",
            stats.peak_resident_layer_bytes < stats.total_model_weight_bytes
        );
        eprintln!(
            "  Peak managed <= budget ? {}",
            stats.peak_managed_bytes <= ram_bytes
        );
    }

    if profile {
        output_generation_profile(&engine.generation_profile(), model_load_elapsed);
    }
    if memory_report || profile {
        output_memory_report(&engine.memory_report());
    }

    if let Some(path) = streaming_evidence.as_ref() {
        let memory = engine.memory_report();
        let generation = engine.generation_profile();
        let model_bytes = engine.model.total_weight_bytes;
        let model_file_bytes = engine.data_source.model().file_size;
        let artifact_identity = ramforge_runtime::model_requirements::model_file_fingerprint(
            engine.data_source.model(),
        );
        let machine = collect_machine_profile(&MachineProfileConfig::default());
        let hardware_fingerprint = ramforge_runtime::hardware_profile(&machine).fingerprint;
        let conditions = ramforge_runtime::runtime_intel::EvidenceConditions {
            context_tokens: u64::try_from(outcome.context_length).unwrap_or(u64::MAX),
            prompt_tokens: u64::try_from(outcome.prompt_tokens).unwrap_or(u64::MAX),
            generated_tokens: u64::try_from(outcome.generated_token_ids.len())
                .unwrap_or(u64::MAX),
            max_tokens: u64::try_from(outcome.configured_max_tokens).unwrap_or(u64::MAX),
            temperature_bps: (temperature * 10_000.0).clamp(0.0, u16::MAX as f32) as u16,
        };
        let baseline = match streaming_baseline.as_ref() {
            Some(baseline_path) => {
                let text = std::fs::read_to_string(baseline_path).map_err(|error| {
                    anyhow::anyhow!(
                        "read streaming baseline {}: {error}",
                        baseline_path.display()
                    )
                })?;
                Some((
                    baseline_path.to_string_lossy().to_string(),
                    serde_json::from_str::<ramforge_runtime::runtime_intel::OutOfCoreEvidence>(
                        &text,
                    )
                    .map_err(|error| {
                        anyhow::anyhow!(
                            "parse streaming baseline {}: {error}",
                            baseline_path.display()
                        )
                    })?,
                ))
            }
            None => None,
        };
        let (
            baseline_evidence_id,
            baseline_output_text,
            baseline_model_bytes,
            baseline_conditions,
            baseline_model_match,
            baseline_conditions_match,
            output_match,
        ) = match baseline {
            Some((baseline_id, baseline)) => {
                let model_match = baseline.model_bytes == model_bytes;
                let conditions_match = match baseline.conditions.as_ref() {
                    Some(value) => Some(value == &conditions),
                    None => None,
                };
                let comparable = model_match && conditions_match == Some(true);
                let output_text = outcome.generated_text.clone();
                let matches = comparable
                    && baseline.output_text.as_deref() == Some(output_text.as_str());
                let baseline_text = if comparable {
                    baseline.output_text.clone()
                } else {
                    None
                };
                (
                    Some(baseline_id),
                    baseline_text,
                    Some(baseline.model_bytes),
                    baseline.conditions.clone(),
                    Some(model_match),
                    conditions_match,
                    if comparable { Some(matches) } else { None },
                )
            }
            None => (None, None, None, None, None, None, None),
        };
        let evidence = ramforge_runtime::runtime_intel::OutOfCoreEvidence {
            schema_version: ramforge_runtime::runtime_intel::STREAMING_SCHEMA_VERSION,
            model_fingerprint: artifact_identity
                .clone()
                .or_else(|| Some(model_path.to_string_lossy().to_string())),
            model_bytes,
            backend: "legacy-cpu".to_string(),
            ram_budget_bytes: ram_bytes,
            managed_peak_bytes: Some(memory.ramforge_peak_bytes),
            process_rss_bytes: memory.process_rss_bytes,
            logical_bytes_read: Some(generation.io.logical_tensor_bytes),
            physical_bytes_read: Some(generation.io.bytes_read),
            generation_total_ns: Some(generation.runtime.total.as_nanos() as u64),
            output_text: Some(outcome.generated_text.clone()),
            baseline_output_text,
            output_match,
            captured_at_unix_ms: ramforge_runtime::profiling::now_unix_ms(),
            out_of_core: model_bytes > ram_bytes,
            model_file_bytes: Some(model_file_bytes),
            artifact_identity,
            hardware_fingerprint: Some(hardware_fingerprint),
            device: "cpu".to_string(),
            evidence_class: ramforge_runtime::runtime_intel::EvidenceClass::DirectObserved,
            read_accounting: ramforge_runtime::runtime_intel::ReadAccounting::GenerationLogicalAndProcessPhysical,
            measurement_method: "legacy generation profile logical reads plus /proc/self/io process-wide physical reads; managed peak from MemoryBudget".to_string(),
            conditions: Some(conditions.clone()),
            baseline_evidence_id,
            baseline_model_bytes,
            baseline_conditions,
            baseline_model_match,
            baseline_conditions_match,
            limitations: vec![
                "legacy CPU layer streaming; ForgeCore has no controlled weight streaming path"
                    .to_string(),
                "managed peak excludes OS page cache and total process RSS".to_string(),
                "physical bytes are process-wide reads attributed to the generation window"
                    .to_string(),
                "out-of-core output comparison requires matching model identity and generation conditions; schema-1 baselines lack conditions".to_string(),
            ],
        };
        if evidence.model_bytes <= evidence.ram_budget_bytes {
            eprintln!(
                "Streaming evidence: model {} fits within the {} managed budget (resident, not out-of-core)",
                format_bytes(evidence.model_bytes),
                format_bytes(evidence.ram_budget_bytes)
            );
        }
        evidence
            .validate()
            .map_err(|error| anyhow::anyhow!("invalid streaming evidence: {error}"))?;
        write_streaming_evidence(path, &evidence)?;
        eprintln!(
            "Streaming evidence: out_of_core={} model={} budget={} managed_peak={} logical={} physical={} output_match={:?}",
            evidence.out_of_core,
            format_bytes(evidence.model_bytes),
            format_bytes(evidence.ram_budget_bytes),
            format_bytes(evidence.managed_peak_bytes.unwrap_or(0)),
            format_bytes(evidence.logical_bytes_read.unwrap_or(0)),
            format_bytes(evidence.physical_bytes_read.unwrap_or(0)),
            evidence.output_match
        );
    }

    eprintln!();

    Ok(())
}

fn write_streaming_evidence(
    path: &std::path::Path,
    evidence: &ramforge_runtime::runtime_intel::OutOfCoreEvidence,
) -> anyhow::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|error| anyhow::anyhow!("create {}: {error}", parent.display()))?;
    }
    let text = serde_json::to_string_pretty(evidence)?;
    let temporary = path.with_extension("json.tmp");
    std::fs::write(&temporary, text)
        .map_err(|error| anyhow::anyhow!("write {}: {error}", temporary.display()))?;
    std::fs::rename(&temporary, path)
        .map_err(|error| anyhow::anyhow!("publish {}: {error}", path.display()))?;
    Ok(())
}

fn decode_with_residency(
    session: &mut ForgeCoreSession,
    tokens: &[u32],
    position: u32,
    mut residency: Option<&mut ResidencyManager>,
) -> anyhow::Result<ForgeCoreLogits> {
    if let Some(manager) = residency.as_mut() {
        manager
            .begin_decode()
            .map_err(|error| anyhow::anyhow!(error))?;
    }
    let decoded = session
        .decode_tokens(tokens, position)
        .map_err(|error| anyhow::anyhow!(error));
    let logits = match decoded {
        Ok(logits) => {
            // decode_tokens reads logits through a synchronizing native getter;
            // make the lifecycle boundary explicit before any residency mutation.
            session.synchronize();
            if let Some(manager) = residency.as_mut() {
                manager
                    .finish_decode()
                    .map_err(|error| anyhow::anyhow!(error))?;
            }
            logits
        }
        Err(error) => {
            if let Some(manager) = residency.as_mut() {
                manager.fail();
            }
            return Err(error);
        }
    };
    Ok(logits)
}

#[allow(clippy::too_many_arguments)]
fn run_speculative_inference(
    target_model: &ramforge_runtime::ForgeCoreModel,
    target_gguf: &GgufModel,
    tokenizer: &Tokenizer,
    prompt_tokens: &[u32],
    draft_path: &std::path::Path,
    draft_tokens: u32,
    draft_threads: u32,
    context_tokens: u32,
    target_threads: u32,
    context_config: ramforge_runtime::ContextConfig,
    max_tokens: usize,
    no_repack: bool,
    no_prefetch: bool,
    report_path: Option<&std::path::Path>,
    profile: bool,
) -> anyhow::Result<()> {
    if draft_tokens == 0 {
        return Err(anyhow::anyhow!("--draft-tokens must be greater than zero"));
    }
    if max_tokens == 0 {
        return Err(anyhow::anyhow!("--max-tokens must be greater than zero"));
    }
    if let Some(batch) = context_config.batch_tokens {
        if batch < draft_tokens.saturating_add(1) {
            return Err(anyhow::anyhow!(
                "--batch {} is smaller than draft length {} plus the pending token",
                batch,
                draft_tokens
            ));
        }
    }
    let draft_set = discover_model_set(draft_path).map_err(|error| anyhow::anyhow!(error))?;
    let draft_gguf = draft_set.merged_model();
    ramforge_runtime::draft_vocabulary_compatible(&draft_gguf, target_gguf)
        .map_err(|error| anyhow::anyhow!("draft compatibility: {error}"))?;
    let mut draft_options = ForgeCoreModelOptions {
        use_extra_bufts: !no_repack,
        ..ForgeCoreModelOptions::default()
    };
    if no_prefetch {
        draft_options = draft_options.with_no_prefetch();
    }
    let draft_model = ForgeCoreModel::load_with_options(draft_path, draft_options)
        .map_err(|error| anyhow::anyhow!(error))?;
    let target_session = target_model
        .open_context(ForgeCoreContextOptions {
            n_ctx: Some(context_tokens),
            n_threads: target_threads as usize,
            n_threads_batch: Some(target_threads as usize),
            n_batch: context_config.batch_tokens,
            n_ubatch: context_config.ubatch_tokens,
            n_seq_max: Some(1),
            kv_unified: None,
            n_outputs_max: Some(draft_tokens + 1),
            n_outputs_max_per_seq: Some(draft_tokens + 1),
            kv_type_k: context_config.kv_type_k.unwrap_or_default(),
            kv_type_v: context_config.kv_type_v.unwrap_or_default(),
            flash_attn: context_config.flash_attn.unwrap_or_default(),
            offload_kqv: context_config.offload_kqv,
            op_offload: context_config.op_offload,
            trace_max_events: None,
            routing: None,
        })
        .map_err(|error| anyhow::anyhow!(error))?;
    let mut target_session = target_session;
    let mut draft_session = draft_model
        .open_context(ForgeCoreContextOptions {
            n_ctx: Some(context_tokens),
            n_threads: draft_threads as usize,
            n_threads_batch: Some(draft_threads as usize),
            n_batch: Some(draft_tokens + 1),
            n_ubatch: Some(draft_tokens + 1),
            n_seq_max: Some(1),
            kv_unified: None,
            n_outputs_max: Some(draft_tokens + 1),
            n_outputs_max_per_seq: Some(draft_tokens + 1),
            kv_type_k: ramforge_runtime::KvCacheType::F16,
            kv_type_v: ramforge_runtime::KvCacheType::F16,
            flash_attn: ramforge_runtime::FlashAttentionMode::Auto,
            offload_kqv: Some(true),
            op_offload: Some(true),
            trace_max_events: None,
            routing: None,
        })
        .map_err(|error| anyhow::anyhow!(error))?;
    if tokenizer.vocab_size() != target_model.metadata().vocab_size as usize {
        return Err(anyhow::anyhow!(
            "target tokenizer vocabulary {} does not match native vocabulary {}",
            tokenizer.vocab_size(),
            target_model.metadata().vocab_size
        ));
    }
    let io_before = ramforge_runtime::memory_report::process_io();
    let faults_before = process_faults();
    let generation_started = Instant::now();
    let mut decoder = tokenizer.decoder();
    let mut stdout = io::stdout().lock();
    write!(stdout, "Assistant: ")?;
    stdout.flush()?;
    let mut text = String::new();
    let output = ramforge_runtime::generate_speculative(
        &mut target_session,
        &mut draft_session,
        prompt_tokens,
        ramforge_runtime::SpeculativeConfig {
            max_draft_tokens: draft_tokens,
            max_tokens: u32::try_from(max_tokens).unwrap_or(u32::MAX),
            adaptive: false,
            min_draft_tokens: draft_tokens,
            storage_bound: false,
            prefix_reused_tokens: 0,
        },
        tokenizer.eos_id,
        |token| {
            let piece = decoder.push(token);
            if !piece.is_empty() {
                text.push_str(&piece);
                write!(stdout, "{piece}")
                    .and_then(|_| stdout.flush())
                    .map_err(|error| {
                        ramforge_runtime::ForgeCoreAdapterError::Decode(error.to_string())
                    })?;
            }
            Ok(())
        },
    )
    .map_err(|error| anyhow::anyhow!(error))?;
    let trailing = decoder.finish();
    if !trailing.is_empty() {
        text.push_str(&trailing);
        write!(stdout, "{trailing}")?;
    }
    writeln!(stdout)?;
    stdout.flush()?;
    let total_ns = generation_started.elapsed().as_nanos() as u64;
    let io_after = ramforge_runtime::memory_report::process_io();
    let faults_after = process_faults();
    let delta = |before: Option<u64>, after: Option<u64>| {
        Some(after?.saturating_sub(before?))
    };
    let storage_read = delta(
        io_before.as_ref().map(|io| io.read_bytes),
        io_after.as_ref().map(|io| io.read_bytes),
    );
    let rchar = delta(
        io_before.as_ref().map(|io| io.rchar_bytes),
        io_after.as_ref().map(|io| io.rchar_bytes),
    );
    let major = delta(faults_before.1, faults_after.1);
    let minor = delta(faults_before.0, faults_after.0);
    let stats = &output.stats;
    let rate = if total_ns == 0 {
        0.0
    } else {
        output.token_ids.len() as f64 * 1e9 / total_ns as f64
    };
    eprintln!("Generated {} tokens (speculative greedy)", output.token_ids.len());
    eprintln!(
        "Speculative: rounds={} draft_generated={} target_evaluated={} accepted={} rejected={} fallback={} acceptance_bps={} avg_accepted_x100={}",
        stats.rounds,
        stats.draft_tokens_generated,
        stats.target_positions_evaluated,
        stats.accepted_tokens,
        stats.rejected_tokens,
        stats.fallback_tokens,
        stats.acceptance_rate_bps,
        stats.avg_accepted_per_round_x100
    );
    eprintln!(
        "Speculative timing: total_ms={:.1} target_forwards={} target_ms={:.1} draft_ms={:.1} ttft_ms={:.1} tok/s={:.3}",
        total_ns as f64 / 1e6,
        stats.target_forwards,
        stats.target_forward_ns as f64 / 1e6,
        stats.draft_forward_ns as f64 / 1e6,
        stats.first_token_ns.unwrap_or(0) as f64 / 1e6,
        rate
    );
    eprintln!(
        "Speculative I/O: storage_read_MB={:.1} rchar_MB={:.1} major_faults={:?} minor_faults={:?}",
        storage_read.unwrap_or(0) as f64 / 1e6,
        rchar.unwrap_or(0) as f64 / 1e6,
        major,
        minor
    );
    if profile {
        eprintln!(
            "Speculative profile: prompt_ms={:.1} emitted={} target_positions={}",
            stats.prompt_ns as f64 / 1e6,
            stats.emitted_tokens,
            stats.target_positions_evaluated
        );
    }
    if let Some(path) = report_path {
        let report = serde_json::json!({
            "schema_version": 1,
            "mode": "greedy_speculative",
            "target_model": target_model.path(),
            "draft_model": draft_path,
            "draft_tokens": draft_tokens,
            "max_tokens": max_tokens,
            "context_tokens": context_tokens,
            "stats": stats,
            "output_token_ids": output.token_ids,
            "storage_read_bytes": storage_read,
            "rchar_bytes": rchar,
            "major_faults": major,
            "minor_faults": minor,
            "total_ns": total_ns,
            "notes": [
                "Greedy-only speculative decoding; temperature/top-k/top-p are rejected.",
                "Draft vocabulary must be an exact prefix of the target vocabulary.",
                "Target storage reads include both models and process-wide I/O."
            ]
        });
        std::fs::write(path, serde_json::to_string_pretty(&report)?)?;
        eprintln!("Speculative report written: {}", path.display());
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_forgecore_inference(
    model_path: PathBuf,
    ram_str: String,
    ram_bytes: u64,
    prompt: String,
    chat: bool,
    system: Option<String>,
    device: DeviceSelection,
    gpu_layers: u32,
    ctx: Option<u32>,
    context_args: ContextArgs,
    routing_observe: bool,
    routing_report: Option<PathBuf>,
    routing_max_observations: usize,
    draft_model: Option<PathBuf>,
    draft_tokens: u32,
    draft_threads: Option<u32>,
    speculative_report: Option<PathBuf>,
    no_repack: bool,
    no_prefetch: bool,
    release_mapping_pages: bool,
    inspect_layer: Option<u32>,
    release_layer: Option<u32>,
    residency_policy: ResidencyPolicyArg,
    residency_target: Option<u64>,
    residency_reserve: u64,
    residency_report: bool,
    residency_report_json: Option<PathBuf>,
    residency_profile_load: Option<PathBuf>,
    residency_profile_save: Option<PathBuf>,
    residency_prefetch_bytes: Option<u64>,
    residency_observe: bool,
    residency_observe_pages: usize,
    prediction_config: PredictionConfig,
    prediction: bool,
    prediction_history_load: Option<PathBuf>,
    prediction_history_save: Option<PathBuf>,
    graph_trace: bool,
    graph_trace_events: usize,
    graph_trace_detail: bool,
    node_dispatch_observe: bool,
    node_dispatch_events: usize,
    node_dispatch_sample_pages: u64,
    node_dispatch_sample_budget: u64,
    node_dispatch_sample_strategy: String,
    node_dispatch_cache_capacity: usize,
    node_dispatch_cache_ttl: u64,
    node_dispatch_force_fresh: bool,
    node_dispatch_detail: bool,
    max_tokens: usize,
    temperature: f32,
    top_k: Option<usize>,
    top_p: Option<f32>,
    verbose: bool,
    profile: bool,
    memory_report: bool,
) -> anyhow::Result<()> {
    let sampling_strategy = if node_dispatch_force_fresh {
        NodeSamplingStrategy::Systematic
    } else {
        parse_sampling_strategy(&node_dispatch_sample_strategy)?
    };
    let threads = resolve_thread_count(context_args.threads)?;
    let context_config = context_args.config()?;
    let run_started = Instant::now();
    let model_load_started = Instant::now();
    let rss_before_load = process_rss();
    let (minor_faults_before_load, major_faults_before_load) = process_faults();

    // The explicit ForgeCore backend is the only owner of model execution in
    // this branch. RAMforge still owns device selection, prompt tokenization,
    // and sampling; ForgeCore owns native model execution. Resolve the exact
    // device before parsing/loading so an unavailable request fails directly;
    // RAMforge does not implicitly switch devices or backends.
    let registry = DeviceRegistry::discover();
    let execution = ExecutionConfig::new(device, threads as usize, None, false)
        .map_err(|error| anyhow::anyhow!(error))?;
    let model_set = discover_model_set(&model_path).map_err(|error| anyhow::anyhow!(error))?;
    let primary_path = model_set.primary_path().to_path_buf();
    let shard_paths: Vec<PathBuf> = model_set
        .shards
        .iter()
        .map(|shard| shard.path.clone())
        .collect();
    if ramforge_cli::supervisor::enforced_budget_bytes().is_some() {
        let mut evicted = 0usize;
        for shard in &model_set.shards {
            match evict_file_cache(&shard.path) {
                Ok(()) => evicted += 1,
                Err(error) => eprintln!(
                    "Warning: could not drop page cache for {}: {}",
                    shard.path.display(),
                    error
                ),
            }
        }
        eprintln!(
            "Cold-cache priming: requested cache drop for {} of {} shard(s)",
            evicted,
            model_set.shards.len()
        );
    }
    let mut model_options = ForgeCoreModelOptions {
        check_tensors: execution.check_tensors,
        use_extra_bufts: !no_repack,
        gpu_layers,
        ..ForgeCoreModelOptions::default()
    };
    if gpu_layers > 0 {
        let selected = execution
            .resolve(&registry)
            .map_err(|error| anyhow::anyhow!(error))?;
        model_options.gpu_device_index = selected.info().registry_index;
    }
    if no_prefetch {
        model_options = model_options.with_no_prefetch();
    }
    let native_model_load_started = Instant::now();
    let mut model = ForgeCoreModel::load_for_execution_with_options(
        &primary_path,
        execution,
        &registry,
        model_options,
    )
    .map_err(|error| anyhow::anyhow!(error))?;
    let native_model_load_ns = native_model_load_started.elapsed().as_nanos();
    let rss_after_load = process_rss();
    if release_mapping_pages {
        let before = model_mapping_residency(&primary_path);
        model
            .release_mapping_pages()
            .map_err(|error| anyhow::anyhow!(error))?;
        let after = model_mapping_residency(&primary_path);
        eprintln!(
            "Mapping page release: resident_before={} resident_after={}",
            before
                .as_ref()
                .map(|residency| format_bytes(residency.rss_bytes))
                .unwrap_or_else(|| "unavailable".to_string()),
            after
                .as_ref()
                .map(|residency| format_bytes(residency.rss_bytes))
                .unwrap_or_else(|| "unavailable".to_string())
        );
    }
    if let Some(layer) = inspect_layer.or(release_layer) {
        let mappings = model
            .tensor_mappings()
            .map_err(|error| anyhow::anyhow!(error))?;
        let selected = layer_tensor_indices(&mappings, layer);
        if selected.is_empty() {
            return Err(anyhow::anyhow!(
                "layer {layer} has no tensors named blk.{layer}.*; layer grouping uses the model's tensor naming"
            ));
        }
        let file_backed = selected
            .iter()
            .filter(|index| mappings[**index].file_backed)
            .count();
        let before = model_mapping_residency(&primary_path);
        eprintln!(
            "Layer {layer} mapping metadata: tensors={} file_backed={} anonymous={}",
            selected.len(),
            file_backed,
            selected.len() - file_backed
        );
        for index in &selected {
            let mapping = &mappings[*index];
            if mapping.file_backed {
                eprintln!(
                    "  [{index}] {}: mapping={} offset={} size={} pages=[{}, {})",
                    mapping.name,
                    mapping.mapping_index.unwrap_or(u32::MAX),
                    format_bytes(mapping.offset),
                    format_bytes(mapping.size),
                    format_bytes(mapping.page_start),
                    format_bytes(mapping.page_end)
                );
            } else {
                eprintln!(
                    "  [{index}] {}: anonymous (not file-backed; {} bytes)",
                    mapping.name,
                    format_bytes(mapping.size)
                );
            }
        }
        if release_layer.is_some() {
            let indices: Vec<i32> = selected
                .iter()
                .map(|index| {
                    i32::try_from(*index).map_err(|_| anyhow::anyhow!("tensor index exceeds i32"))
                })
                .collect::<anyhow::Result<_>>()?;
            let result = model
                .release_tensor_pages(&indices)
                .map_err(|error| anyhow::anyhow!(error))?;
            let after = model_mapping_residency(&primary_path);
            eprintln!(
                "Layer {layer} release: selected={} file_backed={} anonymous={} released={} skipped_shared={}",
                selected.len(),
                result.selected_tensors,
                result.non_file_backed_tensors,
                format_bytes(result.released_bytes),
                format_bytes(result.skipped_shared_bytes)
            );
            eprintln!(
                "Layer {layer} mapping residency: before={} after={}",
                before
                    .as_ref()
                    .map(|residency| format_bytes(residency.rss_bytes))
                    .unwrap_or_else(|| "unavailable".to_string()),
                after
                    .as_ref()
                    .map(|residency| format_bytes(residency.rss_bytes))
                    .unwrap_or_else(|| "unavailable".to_string())
            );
        }
    }
    let profile_identity = if graph_trace
        || residency_profile_load.is_some()
        || residency_profile_save.is_some()
        || prediction_history_load.is_some()
        || prediction_history_save.is_some()
    {
        let model_file_bytes = model_set.total_file_bytes();
        Some(
            ProfileIdentity::from_model_path(
                model.path(),
                model_file_bytes,
                1,
                ForgeCoreModel::native_contract_version(),
            )
            .map_err(|error| anyhow::anyhow!(error))?,
        )
    } else {
        None
    };
    let mut loaded_profile: Option<ExecutionProfile> = None;
    let mut profile_load_ns: Option<u128> = None;
    let history_load_ns: Option<u128> = None;
    if let (Some(path), Some(identity)) =
        (residency_profile_load.as_ref(), profile_identity.as_ref())
    {
        let started = Instant::now();
        let profile = load_profile(path, identity).map_err(|error| anyhow::anyhow!(error))?;
        profile_load_ns = Some(started.elapsed().as_nanos());
        eprintln!(
            "Residency profile loaded: path={} entries={} complete_observations={}",
            path.display(),
            profile.access.len(),
            profile.complete_observations
        );
        loaded_profile = Some(profile);
    }
    let mut prediction_history: Option<PredictionHistory> = None;
    if let (Some(path), Some(identity)) =
        (prediction_history_load.as_ref(), profile_identity.as_ref())
    {
        let history =
            load_prediction_history(path, identity).map_err(|error| anyhow::anyhow!(error))?;
        eprintln!(
            "Prediction history loaded: path={} records={} hits={} misses={}",
            path.display(),
            history.records.len(),
            history.hits,
            history.misses
        );
        prediction_history = Some(history);
    }
    let mut prediction_set: Option<PredictionSet> = None;
    let mut prediction_plan: Option<PredictionPlan> = None;
    let mut prediction_staging: Option<StagingExecution> = None;
    let mut prediction_metrics: Option<PredictionMetrics> = None;
    let mut page_before: Option<PageResidencySnapshot> = None;
    let mut page_after_staging: Option<PageResidencySnapshot> = None;
    let mut page_after: Option<PageResidencySnapshot> = None;
    let mut prefetch_correlation: Option<PrefetchCorrelationReport> = None;
    let mut observation_ranges: Option<Vec<PageRange>> = None;
    let mut prefetch_names: Vec<String> = Vec::new();
    let mut prediction_ns: Option<u128> = None;
    let mut planning_ns: Option<u128> = None;
    let mut staging_ns: Option<u128> = None;
    let residency_started = Instant::now();
    let mut residency_manager = if residency_policy != ResidencyPolicyArg::Off
        || residency_report
        || residency_report_json.is_some()
        || residency_profile_load.is_some()
        || residency_profile_save.is_some()
        || prediction
        || prediction_history_load.is_some()
        || prediction_history_save.is_some()
        || residency_target.is_some()
        || residency_reserve != 0
        || residency_prefetch_bytes.is_some()
        || node_dispatch_observe
    {
        let model_id = ModelId(
            std::fs::canonicalize(model.path())
                .unwrap_or_else(|_| model.path().to_path_buf())
                .display()
                .to_string(),
        );
        let mappings = model
            .tensor_mappings()
            .map_err(|error| anyhow::anyhow!(error))?;
        let inventory = ResourceInventory::from_tensor_mappings(
            model_id.clone(),
            ModelGeneration(1),
            &mappings,
        )
        .map_err(|error| anyhow::anyhow!(error))?;
        let soft_target = residency_target
            .or_else(|| (residency_policy != ResidencyPolicyArg::Off).then_some(ram_bytes));
        let policy = ResidencyPolicy {
            mode: residency_policy.mode(),
            target_bytes: soft_target,
            safety_reserve_bytes: residency_reserve,
        }
        .validate()
        .map_err(|error| anyhow::anyhow!(error))?;
        let mut manager = ResidencyManager::new(
            model_id,
            inventory,
            policy,
            ramforge_cli::supervisor::enforced_budget_bytes(),
        )
        .map_err(|error| anyhow::anyhow!(error))?;
        manager
            .bind_native_model(
                model.instance_id(),
                ForgeCoreModel::native_contract_version(),
            )
            .map_err(|error| anyhow::anyhow!(error))?;
        let lifetime = model
            .lifetime_state()
            .map_err(|error| anyhow::anyhow!(error))?;
        manager.observe_native_lifetime(
            lifetime.quiescent,
            lifetime.active_contexts,
            lifetime.inflight_contexts,
            None,
        );
        Some(manager)
    } else {
        None
    };
    let mut residency_admission: Option<AdmissionDecision> = None;
    let mut pre_operation_plan: Option<ResidencyPlan> = None;
    let mut residency_staging: Option<StagingPlan> = None;
    let mut residency_staging_result: Option<StagingResult> = None;
    if let Some(manager) = residency_manager.as_mut() {
        let observation_config = PageObservationConfig {
            max_pages: residency_observe_pages,
            max_resources: 512,
        };
        observation_ranges = if residency_observe {
            Some(manager.inventory().page_ranges(&shard_paths))
        } else {
            None
        };
        let current = process_rss()
            .or_else(|| ResidencySnapshot::capture_paths(&shard_paths).mapping_rss_bytes)
            .or(Some(manager.inventory().summary.page_bytes));
        let admission = manager.admission(current);
        residency_admission = Some(admission.clone());

        // Prediction/planning is static and does not depend on page residency.
        // It must run before observation so the selected population can be
        // sampled first without a second full observation pass.
        if prediction {
            let prediction_started = Instant::now();
            let predictions = predict_from_profile(
                &prediction_config,
                loaded_profile.as_ref(),
                manager.inventory(),
                prediction_history.as_ref(),
            );
            if prediction_history.is_none() {
                if let Some(identity) = profile_identity.clone() {
                    prediction_history = Some(PredictionHistory::new(identity));
                }
            }
            if let Some(history) = prediction_history.as_mut() {
                history.record_predictions(&predictions);
            }
            let plan = plan_predictions(
                &prediction_config,
                &predictions,
                manager.inventory(),
                current,
                manager.hard_limit_bytes(),
                manager.policy().safety_reserve_bytes,
                admission.outcome == AdmissionOutcome::Rejected,
            );
            prediction_ns = Some(prediction_started.elapsed().as_nanos());
            prefetch_names = plan
                .decisions
                .iter()
                .filter(|decision| {
                    matches!(
                        decision.action,
                        ramforge_runtime::prediction_planner::PredictiveAction::StageNow
                            | ramforge_runtime::prediction_planner::PredictiveAction::Prefetch
                    )
                })
                .map(|decision| decision.name.clone())
                .collect();
            prediction_set = Some(predictions);
            prediction_plan = Some(plan);
        } else if let Some(limit) = residency_prefetch_bytes {
            let plan = if loaded_profile.is_some() {
                manager.staging_plan_with_profile(limit, loaded_profile.as_ref())
            } else {
                manager.staging_plan(limit)
            };
            prefetch_names = plan
                .selected
                .iter()
                .filter_map(|key| {
                    manager
                        .inventory()
                        .get(*key)
                        .map(|resource| resource.name.clone())
                })
                .collect();
            residency_staging = Some(plan);
        }

        let selected_names: std::collections::BTreeSet<String> =
            prefetch_names.iter().cloned().collect();
        let observe = |ranges: &[PageRange]| {
            if selected_names.is_empty() {
                observe_page_residency(ranges, observation_config)
            } else {
                observe_page_residency_targeted(ranges, &selected_names, observation_config)
            }
        };
        page_before = observation_ranges.as_deref().map(observe);

        if prediction {
            let plan = prediction_plan
                .as_ref()
                .expect("prediction plan exists when prediction is enabled");
            eprintln!(
                "Prediction plan: predictions={} high={} medium={} low={} stage={} prefetch={} requested={} deferred={} rejected={}",
                prediction_set.as_ref().map_or(0, |set| set.predictions.len()),
                prediction_set.as_ref().map_or(0, |set| set.high_confidence),
                prediction_set.as_ref().map_or(0, |set| set.medium_confidence),
                prediction_set.as_ref().map_or(0, |set| set.low_confidence),
                plan.stage_keys.len(),
                plan.prefetch_keys.len(),
                format_bytes(plan.requested_bytes()),
                plan.deferred,
                plan.rejected
            );
            for note in &plan.notes {
                eprintln!("  prediction note: {note}");
            }
            let before = ResidencySnapshot::capture_paths(&shard_paths);
            let mut execution = execute_staging(&prediction_config, plan, |indices| {
                model
                    .prefetch_tensor_pages(indices)
                    .map_err(|error| error.to_string())
            });
            let after = ResidencySnapshot::capture_paths(&shard_paths);
            execution.mapping_before_bytes = before.mapping_rss_bytes;
            execution.mapping_after_bytes = after.mapping_rss_bytes;
            eprintln!(
                "Prediction staging: native_requested={} accepted={} mapping_before={} mapping_after={} delta={}",
                format_bytes(plan.requested_bytes()),
                format_bytes(execution.native_accepted_bytes),
                optional_bytes(before.mapping_rss_bytes),
                optional_bytes(after.mapping_rss_bytes),
                before
                    .mapping_delta(&after)
                    .map(|delta| format!("{delta:+} bytes"))
                    .unwrap_or_else(|| "unavailable".to_string())
            );
            if let Some(error) = &execution.error {
                eprintln!("  prediction staging error: {error}");
            }
            staging_ns = Some(execution.elapsed_ns);
            prediction_staging = Some(execution);
        } else if let Some(plan) = residency_staging.as_ref() {
            eprintln!(
                "Residency staging plan: selected={} requested_pages={} skipped={}",
                plan.selected.len(),
                format_bytes(plan.selected_bytes),
                format_bytes(plan.skipped_bytes)
            );
            for note in &plan.notes {
                eprintln!("  staging note: {note}");
            }
            if !plan.is_empty() {
                let indices: Vec<i32> = plan.selected.iter().map(|key| key.tensor_index).collect();
                let before = ResidencySnapshot::capture_paths(&shard_paths);
                let staging_started = Instant::now();
                let requested = model
                    .prefetch_tensor_pages(&indices)
                    .map_err(|error| anyhow::anyhow!(error))?;
                staging_ns = Some(staging_started.elapsed().as_nanos());
                let after = ResidencySnapshot::capture_paths(&shard_paths);
                eprintln!(
                    "Residency staging result: native_requested={} mapping_before={} mapping_after={} delta={}",
                    format_bytes(requested),
                    optional_bytes(before.mapping_rss_bytes),
                    optional_bytes(after.mapping_rss_bytes),
                    before
                        .mapping_delta(&after)
                        .map(|delta| format!("{delta:+} bytes"))
                        .unwrap_or_else(|| "unavailable".to_string())
                );
                residency_staging_result = Some(StagingResult {
                    requested_keys: plan.selected.clone(),
                    native_requested_bytes: requested,
                    mapping_before_bytes: before.mapping_rss_bytes,
                    mapping_after_bytes: after.mapping_rss_bytes,
                    error: None,
                });
            }
        }

        page_after_staging = observation_ranges.as_deref().map(observe);

        if page_after_staging.is_none() {
            page_after_staging = observation_ranges
                .as_ref()
                .map(|ranges| observe_page_residency(ranges, observation_config));
        }
        if !residency_report && residency_policy != ResidencyPolicyArg::Off {
            eprintln!(
                "Residency admission: {:?}; current={} soft_target={} hard_limit={} reserve={}",
                admission.outcome,
                optional_bytes(admission.current_bytes),
                optional_bytes(admission.soft_target_bytes),
                optional_bytes(admission.hard_limit_bytes),
                format_bytes(admission.safety_reserve_bytes)
            );
            for reason in &admission.reasons {
                eprintln!("  admission: {reason}");
            }
        }
        let context = OperationContext {
            required: manager.inventory().file_backed_keys(),
            pinned: Default::default(),
        };
        let planning_started = Instant::now();
        let plan = manager
            .plan_with_profile(current, &context, loaded_profile.as_ref())
            .map_err(|error| anyhow::anyhow!(error))?;
        planning_ns = Some(planning_started.elapsed().as_nanos());
        if !residency_report && residency_policy != ResidencyPolicyArg::Off {
            print_residency_plan("pre-operation", &plan);
        }
        pre_operation_plan = Some(plan);
        manager
            .begin_operation()
            .map_err(|error| anyhow::anyhow!(error))?;
    }

    let metadata = model.metadata().clone();

    let gguf = model_set.merged_model();
    let architecture = gguf
        .info()
        .architecture
        .unwrap_or_else(|| "unknown".to_string());
    if architecture.contains("deepseek") && context_config.kv_type_k != context_config.kv_type_v {
        return Err(anyhow::anyhow!(
            "MLA architectures require matching K and V cache types; got {:?} and {:?}",
            context_config.kv_type_k,
            context_config.kv_type_v
        ));
    }
    let routing_options = if routing_observe {
        if gpu_layers != 0 {
            return Err(anyhow::anyhow!(
                "expert routing observation currently requires CPU execution; remove --gpu-layers"
            ));
        }
        let info = gguf.info();
        let expert_count = info.expert_count.ok_or_else(|| {
            anyhow::anyhow!("--routing-observe requires GGUF expert_count metadata")
        })?;
        let expert_used_count = info.expert_used_count.ok_or_else(|| {
            anyhow::anyhow!("--routing-observe requires GGUF expert_used_count metadata")
        })?;
        Some(ramforge_runtime::ExpertRoutingOptions {
            max_observations: routing_max_observations,
            expert_count: u32::try_from(expert_count)
                .map_err(|_| anyhow::anyhow!("expert_count exceeds u32"))?,
            expert_used_count: u32::try_from(expert_used_count)
                .map_err(|_| anyhow::anyhow!("expert_used_count exceeds u32"))?,
        })
    } else {
        None
    };
    let architecture_support = ramforge_runtime::support::model_execution_support(&gguf);
    let raw_prompt = prompt;
    let prompt = prepare_prompt(&gguf, raw_prompt.clone(), chat, system)?;
    let tokenizer = Tokenizer::from_gguf(&gguf).map_err(|error| anyhow::anyhow!(error))?;
    let mut prompt_tokens = tokenizer.encode(&prompt, true);
    if prompt_tokens.is_empty() {
        if let Some(bos) = tokenizer.bos_id {
            prompt_tokens.push(bos);
        } else {
            return Err(anyhow::anyhow!(
                "prompt produced no tokens and the GGUF has no BOS token"
            ));
        }
    }
    if tokenizer.vocab_size() != metadata.vocab_size as usize {
        return Err(anyhow::anyhow!(
            "RAMforge tokenizer vocabulary {} does not match ForgeCore vocabulary {}",
            tokenizer.vocab_size(),
            metadata.vocab_size
        ));
    }

    let requested_ctx = ctx.unwrap_or_else(|| {
        let training = model.metadata().context_length;
        let default = training.clamp(1, 4096);
        eprintln!(
            "Context: no --ctx supplied; using {default} tokens (model training context {training}); pass --ctx to override"
        );
        default
    });
    if let Some(draft_path) = draft_model.as_ref() {
        if routing_observe {
            return Err(anyhow::anyhow!(
                "--draft-model and --routing-observe are mutually exclusive in this path"
            ));
        }
        if gpu_layers != 0 {
            return Err(anyhow::anyhow!(
                "speculative decoding currently requires CPU target execution; static GPU placement measured slower with draft verification and is not supported in this milestone"
            ));
        }
        if draft_tokens > 64 {
            return Err(anyhow::anyhow!("--draft-tokens must be at most 64"));
        }
        if temperature > 0.0 || top_k.is_some() || top_p.is_some() {
            return Err(anyhow::anyhow!(
                "speculative decoding is currently greedy-only: use --temperature 0 without --top-k/--top-p"
            ));
        }
        return run_speculative_inference(
            &model,
            &gguf,
            &tokenizer,
            &prompt_tokens,
            draft_path,
            draft_tokens,
            draft_threads.unwrap_or(threads),
            requested_ctx,
            threads,
            context_config,
            max_tokens,
            no_repack,
            no_prefetch,
            speculative_report.as_deref(),
            profile,
        );
    }
    let mut session = model
        .open_context(ForgeCoreContextOptions {
            n_ctx: Some(requested_ctx),
            n_threads: threads as usize,
            n_threads_batch: context_config.threads_batch.map(|value| value as usize),
            n_batch: context_config.batch_tokens,
            n_ubatch: context_config.ubatch_tokens,
            n_seq_max: context_config.sequence_max,
            kv_unified: context_config.kv_unified,
            n_outputs_max: None,
            n_outputs_max_per_seq: None,
            kv_type_k: context_config.kv_type_k.unwrap_or_default(),
            kv_type_v: context_config.kv_type_v.unwrap_or_default(),
            flash_attn: context_config.flash_attn.unwrap_or_default(),
            offload_kqv: context_config.offload_kqv,
            op_offload: context_config.op_offload,
            trace_max_events: graph_trace.then_some(graph_trace_events),
            routing: routing_options,
        })
        .map_err(|error| anyhow::anyhow!(error))?;
    let effective_context = session.effective_context_configuration();
    eprintln!(
        "Context configuration: requested ctx={:?} batch={:?} ubatch={:?} sequences={:?} kv={}/{} flash={}",
        Some(requested_ctx),
        context_config.batch_tokens,
        context_config.ubatch_tokens,
        context_config.sequence_max,
        effective_context.requested.kv_type_k.label(),
        effective_context.requested.kv_type_v.label(),
        effective_context.requested.flash_attn.label(),
    );
    eprintln!(
        "Effective native context: ctx={} batch={} ubatch={} sequences={} threads={}/{}",
        effective_context.effective_context_tokens,
        effective_context.effective_batch_tokens,
        effective_context.effective_ubatch_tokens,
        effective_context.effective_sequence_max,
        effective_context.effective_threads,
        effective_context.effective_threads_batch,
    );
    if node_dispatch_observe {
        session
            .set_node_dispatch_observer(Some(NodeDispatchOptions {
                max_events: node_dispatch_events,
                sample_pages: node_dispatch_sample_pages,
                sample_budget: node_dispatch_sample_budget,
                strategy: sampling_strategy,
                cache_capacity: node_dispatch_cache_capacity,
                cache_ttl_events: node_dispatch_cache_ttl,
            }))
            .map_err(|error| anyhow::anyhow!(error))?;
        eprintln!(
            "CPU node-dispatch observer: enabled max_events={} (dispatch only; not a memory read)",
            node_dispatch_events
        );
    }
    let context_length = session.context_length() as usize;
    if prompt_tokens.len() > context_length {
        return Err(anyhow::anyhow!(
            "prompt has {} tokens but ForgeCore context length is {}",
            prompt_tokens.len(),
            context_length
        ));
    }

    let load_elapsed = model_load_started.elapsed();
    let prompt_started = Instant::now();
    let mut logits =
        decode_with_residency(&mut session, &prompt_tokens, 0, residency_manager.as_mut())?;
    let prompt_elapsed = prompt_started.elapsed();
    let sampler = ramforge_runtime::sampling::Sampler::new(temperature, top_k, top_p);
    let eos_id = tokenizer.eos_id;
    let mut decoder = tokenizer.decoder();
    let mut generated_token_ids = Vec::new();
    let mut first_token_elapsed = None;
    let mut decode_started = None;
    let mut stop_reason = if max_tokens == 0 {
        "max_tokens"
    } else {
        "context_length"
    };

    eprintln!("RAMforge – ForgeCore static device inference");
    eprintln!("========================================================");
    eprintln!("Model: {}", model_path.display());
    if model_set.is_sharded() {
        eprintln!(
            "Model set: {} shards, primary={}, total_file_bytes={}",
            model_set.shards.len(),
            primary_path.display(),
            model_set.total_file_bytes()
        );
    }
    if let Some(limit) = ramforge_cli::supervisor::enforced_budget_bytes() {
        eprintln!(
            "RAM budget: {} ({} bytes; ENFORCED cgroup v2 memory.max={} bytes)",
            ram_str, ram_bytes, limit
        );
    } else {
        eprintln!(
            "RAM budget: {} ({} bytes; planning/diagnostics only for ForgeCore; pass --enforce-ram for a hard OS limit)",
            ram_str, ram_bytes
        );
    }
    eprintln!("Prompt: {:?}", raw_prompt);
    eprintln!(
        "Architecture: {} (legacy-run={}, forgecore-run={})",
        architecture,
        architecture_support.legacy_run.label(),
        architecture_support.forgecore_run.label()
    );
    if !architecture_support.is_forgecore_supported() {
        eprintln!(
            "Warning: architecture '{}' has no RAMforge-validated forgeCORE execution evidence; the request is delegated to the pinned llama.cpp runtime and may fail",
            architecture
        );
    }
    if chat {
        eprintln!("Chat template: applied (rendered {} bytes)", prompt.len());
        eprintln!("Chat prompt: {:?}", prompt);
    }
    eprintln!("Prompt tokens: {}", prompt_tokens.len());
    eprintln!("Max tokens: {}", max_tokens);
    eprintln!("Temperature: {}", temperature);
    if let Some(k) = top_k {
        eprintln!("Top-k: {}", k);
    }
    if let Some(p) = top_p {
        eprintln!("Top-p: {}", p);
    }
    eprintln!(
        "Execution backend: ForgeCore/libllama ({:?})",
        model.device().kind
    );
    eprintln!(
        "Model metadata: params={}, vocab={}, context={}, embedding={}, layers={}, heads={}, kv_heads={}",
        metadata.n_params,
        metadata.vocab_size,
        metadata.context_length,
        metadata.embedding_length,
        metadata.layer_count,
        metadata.head_count,
        metadata.kv_head_count
    );
    eprintln!("Model description: {}", metadata.description);
    eprintln!(
        "Model load mode: {} (weights file-backed when the platform supports mmap)",
        metadata.load_mode_label()
    );
    eprintln!(
        "CPU weight repacking: {}",
        metadata.weight_repacking_label()
    );
    eprintln!(
        "Context length: {} (requested {})",
        context_length,
        ctx.map(|value| value.to_string())
            .unwrap_or_else(|| "model default".to_string())
    );
    eprintln!("Selection request: {}", model.execution_config().device);
    eprintln!(
        "Selected backend/device: {} / {} ({:?}, registry_index={:?})",
        model.device().backend_id,
        model.device().id,
        model.device().kind,
        model.device().registry_index
    );
    eprintln!("Device description: {}", model.device().description);
    eprintln!(
        "Device accounting domain: {} (selection is not proof of residency)",
        model.device().accounting_domain()
    );
    eprintln!(
        "Device capabilities: model_execution={}, static_offload={}, memory_reporting={}",
        model.device().capabilities.model_execution,
        model.device().capabilities.static_model_offload,
        model.device().capabilities.memory_reporting
    );
    eprintln!(
        "Device memory: total={}, free={}",
        format_measurement(&model.device().memory_total),
        format_measurement(&model.device().memory_free)
    );
    eprintln!("ForgeCore model load: {}", format_duration(load_elapsed));
    eprintln!(
        "Actual initialized device: {} ({})",
        model.device().id,
        model.device().backend_id
    );
    eprintln!(
        "Accounting note: ForgeCore native allocations, KV state, and backend memory are not measured by RAMforge's Phase-3 resource accounting unless a safe measurement is provided"
    );
    eprintln!();

    let stdout = io::stdout();
    let mut stdout = stdout.lock();
    write!(stdout, "Assistant: ")?;
    stdout.flush()?;

    for _generation_index in 0..max_tokens {
        let current_length = prompt_tokens
            .len()
            .checked_add(generated_token_ids.len())
            .ok_or_else(|| anyhow::anyhow!("generation token count overflow"))?;
        if current_length >= context_length {
            stop_reason = "context_length";
            break;
        }

        let next_token = sampler.sample(logits.values());
        if Some(next_token) == eos_id {
            stop_reason = "eos";
            break;
        }
        generated_token_ids.push(next_token);
        if first_token_elapsed.is_none() {
            first_token_elapsed = Some(prompt_started.elapsed());
            decode_started = Some(Instant::now());
        }
        let piece = decoder.push(next_token);
        if !piece.is_empty() {
            write!(stdout, "{piece}")?;
            stdout.flush()?;
        }

        if generated_token_ids.len() >= max_tokens {
            stop_reason = "max_tokens";
            break;
        }
        let next_position = prompt_tokens
            .len()
            .checked_add(generated_token_ids.len())
            .and_then(|length| length.checked_sub(1))
            .ok_or_else(|| anyhow::anyhow!("next token position overflow"))?;
        let next_position = u32::try_from(next_position)
            .map_err(|_| anyhow::anyhow!("next token position exceeds ForgeCore's u32 limit"))?;
        logits = decode_with_residency(
            &mut session,
            &[next_token],
            next_position,
            residency_manager.as_mut(),
        )?;
    }

    let rss_after_decode = process_rss();
    let trailing = decoder.finish();
    if !trailing.is_empty() {
        write!(stdout, "{trailing}")?;
    }
    writeln!(stdout)?;
    stdout.flush()?;

    eprintln!("Generated {} tokens", generated_token_ids.len());
    eprintln!(
        "Stop reason: {} (eos_id={}, context_length={})",
        stop_reason,
        eos_id
            .map(|id| id.to_string())
            .unwrap_or_else(|| "<unavailable>".to_string()),
        context_length
    );
    if routing_observe {
        let observations = session.routing_observations();
        let summary = session.routing_summary();
        emit_routing_report(
            &gguf,
            &model,
            &observations,
            summary,
            routing_report.as_deref(),
        )?;
    }
    if verbose {
        eprintln!(
            "ForgeCore session: context_length={} vocab={} CPU threads={}",
            session.context_length(),
            session.vocab_size(),
            session.context_options().n_threads
        );
        eprintln!(
            "RAMforge retained: GGUF inspection, tokenizer, sampler, diagnostics, and planning/accounting infrastructure"
        );
    }
    let decode_elapsed = decode_started.map(|started| started.elapsed());
    let decode_tokens = generated_token_ids.len().saturating_sub(1);
    let total_generation_elapsed = prompt_started.elapsed();
    if profile {
        eprintln!(
            "Profile (RAMforge-observed wall clock; native kernel/I/O counters unavailable):"
        );
        eprintln!(
            "  Prompt processing: {} tokens in {} ({})",
            prompt_tokens.len(),
            format_duration(prompt_elapsed),
            format_rate(prompt_tokens.len(), prompt_elapsed)
        );
        eprintln!(
            "  Time to first token: {}",
            first_token_elapsed
                .map(format_duration)
                .unwrap_or_else(|| "unavailable".to_string())
        );
        match (decode_elapsed, decode_tokens) {
            (Some(elapsed), tokens) => eprintln!(
                "  Decode: {} tokens in {} ({})",
                tokens,
                format_duration(elapsed),
                format_rate(tokens, elapsed)
            ),
            (None, _) => eprintln!("  Decode: unavailable"),
        }
        eprintln!(
            "  Total after context open: {}",
            format_duration(total_generation_elapsed)
        );
        eprintln!(
            "  Model load plus tokenization: {}",
            format_duration(load_elapsed)
        );
    }
    let mut execution_profile = None;
    let mut native_context_id: Option<u64> = None;
    let mut native_execution_generation: Option<u64> = None;
    if graph_trace {
        let summary = session.trace_summary();
        let events = session.trace_events();
        let manifest = GraphManifest::from_trace(&events);
        eprintln!("Graph trace summary: {:?}", summary);
        eprintln!("Graph manifest: {:?}", manifest.summary());
        if summary
            .as_ref()
            .is_some_and(|summary| summary.executions > 1)
        {
            eprintln!(
                "Graph manifest note: capture spans multiple graph executions; merged edges are intentionally conservative and the profile analyzes each execution separately"
            );
        }
        if let Some(manager) = residency_manager.as_ref() {
            let mut profile =
                ExecutionProfile::new(manager.model_id().clone(), manager.inventory().generation);
            let trace_complete = summary
                .as_ref()
                .is_some_and(|summary| summary.dropped_events == 0);
            profile.update_from_trace(&events, trace_complete);
            eprintln!(
                "Execution profile: version={} complete={} observations={} incomplete={} tensors={} valid={}",
                profile.version,
                profile.is_complete(),
                profile.complete_observations,
                profile.incomplete_observations,
                profile.access.len(),
                profile.is_valid_for(&manager.model_id().clone(), manager.inventory().generation)
            );
            if let Some(path) = residency_profile_save.as_ref() {
                let identity = profile_identity
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("profile save requires a model identity"))?;
                profile
                    .save_json_file(identity, path)
                    .map_err(|error| anyhow::anyhow!(error))?;
                eprintln!(
                    "Residency profile saved: path={} entries={}",
                    path.display(),
                    profile.access.len()
                );
            }
            if prediction {
                if profile.is_valid_for(&manager.model_id().clone(), manager.inventory().generation)
                {
                    if let (Some(set), Some(plan)) =
                        (prediction_set.as_ref(), prediction_plan.as_ref())
                    {
                        let metrics = evaluate_predictions(
                            set,
                            &profile,
                            manager.inventory(),
                            plan,
                            prediction_staging.as_ref(),
                            prediction_config.lookahead,
                        );
                        if let Some(history) = prediction_history.as_mut() {
                            history.record_feedback(set, &profile, &plan.staged_bytes_by_name);
                            history.record_evaluation(&metrics);
                            let summary = history.summary();
                            eprintln!(
                                "Prediction evaluation: matched={} within_horizon={} precision_bps={:?} recall_bps={:?} fpr_bps={:?} accepted_resources={:?} followed_by_access={:?} not_followed={:?} observed_residency={:?}",
                                metrics.matched_observed,
                                metrics.matched_within_horizon,
                                metrics.precision_bps,
                                metrics.recall_bps,
                                metrics.false_positive_rate_bps,
                                metrics.prefetch_accepted_resources,
                                metrics.prefetch_followed_by_observed_access,
                                metrics.prefetch_not_followed_by_observed_access,
                                metrics.prefetch_observed_residency_resources
                            );
                            eprintln!(
                                "Prediction history: hits={} misses={} within_horizon={} staged_requests={} accepted_bytes={} followed_by_access={} wasted_bytes={} accuracy_bps={:?}",
                                summary.hits,
                                summary.misses,
                                summary.matched_within_horizon,
                                summary.staged_requests,
                                summary.prefetch_accepted_bytes,
                                summary.prefetch_followed_by_access,
                                summary.wasted_bytes,
                                summary.accuracy_bps
                            );
                        }
                        prediction_metrics = Some(metrics);
                    }
                }
                if let Some(path) = prediction_history_save.as_ref() {
                    let history = prediction_history.as_ref().ok_or_else(|| {
                        anyhow::anyhow!("prediction history save requested without a history")
                    })?;
                    history.save(path).map_err(|error| anyhow::anyhow!(error))?;
                    eprintln!(
                        "Prediction history saved: path={} records={}",
                        path.display(),
                        history.records.len()
                    );
                }
            }
            execution_profile = Some(profile);
        }
        let unknown = manifest
            .last_use
            .values()
            .filter(|last| last.status == LastUseStatus::Unknown)
            .count();
        eprintln!(
            "Graph last-use: graph_order={} unknown={} intra_decode_safe={}",
            manifest.last_use.len().saturating_sub(unknown),
            unknown,
            manifest.intra_decode_safe
        );
        if graph_trace_detail {
            for event in &events {
                eprintln!(
                    "  trace exec={} seq={} phase={:?} completion={:?} name={:?} op={:?} bytes={} deps={:?}",
                    event.execution_id,
                    event.sequence,
                    event.phase,
                    event.completion,
                    event.node_name,
                    event.op_name,
                    event.bytes,
                    event.dependencies
                );
            }
        }
    }
    let mut node_dispatch_observation: Option<NodeDispatchObservation> = None;
    if node_dispatch_observe {
        let summary = session.node_dispatch_summary();
        let events = session.take_node_dispatch_events();
        if let Some(summary) = summary {
            let names: std::collections::BTreeMap<String, usize> = residency_manager
                .as_ref()
                .map(|manager| {
                    let mut counts = std::collections::BTreeMap::new();
                    for resource in &manager.inventory().resources {
                        *counts.entry(resource.name.clone()).or_insert(0) += 1;
                    }
                    counts
                })
                .unwrap_or_default();
            let unique_names: std::collections::BTreeSet<String> = names
                .iter()
                .filter(|(_, count)| **count == 1)
                .map(|(name, _)| name.clone())
                .collect();
            let expected_model = residency_manager
                .as_ref()
                .and_then(|manager| manager.native_model_instance());
            let expected_context = session.lifetime_state().ok().map(|state| state.context_id);
            let mut matched = std::collections::BTreeSet::new();
            let mut attributed_events = 0usize;
            let mut unattributed_events = 0usize;
            let mut source_truncated_events = 0usize;
            let mut node_name_truncated_events = 0usize;
            let mut identity_mismatches = 0usize;
            let mut sampled_sources = 0usize;
            let mut requested_pages = 0u64;
            let mut sampled_pages = 0u64;
            let mut unsampled_pages = 0u64;
            let mut skipped_pages = 0u64;
            let mut budget_excluded_pages = 0u64;
            let mut referenced_pages = 0u64;
            let mut resident_pages = 0u64;
            let mut nonresident_pages = 0u64;
            let mut unknown_pages = 0u64;
            let mut failed_pages = 0u64;
            let mut partial_samples = 0usize;
            let mut sampling_errors = 0usize;
            let mut unsupported_samples = 0usize;
            let mut truncated_samples = 0usize;
            let mut fresh_sampled_pages = 0u64;
            let mut reused_pages = 0u64;
            for event in &events {
                if expected_model.is_some_and(|id| id != event.model_instance_id)
                    || expected_context.is_some_and(|id| id != event.context_id)
                {
                    identity_mismatches += 1;
                }
                let event_matched = event
                    .source_names
                    .iter()
                    .filter(|name| unique_names.contains(*name))
                    .cloned()
                    .collect::<Vec<_>>();
                if event_matched.is_empty()
                    && event
                        .node_name
                        .as_ref()
                        .is_some_and(|name| unique_names.contains(name))
                {
                    if let Some(name) = &event.node_name {
                        matched.insert(name.clone());
                    }
                    attributed_events += 1;
                } else if event_matched.is_empty() {
                    unattributed_events += 1;
                } else {
                    attributed_events += 1;
                    matched.extend(event_matched);
                }
                for source in &event.source_samples {
                    referenced_pages = referenced_pages.saturating_add(source.requested_pages);
                    if event.dispatch_sample.is_some() && source.requested_pages > 0 {
                        sampled_sources += 1;
                    }
                }
                if let Some(sample) = event.dispatch_sample {
                    requested_pages = requested_pages.saturating_add(sample.requested_pages);
                    sampled_pages = sampled_pages.saturating_add(sample.sampled_pages);
                    unsampled_pages = unsampled_pages.saturating_add(sample.unsampled_pages);
                    skipped_pages = skipped_pages.saturating_add(sample.skipped_pages);
                    budget_excluded_pages =
                        budget_excluded_pages.saturating_add(sample.budget_excluded_pages);
                    fresh_sampled_pages =
                        fresh_sampled_pages.saturating_add(sample.fresh_sampled_pages);
                    reused_pages = reused_pages.saturating_add(sample.reused_pages);
                    resident_pages = resident_pages.saturating_add(sample.resident_pages);
                    nonresident_pages = nonresident_pages.saturating_add(sample.nonresident_pages);
                    unknown_pages = unknown_pages.saturating_add(sample.unknown_pages);
                    failed_pages = failed_pages.saturating_add(sample.failed_pages);
                    if sample.status == PageSampleStatus::Partial {
                        partial_samples += 1;
                    }
                    if matches!(
                        sample.status,
                        PageSampleStatus::Error
                            | PageSampleStatus::Unsupported
                            | PageSampleStatus::Stale
                            | PageSampleStatus::Missing
                    ) || (sample.status == PageSampleStatus::Unknown && sample.error != 0)
                    {
                        sampling_errors += 1;
                    }
                    if sample.status == PageSampleStatus::Unsupported {
                        unsupported_samples += 1;
                    }
                    if sample.truncated {
                        truncated_samples += 1;
                    }
                }
                source_truncated_events += usize::from(event.sources_truncated);
                node_name_truncated_events += usize::from(event.node_name_truncated);
            }
            let mut notes = vec![
                "dispatch-start events; not proof of tensor reads, page faults, I/O, completion, or release safety".to_string(),
                "source-name attribution requires an exact unique match to the model inventory".to_string(),
            ];
            if identity_mismatches > 0 {
                notes.push(format!(
                    "{identity_mismatches} events did not match the active model/context identity"
                ));
            }
            if node_dispatch_detail {
                for event in &events {
                    eprintln!(
                        "  dispatch exec={} seq={} node={}/{} threads={} name={:?} op={:?} sources={:?}",
                        event.execution_sequence,
                        event.event_sequence,
                        event.node_index,
                        event.node_count,
                        event.n_threads,
                        event.node_name,
                        event.op_name,
                        event.source_names
                    );
                }
            }
            eprintln!(
                "CPU node-dispatch: events={} dropped={} retained={} attributed_events={} unattributed_events={} matched_resources={} max_events={}",
                summary.events,
                summary.dropped_events,
                summary.retained_events,
                attributed_events,
                unattributed_events,
                matched.len(),
                summary.max_events
            );
            node_dispatch_observation = Some(NodeDispatchObservation {
                summary,
                events,
                attributed_events,
                unattributed_events,
                matched_resources: matched.len(),
                source_truncated_events,
                node_name_truncated_events,
                identity_mismatches,
                sampled_sources,
                requested_pages,
                sampled_pages,
                unsampled_pages,
                skipped_pages,
                budget_excluded_pages,
                referenced_pages,
                budget_total: summary.budget_total,
                budget_remaining: summary.budget_remaining,
                resident_pages,
                nonresident_pages,
                unknown_pages,
                failed_pages,
                partial_samples,
                sampling_errors,
                unsupported_samples,
                truncated_samples,
                sampling_complete: sampled_pages > 0
                    && partial_samples == 0
                    && sampling_errors == 0
                    && truncated_samples == 0,
                sampling_enabled: node_dispatch_sample_pages > 0 && node_dispatch_sample_budget > 0,
                sampling_strategy: format!("{sampling_strategy:?}").to_lowercase(),
                fresh_sampled_pages,
                reused_pages,
                cache_reuses: summary.cache_reuses,
                cache_skips: summary.cache_skips,
                cache_evictions: summary.cache_evictions,
                notes,
            });
        }
    }
    if let Ok(lifetime) = session.lifetime_state() {
        native_context_id = Some(lifetime.context_id);
        native_execution_generation = Some(lifetime.execution_generation);
    }
    let synchronization_started = Instant::now();
    session.synchronize();
    let synchronization_ns = Some(synchronization_started.elapsed().as_nanos());
    let end_to_end_ns = run_started.elapsed().as_nanos();
    drop(session);

    let mut post_operation_plan = None;
    let mut residency_application = None;
    let mut residency_before = None;
    let mut residency_after = None;
    if let Some(manager) = residency_manager.as_mut() {
        let native_lifetime = model
            .lifetime_state()
            .map_err(|error| anyhow::anyhow!(error))?;
        manager.observe_native_lifetime(
            native_lifetime.quiescent,
            native_lifetime.active_contexts,
            native_lifetime.inflight_contexts,
            native_execution_generation,
        );
        if !native_lifetime.quiescent || native_lifetime.active_contexts != 0 {
            eprintln!(
                "Residency native guard: quiescent={} active_contexts={} inflight_contexts={}",
                native_lifetime.quiescent,
                native_lifetime.active_contexts,
                native_lifetime.inflight_contexts
            );
        }
        let before = ResidencySnapshot::capture_paths(&shard_paths);
        let current = before
            .process_rss_bytes
            .or(before.mapping_rss_bytes)
            .or(Some(manager.inventory().summary.page_bytes));
        let plan = manager
            .plan_with_profile(
                current,
                &OperationContext::default(),
                execution_profile
                    .as_ref()
                    .filter(|profile| {
                        profile.is_valid_for(
                            &manager.model_id().clone(),
                            manager.inventory().generation,
                        )
                    })
                    .or(loaded_profile.as_ref()),
            )
            .map_err(|error| anyhow::anyhow!(error))?;
        if !residency_report && residency_policy != ResidencyPolicyArg::Off {
            print_residency_plan("post-operation", &plan);
        }
        post_operation_plan = Some(plan);
        residency_before = Some(before);
        if residency_policy.applies() && manager.last_plan().is_some_and(|plan| !plan.is_noop()) {
            match manager.apply_last_plan(|indices| {
                model
                    .release_tensor_pages(indices)
                    .map_err(|error| error.to_string())
            }) {
                Ok(application) => residency_application = Some(application),
                Err(ManagerError::Release(message)) => {
                    residency_application = manager.application().cloned();
                    eprintln!("Residency application incomplete: {message}");
                }
                Err(error) => return Err(anyhow::anyhow!(error)),
            }
        }
        residency_after = Some(ResidencySnapshot::capture_paths(&shard_paths));
    }

    if let Some(ranges) = observation_ranges.as_ref() {
        let selected_names: std::collections::BTreeSet<String> =
            prefetch_names.iter().cloned().collect();
        page_after = Some(if selected_names.is_empty() {
            observe_page_residency(
                ranges,
                PageObservationConfig {
                    max_pages: residency_observe_pages,
                    max_resources: 512,
                },
            )
        } else {
            observe_page_residency_targeted(
                ranges,
                &selected_names,
                PageObservationConfig {
                    max_pages: residency_observe_pages,
                    max_resources: 512,
                },
            )
        });
        if let (Some(before), Some(after_staging)) =
            (page_before.as_ref(), page_after_staging.as_ref())
        {
            let observed_names = execution_profile.as_ref().map(|profile| {
                profile
                    .access
                    .keys()
                    .cloned()
                    .collect::<std::collections::BTreeSet<_>>()
            });
            prefetch_correlation = Some(correlate_prefetch_residency(
                &prefetch_names,
                before,
                after_staging,
                observed_names.as_ref(),
            ));
        }
    }

    if residency_report || residency_report_json.is_some() {
        if let (Some(manager), Some(admission), Some(before), Some(after)) = (
            residency_manager.as_ref(),
            residency_admission.clone(),
            residency_before.clone(),
            residency_after.clone(),
        ) {
            let report = ResidencyReport {
                model_id: manager.model_id().clone(),
                generation: manager.inventory().generation,
                inventory: manager.inventory().summary,
                admission,
                pre_plan: pre_operation_plan.clone(),
                post_plan: post_operation_plan.clone(),
                application: residency_application.clone(),
                staging: residency_staging.clone(),
                staging_result: residency_staging_result.clone(),
                profile: execution_profile
                    .clone()
                    .filter(|profile| {
                        profile.is_valid_for(
                            &manager.model_id().clone(),
                            manager.inventory().generation,
                        )
                    })
                    .or_else(|| loaded_profile.clone()),
                profile_source: if execution_profile.as_ref().is_some_and(|profile| {
                    profile
                        .is_valid_for(&manager.model_id().clone(), manager.inventory().generation)
                }) {
                    "current_trace".to_string()
                } else if loaded_profile.is_some() {
                    "loaded_file".to_string()
                } else if execution_profile.is_some() {
                    "invalid_trace".to_string()
                } else {
                    "none".to_string()
                },
                profile_identity: profile_identity.clone(),
                native_model_instance: manager.native_model_instance(),
                native_contract_version: manager.native_contract_version(),
                native_quiescent: manager.native_quiescent(),
                native_context_id,
                native_execution_generation,
                minor_faults_before_load,
                major_faults_before_load,
                lifetime_counts: manager.lifetime_counts(),
                prediction_set: prediction_set.clone(),
                prediction_plan: prediction_plan.clone(),
                prediction_staging: prediction_staging.clone(),
                prediction_metrics: prediction_metrics.clone(),
                prediction_history: prediction_history.as_ref().map(|history| history.summary()),
                page_before: page_before.clone(),
                page_after_staging: page_after_staging.clone(),
                page_after: page_after.clone(),
                prefetch_correlation: prefetch_correlation.clone(),
                node_dispatch: node_dispatch_observation.clone(),
                execution_timing: ExecutionTiming {
                    model_load_ns: Some(native_model_load_ns),
                    profile_load_ns,
                    history_load_ns,
                    prediction_ns,
                    planning_ns,
                    staging_ns,
                    observation_ns: [
                        page_before.as_ref().map(|value| value.elapsed_ns),
                        page_after_staging.as_ref().map(|value| value.elapsed_ns),
                        page_after.as_ref().map(|value| value.elapsed_ns),
                    ]
                    .into_iter()
                    .flatten()
                    .reduce(|left, right| left.saturating_add(right)),
                    inference_ns: Some(total_generation_elapsed.as_nanos()),
                    synchronization_ns,
                    end_to_end_ns,
                },
                ledger: MemoryLedger::from_inventory(
                    manager.model_id().clone(),
                    manager.inventory().generation,
                    &manager.inventory().summary,
                    &before,
                    residency_staging.as_ref(),
                    residency_staging_result.as_ref(),
                ),
                before,
                after,
                timing: OperationTiming {
                    prompt_tokens: prompt_tokens.len(),
                    generated_tokens: generated_token_ids.len(),
                    first_token_elapsed,
                    prompt_elapsed: Some(prompt_elapsed),
                    decode_elapsed,
                    total_elapsed: Some(total_generation_elapsed),
                    stop_reason: stop_reason.to_string(),
                    output_fingerprint: token_fingerprint(&generated_token_ids),
                },
                elapsed: residency_started.elapsed(),
            };
            if residency_report {
                print_residency_report(&report);
            }
            if let Some(path) = residency_report_json.as_ref() {
                let value = residency_report_json_value(&report);
                let encoded = serde_json::to_vec_pretty(&value)
                    .map_err(|error| anyhow::anyhow!("serialize residency report: {error}"))?;
                std::fs::write(path, encoded).map_err(|error| {
                    anyhow::anyhow!("write residency JSON report '{}': {error}", path.display())
                })?;
                eprintln!("Residency JSON report: {}", path.display());
            }
        }
    } else if residency_policy != ResidencyPolicyArg::Off {
        let pre_selected = pre_operation_plan
            .as_ref()
            .map(|plan| plan.selected.len())
            .unwrap_or(0);
        let post_selected = post_operation_plan
            .as_ref()
            .map(|plan| plan.selected.len())
            .unwrap_or(0);
        let released = residency_application
            .as_ref()
            .and_then(|application| application.native_result.as_ref())
            .map(|result| result.released_bytes)
            .unwrap_or(0);
        eprintln!(
            "Residency: policy={:?} pre_selected={} post_selected={} applied={} released={}",
            residency_policy,
            pre_selected,
            post_selected,
            residency_application.is_some(),
            format_bytes(released)
        );
    }
    if memory_report {
        let mut report = ForgeCoreMemoryReport::new(
            ram_bytes,
            gguf.total_tensor_bytes(),
            metadata.size_bytes,
            rss_before_load,
            rss_after_load,
            rss_after_decode,
            model.device(),
        );
        if let Some(stats) = ramforge_cli::supervisor::child_report_stats() {
            report = report.with_cgroup(stats);
        }
        report = report.with_load_mode(metadata.load_mode_label());
        report = report.with_weight_repacking(metadata.weight_repacking_label());
        if let Some(residency) = model_mapping_residency(&primary_path) {
            report = report.with_model_residency(residency);
        }
        output_forgecore_memory_report(&report);
    }

    Ok(())
}

fn run_profile_inspect(
    path: &std::path::Path,
    model: Option<&std::path::Path>,
    inventory_generation: u64,
    json: bool,
) -> anyhow::Result<()> {
    let inspection = inspect_profile(path).map_err(|error| anyhow::anyhow!(error))?;
    let valid = true;
    if let Some(model_path) = model {
        let model_set = discover_model_set(model_path)
            .map_err(|error| anyhow::anyhow!("discover model set: {error}"))?;
        let model_bytes = model_set.total_file_bytes();
        let identity = ProfileIdentity::from_model_path(
            model_path,
            model_bytes,
            inventory_generation,
            ForgeCoreModel::native_contract_version(),
        )
        .map_err(|error| anyhow::anyhow!(error))?;
        if let Err(error) = load_profile(path, &identity) {
            if json {
                println!(
                    "{}",
                    serde_json::json!({
                        "valid": false,
                        "error": error.to_string(),
                        "inspection": format!("{inspection:?}"),
                    })
                );
                return Ok(());
            }
            return Err(anyhow::anyhow!(error));
        }
    }
    if json {
        println!(
            "{}",
            serde_json::json!({
                "valid": valid,
                "schema_version": inspection.schema_version,
                "kind": inspection.kind,
                "profile_version": inspection.profile_version,
                "entries": inspection.entries,
                "complete_observations": inspection.complete_observations,
                "incomplete_observations": inspection.incomplete_observations,
                "invalidated": inspection.invalidated,
                "identity": inspection.identity,
                "model_identity_validated": model.is_some(),
            })
        );
    } else {
        println!("Profile: {}", path.display());
        println!(
            "  schema={} kind={} profile_version={} valid={}",
            inspection.schema_version, inspection.kind, inspection.profile_version, valid
        );
        println!(
            "  entries={} complete_observations={} incomplete_observations={} invalidated={}",
            inspection.entries,
            inspection.complete_observations,
            inspection.incomplete_observations,
            inspection.invalidated
        );
        println!("  model={}", inspection.identity.model_path);
        println!(
            "  model_size_bytes={} model_modified_unix_ns={:?}",
            inspection.identity.model_size_bytes, inspection.identity.model_modified_unix_ns
        );
        println!(
            "  inventory_generation={} native_contract={}",
            inspection.identity.inventory_generation, inspection.identity.native_contract_version
        );
        println!("  model_identity_validated={}", model.is_some());
    }
    Ok(())
}

fn run_simulation(
    budget: &str,
    window: &str,
    scenario_name: &str,
    wrong_history: bool,
    json: bool,
) -> anyhow::Result<()> {
    use ramforge_runtime::prediction_sim::{simulate, standard_scenarios};
    let budget =
        parse_memory_size(budget).map_err(|error| anyhow::anyhow!("invalid --budget: {error}"))?;
    let window =
        parse_memory_size(window).map_err(|error| anyhow::anyhow!("invalid --window: {error}"))?;
    let mut scenarios = standard_scenarios(budget, window.min(budget));
    if wrong_history {
        scenarios.retain(|scenario| scenario.name == "incorrect-prediction");
    } else if scenario_name != "all" {
        scenarios.retain(|scenario| scenario.name == scenario_name);
    }
    if scenarios.is_empty() {
        return Err(anyhow::anyhow!(
            "unknown simulation scenario '{}'; use --scenario all or one of: useful, already-resident, no-residency-effect, predicted-never-accessed, incorrect-prediction, incorrect-already-resident, late-prefetch, staging-rejected, deferred-then-accessed, evicted-before-access, unknown-initial, unknown-effect, overlapping-duplicate, constrained-competition, observation-overhead, prediction-cost-worse",
            scenario_name
        ));
    }
    if json {
        let reports = scenarios
            .iter()
            .map(|scenario| {
                let comparison = simulate(scenario).map_err(|error| anyhow::anyhow!(error))?;
                Ok::<_, anyhow::Error>(sim_comparison_json(&comparison))
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        println!(
            "{}",
            serde_json::json!({
                "schema_version": 1,
                "kind": "ramforge.prediction_simulation",
                "simulation_only": true,
                "scenarios": reports,
            })
        );
    } else {
        for scenario in &scenarios {
            let comparison = simulate(scenario).map_err(|error| anyhow::anyhow!(error))?;
            print_sim_comparison(scenario.name.as_str(), &comparison);
        }
    }
    Ok(())
}

fn sim_result_json(result: &ramforge_runtime::prediction_sim::SimResult) -> serde_json::Value {
    serde_json::json!({
        "strategy": result.strategy,
        "initial_resident_bytes": result.initial_resident_bytes,
        "initial_nonresident_bytes": result.initial_nonresident_bytes,
        "initial_unknown_bytes": result.initial_unknown_bytes,
        "predicted_resources": result.predicted_resources,
        "correct_predictions": result.correct_predictions,
        "false_positives": result.false_positives,
        "false_negatives": result.false_negatives,
        "precision_bps": result.precision_bps,
        "recall_bps": result.recall_bps,
        "staged_bytes": result.staged_bytes,
        "newly_resident_bytes": result.newly_resident_bytes,
        "redundant_staged_bytes": result.redundant_staged_bytes,
        "ineffective_staged_bytes": result.ineffective_staged_bytes,
        "wasted_staged_bytes": result.wasted_staged_bytes,
        "deferred_bytes": result.deferred_bytes,
        "rejected_bytes": result.rejected_bytes,
        "evicted_before_access_bytes": result.evicted_before_access_bytes,
        "reread_bytes": result.reread_bytes,
        "peak_resident_bytes": result.peak_resident_bytes,
        "budget_violations": result.budget_violations,
        "observation_mode": result.observation_mode,
        "observation_page_budget": result.observation_page_budget,
        "targeted_pages_available": result.targeted_pages_available,
        "targeted_pages_sampled": result.targeted_pages_sampled,
        "general_pages_available": result.general_pages_available,
        "general_pages_sampled": result.general_pages_sampled,
        "selected_resources_fully_observed": result.selected_resources_fully_observed,
        "selected_resources_partially_observed": result.selected_resources_partially_observed,
        "selected_resources_not_observed": result.selected_resources_not_observed,
        "before_access_observation_available": result.before_access_observation_available,
        "cache_condition": result.cache_condition,
        "prediction_cost_ns": result.prediction_cost_ns,
        "planning_cost_ns": result.planning_cost_ns,
        "observation_cost_ns": result.observation_cost_ns,
        "staging_cost_ns": result.staging_cost_ns,
        "reread_cost_ns": result.reread_cost_ns,
        "execution_cost_ns": result.execution_cost_ns,
        "synchronization_cost_ns": result.synchronization_cost_ns,
        "total_end_to_end_ns": result.total_end_to_end_ns,
        "net_benefit_ns": result.net_benefit_ns,
        "improved": result.improved,
        "benefit_known": result.benefit_known,
        "notes": result.notes,
    })
}

fn sim_comparison_json(
    comparison: &ramforge_runtime::prediction_sim::SimComparison,
) -> serde_json::Value {
    serde_json::json!({
        "scenario": comparison.scenario,
        "baseline": sim_result_json(&comparison.baseline),
        "reactive": sim_result_json(&comparison.reactive),
        "predictive": sim_result_json(&comparison.predictive),
        "conservative": sim_result_json(&comparison.conservative),
        "aggressive": sim_result_json(&comparison.aggressive),
    })
}

fn print_sim_comparison(
    scenario: &str,
    comparison: &ramforge_runtime::prediction_sim::SimComparison,
) {
    use ramforge_runtime::prediction_sim::SimStrategy;
    println!("Simulation: {scenario} (simulation only, not hardware evidence)");
    for strategy in [
        SimStrategy::Baseline,
        SimStrategy::Reactive,
        SimStrategy::Predictive,
        SimStrategy::Conservative,
        SimStrategy::Aggressive,
    ] {
        let result = comparison.result(strategy);
        println!(
            "  {:<11} total_ns={} net_benefit_ns={} improved={} known={} observed={} targeted={}/{} cache={} predicted={} correct={} fp={} fn={} staged={} new_resident={} redundant={} ineffective={} wasted={} evicted={} reread={} peak={} violations={}",
            result.strategy,
            result.total_end_to_end_ns,
            result.net_benefit_ns,
            result.improved,
            result.benefit_known,
            result.observation_mode,
            result.targeted_pages_sampled,
            result.targeted_pages_available,
            result.cache_condition,
            result.predicted_resources,
            result.correct_predictions,
            result.false_positives,
            result.false_negatives,
            result.staged_bytes,
            result.newly_resident_bytes,
            result.redundant_staged_bytes,
            result.ineffective_staged_bytes,
            result.wasted_staged_bytes,
            result.evicted_before_access_bytes,
            result.reread_bytes,
            result.peak_resident_bytes,
            result.budget_violations
        );
    }
}

fn output_support() {
    use ramforge_runtime::support::{
        execution_architectures, forgecore_execution_architectures, ARCHITECTURES, QUANTIZATIONS,
    };

    println!("RAMforge capability registry");
    println!("Architecture support:");
    println!(
        "  {:<10} {:<9} {:<9} {:<12} {:<24} Tokenizer",
        "Architecture", "Inspect", "Plan", "Legacy run", "ForgeCore/libllama run"
    );
    for capability in ARCHITECTURES {
        println!(
            "  {:<10} {:<9} {:<9} {:<12} {:<24} {}",
            capability.name,
            yes_no(capability.inspect),
            yes_no(capability.plan),
            capability.legacy_run.label(),
            capability.forgecore_run.label(),
            capability.tokenizer
        );
        println!("    {}", capability.notes);
    }
    println!();
    println!(
        "  Legacy execution architectures: [{}]",
        execution_architectures().join(", ")
    );
    println!(
        "  Validated forgeCORE/libllama architectures: [{}]",
        forgecore_execution_architectures().join(", ")
    );
    println!();
    println!("Quantization support (RAMforge legacy executor):");
    for capability in QUANTIZATIONS {
        println!(
            "  {:<18} inference={}",
            capability.name,
            yes_no(capability.inference)
        );
    }
    println!();
    println!("Inspection/planning are generic GGUF operations and do not imply execution support.");
    println!("Legacy run=yes is architecture-level; tensor-format support is model-specific. Use `inspect` or `plan` for the final legacy-execution verdict.");
    println!("ForgeCore/libllama run=yes means real-model execution has been validated for at least one fixture of that architecture. The backend delegates tensor-type support to the pinned native runtime; it does not use RAMforge's legacy quantization list.");
    println!();
    let capabilities = ResidencyCapabilities::current();
    println!("Residency capabilities (CPU baseline):");
    println!(
        "  tensor metadata: {:?}",
        capabilities.tensor_mapping_metadata
    );
    println!(
        "  file-backed page release: {:?}",
        capabilities.file_backed_release
    );
    println!("  page prefetch: {:?}", capabilities.page_prefetch);
    println!("  policy profiles: off, observe, conservative, memory-bound, reuse-aware, active (compatibility)");
    println!(
        "  memory ledger/reconciliation: supported; KV/scratch/runtime remain explicitly unknown"
    );
    println!("  operation reports: human-readable and versioned JSON schema 1");
    println!(
        "  execution profiles: bounded/versioned; optional validated persistence via --residency-profile-load/save"
    );
    println!("  graph trace: {:?}", capabilities.graph_trace);
    println!(
        "  graph dependency analysis: {:?}",
        capabilities.graph_dependency_analysis
    );
    println!(
        "  proven last-use completion: {:?}",
        capabilities.proven_last_use_completion
    );
    println!(
        "  native lifetime contract: {:?}",
        capabilities.native_lifetime_contract
    );
    println!(
        "  predictive staging: {:?}",
        capabilities.predictive_staging
    );
    println!(
        "  prediction history: {:?}",
        capabilities.prediction_history
    );
    println!(
        "  context-owned resource release: {:?}",
        capabilities.context_owned_release
    );
    println!(
        "  between-operation residency: {:?}",
        capabilities.between_operation_residency
    );
    println!(
        "  intra-decode residency: {:?}",
        capabilities.intra_decode_residency
    );
    println!(
        "  hard cgroup enforcement: {:?}",
        capabilities.hard_cgroup_enforcement
    );
    println!("  CPU execution: {:?}", capabilities.cpu_execution);
    println!("  GPU execution: {:?}", capabilities.gpu_execution);
    println!("  Intra-decode residency is unsupported by the pinned native callback contract; between-operation streaming remains the safe mode.");
}

fn output_generation_profile(
    profile: &ramforge_runtime::inference::GenerationProfile,
    model_load_elapsed: Duration,
) {
    let runtime = &profile.runtime;
    eprintln!();
    eprintln!("Generation profile:");
    eprintln!("  Tokens: {}", runtime.tokens);
    eprintln!("  Model startup: {}", format_duration(model_load_elapsed));
    eprintln!("  Generation total: {}", format_duration(runtime.total));
    if let Some(average) = profile.average_token_latency() {
        eprintln!(
            "  Average per generated token: {}",
            format_duration(average)
        );
    }
    eprintln!(
        "  Maximum token loop: {}",
        format_duration(runtime.max_token_latency)
    );
    eprintln!(
        "  Logical tensor reads: {}",
        profile.io.logical_tensor_reads
    );
    eprintln!(
        "  Logical tensor bytes: {}",
        format_bytes(profile.io.logical_tensor_bytes)
    );
    eprintln!("  Physical GGUF reads: {}", profile.io.read_operations);
    eprintln!(
        "  Physical GGUF bytes: {}",
        format_bytes(profile.io.bytes_read)
    );
    eprintln!("  Physical seeks: {}", profile.io.seek_operations);
    eprintln!("  Seeks safely avoided: {}", profile.io.seeks_avoided);
    eprintln!("  GGUF read failures: {}", profile.io.read_failures);
    eprintln!(
        "  Coalesced physical ranges: {}",
        profile.io.coalesced_ranges
    );
    eprintln!(
        "  Coalesced gap overhead: {}",
        format_bytes(profile.io.coalesced_gap_bytes)
    );
    eprintln!("  Read-buffer reuses: {}", profile.io.read_buffer_reuses);
    eprintln!("  Read-buffer growths: {}", profile.io.read_buffer_growths);
    eprintln!(
        "  Grouped quantized copies: {}",
        runtime.grouped_quantized_copy_count
    );
    eprintln!(
        "  Grouped quantized copy bytes: {}",
        format_bytes(runtime.grouped_quantized_copy_bytes)
    );
    eprintln!("  Prompt token forwards: {}", runtime.prompt_forwards);
    eprintln!("  Decode token forwards: {}", runtime.decode_forwards);
    eprintln!(
        "  Terminal forwards skipped: {}",
        runtime.terminal_forwards_skipped
    );
    eprintln!("  Layer loads: {}", runtime.layer_loads);
    eprintln!("  Layer releases: {}", runtime.layer_releases);
    eprintln!("  Layer-cache hits: {}", runtime.cache_hits);
    eprintln!(
        "  Layer-cache misses (disk loads): {}",
        runtime.cache_misses
    );
    eprintln!("  Layer-cache evictions: {}", runtime.cache_evictions);
    eprintln!(
        "  Cached layers: current={} peak={}",
        runtime.cached_layer_count, runtime.peak_cached_layer_count
    );
    eprintln!(
        "  Layer-cache bytes: current={} peak={} capacity={}",
        format_bytes(runtime.cache_bytes),
        format_bytes(runtime.peak_cache_bytes),
        format_bytes(profile.layer_cache_capacity_bytes)
    );
    eprintln!(
        "  Peak RAMforge-managed memory: {}",
        format_bytes(profile.ramforge_peak_bytes)
    );
    if !profile.tensor_reads.is_empty() {
        eprintln!("  Top tensor reads by volume:");
        for tensor in profile.tensor_reads.iter().take(12) {
            eprintln!(
                "    {}: {} reads, {}{}",
                tensor.name,
                tensor.read_operations,
                format_bytes(tensor.bytes_read),
                if tensor.read_failures > 0 {
                    " (includes failures)"
                } else {
                    ""
                }
            );
        }
    }
    eprintln!();
    eprintln!("Measured timings (some detailed categories are subsets of layer time):");
    eprintln!(
        "  GGUF read path:           {}",
        format_duration(profile.io.elapsed)
    );
    eprintln!(
        "  Prompt/prefill:           {}",
        format_duration(runtime.prompt)
    );
    eprintln!(
        "  Layer loading:            {}",
        format_duration(runtime.layer_load)
    );
    eprintln!(
        "  Layer compute:            {}",
        format_duration(runtime.layer_compute)
    );
    eprintln!(
        "  Layer release:            {}",
        format_duration(runtime.layer_release)
    );
    eprintln!(
        "  Tensor construction:      {}",
        format_duration(runtime.tensor_construction)
    );
    eprintln!(
        "  Grouped quantized copy:   {}",
        format_duration(runtime.grouped_quantized_copy_time)
    );
    eprintln!(
        "  Explicit dequant/copies:  {}",
        format_duration(runtime.dequantization)
    );
    eprintln!(
        "  F32 matvec (subset):      {}",
        format_duration(runtime.float_matvec)
    );
    eprintln!(
        "  Quant matvec/dequant:     {}",
        format_duration(runtime.quantized_matvec)
    );
    if runtime.q4_0_matvec_calls > 0 {
        eprintln!(
            "  Q4_0 matvec workload:     {} calls, {} rows, {} in elements, {} blocks, {} weight bytes",
            runtime.q4_0_matvec_calls,
            runtime.q4_0_matvec_rows,
            runtime.q4_0_matvec_input_elements,
            runtime.q4_0_matvec_blocks,
            runtime.q4_0_matvec_weight_bytes,
        );
    }
    eprintln!(
        "  Activation allocation:    {}",
        format_duration(runtime.allocation)
    );
    eprintln!(
        "  Output projection:        {}",
        format_duration(runtime.logits)
    );
    eprintln!(
        "  Sampling:                 {}",
        format_duration(runtime.sampling)
    );
    eprintln!(
        "  Stdout callback:          {}",
        format_duration(runtime.output)
    );
}

fn output_memory_report(report: &ramforge_runtime::memory_report::MemoryReport) {
    eprintln!();
    eprintln!("Memory report:");
    eprintln!(
        "  RAMforge managed: current={} peak={} budget={}",
        format_bytes(report.ramforge_current_bytes),
        format_bytes(report.ramforge_peak_bytes),
        format_bytes(report.ramforge_budget_bytes)
    );
    eprintln!(
        "  Process RSS: {}",
        report
            .process_rss_bytes
            .map(format_bytes)
            .unwrap_or_else(|| "unavailable".to_string())
    );
    eprintln!(
        "  System memory: total={} available={}",
        report
            .system_total_bytes
            .map(format_bytes)
            .unwrap_or_else(|| "unavailable".to_string()),
        report
            .system_available_bytes
            .map(format_bytes)
            .unwrap_or_else(|| "unavailable".to_string())
    );
    eprintln!("  Note: RAMforge MemoryBudget does not control Linux page cache or total RSS.");
}

fn print_residency_plan(label: &str, plan: &ResidencyPlan) {
    eprintln!(
        "Residency {label} plan: mode={:?} target={} reserve={} current={} ({:?}) selected={} profile_used={} estimated_reclaim={} estimated_after={} estimated_budget_met={}",
        plan.mode,
        optional_bytes(plan.target_bytes),
        format_bytes(plan.safety_reserve_bytes),
        optional_bytes(plan.observed_bytes),
        plan.measurement_source,
        plan.selected.len(),
        plan.profile_used,
        format_bytes(plan.estimated_reclaim_bytes),
        optional_bytes(plan.estimated_after_bytes),
        plan.estimated_budget_met
    );
    let mut reason_counts: std::collections::BTreeMap<String, usize> =
        std::collections::BTreeMap::new();
    for decision in &plan.decisions {
        *reason_counts
            .entry(format!("{:?}", decision.reason))
            .or_default() += 1;
    }
    eprintln!("  decisions: {reason_counts:?}");
    for (shown, decision) in plan
        .decisions
        .iter()
        .filter(|decision| decision.action == DecisionAction::Release)
        .enumerate()
    {
        if shown >= 20 {
            eprintln!("  ... additional release decisions omitted");
            break;
        }
        eprintln!(
            "  release {} (layer={:?}) pages={} shared={} estimated_reclaim={}",
            decision.name,
            decision.layer,
            format_bytes(decision.page_bytes),
            format_bytes(decision.shared_page_bytes),
            format_bytes(decision.estimated_reclaim_bytes)
        );
    }
    for note in &plan.notes {
        eprintln!("  note: {note}");
    }
}

fn token_fingerprint(tokens: &[u32]) -> String {
    let mut hash = 0xcbf29ce484222325u64;
    for token in tokens {
        for byte in token.to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x100000001b3);
        }
    }
    format!("{hash:016x}")
}

const RESIDENCY_REPORT_SCHEMA_VERSION: u32 = 1;
const JSON_SELECTED_LIMIT: usize = 1000;

fn residency_report_json_value(report: &ResidencyReport) -> serde_json::Value {
    let reconciliation = report.ledger.reconciliation(report.inventory.page_bytes);
    let decision_counts = {
        let mut counts = std::collections::BTreeMap::new();
        if let Some(plan) = report.post_plan.as_ref().or(report.pre_plan.as_ref()) {
            for decision in &plan.decisions {
                *counts
                    .entry(format!("{:?}", decision.reason))
                    .or_insert(0usize) += 1;
            }
        }
        counts
    };
    let release_decisions = report
        .post_plan
        .as_ref()
        .or(report.pre_plan.as_ref())
        .map(|plan| {
            plan.decisions
                .iter()
                .filter(|decision| decision.action == DecisionAction::Release)
                .take(200)
                .map(|decision| {
                    serde_json::json!({
                        "tensor_index": decision.key.tensor_index,
                        "generation": decision.key.generation,
                        "name": decision.name,
                        "layer": format!("{:?}", decision.layer),
                        "reason": format!("{:?}", decision.reason),
                        "page_bytes": decision.page_bytes,
                        "shared_page_bytes": decision.shared_page_bytes,
                        "estimated_reclaim_bytes": decision.estimated_reclaim_bytes,
                    })
                })
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    serde_json::json!({
        "schema_version": RESIDENCY_REPORT_SCHEMA_VERSION,
        "kind": "ramforge.residency.operation_report",
        "model": {
            "id": report.model_id.0,
            "generation": report.generation.0,
        },
        "inventory": {
            "tensors": report.inventory.tensors,
            "file_backed_tensors": report.inventory.file_backed_tensors,
            "anonymous_tensors": report.inventory.anonymous_tensors,
            "mappings": report.inventory.mappings,
            "logical_file_backed_bytes": report.inventory.logical_file_backed_bytes,
            "logical_anonymous_bytes": report.inventory.logical_anonymous_bytes,
            "page_bytes": report.inventory.page_bytes,
            "shared_page_bytes": report.inventory.shared_page_bytes,
            "unknown_tensors": report.inventory.unknown_tensors,
        },
        "admission": {
            "outcome": format!("{:?}", report.admission.outcome),
            "native_model_instance": report.admission.native_model_instance,
            "native_contract_version": report.admission.native_contract_version,
            "native_quiescent": report.admission.native_quiescent,
            "eligible_reclaimable_bytes": report.admission.eligible_reclaimable_bytes,
            "soft_target_bytes": report.admission.soft_target_bytes,
            "hard_limit_bytes": report.admission.hard_limit_bytes,
            "safety_reserve_bytes": report.admission.safety_reserve_bytes,
            "current_bytes": report.admission.current_bytes,
            "known_tensor_bytes": report.admission.known_tensor_bytes,
            "reasons": report.admission.reasons,
            "unknown_components": report.admission.unknown_components,
        },
        "ledger": {
            "entries": report.ledger.entries.iter().map(|entry| serde_json::json!({
                "category": format!("{:?}", entry.category),
                "bytes": entry.bytes,
                "kind": format!("{:?}", entry.kind),
                "source": entry.source,
                "note": entry.note,
            })).collect::<Vec<_>>(),
            "unknown_components": report.ledger.unknown_components,
            "warnings": report.ledger.warnings,
        },
        "reconciliation": {
            "mapped_virtual_bytes": reconciliation.mapped_virtual_bytes,
            "mapped_resident_bytes": reconciliation.mapped_resident_bytes,
            "process_rss_bytes": reconciliation.process_rss_bytes,
            "cgroup_current_bytes": reconciliation.cgroup_current_bytes,
            "cgroup_peak_bytes": reconciliation.cgroup_peak_bytes,
            "rss_minus_mapping": reconciliation.rss_minus_mapping,
            "cgroup_minus_rss": reconciliation.cgroup_minus_rss,
            "unknown_components": reconciliation.unknown_components,
            "notes": reconciliation.notes,
        },
        "pre_plan": report.pre_plan.as_ref().map(plan_json_value),
        "post_plan": report.post_plan.as_ref().map(plan_json_value),
        "plan_decision_counts": decision_counts,
        "release_decisions": release_decisions,
        "staging_plan": report.staging.as_ref().map(|staging| serde_json::json!({
            "selected_count": staging.selected.len(),
            "selected": staging.selected.iter().take(JSON_SELECTED_LIMIT).map(|key| serde_json::json!({
                "tensor_index": key.tensor_index,
                "generation": key.generation,
            })).collect::<Vec<_>>(),
            "selected_bytes": staging.selected_bytes,
            "skipped_bytes": staging.skipped_bytes,
            "overlap_bytes_avoided": staging.overlap_bytes_avoided,
            "notes": staging.notes,
        })),
        "staging_result": report.staging_result.as_ref().map(|result| serde_json::json!({
            "requested": result.requested_keys.len(),
            "native_requested_bytes": result.native_requested_bytes,
            "mapping_before_bytes": result.mapping_before_bytes,
            "mapping_after_bytes": result.mapping_after_bytes,
            "mapping_delta_bytes": match (result.mapping_before_bytes, result.mapping_after_bytes) {
                (Some(before), Some(after)) => Some(after as i128 - before as i128),
                _ => None,
            },
            "error": result.error,
        })),
        "application": report.application.as_ref().map(|application| {
            let native = application.native_result.as_ref();
            serde_json::json!({
                "attempted": application.attempted_keys.len(),
                "native_indices": application.native_indices.len(),
                "elapsed_ns": application.elapsed.as_nanos(),
                "native_released_bytes_submitted": native.map(|result| result.released_bytes),
                "native_skipped_shared_bytes": native.map(|result| result.skipped_shared_bytes),
                "native_non_file_backed_tensors": native.map(|result| result.non_file_backed_tensors),
                "native_selected_tensors": native.map(|result| result.selected_tensors),
                "error": application.error,
            })
        }),
        "resource_lifetime_states": report.lifetime_counts,
        "residency_observation": {
            "before": report.page_before.as_ref().map(page_snapshot_json),
            "after_staging": report.page_after_staging.as_ref().map(page_snapshot_json),
            "after": report.page_after.as_ref().map(page_snapshot_json),
            "prefetch_correlation": report.prefetch_correlation.as_ref().map(prefetch_correlation_json),
        },
        "node_dispatch": report.node_dispatch.as_ref().map(node_dispatch_json),
        "prediction": report.prediction_set.as_ref().map(|set| {
            let plan = report.prediction_plan.as_ref();
            serde_json::json!({
                "enabled": true,
                "source": format!("{:?}", set.source),
                "profile_version": set.profile_version,
                "complete_observations": set.complete_observations,
                "prediction_count": set.predictions.len(),
                "high_confidence": set.high_confidence,
                "medium_confidence": set.medium_confidence,
                "low_confidence": set.low_confidence,
                "counts": {
                    "predictions": set.predictions.len(),
                    "high": set.high_confidence,
                    "medium": set.medium_confidence,
                    "low": set.low_confidence,
                },
                "history_valid": set.history_valid,
                "rejected": set.rejected,
                "warnings": set.warnings,
                "predictions": set.predictions.iter().map(|prediction| serde_json::json!({
                    "tensor": prediction.name,
                    "tensor_index": prediction.key.tensor_index,
                    "predicted_order": prediction.predicted_order,
                    "expected_distance": prediction.expected_distance,
                    "confidence_bps": prediction.confidence_bps,
                    "confidence": format!("{:?}", prediction.confidence),
                    "size_bytes": prediction.size_bytes,
                    "known_size": prediction.known_size,
                    "reason": prediction.reason,
                })).collect::<Vec<_>>(),
                "metrics": report.prediction_metrics.as_ref().map(|metrics| serde_json::json!({
                    "horizon": metrics.horizon,
                    "predictions": metrics.predictions_generated,
                    "matched_observed": metrics.matched_observed,
                    "matched_within_horizon": metrics.matched_within_horizon,
                    "missed_predictions": metrics.missed_observed,
                    "observed_distinct": metrics.observed_distinct,
                    "precision_bps": metrics.precision_bps,
                    "recall_bps": metrics.recall_bps,
                    "false_positive_rate_bps": metrics.false_positive_rate_bps,
                    "prefetch_requested_resources": metrics.prefetch_requested_resources,
                    "prefetch_requested_bytes": metrics.prefetch_requested_bytes,
                    "prefetch_accepted_bytes": metrics.prefetch_accepted_bytes,
                    "prefetch_accepted_resources": metrics.prefetch_accepted_resources,
                    "prefetch_followed_by_observed_access": metrics.prefetch_followed_by_observed_access,
                    "prefetch_not_followed_by_observed_access": metrics.prefetch_not_followed_by_observed_access,
                    "prefetch_observed_residency_resources": metrics.prefetch_observed_residency_resources,
                    "prefetch_benefit_unknown_resources": metrics.prefetch_benefit_unknown_resources,
                    "duplicate_or_overlap_avoided": metrics.duplicate_or_overlap_avoided,
                    "rejected": metrics.rejected,
                    "deferred": metrics.deferred,
                    "observed_mapping_delta_bytes": metrics.observed_mapping_delta_bytes,
                    "bucket_high": {"predictions": metrics.bucket_high.predictions, "hits": metrics.bucket_high.hits, "within_horizon": metrics.bucket_high.within_horizon, "precision_bps": metrics.bucket_high.precision_bps()},
                    "bucket_medium": {"predictions": metrics.bucket_medium.predictions, "hits": metrics.bucket_medium.hits, "within_horizon": metrics.bucket_medium.within_horizon, "precision_bps": metrics.bucket_medium.precision_bps()},
                    "bucket_low": {"predictions": metrics.bucket_low.predictions, "hits": metrics.bucket_low.hits, "within_horizon": metrics.bucket_low.within_horizon, "precision_bps": metrics.bucket_low.precision_bps()},
                })),
                "plan": plan.map(|plan| serde_json::json!({
                    "stage_count": plan.stage_keys.len(),
                    "prefetch_count": plan.prefetch_keys.len(),
                    "requested_bytes": plan.requested_bytes(),
                    "deferred": plan.deferred,
                    "rejected": plan.rejected,
                    "release_authorized": plan.release_authorized,
                    "notes": plan.notes,
                    "decisions": plan.decisions.iter().map(|decision| serde_json::json!({
                        "tensor": decision.name,
                        "action": format!("{:?}", decision.action),
                        "reason": format!("{:?}", decision.reason),
                        "confidence_bps": decision.confidence_bps,
                        "predicted_order": decision.predicted_order,
                        "requested_bytes": decision.requested_bytes,
                        "detail": decision.detail,
                    })).collect::<Vec<_>>(),
                })),
                "staging": report.prediction_staging.as_ref().map(|staging| serde_json::json!({
                    "requested_bytes": staging.requested_bytes,
                    "native_accepted_bytes": staging.native_accepted_bytes,
                    "elapsed_ns": staging.elapsed_ns,
                    "observed_mapping_delta_bytes": staging.observed_mapping_delta(),
                    "operations": staging.operations,
                    "configured_max_in_flight": staging.configured_max_in_flight,
                    "error": staging.error,
                    "cancelled": staging.cancelled,
                })),
                "history": report.prediction_history.as_ref().map(|history| serde_json::json!({
                    "records": history.records,
                    "total_predictions": history.total_predictions,
                    "hits": history.hits,
                    "misses": history.misses,
                    "matched_within_horizon": history.matched_within_horizon,
                    "prefetch_requested": history.prefetch_requested,
                    "prefetch_accepted_bytes": history.prefetch_accepted_bytes,
                    "prefetch_accepted_resources": history.prefetch_accepted_resources,
                    "prefetch_followed_by_access": history.prefetch_followed_by_access,
                    "prefetch_not_followed_by_access": history.prefetch_not_followed_by_access,
                    "prefetch_benefit_unknown": history.prefetch_benefit_unknown,
                    "duplicate_or_overlap_avoided": history.duplicate_or_overlap_avoided,
                    "rejected": history.rejected,
                    "deferred": history.deferred,
                    "bucket_high_precision_bps": history.bucket_high_precision_bps,
                    "bucket_medium_precision_bps": history.bucket_medium_precision_bps,
                    "bucket_low_precision_bps": history.bucket_low_precision_bps,
                    "staged_requests": history.staged_requests,
                    "staged_bytes": history.staged_bytes,
                    "wasted_bytes": history.wasted_bytes,
                    "accuracy_bps": history.accuracy_bps,
                })),
            })
        }),
        "native_lifetime": {
            "contract_version": report.native_contract_version,
            "model_instance_id": report.native_model_instance,
            "quiescent": report.native_quiescent,
            "context_id": report.native_context_id,
            "execution_generation": report.native_execution_generation,
        },
        "profile_source": report.profile_source,
        "profile_identity": report.profile_identity,
        "profile": report.profile.as_ref().map(|profile| serde_json::json!({
            "version": profile.version,
            "complete_observations": profile.complete_observations,
            "incomplete_observations": profile.incomplete_observations,
            "last_node_count": profile.last_node_count,
            "last_tensor_count": profile.last_tensor_count,
            "invalidated_reason": profile.invalidated_reason,
            "access": profile.access.iter().take(200).map(|(name, pattern)| serde_json::json!({
                "tensor": name,
                "first_order": pattern.first_order,
                "last_order": pattern.last_order,
                "observed_consumers": pattern.observed_consumers,
            })).collect::<Vec<_>>(),
        })),
        "execution_timing": {
            "model_load_ns": report.execution_timing.model_load_ns,
            "profile_load_ns": report.execution_timing.profile_load_ns,
            "history_load_ns": report.execution_timing.history_load_ns,
            "prediction_ns": report.execution_timing.prediction_ns,
            "planning_ns": report.execution_timing.planning_ns,
            "staging_ns": report.execution_timing.staging_ns,
            "observation_ns": report.execution_timing.observation_ns,
            "inference_ns": report.execution_timing.inference_ns,
            "synchronization_ns": report.execution_timing.synchronization_ns,
            "end_to_end_ns": report.execution_timing.end_to_end_ns,
        },
        "timing": {
            "prompt_tokens": report.timing.prompt_tokens,
            "generated_tokens": report.timing.generated_tokens,
            "ttft_ns": report.timing.first_token_elapsed.map(|value| value.as_nanos()),
            "prompt_ns": report.timing.prompt_elapsed.map(|value| value.as_nanos()),
            "decode_ns": report.timing.decode_elapsed.map(|value| value.as_nanos()),
            "total_ns": report.timing.total_elapsed.map(|value| value.as_nanos()),
            "stop_reason": report.timing.stop_reason,
            "output_fingerprint": report.timing.output_fingerprint,
        },
        "process_faults": {
            "before_load_minor": report.minor_faults_before_load,
            "before_load_major": report.major_faults_before_load,
            "after_minor": report.after.process_minor_faults,
            "after_major": report.after.process_major_faults,
        },
        "measurements": {
            "before": snapshot_json_value(&report.before),
            "after": snapshot_json_value(&report.after),
        },
        "estimated_vs_observed": {
            "estimated_reclaim_bytes": report.post_plan.as_ref().or(report.pre_plan.as_ref()).map(|plan| plan.estimated_reclaim_bytes),
            "observed_mapping_delta_bytes": report.before.mapping_delta(&report.after),
        },
        "elapsed_ns": report.elapsed.as_nanos(),
        "warnings": [
            "released_bytes is page bytes submitted to madvise, not confirmed physical reclamation",
            "mapped bytes, resident bytes, process RSS, and cgroup usage are distinct measurements",
            "prefetch is a hint, not a residency guarantee"
        ],
    })
}

fn plan_json_value(plan: &ResidencyPlan) -> serde_json::Value {
    serde_json::json!({
        "mode": format!("{:?}", plan.mode),
        "target_bytes": plan.target_bytes,
        "safety_reserve_bytes": plan.safety_reserve_bytes,
        "observed_bytes": plan.observed_bytes,
        "measurement_source": format!("{:?}", plan.measurement_source),
        "selected_count": plan.selected.len(),
        "selected": plan.selected.iter().take(JSON_SELECTED_LIMIT).map(|key| serde_json::json!({
            "tensor_index": key.tensor_index,
            "generation": key.generation,
        })).collect::<Vec<_>>(),
        "profile_used": plan.profile_used,
        "estimated_reclaim_bytes": plan.estimated_reclaim_bytes,
        "estimated_after_bytes": plan.estimated_after_bytes,
        "estimated_budget_met": plan.estimated_budget_met,
        "notes": plan.notes,
    })
}

fn node_dispatch_json(observation: &NodeDispatchObservation) -> serde_json::Value {
    let mut report = serde_json::json!({
        "schema_version": 1,
        "kind": "ramforge.node_dispatch.observation",
        "semantics": "CPU node dispatch start; not a tensor read or residency proof",
        "summary": {
            "executions": observation.summary.executions,
            "events": observation.summary.events,
            "dropped_events": observation.summary.dropped_events,
            "retained_events": observation.summary.retained_events,
            "max_events": observation.summary.max_events,
            "cache_reuses": observation.summary.cache_reuses,
            "cache_skips": observation.summary.cache_skips,
            "cache_evictions": observation.summary.cache_evictions,
            "budget_total": observation.summary.budget_total,
            "budget_remaining": observation.summary.budget_remaining,
        },
        "attributed_events": observation.attributed_events,
        "unattributed_events": observation.unattributed_events,
        "matched_resources": observation.matched_resources,
        "source_truncated_events": observation.source_truncated_events,
        "node_name_truncated_events": observation.node_name_truncated_events,
        "identity_mismatches": observation.identity_mismatches,
        "sampled_sources": observation.sampled_sources,
        "requested_pages": observation.requested_pages,
        "sampled_pages": observation.sampled_pages,
        "unsampled_pages": observation.unsampled_pages,
        "skipped_pages": observation.skipped_pages,
        "budget_excluded_pages": observation.budget_excluded_pages,
        "referenced_pages": observation.referenced_pages,
        "budget_total": observation.budget_total,
        "budget_remaining": observation.budget_remaining,
        "resident_pages": observation.resident_pages,
        "nonresident_pages": observation.nonresident_pages,
        "unknown_pages": observation.unknown_pages,
        "failed_pages": observation.failed_pages,
        "partial_samples": observation.partial_samples,
        "sampling_errors": observation.sampling_errors,
        "unsupported_samples": observation.unsupported_samples,
        "truncated_samples": observation.truncated_samples,
        "sampling_complete": observation.sampling_complete,
        "sampling_enabled": observation.sampling_enabled,
        "sampling_strategy": observation.sampling_strategy,
        "fresh_sampled_pages": observation.fresh_sampled_pages,
        "reused_pages": observation.reused_pages,
        "cache_reuses": observation.cache_reuses,
        "cache_skips": observation.cache_skips,
        "cache_evictions": observation.cache_evictions,
        "notes": observation.notes,
        "events_serialized": observation.events.len().min(512),
        "events_omitted": observation.events.len().saturating_sub(512),
        "events": observation.events.iter().take(512).map(|event| serde_json::json!({
            "model_instance_id": event.model_instance_id,
            "context_id": event.context_id,
            "execution_sequence": event.execution_sequence,
            "event_sequence": event.event_sequence,
            "node_index": event.node_index,
            "node_count": event.node_count,
            "n_threads": event.n_threads,
            "backend": "cpu",
            "node_name": event.node_name,
            "node_name_truncated": event.node_name_truncated,
            "op_name": event.op_name,
            "op_name_truncated": event.op_name_truncated,
            "source_names": event.source_names,
            "source_samples": event.source_samples.iter().map(|source| serde_json::json!({
                "name": source.name,
                "mapping_id": source.mapping_id,
                "mapping_generation": source.mapping_generation,
                "page_start": source.page_start,
                "page_end": source.page_end,
                "requested_pages": source.requested_pages,
                "exclusive_pages": source.exclusive_pages,
                "shared_pages": source.shared_pages,
                "sampled_pages": source.sampled_pages,
                "fresh_pages": source.fresh_pages,
                "reused_pages": source.reused_pages,
                "resident_pages": source.resident_pages,
                "nonresident_pages": source.nonresident_pages,
                "unknown_pages": source.unknown_pages,
                "failed_pages": source.failed_pages,
                "skipped_pages": source.skipped_pages,
                "budget_excluded_pages": source.budget_excluded_pages,
                "unsampled_pages": source.unsampled_pages,
                "sample": source.sample.map(|sample| serde_json::json!({
                    "requested_pages": sample.requested_pages,
                    "sampled_pages": sample.sampled_pages,
                    "resident_pages": sample.resident_pages,
                    "nonresident_pages": sample.nonresident_pages,
                    "unknown_pages": sample.unknown_pages,
                    "page_size": sample.page_size,
                    "max_pages": sample.max_pages,
                    "mapping_id": sample.mapping_id,
                    "mapping_generation": sample.mapping_generation,
                    "mapping_size": sample.mapping_size,
                    "tensor_offset": sample.tensor_offset,
                    "tensor_size": sample.tensor_size,
                    "page_start": sample.page_start,
                    "page_end": sample.page_end,
                    "truncated": sample.truncated,
                    "error": sample.error,
                    "status": format!("{:?}", sample.status),
                })),
            })).collect::<Vec<_>>(),
            "sources_truncated": event.sources_truncated,
            "source_references": event.source_references,
            "dispatch_sample": event.dispatch_sample.map(|sample| serde_json::json!({
                "requested_pages": sample.requested_pages,
                "sampled_pages": sample.sampled_pages,
                "unsampled_pages": sample.unsampled_pages,
                "skipped_pages": sample.skipped_pages,
                "budget_excluded_pages": sample.budget_excluded_pages,
                "fresh_sampled_pages": sample.fresh_sampled_pages,
                "reused_pages": sample.reused_pages,
                "resident_pages": sample.resident_pages,
                "nonresident_pages": sample.nonresident_pages,
                "unknown_pages": sample.unknown_pages,
                "failed_pages": sample.failed_pages,
                "page_size": sample.page_size,
                "mapping_id": sample.mapping_id,
                "mapping_generation": sample.mapping_generation,
                "mapping_size": sample.mapping_size,
                "tensor_offset": sample.tensor_offset,
                "tensor_size": sample.tensor_size,
                "page_start": sample.page_start,
                "page_end": sample.page_end,
                "truncated": sample.truncated,
                "error": sample.error,
                "status": format!("{:?}", sample.status),
                "sampled_at_sequence": sample.sampled_at_sequence,
            })),
        })).collect::<Vec<_>>(),
    });
    if let Ok(contract) = SchedulerObservation::from_observation(observation).to_json() {
        report["scheduler_observation"] = contract;
    }
    report
}

fn page_snapshot_json(snapshot: &PageResidencySnapshot) -> serde_json::Value {
    serde_json::json!({
        "supported": snapshot.supported,
        "source": snapshot.source,
        "page_size": snapshot.page_size,
        "inspected_pages": snapshot.inspected_pages,
        "total_pages": snapshot.total_pages,
        "resident_pages": snapshot.resident_pages,
        "nonresident_pages": snapshot.nonresident_pages,
        "unknown_pages": snapshot.unknown_pages,
        "unique_resident_pages": snapshot.unique_resident_pages,
        "unique_nonresident_pages": snapshot.unique_nonresident_pages,
        "unique_unknown_pages": snapshot.unique_unknown_pages,
        "sampled": snapshot.sampled,
        "targeted": snapshot.targeted.as_ref().map(|coverage| serde_json::json!({
            "selected_resources": coverage.selected_resources,
            "selected_resources_fully_observed": coverage.selected_resources_fully_observed,
            "selected_resources_partially_observed": coverage.selected_resources_partially_observed,
            "selected_resources_not_observed": coverage.selected_resources_not_observed,
            "targeted_pages_available": coverage.targeted_pages_available,
            "targeted_pages_sampled": coverage.targeted_pages_sampled,
            "targeted_pages_unknown": coverage.targeted_pages_unknown,
            "general_pages_available": coverage.general_pages_available,
            "general_pages_sampled": coverage.general_pages_sampled,
            "general_pages_unknown": coverage.general_pages_unknown,
            "targeted_coverage_bps": coverage.targeted_coverage_bps,
            "general_coverage_bps": coverage.general_coverage_bps,
            "page_budget": coverage.page_budget,
        })),
        "elapsed_ns": snapshot.elapsed_ns,
        "unsupported_reason": snapshot.unsupported_reason,
        "resources": snapshot.resources.iter().take(512).map(|resource| serde_json::json!({
            "tensor": resource.name,
            "tensor_index": resource.tensor_index,
            "generation": resource.generation,
            "mapping_index": resource.mapping_index,
            "total_pages": resource.total_pages,
            "inspected_pages": resource.inspected_pages,
            "resident_pages": resource.resident_pages,
            "nonresident_pages": resource.nonresident_pages,
            "unknown_pages": resource.unknown_pages,
            "sampled": resource.sampled,
            "targeted": resource.targeted,
            "error": resource.error,
        })).collect::<Vec<_>>(),
    })
}

fn prefetch_correlation_json(correlation: &PrefetchCorrelationReport) -> serde_json::Value {
    serde_json::json!({
        "already_resident": correlation.already_resident,
        "became_resident": correlation.became_resident,
        "remained_nonresident": correlation.remained_nonresident,
        "unknown": correlation.unknown,
        "access_observed": correlation.access_observed,
        "access_not_observed": correlation.access_not_observed,
        "access_unknown": correlation.access_unknown,
        "clearly_useful": correlation.clearly_useful,
        "potentially_useful": correlation.potentially_useful,
        "redundant": correlation.redundant,
        "wasted": correlation.wasted,
        "ineffective": correlation.ineffective,
        "evicted_before_use": correlation.evicted_before_use,
        "benefit_unknown": correlation.benefit_unknown,
        "before_access_observation_available": correlation.before_access_observation_available,
        "notes": correlation.notes,
        "resources": correlation.resources.iter().map(|resource| serde_json::json!({
            "tensor": resource.name,
            "before_resident_pages": resource.before_resident_pages,
            "before_total_pages": resource.before_total_pages,
            "before_unknown_pages": resource.before_unknown_pages,
            "after_resident_pages": resource.after_resident_pages,
            "after_total_pages": resource.after_total_pages,
            "after_unknown_pages": resource.after_unknown_pages,
            "class": format!("{:?}", resource.class),
            "benefit": format!("{:?}", resource.benefit),
            "access_observed": resource.access_observed,
        })).collect::<Vec<_>>(),
    })
}

fn snapshot_json_value(snapshot: &ResidencySnapshot) -> serde_json::Value {
    serde_json::json!({
        "process_rss_bytes": snapshot.process_rss_bytes,
        "process_rss_peak_bytes": snapshot.process_rss_peak_bytes,
        "mapping_rss_bytes": snapshot.mapping_rss_bytes,
        "mapping_pss_bytes": snapshot.mapping_pss_bytes,
        "cgroup_current_bytes": snapshot.cgroup_current_bytes,
        "cgroup_peak_bytes": snapshot.cgroup_peak_bytes,
        "process_minor_faults": snapshot.process_minor_faults,
        "process_major_faults": snapshot.process_major_faults,
        "cgroup_events": snapshot.cgroup_events.as_ref().map(|events| serde_json::json!({
            "low": events.low,
            "high": events.high,
            "max": events.max,
            "oom": events.oom,
            "oom_kill": events.oom_kill,
            "oom_group_kill": events.oom_group_kill,
        })),
    })
}

fn print_residency_report(report: &ResidencyReport) {
    eprintln!();
    eprintln!("Residency report:");
    eprintln!(
        "  Model: {} generation={}",
        report.model_id.0, report.generation.0
    );
    eprintln!(
        "  Inventory: tensors={} file_backed={} anonymous={} mappings={} file_bytes={} anonymous_bytes={} page_bytes={} shared_page_bytes={}",
        report.inventory.tensors,
        report.inventory.file_backed_tensors,
        report.inventory.anonymous_tensors,
        report.inventory.mappings,
        format_bytes(report.inventory.logical_file_backed_bytes),
        format_bytes(report.inventory.logical_anonymous_bytes),
        format_bytes(report.inventory.page_bytes),
        format_bytes(report.inventory.shared_page_bytes)
    );
    eprintln!("  Ledger (categories are not interchangeable totals):");
    for entry in &report.ledger.entries {
        eprintln!(
            "    {:?}: {} [{:?}] source={} note={}",
            entry.category,
            optional_bytes(entry.bytes),
            entry.kind,
            entry.source,
            entry.note
        );
    }
    let reconciliation = report.ledger.reconciliation(report.inventory.page_bytes);
    eprintln!(
        "  Reconciliation: mapped_virtual={} mapped_resident={} process_rss={} cgroup_current={} cgroup_peak={} rss_minus_mapping={} cgroup_minus_rss={}",
        format_bytes(reconciliation.mapped_virtual_bytes),
        optional_bytes(reconciliation.mapped_resident_bytes),
        optional_bytes(reconciliation.process_rss_bytes),
        optional_bytes(reconciliation.cgroup_current_bytes),
        optional_bytes(reconciliation.cgroup_peak_bytes),
        optional_signed_bytes(reconciliation.rss_minus_mapping),
        optional_signed_bytes(reconciliation.cgroup_minus_rss)
    );
    for unknown in &reconciliation.unknown_components {
        eprintln!("    unknown component: {unknown}");
    }
    if let Some(staging) = &report.staging {
        eprintln!(
            "  Staging plan: selected={} requested_pages={} skipped={} overlap_avoided={}",
            staging.selected.len(),
            format_bytes(staging.selected_bytes),
            format_bytes(staging.skipped_bytes),
            format_bytes(staging.overlap_bytes_avoided)
        );
        for note in &staging.notes {
            eprintln!("    staging note: {note}");
        }
    }
    if let Some(result) = &report.staging_result {
        eprintln!(
            "  Staging result: requested={} native_accepted={} mapping_before={} mapping_after={} delta={}",
            result.requested_keys.len(),
            format_bytes(result.native_requested_bytes),
            optional_bytes(result.mapping_before_bytes),
            optional_bytes(result.mapping_after_bytes),
            match (result.mapping_before_bytes, result.mapping_after_bytes) {
                (Some(before), Some(after)) => optional_signed_bytes(Some(after as i128 - before as i128)),
                _ => "unavailable".to_string(),
            }
        );
    }
    if let Some(before) = &report.page_before {
        eprintln!(
            "  Page residency: supported={} source={} sampled={} inspected={} total={} resident={} nonresident={} unknown={} observation_ms={:.3}",
            before.supported,
            before.source,
            before.sampled,
            before.inspected_pages,
            before.total_pages,
            before.resident_pages,
            before.nonresident_pages,
            before.unknown_pages,
            before.elapsed_ns as f64 / 1_000_000.0
        );
        if let Some(targeted) = &before.targeted {
            eprintln!(
                "    targeted: selected={} full={} partial={} not_observed={} targeted_pages={}/{} general_pages={}/{} budget={}",
                targeted.selected_resources,
                targeted.selected_resources_fully_observed,
                targeted.selected_resources_partially_observed,
                targeted.selected_resources_not_observed,
                targeted.targeted_pages_sampled,
                targeted.targeted_pages_available,
                targeted.general_pages_sampled,
                targeted.general_pages_available,
                targeted.page_budget
            );
        }
        if let Some(after) = &report.page_after_staging {
            eprintln!(
                "    after_staging: resident={} nonresident={} unknown={} inspected={} sampled={} observation_ms={:.3}",
                after.resident_pages,
                after.nonresident_pages,
                after.unknown_pages,
                after.inspected_pages,
                after.sampled,
                after.elapsed_ns as f64 / 1_000_000.0
            );
        }
        if let Some(correlation) = &report.prefetch_correlation {
            eprintln!(
                "    prefetch correlation: already_resident={} became_resident={} remained_nonresident={} unknown={} access_observed={} access_not_observed={} access_unknown={} clearly_useful={} potentially_useful={} redundant={} ineffective={} wasted={} evicted_before_use={} benefit_unknown={} before_access_observed={}",
                correlation.already_resident,
                correlation.became_resident,
                correlation.remained_nonresident,
                correlation.unknown,
                correlation.access_observed,
                correlation.access_not_observed,
                correlation.access_unknown,
                correlation.clearly_useful,
                correlation.potentially_useful,
                correlation.redundant,
                correlation.ineffective,
                correlation.wasted,
                correlation.evicted_before_use,
                correlation.benefit_unknown,
                correlation.before_access_observation_available
            );
            for note in &correlation.notes {
                eprintln!("      correlation note: {note}");
            }
        }
    }
    eprintln!("  Resource lifetime states: {:?}", report.lifetime_counts);
    eprintln!(
        "  Native lifetime: contract={:?} instance={:?} quiescent={} context_id={:?} execution_generation={:?}",
        report.native_contract_version,
        report.native_model_instance,
        report.native_quiescent,
        report.native_context_id,
        report.native_execution_generation
    );
    if let Some(profile) = &report.profile {
        eprintln!(
            "  Execution profile: version={} complete_observations={} incomplete_observations={} tensors={} nodes={} invalidated={:?}",
            profile.version,
            profile.complete_observations,
            profile.incomplete_observations,
            profile.access.len(),
            profile.last_node_count,
            profile.invalidated_reason
        );
    }
    eprintln!(
        "  Execution profile source: {} identity={:?}",
        report.profile_source, report.profile_identity
    );
    eprintln!(
        "  Admission: {:?}; current={} soft_target={} hard_limit={} reserve={} known_tensor_bytes={} eligible_reclaimable={} native_quiescent={} contract={:?}",
        report.admission.outcome,
        optional_bytes(report.admission.current_bytes),
        optional_bytes(report.admission.soft_target_bytes),
        optional_bytes(report.admission.hard_limit_bytes),
        format_bytes(report.admission.safety_reserve_bytes),
        format_bytes(report.admission.known_tensor_bytes),
        format_bytes(report.admission.eligible_reclaimable_bytes),
        report.admission.native_quiescent,
        report.admission.native_contract_version
    );
    for reason in &report.admission.reasons {
        eprintln!("    reason: {reason}");
    }
    eprintln!(
        "  Admission unknown components: {}",
        report.admission.unknown_components.join(", ")
    );
    if let Some(plan) = &report.pre_plan {
        print_residency_plan("pre-operation", plan);
    }
    if let Some(plan) = &report.post_plan {
        print_residency_plan("post-operation", plan);
    }
    if let Some(application) = &report.application {
        eprintln!(
            "  Application: attempted={} native_indices={} elapsed={}",
            application.attempted_keys.len(),
            application.native_indices.len(),
            format_duration(application.elapsed)
        );
        if let Some(result) = &application.native_result {
            eprintln!(
                "    native: released={} skipped_shared={} non_file_backed={} selected={}",
                format_bytes(result.released_bytes),
                format_bytes(result.skipped_shared_bytes),
                result.non_file_backed_tensors,
                result.selected_tensors
            );
        }
        if let Some(error) = &application.error {
            eprintln!("    error: {error}");
        }
    } else {
        eprintln!("  Application: none");
    }
    eprintln!(
        "  Mapping residency: before={} after={} delta={}",
        optional_bytes(report.before.mapping_rss_bytes),
        optional_bytes(report.after.mapping_rss_bytes),
        report
            .before
            .mapping_delta(&report.after)
            .map(|delta| format!("{delta:+} bytes"))
            .unwrap_or_else(|| "unavailable".to_string())
    );
    eprintln!(
        "  Process RSS: before={} after={} peak={}",
        optional_bytes(report.before.process_rss_bytes),
        optional_bytes(report.after.process_rss_bytes),
        optional_bytes(report.after.process_rss_peak_bytes)
    );
    eprintln!(
        "  Page faults (process-wide, not attributable to prefetch): before_load_minor={:?} after_minor={:?} before_load_major={:?} after_major={:?}",
        report.minor_faults_before_load,
        report.after.process_minor_faults,
        report.major_faults_before_load,
        report.after.process_major_faults
    );
    eprintln!(
        "  Cgroup: before_current={} after_current={} peak={} events={:?}",
        optional_bytes(report.before.cgroup_current_bytes),
        optional_bytes(report.after.cgroup_current_bytes),
        optional_bytes(report.after.cgroup_peak_bytes),
        report.after.cgroup_events
    );
    eprintln!(
        "  Execution timing: end_to_end={} model_load={:?} profile_load={:?} history_load={:?} prediction={:?} planning={:?} staging={:?} observation={:?} inference={:?} synchronization={:?}",
        format_duration(std::time::Duration::from_nanos(report.execution_timing.end_to_end_ns as u64)),
        report.execution_timing.model_load_ns,
        report.execution_timing.profile_load_ns,
        report.execution_timing.history_load_ns,
        report.execution_timing.prediction_ns,
        report.execution_timing.planning_ns,
        report.execution_timing.staging_ns,
        report.execution_timing.observation_ns,
        report.execution_timing.inference_ns,
        report.execution_timing.synchronization_ns
    );
    eprintln!(
        "  Timing: prompt_tokens={} generated_tokens={} ttft={} decode={} total={} stop={} output_fingerprint={}",
        report.timing.prompt_tokens,
        report.timing.generated_tokens,
        report
            .timing
            .first_token_elapsed
            .map(format_duration)
            .unwrap_or_else(|| "unavailable".to_string()),
        report
            .timing
            .decode_elapsed
            .map(format_duration)
            .unwrap_or_else(|| "unavailable".to_string()),
        report
            .timing
            .total_elapsed
            .map(format_duration)
            .unwrap_or_else(|| "unavailable".to_string()),
        report.timing.stop_reason,
        report.timing.output_fingerprint
    );
    eprintln!("  Residency elapsed: {}", format_duration(report.elapsed));
    eprintln!(
        "  Note: released bytes are page bytes submitted to madvise, not proof of RSS reduction; layer grouping uses tensor-name convention."
    );
}

fn output_forgecore_memory_report(report: &ForgeCoreMemoryReport) {
    eprintln!();
    eprintln!("ForgeCore memory report (measured/native-reported facts):");
    eprintln!(
        "  Requested RAM budget: {} ({})",
        format_bytes(report.requested_budget_bytes),
        match report.enforcement {
            ramforge_runtime::memory_report::BudgetEnforcement::CgroupV2 =>
                "enforced by cgroup v2 memory.max",
            ramforge_runtime::memory_report::BudgetEnforcement::DiagnosticOnly =>
                "diagnostic-only; not enforced",
        }
    );
    eprintln!(
        "  Model load mode: {}",
        report.load_mode.as_deref().unwrap_or("unavailable")
    );
    eprintln!(
        "  CPU weight repacking: {}",
        report.weight_repacking.as_deref().unwrap_or("unavailable")
    );
    eprintln!(
        "  Logical GGUF tensor bytes: {}",
        report
            .logical_model_bytes
            .map(format_bytes)
            .unwrap_or_else(|| "unknown".to_string())
    );
    eprintln!(
        "  Native model bytes (libllama): {}",
        format_bytes(report.native_model_bytes)
    );
    eprintln!(
        "  Logical model exceeds requested budget: {}",
        report
            .logical_model_exceeds_budget()
            .map(yes_no)
            .unwrap_or("unknown")
    );
    eprintln!(
        "  Process RSS: before_load={} after_load={} after_decode={} peak={}",
        optional_bytes(report.rss_before_load_bytes),
        optional_bytes(report.rss_after_load_bytes),
        optional_bytes(report.rss_after_decode_bytes),
        optional_bytes(report.rss_peak_bytes)
    );
    eprintln!(
        "  Measured RSS delta: load={} decode={}",
        optional_signed_bytes(report.rss_delta_after_load_bytes()),
        optional_signed_bytes(report.rss_delta_after_decode_bytes())
    );
    if let Some(residency) = &report.model_residency {
        eprintln!(
            "  Model mapping residency: mapped={} resident={} pss={} mappings={} ({:.1}% of mapping)",
            format_bytes(residency.mapped_bytes),
            format_bytes(residency.rss_bytes),
            format_bytes(residency.pss_bytes),
            residency.mapping_count,
            residency
                .resident_fraction()
                .map(|fraction| fraction * 100.0)
                .unwrap_or(0.0)
        );
        eprintln!(
            "    clean_shared={} clean_private={} dirty_private={} anonymous={}",
            format_bytes(residency.shared_clean_bytes),
            format_bytes(residency.private_clean_bytes),
            format_bytes(residency.private_dirty_bytes),
            format_bytes(residency.anonymous_bytes)
        );
    } else {
        eprintln!("  Model mapping residency: unavailable (no matching file mapping)");
    }
    if let Some(cgroup) = &report.cgroup {
        eprintln!(
            "  Cgroup: limit={} peak={} current={} swap_peak={}",
            optional_bytes(cgroup.limit_bytes),
            optional_bytes(cgroup.peak_bytes),
            optional_bytes(cgroup.current_bytes),
            optional_bytes(cgroup.swap_peak_bytes)
        );
        if let Some(events) = cgroup.events {
            eprintln!(
                "  Cgroup events: max={} high={} oom={} oom_kill={} oom_group_kill={}",
                events.max, events.high, events.oom, events.oom_kill, events.oom_group_kill
            );
        }
        eprintln!(
            "  Cgroup stat: anon={} file={} shmem={} file_mapped={} kernel={} pgfault={} pgmajfault={}",
            optional_bytes(cgroup.anon_bytes),
            optional_bytes(cgroup.file_bytes),
            optional_bytes(cgroup.shmem_bytes),
            optional_bytes(cgroup.file_mapped_bytes),
            optional_bytes(cgroup.kernel_bytes),
            cgroup
                .pgfault
                .map(|value| value.to_string())
                .unwrap_or_else(|| "unavailable".to_string()),
            cgroup
                .pgmajfault
                .map(|value| value.to_string())
                .unwrap_or_else(|| "unavailable".to_string())
        );
    }
    eprintln!(
        "  System memory: total={} available={}",
        optional_bytes(report.system_total_bytes),
        optional_bytes(report.system_available_bytes)
    );
    eprintln!(
        "  Device memory: total={} free={}",
        format_measurement(&report.device_memory_total),
        format_measurement(&report.device_memory_free)
    );
    eprintln!(
        "  Not exposed by the pinned native API: {}",
        report.unexposed_categories().join(", ")
    );
    eprintln!(
        "  Note: RSS includes the loader, page-cache effects, Rust heap, and all other process memory. A file-backed model mapping is reclaimable, but the pinned native API exposes no per-layer eviction hook; cgroup v2 supplies the hard cap when --enforce-ram is set."
    );
}

fn optional_bytes(bytes: Option<u64>) -> String {
    bytes
        .map(format_bytes)
        .unwrap_or_else(|| "unavailable".to_string())
}

fn optional_signed_bytes(delta: Option<i128>) -> String {
    match delta {
        Some(value) if value >= 0 => {
            format!("+{}", format_bytes(value.unsigned_abs() as u64))
        }
        Some(value) => format!("-{}", format_bytes(value.unsigned_abs() as u64)),
        None => "unavailable".to_string(),
    }
}

fn yes_no(value: bool) -> &'static str {
    if value {
        "yes"
    } else {
        "no"
    }
}

fn layer_tensor_indices(
    mappings: &[ramforge_runtime::TensorMappingInfo],
    layer: u32,
) -> Vec<usize> {
    let prefix = format!("blk.{layer}.");
    mappings
        .iter()
        .enumerate()
        .filter_map(|(index, mapping)| mapping.name.starts_with(&prefix).then_some(index))
        .collect()
}

fn format_duration(duration: Duration) -> String {
    if duration.as_secs() >= 1 {
        format!("{:.3} s", duration.as_secs_f64())
    } else {
        format!("{:.3} ms", duration.as_secs_f64() * 1000.0)
    }
}

fn format_rate(tokens: usize, duration: Duration) -> String {
    if tokens == 0 || duration.is_zero() {
        return "n/a".to_string();
    }
    format!("{:.2} tok/s", tokens as f64 / duration.as_secs_f64())
}

fn format_bytes(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = KIB * 1024.0;
    const GIB: f64 = MIB * 1024.0;
    let bytes_f = bytes as f64;
    if bytes_f >= GIB {
        format!("{:.2} GiB ({} bytes)", bytes_f / GIB, bytes)
    } else if bytes_f >= MIB {
        format!("{:.2} MiB ({} bytes)", bytes_f / MIB, bytes)
    } else if bytes_f >= KIB {
        format!("{:.2} KiB ({} bytes)", bytes_f / KIB, bytes)
    } else {
        format!("{} bytes", bytes)
    }
}

fn format_measurement(measurement: &ramforge_core::ByteMeasurement) -> String {
    match measurement.bytes() {
        Some(bytes) => format!(
            "{} ({:?}; {})",
            format_bytes(bytes),
            measurement.certainty(),
            measurement.provenance().description()
        ),
        None => format!("unknown ({})", measurement.provenance().description()),
    }
}

fn output_human(model: &GgufModel, max_tensors: usize, model_set: Option<&GgufModelSet>) {
    let info = model.info();

    println!("RAMforge – GGUF Model Inspection");
    println!("================================");
    println!();
    println!("Model: {}", model.path.display());
    if let Some(model_set) = model_set {
        let sharded = model_set.is_sharded();
        println!(
            "Model set: {} shard(s), {} total file bytes{}",
            model_set.shards.len(),
            model_set.total_file_bytes(),
            if sharded { " (split GGUF)" } else { "" }
        );
        if sharded {
            for (index, shard) in model_set.shards.iter().enumerate() {
                let split_no = shard
                    .get_metadata(ramforge_core::model_set::SPLIT_NO_KEY)
                    .and_then(|value| value.as_u64())
                    .unwrap_or(index as u64);
                println!(
                    "  shard {}: {} ({} bytes, {} tensors)",
                    split_no,
                    shard.path.display(),
                    shard.file_size,
                    shard.tensors.len()
                );
            }
        }
    }
    println!(
        "File size: {} bytes ({:.2} MB)",
        model.file_size,
        model.file_size as f64 / (1024.0 * 1024.0)
    );
    println!("GGUF version: {}", model.version);
    println!("Alignment: {} bytes", model.alignment);
    println!(
        "Data start offset: {} bytes{}",
        model.data_start_offset,
        if model_set.is_some_and(GgufModelSet::is_sharded) {
            " (virtual concatenated shard data)"
        } else {
            ""
        }
    );
    println!();

    println!("Metadata:");
    let architecture = info.architecture.as_deref().unwrap_or("unknown");
    println!("  Architecture: {}", architecture);
    if let Some(capability) = ramforge_runtime::support::architecture_capability(architecture) {
        println!(
            "  Architecture support: inspect={} plan={} legacy-run={} forgecore-run={} ({})",
            yes_no(capability.inspect),
            yes_no(capability.plan),
            capability.legacy_run.label(),
            capability.forgecore_run.label(),
            capability.notes
        );
    } else {
        println!(
            "  Architecture support: inspect=yes plan=yes legacy-run=not-yet forgecore-run=not-yet"
        );
    }
    let model_support = ramforge_runtime::support::model_execution_support(model);
    println!("  Legacy execution support: {}", model_support.label());
    println!(
        "  ForgeCore/libllama execution support: {}",
        yes_no(model_support.is_forgecore_supported())
    );
    if !model_support.unsupported_tensor_formats.is_empty() {
        println!(
            "  Unsupported tensor formats for legacy execution: {}",
            model_support.unsupported_tensor_formats.join(", ")
        );
    }
    if let Some(name) = &info.name {
        println!("  Name: {}", name);
    }
    if let Some(desc) = &info.description {
        let short = if desc.len() > 120 {
            format!("{}...", &desc[..120])
        } else {
            desc.clone()
        };
        println!("  Description: {}", short);
    }
    println!("  Tensor count: {}", model.tensors.len());
    println!("  Metadata KV count: {}", model.metadata.len());
    println!();

    println!("Known model parameters:");
    println!(
        "  Context length: {}",
        info.context_length
            .map(|v| v.to_string())
            .unwrap_or_else(|| "unknown".to_string())
    );
    println!(
        "  Embedding size: {}",
        info.embedding_length
            .map(|v| v.to_string())
            .unwrap_or_else(|| "unknown".to_string())
    );
    println!(
        "  Layer count (block_count): {}",
        info.block_count
            .map(|v| v.to_string())
            .unwrap_or_else(|| "unknown".to_string())
    );
    println!(
        "  Attention head count: {}",
        info.head_count
            .map(|v| v.to_string())
            .unwrap_or_else(|| "unknown".to_string())
    );
    println!(
        "  Attention head count KV: {}",
        info.head_count_kv
            .map(|v| v.to_string())
            .unwrap_or_else(|| "unknown".to_string())
    );
    println!(
        "  Expert count: {}",
        info.expert_count
            .map(|v| v.to_string())
            .unwrap_or_else(|| "unknown".to_string())
    );
    println!(
        "  Experts used per token: {}",
        info.expert_used_count
            .map(|v| v.to_string())
            .unwrap_or_else(|| "unknown".to_string())
    );
    if let Some(ft) = info.file_type {
        println!("  File type: {}", ft);
    } else {
        println!("  File type: unknown");
    }
    println!();

    println!("Tokenizer:");
    println!(
        "  Model: {}",
        info.tokenizer_model.as_deref().unwrap_or("unknown")
    );
    println!(
        "  Vocab size: {}",
        info.vocab_size
            .map(|v| v.to_string())
            .unwrap_or_else(|| "unknown".to_string())
    );
    println!();

    println!("Quantization / tensor type summary:");
    let summary = model.type_summary();
    if summary.is_empty() {
        println!("  (no tensors)");
    } else {
        for (ty, count) in summary {
            println!("  {}: {} tensors", ty, count);
        }
    }
    println!();

    if let Some(total) = model.total_tensor_bytes() {
        println!(
            "Total tensor data (estimated from shapes & types): {} bytes ({:.2} MB)",
            total,
            total as f64 / (1024.0 * 1024.0)
        );
    } else {
        println!("Total tensor data: unknown (contains types with undetermined size)");
    }
    println!();

    println!(
        "Tensors (first {} of {}):",
        max_tensors.min(model.tensors.len()),
        model.tensors.len()
    );
    println!(
        "  {:<50} {:<12} {:<20} {:<12} Bytes",
        "Name", "Type", "Shape", "FileOff"
    );
    println!("  {}", "-".repeat(110));
    for tensor in model.tensors.iter().take(max_tensors) {
        let shape = tensor.shape_string();
        let bytes_str = tensor
            .byte_length
            .map(|b| b.to_string())
            .unwrap_or_else(|| "unknown".to_string());
        let display_name = if tensor.name.len() > 48 {
            format!("...{}", &tensor.name[tensor.name.len() - 45..])
        } else {
            tensor.name.clone()
        };
        println!(
            "  {:<50} {:<12} {:<20} {:<12} {}",
            display_name,
            tensor.ggml_type.name(),
            shape,
            tensor.file_offset,
            bytes_str
        );
    }
    if model.tensors.len() > max_tensors {
        println!(
            "  ... and {} more tensors",
            model.tensors.len() - max_tensors
        );
    }
    println!();

    println!(
        "Note: Tensor payloads were NOT loaded into RAM. Only metadata and descriptors were read."
    );
    println!("This design enables future out-of-core access for models larger than RAM.");
}

fn output_plan_human(plan: &ramforge_runtime::plan::PlanResult, model: &GgufModel, ram_str: &str) {
    let info = model.info();

    println!("RAMforge – Out-of-Core Execution Plan");
    println!("=======================================");
    println!();
    println!("Model:");
    println!("  Path: {}", model.path.display());
    println!(
        "  File size: {} bytes ({:.2} MB, {:.2} GiB)",
        plan.file_size,
        plan.file_size as f64 / (1024.0 * 1024.0),
        plan.file_size as f64 / (1024.0 * 1024.0 * 1024.0)
    );
    let architecture = info.architecture.as_deref().unwrap_or("unknown");
    println!("  Architecture: {}", architecture);
    let model_support = ramforge_runtime::support::model_execution_support(model);
    println!(
        "  Legacy execution support: {} (inspection/planning remain available)",
        model_support.label()
    );
    println!(
        "  ForgeCore/libllama execution support: {} (RAM budget is diagnostics-only on this backend)",
        yes_no(model_support.is_forgecore_supported())
    );
    if !model_support.unsupported_tensor_formats.is_empty() {
        println!(
            "  Unsupported tensor formats for legacy execution: {}",
            model_support.unsupported_tensor_formats.join(", ")
        );
    }
    println!("  Tensor count: {}", plan.tensor_count);
    if let Some(total) = plan.total_tensor_bytes {
        println!(
            "  Total tensor bytes (estimated): {} bytes ({:.2} MiB)",
            total,
            total as f64 / (1024.0 * 1024.0)
        );
    }
    println!();

    println!("RAM Budget:");
    println!("  Requested: {} ({} bytes)", ram_str, plan.ram_requested);
    println!("  Total budget: {} bytes", plan.budget.total_bytes());
    println!("  Pre-reserved allocations: none (runtime charges weights, one streamed layer, KV cache, and scoped temps on demand)");
    println!("  Used: {} bytes", plan.budget.used_bytes());
    println!(
        "  Available: {} bytes ({:.2} MiB)",
        plan.available,
        plan.available as f64 / (1024.0 * 1024.0)
    );
    println!();

    println!("Model Residency:");
    if plan.fits_in_ram {
        println!("  Fits entirely in RAM budget: yes");
        println!("  File-backed needed: 0 bytes");
    } else {
        println!("  Fits entirely in RAM budget: no");
        println!(
            "  File-backed needed: {} bytes ({:.2} MiB, {:.2} GiB)",
            plan.file_backed_needed,
            plan.file_backed_needed as f64 / (1024.0 * 1024.0),
            plan.file_backed_needed as f64 / (1024.0 * 1024.0 * 1024.0)
        );
        println!("  Strategy: Model larger than budget – tensor data will be accessed file-backed on demand");
    }
    println!();

    println!("Legacy execution memory preflight:");
    if let Some(execution) = &plan.execution_memory {
        println!(
            "  Policy-resident persistent weights: {} across {} tensors",
            format_bytes(execution.persistent_resident_bytes),
            execution.resident_persistent_count
        );
        println!(
            "  Streamed persistent tensors: {}",
            execution.streamed_persistent_count
        );
        println!(
            "  Persistent startup peak: {}",
            format_bytes(execution.persistent_startup_peak_bytes)
        );
        println!(
            "  Largest layer: {} ({} tensors, resident {}, load peak {})",
            execution.largest_layer_index,
            execution.largest_layer_tensor_count,
            format_bytes(execution.largest_layer_resident_bytes),
            format_bytes(execution.largest_layer_load_peak_bytes)
        );
        println!(
            "  Managed layer-streaming lower bound: {}",
            format_bytes(execution.managed_lower_bound_bytes)
        );
        println!(
            "  Lower bound fits requested budget: {}",
            yes_no(execution.layer_streaming_lower_bound_fits)
        );
        println!(
            "  Layer-cache byte capacity: {}",
            format_bytes(execution.layer_cache_capacity_bytes)
        );
        println!(
            "  Estimated maximum complete cached layers: {} (smallest layer {})",
            execution.max_complete_cached_layers,
            format_bytes(execution.min_layer_resident_bytes)
        );
        println!("  Cache capacity does not guarantee hits; execution order and mandatory workspaces can force eviction");
        println!(
            "  Layer reads per full forward: {} logical tensors -> {} estimated physical ranges",
            execution.logical_tensor_reads_per_forward,
            execution.estimated_physical_reads_per_forward
        );
        println!(
            "  Estimated read bytes per full forward: logical {} physical {} (gap overhead {})",
            format_bytes(execution.logical_tensor_bytes_per_forward),
            format_bytes(execution.estimated_physical_bytes_per_forward),
            format_bytes(execution.estimated_gap_bytes_per_forward)
        );
        println!("  Read estimate is descriptor-only; runtime falls back to individual reads when grouped-buffer headroom is unavailable");
        println!("  Scope: necessary but not sufficient; excludes forward activations, KV cache, logits, and streamed-persistent workspaces");
    } else {
        println!(
            "  Unavailable: {}",
            plan.execution_preflight_error
                .as_deref()
                .unwrap_or("execution preflight unavailable")
        );
    }
    println!();

    println!("Generic byte-cache bound (informational):");
    println!(
        "  Capacity bound (informational): {} bytes ({:.2} MiB, {:.2} GiB)",
        plan.cache_capacity,
        plan.cache_capacity as f64 / (1024.0 * 1024.0),
        plan.cache_capacity as f64 / (1024.0 * 1024.0 * 1024.0)
    );
    println!(
        "  Policy: LRU (least recently used eviction), contents charged to the budget per entry"
    );
    println!("  Static overhead pre-reservation: none (scoped temp guards charge exact lifetimes)");
    println!("  Accounting: RAMforge-managed memory = memory tracked via MemoryBudget. Does NOT include total process RSS or OS page cache.");
    println!();

    println!("File-backed access:");
    println!("  Data source: {}", model.path.display());
    println!(
        "  Tensor data location: file-backed via offsets (data_start {} + tensor.offset)",
        model.data_start_offset
    );
    println!("  Access method: explicit read_range with validation (no full model load)");
    println!();

    println!("Note: the RAMforge budget covers tracked weights, KV cache, and temporary runtime allocations. For inference, use 'ramforge run'.");
}

fn output_json(
    model: &GgufModel,
    max_tensors: usize,
    model_set: Option<&GgufModelSet>,
) -> anyhow::Result<()> {
    use serde_json::json;

    let info = model.info();

    let mut metadata_json = serde_json::Map::new();
    for (k, v) in &model.metadata {
        let json_val = metadata_value_to_json(v);
        metadata_json.insert(k.clone(), json_val);
    }

    let tensors_json: Vec<_> = model
        .tensors
        .iter()
        .take(max_tensors)
        .map(|t| {
            json!({
                "name": t.name,
                "dimensions": t.dimensions,
                "ggml_type": t.ggml_type.name(),
                "ggml_type_id": t.ggml_type.as_u32(),
                "offset": t.offset,
                "file_offset": t.file_offset,
                "byte_length": t.byte_length,
                "num_elements": t.num_elements,
            })
        })
        .collect();

    let summary = model.type_summary();
    let model_support = ramforge_runtime::support::model_execution_support(model);
    let execution_supported = model_support.is_legacy_supported();

    let shards_json: Option<Vec<_>> = model_set.map(|set| {
        set.shards
            .iter()
            .enumerate()
            .map(|(index, shard)| {
                let split_no = shard
                    .get_metadata(ramforge_core::model_set::SPLIT_NO_KEY)
                    .and_then(|value| value.as_u64())
                    .unwrap_or(index as u64);
                json!({
                    "split_no": split_no,
                    "path": shard.path,
                    "file_size": shard.file_size,
                    "data_start_offset": shard.data_start_offset,
                    "tensor_count": shard.tensors.len(),
                })
            })
            .collect()
    });

    let output = json!({
        "path": model.path,
        "file_size": model.file_size,
        "sharded": model_set.is_some_and(GgufModelSet::is_sharded),
        "shard_count": model_set.map_or(1, |set| set.shards.len()),
        "total_file_size": model_set.map_or(model.file_size, GgufModelSet::total_file_bytes),
        "shards": shards_json,
        "version": model.version,
        "alignment": model.alignment,
        "data_start_offset": model.data_start_offset,
        "architecture": info.architecture,
        "name": info.name,
        "description": info.description,
        "tensor_count": model.tensors.len(),
        "metadata_kv_count": model.metadata.len(),
        "context_length": info.context_length,
        "embedding_length": info.embedding_length,
        "block_count": info.block_count,
        "head_count": info.head_count,
        "head_count_kv": info.head_count_kv,
        "expert_count": info.expert_count,
        "expert_used_count": info.expert_used_count,
        "file_type": info.file_type,
        "tokenizer_model": info.tokenizer_model,
        "vocab_size": info.vocab_size,
        "type_summary": summary,
        "execution_supported": execution_supported,
        "execution_supported_scope": "legacy-ramforge-executor",
        "forgecore_execution_supported": model_support.is_forgecore_supported(),
        "unsupported_tensor_formats": model_support.unsupported_tensor_formats,
        "total_tensor_bytes": model.total_tensor_bytes(),
        "profile": ramforge_runtime::model_profile(model),
        "tensors": tensors_json,
        "tensors_truncated": model.tensors.len() > max_tensors,
        "total_tensors": model.tensors.len(),
        "metadata": metadata_json,
    });

    println!("{}", serde_json::to_string_pretty(&output)?);
    Ok(())
}

fn output_plan_json(
    plan: &ramforge_runtime::plan::PlanResult,
    model: &GgufModel,
    requirements: Option<&ramforge_runtime::model_requirements::ModelRequirements>,
    expert: Option<&ramforge_runtime::ExpertAccounting>,
    expert_layout: Option<&ramforge_runtime::ExpertLayout>,
) -> anyhow::Result<()> {
    use serde_json::json;

    let allocations: std::collections::BTreeMap<String, u64> =
        plan.budget.allocations().clone().into_iter().collect();
    let execution_preflight = if let Some(execution) = &plan.execution_memory {
        json!({
            "available": true,
            "block_count": execution.block_count,
            "resident_persistent_count": execution.resident_persistent_count,
            "streamed_persistent_count": execution.streamed_persistent_count,
            "persistent_resident_bytes": execution.persistent_resident_bytes,
            "persistent_startup_peak_bytes": execution.persistent_startup_peak_bytes,
            "largest_layer_index": execution.largest_layer_index,
            "largest_layer_tensor_count": execution.largest_layer_tensor_count,
            "largest_layer_resident_bytes": execution.largest_layer_resident_bytes,
            "largest_layer_load_peak_bytes": execution.largest_layer_load_peak_bytes,
            "managed_lower_bound_bytes": execution.managed_lower_bound_bytes,
            "layer_streaming_lower_bound_fits": execution.layer_streaming_lower_bound_fits,
            "layer_cache_capacity_bytes": execution.layer_cache_capacity_bytes,
            "max_complete_cached_layers": execution.max_complete_cached_layers,
            "min_layer_resident_bytes": execution.min_layer_resident_bytes,
            "logical_tensor_reads_per_forward": execution.logical_tensor_reads_per_forward,
            "estimated_physical_reads_per_forward": execution.estimated_physical_reads_per_forward,
            "logical_tensor_bytes_per_forward": execution.logical_tensor_bytes_per_forward,
            "estimated_physical_bytes_per_forward": execution.estimated_physical_bytes_per_forward,
            "estimated_gap_bytes_per_forward": execution.estimated_gap_bytes_per_forward,
            "read_estimate_scope": "descriptor-only; runtime may fall back to individual reads when grouped-buffer headroom is unavailable",
            "cache_scope": "capacity estimate only; execution order and mandatory workspaces determine actual retention and hits",
            "scope": "necessary but not sufficient; excludes activations, KV cache, logits, and streamed-persistent workspaces",
        })
    } else {
        json!({
            "available": false,
            "reason": plan.execution_preflight_error.as_deref(),
        })
    };

    let model_support = ramforge_runtime::support::model_execution_support(model);
    let execution_supported = model_support.is_legacy_supported();
    let output = json!({
        "model": {
            "path": model.path,
            "file_size": plan.file_size,
            "architecture": plan.architecture,
            "tensor_count": plan.tensor_count,
            "total_tensor_bytes": plan.total_tensor_bytes,
            "execution_supported": execution_supported,
            "execution_supported_scope": "legacy-ramforge-executor",
            "forgecore_execution_supported": model_support.is_forgecore_supported(),
            "unsupported_tensor_formats": model_support.unsupported_tensor_formats,
        },
        "ram_budget": {
            "requested_str": format!("{} bytes", plan.ram_requested),
            "requested_bytes": plan.ram_requested,
            "total": plan.budget.total_bytes(),
            "used": plan.budget.used_bytes(),
            "available": plan.available,
            "allocations": allocations,
        },
        "residency": {
            "fits_in_ram": plan.fits_in_ram,
            "file_backed_needed": plan.file_backed_needed,
        },
        "execution_preflight": execution_preflight,
        "kv_capacity": requirements.map(|requirements| json!({
            "context_tokens": requirements.context_tokens,
            "estimated_bytes": requirements.kv_cache_bytes.bytes,
            "certainty": requirements.kv_cache_bytes.certainty,
            "assumptions": requirements.assumptions,
            "scope": "metadata-derived estimate; not a native allocation or a reduction in weight bytes",
        })),
        "expert_capacity": expert,
        "expert_layout": expert_layout,
        "cache": {
            "capacity": plan.cache_capacity,
            "policy": "LRU",
            "overhead_reserved": plan.overhead_reserved,
        }
    });

    println!("{}", serde_json::to_string_pretty(&output)?);
    Ok(())
}

fn metadata_value_to_json(v: &ramforge_core::MetadataValue) -> serde_json::Value {
    use ramforge_core::MetadataValue;
    match v {
        MetadataValue::UInt8(x) => serde_json::json!(*x),
        MetadataValue::Int8(x) => serde_json::json!(*x),
        MetadataValue::UInt16(x) => serde_json::json!(*x),
        MetadataValue::Int16(x) => serde_json::json!(*x),
        MetadataValue::UInt32(x) => serde_json::json!(*x),
        MetadataValue::Int32(x) => serde_json::json!(*x),
        MetadataValue::Float32(x) => serde_json::json!(*x),
        MetadataValue::Bool(x) => serde_json::json!(*x),
        MetadataValue::String(s) => serde_json::json!(s),
        MetadataValue::UInt64(x) => serde_json::json!(*x),
        MetadataValue::Int64(x) => serde_json::json!(*x),
        MetadataValue::Float64(x) => serde_json::json!(*x),
        MetadataValue::Array(arr) => {
            let vals: Vec<_> = arr.values.iter().map(metadata_value_to_json).collect();
            serde_json::json!(vals)
        }
    }
}


#[allow(clippy::too_many_arguments)]
fn intelligence_identity(
    inputs: &AdaptiveInputs,
    context: u32,
    context_config: &ramforge_runtime::ContextConfig,
    threads: u32,
    batch: u32,
    device: &str,
    gpu_layers: u32,
    max_tokens: u32,
    ram_bytes: Option<u64>,
) -> anyhow::Result<ramforge_runtime::PerformanceIdentity> {
    let requirements = model_requirements(
        &inputs.gguf,
        ModelRequirementConfig {
            context_tokens: context,
            batch_tokens: batch,
            kv_bytes_per_element: 2,
        },
    );
    let resolved = RuntimePlan::resolve_with_context(
        &inputs.machine,
        &requirements,
        inputs
            .model
            .path
            .as_deref()
            .unwrap_or_default(),
        RuntimeProfileKind::MaximumPerformance,
        &ramforge_runtime::CustomRuntimeRequest {
            context_tokens: Some(context),
            batch_tokens: Some(batch),
            threads: Some(threads),
            load_mode: Some("mmap".to_string()),
            no_repack: Some(false),
            device: Some(device.to_string()),
            gpu_layers: Some(gpu_layers),
        },
        context_config,
    )
    .map_err(|error| anyhow::anyhow!(error))?;
    let mut workload = ramforge_runtime::workload_from_plan(
        &resolved,
        "off",
        inputs.draft_path.as_ref().map(|_| 8),
        Some(max_tokens),
        ram_bytes,
    );
    workload.draft_model_fingerprint = inputs.draft_fingerprint.clone();
    Ok(ramforge_runtime::performance_identity_with_plan(
        &inputs.model,
        &inputs.hardware,
        &workload,
        &resolved,
    ))
}

fn load_intelligence_store(
    path: Option<&PathBuf>,
) -> anyhow::Result<ramforge_runtime::PerformanceProfileStore> {
    match path {
        Some(path) => ramforge_runtime::PerformanceProfileStore::load(path)
            .map_err(|error| anyhow::anyhow!(error)),
        None => Ok(ramforge_runtime::PerformanceProfileStore::default()),
    }
}

fn prediction_line(prediction: &ramforge_runtime::intelligence::Prediction) -> String {
    if prediction.abstained {
        format!(
            "{:<28} abstained ({})",
            prediction.metric.label(),
            prediction
                .abstention
                .map(|reason| reason.label().to_string())
                .unwrap_or_else(|| "unknown".to_string())
        )
    } else {
        let estimate = prediction.estimate.unwrap_or(0.0);
        let lower = prediction.lower.unwrap_or(estimate);
        let upper = prediction.upper.unwrap_or(estimate);
        format!(
            "{:<28} {:.4} {} interval {:.4}..{:.4} confidence={} evidence={} extrapolation={}",
            prediction.metric.label(),
            estimate,
            prediction.unit,
            lower,
            upper,
            prediction.confidence.label(),
            prediction.evidence_count,
            prediction.extrapolation.label()
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn run_forecast(
    model_path: PathBuf,
    ram_str: Option<String>,
    context: u32,
    max_tokens: u32,
    context_args: ContextArgs,
    device: String,
    gpu_layers: u32,
    performance_profile: Option<PathBuf>,
    json_output: bool,
) -> anyhow::Result<()> {
    let ram_bytes = ram_str
        .as_deref()
        .map(parse_memory_size)
        .transpose()
        .map_err(|error| anyhow::anyhow!("invalid --ram: {error}"))?;
    let context_config = context_args.config()?;
    let threads = resolve_thread_count(context_args.threads)?;
    let batch = context_config.batch_tokens.unwrap_or(64).max(1);
    let inputs = collect_adaptive_inputs(
        &model_path,
        ram_bytes,
        context,
        batch,
        threads,
        &context_config,
        None,
    )?;
    let identity = intelligence_identity(
        &inputs,
        context,
        &context_config,
        threads,
        batch,
        &device,
        gpu_layers,
        max_tokens,
        ram_bytes,
    )?;
    let store = load_intelligence_store(performance_profile.as_ref())?;
    let predictor = ramforge_runtime::intelligence::Predictor::with_context(
        &store,
        &inputs.model,
        &inputs.hardware,
    );
    let metrics = [
        ramforge_runtime::intelligence::PredictionMetric::Feasibility,
        ramforge_runtime::intelligence::PredictionMetric::PeakRamBytes,
        ramforge_runtime::intelligence::PredictionMetric::PeakVramBytes,
        ramforge_runtime::intelligence::PredictionMetric::PrefillTokensPerSecond,
        ramforge_runtime::intelligence::PredictionMetric::DecodeTokensPerSecond,
        ramforge_runtime::intelligence::PredictionMetric::GenerationTokensPerSecond,
        ramforge_runtime::intelligence::PredictionMetric::TimeToFirstTokenNs,
        ramforge_runtime::intelligence::PredictionMetric::GenerationLatencyNs,
    ];
    let predictions = metrics
        .iter()
        .map(|metric| predictor.predict(&identity, *metric))
        .collect::<Vec<_>>();
    let validation = predictor.validate(
        ramforge_runtime::intelligence::PredictionMetric::DecodeTokensPerSecond,
    );
    if json_output {
        let value = serde_json::json!({
            "schema_version": ramforge_runtime::intelligence::PREDICTION_SCHEMA_VERSION,
            "identity": identity,
            "predictions": predictions,
            "validation": validation,
        });
        println!("{}", serde_json::to_string_pretty(&value)?);
    } else {
        println!(
            "Forecast: model={:?} backend={} device={} context={} gpu_layers={} profile_records={}",
            inputs.model.fingerprint,
            identity.backend,
            identity.device_id,
            context,
            gpu_layers,
            store.records.len()
        );
        for prediction in &predictions {
            println!("  {}", prediction_line(prediction));
            for source in &prediction.uncertainty_sources {
                println!("    uncertainty: {source}");
            }
        }
        println!(
            "  validation(decode): points={} abstained={} mae={:.4} mape={} bps coverage={} bps baseline_mae={:.4} better={}",
            validation.evaluated,
            validation.abstained,
            validation.mae,
            validation.mape_bps,
            validation.coverage_bps,
            validation.baseline_mae,
            validation.better_than_baseline
        );
        println!(
            "  note: predictions are estimates, not measurements; abstention means calibrate, not zero"
        );
    }
    Ok(())
}

fn run_quality_compare(
    baseline_path: PathBuf,
    candidate_path: PathBuf,
    strict: bool,
    allow_similar: bool,
    json_output: bool,
) -> anyhow::Result<()> {
    let baseline_text = std::fs::read_to_string(&baseline_path)
        .map_err(|error| anyhow::anyhow!("read baseline report: {error}"))?;
    let candidate_text = std::fs::read_to_string(&candidate_path)
        .map_err(|error| anyhow::anyhow!("read candidate report: {error}"))?;
    let baseline: ramforge_runtime::BenchmarkReport = serde_json::from_str(&baseline_text)
        .map_err(|error| anyhow::anyhow!("parse baseline report: {error}"))?;
    let candidate: ramforge_runtime::BenchmarkReport = serde_json::from_str(&candidate_text)
        .map_err(|error| anyhow::anyhow!("parse candidate report: {error}"))?;
    baseline.validate().map_err(|error| anyhow::anyhow!(error))?;
    candidate.validate().map_err(|error| anyhow::anyhow!(error))?;
    let baseline_samples = baseline
        .runs_detail
        .iter()
        .map(ramforge_runtime::intelligence::OutputSample::from_run)
        .collect::<Vec<_>>();
    let candidate_samples = candidate
        .runs_detail
        .iter()
        .map(ramforge_runtime::intelligence::OutputSample::from_run)
        .collect::<Vec<_>>();
    let config = if strict {
        ramforge_runtime::intelligence::QualityGateConfig::strict()
    } else {
        ramforge_runtime::intelligence::QualityGateConfig::default()
    };
    let report = ramforge_runtime::intelligence::evaluate_quality(
        &baseline_samples,
        &candidate_samples,
        &config,
    );
    if json_output {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!(
            "Quality: status={} prompts={} exact={} token_agreement={} bps edit_similarity={} bps text_similarity={:?} deterministic={}/{}",
            report.status.label(),
            report.prompts,
            report.exact_matches,
            report.mean_token_agreement_bps,
            report.mean_token_edit_similarity_bps,
            report.mean_text_similarity_bps,
            report.baseline_deterministic,
            report.candidate_deterministic
        );
        for reason in &report.reasons {
            println!("  reason: {reason}");
        }
        for limitation in &report.limitations {
            println!("  limitation: {limitation}");
        }
    }
    if !report.is_acceptable(allow_similar) {
        return Err(anyhow::anyhow!(
            "quality gate rejected the candidate (status={})",
            report.status.label()
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn intelligence_candidates(
    inputs: &AdaptiveInputs,
    context: u32,
    context_config: &ramforge_runtime::ContextConfig,
    threads: u32,
    batch: u32,
    device: &str,
    gpu_layers: u32,
    max_tokens: u32,
    ram_bytes: Option<u64>,
) -> anyhow::Result<Vec<ramforge_runtime::intelligence::PlanCandidateRequest>> {
    let model_bytes = inputs
        .model
        .tensor_payload_bytes
        .unwrap_or(inputs.model.file_bytes);
    let mut requests = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    let mut push = |id: &str, device: &str, layers: u32| -> anyhow::Result<()> {
        let identity = intelligence_identity(
            inputs,
            context,
            context_config,
            threads,
            batch,
            device,
            layers,
            max_tokens,
            ram_bytes,
        )?;
        if seen.insert(identity.key()) {
            requests.push(ramforge_runtime::intelligence::PlanCandidateRequest {
                id: id.to_string(),
                identity,
                model_bytes,
                quality: None,
            });
        }
        Ok(())
    };
    push("cpu", "cpu", 0)?;
    if gpu_layers > 0 || !device.eq_ignore_ascii_case("cpu") {
        push("requested", device, gpu_layers)?;
        if gpu_layers > 1 {
            push("half-layers", device, gpu_layers / 2)?;
        }
    }
    Ok(requests)
}

#[allow(clippy::too_many_arguments)]
fn run_intelligence_plan(
    model_path: PathBuf,
    ram_str: Option<String>,
    context: u32,
    context_args: ContextArgs,
    device: String,
    gpu_layers: u32,
    performance_profile: Option<PathBuf>,
    objective: String,
    quality: String,
    quality_report: Option<PathBuf>,
    max_ram: Option<String>,
    max_vram: Option<String>,
    max_ttft_ms: Option<u64>,
    min_decode: Option<f64>,
    json_output: bool,
) -> anyhow::Result<()> {
    let objective = ramforge_runtime::intelligence::PlanObjective::parse(&objective)
        .ok_or_else(|| anyhow::anyhow!("unknown objective {objective:?}"))?;
    let quality = ramforge_runtime::intelligence::QualityRequirement::parse(&quality)
        .ok_or_else(|| anyhow::anyhow!("unknown quality requirement {quality:?}"))?;
    let ram_bytes = ram_str
        .as_deref()
        .map(parse_memory_size)
        .transpose()
        .map_err(|error| anyhow::anyhow!("invalid --ram: {error}"))?;
    let context_config = context_args.config()?;
    let threads = resolve_thread_count(context_args.threads)?;
    let batch = context_config.batch_tokens.unwrap_or(64).max(1);
    let inputs = collect_adaptive_inputs(
        &model_path,
        ram_bytes,
        context,
        batch,
        threads,
        &context_config,
        None,
    )?;
    let mut candidates = intelligence_candidates(
        &inputs,
        context,
        &context_config,
        threads,
        batch,
        &device,
        gpu_layers,
        32,
        ram_bytes,
    )?;
    if let Some(path) = quality_report.as_ref() {
        let text = std::fs::read_to_string(path)
            .map_err(|error| anyhow::anyhow!("read quality report map: {error}"))?;
        let map: std::collections::BTreeMap<
            String,
            ramforge_runtime::intelligence::QualityReport,
        > = serde_json::from_str(&text)
            .map_err(|error| anyhow::anyhow!("parse quality report map: {error}"))?;
        for candidate in &mut candidates {
            if let Some(report) = map.get(&candidate.id) {
                candidate.quality = Some(report.clone());
            }
        }
    }
    let store = load_intelligence_store(performance_profile.as_ref())?;
    let predictor = ramforge_runtime::intelligence::Predictor::with_context(
        &store,
        &inputs.model,
        &inputs.hardware,
    );
    let constraints = ramforge_runtime::intelligence::PlanConstraints {
        max_ram_bytes: max_ram
            .as_deref()
            .map(parse_memory_size)
            .transpose()
            .map_err(|error| anyhow::anyhow!("invalid --max-ram: {error}"))?,
        max_vram_bytes: max_vram
            .as_deref()
            .map(parse_memory_size)
            .transpose()
            .map_err(|error| anyhow::anyhow!("invalid --max-vram: {error}"))?,
        max_context_tokens: Some(context),
        max_ttft_ns: max_ttft_ms.map(|value| value.saturating_mul(1_000_000)),
        min_decode_tokens_per_second: min_decode,
        quality,
        ..ramforge_runtime::intelligence::PlanConstraints::default()
    };
    constraints.validate().map_err(|error| anyhow::anyhow!(error))?;
    let plan = ramforge_runtime::intelligence::plan_execution(
        &predictor,
        &candidates,
        objective,
        &constraints,
    );
    plan.validate().map_err(|error| anyhow::anyhow!(error))?;
    if json_output {
        println!("{}", serde_json::to_string_pretty(&plan)?);
    } else {
        println!(
            "Intelligence plan: objective={} quality={:?} candidates={}",
            plan.objective.label(),
            constraints.quality,
            plan.candidates.len()
        );
        for candidate in &plan.candidates {
            let decode = candidate
                .predictions
                .get(&ramforge_runtime::intelligence::PredictionMetric::DecodeTokensPerSecond)
                .and_then(|prediction| prediction.estimate)
                .map(|value| format!("{value:.2} tok/s"))
                .unwrap_or_else(|| "decode unknown".to_string());
            println!(
                "  {:<14} eligible={} score={:?} quality={} confidence={}",
                candidate.id,
                candidate.eligible,
                candidate.score,
                candidate.quality_status.label(),
                candidate
                    .predictions
                    .get(&ramforge_runtime::intelligence::PredictionMetric::DecodeTokensPerSecond)
                    .map(|prediction| prediction.confidence.label())
                    .unwrap_or("none")
            );
            println!("    {decode}");
            for reason in &candidate.rejection_reasons {
                println!("    rejected: {reason}");
            }
            for tradeoff in &candidate.tradeoffs {
                println!("    tradeoff: {tradeoff}");
            }
        }
        match &plan.selected {
            Some(selected) => println!("Selected: {selected}"),
            None => println!("Selected: none"),
        }
        if let Some(calibration) = &plan.calibration {
            println!(
                "Calibration recommended: {} (metrics={:?}, max_experiments={})",
                calibration.reason, calibration.metrics, calibration.max_experiments
            );
        }
        for explanation in &plan.explanations {
            println!("  {explanation}");
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_calibration_advise(
    model_path: PathBuf,
    ram_str: Option<String>,
    context: u32,
    context_args: ContextArgs,
    device: String,
    gpu_layers: u32,
    performance_profile: Option<PathBuf>,
    objective: String,
    max_experiments: u32,
    max_minutes: u32,
    json_output: bool,
) -> anyhow::Result<()> {
    let objective = ramforge_runtime::intelligence::PlanObjective::parse(&objective)
        .ok_or_else(|| anyhow::anyhow!("unknown objective {objective:?}"))?;
    let ram_bytes = ram_str
        .as_deref()
        .map(parse_memory_size)
        .transpose()
        .map_err(|error| anyhow::anyhow!("invalid --ram: {error}"))?;
    let context_config = context_args.config()?;
    let threads = resolve_thread_count(context_args.threads)?;
    let batch = context_config.batch_tokens.unwrap_or(64).max(1);
    let inputs = collect_adaptive_inputs(
        &model_path,
        ram_bytes,
        context,
        batch,
        threads,
        &context_config,
        None,
    )?;
    let candidates = intelligence_candidates(
        &inputs,
        context,
        &context_config,
        threads,
        batch,
        &device,
        gpu_layers,
        32,
        ram_bytes,
    )?;
    let store = load_intelligence_store(performance_profile.as_ref())?;
    let predictor = ramforge_runtime::intelligence::Predictor::with_context(
        &store,
        &inputs.model,
        &inputs.hardware,
    );
    let budget = ramforge_runtime::intelligence::CalibrationBudget {
        max_experiments,
        max_total_minutes: max_minutes,
        ..ramforge_runtime::intelligence::CalibrationBudget::default()
    };
    budget.validate().map_err(|error| anyhow::anyhow!(error))?;
    let identities = candidates
        .iter()
        .map(|candidate| candidate.identity.clone())
        .collect::<Vec<_>>();
    let selection = ramforge_runtime::intelligence::propose_experiments(
        &predictor,
        &identities,
        objective,
        &budget,
    );
    if json_output {
        println!("{}", serde_json::to_string_pretty(&selection)?);
    } else {
        println!(
            "Calibration advice: objective={} budget={} experiments",
            selection.objective.label(),
            selection.budget.max_experiments
        );
        for proposal in &selection.proposals {
            println!(
                "  {:<28} priority={} bps confidence={} bps minutes={} context={} threads={}",
                proposal.id,
                proposal.priority_bps,
                proposal.predicted_confidence_bps,
                proposal.estimated_minutes,
                proposal.identity.workload.context_tokens,
                proposal.identity.workload.threads
            );
            for reason in &proposal.reasons {
                println!("    {reason}");
            }
        }
        if selection.proposals.is_empty() {
            println!("  no experiment cleared the priority threshold");
        }
        for note in &selection.notes {
            println!("  note: {note}");
        }
    }
    Ok(())
}


struct CliCalibrationExecutor<'a> {
    inputs: &'a AdaptiveInputs,
    context_config: &'a ramforge_runtime::ContextConfig,
    device: String,
    gpu_layers: u32,
    batch: u32,
    threads: u32,
    ram_bytes: Option<u64>,
}

impl ramforge_runtime::onboarding::CalibrationExecutor for CliCalibrationExecutor<'_> {
    fn execute(
        &mut self,
        workload: &ramforge_runtime::onboarding::CalibrationWorkload,
        _target: &ramforge_runtime::PerformanceIdentity,
    ) -> Result<
        ramforge_runtime::onboarding::CalibrationExecution,
        ramforge_runtime::onboarding::CalibrationFailure,
    > {
        let started = std::time::Instant::now();
        let failure = |message: String| ramforge_runtime::onboarding::CalibrationFailure {
            status: ramforge_runtime::onboarding::CalibrationStatus::Failed,
            message,
        };
        let requirements = model_requirements(
            &self.inputs.gguf,
            ModelRequirementConfig {
                context_tokens: workload.context_tokens,
                batch_tokens: self.batch,
                kv_bytes_per_element: 2,
            },
        );
        let resolved = RuntimePlan::resolve_with_context(
            &self.inputs.machine,
            &requirements,
            self.inputs
                .model
                .path
                .as_deref()
                .unwrap_or_default(),
            RuntimeProfileKind::MaximumPerformance,
            &ramforge_runtime::CustomRuntimeRequest {
                context_tokens: Some(workload.context_tokens),
                batch_tokens: Some(self.batch),
                threads: Some(self.threads),
                load_mode: Some("mmap".to_string()),
                no_repack: Some(false),
                device: Some(self.device.clone()),
                gpu_layers: Some(self.gpu_layers),
            },
            self.context_config,
        )
        .map_err(|error| failure(error.to_string()))?;
        let config = ramforge_runtime::BenchmarkConfig {
            runs: workload.runs,
            warmup_runs: workload.warmup_runs,
            prompt: workload.prompt.clone().unwrap_or_default(),
            max_tokens: workload.max_tokens,
            ..ramforge_runtime::BenchmarkConfig::default()
        };
        config
            .validate()
            .map_err(|error| failure(format!("invalid calibration workload: {error}")))?;
        let report = ramforge_runtime::run_benchmark(resolved.clone(), config)
            .map_err(|error| failure(format!("calibration execution failed: {error}")))?;
        let mut measured_workload = ramforge_runtime::workload_from_plan(
            &resolved,
            "off",
            None,
            Some(workload.max_tokens),
            self.ram_bytes,
        );
        measured_workload.draft_model_fingerprint = None;
        let identity = ramforge_runtime::performance_identity_with_plan(
            &self.inputs.model,
            &self.inputs.hardware,
            &measured_workload,
            &resolved,
        );
        let record = ramforge_runtime::PerformanceRecord::from_benchmark(identity, &report);
        let mut notes = vec![
            format!("workload={} level={}", workload.adapter_id, workload.level.label()),
            format!("effective_backend={}", report.plan.effective.backend),
            format!("effective_gpu_layers={:?}", report.effective_gpu_layers),
            format!(
                "runs={} last_generated_tokens={:?} last_stop={:?}",
                report.runs_detail.len(),
                report.runs_detail.last().map(|run| run.generated_tokens),
                report.runs_detail.last().map(|run| run.stop_reason.clone())
            ),
        ];
        if let Some(expected) = workload.expected_contains.as_ref() {
            let text = report
                .runs_detail
                .last()
                .and_then(|run| run.output_text.as_deref())
                .unwrap_or("");
            if text.to_ascii_lowercase().contains(&expected.to_ascii_lowercase()) {
                notes.push(format!("smoke output contains {expected:?}"));
            } else {
                notes.push(format!(
                    "smoke output did not contain {expected:?}; output validity is not assumed"
                ));
            }
        }
        Ok(ramforge_runtime::onboarding::CalibrationExecution {
            record,
            quality: None,
            duration_ms: started.elapsed().as_millis() as u64,
            notes,
        })
    }
}


struct CliQualityExecutor<'a> {
    inputs: &'a AdaptiveInputs,
    context_config: &'a ramforge_runtime::ContextConfig,
    device: String,
    gpu_layers: u32,
    batch: u32,
    threads: u32,
    context: u32,
}

impl ramforge_runtime::validation::QualityExecutor for CliQualityExecutor<'_> {
    fn execute(
        &mut self,
        scenario: &ramforge_runtime::validation::Scenario,
        _target: &ramforge_runtime::PerformanceIdentity,
    ) -> ramforge_runtime::validation::GenerationResult {
        let started = std::time::Instant::now();
        let requirements = model_requirements(
            &self.inputs.gguf,
            ModelRequirementConfig {
                context_tokens: self.context,
                batch_tokens: self.batch,
                kv_bytes_per_element: 2,
            },
        );
        let resolved = match RuntimePlan::resolve_with_context(
            &self.inputs.machine,
            &requirements,
            self.inputs
                .model
                .path
                .as_deref()
                .unwrap_or_default(),
            RuntimeProfileKind::MaximumPerformance,
            &ramforge_runtime::CustomRuntimeRequest {
                context_tokens: Some(self.context),
                batch_tokens: Some(self.batch),
                threads: Some(self.threads),
                load_mode: Some("mmap".to_string()),
                no_repack: Some(false),
                device: Some(self.device.clone()),
                gpu_layers: Some(self.gpu_layers),
            },
            self.context_config,
        ) {
            Ok(plan) => plan,
            Err(error) => {
                return ramforge_runtime::validation::GenerationResult::failure(
                    ramforge_runtime::validation::GenerationOutcome::RuntimeError,
                    format!("runtime plan failed: {error}"),
                )
            }
        };
        let config = ramforge_runtime::BenchmarkConfig {
            runs: 1,
            warmup_runs: 0,
            prompt: scenario.prompt.clone(),
            max_tokens: scenario.token_budget,
            ..ramforge_runtime::BenchmarkConfig::default()
        };
        let report = match ramforge_runtime::run_benchmark(resolved, config) {
            Ok(report) => report,
            Err(error) => {
                let message = error.to_string();
                let lower = message.to_ascii_lowercase();
                let outcome = if lower.contains("load") || lower.contains("model") {
                    ramforge_runtime::validation::GenerationOutcome::ModelLoadError
                } else if lower.contains("unsupported") {
                    ramforge_runtime::validation::GenerationOutcome::UnsupportedModel
                } else {
                    ramforge_runtime::validation::GenerationOutcome::RuntimeError
                };
                return ramforge_runtime::validation::GenerationResult::failure(outcome, message);
            }
        };
        let Some(run) = report.runs_detail.last() else {
            return ramforge_runtime::validation::GenerationResult::failure(
                ramforge_runtime::validation::GenerationOutcome::Inconclusive,
                "benchmark produced no measured run",
            );
        };
        ramforge_runtime::validation::GenerationResult::classify(
            run.output_token_ids.clone(),
            run.output_text.clone().unwrap_or_default(),
            run.stop_reason.clone(),
            started.elapsed().as_millis() as u64,
            None,
        )
    }
}

fn record_quality_run(
    store: &mut ramforge_runtime::PerformanceProfileStore,
    run: ramforge_runtime::validation::QualityRunRecord,
) -> anyhow::Result<()> {
    store
        .validation
        .record_quality_run(run)
        .map_err(|error| anyhow::anyhow!(error))
}

fn persist_store_if_requested(
    store: &ramforge_runtime::PerformanceProfileStore,
    path: Option<&PathBuf>,
) -> anyhow::Result<()> {
    if let Some(path) = path {
        store.save(path).map_err(|error| anyhow::anyhow!(error))?;
    }
    Ok(())
}

fn print_quality_run(run: &ramforge_runtime::validation::QualityRunRecord) {
    println!(
        "Quality: status={} suite={} version={} scenarios={} mode={}",
        run.status.label(),
        run.suite_id,
        run.suite_version,
        run.scenarios.len(),
        run.mode.label()
    );
    for scenario in &run.scenarios {
        println!(
            "  {:<40} status={} attempts={} prompt={:?}",
            scenario.scenario_id,
            scenario.status.label(),
            scenario.attempts.len(),
            scenario.prompt
        );
        for attempt in &scenario.attempts {
            println!(
                "    attempt {} outcome={} tokens={} stop={:?} status={} duration={} ms",
                attempt.scenario_id,
                attempt.outcome.label(),
                attempt.generated_tokens,
                attempt.stop_reason,
                attempt.status.label(),
                attempt.duration_ms
            );
            if let Some(error) = attempt.error.as_ref() {
                println!("      error: {error}");
            }
            for check in &attempt.checks {
                println!("      check: {check}");
            }
        }
        for reason in &scenario.reasons {
            println!("    reason: {reason}");
        }
    }
    for limitation in &run.limitations {
        println!("  limitation: {limitation}");
    }
}

fn print_onboard_report(report: &ramforge_runtime::onboarding::OnboardingReport) {
    println!(
        "Onboard: status={} action={} level={} model={:?} quant={:?}",
        report.status,
        report.decision.action.label(),
        report.decision.level.label(),
        report.model.artifact.architecture,
        report.model.artifact.quantization
    );
    println!(
        "  tasks: {:?} modalities: {:?} shards={} verification=fast-unverified",
        report.model.tasks, report.model.modalities, report.model.artifact.shard_count
    );
    println!(
        "  hardware: cpu={:?} cores={:?} ram={} backends={:?}",
        report.hardware.profile.cpu_model,
        report.hardware.profile.physical_cores,
        report
            .hardware
            .profile
            .total_ram_bytes
            .map(format_bytes)
            .unwrap_or_else(|| "unknown".to_string()),
        report.hardware.profile.backends
    );
    println!("  decision: {}", report.decision.reason);
    println!(
        "  evidence: exact={} compatible={} decode_confidence={} bps",
        report.decision.evidence.exact_records,
        report.decision.evidence.compatible_records,
        report.decision.evidence.decode_confidence_bps
    );
    if let Some(calibration) = &report.calibration {
        println!(
            "  calibration: status={} level={} duration={} ms adapter={:?}",
            calibration.status.label(),
            calibration.level.label(),
            calibration.duration_ms,
            calibration.adapter_id
        );
        if let Some(error) = calibration.error.as_ref() {
            println!("    error: {error}");
        }
        for note in &calibration.notes {
            println!("    note: {note}");
        }
    }
    println!(
        "  registry: exact={} compatible={} stale={} calibration_runs={}",
        report.registry.exact_records,
        report.registry.compatible_records,
        report.registry.stale_records,
        report.registry.calibration_runs
    );
    println!(
        "  quality: status={} latest_run={:?}",
        report.quality_status.label(),
        report.latest_quality_run_id
    );
    for metric in [
        ramforge_runtime::intelligence::PredictionMetric::DecodeTokensPerSecond,
        ramforge_runtime::intelligence::PredictionMetric::TimeToFirstTokenNs,
        ramforge_runtime::intelligence::PredictionMetric::PeakRamBytes,
        ramforge_runtime::intelligence::PredictionMetric::PeakVramBytes,
    ] {
        if let Some(prediction) = report.predictions.get(&metric) {
            println!("  {}", prediction_line(prediction));
        }
    }
    for warning in &report.decision.warnings {
        println!("  warning: {warning}");
    }
}

#[allow(clippy::too_many_arguments)]
fn run_automatic_quality(
    inputs: &AdaptiveInputs,
    model: &ramforge_runtime::onboarding::ModelIntelligence,
    context: u32,
    context_config: &ramforge_runtime::ContextConfig,
    threads: u32,
    batch: u32,
    device: &str,
    gpu_layers: u32,
    ram_bytes: Option<u64>,
    max_scenarios: u32,
    mode: ramforge_runtime::validation::ValidationMode,
    store: &mut ramforge_runtime::PerformanceProfileStore,
) -> anyhow::Result<Option<ramforge_runtime::validation::QualityRunRecord>> {
    let policy = ramforge_runtime::validation::ScenarioSelectionPolicy {
        max_scenarios: max_scenarios.max(1) as usize,
        ..ramforge_runtime::validation::ScenarioSelectionPolicy::default()
    };
    let selection =
        ramforge_runtime::validation::select_automatic_scenarios(model, &policy);
    if selection.status != ramforge_runtime::validation::ScenarioSelectionStatus::Selected {
        println!(
            "Quality: automatic selection abstained: {}",
            selection.reasons.join("; ")
        );
        return Ok(None);
    }
    let target = intelligence_identity(
        inputs,
        context,
        context_config,
        threads,
        batch,
        device,
        gpu_layers,
        64,
        ram_bytes,
    )?;
    let request = ramforge_runtime::validation::TestSuiteRequest {
        suite_id: format!("automatic.{}", selection.size_band.label()),
        suite_version: 1,
        mode,
        scenarios: selection.scenarios,
        fallback: selection.fallback,
        budget: ramforge_runtime::validation::TestBudget {
            max_scenarios,
            ..ramforge_runtime::validation::TestBudget::default()
        },
    };
    let mut executor = CliQualityExecutor {
        inputs,
        context_config,
        device: device.to_string(),
        gpu_layers,
        batch,
        threads,
        context,
    };
    let run = ramforge_runtime::validation::run_quality_suite(
        model.fingerprint().map(str::to_string),
        &target,
        &request,
        &mut executor,
    );
    record_quality_run(store, run.clone())?;
    Ok(Some(run))
}

#[allow(clippy::too_many_arguments)]
fn run_onboard(
    model_path: PathBuf,
    ram_str: Option<String>,
    context: u32,
    context_args: ContextArgs,
    device: String,
    gpu_layers: u32,
    performance_profile: Option<PathBuf>,
    mode: String,
    level: String,
    max_contexts: u32,
    max_experiments: u32,
    max_minutes: u32,
    no_calibrate: bool,
    json_output: bool,
) -> anyhow::Result<()> {
    let mut mode = ramforge_runtime::validation::ValidationMode::parse(&mode)
        .ok_or_else(|| anyhow::anyhow!("unknown validation mode {mode:?}"))?;
    if no_calibrate {
        mode = if mode.includes_quality() {
            ramforge_runtime::validation::ValidationMode::QualityOnly
        } else {
            ramforge_runtime::validation::ValidationMode::None
        };
    }
    let level = ramforge_runtime::onboarding::CalibrationLevel::parse(&level)
        .ok_or_else(|| anyhow::anyhow!("unknown calibration level {level:?}"))?;
    if mode.includes_calibration() && level == ramforge_runtime::onboarding::CalibrationLevel::Structural {
        return Err(anyhow::anyhow!(
            "calibration mode requires smoke, microbenchmark or extended level"
        ));
    }
    let ram_bytes = ram_str
        .as_deref()
        .map(parse_memory_size)
        .transpose()
        .map_err(|error| anyhow::anyhow!("invalid --ram: {error}"))?;
    let context_config = context_args.config()?;
    let threads = resolve_thread_count(context_args.threads)?;
    let batch = context_config.batch_tokens.unwrap_or(64).max(1);
    let inputs = collect_adaptive_inputs(
        &model_path,
        ram_bytes,
        context,
        batch,
        threads,
        &context_config,
        None,
    )?;
    let model = ramforge_runtime::onboarding::inspect_model_set(
        &inputs.gguf,
        &inputs.shard_paths,
    );
    let hardware = ramforge_runtime::onboarding::validate_hardware(
        &inputs.hardware,
        inputs.machine.collected_at_unix_ms,
        ramforge_runtime::profiling::now_unix_ms(),
    );
    let calibration_max_tokens = if mode.includes_calibration() {
        ramforge_runtime::onboarding::CalibrationWorkload::for_level(level).2
    } else {
        64
    };
    let mut contexts = vec![context];
    if mode.includes_calibration()
        && level == ramforge_runtime::onboarding::CalibrationLevel::Extended
        && max_contexts > 1
    {
        let model_max = model.structure.context_max.unwrap_or(8_192).min(8_192) as u32;
        let mut next = context;
        for _ in 1..max_contexts.min(4) {
            next = next.saturating_mul(2).min(model_max).max(1);
            if next <= *contexts.last().unwrap_or(&0) || next > model_max {
                break;
            }
            contexts.push(next);
        }
    }
    let mut store = match performance_profile.as_ref() {
        Some(path) => ramforge_runtime::PerformanceProfileStore::load(path)
            .map_err(|error| anyhow::anyhow!(error))?,
        None => ramforge_runtime::PerformanceProfileStore::default(),
    };
    let budget = ramforge_runtime::onboarding::OnboardingBudget {
        mode,
        max_level: if mode.includes_calibration() {
            level
        } else {
            ramforge_runtime::onboarding::CalibrationLevel::Structural
        },
        max_experiments,
        max_runs_per_experiment: 3,
        max_minutes,
        allow_calibration: mode.includes_calibration(),
        ..ramforge_runtime::onboarding::OnboardingBudget::default()
    };
    budget.validate().map_err(|error| anyhow::anyhow!(error))?;
    let mut reports = Vec::new();
    let calibration_started = std::time::Instant::now();
    for (index, target_context) in contexts.iter().enumerate() {
        if index > 0
            && calibration_started.elapsed().as_secs()
                >= u64::from(max_minutes).saturating_mul(60)
        {
            eprintln!("Calibration time budget reached; remaining contexts were not run");
            break;
        }
        let target = intelligence_identity(
            &inputs,
            *target_context,
            &context_config,
            threads,
            batch,
            &device,
            gpu_layers,
            calibration_max_tokens,
            ram_bytes,
        )?;
        let request = ramforge_runtime::onboarding::OnboardingRequest {
            model: model.clone(),
            hardware: hardware.clone(),
            target,
            budget: budget.clone(),
        };
        let executed = mode.includes_calibration();
        let report = if executed {
            let mut executor = CliCalibrationExecutor {
                inputs: &inputs,
                context_config: &context_config,
                device: device.clone(),
                gpu_layers,
                batch,
                threads,
                ram_bytes,
            };
            ramforge_runtime::onboarding::onboard(request, &mut store, Some(&mut executor))
        } else {
            ramforge_runtime::onboarding::onboard(request, &mut store, None)
        }
        .map_err(|error| anyhow::anyhow!(error))?;
        report.validate().map_err(|error| anyhow::anyhow!(error))?;
        reports.push(report);
    }
    let quality_run = if mode.includes_quality() {
        run_automatic_quality(
            &inputs,
            &model,
            context,
            &context_config,
            threads,
            batch,
            &device,
            gpu_layers,
            ram_bytes,
            if mode == ramforge_runtime::validation::ValidationMode::Full { 3 } else { 2 },
            mode,
            &mut store,
        )?
    } else {
        None
    };
    if let Some(run) = quality_run.as_ref() {
        for report in reports.iter_mut() {
            report.quality_status = run.status;
            report.latest_quality_run_id = Some(run.run_id.clone());
        }
    }
    persist_store_if_requested(&store, performance_profile.as_ref())?;
    if json_output {
        let value = serde_json::json!({
            "mode": mode,
            "reports": reports,
            "quality": quality_run,
        });
        println!("{}", serde_json::to_string_pretty(&value)?);
    } else {
        for report in &reports {
            print_onboard_report(report);
        }
        if let Some(run) = quality_run.as_ref() {
            print_quality_run(run);
        } else if mode.includes_quality() {
            println!("Quality: no quality run was created");
        }
        if mode == ramforge_runtime::validation::ValidationMode::None {
            println!(
                "Note: validation mode none performed inspection and registry lookup only; no prompt or benchmark was executed."
            );
        }
    }
    Ok(())
}


fn resolve_named_scenarios(
    store: &ramforge_runtime::PerformanceProfileStore,
    scenario: Option<&str>,
    suite: Option<&str>,
) -> anyhow::Result<(
    Vec<ramforge_runtime::validation::Scenario>,
    Option<ramforge_runtime::validation::Scenario>,
    String,
    u32,
)> {
    if let Some(id) = scenario {
        let found = store
            .validation
            .scenario(id)
            .ok_or_else(|| anyhow::anyhow!("unknown scenario {id:?}"))?;
        return Ok((vec![found.clone()], None, format!("scenario.{id}"), 1));
    }
    if let Some(id) = suite {
        let suite = store
            .validation
            .suite(id)
            .ok_or_else(|| anyhow::anyhow!("unknown suite {id:?}"))?;
        let mut scenarios = Vec::new();
        for scenario_id in &suite.scenario_ids {
            let found = store
                .validation
                .scenario(scenario_id)
                .ok_or_else(|| anyhow::anyhow!("suite references unknown scenario {scenario_id:?}"))?;
            scenarios.push(found);
        }
        return Ok((scenarios, None, suite.id.clone(), suite.version));
    }
    Ok((Vec::new(), None, String::new(), 0))
}

#[allow(clippy::too_many_arguments)]
fn run_test(
    model_path: PathBuf,
    ram_str: Option<String>,
    context: u32,
    context_args: ContextArgs,
    device: String,
    gpu_layers: u32,
    performance_profile: Option<PathBuf>,
    prompt: Option<String>,
    prompt_file: Option<PathBuf>,
    scenario: Option<String>,
    suite: Option<String>,
    automatic: bool,
    expected: Option<String>,
    max_tokens: u32,
    max_scenarios: u32,
    json_output: bool,
) -> anyhow::Result<()> {
    let ram_bytes = ram_str
        .as_deref()
        .map(parse_memory_size)
        .transpose()
        .map_err(|error| anyhow::anyhow!("invalid --ram: {error}"))?;
    let context_config = context_args.config()?;
    let threads = resolve_thread_count(context_args.threads)?;
    let batch = context_config.batch_tokens.unwrap_or(64).max(1);
    let inputs = collect_adaptive_inputs(
        &model_path,
        ram_bytes,
        context,
        batch,
        threads,
        &context_config,
        None,
    )?;
    let model = ramforge_runtime::onboarding::inspect_model_set(
        &inputs.gguf,
        &inputs.shard_paths,
    );
    let mut store = match performance_profile.as_ref() {
        Some(path) => ramforge_runtime::PerformanceProfileStore::load(path)
            .map_err(|error| anyhow::anyhow!(error))?,
        None => ramforge_runtime::PerformanceProfileStore::default(),
    };
    let mut fallback = None;
    let (scenarios, suite_id, suite_version, mode) = if let Some(text) = prompt {
        let manual = ramforge_runtime::validation::manual_scenario(
            text,
            expected,
            max_tokens,
            60_000,
            1,
            4_096,
            1,
        )
        .map_err(|error| anyhow::anyhow!(error))?;
        let id = manual.id.clone();
        let version = manual.version;
        (vec![manual], format!("manual.{id}"), version, ramforge_runtime::validation::ValidationMode::QualityOnly)
    } else if let Some(path) = prompt_file {
        let text = std::fs::read_to_string(&path)
            .map_err(|error| anyhow::anyhow!("read prompt file {}: {error}", path.display()))?;
        if text.len() > 32 * 1024 {
            return Err(anyhow::anyhow!("prompt file exceeds 32 KiB"));
        }
        let manual = ramforge_runtime::validation::manual_scenario(
            text,
            expected,
            max_tokens,
            60_000,
            1,
            4_096,
            1,
        )
        .map_err(|error| anyhow::anyhow!(error))?;
        let id = manual.id.clone();
        let version = manual.version;
        (vec![manual], format!("manual.{id}"), version, ramforge_runtime::validation::ValidationMode::QualityOnly)
    } else if scenario.is_some() || suite.is_some() {
        let (scenarios, _fallback, suite_id, suite_version) =
            resolve_named_scenarios(&store, scenario.as_deref(), suite.as_deref())?;
        (scenarios, suite_id, suite_version, ramforge_runtime::validation::ValidationMode::QualityOnly)
    } else {
        let _ = automatic;
        let selection = ramforge_runtime::validation::select_automatic_scenarios(
            &model,
            &ramforge_runtime::validation::ScenarioSelectionPolicy {
                max_scenarios: max_scenarios.max(1) as usize,
                ..ramforge_runtime::validation::ScenarioSelectionPolicy::default()
            },
        );
        if selection.status != ramforge_runtime::validation::ScenarioSelectionStatus::Selected {
            println!(
                "Quality: automatic selection abstained: {}",
                selection.reasons.join("; ")
            );
            return Ok(());
        }
        fallback = selection.fallback;
        (
            selection.scenarios,
            format!("automatic.{}", selection.size_band.label()),
            1,
            ramforge_runtime::validation::ValidationMode::QualityOnly,
        )
    };
    let max_budget = scenarios
        .iter()
        .map(|scenario| scenario.token_budget)
        .max()
        .unwrap_or(64);
    let target = intelligence_identity(
        &inputs,
        context,
        &context_config,
        threads,
        batch,
        &device,
        gpu_layers,
        max_budget,
        ram_bytes,
    )?;
    let budget = ramforge_runtime::validation::TestBudget {
        max_scenarios: scenarios.len().max(1) as u32,
        ..ramforge_runtime::validation::TestBudget::default()
    };
    let request = ramforge_runtime::validation::TestSuiteRequest {
        suite_id,
        suite_version,
        mode,
        scenarios,
        fallback,
        budget,
    };
    let mut executor = CliQualityExecutor {
        inputs: &inputs,
        context_config: &context_config,
        device,
        gpu_layers,
        batch,
        threads,
        context,
    };
    let run = ramforge_runtime::validation::run_quality_suite(
        model.fingerprint().map(str::to_string),
        &target,
        &request,
        &mut executor,
    );
    record_quality_run(&mut store, run.clone())?;
    persist_store_if_requested(&store, performance_profile.as_ref())?;
    if json_output {
        println!("{}", serde_json::to_string_pretty(&run)?);
    } else {
        print_quality_run(&run);
        println!(
            "Note: quality evidence is scoped to the listed scenarios and configuration; it is not a general quality certification."
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_evidence(
    model_path: PathBuf,
    ram_str: Option<String>,
    context: u32,
    context_args: ContextArgs,
    device: String,
    gpu_layers: u32,
    performance_profile: PathBuf,
    json_output: bool,
) -> anyhow::Result<()> {
    let ram_bytes = ram_str
        .as_deref()
        .map(parse_memory_size)
        .transpose()
        .map_err(|error| anyhow::anyhow!("invalid --ram: {error}"))?;
    let context_config = context_args.config()?;
    let threads = resolve_thread_count(context_args.threads)?;
    let batch = context_config.batch_tokens.unwrap_or(64).max(1);
    let inputs = collect_adaptive_inputs(
        &model_path,
        ram_bytes,
        context,
        batch,
        threads,
        &context_config,
        None,
    )?;
    let model = ramforge_runtime::onboarding::inspect_model_set(
        &inputs.gguf,
        &inputs.shard_paths,
    );
    let target = intelligence_identity(
        &inputs,
        context,
        &context_config,
        threads,
        batch,
        &device,
        gpu_layers,
        64,
        ram_bytes,
    )?;
    let store = ramforge_runtime::PerformanceProfileStore::load(&performance_profile)
        .map_err(|error| anyhow::anyhow!(error))?;
    let registry = ramforge_runtime::onboarding::OnboardingRegistry::new(&store).status_for(
        &target,
        ramforge_runtime::profiling::now_unix_ms(),
        30 * 24 * 60 * 60 * 1000,
    );
    let quality_status = store
        .validation
        .quality_status_for(model.fingerprint().unwrap_or(""));
    let latest_quality = store
        .validation
        .latest_quality_run(model.fingerprint().unwrap_or(""));
    let mut recommendations = Vec::new();
    if registry.exact_records == 0 && registry.compatible_records == 0 {
        recommendations.push("no performance evidence; run `onboard --mode calibration-only`".to_string());
    }
    if quality_status == ramforge_runtime::validation::QualityEvidenceStatus::NotRequested {
        recommendations.push("no quality evidence; run `test --automatic` or a manual prompt".to_string());
    }
    if recommendations.is_empty() {
        recommendations.push(
            "evidence exists; ordinary run does not automatically test or calibrate".to_string(),
        );
    }
    if json_output {
        let value = serde_json::json!({
            "model": {
                "fingerprint": model.fingerprint(),
                "tasks": model.tasks,
                "modalities": model.modalities,
                "shard_count": model.artifact.shard_count,
                "verification": model.artifact.verification,
            },
            "hardware": {
                "fingerprint": inputs.hardware.fingerprint,
                "dynamic_refresh_recommended": true,
            },
            "performance": registry,
            "quality_status": quality_status,
            "latest_quality_run": latest_quality,
            "recommendations": recommendations,
        });
        println!("{}", serde_json::to_string_pretty(&value)?);
    } else {
        println!(
            "Evidence: model={:?} tasks={:?} modalities={:?} shards={} verification={:?}",
            model.fingerprint(),
            model.tasks,
            model.modalities,
            model.artifact.shard_count,
            model.artifact.verification
        );
        println!(
            "  performance: exact={} compatible={} stale={} calibration_runs={}",
            registry.exact_records,
            registry.compatible_records,
            registry.stale_records,
            registry.calibration_runs
        );
        println!("  quality: status={}", quality_status.label());
        if let Some(run) = latest_quality {
            println!(
                "    latest suite={} version={} finished={:?}",
                run.suite_id, run.suite_version, run.finished_at_unix_ms
            );
        }
        for recommendation in &recommendations {
            println!("  recommendation: {recommendation}");
        }
        println!("  note: this command never executes a prompt or benchmark");
    }
    Ok(())
}

fn run_scenarios(command: ScenarioCommands) -> anyhow::Result<()> {
    match command {
        ScenarioCommands::List {
            performance_profile,
            json,
        } => {
            let store = match performance_profile.as_ref() {
                Some(path) => ramforge_runtime::PerformanceProfileStore::load(path)
                    .map_err(|error| anyhow::anyhow!(error))?,
                None => ramforge_runtime::PerformanceProfileStore::default(),
            };
            let scenarios = store.validation.all_scenarios();
            let suites = store.validation.all_suites();
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "scenarios": scenarios,
                        "suites": suites,
                    }))?
                );
            } else {
                for scenario in &scenarios {
                    println!(
                        "scenario {:<40} v{} {:?} {:?} tokens={} runs={}",
                        scenario.id,
                        scenario.version,
                        scenario.source,
                        scenario.task,
                        scenario.token_budget,
                        scenario.runs
                    );
                }
                for suite in &suites {
                    println!(
                        "suite    {:<40} v{} {:?} scenarios={}",
                        suite.id,
                        suite.version,
                        suite.source,
                        suite.scenario_ids.len()
                    );
                }
            }
            Ok(())
        }
        ScenarioCommands::Show {
            id,
            performance_profile,
            json,
        } => {
            let store = match performance_profile.as_ref() {
                Some(path) => ramforge_runtime::PerformanceProfileStore::load(path)
                    .map_err(|error| anyhow::anyhow!(error))?,
                None => ramforge_runtime::PerformanceProfileStore::default(),
            };
            let scenario = store
                .validation
                .scenario(&id)
                .ok_or_else(|| anyhow::anyhow!("unknown scenario {id:?}"))?;
            if json {
                println!("{}", serde_json::to_string_pretty(&scenario)?);
            } else {
                println!("id: {}", scenario.id);
                println!("version: {}", scenario.version);
                println!("name: {}", scenario.name);
                println!("source: {:?}", scenario.source);
                println!("task: {:?}", scenario.task);
                println!("prompt: {:?}", scenario.prompt);
                println!("expected: {:?}", scenario.expected);
                println!("token_budget: {}", scenario.token_budget);
                println!("timeout_ms: {}", scenario.timeout_ms);
                println!("runs: {}", scenario.runs);
                println!("tags: {:?}", scenario.tags);
                for limitation in &scenario.limitations {
                    println!("limitation: {limitation}");
                }
            }
            Ok(())
        }
        ScenarioCommands::Add {
            file,
            id,
            name,
            prompt,
            expected,
            max_tokens,
            timeout_ms,
            min_chars,
            max_chars,
            runs,
            replace,
            performance_profile,
            json,
        } => {
            let mut scenario = if let Some(path) = file {
                let text = std::fs::read_to_string(&path)
                    .map_err(|error| anyhow::anyhow!("read scenario file {}: {error}", path.display()))?;
                let scenario: ramforge_runtime::validation::Scenario =
                    serde_json::from_str(&text)
                        .map_err(|error| anyhow::anyhow!("parse scenario JSON: {error}"))?;
                scenario
            } else {
                let id = id.ok_or_else(|| anyhow::anyhow!("--id is required without --file"))?;
                let name = name.unwrap_or_else(|| id.clone());
                let prompt = prompt.ok_or_else(|| anyhow::anyhow!("--prompt is required without --file"))?;
                ramforge_runtime::validation::Scenario {
                    schema_version: ramforge_runtime::validation::SCENARIO_SCHEMA_VERSION,
                    id,
                    version: 1,
                    name,
                    description: "user-defined scenario".to_string(),
                    task: ramforge_runtime::onboarding::TaskKind::TextGeneration,
                    modalities: vec![ramforge_runtime::onboarding::Modality::Text],
                    prompt,
                    expected: expected
                        .map(ramforge_runtime::validation::ExpectedCheck::Contains)
                        .unwrap_or(ramforge_runtime::validation::ExpectedCheck::None),
                    min_output_chars: min_chars,
                    max_output_chars: max_chars,
                    token_budget: max_tokens,
                    timeout_ms,
                    runs,
                    temperature: 0,
                    difficulty: ramforge_runtime::validation::Difficulty::Smoke,
                    purpose: "user-defined test".to_string(),
                    limitations: vec![
                        "user scenario; scope is the listed prompt".to_string(),
                        "non-empty output is not proof of semantic correctness".to_string(),
                    ],
                    tags: vec!["user".to_string()],
                    source: ramforge_runtime::validation::ScenarioSource::User,
                    created_at_unix_ms: ramforge_runtime::profiling::now_unix_ms(),
                    updated_at_unix_ms: None,
                }
            };
            scenario.source = ramforge_runtime::validation::ScenarioSource::User;
            scenario.updated_at_unix_ms = ramforge_runtime::profiling::now_unix_ms();
            scenario.validate().map_err(|error| anyhow::anyhow!(error))?;
            let mut store = ramforge_runtime::PerformanceProfileStore::load(&performance_profile)
                .map_err(|error| anyhow::anyhow!(error))?;
            store
                .validation
                .upsert_scenario(scenario.clone(), replace)
                .map_err(|error| anyhow::anyhow!(error))?;
            store.save(&performance_profile).map_err(|error| anyhow::anyhow!(error))?;
            if json {
                println!("{}", serde_json::to_string_pretty(&scenario)?);
            } else {
                println!("Scenario stored: {} v{}", scenario.id, scenario.version);
            }
            Ok(())
        }
        ScenarioCommands::AddSuite {
            file,
            replace,
            performance_profile,
            json,
        } => {
            let text = std::fs::read_to_string(&file)
                .map_err(|error| anyhow::anyhow!("read suite file {}: {error}", file.display()))?;
            let mut suite: ramforge_runtime::validation::ScenarioSuite = serde_json::from_str(&text)
                .map_err(|error| anyhow::anyhow!("parse suite JSON: {error}"))?;
            suite.source = ramforge_runtime::validation::ScenarioSource::User;
            suite.updated_at_unix_ms = ramforge_runtime::profiling::now_unix_ms();
            suite.validate().map_err(|error| anyhow::anyhow!(error))?;
            let mut store = ramforge_runtime::PerformanceProfileStore::load(&performance_profile)
                .map_err(|error| anyhow::anyhow!(error))?;
            store
                .validation
                .upsert_suite(suite.clone(), replace)
                .map_err(|error| anyhow::anyhow!(error))?;
            store.save(&performance_profile).map_err(|error| anyhow::anyhow!(error))?;
            if json {
                println!("{}", serde_json::to_string_pretty(&suite)?);
            } else {
                println!("Suite stored: {} v{}", suite.id, suite.version);
            }
            Ok(())
        }
        ScenarioCommands::ShowSuite {
            id,
            performance_profile,
            json,
        } => {
            let store = match performance_profile.as_ref() {
                Some(path) => ramforge_runtime::PerformanceProfileStore::load(path)
                    .map_err(|error| anyhow::anyhow!(error))?,
                None => ramforge_runtime::PerformanceProfileStore::default(),
            };
            let suite = store
                .validation
                .suite(&id)
                .ok_or_else(|| anyhow::anyhow!("unknown suite {id:?}"))?;
            if json {
                println!("{}", serde_json::to_string_pretty(&suite)?);
            } else {
                println!("id: {}", suite.id);
                println!("version: {}", suite.version);
                println!("name: {}", suite.name);
                println!("source: {:?}", suite.source);
                println!("scenarios: {:?}", suite.scenario_ids);
            }
            Ok(())
        }
        ScenarioCommands::Remove {
            id,
            performance_profile,
            json,
        } => {
            let mut store = ramforge_runtime::PerformanceProfileStore::load(&performance_profile)
                .map_err(|error| anyhow::anyhow!(error))?;
            if !store.validation.remove_scenario(&id) {
                return Err(anyhow::anyhow!("user scenario {id:?} was not found"));
            }
            store.save(&performance_profile).map_err(|error| anyhow::anyhow!(error))?;
            if json {
                println!("{}", serde_json::json!({"removed": id}));
            } else {
                println!("Removed scenario {id}");
            }
            Ok(())
        }
    }
}


fn memory_requirements(
    inputs: &AdaptiveInputs,
    context: u32,
    batch: u32,
    context_config: &ramforge_runtime::ContextConfig,
) -> anyhow::Result<ramforge_runtime::model_requirements::ModelRequirements> {
    let mut requirements = model_requirements(
        &inputs.gguf,
        ModelRequirementConfig {
            context_tokens: context,
            batch_tokens: batch,
            kv_bytes_per_element: 2,
        },
    );
    if let (Some(k), Some(v)) = (context_config.kv_type_k, context_config.kv_type_v) {
        requirements
            .apply_kv_cache_types(k, v)
            .map_err(|error| anyhow::anyhow!(error))?;
    }
    Ok(requirements)
}

#[allow(clippy::too_many_arguments)]
fn collect_memory_snapshot_for(
    inputs: &AdaptiveInputs,
    context: u32,
    context_config: &ramforge_runtime::ContextConfig,
    threads: u32,
    batch: u32,
    device: &str,
    gpu_layers: u32,
    ram_bytes: Option<u64>,
) -> anyhow::Result<Vec<ramforge_runtime::memory_intel::MemorySnapshot>> {
    let requirements = memory_requirements(inputs, context, batch, context_config)?;
    let resolved = RuntimePlan::resolve_with_context(
        &inputs.machine,
        &requirements,
        inputs.model.path.as_deref().unwrap_or_default(),
        RuntimeProfileKind::MaximumPerformance,
        &ramforge_runtime::CustomRuntimeRequest {
            context_tokens: Some(context),
            batch_tokens: Some(batch),
            threads: Some(threads),
            load_mode: Some("mmap".to_string()),
            no_repack: Some(false),
            device: Some(device.to_string()),
            gpu_layers: Some(gpu_layers),
        },
        context_config,
    )
    .map_err(|error| anyhow::anyhow!(error))?;
    let mut service = ramforge_runtime::InferenceService::new(resolved.clone())
        .map_err(|error| anyhow::anyhow!(error))?;
    service.load().map_err(|error| anyhow::anyhow!(error))?;
    let mut workload = ramforge_runtime::workload_from_plan(
        &resolved,
        "off",
        None,
        Some(16),
        ram_bytes,
    );
    workload.draft_model_fingerprint = None;
    let identity = ramforge_runtime::performance_identity_with_plan(
        &inputs.model,
        &inputs.hardware,
        &workload,
        &resolved,
    );
    let load_observation = service
        .memory_observation()
        .map_err(|error| anyhow::anyhow!(error))?;
    let mut load_snapshot = ramforge_runtime::memory_intel::build_snapshot(
        &load_observation,
        &identity,
        &inputs.model,
        &inputs.hardware,
    );
    load_snapshot.phase = "model-loaded".to_string();
    service.ensure_session().map_err(|error| anyhow::anyhow!(error))?;
    let observation = service
        .memory_observation()
        .map_err(|error| anyhow::anyhow!(error))?;
    let status = service.status();
    service.unload();
    let mut snapshot = ramforge_runtime::memory_intel::build_snapshot(
        &observation,
        &identity,
        &inputs.model,
        &inputs.hardware,
    );
    snapshot.phase = "steady-state".to_string();
    snapshot.notes.push(format!("effective service state={:?}", status.state));
    Ok(vec![load_snapshot, snapshot])
}

fn store_memory_snapshot(
    store: &mut ramforge_runtime::PerformanceProfileStore,
    inputs: &AdaptiveInputs,
    snapshot: &ramforge_runtime::memory_intel::MemorySnapshot,
) -> anyhow::Result<()> {
    store.register_hardware(&inputs.hardware);
    store.register_model(&inputs.model);
    store
        .memory
        .record_snapshot(snapshot.clone())
        .map_err(|error| anyhow::anyhow!(error))
}

fn print_snapshot(snapshot: &ramforge_runtime::memory_intel::MemorySnapshot) {
    println!(
        "Memory snapshot: id={} phase={} backend={} context={} gpu_layers={} captured={:?}",
        snapshot.snapshot_id,
        if snapshot.phase.is_empty() { "unknown" } else { &snapshot.phase },
        snapshot.backend,
        snapshot.context_tokens,
        snapshot.gpu_layers,
        snapshot.captured_at_unix_ms
    );
    for capacity in &snapshot.capacities {
        println!(
            "  capacity {:<12} device={:?} total={:?} available={:?}",
            capacity.tier.label(),
            capacity.device_id,
            capacity.total_bytes,
            capacity.available_bytes
        );
    }
    for component in &snapshot.components {
        println!(
            "  {:<18} {:<12} device={:?} bytes={} basis={:?} overlap={} confidence={}",
            component.kind.label(),
            component.tier.label(),
            component.device_id,
            component.bytes,
            component.basis,
            component.overlapping,
            component.confidence_bps
        );
    }
    println!(
        "  accounted={} unaccounted={:?} process_rss={:?} process_pss={:?}",
        snapshot.accounted_bytes(),
        snapshot.unaccounted_bytes,
        snapshot.process_rss_bytes,
        snapshot.process_pss_bytes
    );
    for limitation in &snapshot.limitations {
        println!("  limitation: {limitation}");
    }
}

fn print_plan(plan: &ramforge_runtime::memory_intel::MemoryPlan) {
    println!(
        "Memory plan: id={} objective={} selected={:?} confidence={} bps",
        plan.plan_id,
        plan.constraints.objective.label(),
        plan.selected,
        plan.confidence_bps
    );
    for candidate in &plan.candidates {
        println!(
            "  {:<14} gpu_layers={} context={} feasible={} host={} vram={} predicted_decode={:?}",
            candidate.id,
            candidate.gpu_layers,
            candidate.context_tokens,
            candidate.feasible,
            candidate.estimate.host_required_bytes,
            candidate.estimate.vram_required_bytes,
            candidate
                .predicted
                .as_ref()
                .and_then(|prediction| prediction.decode_tokens_per_second)
        );
        for reason in &candidate.rejection_reasons {
            println!("    rejected: {reason}");
        }
    }
    for operation in &plan.unsupported_operations {
        println!("  unsupported: {operation}");
    }
    for explanation in &plan.explanations {
        println!("  {explanation}");
    }
    if let Some(recommendation) = plan.calibration_recommendation.as_ref() {
        println!("  calibration recommendation: {recommendation}");
    }
}

#[allow(clippy::too_many_arguments)]
fn execution_context_config(
    config: &ramforge_runtime::execution_intel::ExecutableConfiguration,
) -> anyhow::Result<ramforge_runtime::ContextConfig> {
    Ok(ramforge_runtime::ContextConfig {
        kv_type_k: Some(
            ramforge_runtime::KvCacheType::parse(&config.kv_type_k)
                .map_err(|error| anyhow::anyhow!(error))?,
        ),
        kv_type_v: Some(
            ramforge_runtime::KvCacheType::parse(&config.kv_type_v)
                .map_err(|error| anyhow::anyhow!(error))?,
        ),
        flash_attn: Some(
            ramforge_runtime::FlashAttentionMode::parse(&config.flash_attn)
                .map_err(|error| anyhow::anyhow!(error))?,
        ),
        batch_tokens: Some(config.batch_tokens),
        ubatch_tokens: Some(config.ubatch_tokens),
        sequence_max: Some(config.sequence_max),
        kv_unified: Some(config.kv_unified),
        threads_batch: Some(config.threads_batch),
        offload_kqv: Some(config.offload_kqv),
        op_offload: Some(config.op_offload),
    })
}

fn execution_kv_quality_allows(
    store: &ramforge_runtime::PerformanceProfileStore,
    inputs: &AdaptiveInputs,
    config: &ramforge_runtime::execution_intel::ExecutableConfiguration,
) -> Result<(), String> {
    let format_k = ramforge_runtime::KvCacheType::parse(&config.kv_type_k)
        .map_err(|error| error.to_string())?;
    let format_v = ramforge_runtime::KvCacheType::parse(&config.kv_type_v)
        .map_err(|error| error.to_string())?;
    if !format_k.is_reduced_precision() && !format_v.is_reduced_precision() {
        return Ok(());
    }
    let query = ramforge_runtime::kv_intel::KvQualityQuery {
        model_fingerprint: inputs.model.fingerprint.as_deref().unwrap_or(""),
        hardware_fingerprint: &inputs.hardware.fingerprint,
        backend: &config.backend,
        device_id: &config.device_id,
        candidate_format_k: format_k.label(),
        candidate_format_v: format_v.label(),
        context_tokens: config.context_tokens,
        sequences: config.sequence_max,
        sequence_mode: if config.kv_unified {
            ramforge_runtime::kv_intel::KvSequenceMode::Unified
        } else {
            ramforge_runtime::kv_intel::KvSequenceMode::PerSequence
        },
        batch_tokens: config.batch_tokens,
        ubatch_tokens: config.ubatch_tokens,
        flash_attn: &config.flash_attn,
        max_tokens: config.max_tokens,
    };
    store.kv.format_allowed(&query)
}

fn kv_parse_formats(value: &str) -> anyhow::Result<Vec<ramforge_runtime::KvCacheType>> {
    let mut formats = Vec::new();
    for part in value.split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        let format = ramforge_runtime::KvCacheType::parse(part)
            .map_err(|error| anyhow::anyhow!(error))?;
        if !formats.contains(&format) {
            formats.push(format);
        }
    }
    if formats.is_empty() {
        return Err(anyhow::anyhow!("no KV format was provided"));
    }
    Ok(formats)
}

fn kv_parse_pairs(
    value: &str,
) -> anyhow::Result<
    Vec<(
        ramforge_runtime::KvCacheType,
        ramforge_runtime::KvCacheType,
    )>,
> {
    let mut pairs = Vec::new();
    for part in value.split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        let (k, v) = match part.split_once('/') {
            Some((k, v)) => (k.trim(), v.trim()),
            None => (part, part),
        };
        let k = ramforge_runtime::KvCacheType::parse(k)
            .map_err(|error| anyhow::anyhow!(error))?;
        let v = ramforge_runtime::KvCacheType::parse(v)
            .map_err(|error| anyhow::anyhow!(error))?;
        if !pairs.contains(&(k, v)) {
            pairs.push((k, v));
        }
    }
    if pairs.is_empty() {
        return Err(anyhow::anyhow!("no KV format pair was provided"));
    }
    Ok(pairs)
}

fn kv_parse_sequences(value: &str) -> anyhow::Result<Vec<u64>> {
    let mut options = Vec::new();
    for part in value.split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        let value = part
            .parse::<u64>()
            .map_err(|error| anyhow::anyhow!("invalid sequence count {part:?}: {error}"))?;
        if value == 0 || value > 256 {
            return Err(anyhow::anyhow!(
                "each sequence count must be between 1 and 256"
            ));
        }
        if !options.contains(&value) {
            options.push(value);
        }
    }
    if options.is_empty() {
        return Err(anyhow::anyhow!("no sequence count was provided"));
    }
    Ok(options)
}

fn kv_metadata_u64(gguf: &GgufModel, suffix: &str) -> Option<u64> {
    let architecture = gguf.info().architecture?;
    [format!("{architecture}.{suffix}"), format!("llama.{suffix}")]
        .into_iter()
        .find_map(|key| {
            gguf.get_metadata(&key)
                .and_then(|value| value.as_u64())
        })
}

fn kv_architecture_for(
    gguf: &GgufModel,
    model: &ramforge_runtime::ModelProfile,
) -> anyhow::Result<ramforge_runtime::kv_intel::KvArchitecture> {
    let key_length = kv_metadata_u64(gguf, "attention.key_length");
    let value_length = kv_metadata_u64(gguf, "attention.value_length");
    let sliding_window = kv_metadata_u64(gguf, "attention.sliding_window");
    ramforge_runtime::kv_intel::KvArchitecture::from_model(
        model,
        key_length,
        value_length,
        sliding_window,
    )
    .map_err(|error| anyhow::anyhow!(error))
}

fn kv_native_placements(
    report: &ramforge_runtime::BenchmarkReport,
) -> (
    Option<u64>,
    Vec<ramforge_runtime::kv_intel::KvBufferPlacement>,
) {
    let Some(observation) = report.memory_observation.as_ref() else {
        return (None, Vec::new());
    };
    let mut total = 0u64;
    let mut buffers = Vec::new();
    for buffer in &observation.context_breakdown {
        if buffer.context_bytes == 0 {
            continue;
        }
        total = total.saturating_add(buffer.context_bytes);
        buffers.push(ramforge_runtime::kv_intel::KvBufferPlacement {
            device_name: buffer.device_name.clone(),
            buffer_type: buffer.buffer_type.clone(),
            context_bytes: buffer.context_bytes,
        });
    }
    if buffers.is_empty() {
        (None, buffers)
    } else {
        (Some(total), buffers)
    }
}

fn kv_is_host_device(device_name: &str) -> bool {
    let lower = device_name.to_ascii_lowercase();
    lower.is_empty() || lower.contains("cpu") || lower.contains("host")
}

fn kv_placement_totals(
    total: Option<u64>,
    buffers: &[ramforge_runtime::kv_intel::KvBufferPlacement],
) -> (Option<u64>, Option<u64>) {
    let Some(total) = total else {
        return (None, None);
    };
    let host = buffers
        .iter()
        .filter(|buffer| kv_is_host_device(&buffer.device_name))
        .map(|buffer| buffer.context_bytes)
        .sum::<u64>();
    (Some(host), Some(total.saturating_sub(host)))
}

fn kv_sequence_mode(
    config: &ramforge_runtime::ContextConfig,
) -> ramforge_runtime::kv_intel::KvSequenceMode {
    if config.kv_unified == Some(true) {
        ramforge_runtime::kv_intel::KvSequenceMode::Unified
    } else {
        ramforge_runtime::kv_intel::KvSequenceMode::PerSequence
    }
}

fn kv_prompt_digest(prompt: &str) -> String {
    let mut hash = 0xcbf29ce484222325u64;
    for byte in prompt.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    format!("fnv1a64:{hash:016x}:len={}", prompt.len())
}

#[allow(clippy::too_many_arguments)]
fn kv_run_measurement(
    inputs: &AdaptiveInputs,
    base: &ramforge_runtime::ContextConfig,
    threads: u32,
    format_k: ramforge_runtime::KvCacheType,
    format_v: ramforge_runtime::KvCacheType,
    context: u32,
    sequences: u32,
    device: &str,
    gpu_layers: u32,
    prefix_reuse: bool,
    prompt: &str,
    max_tokens: u32,
    runs: u32,
    warmup: u32,
) -> anyhow::Result<ramforge_runtime::BenchmarkReport> {
    let mut context_config = base.clone();
    context_config.kv_type_k = Some(format_k);
    context_config.kv_type_v = Some(format_v);
    context_config.sequence_max = Some(sequences);
    if context_config.kv_unified.is_none() {
        context_config.kv_unified = Some(false);
    }
    context_config.validate().map_err(|error| anyhow::anyhow!(error))?;
    let batch = context_config.batch_tokens.unwrap_or(64).max(1);
    let requirements = memory_requirements(inputs, context, batch, &context_config)?;
    let target_device = if gpu_layers == 0 {
        "cpu".to_string()
    } else {
        device.to_string()
    };
    let plan = RuntimePlan::resolve_with_context(
        &inputs.machine,
        &requirements,
        inputs.model.path.as_deref().unwrap_or_default(),
        RuntimeProfileKind::MaximumPerformance,
        &ramforge_runtime::CustomRuntimeRequest {
            context_tokens: Some(context),
            batch_tokens: Some(batch),
            threads: Some(threads),
            load_mode: Some("mmap".to_string()),
            no_repack: Some(false),
            device: Some(target_device),
            gpu_layers: Some(gpu_layers),
        },
        &context_config,
    )
    .map_err(|error| anyhow::anyhow!(error))?;
    run_benchmark(
        plan,
        BenchmarkConfig {
            runs,
            warmup_runs: warmup,
            prompt: prompt.to_string(),
            max_tokens,
            prefix_reuse,
            ..BenchmarkConfig::default()
        },
    )
    .map_err(|error| anyhow::anyhow!(error))
}

fn kv_base_context(
    flash_attn: &str,
    batch: u32,
    ubatch: u32,
    kv_unified: bool,
    no_kv_offload: bool,
) -> anyhow::Result<ramforge_runtime::ContextConfig> {
    let config = ramforge_runtime::ContextConfig {
        flash_attn: Some(
            ramforge_runtime::FlashAttentionMode::parse(flash_attn)
                .map_err(|error| anyhow::anyhow!(error))?,
        ),
        batch_tokens: Some(batch),
        ubatch_tokens: Some(ubatch),
        kv_unified: kv_unified.then_some(true),
        offload_kqv: Some(!no_kv_offload),
        ..ramforge_runtime::ContextConfig::default()
    };
    config.validate().map_err(|error| anyhow::anyhow!(error))?;
    Ok(config)
}

#[allow(clippy::too_many_arguments)]
fn kv_record_allocation(
    store: &mut ramforge_runtime::PerformanceProfileStore,
    inputs: &AdaptiveInputs,
    architecture: &ramforge_runtime::kv_intel::KvArchitecture,
    format_k: ramforge_runtime::KvCacheType,
    format_v: ramforge_runtime::KvCacheType,
    sequence_mode: ramforge_runtime::kv_intel::KvSequenceMode,
    context: u32,
    sequences: u32,
    batch: u32,
    ubatch: u32,
    offload_kqv: bool,
    flash_attn: &str,
    report: &ramforge_runtime::BenchmarkReport,
) -> anyhow::Result<ramforge_runtime::kv_intel::KvAllocationObservation> {
    let estimated = architecture
        .estimate_with_mode(
            format_k,
            format_v,
            u64::from(context),
            u64::from(sequences),
            sequence_mode,
        )
        .map_err(|error| anyhow::anyhow!(error))?;
    let (native, buffers) = kv_native_placements(report);
    let (host, device) = kv_placement_totals(native, &buffers);
    let relative_error_bps = native.and_then(|native| {
        if native == 0 {
            None
        } else {
            let delta = estimated.total_bytes as i128 - native as i128;
            Some((delta * 10_000 / native as i128) as i64)
        }
    });
    let backend = report.plan.effective.backend.clone();
    let device_id = report.plan.effective.device_id.clone();
    let observation = ramforge_runtime::kv_intel::KvAllocationObservation {
        schema_version: ramforge_runtime::kv_intel::KV_REGISTRY_SCHEMA_VERSION,
        model_fingerprint: inputs.model.fingerprint.clone(),
        hardware_fingerprint: inputs.hardware.fingerprint.clone(),
        backend,
        device_id: Some(device_id),
        format_k: format_k.label().to_string(),
        format_v: format_v.label().to_string(),
        context_tokens: context,
        sequences,
        sequence_mode,
        batch_tokens: Some(batch),
        ubatch_tokens: Some(ubatch),
        offload_kqv: Some(offload_kqv),
        flash_attn: Some(flash_attn.to_string()),
        estimated_bytes: Some(estimated.total_bytes),
        native_context_bytes: native,
        host_context_bytes: host,
        device_context_bytes: device,
        buffers,
        relative_error_bps,
        source: if native.is_some() {
            "native-context-buffer-observation".to_string()
        } else {
            "analytical-estimate-only".to_string()
        },
        captured_at_unix_ms: ramforge_runtime::profiling::now_unix_ms(),
        limitations: vec![
            "native context bytes are backend buffer allocations, not a peak".to_string(),
            "estimate is analytical and does not include compute/graph buffers".to_string(),
            "host/device split is classified from backend buffer device names".to_string(),
        ],
    };
    store
        .kv
        .record_allocation(observation.clone())
        .map_err(|error| anyhow::anyhow!(error))?;
    Ok(observation)
}

fn kv_resolve_pair(
    default_format: &str,
    format_k: Option<&str>,
    format_v: Option<&str>,
) -> anyhow::Result<(
    ramforge_runtime::KvCacheType,
    ramforge_runtime::KvCacheType,
)> {
    let default = ramforge_runtime::KvCacheType::parse(default_format)
        .map_err(|error| anyhow::anyhow!(error))?;
    let k = match format_k {
        Some(value) => ramforge_runtime::KvCacheType::parse(value)
            .map_err(|error| anyhow::anyhow!(error))?,
        None => default,
    };
    let v = match format_v {
        Some(value) => ramforge_runtime::KvCacheType::parse(value)
            .map_err(|error| anyhow::anyhow!(error))?,
        None => default,
    };
    Ok((k, v))
}

fn kv_prompt_summary(prompts: &[String]) -> String {
    if prompts.len() == 1 {
        prompts[0].clone()
    } else {
        format!("{} prompts; first: {}", prompts.len(), prompts[0])
    }
}

#[allow(clippy::too_many_arguments)]
fn kv_budget_memory(
    inputs: &AdaptiveInputs,
    context: u32,
    batch: u32,
    sequences: u64,
    sequence_mode: ramforge_runtime::kv_intel::KvSequenceMode,
    format_k: ramforge_runtime::KvCacheType,
    format_v: ramforge_runtime::KvCacheType,
    gpu_layers: u32,
) -> anyhow::Result<(u64, u64, u64)> {
    let context_config = ramforge_runtime::ContextConfig {
        kv_type_k: Some(format_k),
        kv_type_v: Some(format_v),
        batch_tokens: Some(batch),
        ubatch_tokens: Some(batch),
        sequence_max: Some(u32::try_from(sequences).unwrap_or(u32::MAX)),
        kv_unified: Some(matches!(sequence_mode, ramforge_runtime::kv_intel::KvSequenceMode::Unified)),
        ..ramforge_runtime::ContextConfig::default()
    };
    let mut requirements = memory_requirements(inputs, context, batch, &context_config)?;
    let architecture = kv_architecture_for(&inputs.gguf, &inputs.model)?;
    let kv = architecture
        .estimate_with_mode(
            format_k,
            format_v,
            u64::from(context),
            sequences,
            sequence_mode,
        )
        .map_err(|error| anyhow::anyhow!(error))?;
    requirements.kv_cache_bytes =
        ramforge_runtime::model_requirements::RequirementBytes::estimated(
            kv.total_bytes,
            "R6.1 padding-, sequence- and placement-aware KV estimate",
        );
    let estimate = ramforge_runtime::memory_intel::estimate_memory_named(
        &inputs.model,
        &requirements,
        gpu_layers,
        gpu_layers > 0,
        u32::try_from(sequences).unwrap_or(u32::MAX),
        format_k.label(),
        format_v.label(),
    );
    Ok((
        kv.total_bytes,
        estimate.host_required_bytes,
        estimate.vram_required_bytes,
    ))
}

fn run_kv(command: KvCommands) -> anyhow::Result<()> {
    match command {
        KvCommands::Inspect {
            model,
            context,
            sequences,
            kv_unified,
            performance_profile,
            json,
        } => {
            let model_set = discover_model_set(&model).map_err(|error| anyhow::anyhow!(error))?;
            let gguf = model_set.merged_model();
            let profile = ramforge_runtime::model_profile(&gguf);
            let architecture = match kv_architecture_for(&gguf, &profile) {
                Ok(architecture) => architecture,
                Err(error) => {
                    if json {
                        println!(
                            "{}",
                            serde_json::to_string_pretty(&serde_json::json!({
                                "supported": false,
                                "reason": error.to_string(),
                                "model_fingerprint": profile.fingerprint,
                                "architecture": profile.architecture,
                                "requires_native_load_probe": true,
                            }))?
                        );
                    } else {
                        println!(
                            "KV architecture unavailable for {}: {error}",
                            profile.architecture.as_deref().unwrap_or("unknown")
                        );
                        println!("  The model metadata is insufficient for a derived KV model.");
                        println!("  This is not evidence that the model cannot execute natively.");
                    }
                    return Ok(());
                }
            };
            if let Some(path) = performance_profile.as_ref() {
                let mut store = ramforge_runtime::PerformanceProfileStore::load(path)
                    .map_err(|error| anyhow::anyhow!(error))?;
                store.register_model(&profile);
                store.kv.record_architecture(architecture.clone());
                store.save(path).map_err(|error| anyhow::anyhow!(error))?;
            }
            let mode = if kv_unified {
                ramforge_runtime::kv_intel::KvSequenceMode::Unified
            } else {
                ramforge_runtime::kv_intel::KvSequenceMode::PerSequence
            };
            let estimates = [
                ramforge_runtime::KvCacheType::F32,
                ramforge_runtime::KvCacheType::F16,
                ramforge_runtime::KvCacheType::BF16,
                ramforge_runtime::KvCacheType::Q8_0,
                ramforge_runtime::KvCacheType::Q5_1,
                ramforge_runtime::KvCacheType::Q5_0,
                ramforge_runtime::KvCacheType::Q4_1,
                ramforge_runtime::KvCacheType::Q4_0,
            ]
            .into_iter()
            .filter_map(|format| {
                architecture
                    .estimate_with_mode(format, format, context, sequences, mode)
                    .ok()
            })
            .collect::<Vec<_>>();
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "supported": true,
                        "architecture": architecture,
                        "sequence_mode": mode,
                        "estimates": estimates,
                        "format_matrix": ramforge_runtime::kv_intel::format_matrix(),
                    }))?
                );
            } else {
                println!(
                    "KV architecture: {} ({:?}), layers={} kv_heads={} head_dim_k={} head_dim_v={} context_max={:?} sliding_window={:?} mode={:?}",
                    architecture.architecture.as_deref().unwrap_or("unknown"),
                    architecture.attention_kind,
                    architecture.layers,
                    architecture.kv_heads,
                    architecture.head_dim_k,
                    architecture.head_dim_v,
                    architecture.context_max,
                    architecture.sliding_window,
                    mode
                );
                for estimate in estimates {
                    println!(
                        "  {:5}/{}\tctx={}\tseq={}\tallocated={}\tK={} V={} total={} B/token={} confidence={}bps",
                        estimate.format_k,
                        estimate.format_v,
                        estimate.context_tokens,
                        estimate.sequences,
                        estimate.allocated_context_tokens,
                        format_bytes(estimate.k_bytes),
                        format_bytes(estimate.v_bytes),
                        format_bytes(estimate.total_bytes),
                        estimate.bytes_per_token,
                        estimate.confidence_bps
                    );
                }
                for note in &architecture.assumptions {
                    println!("  assumption: {note}");
                }
                for note in &architecture.unknowns {
                    println!("  unknown: {note}");
                }
            }
            Ok(())
        }
        KvCommands::Estimate {
            model,
            context,
            sequences,
            formats,
            kv_unified,
            json,
        } => {
            let model_set = discover_model_set(&model).map_err(|error| anyhow::anyhow!(error))?;
            let gguf = model_set.merged_model();
            let profile = ramforge_runtime::model_profile(&gguf);
            let architecture = kv_architecture_for(&gguf, &profile)?;
            let formats = kv_parse_formats(&formats)?;
            let mode = if kv_unified {
                ramforge_runtime::kv_intel::KvSequenceMode::Unified
            } else {
                ramforge_runtime::kv_intel::KvSequenceMode::PerSequence
            };
            let mut estimates = Vec::new();
            for format in formats {
                estimates.push(
                    architecture
                        .estimate_with_mode(format, format, context, sequences, mode)
                        .map_err(|error| anyhow::anyhow!(error))?,
                );
            }
            if json {
                println!("{}", serde_json::to_string_pretty(&estimates)?);
            } else {
                for estimate in estimates {
                    println!(
                        "{:5} ctx={} seq={} mode={:?} allocated={} K={} V={} total={} bytes_per_token={} confidence={}bps",
                        estimate.format_k,
                        estimate.context_tokens,
                        estimate.sequences,
                        estimate.sequence_mode,
                        estimate.allocated_context_tokens,
                        format_bytes(estimate.k_bytes),
                        format_bytes(estimate.v_bytes),
                        format_bytes(estimate.total_bytes),
                        estimate.bytes_per_token,
                        estimate.confidence_bps
                    );
                }
            }
            Ok(())
        }
        KvCommands::Allocation {
            model,
            context,
            sequences,
            kv_type_k,
            kv_type_v,
            flash_attn,
            batch,
            ubatch,
            kv_unified,
            no_kv_offload,
            device,
            gpu_layers,
            performance_profile,
            json,
        } => {
            let format_k = ramforge_runtime::KvCacheType::parse(&kv_type_k)
                .map_err(|error| anyhow::anyhow!(error))?;
            let format_v = ramforge_runtime::KvCacheType::parse(&kv_type_v)
                .map_err(|error| anyhow::anyhow!(error))?;
            let threads = resolve_thread_count(0)?;
            let base = kv_base_context(&flash_attn, batch, ubatch, kv_unified, no_kv_offload)?;
            let inputs = collect_adaptive_inputs(&model, None, context, batch, threads, &base, None)?;
            let architecture = kv_architecture_for(&inputs.gguf, &inputs.model)?;
            let report = kv_run_measurement(
                &inputs,
                &base,
                threads,
                format_k,
                format_v,
                context,
                sequences,
                &device,
                gpu_layers,
                false,
                "The capital of France is",
                1,
                1,
                0,
            )?;
            let mut store = match performance_profile.as_ref() {
                Some(path) => ramforge_runtime::PerformanceProfileStore::load(path)
                    .map_err(|error| anyhow::anyhow!(error))?,
                None => ramforge_runtime::PerformanceProfileStore::default(),
            };
            store.register_model(&inputs.model);
            store.register_hardware(&inputs.hardware);
            store.kv.record_architecture(architecture.clone());
            let observation = kv_record_allocation(
                &mut store,
                &inputs,
                &architecture,
                format_k,
                format_v,
                kv_sequence_mode(&base),
                context,
                sequences,
                batch,
                ubatch,
                !no_kv_offload,
                &flash_attn,
                &report,
            )?;
            if let Some(path) = performance_profile.as_ref() {
                store.save(path).map_err(|error| anyhow::anyhow!(error))?;
            }
            if json {
                println!("{}", serde_json::to_string_pretty(&observation)?);
            } else {
                println!(
                    "KV allocation: {}/{} ctx={} seq={} mode={:?} batch={}/{} estimated={} native={} host={} device={} error={:?}bps",
                    observation.format_k,
                    observation.format_v,
                    observation.context_tokens,
                    observation.sequences,
                    observation.sequence_mode,
                    observation.batch_tokens.unwrap_or(0),
                    observation.ubatch_tokens.unwrap_or(0),
                    observation
                        .estimated_bytes
                        .map(format_bytes)
                        .unwrap_or_else(|| "unknown".to_string()),
                    observation
                        .native_context_bytes
                        .map(format_bytes)
                        .unwrap_or_else(|| "unobserved".to_string()),
                    observation
                        .host_context_bytes
                        .map(format_bytes)
                        .unwrap_or_else(|| "unobserved".to_string()),
                    observation
                        .device_context_bytes
                        .map(format_bytes)
                        .unwrap_or_else(|| "unobserved".to_string()),
                    observation.relative_error_bps
                );
                for buffer in &observation.buffers {
                    println!(
                        "  buffer {} {}: {}",
                        buffer.device_name,
                        buffer.buffer_type,
                        format_bytes(buffer.context_bytes)
                    );
                }
            }
            Ok(())
        }
        KvCommands::Quality {
            model,
            context,
            sequences,
            device,
            gpu_layers,
            reference_format,
            reference_format_k,
            reference_format_v,
            candidate_format,
            candidate_format_k,
            candidate_format_v,
            flash_attn,
            batch,
            ubatch,
            kv_unified,
            allow_similar,
            prompt,
            expect,
            max_tokens,
            runs,
            warmup,
            performance_profile,
            json,
        } => {
            if runs == 0 {
                return Err(anyhow::anyhow!("--runs must be greater than zero"));
            }
            if prompt.is_empty() {
                return Err(anyhow::anyhow!("at least one --prompt is required"));
            }
            if !expect.is_empty() && expect.len() != prompt.len() {
                return Err(anyhow::anyhow!(
                    "--expect has {} values but there are {} prompts",
                    expect.len(),
                    prompt.len()
                ));
            }
            let (reference_k, reference_v) = kv_resolve_pair(
                &reference_format,
                reference_format_k.as_deref(),
                reference_format_v.as_deref(),
            )?;
            let (candidate_k, candidate_v) = kv_resolve_pair(
                &candidate_format,
                candidate_format_k.as_deref(),
                candidate_format_v.as_deref(),
            )?;
            if reference_k == candidate_k && reference_v == candidate_v {
                return Err(anyhow::anyhow!(
                    "reference and candidate KV formats must differ"
                ));
            }
            let threads = resolve_thread_count(0)?;
            let base = kv_base_context(&flash_attn, batch, ubatch, kv_unified, false)?;
            let inputs = collect_adaptive_inputs(&model, None, context, batch, threads, &base, None)?;
            let architecture = kv_architecture_for(&inputs.gguf, &inputs.model)?;
            let mut baseline_groups = Vec::new();
            let mut candidate_groups = Vec::new();
            let mut last_candidate_report = None;
            let mut reference_expected_matches = 0u32;
            let mut candidate_expected_matches = 0u32;
            for prompt_text in &prompt {
                let baseline_report = kv_run_measurement(
                    &inputs,
                    &base,
                    threads,
                    reference_k,
                    reference_v,
                    context,
                    sequences,
                    &device,
                    gpu_layers,
                    false,
                    prompt_text,
                    max_tokens,
                    runs,
                    warmup,
                )?;
                let candidate_report = kv_run_measurement(
                    &inputs,
                    &base,
                    threads,
                    candidate_k,
                    candidate_v,
                    context,
                    sequences,
                    &device,
                    gpu_layers,
                    false,
                    prompt_text,
                    max_tokens,
                    runs,
                    warmup,
                )?;
                baseline_groups.push(
                    baseline_report
                        .runs_detail
                        .iter()
                        .map(ramforge_runtime::intelligence::OutputSample::from_run)
                        .collect::<Vec<_>>(),
                );
                candidate_groups.push(
                    candidate_report
                        .runs_detail
                        .iter()
                        .map(ramforge_runtime::intelligence::OutputSample::from_run)
                        .collect::<Vec<_>>(),
                );
                if let Some(expected) = expect.get(baseline_groups.len() - 1) {
                    if !expected.is_empty() {
                        let reference_text = baseline_report
                            .runs_detail
                            .last()
                            .and_then(|run| run.output_text.as_deref())
                            .unwrap_or("");
                        let candidate_text = candidate_report
                            .runs_detail
                            .last()
                            .and_then(|run| run.output_text.as_deref())
                            .unwrap_or("");
                        if reference_text.contains(expected) {
                            reference_expected_matches += 1;
                        }
                        if candidate_text.contains(expected) {
                            candidate_expected_matches += 1;
                        }
                    }
                }
                last_candidate_report = Some(candidate_report);
            }
            let gate_config = ramforge_runtime::intelligence::QualityGateConfig::default();
            let quality = ramforge_runtime::intelligence::evaluate_quality_groups(
                &baseline_groups,
                &candidate_groups,
                &gate_config,
            );
            let expected_total = expect
                .iter()
                .filter(|value| !value.is_empty())
                .count() as u32;
            let report = last_candidate_report
                .ok_or_else(|| anyhow::anyhow!("no candidate measurement completed"))?;
            let backend = report.plan.effective.backend.clone();
            let device_id = report.plan.effective.device_id.clone();
            let comparison = ramforge_runtime::kv_intel::KvQualityComparison {
                schema_version: ramforge_runtime::kv_intel::KV_REGISTRY_SCHEMA_VERSION,
                evidence_version: ramforge_runtime::kv_intel::KV_QUALITY_EVIDENCE_VERSION,
                model_fingerprint: inputs.model.fingerprint.clone(),
                hardware_fingerprint: inputs.hardware.fingerprint.clone(),
                backend,
                device_id: Some(device_id),
                reference_format: format!(
                    "{}/{}",
                    reference_k.label(),
                    reference_v.label()
                ),
                candidate_format: format!(
                    "{}/{}",
                    candidate_k.label(),
                    candidate_v.label()
                ),
                reference_format_k: Some(reference_k.label().to_string()),
                reference_format_v: Some(reference_v.label().to_string()),
                candidate_format_k: Some(candidate_k.label().to_string()),
                candidate_format_v: Some(candidate_v.label().to_string()),
                context_tokens: context,
                sequences,
                sequence_mode: kv_sequence_mode(&base),
                batch_tokens: Some(batch),
                ubatch_tokens: Some(ubatch),
                flash_attn: Some(flash_attn.clone()),
                max_tokens: Some(max_tokens),
                allow_similar,
                prompt: kv_prompt_summary(&prompt),
                prompt_texts: prompt.clone(),
                expected_values: if expect.is_empty() {
                    vec![None; prompt.len()]
                } else {
                    expect.iter().map(|value| Some(value.clone())).collect()
                },
                reference_expected_matches,
                candidate_expected_matches,
                status: quality.status,
                exact_matches: quality.exact_matches,
                prompts: quality.prompts,
                token_agreement_bps: quality.mean_token_agreement_bps,
                token_edit_similarity_bps: quality.mean_token_edit_similarity_bps,
                text_similarity_bps: quality.mean_text_similarity_bps,
                comparisons: quality.comparisons.clone(),
                gate_config: Some(quality.config.clone()),
                captured_at_unix_ms: ramforge_runtime::profiling::now_unix_ms(),
                limitations: vec![
                    "greedy short-output comparison; not a semantic quality benchmark"
                        .to_string(),
                    "token similarity is lexical and does not establish correctness".to_string(),
                    "evidence is scoped to model, hardware, backend/device, context, sequences, batch, flash attention and generation budget"
                        .to_string(),
                ],
            };
            let mut store = match performance_profile.as_ref() {
                Some(path) => ramforge_runtime::PerformanceProfileStore::load(path)
                    .map_err(|error| anyhow::anyhow!(error))?,
                None => ramforge_runtime::PerformanceProfileStore::default(),
            };
            store.register_model(&inputs.model);
            store.register_hardware(&inputs.hardware);
            store.kv.record_architecture(architecture);
            store
                .kv
                .record_quality(comparison.clone())
                .map_err(|error| anyhow::anyhow!(error))?;
            if let Some(path) = performance_profile.as_ref() {
                store.save(path).map_err(|error| anyhow::anyhow!(error))?;
            }
            let acceptable = match comparison.status {
                ramforge_runtime::intelligence::quality::QualityStatus::ExactValidated => true,
                ramforge_runtime::intelligence::quality::QualityStatus::QualityValidated => {
                    allow_similar
                }
                _ => false,
            };
            if json {
                println!("{}", serde_json::to_string_pretty(&comparison)?);
            } else {
                println!(
                    "KV quality: {} -> {} status={} samples={} exact={} agreement={}bps edit={}bps expected={}/{} -> {}/{} first_divergence={:?}",
                    comparison.reference_format,
                    comparison.candidate_format,
                    comparison.status.label(),
                    comparison.prompts,
                    comparison.exact_matches,
                    comparison.token_agreement_bps,
                    comparison.token_edit_similarity_bps,
                    comparison.reference_expected_matches,
                    expected_total,
                    comparison.candidate_expected_matches,
                    expected_total,
                    comparison.first_divergence_tokens()
                );
                for reason in &quality.reasons {
                    println!("  reason: {reason}");
                }
                for limitation in &comparison.limitations {
                    println!("  limitation: {limitation}");
                }
            }
            if !acceptable {
                return Err(anyhow::anyhow!(
                    "KV quality gate did not accept {} -> {} (status={}); evidence was recorded",
                    comparison.reference_format,
                    comparison.candidate_format,
                    comparison.status.label()
                ));
            }
            Ok(())
        }
        KvCommands::Budget {
            model,
            ram,
            vram,
            reserve,
            formats,
            sequences,
            max_context,
            min_context,
            objective,
            kv_only,
            kv_unified,
            device,
            gpu_layers,
            performance_profile,
            json,
        } => {
            let reserve_bytes = parse_memory_size(&reserve)
                .map_err(|error| anyhow::anyhow!("invalid --reserve: {error}"))?;
            let ram_bytes = ram
                .as_deref()
                .map(parse_memory_size)
                .transpose()
                .map_err(|error| anyhow::anyhow!("invalid --ram: {error}"))?;
            let vram_bytes = vram
                .as_deref()
                .map(parse_memory_size)
                .transpose()
                .map_err(|error| anyhow::anyhow!("invalid --vram: {error}"))?;
            let formats = kv_parse_formats(&formats)?;
            let sequence_options = kv_parse_sequences(&sequences)?;
            if min_context == 0 {
                return Err(anyhow::anyhow!("--min-context must be greater than zero"));
            }
            let objective = objective.trim().to_ascii_lowercase();
            if !matches!(
                objective.as_str(),
                "max-context" | "max-sequences" | "min-memory" | "balanced"
            ) {
                return Err(anyhow::anyhow!(
                    "unknown --objective {objective:?}; expected max-context, max-sequences, min-memory, or balanced"
                ));
            }
            let threads = resolve_thread_count(0)?;
            let base = kv_base_context("auto", 64, 64, kv_unified, false)?;
            let inputs = collect_adaptive_inputs(&model, ram_bytes, 256, 64, threads, &base, None)?;
            let architecture = kv_architecture_for(&inputs.gguf, &inputs.model)?;
            let mode = kv_sequence_mode(&base);
            let (budget_tier, available) = if gpu_layers > 0 {
                (
                    "vram",
                    vram_bytes.or_else(|| {
                        inputs
                            .hardware
                            .best_executable_gpu()
                            .and_then(|gpu| gpu.free_bytes)
                    }),
                )
            } else {
                (
                    "host-ram",
                    ram_bytes.or_else(|| {
                        inputs
                            .machine
                            .memory
                            .os_available_bytes
                            .as_ref()
                            .copied()
                    }),
                )
            };
            let available = available.ok_or_else(|| {
                anyhow::anyhow!(
                    "available {budget_tier} is unobservable; provide --{} to compute a context budget",
                    if gpu_layers > 0 { "vram" } else { "ram" }
                )
            })?;
            let usable = available.saturating_sub(reserve_bytes);
            let store = match performance_profile.as_ref() {
                Some(path) => ramforge_runtime::PerformanceProfileStore::load(path)
                    .map_err(|error| anyhow::anyhow!(error))?,
                None => ramforge_runtime::PerformanceProfileStore::default(),
            };
            let mut options = Vec::new();
            for format in formats {
                for &sequence_count in &sequence_options {
                    let model_cap = architecture.context_max.unwrap_or(1_048_576);
                    let cap = max_context
                        .unwrap_or(u64::MAX)
                        .min(model_cap)
                        .min(u64::from(u32::MAX))
                        .max(1) as u32;
                    let required = |kv: u64, host: u64, vram: u64| -> u64 {
                        if kv_only {
                            kv
                        } else if gpu_layers > 0 {
                            vram
                        } else {
                            host
                        }
                    };
                    let eval = |context: u32| -> anyhow::Result<Option<(u32, u64, u64, u64)>> {
                        let (kv, host, vram) = kv_budget_memory(
                            &inputs,
                            context,
                            64,
                            sequence_count,
                            mode,
                            format,
                            format,
                            gpu_layers,
                        )?;
                        Ok((required(kv, host, vram) <= usable).then_some((context, kv, host, vram)))
                    };
                    let mut best = None;
                    if let Some(first) = eval(1)? {
                        best = Some(first);
                        if let Some(top) = eval(cap)? {
                            best = Some(top);
                        } else {
                            let mut low = 1u32;
                            let mut high = cap;
                            while low + 1 < high {
                                let mid = low + (high - low) / 2;
                                match eval(mid)? {
                                    Some(value) => {
                                        low = mid;
                                        best = Some(value);
                                    }
                                    None => high = mid,
                                }
                            }
                        }
                    }
                    let (context, estimated_bytes, host_bytes, vram_bytes) =
                        match best {
                            Some((context, kv, host, vram)) => {
                                (context, Some(kv), Some(host), Some(vram))
                            }
                            None => (0, None, None, None),
                        };
                    let (allocated, allocated_per_sequence) = if context == 0 {
                        (None, None)
                    } else {
                        let estimate = architecture
                            .estimate_with_mode(
                                format,
                                format,
                                u64::from(context),
                                sequence_count,
                                mode,
                            )
                            .map_err(|error| anyhow::anyhow!(error))?;
                        (
                            Some(estimate.allocated_context_tokens),
                            Some(estimate.allocated_context_tokens_per_sequence),
                        )
                    };
                    let evidence = store.kv.latest_quality_for(
                        inputs.model.fingerprint.as_deref().unwrap_or(""),
                        &inputs.hardware.fingerprint,
                        format.label(),
                        format.label(),
                        context as u32,
                    );
                    let (quality, quality_complete, admissible) = if context == 0 {
                        ("no-fit".to_string(), false, false)
                    } else if !format.is_reduced_precision() {
                        ("reference".to_string(), true, true)
                    } else if let Some(evidence) = evidence {
                        let status_ok = evidence.status
                            == ramforge_runtime::intelligence::quality::QualityStatus::ExactValidated
                            || (evidence.status
                                == ramforge_runtime::intelligence::quality::QualityStatus::QualityValidated
                                && evidence.allow_similar);
                        let admissible = status_ok && evidence.scope_complete();
                        (
                            evidence.status.label().to_string(),
                            evidence.scope_complete(),
                            admissible,
                        )
                    } else {
                        ("no-evidence".to_string(), false, false)
                    };
                    options.push(serde_json::json!({
                        "format": format.label(),
                        "quantized": format.is_quantized(),
                        "reduced_precision": format.is_reduced_precision(),
                        "sequences": sequence_count,
                        "usable_bytes": usable,
                        "context_cap": cap,
                        "fitted_context": context,
                        "estimated_kv_bytes": estimated_bytes,
                        "estimated_host_required_bytes": host_bytes,
                        "estimated_vram_required_bytes": vram_bytes,
                        "required_tier_bytes": if kv_only {
                            estimated_bytes
                        } else if gpu_layers > 0 {
                            vram_bytes
                        } else {
                            host_bytes
                        },
                        "kv_only": kv_only,
                        "allocated_context_tokens": allocated,
                        "allocated_context_tokens_per_sequence": allocated_per_sequence,
                        "quality_status_at_fitted_context": quality,
                        "quality_scope_complete": quality_complete,
                        "quality_admissible": admissible,
                    }));
                }
            }
            let mut ranked = options
                .iter()
                .filter(|option| {
                    option["fitted_context"].as_u64().unwrap_or(0) >= min_context
                        && option["quality_admissible"].as_bool().unwrap_or(false)
                })
                .cloned()
                .collect::<Vec<_>>();
            ranked.sort_by(|left, right| {
                let context = |value: &serde_json::Value| {
                    value["fitted_context"].as_u64().unwrap_or(0) as f64
                };
                let sequences = |value: &serde_json::Value| {
                    value["sequences"].as_u64().unwrap_or(0) as f64
                };
                let memory = |value: &serde_json::Value| {
                    value["required_tier_bytes"]
                        .as_u64()
                        .unwrap_or(u64::MAX) as f64
                };
                let score = |value: &serde_json::Value| match objective.as_str() {
                    "max-context" => context(value),
                    "max-sequences" => sequences(value) * 1_000_000.0 + context(value),
                    "min-memory" => -memory(value),
                    _ => context(value) * sequences(value) / memory(value).max(1.0),
                };
                score(right)
                    .partial_cmp(&score(left))
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let recommended = ranked.first().cloned();
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "model_fingerprint": inputs.model.fingerprint,
                        "hardware_fingerprint": inputs.hardware.fingerprint,
                        "budget_tier": budget_tier,
                        "device": device,
                        "gpu_layers": gpu_layers,
                        "sequence_mode": mode,
                        "available_bytes": available,
                        "reserve_bytes": reserve_bytes,
                        "usable_bytes": usable,
                        "architecture": architecture,
                        "objective": objective,
                        "min_context": min_context,
                        "recommended": recommended,
                        "options": options,
                    }))?
                );
            } else {
                println!(
                    "Context budget: tier={} device={} gpu_layers={} mode={:?} kv_only={} available={} reserve={} usable={} objective={}",
                    budget_tier,
                    device,
                    gpu_layers,
                    mode,
                    kv_only,
                    format_bytes(available),
                    format_bytes(reserve_bytes),
                    format_bytes(usable),
                    objective
                );
                for option in &options {
                    println!(
                        "  {:5} seq={} fitted={} allocated={} kv={} host={} vram={} quality={} complete={} admissible={}",
                        option["format"].as_str().unwrap_or("?"),
                        option["sequences"],
                        option["fitted_context"],
                        option["allocated_context_tokens"],
                        option["estimated_kv_bytes"],
                        option["estimated_host_required_bytes"],
                        option["estimated_vram_required_bytes"],
                        option["quality_status_at_fitted_context"]
                            .as_str()
                            .unwrap_or("?"),
                        option["quality_scope_complete"],
                        option["quality_admissible"]
                    );
                }
                match recommended {
                    Some(recommended) => println!(
                        "  recommended: {} seq={} context={} estimated={}",
                        recommended["format"].as_str().unwrap_or("?"),
                        recommended["sequences"],
                        recommended["fitted_context"],
                        recommended["required_tier_bytes"]
                    ),
                    None => println!(
                        "  no admissible configuration meets min-context={min_context}"
                    ),
                }
            }
            Ok(())
        }
        KvCommands::Reuse {
            model,
            context,
            sequences,
            device,
            gpu_layers,
            kv_type_k,
            kv_type_v,
            flash_attn,
            batch,
            ubatch,
            kv_unified,
            prompt,
            max_tokens,
            runs,
            warmup,
            performance_profile,
            json,
        } => {
            if runs == 0 {
                return Err(anyhow::anyhow!("--runs must be greater than zero"));
            }
            if prompt.is_empty() {
                return Err(anyhow::anyhow!("at least one --prompt is required"));
            }
            let format_k = ramforge_runtime::KvCacheType::parse(&kv_type_k)
                .map_err(|error| anyhow::anyhow!(error))?;
            let format_v = ramforge_runtime::KvCacheType::parse(&kv_type_v)
                .map_err(|error| anyhow::anyhow!(error))?;
            let threads = resolve_thread_count(0)?;
            let base = kv_base_context(&flash_attn, batch, ubatch, kv_unified, false)?;
            let inputs = collect_adaptive_inputs(&model, None, context, batch, threads, &base, None)?;
            let architecture = kv_architecture_for(&inputs.gguf, &inputs.model)?;
            let mut store = match performance_profile.as_ref() {
                Some(path) => ramforge_runtime::PerformanceProfileStore::load(path)
                    .map_err(|error| anyhow::anyhow!(error))?,
                None => ramforge_runtime::PerformanceProfileStore::default(),
            };
            store.register_model(&inputs.model);
            store.register_hardware(&inputs.hardware);
            store.kv.record_architecture(architecture);
            let mut summaries = Vec::new();
            for prompt_text in &prompt {
                let without = kv_run_measurement(
                    &inputs,
                    &base,
                    threads,
                    format_k,
                    format_v,
                    context,
                    sequences,
                    &device,
                    gpu_layers,
                    false,
                    prompt_text,
                    max_tokens,
                    runs,
                    warmup,
                )?;
                let with = kv_run_measurement(
                    &inputs,
                    &base,
                    threads,
                    format_k,
                    format_v,
                    context,
                    sequences,
                    &device,
                    gpu_layers,
                    true,
                    prompt_text,
                    max_tokens,
                    runs,
                    warmup,
                )?;
                let reused_tokens = with
                    .runs_detail
                    .iter()
                    .map(|run| u64::from(run.prompt_reused_tokens))
                    .max()
                    .unwrap_or(0);
                let prompt_tokens = with
                    .runs_detail
                    .last()
                    .map(|run| u64::from(run.prompt_tokens))
                    .unwrap_or(0);
                let (native, buffers) = kv_native_placements(&with);
                let (host, device_bytes) = kv_placement_totals(native, &buffers);
                let observation = ramforge_runtime::kv_intel::KvReuseObservation {
                    schema_version: ramforge_runtime::kv_intel::KV_REGISTRY_SCHEMA_VERSION,
                    model_fingerprint: inputs.model.fingerprint.clone(),
                    hardware_fingerprint: inputs.hardware.fingerprint.clone(),
                    backend: with.plan.effective.backend.clone(),
                    device_id: Some(with.plan.effective.device_id.clone()),
                    context_tokens: context,
                    sequences,
                    sequence_mode: kv_sequence_mode(&base),
                    kv_type_k: Some(format_k.label().to_string()),
                    kv_type_v: Some(format_v.label().to_string()),
                    flash_attn: Some(flash_attn.clone()),
                    batch_tokens: Some(batch),
                    ubatch_tokens: Some(ubatch),
                    prompt_tokens,
                    reused_tokens,
                    prompt_text: Some(prompt_text.clone()),
                    prompt_digest: Some(kv_prompt_digest(prompt_text)),
                    ttft_ns: with.median_time_to_first_token_ns,
                    ttft_without_ns: without.median_time_to_first_token_ns,
                    ttft_with_ns: with.median_time_to_first_token_ns,
                    prefill_tokens_per_second_without: without
                        .median_prompt_tokens_per_second,
                    prefill_tokens_per_second_with: with.median_prompt_tokens_per_second,
                    runs: Some(runs),
                    warmup_runs: Some(warmup),
                    memory_bytes: native,
                    source: "benchmark-prefix-reuse".to_string(),
                    captured_at_unix_ms: ramforge_runtime::profiling::now_unix_ms(),
                    limitations: vec![
                        "repeated-prompt measurement; not a general cache-hit rate"
                            .to_string(),
                        "TTFT difference includes run-order and cache-warmth effects".to_string(),
                        "host/device bytes are context buffer observations, not retained totals"
                            .to_string(),
                    ],
                };
                store
                    .kv
                    .record_reuse(observation.clone())
                    .map_err(|error| anyhow::anyhow!(error))?;
                summaries.push(serde_json::json!({
                    "observation": observation,
                    "host_context_bytes": host,
                    "device_context_bytes": device_bytes,
                    "saved_ttft_ns": observation.saved_ttft_ns(),
                    "reused_fraction_bps": observation.reused_fraction_bps(),
                }));
            }
            if let Some(path) = performance_profile.as_ref() {
                store.save(path).map_err(|error| anyhow::anyhow!(error))?;
            }
            if json {
                println!("{}", serde_json::to_string_pretty(&summaries)?);
            } else {
                for summary in &summaries {
                    let observation = &summary["observation"];
                    println!(
                        "Prefix reuse: prompt={:?} tokens={} reused={} ({}bps) ttft_without={:?}ns ttft_with={:?}ns saved={:?}ns prefill={:?}->{:?} host={:?} device={:?}",
                        observation["prompt_text"],
                        observation["prompt_tokens"],
                        observation["reused_tokens"],
                        summary["reused_fraction_bps"],
                        observation["ttft_without_ns"],
                        observation["ttft_with_ns"],
                        summary["saved_ttft_ns"],
                        observation["prefill_tokens_per_second_without"],
                        observation["prefill_tokens_per_second_with"],
                        summary["host_context_bytes"],
                        summary["device_context_bytes"]
                    );
                }
            }
            Ok(())
        }
        KvCommands::Sequences {
            model,
            context,
            sequences,
            device,
            gpu_layers,
            kv_type_k,
            kv_type_v,
            flash_attn,
            batch,
            ubatch,
            kv_unified,
            batched,
            generate,
            prompt,
            json,
        } => {
            if prompt.is_empty() {
                return Err(anyhow::anyhow!("at least one --prompt is required"));
            }
            if sequences == 0 || sequences > 256 {
                return Err(anyhow::anyhow!(
                    "--sequences must be between 1 and 256"
                ));
            }
            if prompt.len() > sequences as usize {
                return Err(anyhow::anyhow!(
                    "{} prompts exceed --sequences {sequences}",
                    prompt.len()
                ));
            }
            let format_k = ramforge_runtime::KvCacheType::parse(&kv_type_k)
                .map_err(|error| anyhow::anyhow!(error))?;
            let format_v = ramforge_runtime::KvCacheType::parse(&kv_type_v)
                .map_err(|error| anyhow::anyhow!(error))?;
            let threads = resolve_thread_count(0)?;
            let mut base =
                kv_base_context(&flash_attn, batch, ubatch, kv_unified, false)?;
            base.sequence_max = Some(sequences);
            base.kv_type_k = Some(format_k);
            base.kv_type_v = Some(format_v);
            base.validate().map_err(|error| anyhow::anyhow!(error))?;
            let inputs =
                collect_adaptive_inputs(&model, None, context, batch, threads, &base, None)?;
            let requirements = memory_requirements(&inputs, context, batch, &base)?;
            let target_device = if gpu_layers == 0 {
                "cpu".to_string()
            } else {
                device.clone()
            };
            let plan = RuntimePlan::resolve_with_context(
                &inputs.machine,
                &requirements,
                inputs.model.path.as_deref().unwrap_or_default(),
                RuntimeProfileKind::MaximumPerformance,
                &ramforge_runtime::CustomRuntimeRequest {
                    context_tokens: Some(context),
                    batch_tokens: Some(batch),
                    threads: Some(threads),
                    load_mode: Some("mmap".to_string()),
                    no_repack: Some(false),
                    device: Some(target_device),
                    gpu_layers: Some(gpu_layers),
                },
                &base,
            )
            .map_err(|error| anyhow::anyhow!(error))?;
            let mut service = ramforge_runtime::InferenceService::new(plan)
                .map_err(|error| anyhow::anyhow!(error))?;
            service.load().map_err(|error| anyhow::anyhow!(error))?;
            service
                .ensure_session()
                .map_err(|error| anyhow::anyhow!(error))?;
            let mut reversed = prompt.clone();
            reversed.reverse();
            let forward_refs = prompt.iter().map(String::as_str).collect::<Vec<_>>();
            let reversed_refs = reversed.iter().map(String::as_str).collect::<Vec<_>>();
            let isolation_confirmed;
            let mismatches;
            let json_report;
            if generate == 0 {
                let forward = service
                    .sequence_probe(&forward_refs, batched)
                    .map_err(|error| anyhow::anyhow!(error))?;
                let backward = service
                    .sequence_probe(&reversed_refs, batched)
                    .map_err(|error| anyhow::anyhow!(error))?;
                let backward_by_digest = backward
                    .outputs
                    .iter()
                    .map(|output| (output.prompt_digest.clone(), output.first_token_id))
                    .collect::<std::collections::BTreeMap<_, _>>();
                mismatches = forward
                    .outputs
                    .iter()
                    .filter(|output| {
                        backward_by_digest
                            .get(&output.prompt_digest)
                            .is_some_and(|token| *token != output.first_token_id)
                    })
                    .map(|output| output.prompt_index)
                    .collect::<Vec<_>>();
                isolation_confirmed = mismatches.is_empty();
                if !json {
                    println!(
                        "Sequence probe: mode={} prompts={} requested_sequences={} effective_n_seq_max={} batch={} total_tokens={} isolation_confirmed={}",
                        if batched { "batched-native" } else { "sequential-one-context" },
                        forward.outputs.len(),
                        forward.requested_sequences,
                        forward.effective_sequence_max,
                        forward.effective_batch_tokens,
                        forward.total_prompt_tokens,
                        isolation_confirmed
                    );
                    for output in &forward.outputs {
                        println!(
                            "  seq={} prompt={} tokens={} first_token={} digest={}",
                            output.sequence,
                            output.prompt_index,
                            output.prompt_tokens,
                            output.first_token_id,
                            output.prompt_digest
                        );
                    }
                    for note in &forward.notes {
                        println!("  note: {note}");
                    }
                }
                json_report = serde_json::json!({
                    "forward": forward,
                    "reverse": backward,
                    "isolation_confirmed": isolation_confirmed,
                    "mismatched_prompts": mismatches,
                    "concurrent": batched,
                });
            } else {
                let forward = service
                    .sequence_generation_probe(&forward_refs, generate, batched)
                    .map_err(|error| anyhow::anyhow!(error))?;
                let backward = service
                    .sequence_generation_probe(&reversed_refs, generate, batched)
                    .map_err(|error| anyhow::anyhow!(error))?;
                let alternate = service
                    .sequence_generation_probe(&forward_refs, generate, !batched)
                    .map_err(|error| anyhow::anyhow!(error))?;
                let tokens_by_digest = |report: &ramforge_runtime::SequenceGenerationReport| {
                    report
                        .outputs
                        .iter()
                        .map(|output| (output.prompt_digest.clone(), output.tokens.clone()))
                        .collect::<std::collections::BTreeMap<_, _>>()
                };
                let backward_map = tokens_by_digest(&backward);
                let alternate_map = tokens_by_digest(&alternate);
                mismatches = forward
                    .outputs
                    .iter()
                    .filter(|output| {
                        backward_map
                            .get(&output.prompt_digest)
                            .is_some_and(|tokens| *tokens != output.tokens)
                            || alternate_map
                                .get(&output.prompt_digest)
                                .is_some_and(|tokens| *tokens != output.tokens)
                    })
                    .map(|output| output.prompt_index)
                    .collect::<Vec<_>>();
                isolation_confirmed = mismatches.is_empty();
                if !json {
                    println!(
                        "Sequence generation: mode={} prompts={} tokens_per_sequence={} effective_n_seq_max={} batch={} prefill_ms={:.3} generation_ms={:.3} isolation_and_mode_agreement={}",
                        if batched { "batched-native" } else { "sequential-one-context" },
                        forward.outputs.len(),
                        generate,
                        forward.effective_sequence_max,
                        forward.effective_batch_tokens,
                        forward.prefill_ns as f64 / 1_000_000.0,
                        forward.generation_ns as f64 / 1_000_000.0,
                        isolation_confirmed
                    );
                    for output in &forward.outputs {
                        println!(
                            "  seq={} prompt={} prompt_tokens={} tokens={:?} text={:?}",
                            output.sequence,
                            output.prompt_index,
                            output.prompt_tokens,
                            output.tokens,
                            output.text
                        );
                    }
                    for note in &forward.notes {
                        println!("  note: {note}");
                    }
                }
                json_report = serde_json::json!({
                    "forward": forward,
                    "reverse": backward,
                    "alternate_mode": alternate,
                    "isolation_and_mode_agreement": isolation_confirmed,
                    "mismatched_prompts": mismatches,
                    "concurrent": batched,
                });
            }
            if json {
                println!("{}", serde_json::to_string_pretty(&json_report)?);
            }
            if !isolation_confirmed {
                return Err(anyhow::anyhow!(
                    "multi-sequence probe found order- or mode-dependent outputs: {mismatches:?}"
                ));
            }
            Ok(())
        }
        KvCommands::History {
            performance_profile,
            limit,
            json,
        } => {
            let store = ramforge_runtime::PerformanceProfileStore::load(&performance_profile)
                .map_err(|error| anyhow::anyhow!(error))?;
            let allocations = store
                .kv
                .allocations
                .iter()
                .rev()
                .take(limit)
                .cloned()
                .collect::<Vec<_>>();
            let quality = store
                .kv
                .quality
                .iter()
                .rev()
                .take(limit)
                .cloned()
                .collect::<Vec<_>>();
            let reuse = store
                .kv
                .reuse
                .iter()
                .rev()
                .take(limit)
                .cloned()
                .collect::<Vec<_>>();
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "schema_version": store.kv.schema_version,
                        "architectures": store.kv.architectures,
                        "allocations": allocations,
                        "quality": quality,
                        "reuse": reuse,
                    }))?
                );
            } else {
                println!(
                    "KV evidence: architectures={} allocations={} quality={} reuse={}",
                    store.kv.architectures.len(),
                    store.kv.allocations.len(),
                    store.kv.quality.len(),
                    store.kv.reuse.len()
                );
                for allocation in allocations {
                    println!(
                        "  allocation {} {} {}/{} ctx={} seq={} mode={:?} batch={:?}/{:?} host={:?} device={:?} estimate={:?} native={:?} error={:?}bps",
                        allocation.backend,
                        allocation.device_id.as_deref().unwrap_or("?"),
                        allocation.format_k,
                        allocation.format_v,
                        allocation.context_tokens,
                        allocation.sequences,
                        allocation.sequence_mode,
                        allocation.batch_tokens,
                        allocation.ubatch_tokens,
                        allocation.host_context_bytes,
                        allocation.device_context_bytes,
                        allocation.estimated_bytes,
                        allocation.native_context_bytes,
                        allocation.relative_error_bps
                    );
                }
                for comparison in quality {
                    println!(
                        "  quality {} {} {}->{} status={} evidence_version={} scope_complete={} agreement={}bps first_divergence={:?}",
                        comparison.backend,
                        comparison.device_id.as_deref().unwrap_or("?"),
                        comparison.reference_format,
                        comparison.candidate_format,
                        comparison.status.label(),
                        comparison.evidence_version,
                        comparison.scope_complete(),
                        comparison.token_agreement_bps,
                        comparison.first_divergence_tokens()
                    );
                }
                for observation in reuse {
                    println!(
                        "  reuse {} {} prompt_tokens={} reused={} ({}bps) saved_ttft={:?}ns saved_per_token={:?}ns retained_per_token={:?}B memory={:?}",
                        observation.backend,
                        observation.device_id.as_deref().unwrap_or("?"),
                        observation.prompt_tokens,
                        observation.reused_tokens,
                        observation.reused_fraction_bps(),
                        observation.saved_ttft_ns(),
                        observation.saved_ttft_per_reused_token_ns(),
                        observation.retained_bytes_per_reused_token(),
                        observation.memory_bytes
                    );
                }
            }
            Ok(())
        }
    }
}

fn estimate_for_execution_config(
    inputs: &AdaptiveInputs,
    config: &ramforge_runtime::execution_intel::ExecutableConfiguration,
) -> anyhow::Result<ramforge_runtime::memory_intel::MemoryEstimate> {
    let context_config = execution_context_config(config)?;
    let mut requirements = memory_requirements(
        inputs,
        config.context_tokens,
        config.batch_tokens,
        &context_config,
    )?;
    if let (Ok(architecture), Ok(format_k), Ok(format_v)) = (
        kv_architecture_for(&inputs.gguf, &inputs.model),
        ramforge_runtime::KvCacheType::parse(&config.kv_type_k),
        ramforge_runtime::KvCacheType::parse(&config.kv_type_v),
    ) {
        let mode = if config.kv_unified {
            ramforge_runtime::kv_intel::KvSequenceMode::Unified
        } else {
            ramforge_runtime::kv_intel::KvSequenceMode::PerSequence
        };
        if let Ok(estimate) = architecture.estimate_with_mode(
            format_k,
            format_v,
            u64::from(config.context_tokens),
            u64::from(config.sequence_max),
            mode,
        ) {
            requirements.kv_cache_bytes =
                ramforge_runtime::model_requirements::RequirementBytes::estimated(
                    estimate.total_bytes,
                    "R6 native-padding- and sequence-aware KV estimate",
                );
        }
    }
    Ok(ramforge_runtime::memory_intel::estimate_memory_named(
        &inputs.model,
        &requirements,
        config.gpu_layers,
        config.offload_kqv && config.gpu_layers > 0,
        config.sequence_max,
        &config.kv_type_k,
        &config.kv_type_v,
    ))
}

fn execution_score(
    objective: ramforge_runtime::memory_intel::MemoryObjective,
    decode: Option<f64>,
    ttft: Option<f64>,
    memory: u64,
    context: u32,
) -> f64 {
    match objective {
        ramforge_runtime::memory_intel::MemoryObjective::MaxThroughput => {
            decode.unwrap_or(-1.0e18)
        }
        ramforge_runtime::memory_intel::MemoryObjective::MinTtft => {
            ttft.map(|value| -value).unwrap_or(-1.0e18)
        }
        ramforge_runtime::memory_intel::MemoryObjective::MinMemory => -(memory as f64),
        ramforge_runtime::memory_intel::MemoryObjective::MaxContext => context as f64,
        ramforge_runtime::memory_intel::MemoryObjective::Balanced => {
            let memory_penalty = memory as f64 / 1.0e10;
            decode.map(|tps| tps / 100.0 - memory_penalty).unwrap_or(-memory_penalty)
        }
        ramforge_runtime::memory_intel::MemoryObjective::UserConstrained => {
            decode.unwrap_or(-(memory as f64))
        }
    }
}

fn print_execution_plan(plan: &ramforge_runtime::execution_intel::CompiledExecutionPlan) {
    println!(
        "Execution plan: id={} config={} model={:?} quality={}",
        plan.plan_id,
        plan.config.config_id,
        plan.model_fingerprint,
        plan.quality_status.label()
    );
    println!(
        "  backend={} device={} threads={} gpu_layers={} context={} batch={} ubatch={} kv={}/{}",
        plan.config.backend,
        plan.config.device_id,
        plan.config.threads,
        plan.config.gpu_layers,
        plan.config.context_tokens,
        plan.config.batch_tokens,
        plan.config.ubatch_tokens,
        plan.config.kv_type_k,
        plan.config.kv_type_v
    );
    println!(
        "  estimate: host={} vram={} confidence={} bps",
        plan.estimate.host_required_bytes,
        plan.estimate.vram_required_bytes,
        plan.estimate.confidence_bps
    );
    for explanation in &plan.explanations {
        println!("  {explanation}");
    }
    for unsupported in &plan.unsupported_operations {
        println!("  unsupported: {unsupported}");
    }
    for limitation in &plan.limitations {
        println!("  limitation: {limitation}");
    }
}

fn print_execution_session(session: &ramforge_runtime::execution_intel::ExecutionSession) {
    println!(
        "Execution session: id={} plan={} state={} quality={}",
        session.session_id,
        session.plan_id,
        session.state.label(),
        session.quality.label()
    );
    if let Some(auth) = session.authorization.as_ref() {
        println!(
            "  authorization: policy={} confirmed={} approved={} reason={}",
            auth.policy.label(),
            auth.confirmed,
            auth.approved,
            auth.reason
        );
    }
    if let Some(preflight) = session.preflight.as_ref() {
        println!(
            "  preflight: overall={} strict_ok={} permissive_ok={}",
            preflight.overall.label(),
            preflight.strict_ok,
            preflight.permissive_ok
        );
        for check in &preflight.checks {
            println!(
                "    {:<18} {:<10} {}",
                check.name,
                check.status.label(),
                check.detail
            );
        }
    }
    if let Some(obs) = session.observation.as_ref() {
        println!(
            "  observation: load={} ns context={} ns ttft={:?} decode={:?} gen={:.3} pss={:?}",
            obs.load_ns,
            obs.context_create_ns,
            obs.time_to_first_token_ns,
            obs.decode_tokens_per_second,
            obs.generation_tokens_per_second,
            obs.process_pss_bytes
        );
    }
    if let Some(reconciliation) = session.reconciliation.as_ref() {
        println!(
            "  reconciliation: overall={:?} warnings={}",
            reconciliation.overall,
            reconciliation.warnings.len()
        );
        for field in &reconciliation.fields {
            println!(
                "    {:<16} requested={:?} effective={:?} status={:?}",
                field.name, field.requested, field.effective, field.status
            );
        }
    }
    if let Some(comparison) = session.prediction_comparison.as_ref() {
        for metric in &comparison.metrics {
            println!(
                "  prediction {:<28} predicted={:?} actual={:?} rel_error_bps={:?} inside={:?} status={:?}",
                metric.metric.label(),
                metric.predicted,
                metric.actual,
                metric.relative_error_bps,
                metric.inside_interval,
                metric.status
            );
        }
    }
    if let Some(promotion) = session.promotion.as_ref() {
        println!("  promotion: {:?} {:?}", promotion.decision, promotion.reasons);
    }
    if let Some(reason) = session.fallback_reason.as_ref() {
        println!("  fallback: {reason}");
    }
    if let Some(error) = session.error.as_ref() {
        println!("  error: {error}");
    }
    for transition in &session.transitions {
        println!(
            "  transition: {} -> {} ({})",
            transition.from.label(),
            transition.to.label(),
            transition.reason
        );
    }
}



struct ScheduleRequestInput {
    prompt: String,
    max_tokens: u32,
    priority: u8,
    temperature: f32,
    top_k: Option<u32>,
    top_p: Option<f32>,
    seed: u64,
    stop_tokens: Vec<u32>,
    deadline_ms: Option<u64>,
}

fn runtime_working_set(
    model_path: &std::path::Path,
    context: u32,
    sequences: u32,
    format_k: ramforge_runtime::KvCacheType,
    format_v: ramforge_runtime::KvCacheType,
) -> anyhow::Result<(
    ramforge_runtime::runtime_intel::ModelWorkingSet,
    ramforge_runtime::kv_intel::KvArchitecture,
    ramforge_runtime::ModelProfile,
    GgufModel,
)> {
    let model_set = discover_model_set(model_path).map_err(|error| anyhow::anyhow!(error))?;
    let gguf = model_set.merged_model();
    let profile = ramforge_runtime::model_profile(&gguf);
    let architecture = kv_architecture_for(&gguf, &profile)?;
    let mut layers = std::collections::BTreeMap::<u32, (u64, u64)>::new();
    let mut total = 0u64;
    for tensor in &gguf.tensors {
        let bytes = tensor.byte_length.unwrap_or(0);
        total = total.saturating_add(bytes);
        let layer = tensor
            .name
            .strip_prefix("blk.")
            .or_else(|| tensor.name.strip_prefix("model.layers."))
            .and_then(|rest| rest.split('.').next())
            .and_then(|value| value.parse::<u32>().ok());
        if let Some(layer) = layer {
            let entry = layers.entry(layer).or_insert((0, 0));
            entry.0 = entry.0.saturating_add(bytes);
            entry.1 = entry.1.saturating_add(1);
        }
    }
    let layer_bytes = layers
        .values()
        .map(|(bytes, _)| *bytes)
        .fold(0u64, u64::saturating_add);
    let persistent = total.saturating_sub(layer_bytes);
    let kv = architecture
        .estimate_with_mode(
            format_k,
            format_v,
            u64::from(context),
            u64::from(sequences),
            ramforge_runtime::kv_intel::KvSequenceMode::PerSequence,
        )
        .map_err(|error| anyhow::anyhow!(error))?;
    let scratch = 256 * 1024 * 1024;
    let working_set = ramforge_runtime::runtime_intel::ModelWorkingSet {
        model_path: model_path.to_string_lossy().to_string(),
        model_bytes: gguf.file_size,
        tensor_payload_bytes: total,
        persistent_bytes: persistent,
        layers: layers
            .into_iter()
            .map(|(layer, (tensor_bytes, tensor_count))| {
                ramforge_runtime::runtime_intel::LayerWorkingSet {
                    layer,
                    tensor_bytes,
                    tensor_count,
                }
            })
            .collect(),
        kv_bytes: kv.total_bytes,
        scratch_bytes: scratch,
        total_required_bytes: total
            .saturating_add(kv.total_bytes)
            .saturating_add(scratch),
        notes: vec![
            "tensor bytes come from GGUF descriptors".to_string(),
            "scratch is a 256 MiB analytical allowance".to_string(),
        ],
    };
    Ok((working_set, architecture, profile, gguf))
}

fn runtime_tiers(
    host_bytes: u64,
    vram_bytes: u64,
    host_pressure_bps: Option<u32>,
    vram_pressure_bps: Option<u32>,
) -> Vec<ramforge_runtime::runtime_intel::TierState> {
    vec![
        ramforge_runtime::runtime_intel::TierState {
            tier: ramforge_runtime::runtime_intel::MemoryTier::HostRam,
            capacity_bytes: Some(host_bytes),
            free_bytes: Some(host_bytes),
            reserved_bytes: 0,
            pressure_bps: host_pressure_bps,
            measured_read_bytes_per_second: None,
            measured_write_bytes_per_second: None,
        },
        ramforge_runtime::runtime_intel::TierState {
            tier: ramforge_runtime::runtime_intel::MemoryTier::Vram,
            capacity_bytes: Some(vram_bytes),
            free_bytes: Some(vram_bytes),
            reserved_bytes: 0,
            pressure_bps: vram_pressure_bps,
            measured_read_bytes_per_second: None,
            measured_write_bytes_per_second: None,
        },
    ]
}

fn runtime_resources(
    working_set: &ramforge_runtime::runtime_intel::ModelWorkingSet,
    active_kv: u32,
    gpu_layers: u32,
) -> Vec<ramforge_runtime::runtime_intel::ResourceDescriptor> {
    let mut resources = vec![ramforge_runtime::runtime_intel::ResourceDescriptor {
        id: "weights:persistent".to_string(),
        kind: ramforge_runtime::runtime_intel::ResourceKind::Weights,
        model_fingerprint: None,
        bytes: working_set.persistent_bytes,
        current_tier: ramforge_runtime::runtime_intel::MemoryTier::HostRam,
        allowed_tiers: vec![ramforge_runtime::runtime_intel::MemoryTier::HostRam],
        state: ramforge_runtime::runtime_intel::ResidencyState::Resident,
        priority: 220,
        access_count: 16,
        last_access_ms: None,
        estimated_transfer_ns: None,
        estimated_reload_ns: None,
        immutable: true,
        pinned: false,
        active_requests: 0,
        reconstructable: false,
        dependencies: Vec::new(),
        provenance: "GGUF persistent tensors".to_string(),
    }];
    for layer in &working_set.layers {
        let offload_candidate = layer.layer < gpu_layers;
        resources.push(ramforge_runtime::runtime_intel::ResourceDescriptor {
            id: format!("layer:{}", layer.layer),
            kind: ramforge_runtime::runtime_intel::ResourceKind::Layer,
            model_fingerprint: None,
            bytes: layer.tensor_bytes,
            current_tier: ramforge_runtime::runtime_intel::MemoryTier::HostRam,
            allowed_tiers: vec![
                ramforge_runtime::runtime_intel::MemoryTier::HostRam,
                ramforge_runtime::runtime_intel::MemoryTier::Vram,
            ],
            state: ramforge_runtime::runtime_intel::ResidencyState::Resident,
            priority: if offload_candidate { 180 } else { 50 },
            access_count: if offload_candidate { 2 } else { 1 },
            last_access_ms: None,
            estimated_transfer_ns: None,
            estimated_reload_ns: None,
            immutable: false,
            pinned: false,
            active_requests: 0,
            reconstructable: true,
            dependencies: Vec::new(),
            provenance: "GGUF layer tensors".to_string(),
        });
    }
    resources.push(ramforge_runtime::runtime_intel::ResourceDescriptor {
        id: "kv:active".to_string(),
        kind: ramforge_runtime::runtime_intel::ResourceKind::KvSequence,
        model_fingerprint: None,
        bytes: working_set.kv_bytes,
        current_tier: ramforge_runtime::runtime_intel::MemoryTier::HostRam,
        allowed_tiers: vec![ramforge_runtime::runtime_intel::MemoryTier::HostRam],
        state: ramforge_runtime::runtime_intel::ResidencyState::Resident,
        priority: 255,
        access_count: 1,
        last_access_ms: None,
        estimated_transfer_ns: None,
        estimated_reload_ns: None,
        immutable: false,
        pinned: false,
        active_requests: active_kv,
        reconstructable: false,
        dependencies: Vec::new(),
        provenance: "R6.1 KV allocation model".to_string(),
    });
    resources
}

fn runtime_storage(path: &std::path::Path, read_bps: Option<u64>) -> ramforge_runtime::runtime_intel::StorageDescriptor {
    ramforge_runtime::runtime_intel::StorageDescriptor {
        path: path.to_string_lossy().to_string(),
        filesystem: None,
        class: ramforge_runtime::runtime_intel::StorageClass::Unknown,
        capacity_bytes: None,
        available_bytes: None,
        measured_read_bytes_per_second: read_bps,
        measured_write_bytes_per_second: None,
        measured_latency_ns: None,
        queue_depth: None,
        confidence_bps: if read_bps.is_some() { 6_000 } else { 2_000 },
    }
}

fn schedule_requests_from_json(
    path: &std::path::Path,
    defaults: &ScheduleRequestInput,
) -> anyhow::Result<Vec<ScheduleRequestInput>> {
    let text = std::fs::read_to_string(path)
        .map_err(|error| anyhow::anyhow!("read requests JSON: {error}"))?;
    let value: serde_json::Value =
        serde_json::from_str(&text).map_err(|error| anyhow::anyhow!("parse requests JSON: {error}"))?;
    let array = value
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("requests JSON must be an array"))?;
    let mut requests = Vec::new();
    for (index, entry) in array.iter().enumerate() {
        let prompt = entry
            .get("prompt")
            .and_then(|value| value.as_str())
            .ok_or_else(|| anyhow::anyhow!("request {index} has no string prompt"))?
            .to_string();
        requests.push(ScheduleRequestInput {
            prompt,
            max_tokens: entry
                .get("max_tokens")
                .and_then(|value| value.as_u64())
                .map(|value| value as u32)
                .unwrap_or(defaults.max_tokens),
            priority: entry
                .get("priority")
                .and_then(|value| value.as_u64())
                .map(|value| value as u8)
                .unwrap_or(defaults.priority),
            temperature: entry
                .get("temperature")
                .and_then(|value| value.as_f64())
                .map(|value| value as f32)
                .unwrap_or(defaults.temperature),
            top_k: entry
                .get("top_k")
                .and_then(|value| value.as_u64())
                .map(|value| value as u32)
                .or(defaults.top_k),
            top_p: entry
                .get("top_p")
                .and_then(|value| value.as_f64())
                .map(|value| value as f32)
                .or(defaults.top_p),
            seed: entry
                .get("seed")
                .and_then(|value| value.as_u64())
                .unwrap_or(defaults.seed),
            stop_tokens: entry
                .get("stop_tokens")
                .and_then(|value| value.as_array())
                .map(|values| {
                    values
                        .iter()
                        .filter_map(|value| value.as_u64())
                        .filter_map(|value| u32::try_from(value).ok())
                        .collect()
                })
                .unwrap_or_default(),
            deadline_ms: entry
                .get("deadline_ms")
                .and_then(|value| value.as_u64()),
        });
    }
    Ok(requests)
}

#[derive(Debug, Clone)]
struct ContinuousRequestInput {
    prompt: String,
    max_tokens: u32,
    priority: u8,
    weight: u32,
    temperature: f32,
    top_k: Option<u32>,
    top_p: Option<f32>,
    seed: u64,
    stop_tokens: Vec<u32>,
    deadline_ms: Option<u64>,
    arrival_iteration: Option<u64>,
    arrival_ms: Option<u64>,
    cancel_iteration: Option<u64>,
    estimated_host_bytes: Option<u64>,
    estimated_vram_bytes: Option<u64>,
}

fn continuous_requests_from_json(
    path: &std::path::Path,
    defaults: &ContinuousRequestInput,
) -> anyhow::Result<Vec<ContinuousRequestInput>> {
    let text = std::fs::read_to_string(path)
        .map_err(|error| anyhow::anyhow!("read continuous requests JSON: {error}"))?;
    let value: serde_json::Value = serde_json::from_str(&text)
        .map_err(|error| anyhow::anyhow!("parse continuous requests JSON: {error}"))?;
    let array = value
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("continuous requests JSON must be an array"))?;
    let mut requests = Vec::new();
    for (index, entry) in array.iter().enumerate() {
        let prompt = entry
            .get("prompt")
            .and_then(|value| value.as_str())
            .ok_or_else(|| anyhow::anyhow!("continuous request {index} has no string prompt"))?
            .to_string();
        let stop_tokens = entry
            .get("stop_tokens")
            .and_then(|value| value.as_array())
            .map(|values| {
                values
                    .iter()
                    .filter_map(|value| value.as_u64())
                    .map(|value| value as u32)
                    .collect::<Vec<_>>()
            })
            .unwrap_or_else(|| defaults.stop_tokens.clone());
        requests.push(ContinuousRequestInput {
            prompt,
            max_tokens: entry
                .get("max_tokens")
                .and_then(|value| value.as_u64())
                .map(|value| value as u32)
                .unwrap_or(defaults.max_tokens),
            priority: entry
                .get("priority")
                .and_then(|value| value.as_u64())
                .map(|value| value as u8)
                .unwrap_or(defaults.priority),
            weight: entry
                .get("weight")
                .and_then(|value| value.as_u64())
                .map(|value| value as u32)
                .unwrap_or(defaults.weight),
            temperature: entry
                .get("temperature")
                .and_then(|value| value.as_f64())
                .map(|value| value as f32)
                .unwrap_or(defaults.temperature),
            top_k: entry
                .get("top_k")
                .and_then(|value| value.as_u64())
                .map(|value| value as u32)
                .or(defaults.top_k),
            top_p: entry
                .get("top_p")
                .and_then(|value| value.as_f64())
                .map(|value| value as f32)
                .or(defaults.top_p),
            seed: entry
                .get("seed")
                .and_then(|value| value.as_u64())
                .unwrap_or(defaults.seed),
            stop_tokens,
            deadline_ms: entry
                .get("deadline_ms")
                .and_then(|value| value.as_u64()),
            arrival_iteration: entry
                .get("arrival_iteration")
                .and_then(|value| value.as_u64()),
            arrival_ms: entry.get("arrival_ms").and_then(|value| value.as_u64()),
            cancel_iteration: entry
                .get("cancel_iteration")
                .and_then(|value| value.as_u64()),
            estimated_host_bytes: entry
                .get("estimated_host_bytes")
                .and_then(|value| value.as_u64()),
            estimated_vram_bytes: entry
                .get("estimated_vram_bytes")
                .and_then(|value| value.as_u64()),
        });
    }
    Ok(requests)
}

#[allow(clippy::too_many_arguments)]
fn continuous_gep_gate(
    model: &std::path::Path,
    context: u32,
    max_active: usize,
    max_prompt_tokens: u64,
    max_tokens: u32,
    host_budget: u64,
    vram_budget: u64,
    format_k: ramforge_runtime::KvCacheType,
    format_v: ramforge_runtime::KvCacheType,
    gpu_layers: u32,
) -> anyhow::Result<ramforge_runtime::runtime_intel::ContinuousGepGate> {
    let (working_set, _, profile, _) =
        runtime_working_set(model, context, max_active as u32, format_k, format_v)?;
    if working_set.layers.is_empty() {
        return Err(anyhow::anyhow!("model has no layer tensors for GEP"));
    }
    let layer_count = u32::try_from(working_set.layers.len())
        .map_err(|_| anyhow::anyhow!("layer count exceeds u32"))?;
    let layer_bytes: u64 = working_set
        .layers
        .iter()
        .map(|layer| layer.tensor_bytes)
        .fold(0u64, u64::saturating_add);
    let average_layer_bytes = layer_bytes / u64::from(layer_count);
    let largest_layer_bytes = working_set.largest_layer_bytes();
    let mode = if gpu_layers == 0 {
        ramforge_runtime::runtime_intel::ExecutionMode::LegacyCpu
    } else if u64::from(gpu_layers) >= u64::from(layer_count) {
        ramforge_runtime::runtime_intel::ExecutionMode::ForgeCoreDevice
    } else {
        ramforge_runtime::runtime_intel::ExecutionMode::ForgeCoreHybrid
    };
    let workload_id = format!(
        "continuous:{}:{}:{}",
        profile.fingerprint.as_deref().unwrap_or("unknown"),
        context,
        max_active
    );
    let workload = ramforge_runtime::runtime_intel::WorkloadDescriptor {
        schema_version: ramforge_runtime::runtime_intel::SHADOW_PLANNER_SCHEMA_VERSION,
        workload_id: workload_id.clone(),
        model_fingerprint: profile.fingerprint.clone(),
        architecture: profile.architecture.clone(),
        mode,
        device: if matches!(
            mode,
            ramforge_runtime::runtime_intel::ExecutionMode::LegacyCpu
                | ramforge_runtime::runtime_intel::ExecutionMode::ForgeCoreCpu
        ) {
            None
        } else {
            Some("device0".to_string())
        },
        model_bytes: working_set.model_bytes,
        tensor_payload_bytes: working_set.tensor_payload_bytes,
        persistent_bytes: working_set.persistent_bytes,
        average_layer_bytes,
        largest_layer_bytes,
        layer_count,
        host_streaming: matches!(
            mode,
            ramforge_runtime::runtime_intel::ExecutionMode::LegacyCpu
                | ramforge_runtime::runtime_intel::ExecutionMode::ForgeCoreCpu
        ),
        context_tokens: u64::from(context),
        prompt_tokens: max_prompt_tokens,
        max_output_tokens: u64::from(max_tokens),
        max_sequences: max_active as u32,
        kv_bytes_per_sequence: working_set.kv_bytes / u64::from(max_active.max(1) as u32),
        kv_domain: ramforge_runtime::runtime_intel::MemoryDomain::Host,
        scratch_bytes: 32 * 1024 * 1024,
        activation_bytes_per_sequence: profile.embedding_length.unwrap_or(0) * 4 * 16,
        host_budget_bytes: host_budget,
        vram_budget_bytes: vram_budget,
        storage_budget_bytes: 0,
        objective: ramforge_runtime::runtime_intel::PlanningObjective::Balanced,
        policy: ramforge_runtime::runtime_intel::AutonomyPolicy::default(),
    };
    let snapshot = ramforge_runtime::runtime_intel::PlanningSnapshot {
        schema_version: ramforge_runtime::runtime_intel::SHADOW_PLANNER_SCHEMA_VERSION,
        captured_at_unix_ms: ramforge_runtime::profiling::now_unix_ms(),
        resources: ramforge_runtime::runtime_intel::ResourceSnapshot {
            schema_version: ramforge_runtime::runtime_intel::RESOURCE_MODEL_SCHEMA_VERSION,
            captured_at_unix_ms: ramforge_runtime::profiling::now_unix_ms(),
            resources: Vec::new(),
            capacities: vec![
                ramforge_runtime::runtime_intel::DomainCapacity {
                    domain: ramforge_runtime::runtime_intel::MemoryDomain::Host,
                    physical_bytes: Some(host_budget),
                    budget_bytes: Some(host_budget),
                    used_bytes: Some(0),
                    peak_bytes: Some(0),
                    reserved_bytes: 0,
                    headroom_bytes: 0,
                    provenance: vec!["continuous GEP host gate".to_string()],
                },
                ramforge_runtime::runtime_intel::DomainCapacity {
                    domain: ramforge_runtime::runtime_intel::MemoryDomain::Device(
                        "device0".to_string(),
                    ),
                    physical_bytes: Some(vram_budget),
                    budget_bytes: Some(vram_budget),
                    used_bytes: Some(0),
                    peak_bytes: Some(0),
                    reserved_bytes: 0,
                    headroom_bytes: 0,
                    provenance: vec!["continuous GEP device gate".to_string()],
                },
            ],
            provenance: vec!["continuous GEP snapshot".to_string()],
        },
        capabilities: ramforge_runtime::runtime_intel::CapabilityRegistry::pinned(),
        quality: ramforge_runtime::runtime_intel::QualityRequirement::not_required(),
        prediction: None,
        provenance: vec!["continuous GEP gate".to_string()],
    };
    let options = ramforge_runtime::runtime_intel::PlannerOptions::from_workload(&workload, &snapshot);
    let planner = ramforge_runtime::runtime_intel::ShadowPlanner::new(
        ramforge_runtime::runtime_intel::default_planners_for(&workload, &snapshot, options),
        ramforge_runtime::runtime_intel::ShadowPlannerConfig::default(),
    )
    .map_err(|error| anyhow::anyhow!(error))?;
    let plan = planner
        .plan(&workload, &snapshot)
        .map_err(|error| anyhow::anyhow!(error))?;
    let selected_candidate = plan
        .selected
        .as_ref()
        .map(|candidate| candidate.candidate_id.clone());
    Ok(ramforge_runtime::runtime_intel::ContinuousGepGate {
        schema_version: ramforge_runtime::runtime_intel::SHADOW_PLANNER_SCHEMA_VERSION,
        plan_id: plan.plan_id.clone(),
        workload_id: plan.workload_id.clone(),
        feasible: selected_candidate.is_some(),
        abstained: plan.abstained,
        selected_candidate,
        explanation: plan
            .abstention_reason
            .clone()
            .unwrap_or_else(|| "GEP selected a feasible continuous workload".to_string()),
    })
}

#[allow(clippy::too_many_arguments)]
fn run_schedule_continuous(
    model: PathBuf,
    context: u32,
    batch: u32,
    ubatch: u32,
    device: String,
    gpu_layers: u32,
    kv_type_k: String,
    kv_type_v: String,
    flash_attn: String,
    policy: String,
    max_active: usize,
    max_queue: usize,
    max_batch_tokens: u32,
    max_prefill_tokens: u32,
    max_iterations: u64,
    max_tokens: u32,
    temperature: f32,
    priority: u8,
    seed: u64,
    request: Vec<String>,
    requests_json: Option<PathBuf>,
    host_budget: Option<String>,
    vram_budget: Option<String>,
    headroom: String,
    performance_profile: Option<PathBuf>,
    runtime_config: Option<PathBuf>,
    use_promoted: bool,
    confirm: bool,
    json: bool,
) -> anyhow::Result<()> {
    if !confirm {
        return Err(anyhow::anyhow!(
            "schedule continuous requires --confirm to authorize a real session"
        ));
    }
    let mut policy = ramforge_runtime::runtime_intel::SchedulerPolicy::parse(&policy)
        .ok_or_else(|| anyhow::anyhow!("unknown scheduler policy {policy:?}"))?;
    let mut max_active = max_active;
    let mut max_batch_tokens = max_batch_tokens;
    let mut max_prefill_tokens = max_prefill_tokens;
    let mut promoted_workload_key: Option<ramforge_runtime::runtime_intel::ContinuousWorkloadKey> =
        None;
    if use_promoted {
        let path = performance_profile.as_ref().ok_or_else(|| {
            anyhow::anyhow!("--use-promoted requires --performance-profile")
        })?;
        let store = ramforge_runtime::PerformanceProfileStore::load(path)
            .map_err(|error| anyhow::anyhow!(error))?;
        let promoted = store.optimization.promoted.ok_or_else(|| {
            anyhow::anyhow!("no promoted continuous configuration is stored")
        })?;
        max_active = promoted.max_active;
        max_batch_tokens = promoted.max_batch_tokens;
        max_prefill_tokens = promoted.max_prefill_tokens;
        promoted_workload_key = promoted.workload_key.clone();
        policy = ramforge_runtime::runtime_intel::SchedulerPolicy::parse(&promoted.policy)
            .ok_or_else(|| anyhow::anyhow!("promoted policy {} is unknown", promoted.policy))?;
    }
    let mut configuration_version = 0u64;
    if let Some(path) = runtime_config.as_ref() {
        if use_promoted {
            return Err(anyhow::anyhow!(
                "--runtime-config and --use-promoted are mutually exclusive"
            ));
        }
        let store = ramforge_runtime::runtime_intel::ConfigStore::new(path.clone());
        let active = store.load().map_err(|error| anyhow::anyhow!(error))?;
        configuration_version = active.version;
        max_active = active.config.max_active as usize;
        max_batch_tokens = active.config.max_batch_tokens as u32;
        max_prefill_tokens = active.config.max_prefill_tokens as u32;
        policy = ramforge_runtime::runtime_intel::SchedulerPolicy::parse(&active.config.policy)
            .ok_or_else(|| {
                anyhow::anyhow!("runtime policy {} is unknown", active.config.policy)
            })?;
    }
    if request.is_empty() && requests_json.is_none() {
        return Err(anyhow::anyhow!(
            "provide at least one --request or --requests-json"
        ));
    }
    let headroom_bytes = parse_memory_size(&headroom)
        .map_err(|error| anyhow::anyhow!("invalid --headroom: {error}"))?;
    let defaults = ContinuousRequestInput {
        prompt: String::new(),
        max_tokens,
        priority,
        weight: 4,
        temperature,
        top_k: None,
        top_p: None,
        seed,
        stop_tokens: Vec::new(),
        deadline_ms: None,
        arrival_iteration: None,
        arrival_ms: None,
        cancel_iteration: None,
        estimated_host_bytes: None,
        estimated_vram_bytes: None,
    };
    let mut request_inputs = Vec::new();
    if let Some(path) = requests_json.as_ref() {
        request_inputs.extend(continuous_requests_from_json(path, &defaults)?);
    }
    for (index, prompt) in request.iter().enumerate() {
        request_inputs.push(ContinuousRequestInput {
            prompt: prompt.clone(),
            seed: seed.wrapping_add(index as u64),
            ..defaults.clone()
        });
    }
    if request_inputs.is_empty() {
        return Err(anyhow::anyhow!("no continuous requests were parsed"));
    }
    if request_inputs.len() > 256 {
        return Err(anyhow::anyhow!("continuous sessions support at most 256 requests"));
    }
    if max_active == 0 || max_active > 256 {
        return Err(anyhow::anyhow!("--max-active must be in 1..=256"));
    }
    let format_k = ramforge_runtime::KvCacheType::parse(&kv_type_k)
        .map_err(|error| anyhow::anyhow!(error))?;
    let format_v = ramforge_runtime::KvCacheType::parse(&kv_type_v)
        .map_err(|error| anyhow::anyhow!(error))?;
    let flash = ramforge_runtime::FlashAttentionMode::parse(&flash_attn)
        .map_err(|error| anyhow::anyhow!(error))?;
    let context_config = ramforge_runtime::ContextConfig {
        kv_type_k: Some(format_k),
        kv_type_v: Some(format_v),
        flash_attn: Some(flash),
        batch_tokens: Some(batch),
        ubatch_tokens: Some(ubatch),
        sequence_max: Some(max_active as u32),
        ..ramforge_runtime::ContextConfig::default()
    };
    context_config.validate().map_err(|error| anyhow::anyhow!(error))?;
    let threads = resolve_thread_count(0)?;
    let inputs = collect_adaptive_inputs(
        &model,
        None,
        context,
        batch,
        threads,
        &context_config,
        None,
    )?;
    let architecture = kv_architecture_for(&inputs.gguf, &inputs.model)?;
    let requirements = memory_requirements(&inputs, context, batch, &context_config)?;
    let target_device = if gpu_layers == 0 {
        "cpu".to_string()
    } else {
        device.clone()
    };
    let plan = RuntimePlan::resolve_with_context(
        &inputs.machine,
        &requirements,
        inputs.model.path.as_deref().unwrap_or_default(),
        RuntimeProfileKind::MaximumPerformance,
        &ramforge_runtime::CustomRuntimeRequest {
            context_tokens: Some(context),
            batch_tokens: Some(batch),
            threads: Some(threads),
            load_mode: Some("mmap".to_string()),
            no_repack: Some(false),
            device: Some(target_device),
            gpu_layers: Some(gpu_layers),
        },
        &context_config,
    )
    .map_err(|error| anyhow::anyhow!(error))?;
    let max_request_tokens = request_inputs
        .iter()
        .map(|request| request.max_tokens)
        .max()
        .unwrap_or(1);
    let executable = ramforge_runtime::execution_intel::ExecutableConfiguration::from_runtime_plan(
        &plan,
        &inputs.model,
        &inputs.hardware,
        max_request_tokens,
    );
    let store = ramforge_runtime::PerformanceProfileStore::default();
    execution_kv_quality_allows(&store, &inputs, &executable)
        .map_err(|error| anyhow::anyhow!("continuous quality gate: {error}"))?;
    let mut base_config = executable.clone();
    base_config.sequence_max = 1;
    base_config.kv_unified = executable.kv_unified;
    let base_estimate = estimate_for_execution_config(&inputs, &base_config)?;
    let host_total = inputs
        .hardware
        .available_ram_bytes
        .or(inputs.hardware.total_ram_bytes)
        .ok_or_else(|| anyhow::anyhow!("host memory is unobservable"))?;
    let vram_total = if gpu_layers > 0 {
        inputs
            .hardware
            .best_executable_gpu()
            .and_then(|gpu| gpu.free_bytes)
            .ok_or_else(|| anyhow::anyhow!("VRAM free memory is unobservable"))?
    } else {
        0
    };
    let total_layers = inputs.model.layer_count.unwrap_or(1).max(1) as u32;
    let layer_share_bps = if gpu_layers > 0 {
        u64::from(gpu_layers.min(total_layers)) * 10_000 / u64::from(total_layers)
    } else {
        0
    };
    let base_kv_device = base_estimate
        .kv_cache_bytes
        .saturating_mul(layer_share_bps)
        / 10_000;
    let base_kv_host = base_estimate.kv_cache_bytes.saturating_sub(base_kv_device);
    let base_non_kv_host = base_estimate.host_required_bytes.saturating_sub(base_kv_host);
    let base_non_kv_vram = base_estimate.vram_required_bytes.saturating_sub(base_kv_device);
    let host_limit = match host_budget.as_deref() {
        Some(value) => parse_memory_size(value)
            .map_err(|error| anyhow::anyhow!("invalid --host-budget: {error}"))?,
        None => host_total.saturating_sub(base_non_kv_host),
    };
    let vram_limit = match vram_budget.as_deref() {
        Some(value) => parse_memory_size(value)
            .map_err(|error| anyhow::anyhow!("invalid --vram-budget: {error}"))?,
        None => vram_total.saturating_sub(base_non_kv_vram),
    };
    if host_limit == 0 {
        return Err(anyhow::anyhow!("continuous host budget is zero"));
    }
    let kv_total = architecture
        .estimate(format_k, format_v, u64::from(context), u64::from(max_active as u32))
        .map_err(|error| anyhow::anyhow!(error))?
        .total_bytes;
    let per_request_kv = kv_total / u64::from(max_active.max(1) as u32);
    let vram_share = per_request_kv.saturating_mul(layer_share_bps) / 10_000;
    let host_share = per_request_kv.saturating_sub(vram_share);
    let tokenizer_set =
        discover_model_set(&model).map_err(|error| anyhow::anyhow!(error))?;
    let tokenizer = Tokenizer::from_gguf(&tokenizer_set.merged_model())
        .map_err(|error| anyhow::anyhow!(error))?;
    let mut requests = Vec::new();
    let mut total_prompt_tokens = 0u64;
    for (index, input) in request_inputs.iter().enumerate() {
        let prompt_tokens = tokenizer.encode(&input.prompt, true);
        if prompt_tokens.is_empty() {
            return Err(anyhow::anyhow!(
                "continuous request {} tokenized to zero tokens",
                index + 1
            ));
        }
        total_prompt_tokens = total_prompt_tokens.saturating_add(prompt_tokens.len() as u64);
        requests.push(ramforge_runtime::ContinuousGenerationRequest {
            prompt: input.prompt.clone(),
            max_tokens: input.max_tokens,
            temperature: input.temperature,
            top_k: input.top_k,
            top_p: input.top_p,
            seed: input.seed,
            stop_tokens: input.stop_tokens.clone(),
            priority: input.priority,
            weight: input.weight,
            deadline_ms: input.deadline_ms,
            arrival_iteration: input.arrival_iteration,
            arrival_after_ms: input.arrival_ms,
            cancel_iteration: input.cancel_iteration,
            estimated_host_bytes: input.estimated_host_bytes.unwrap_or(host_share.max(1)),
            estimated_vram_bytes: input.estimated_vram_bytes.unwrap_or(vram_share),
        });
    }
    if use_promoted {
        let promoted_key = promoted_workload_key.as_ref().ok_or_else(|| {
            anyhow::anyhow!(
                "promoted configuration has no workload scope; re-run optimization before using it"
            )
        })?;
        let requested_config = ramforge_runtime::runtime_intel::ContinuousConfig {
            policy,
            max_queue,
            max_active,
            max_batch_tokens,
            max_prefill_tokens_per_iteration: max_prefill_tokens,
            max_iterations,
            ..ramforge_runtime::runtime_intel::ContinuousConfig::default()
        };
        let requested_key = ramforge_runtime::runtime_intel::ContinuousWorkloadKey::from_config(
            &requested_config,
            max_tokens,
            total_prompt_tokens,
            "scheduled",
        );
        if requested_key.context_key() != promoted_key.context_key() {
            return Err(anyhow::anyhow!(
                "promoted configuration is scoped to a different workload; refusing incompatible reuse"
            ));
        }
    }
    let mut service = ramforge_runtime::InferenceService::new(plan)
        .map_err(|error| anyhow::anyhow!(error))?;
    service.load().map_err(|error| anyhow::anyhow!(error))?;
    service
        .ensure_session()
        .map_err(|error| anyhow::anyhow!(error))?;
    let autonomy = ramforge_runtime::runtime_intel::AutonomyPolicy {
        policy_id: "cli-continuous".to_string(),
        allowed_classes: vec![
            ramforge_runtime::runtime_intel::AutonomyClass::A,
            ramforge_runtime::runtime_intel::AutonomyClass::B,
        ],
        ..ramforge_runtime::runtime_intel::AutonomyPolicy::default()
    };
    let max_prompt_tokens = request_inputs
        .iter()
        .map(|request| tokenizer.encode(&request.prompt, true).len() as u64)
        .max()
        .unwrap_or(1);
    let gep = continuous_gep_gate(
        &model,
        context,
        max_active,
        max_prompt_tokens,
        max_tokens,
        host_limit,
        vram_limit,
        format_k,
        format_v,
        gpu_layers,
    )?;
    let session_id = format!(
        "continuous-{}",
        ramforge_runtime::profiling::now_unix_ms().unwrap_or(0)
    );
    let generation_input = ramforge_runtime::ContinuousGenerationInput {
        session_id: session_id.clone(),
        workload_id: gep.workload_id.clone(),
        plan_id: format!("continuous-plan:{session_id}"),
        gep,
        requests,
        config: ramforge_runtime::runtime_intel::ContinuousConfig {
            policy,
            max_queue,
            max_active,
            max_batch_tokens,
            max_prefill_tokens_per_iteration: max_prefill_tokens,
            max_iterations,
            ..ramforge_runtime::runtime_intel::ContinuousConfig::default()
        },
        configuration_version,
        policy: autonomy,
        confirmed: confirm,
        host_budget_bytes: host_limit,
        vram_budget_bytes: vram_limit,
        headroom_bytes,
        vram_domain: ramforge_runtime::runtime_intel::MemoryDomain::Device(
            if gpu_layers > 0 {
                device.clone()
            } else {
                "cpu".to_string()
            },
        ),
    };
    let report = service
        .continuous_generate(generation_input)
        .map_err(|error| anyhow::anyhow!(error))?;
    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!(
            "Continuous session: id={} state={} iterations={} wall_ms={:.3} tokens={} tok/s={:.3}",
            report.session_id,
            report.state.label(),
            report.totals.iterations,
            report.totals.wall_ns as f64 / 1e6,
            report.totals.generated_tokens,
            report.totals.tokens_per_second
        );
        println!(
            "  submitted={} admitted={} completed={} failed={} cancelled={} rejected={}",
            report.totals.submitted,
            report.totals.admitted,
            report.totals.completed,
            report.totals.failed,
            report.totals.cancelled,
            report.totals.rejected
        );
        println!(
            "  observed: max_active={} max_queued={} max_batch_tokens={} host_peak={} vram_peak={} ledger_active={} sequences_remaining={}",
            report.observation.max_active,
            report.observation.max_queued,
            report.observation.max_batch_tokens,
            report.observation.max_host_reserved_bytes,
            report.observation.max_vram_reserved_bytes,
            report.reconciliation.ledger_active_bytes,
            report.reconciliation.sequences_remaining
        );
        for outcome in &report.outcomes {
            println!(
                "  request={} state={} seq={:?} admitted_iter={:?} first_iter={:?} completed_iter={:?} tokens={} stop={:?} error={:?}",
                outcome.request_id,
                outcome.state.label(),
                outcome.sequence,
                outcome.admitted_iteration,
                outcome.first_token_iteration,
                outcome.completed_iteration,
                outcome.generated_tokens.len(),
                outcome.stop_reason,
                outcome.error
            );
        }
        for iteration in &report.iterations {
            if !iteration.admitted.is_empty() || !iteration.completed.is_empty() || !iteration.cancelled.is_empty() {
                println!(
                    "  iter={} active_before={} admitted={:?} decoding={} prefilling={} completed={:?} cancelled={:?} batch_seq={} batch_tokens={}",
                    iteration.iteration,
                    iteration.active_before,
                    iteration.admitted,
                    iteration.decoding,
                    iteration.prefilling,
                    iteration.completed,
                    iteration.cancelled,
                    iteration.batch_sequences,
                    iteration.batch_tokens
                );
            }
        }
        println!("  reconciliation={}", report.reconciliation.status);
        for limitation in &report.limitations {
            println!("  limitation: {limitation}");
        }
    }
    if report.state != ramforge_runtime::runtime_intel::ControllerState::Completed {
        return Err(anyhow::anyhow!(
            "continuous session ended in state {}; inspect the report",
            report.state.label()
        ));
    }
    Ok(())
}

fn optimization_runtime_event(
    kind: ramforge_runtime::runtime_intel::RuntimeEventKind,
    key: String,
    priority: u8,
    now_ms: u64,
) -> ramforge_runtime::runtime_intel::RuntimeEvent {
    ramforge_runtime::runtime_intel::RuntimeEvent {
        schema_version: ramforge_runtime::runtime_intel::EVENT_SCHEMA_VERSION,
        event_id: format!("optimizer:{key}:{now_ms}"),
        kind,
        at_unix_ms: Some(now_ms),
        session_id: "optimizer".to_string(),
        request_id: None,
        plan_id: Some("optimization".to_string()),
        source: "continuous-optimizer".to_string(),
        dedup_key: key.clone(),
        safe_boundary: true,
        priority,
        observed: std::collections::BTreeMap::new(),
        confidence_bps: Some(10_000),
        provenance: vec!["optimization experiment evidence".to_string()],
        occurrences: 1,
        first_at_unix_ms: Some(now_ms),
        last_at_unix_ms: Some(now_ms),
    }
}

fn run_optimize_dimensions(native_batch: u32, json: bool) -> anyhow::Result<()> {
    let descriptors = ramforge_runtime::runtime_intel::parameter_descriptors(native_batch);
    if json {
        println!("{}", serde_json::to_string_pretty(&descriptors)?);
    } else {
        for descriptor in &descriptors {
            println!(
                "{} unit={} range={}..={} step={} default={} runtime_changeable={} new_session={} reversible={}",
                descriptor.parameter.label(),
                descriptor.unit,
                descriptor.min,
                descriptor.max,
                descriptor.step,
                descriptor.default,
                descriptor.runtime_changeable,
                descriptor.requires_new_session,
                descriptor.reversible
            );
            println!("  resource: {}", descriptor.resource_implication);
            println!("  workload: {}", descriptor.workload_applicability);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_optimize_candidates(
    max_active: usize,
    max_batch_tokens: u32,
    max_prefill_tokens: u32,
    policy: String,
    max_candidates: usize,
    performance_profile: Option<PathBuf>,
    json: bool,
) -> anyhow::Result<()> {
    let store = match performance_profile.as_ref() {
        Some(path) => ramforge_runtime::PerformanceProfileStore::load(path)
            .map_err(|error| anyhow::anyhow!(error))?,
        None => ramforge_runtime::PerformanceProfileStore::default(),
    };
    let base = store
        .optimization
        .active_config()
        .unwrap_or(ramforge_runtime::runtime_intel::RuntimeConfigValues {
            max_active,
            max_batch_tokens,
            max_prefill_tokens,
            policy,
        });
    let descriptors = ramforge_runtime::runtime_intel::parameter_descriptors(max_batch_tokens);
    let candidates = ramforge_runtime::runtime_intel::generate_candidates(
        &base,
        &descriptors,
        &ramforge_runtime::runtime_intel::CandidateBudget {
            max_candidates,
            max_experiments: 4,
            max_trials: 5,
        },
        &store.optimization.rejected_candidates,
        store.optimization.evidence_epoch(),
    );
    if json {
        println!("{}", serde_json::to_string_pretty(&serde_json::json!({
            "base": base,
            "candidates": candidates,
            "rejected_candidates": store.optimization.rejected_candidates,
        }))?);
    } else {
        println!(
            "Candidate preview: base active={} batch={} prefill={} policy={}",
            base.max_active, base.max_batch_tokens, base.max_prefill_tokens, base.policy
        );
        for candidate in &candidates {
            let changes = candidate
                .changes
                .iter()
                .map(|change| format!("{} {}->{}", change.parameter.label(), change.from, change.to))
                .collect::<Vec<_>>()
                .join(", ");
            println!(
                "  {} dims={} changes=[{}] rationale={}",
                candidate.candidate_id, candidate.dimensions, changes, candidate.rationale
            );
        }
    }
    Ok(())
}

fn run_optimize_validation(
    performance_profile: PathBuf,
    json: bool,
) -> anyhow::Result<()> {
    let store = ramforge_runtime::PerformanceProfileStore::load(&performance_profile)
        .map_err(|error| anyhow::anyhow!(error))?;
    let report = ramforge_runtime::runtime_intel::validate_prediction_history(
        &store.optimization.experiments,
    );
    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!(
            "Prediction validation: experiments={} train={} validate={} rule={}",
            report.experiments,
            report.training_experiments,
            report.validation_experiments,
            report.leakage_rule
        );
        for metric in &report.metrics {
            println!(
                "  {} train_n={} val_n={} abstained={} mae={:.4} mape_bps={} coverage_bps={} corrected_mae={:.4} corrected_mape_bps={} correction_bps={} correction_n={}",
                metric.metric,
                metric.training_samples,
                metric.validation_samples,
                metric.abstained,
                metric.mae,
                metric.mape_bps,
                metric.interval_coverage_bps,
                metric.corrected_mae,
                metric.corrected_mape_bps,
                metric.correction_bps,
                metric.correction_samples
            );
        }
        for limitation in &report.limitations {
            println!("  limitation: {limitation}");
        }
    }
    Ok(())
}

fn run_optimize_history(performance_profile: PathBuf, json: bool) -> anyhow::Result<()> {
    let store = ramforge_runtime::PerformanceProfileStore::load(&performance_profile)
        .map_err(|error| anyhow::anyhow!(error))?;
    let guards = ramforge_runtime::runtime_intel::OptimizationGuards::default();
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "optimization": store.optimization,
                "can_experiment": store.optimization.can_experiment(&guards),
                "can_promote": store.optimization.can_promote(&guards),
                "can_rollback": store.optimization.can_rollback(&guards),
            }))?
        );
    } else {
        println!(
            "Optimization history: experiments={} versions={} active={:?} can_experiment={} can_promote={} can_rollback={}",
            store.optimization.experiments.len(),
            store.optimization.versions.len(),
            store.optimization.active_version,
            store.optimization.can_experiment(&guards),
            store.optimization.can_promote(&guards),
            store.optimization.can_rollback(&guards)
        );
        for version in &store.optimization.versions {
            println!(
                "  version={} parent={:?} status={:?} active={} batch={} prefill={} tps={:?}",
                version.version_id,
                version.parent_version,
                version.status,
                version.config.max_active,
                version.config.max_batch_tokens,
                version.config.max_prefill_tokens,
                version.throughput_tps
            );
        }
        for correction in &store.optimization.corrections {
            println!(
                "  correction metric={} scope={} bias_bps={} samples={} applied_bps={}",
                correction.metric,
                correction.scope,
                correction.bias_bps,
                correction.sample_count,
                correction.applied_bps()
            );
        }
        for signal in &store.optimization.regression_signals {
            println!(
                "  regression version={} metric={} delta_bps={} reason={}",
                signal.version_id, signal.metric, signal.delta_bps, signal.reason
            );
        }
        for rollback in &store.optimization.rollbacks {
            println!(
                "  rollback {} -> {} state={:?} verified={} reason={}",
                rollback.from_version,
                rollback.to_version,
                rollback.state,
                rollback.verified,
                rollback.reason
            );
        }
        if store.optimization.experiments.is_empty() {
            println!("  no optimization experiments recorded");
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_optimize_interaction(
    model: PathBuf,
    context: u32,
    batch: u32,
    ubatch: u32,
    device: String,
    gpu_layers: u32,
    kv_type_k: String,
    kv_type_v: String,
    flash_attn: String,
    policy: String,
    baseline_active: usize,
    candidate_active: usize,
    baseline_prefill: u32,
    candidate_prefill: u32,
    max_batch_tokens: u32,
    max_tokens: u32,
    trials: u32,
    requests_json: PathBuf,
    host_budget: Option<String>,
    vram_budget: Option<String>,
    headroom: String,
    performance_profile: Option<PathBuf>,
    min_improvement_bps: u32,
    max_latency_regression_bps: u32,
    confirm: bool,
    json: bool,
) -> anyhow::Result<()> {
    if !confirm {
        return Err(anyhow::anyhow!(
            "optimize interaction requires --confirm to authorize real experiments"
        ));
    }
    if trials < 2 {
        return Err(anyhow::anyhow!("--trials must be at least 2"));
    }
    let policy = ramforge_runtime::runtime_intel::SchedulerPolicy::parse(&policy)
        .ok_or_else(|| anyhow::anyhow!("unknown scheduler policy {policy:?}"))?;
    let host_arg = host_budget.as_deref();
    let vram_arg = vram_budget.as_deref();
    let run_config = |active: usize, prefill: u32| -> anyhow::Result<Vec<ramforge_runtime::runtime_intel::ContinuousSessionReport>> {
        let mut reports = Vec::new();
        for _ in 0..trials {
            reports.push(continuous_child_run(
                &model,
                context,
                batch,
                ubatch,
                &device,
                gpu_layers,
                &kv_type_k,
                &kv_type_v,
                &flash_attn,
                policy.label(),
                active,
                32,
                max_batch_tokens,
                prefill,
                max_tokens,
                &requests_json,
                host_arg,
                vram_arg,
                &headroom,
            )?);
        }
        Ok(reports)
    };
    // Warmup baseline.
    let _ = run_config(baseline_active, baseline_prefill)?;
    let baseline_reports = run_config(baseline_active, baseline_prefill)?;
    let prefill_reports = run_config(baseline_active, candidate_prefill)?;
    let active_reports = run_config(candidate_active, baseline_prefill)?;
    let combined_reports = run_config(candidate_active, candidate_prefill)?;
    let baseline_summary =
        ramforge_runtime::runtime_intel::ContinuousRunSummary::from_reports(&baseline_reports)
            .map_err(|error| anyhow::anyhow!(error))?;
    let prefill_summary =
        ramforge_runtime::runtime_intel::ContinuousRunSummary::from_reports(&prefill_reports)
            .map_err(|error| anyhow::anyhow!(error))?;
    let active_summary =
        ramforge_runtime::runtime_intel::ContinuousRunSummary::from_reports(&active_reports)
            .map_err(|error| anyhow::anyhow!(error))?;
    let combined_summary =
        ramforge_runtime::runtime_intel::ContinuousRunSummary::from_reports(&combined_reports)
            .map_err(|error| anyhow::anyhow!(error))?;
    let quality_config = ramforge_runtime::intelligence::quality::QualityGateConfig::default();
    let baseline_groups = quality_groups(&baseline_reports);
    let prefill_quality = ramforge_runtime::runtime_intel::QualitySummary::from_report(
        &ramforge_runtime::intelligence::quality::evaluate_quality_groups(
            &baseline_groups,
            &quality_groups(&prefill_reports),
            &quality_config,
        ),
    );
    let active_quality = ramforge_runtime::runtime_intel::QualitySummary::from_report(
        &ramforge_runtime::intelligence::quality::evaluate_quality_groups(
            &baseline_groups,
            &quality_groups(&active_reports),
            &quality_config,
        ),
    );
    let combined_quality = ramforge_runtime::runtime_intel::QualitySummary::from_report(
        &ramforge_runtime::intelligence::quality::evaluate_quality_groups(
            &baseline_groups,
            &quality_groups(&combined_reports),
            &quality_config,
        ),
    );
    let interaction = ramforge_runtime::runtime_intel::evaluate_interaction(
        &baseline_summary,
        &prefill_summary,
        &active_summary,
        &combined_summary,
    );
    let objectives = ramforge_runtime::runtime_intel::evaluate_objectives(
        &baseline_summary,
        &combined_summary,
        &combined_quality,
    );
    let optimization_policy = ramforge_runtime::runtime_intel::OptimizationPolicy {
        min_improvement_bps,
        max_latency_regression_bps,
        min_trials: trials,
    };
    let (mut decision, mut rationale) = ramforge_runtime::runtime_intel::evaluate_optimization(
        &baseline_summary,
        &combined_summary,
        &combined_quality,
        &optimization_policy,
    );
    if decision == ramforge_runtime::runtime_intel::OptimizationDecision::Promote
        && !objectives.hard_constraints_passed
    {
        decision = ramforge_runtime::runtime_intel::OptimizationDecision::Reject;
        rationale = "hard constraint vetoed the combined candidate".to_string();
    }
    let mut changes = Vec::new();
    if candidate_prefill != baseline_prefill {
        changes.push(ramforge_runtime::runtime_intel::ParameterChange {
            parameter: ramforge_runtime::runtime_intel::OptimizationParameter::MaxPrefillTokens,
            from: u64::from(baseline_prefill),
            to: u64::from(candidate_prefill),
        });
    }
    if candidate_active != baseline_active {
        changes.push(ramforge_runtime::runtime_intel::ParameterChange {
            parameter: ramforge_runtime::runtime_intel::OptimizationParameter::MaxActiveSequences,
            from: u64::try_from(baseline_active).unwrap_or(u64::MAX),
            to: u64::try_from(candidate_active).unwrap_or(u64::MAX),
        });
    }
    let candidate_id = format!(
        "cand-{}",
        ramforge_runtime::runtime_intel::candidate_signature(&changes)
    );
    let workload_key = ramforge_runtime::runtime_intel::ContinuousWorkloadKey::from_config(
        &combined_summary_config(&combined_summary, policy),
        max_tokens,
        baseline_summary.prompt_tokens,
        "scheduled",
    );
    let experiment_id = format!(
        "continuous-interaction-{}",
        ramforge_runtime::profiling::now_unix_ms().unwrap_or(0)
    );
    let experiment = ramforge_runtime::runtime_intel::OptimizationExperiment {
        schema_version: ramforge_runtime::runtime_intel::OPTIMIZATION_SCHEMA_VERSION,
        experiment_id: experiment_id.clone(),
        workload_key,
        baseline: baseline_summary.clone(),
        candidate: combined_summary.clone(),
        prediction: Vec::new(),
        quality: combined_quality.clone(),
        decision,
        rationale: rationale.clone(),
        candidate_id,
        changes: changes.clone(),
        objectives: Some(objectives.clone()),
        interaction: Some(interaction.clone()),
        components: vec![
            ramforge_runtime::runtime_intel::ComponentExperiment {
                name: "prefill-only".to_string(),
                changes: changes
                    .iter()
                    .filter(|change| change.parameter == ramforge_runtime::runtime_intel::OptimizationParameter::MaxPrefillTokens)
                    .cloned()
                    .collect(),
                summary: prefill_summary,
                quality: prefill_quality,
            },
            ramforge_runtime::runtime_intel::ComponentExperiment {
                name: "active-only".to_string(),
                changes: changes
                    .iter()
                    .filter(|change| change.parameter == ramforge_runtime::runtime_intel::OptimizationParameter::MaxActiveSequences)
                    .cloned()
                    .collect(),
                summary: active_summary,
                quality: active_quality,
            },
        ],
        gep_plan_ids: combined_reports
            .iter()
            .map(|report| report.gep.plan_id.clone())
            .collect(),
        gep_arbitrations: Vec::new(),
        optimization_events: Vec::new(),
        optimization_replans: Vec::new(),
        replan_count: combined_reports
            .iter()
            .map(|report| report.replans.len() as u64)
            .sum(),
        event_drops: combined_reports
            .iter()
            .map(|report| report.observation.event_stats.dropped)
            .sum(),
        config_version: None,
        parent_version: None,
        regression_signal: None,
        min_improvement_bps,
        max_latency_regression_bps,
        min_trials: trials,
        policy_id: "cli-optimize-interaction".to_string(),
        optimization_overhead_ns: 0,
        created_at_unix_ms: ramforge_runtime::profiling::now_unix_ms(),
        limitations: vec![
            "interaction experiment evaluates one pairwise combination".to_string(),
            "prediction comparison is reported by the single-candidate cycle".to_string(),
        ],
    };
    let (mut store, warnings) = match performance_profile.as_ref() {
        Some(path) => ramforge_runtime::PerformanceProfileStore::load_recovering(path),
        None => (ramforge_runtime::PerformanceProfileStore::default(), Vec::new()),
    };
    for warning in warnings {
        eprintln!("Profile warning: {warning}");
    }
    store
        .optimization
        .record(experiment.clone())
        .map_err(|error| anyhow::anyhow!(error))?;
    if let Some(path) = performance_profile.as_ref() {
        store.save(path).map_err(|error| anyhow::anyhow!(error))?;
    }
    if json {
        println!("{}", serde_json::to_string_pretty(&experiment)?);
    } else {
        println!(
            "Interaction experiment: id={} decision={} interaction_detected={} interaction_bps={}",
            experiment_id, decision.label(), interaction.detected, interaction.interaction_bps
        );
        println!(
            "  baseline_tps={:.3} prefill_only={:.3} active_only={:.3} combined={:.3}",
            interaction.baseline_tps,
            interaction.prefill_only_tps,
            interaction.active_only_tps,
            interaction.combined_tps
        );
        println!(
            "  effects_bps: prefill={} active={} combined={} interaction={}",
            interaction.prefill_effect_bps,
            interaction.active_effect_bps,
            interaction.combined_effect_bps,
            interaction.interaction_bps
        );
        println!(
            "  objectives: pareto={} hard_pass={} throughput_delta_bps={} p95_improvement_bps={}",
            objectives.pareto.label(),
            objectives.hard_constraints_passed,
            objectives.throughput_delta_bps,
            objectives.p95_improvement_bps
        );
        println!("  quality={} rationale={}", combined_quality.status, rationale);
    }
    Ok(())
}

fn combined_summary_config(
    summary: &ramforge_runtime::runtime_intel::ContinuousRunSummary,
    policy: ramforge_runtime::runtime_intel::SchedulerPolicy,
) -> ramforge_runtime::runtime_intel::ContinuousConfig {
    ramforge_runtime::runtime_intel::ContinuousConfig {
        policy,
        max_active: summary.config.max_active,
        max_batch_tokens: summary.config.max_batch_tokens,
        max_prefill_tokens_per_iteration: summary.config.max_prefill_tokens,
        ..ramforge_runtime::runtime_intel::ContinuousConfig::default()
    }
}

fn runtime_config_changes(
    from: &ramforge_runtime::runtime_intel::RuntimeConfigValues,
    to: &ramforge_runtime::runtime_intel::RuntimeConfigValues,
) -> Vec<ramforge_runtime::runtime_intel::ParameterChange> {
    let mut changes = Vec::new();
    if from.max_active != to.max_active {
        changes.push(ramforge_runtime::runtime_intel::ParameterChange {
            parameter: ramforge_runtime::runtime_intel::OptimizationParameter::MaxActiveSequences,
            from: u64::try_from(from.max_active).unwrap_or(u64::MAX),
            to: u64::try_from(to.max_active).unwrap_or(u64::MAX),
        });
    }
    if from.max_batch_tokens != to.max_batch_tokens {
        changes.push(ramforge_runtime::runtime_intel::ParameterChange {
            parameter: ramforge_runtime::runtime_intel::OptimizationParameter::MaxBatchTokens,
            from: u64::from(from.max_batch_tokens),
            to: u64::from(to.max_batch_tokens),
        });
    }
    if from.max_prefill_tokens != to.max_prefill_tokens {
        changes.push(ramforge_runtime::runtime_intel::ParameterChange {
            parameter: ramforge_runtime::runtime_intel::OptimizationParameter::MaxPrefillTokens,
            from: u64::from(from.max_prefill_tokens),
            to: u64::from(to.max_prefill_tokens),
        });
    }
    changes
}

#[allow(clippy::too_many_arguments)]
fn run_optimize_monitor(
    model: PathBuf,
    context: u32,
    batch: u32,
    ubatch: u32,
    device: String,
    gpu_layers: u32,
    kv_type_k: String,
    kv_type_v: String,
    flash_attn: String,
    max_tokens: u32,
    trials: u32,
    requests_json: PathBuf,
    host_budget: Option<String>,
    vram_budget: Option<String>,
    headroom: String,
    performance_profile: PathBuf,
    severity_bps: u32,
    min_observations: u32,
    cooldown_ms: u64,
    enable_auto_recovery: bool,
    autonomy: String,
    max_automatic_recoveries: u32,
    confirm: bool,
    json: bool,
) -> anyhow::Result<()> {
    if !confirm {
        return Err(anyhow::anyhow!(
            "monitor requires --confirm to authorize real measurement and possible recovery"
        ));
    }
    if trials == 0 {
        return Err(anyhow::anyhow!("--trials must be positive"));
    }
    let mut store = ramforge_runtime::PerformanceProfileStore::load(&performance_profile)
        .map_err(|error| anyhow::anyhow!(error))?;
    let active_version = store
        .optimization
        .active_version
        .clone()
        .ok_or_else(|| anyhow::anyhow!("no active optimization version to monitor"))?;
    let version = store
        .optimization
        .versions
        .iter()
        .find(|version| version.version_id == active_version)
        .cloned()
        .ok_or_else(|| anyhow::anyhow!("active version is missing"))?;
    let active_workload = version
        .workload_key
        .clone()
        .ok_or_else(|| anyhow::anyhow!("active version has no workload scope"))?;
    let active_config = version.config.clone();
    let tokenizer_set =
        discover_model_set(&model).map_err(|error| anyhow::anyhow!(error))?;
    let tokenizer = Tokenizer::from_gguf(&tokenizer_set.merged_model())
        .map_err(|error| anyhow::anyhow!(error))?;
    let request_inputs = continuous_requests_from_json(
        &requests_json,
        &ContinuousRequestInput {
            prompt: String::new(),
            max_tokens,
            priority: 0,
            weight: 4,
            temperature: 0.0,
            top_k: None,
            top_p: None,
            seed: 42,
            stop_tokens: Vec::new(),
            deadline_ms: None,
            arrival_iteration: None,
            arrival_ms: None,
            cancel_iteration: None,
            estimated_host_bytes: None,
            estimated_vram_bytes: None,
        },
    )?;
    let total_prompt_tokens = request_inputs
        .iter()
        .map(|request| tokenizer.encode(&request.prompt, true).len() as u64)
        .sum::<u64>()
        .max(1);
    let monitor_config = ramforge_runtime::runtime_intel::ContinuousConfig {
        policy: ramforge_runtime::runtime_intel::SchedulerPolicy::parse(&active_config.policy)
            .ok_or_else(|| anyhow::anyhow!("active policy is unknown"))?,
        max_active: active_config.max_active,
        max_batch_tokens: active_config.max_batch_tokens,
        max_prefill_tokens_per_iteration: active_config.max_prefill_tokens,
        ..ramforge_runtime::runtime_intel::ContinuousConfig::default()
    };
    let monitor_key = ramforge_runtime::runtime_intel::ContinuousWorkloadKey::from_config(
        &monitor_config,
        max_tokens,
        total_prompt_tokens,
        "scheduled",
    );
    if monitor_key.context_key() != active_workload.context_key() {
        return Err(anyhow::anyhow!(
            "monitor workload does not match the active configuration scope; treating as workload drift, not regression"
        ));
    }
    let policy = ramforge_runtime::runtime_intel::RecoveryPolicy {
        schema_version: ramforge_runtime::runtime_intel::OPTIMIZATION_SCHEMA_VERSION,
        policy_id: "cli-monitor-policy".to_string(),
        enabled: enable_auto_recovery,
        min_observations,
        severity_bps,
        observation_window_ms: 30 * 60 * 1_000,
        cooldown_ms,
        max_automatic_recoveries,
        autonomy,
        require_confirmation: !enable_auto_recovery,
        allowed_metrics: vec![
            "generation.throughput".to_string(),
            "completion.p95".to_string(),
            "time-to-first-token".to_string(),
        ],
        hard_safety_only: false,
    };
    policy
        .validate()
        .map_err(|error| anyhow::anyhow!(error))?;
    store.optimization.recovery_policy = policy.clone();
    let policy_parse = ramforge_runtime::runtime_intel::SchedulerPolicy::parse(&active_config.policy)
        .ok_or_else(|| anyhow::anyhow!("active policy is unknown"))?;
    let host_arg = host_budget.as_deref();
    let vram_arg = vram_budget.as_deref();
    let mut reports = Vec::new();
    for _ in 0..trials {
        reports.push(continuous_child_run(
            &model,
            context,
            batch,
            ubatch,
            &device,
            gpu_layers,
            &kv_type_k,
            &kv_type_v,
            &flash_attn,
            policy_parse.label(),
            active_config.max_active,
            32,
            active_config.max_batch_tokens,
            active_config.max_prefill_tokens,
            max_tokens,
            &requests_json,
            host_arg,
            vram_arg,
            &headroom,
        )?);
    }
    let summary =
        ramforge_runtime::runtime_intel::ContinuousRunSummary::from_reports(&reports)
            .map_err(|error| anyhow::anyhow!(error))?;
    let recorded_tps = version.throughput_tps.unwrap_or(0.0);
    let recorded_p95 = version.completion_ns_p95.unwrap_or(0);
    let recorded_ttft = version.time_to_first_token_ns.unwrap_or(0);
    let throughput_delta = if recorded_tps > 0.0 {
        (((summary.tokens_per_second_median - recorded_tps) / recorded_tps) * 10_000.0)
            .clamp(-100_000.0, 100_000.0) as i32
    } else {
        0
    };
    let p95_delta = if recorded_p95 > 0 {
        (((summary.completion_ns_p95.unwrap_or(recorded_p95) as f64 - recorded_p95 as f64)
            / recorded_p95 as f64)
            * 10_000.0)
            .clamp(-100_000.0, 100_000.0) as i32
    } else {
        0
    };
    let ttft_delta = if recorded_ttft > 0 {
        (((summary.time_to_first_token_ns_median.unwrap_or(recorded_ttft) as f64
            - recorded_ttft as f64)
            / recorded_ttft as f64)
            * 10_000.0)
            .clamp(-100_000.0, 100_000.0) as i32
    } else {
        0
    };
    let mut candidates = vec![
        ("generation.throughput", throughput_delta, recorded_tps, summary.tokens_per_second_median),
        (
            "completion.p95",
            p95_delta,
            recorded_p95 as f64,
            summary.completion_ns_p95.unwrap_or(0) as f64,
        ),
        (
            "time-to-first-token",
            ttft_delta,
            recorded_ttft as f64,
            summary.time_to_first_token_ns_median.unwrap_or(0) as f64,
        ),
    ];
    candidates.sort_by_key(|(_, delta, _, _)| delta.unsigned_abs());
    let (metric, delta, expected, observed) = candidates
        .pop()
        .ok_or_else(|| anyhow::anyhow!("monitor produced no metric"))?;
    let regression = if metric == "generation.throughput" {
        delta < -(severity_bps as i32)
    } else {
        delta > severity_bps as i32
    };
    let now = ramforge_runtime::profiling::now_unix_ms().unwrap_or(0);
    if !regression {
        println!(
            "Monitor: no regression ({} delta {}bps below {}bps threshold)",
            metric, delta, severity_bps
        );
        store.save(&performance_profile).map_err(|error| anyhow::anyhow!(error))?;
        return Ok(());
    }
    let signal = ramforge_runtime::runtime_intel::RegressionSignal {
        version_id: active_version.clone(),
        metric: metric.to_string(),
        expected,
        observed,
        delta_bps: delta,
        reason: "monitor observed a sustained regression for the active workload".to_string(),
        detected_at_unix_ms: Some(now),
    };
    store.optimization.regression_signals.push(signal.clone());
    if store.optimization.regression_signals.len() > 256 {
        store.optimization.regression_signals.remove(0);
    }
    let target = store.optimization.recovery_target();
    let cooldown_active = store.optimization.recovery_cooldown_active(&policy);
    let recent = store
        .optimization
        .recent_recoveries(&active_version, now, policy.observation_window_ms);
    let evaluation = ramforge_runtime::runtime_intel::evaluate_recovery(
        &policy,
        &store.optimization.regression_signals,
        Some(&active_version),
        target.as_ref().map(|(id, _)| id.as_str()),
        cooldown_active,
        recent,
        now,
    );
    let mut journal = ramforge_runtime::runtime_intel::RecoveryJournalRecord {
        schema_version: ramforge_runtime::runtime_intel::OPTIMIZATION_SCHEMA_VERSION,
        recovery_id: format!("recovery-{now}"),
        version_id: Some(active_version.clone()),
        target_version: target.as_ref().map(|(id, _)| id.clone()),
        metric: Some(metric.to_string()),
        severity_bps: evaluation.severity_bps,
        observations: evaluation.observations,
        decision: evaluation.decision,
        reason: evaluation.reason.clone(),
        verified: false,
        observed_config: None,
        session_id: None,
        gep_arbitration: None,
        created_at_unix_ms: Some(now),
    };
    let can_act = matches!(
        evaluation.decision,
        ramforge_runtime::runtime_intel::RecoveryDecision::AutomaticRollback
            | ramforge_runtime::runtime_intel::RecoveryDecision::RequireConfirmation
    ) && confirm;
    if !can_act {
        store.optimization.record_recovery(journal);
        store.save(&performance_profile).map_err(|error| anyhow::anyhow!(error))?;
        println!(
            "Monitor regression: metric={} delta_bps={} decision={} reason={}",
            metric,
            delta,
            evaluation.decision.label(),
            evaluation.reason
        );
        return Ok(());
    }
    let (target_id, target_config) = target.ok_or_else(|| anyhow::anyhow!("no recovery target"))?;
    let per_sequence = summary
        .max_host_reserved_bytes
        .checked_div(active_config.max_active.max(1) as u64)
        .unwrap_or(1)
        .max(1);
    let recovery_changes = runtime_config_changes(&active_config, &target_config);
    let recovery_proposal = ramforge_runtime::runtime_intel::OptimizationProposal {
        schema_version: ramforge_runtime::runtime_intel::OPTIMIZATION_SCHEMA_VERSION,
        proposal_id: format!("recovery-proposal-{target_id}"),
        source: "recovery-policy".to_string(),
        workload_key: monitor_key.clone(),
        base_version: Some(active_version.clone()),
        candidate_id: target_id.clone(),
        candidate_config: target_config.clone(),
        changes: recovery_changes,
        predicted_throughput: Some(ramforge_runtime::runtime_intel::PredictedInterval {
            estimate: recorded_tps,
            lower: None,
            upper: None,
            unit: "tokens/s".to_string(),
        }),
        predicted_ttft: None,
        confidence_bps: 8_000,
        evidence_count: 3,
        quality_required: true,
        quality_ready: true,
        estimated_host_bytes: per_sequence.saturating_mul(target_config.max_active as u64),
        estimated_vram_bytes: 0,
        hard_constraints: Vec::new(),
        soft_objectives: vec!["recovery".to_string()],
        autonomy: policy.autonomy.clone(),
        reversible: true,
        requires_new_session: true,
        rationale: evaluation.reason.clone(),
        created_at_unix_ms: Some(now),
        expires_at_unix_ms: None,
    };
    let recovery_snapshot = ramforge_runtime::runtime_intel::OptimizationArbitrationSnapshot {
        stage: "recovery".to_string(),
        host_budget_bytes: host_budget
            .as_deref()
            .and_then(|value| parse_memory_size(value).ok())
            .unwrap_or(1 << 30),
        host_used_bytes: 0,
        vram_budget_bytes: vram_budget
            .as_deref()
            .and_then(|value| parse_memory_size(value).ok())
            .unwrap_or(0),
        vram_used_bytes: 0,
        per_sequence_kv_bytes: per_sequence,
        batch_transient_bytes: 0,
        current_config: active_config.clone(),
        baseline_tokens_per_second: summary.tokens_per_second_median as u64,
        active_sequences: active_config.max_active as u32,
        promotion_available: true,
        rollback_pending: false,
        quality_ready: true,
        recovery_cooldown: cooldown_active,
        capability_supported: true,
        min_confidence_bps: 0,
    };
    let unified = ramforge_runtime::runtime_intel::UnifiedPlanner::new(
        ramforge_runtime::runtime_intel::CapabilityMatrix::pinned(),
    );
    let arbitration = unified.arbitrate_optimization(&[recovery_proposal], &recovery_snapshot);
    journal.gep_arbitration = Some(arbitration.clone());
    if arbitration.selected.is_none() {
        journal.decision = ramforge_runtime::runtime_intel::RecoveryDecision::Infeasible;
        journal.reason = format!("GEP rejected recovery: {}", arbitration.explanation);
        store.optimization.record_recovery(journal);
        store.save(&performance_profile).map_err(|error| anyhow::anyhow!(error))?;
        return Err(anyhow::anyhow!(
            "GEP rejected automatic recovery: {}",
            arbitration.explanation
        ));
    }
    let guards = ramforge_runtime::runtime_intel::OptimizationGuards {
        min_rollback_interval_ms: cooldown_ms,
        ..ramforge_runtime::runtime_intel::OptimizationGuards::default()
    };
    let record = store
        .optimization
        .prepare_rollback(evaluation.reason.clone(), &guards)
        .map_err(|error| anyhow::anyhow!(error))?;
    let verification = continuous_child_run(
        &model,
        context,
        batch,
        ubatch,
        &device,
        gpu_layers,
        &kv_type_k,
        &kv_type_v,
        &flash_attn,
        ramforge_runtime::runtime_intel::SchedulerPolicy::parse(&target_config.policy)
            .map(|policy| policy.label())
            .unwrap_or("balanced"),
        target_config.max_active,
        32,
        target_config.max_batch_tokens,
        target_config.max_prefill_tokens,
        max_tokens,
        &requests_json,
        host_arg,
        vram_arg,
        &headroom,
    );
    let (verified, observed_config, session) = match verification {
        Ok(report) => {
            let observed = ramforge_runtime::runtime_intel::RuntimeConfigValues::from(
                &ramforge_runtime::runtime_intel::ContinuousConfigSummary::from(&report.config),
            );
            (
                report.state == ramforge_runtime::runtime_intel::ControllerState::Completed,
                Some(observed),
                Some(report.session_id),
            )
        }
        Err(error) => {
            eprintln!("Recovery verification failed: {error}");
            (false, None, None)
        }
    };
    let completed = store
        .optimization
        .complete_rollback(&record.from_version, verified, observed_config, session)
        .map_err(|error| anyhow::anyhow!(error))?;
    journal.verified = completed.verified;
    journal.observed_config = completed.observed_config.clone();
    journal.session_id = completed.session_id.clone();
    journal.decision = if completed.verified {
        ramforge_runtime::runtime_intel::RecoveryDecision::AutomaticRollback
    } else {
        ramforge_runtime::runtime_intel::RecoveryDecision::Infeasible
    };
    journal.reason = if completed.verified {
        evaluation.reason.clone()
    } else {
        "recovery verification failed".to_string()
    };
    store.optimization.record_recovery(journal);
    store.save(&performance_profile).map_err(|error| anyhow::anyhow!(error))?;
    if json {
        println!("{}", serde_json::to_string_pretty(&completed)?);
    } else {
        println!(
            "Monitor recovery: metric={} delta_bps={} decision={} verified={} target={}",
            metric,
            delta,
            evaluation.decision.label(),
            completed.verified,
            target_id
        );
        println!(
            "  observed_config={:?} session={:?}",
            completed.observed_config, completed.session_id
        );
    }
    if !completed.verified {
        return Err(anyhow::anyhow!("automatic recovery was not verified"));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_optimize_rollback(
    model: PathBuf,
    context: u32,
    batch: u32,
    ubatch: u32,
    device: String,
    gpu_layers: u32,
    kv_type_k: String,
    kv_type_v: String,
    flash_attn: String,
    max_tokens: u32,
    requests_json: PathBuf,
    host_budget: Option<String>,
    vram_budget: Option<String>,
    headroom: String,
    performance_profile: PathBuf,
    reason: String,
    min_rollback_interval_ms: u64,
    confirm: bool,
    json: bool,
) -> anyhow::Result<()> {
    if !confirm {
        return Err(anyhow::anyhow!(
            "rollback requires --confirm to authorize a verified rollback"
        ));
    }
    let mut store = ramforge_runtime::PerformanceProfileStore::load(&performance_profile)
        .map_err(|error| anyhow::anyhow!(error))?;
    let guards = ramforge_runtime::runtime_intel::OptimizationGuards {
        min_rollback_interval_ms,
        ..ramforge_runtime::runtime_intel::OptimizationGuards::default()
    };
    let record = store
        .optimization
        .prepare_rollback(reason, &guards)
        .map_err(|error| anyhow::anyhow!(error))?;
    let target = store
        .optimization
        .versions
        .iter()
        .find(|version| version.version_id == record.to_version)
        .map(|version| version.config.clone())
        .ok_or_else(|| anyhow::anyhow!("rollback target config is missing"))?;
    let policy = ramforge_runtime::runtime_intel::SchedulerPolicy::parse(&target.policy)
        .ok_or_else(|| anyhow::anyhow!("rollback target policy is unknown"))?;
    let host_arg = host_budget.as_deref();
    let vram_arg = vram_budget.as_deref();
    let verification = continuous_child_run(
        &model,
        context,
        batch,
        ubatch,
        &device,
        gpu_layers,
        &kv_type_k,
        &kv_type_v,
        &flash_attn,
        policy.label(),
        target.max_active,
        32,
        target.max_batch_tokens,
        target.max_prefill_tokens,
        max_tokens,
        &requests_json,
        host_arg,
        vram_arg,
        &headroom,
    );
    let (verified, observed, session) = match verification {
        Ok(report) => {
            let observed = ramforge_runtime::runtime_intel::RuntimeConfigValues::from(
                &ramforge_runtime::runtime_intel::ContinuousConfigSummary::from(&report.config),
            );
            (
                report.state == ramforge_runtime::runtime_intel::ControllerState::Completed,
                Some(observed),
                Some(report.session_id),
            )
        }
        Err(error) => {
            eprintln!("Rollback verification failed to execute: {error}");
            (false, None, None)
        }
    };
    let completed = store
        .optimization
        .complete_rollback(&record.from_version, verified, observed, session)
        .map_err(|error| anyhow::anyhow!(error))?;
    store
        .save(&performance_profile)
        .map_err(|error| anyhow::anyhow!(error))?;
    if json {
        println!("{}", serde_json::to_string_pretty(&completed)?);
    } else {
        println!(
            "Rollback: {} -> {} state={:?} verified={} reason={}",
            completed.from_version,
            completed.to_version,
            completed.state,
            completed.verified,
            completed.reason
        );
        println!(
            "  observed_config={:?} session={:?}",
            completed.observed_config, completed.session_id
        );
    }
    if !completed.verified {
        return Err(anyhow::anyhow!(
            "rollback was not verified; state is {:?}",
            completed.state
        ));
    }
    Ok(())
}

fn default_supervisor_context() -> u32 { 512 }
fn default_supervisor_batch() -> u32 { 512 }
fn default_supervisor_max_tokens() -> u32 { 8 }
fn default_supervisor_host_bytes() -> u64 { 8 * 1024 * 1024 }
fn default_supervisor_weight() -> u32 { 1 }

fn default_supervisor_execution_kind() -> String {
    "continuous".to_string()
}

#[derive(serde::Deserialize)]
struct SupervisorWorkloadInput {
    workload_id: String,
    #[serde(default = "default_supervisor_execution_kind")]
    execution_kind: String,
    #[serde(default)]
    prompt: Option<String>,
    model_path: String,
    requests_json: String,
    #[serde(default = "default_supervisor_context")]
    context: u32,
    #[serde(default = "default_supervisor_batch")]
    batch: u32,
    #[serde(default = "default_supervisor_batch")]
    ubatch: u32,
    #[serde(default = "default_supervisor_max_tokens")]
    max_tokens: u32,
    #[serde(default)]
    priority: u8,
    #[serde(default = "default_supervisor_weight")]
    weight: u32,
    #[serde(default = "default_supervisor_host_bytes")]
    estimated_host_bytes: u64,
    #[serde(default)]
    estimated_vram_bytes: u64,
    #[serde(default)]
    headroom_bytes: u64,
}

fn load_supervisor_workloads(
    path: &std::path::Path,
) -> anyhow::Result<Vec<ramforge_runtime::runtime_intel::SupervisedWorkload>> {
    let text = std::fs::read_to_string(path)
        .map_err(|error| anyhow::anyhow!("read supervisor workloads: {error}"))?;
    let values: Vec<SupervisorWorkloadInput> =
        serde_json::from_str(&text).map_err(|error| anyhow::anyhow!("parse workloads: {error}"))?;
    let mut workloads = Vec::new();
    for input in values {
        workloads.push(ramforge_runtime::runtime_intel::SupervisedWorkload {
            workload_id: input.workload_id,
            workload_key: None,
            state: ramforge_runtime::runtime_intel::WorkloadState::Registered,
            priority: input.priority,
            weight: input.weight,
            estimated_host_bytes: input.estimated_host_bytes,
            estimated_vram_bytes: input.estimated_vram_bytes,
            execution: Some(ramforge_runtime::runtime_intel::WorkloadExecution {
                execution_kind: input.execution_kind,
                prompt: input.prompt,
                model_path: input.model_path,
                requests_json: input.requests_json,
                context: input.context,
                batch: input.batch,
                ubatch: input.ubatch,
                max_tokens: input.max_tokens,
                headroom_bytes: input.headroom_bytes,
            }),
            served_tokens: 0,
            created_at_unix_ms: None,
            admitted_at_unix_ms: None,
            completed_at_unix_ms: None,
            last_reconciled_unix_ms: None,
            outcome: None,
            error: None,
            recovery_required: false,
            attempts: 0,
            operation_id: None,
            parent_operation_id: None,
            output_exposed: false,
            recovery_decision: None,
            provenance: None,
            parent_result_id: None,
        });
    }
    Ok(workloads)
}

struct SupervisorCliExecutor {
    host_budget: String,
    vram_budget: Option<String>,
    runtime_config: Option<String>,
}

impl ramforge_runtime::runtime_intel::WorkloadExecutor for SupervisorCliExecutor {
    fn execute(
        &mut self,
        workload: &ramforge_runtime::runtime_intel::SupervisedWorkload,
    ) -> Result<ramforge_runtime::runtime_intel::WorkloadExecutionResult, String> {
        let execution = workload
            .execution
            .as_ref()
            .ok_or_else(|| "supervised workload has no execution descriptor".to_string())?;
        let exe = std::env::current_exe().map_err(|error| error.to_string())?;
        if execution.execution_kind == "streaming-overlap" {
            let prompt = execution
                .prompt
                .clone()
                .unwrap_or_else(|| "Hello".to_string());
            let output = std::process::Command::new(&exe)
                .args([
                    "io",
                    "overlap-model",
                    &execution.model_path,
                    "--ram",
                    &self.host_budget,
                    "--prompt",
                    &prompt,
                    "--json",
                ])
                .output()
                .map_err(|error| format!("run supervised streaming workload: {error}"))?;
            if !output.status.success() {
                return Err(format!(
                    "supervised streaming workload failed: {}",
                    String::from_utf8_lossy(&output.stderr)
                ));
            }
            let report: serde_json::Value = serde_json::from_slice(&output.stdout)
                .map_err(|error| format!("parse streaming report: {error}"))?;
            let matched = report
                .get("outputs_match")
                .and_then(|value| value.as_bool())
                .unwrap_or(false);
            let overlapped = report
                .get("overlap_observed")
                .and_then(|value| value.as_bool())
                .unwrap_or(false);
            if !matched || !overlapped {
                return Err(
                    "streaming workload did not prove overlap with equal output".to_string()
                );
            }
            let serial_ns = report
                .get("serial_wall_ns")
                .and_then(|value| value.as_u64())
                .unwrap_or(0);
            let overlapped_ns = report
                .get("overlapped_wall_ns")
                .and_then(|value| value.as_u64())
                .unwrap_or(0);
            return Ok(ramforge_runtime::runtime_intel::WorkloadExecutionResult {
                session_id: Some(format!("streaming-{}", workload.workload_id)),
                state: ramforge_runtime::runtime_intel::WorkloadState::Completed,
                generated_tokens: 1,
                completed: 1,
                failed: 0,
                ledger_active_bytes: 0,
                sequences_remaining: 0,
                detail: format!(
                    "legacy-cpu streaming overlap; serial_ns={serial_ns} overlapped_ns={overlapped_ns}"
                ),
            });
        }
        let mut command = std::process::Command::new(exe);
        command.args([
            "schedule",
            "continuous",
            &execution.model_path,
            "--context",
            &execution.context.to_string(),
            "--batch",
            &execution.batch.to_string(),
            "--ubatch",
            &execution.ubatch.to_string(),
            "--max-active",
            "2",
            "--max-queue",
            "32",
            "--max-prefill-tokens",
            "128",
            "--max-tokens",
            &execution.max_tokens.to_string(),
            "--host-budget",
            &self.host_budget,
            "--headroom",
            &format!(
                "{}",
                if execution.headroom_bytes == 0 {
                    32 * 1024 * 1024
                } else {
                    execution.headroom_bytes
                }
            ),
            "--requests-json",
            &execution.requests_json,
            "--confirm",
            "--json",
        ]);
        if let Some(vram) = self.vram_budget.as_deref() {
            command.args(["--vram-budget", vram]);
        }
        if let Some(config) = self.runtime_config.as_deref() {
            command.args(["--runtime-config", config]);
        }
        let output = command
            .output()
            .map_err(|error| format!("run supervised workload: {error}"))?;
        if !output.status.success() {
            return Err(format!(
                "supervised workload failed: {}",
                String::from_utf8_lossy(&output.stderr)
            ));
        }
        let report: ramforge_runtime::runtime_intel::ContinuousSessionReport =
            serde_json::from_slice(&output.stdout)
                .map_err(|error| format!("parse supervised report: {error}"))?;
        let state = match report.state {
            ramforge_runtime::runtime_intel::ControllerState::Completed => {
                ramforge_runtime::runtime_intel::WorkloadState::Completed
            }
            ramforge_runtime::runtime_intel::ControllerState::Cancelled => {
                ramforge_runtime::runtime_intel::WorkloadState::Cancelled
            }
            ramforge_runtime::runtime_intel::ControllerState::Failed
            | ramforge_runtime::runtime_intel::ControllerState::Rejected => {
                ramforge_runtime::runtime_intel::WorkloadState::Failed
            }
            _ => ramforge_runtime::runtime_intel::WorkloadState::RecoveryRequired,
        };
        Ok(ramforge_runtime::runtime_intel::WorkloadExecutionResult {
            session_id: Some(report.session_id),
            state,
            generated_tokens: report.totals.generated_tokens,
            completed: report.totals.completed,
            failed: report.totals.failed,
            ledger_active_bytes: report.reconciliation.ledger_active_bytes,
            sequences_remaining: report.reconciliation.sequences_remaining as u64,
            detail: report.reconciliation.status,
        })
    }
}

fn supervisor_policy(
    host_budget: u64,
    vram_budget: u64,
    max_active: usize,
) -> ramforge_runtime::runtime_intel::SupervisorPolicy {
    ramforge_runtime::runtime_intel::SupervisorPolicy {
        host_budget_bytes: host_budget,
        vram_budget_bytes: vram_budget,
        max_active_workloads: max_active,
        ..ramforge_runtime::runtime_intel::SupervisorPolicy::default()
    }
}

fn run_supervisor(command: SupervisorCommands) -> anyhow::Result<()> {
    match command {
        SupervisorCommands::Status {
            state,
            journal,
            limit,
            json,
        } => {
            let snapshot = ramforge_runtime::runtime_intel::load_snapshot(&state)
                .map_err(|error| anyhow::anyhow!(error))?
                .ok_or_else(|| anyhow::anyhow!("supervisor snapshot does not exist"))?;
            let journal = ramforge_runtime::runtime_intel::DurableJournal::open(
                &journal,
                ramforge_runtime::runtime_intel::DEFAULT_JOURNAL_CAPACITY,
            )
            .map_err(|error| anyhow::anyhow!(error))?;
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "snapshot": snapshot,
                        "journal_health": journal.health(),
                        "recent_journal": journal.records().iter().rev().take(limit).collect::<Vec<_>>(),
                    }))?
                );
            } else {
                println!(
                    "Supervisor: id={} state={} clean_shutdown={} workloads={} pending_recovery={}",
                    snapshot.supervisor_id,
                    snapshot.state.label(),
                    snapshot.clean_shutdown,
                    snapshot.workloads.len(),
                    snapshot.pending_recovery.len()
                );
                println!(
                    "  journal: records={} retained={} last_sequence={} corrupt={} trailing={} duplicates={} out_of_order={}",
                    journal.health().records,
                    journal.health().retained,
                    journal.health().last_sequence,
                    journal.health().corrupt_records,
                    journal.health().trailing_incomplete,
                    journal.health().duplicate_records,
                    journal.health().out_of_order_records
                );
                if let Some(gep) = &snapshot.last_gep_decision {
                    println!(
                        "  last GEP decision: id={} selected={:?} feasible={} abstained={} planning_ns={} committed_unchanged={}",
                        gep.arbitration_id,
                        gep.selected,
                        gep.feasible,
                        gep.abstained,
                        gep.planning_ns,
                        gep.committed_operations_unchanged
                    );
                    for decision in &gep.decisions {
                        println!(
                            "    gep workload={} verdict={:?} fair_score={} reason={}",
                            decision.workload_id, decision.verdict, decision.fair_score, decision.reason
                        );
                    }
                }
                for workload in &snapshot.workloads {
                    println!(
                        "  workload={} state={} priority={} weight={} served_tokens={} error={:?}",
                        workload.workload_id,
                        workload.state.label(),
                        workload.priority,
                        workload.weight,
                        workload.served_tokens,
                        workload.error
                    );
                }
                for record in journal.records().iter().rev().take(limit) {
                    println!(
                        "  journal seq={} kind={:?} workload={:?} outcome={:?}",
                        record.sequence, record.kind, record.workload_id, record.outcome
                    );
                }
            }
            Ok(())
        }
        SupervisorCommands::Run {
            state,
            journal,
            workloads,
            host_budget,
            vram_budget,
            runtime_config,
            max_active,
            ticks,
            skip_register,
            execute,
            confirm,
            json,
        } => {
            if execute && !confirm {
                return Err(anyhow::anyhow!(
                    "supervisor run --execute requires --confirm"
                ));
            }
            let host = parse_memory_size(&host_budget)
                .map_err(|error| anyhow::anyhow!("invalid --host-budget: {error}"))?;
            let vram = if vram_budget.trim() == "0" {
                0
            } else {
                parse_memory_size(&vram_budget)
                    .map_err(|error| anyhow::anyhow!("invalid --vram-budget: {error}"))?
            };
            let policy = supervisor_policy(host, vram, max_active);
            let mut supervisor = ramforge_runtime::runtime_intel::RuntimeSupervisor::start(
                &state,
                &journal,
                policy,
                ramforge_runtime::runtime_intel::DEFAULT_JOURNAL_CAPACITY,
            )
            .map_err(|error| anyhow::anyhow!(error))?;
            if !skip_register {
            let workloads = load_supervisor_workloads(&workloads)?;
            supervisor
                .register_workloads(workloads)
                .map_err(|error| anyhow::anyhow!(error))?;
            }
            let mut executor = SupervisorCliExecutor {
                host_budget: format!("{host}"),
                vram_budget: if vram > 0 { Some(format!("{vram}")) } else { None },
                runtime_config: runtime_config
                    .as_ref()
                    .map(|path| path.to_string_lossy().to_string()),
            };
            let mut tick_reports = Vec::new();
            for _ in 0..ticks {
                let tick = supervisor
                    .tick(if execute { Some(&mut executor) } else { None })
                    .map_err(|error| anyhow::anyhow!(error))?;
                tick_reports.push(tick);
            }
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "snapshot": supervisor.snapshot(),
                        "ticks": tick_reports,
                    }))?
                );
            } else {
                println!(
                    "Supervisor run: id={} state={} workloads={}",
                    supervisor.snapshot().supervisor_id,
                    supervisor.snapshot().state.label(),
                    supervisor.snapshot().workloads.len()
                );
                for tick in &tick_reports {
                    println!(
                        "  tick: gep_selected={:?} gep_planning_ns={} admitted={:?} deferred={:?} completed={:?} failed={:?} remaining={} seq={}",
                        tick.gep_selected,
                        tick.gep_planning_ns,
                        tick.admitted,
                        tick.deferred,
                        tick.completed,
                        tick.failed,
                        tick.remaining,
                        tick.journal_sequence
                    );
                }
            }
            Ok(())
        }
        SupervisorCommands::Shutdown {
            state,
            journal,
            confirm,
            json,
        } => {
            if !confirm {
                return Err(anyhow::anyhow!("supervisor shutdown requires --confirm"));
            }
            let mut supervisor = ramforge_runtime::runtime_intel::RuntimeSupervisor::load(
                &state,
                &journal,
                ramforge_runtime::runtime_intel::DEFAULT_JOURNAL_CAPACITY,
            )
            .map_err(|error| anyhow::anyhow!(error))?;
            supervisor
                .shutdown(true)
                .map_err(|error| anyhow::anyhow!(error))?;
            if json {
                println!("{}", serde_json::to_string_pretty(supervisor.snapshot())?);
            } else {
                println!(
                    "Supervisor shutdown: id={} state={} clean_shutdown={}",
                    supervisor.snapshot().supervisor_id,
                    supervisor.snapshot().state.label(),
                    supervisor.snapshot().clean_shutdown
                );
            }
            Ok(())
        }
        SupervisorCommands::Recover {
            state,
            journal,
            json,
        } => {
            let report = ramforge_runtime::runtime_intel::RuntimeSupervisor::recover(
                &state,
                &journal,
                ramforge_runtime::runtime_intel::DEFAULT_JOURNAL_CAPACITY,
            )
            .map_err(|error| anyhow::anyhow!(error))?;
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "Supervisor recovery: id={} interrupted={} state={} replayed={} recovery_required={:?}",
                    report.supervisor_id,
                    report.interrupted,
                    report.state.label(),
                    report.replayed_operations,
                    report.recovery_required
                );
                for classification in &report.classifications {
                    println!(
                        "  workload={} previous={} classification={} terminal={:?} replayed={}",
                        classification.workload_id,
                        classification.previous_state.label(),
                        classification.classification,
                        classification.terminal_state,
                        classification.replayed
                    );
                }
            }
            Ok(())
        }
        SupervisorCommands::Journal {
            journal,
            limit,
            json,
        } => {
            let journal = ramforge_runtime::runtime_intel::DurableJournal::open(
                &journal,
                ramforge_runtime::runtime_intel::DEFAULT_JOURNAL_CAPACITY,
            )
            .map_err(|error| anyhow::anyhow!(error))?;
            let records = journal.records().iter().rev().take(limit).collect::<Vec<_>>();
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "health": journal.health(),
                        "records": records,
                    }))?
                );
            } else {
                println!(
                    "Journal: records={} retained={} last_sequence={} corrupt={} trailing={} duplicates={} out_of_order={}",
                    journal.health().records,
                    journal.health().retained,
                    journal.health().last_sequence,
                    journal.health().corrupt_records,
                    journal.health().trailing_incomplete,
                    journal.health().duplicate_records,
                    journal.health().out_of_order_records
                );
                for record in records {
                    println!(
                        "  seq={} kind={:?} workload={:?} outcome={:?} detail={:?}",
                        record.sequence, record.kind, record.workload_id, record.outcome, record.detail
                    );
                }
            }
            Ok(())
        }
        SupervisorCommands::Workloads { state, json } => {
            let snapshot = ramforge_runtime::runtime_intel::load_snapshot(&state)
                .map_err(|error| anyhow::anyhow!(error))?
                .ok_or_else(|| anyhow::anyhow!("supervisor snapshot does not exist"))?;
            if json {
                println!("{}", serde_json::to_string_pretty(&snapshot.workloads)?);
            } else {
                for workload in &snapshot.workloads {
                    println!(
                        "workload={} state={} priority={} weight={} served_tokens={} admitted={:?} completed={:?} recovery_required={}",
                        workload.workload_id,
                        workload.state.label(),
                        workload.priority,
                        workload.weight,
                        workload.served_tokens,
                        workload.admitted_at_unix_ms,
                        workload.completed_at_unix_ms,
                        workload.recovery_required
                    );
                }
            }
            Ok(())
        }
        SupervisorCommands::FaultInject {
            state,
            journal,
            workloads,
            host_budget,
            max_active,
            window,
            seed,
            confirm,
            json,
        } => {
            if !confirm {
                return Err(anyhow::anyhow!("fault-inject requires --confirm"));
            }
            const WINDOWS: [&str; 25] = [
                "before-intent",
                "after-admission",
                "after-intent",
                "after-execution",
                "after-completion",
                "after-snapshot",
                "snapshot-after-generation",
                "snapshot-after-manifest",
                "snapshot-after-primary",
                "compaction-before-temp",
                "compaction-after-temp-sync",
                "compaction-after-rename",
                "compaction-after-directory-sync",
                "journal-before-append",
                "journal-after-append",
                "journal-after-sync",
                "generation-before-rename",
                "manifest-before-rename",
                "manifest-after-rename",
                "manifest-after-dir-sync",
                "primary-after-dir-sync",
                "lock-release-before-unlink",
                "lock-release-after-unlink",
                "recovery-before-save",
                "recovery-after-save",
            ];
            let target = if window == "random" {
                let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                state ^= state >> 33;
                let index = (state as usize) % WINDOWS.len();
                WINDOWS[index].to_string()
            } else {
                window.clone()
            };
            if !WINDOWS.contains(&target.as_str()) {
                return Err(anyhow::anyhow!("unknown fault window {target:?}"));
            }
            let host = parse_memory_size(&host_budget)
                .map_err(|error| anyhow::anyhow!("invalid --host-budget: {error}"))?;
            let mut supervisor = ramforge_runtime::runtime_intel::RuntimeSupervisor::start(
                &state,
                &journal,
                supervisor_policy(host, 0, max_active),
                ramforge_runtime::runtime_intel::DEFAULT_JOURNAL_CAPACITY,
            )
            .map_err(|error| anyhow::anyhow!(error))?;
            supervisor
                .register_workloads(load_supervisor_workloads(&workloads)?)
                .map_err(|error| anyhow::anyhow!(error))?;
            let fault_metadata = serde_json::json!({
                "seed": seed,
                "requested_window": window,
                "selected_window": target,
                "pid": std::process::id(),
                "at_unix_ms": ramforge_runtime::profiling::now_unix_ms(),
            });
            let fault_path = std::path::PathBuf::from(format!(
                "{}.fault.json",
                state.to_string_lossy()
            ));
            std::fs::write(&fault_path, serde_json::to_vec_pretty(&fault_metadata)?)?;
            if target.starts_with("recovery-") {
                supervisor.release_lock_with_hook(&mut |_| {});
                drop(supervisor);
                let mut hit = false;
                let mut hook = |phase: &str| {
                    if phase == target {
                        hit = true;
                        std::process::exit(137);
                    }
                };
                let _ = ramforge_runtime::runtime_intel::RuntimeSupervisor::recover_with_hook(
                    &state,
                    &journal,
                    ramforge_runtime::runtime_intel::DEFAULT_JOURNAL_CAPACITY,
                    &mut hook,
                )
                .map_err(|error| anyhow::anyhow!(error))?;
                if json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&serde_json::json!({
                            "fault": fault_metadata,
                            "hit": hit,
                        }))?
                    );
                }
                return Ok(());
            }
            if target.starts_with("lock-release-") {
                let mut hit = false;
                let mut hook = |phase: &str| {
                    if phase == target {
                        hit = true;
                        std::process::exit(137);
                    }
                };
                supervisor.release_lock_with_hook(&mut hook);
                if json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&serde_json::json!({
                            "fault": fault_metadata,
                            "hit": hit,
                        }))?
                    );
                }
                return Ok(());
            }
            if target.starts_with("journal-") {
                let mut hit = false;
                let mut hook = |phase: &str| {
                    if phase == target {
                        hit = true;
                        std::process::exit(137);
                    }
                };
                supervisor
                    .journal_heartbeat_with_hook(&mut hook)
                    .map_err(|error| anyhow::anyhow!(error))?;
                if json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&serde_json::json!({
                            "fault": fault_metadata,
                            "hit": hit,
                        }))?
                    );
                }
                return Ok(());
            }
            if target.starts_with("compaction-") {
                let mut hit = false;
                let safe_sequence = supervisor.snapshot().sequence;
                let mut hook = |phase: &str| {
                    if phase == target {
                        hit = true;
                        std::process::exit(137);
                    }
                };
                let dropped = supervisor
                    .compact_journal_with_hook(safe_sequence, &mut hook)
                    .map_err(|error| anyhow::anyhow!(error))?;
                if json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&serde_json::json!({
                            "fault": fault_metadata,
                            "safe_sequence": safe_sequence,
                            "dropped": dropped,
                            "hit": hit,
                        }))?
                    );
                }
                return Ok(());
            }
            if target.starts_with("snapshot-")
                || target.starts_with("generation-")
                || target.starts_with("manifest-")
                || target.starts_with("primary-")
            {
                let mut hit = false;
                let mut hook = |phase: &str| {
                    if phase == target {
                        hit = true;
                        std::process::exit(137);
                    }
                };
                ramforge_runtime::runtime_intel::save_snapshot_with_hook(
                    &state,
                    supervisor.snapshot(),
                    &mut hook,
                )
                .map_err(|error| anyhow::anyhow!(error))?;
                if json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&serde_json::json!({
                            "fault": fault_metadata,
                            "hit": hit,
                        }))?
                    );
                }
                return Ok(());
            }
            let mut executor = SupervisorCliExecutor {
                host_budget: format!("{host}"),
                vram_budget: None,
                runtime_config: None,
            };
            let mut hit = false;
            let mut hook = |phase: &str| {
                if phase == target {
                    hit = true;
                    std::process::exit(137);
                }
            };
            let tick = supervisor
                .tick_with_hook(Some(&mut executor), &mut hook)
                .map_err(|error| anyhow::anyhow!(error))?;
            if json {
                println!("{}", serde_json::to_string_pretty(&tick)?);
            } else {
                println!(
                    "Fault injection window {target} was not reached; tick={:?}",
                    tick
                );
            }
            let _ = hit;
            Ok(())
        }
        SupervisorCommands::RecoveryAuthorize {
            state,
            journal,
            workload,
            mode,
            authorization,
            confirm,
            json,
        } => {
            if !confirm {
                return Err(anyhow::anyhow!("recovery-authorize requires --confirm"));
            }
            let mode = match mode.as_str() {
                "inspect" => ramforge_runtime::runtime_intel::RecoveryMode::Inspect,
                "resume" => ramforge_runtime::runtime_intel::RecoveryMode::Resume,
                "restart" | "restart-from-beginning" => {
                    ramforge_runtime::runtime_intel::RecoveryMode::RestartFromBeginning
                }
                "abandon" => ramforge_runtime::runtime_intel::RecoveryMode::Abandon,
                "require-intervention" | "intervene" => {
                    ramforge_runtime::runtime_intel::RecoveryMode::RequireIntervention
                }
                other => return Err(anyhow::anyhow!("unknown recovery mode {other:?}")),
            };
            let mut supervisor = ramforge_runtime::runtime_intel::RuntimeSupervisor::load(
                &state,
                &journal,
                ramforge_runtime::runtime_intel::DEFAULT_JOURNAL_CAPACITY,
            )
            .map_err(|error| anyhow::anyhow!(error))?;
            let result = supervisor
                .authorize_recovery(&workload, mode, &authorization)
                .map_err(|error| anyhow::anyhow!(error))?;
            if json {
                println!("{}", serde_json::to_string_pretty(&result)?);
            } else {
                println!(
                    "Recovery authorization: workload={} mode={} applied={} attempts={} operation={:?} reason={}",
                    result.workload_id,
                    result.mode.label(),
                    result.applied,
                    result.attempts,
                    result.operation_id,
                    result.reason
                );
            }
            Ok(())
        }
        SupervisorCommands::Operations { journal, json } => {
            let journal_path = journal.clone();
            let journal = ramforge_runtime::runtime_intel::DurableJournal::open(
                &journal_path,
                ramforge_runtime::runtime_intel::DEFAULT_JOURNAL_CAPACITY,
            )
            .map_err(|error| anyhow::anyhow!(error))?;
            let started = std::time::Instant::now();
            let (snapshot, snapshot_error) =
                match ramforge_runtime::runtime_intel::load_registry_snapshot(&journal_path) {
                    Ok(snapshot) => (snapshot, None),
                    Err(error) => (None, Some(error)),
                };
            let registry = ramforge_runtime::runtime_intel::GlobalOperationRegistry::from_snapshot_and_journal(
                snapshot.as_ref(),
                journal.records(),
            );
            let reconstruction_ns = started.elapsed().as_nanos() as u64;
            let problems = registry.verify();
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "operations": registry.operations.values().collect::<Vec<_>>(),
                        "active": registry.active(),
                        "problems": problems,
                        "snapshot_sequence": snapshot.as_ref().map(|snapshot| snapshot.journal_sequence),
                        "snapshot_generation": snapshot.as_ref().map(|snapshot| snapshot.generation),
                        "snapshot_previous_generation": snapshot.as_ref().and_then(|snapshot| snapshot.previous_generation),
                        "journal_sequence": journal.last_sequence(),
                        "replayed_records": journal.records().iter().filter(|record| snapshot.as_ref().map(|snapshot| record.sequence > snapshot.journal_sequence).unwrap_or(true)).count(),
                        "reconstruction_ns": reconstruction_ns,
                        "snapshot_error": snapshot_error,
                    }))?
                );
            } else {
                for operation in registry.operations.values() {
                    println!(
                        "operation={} kind={:?} state={} decision={:?} workload={} updated_seq={}",
                        operation.operation_id,
                        operation.kind,
                        operation.state.label(),
                        operation.decision,
                        operation.workload_id,
                        operation.updated_sequence
                    );
                }
                println!("registry problems: {:?}", problems);
            }
            if !problems.is_empty() {
                return Err(anyhow::anyhow!("operation registry is inconsistent"));
            }
            Ok(())
        }
        SupervisorCommands::AdaptationCheck { file, json } => {
            #[derive(serde::Deserialize)]
            struct Input {
                candidates: Vec<ramforge_runtime::runtime_intel::AdaptationCandidate>,
                snapshot: ramforge_runtime::runtime_intel::AdaptationSnapshot,
            }
            let text = std::fs::read_to_string(&file)
                .map_err(|error| anyhow::anyhow!("read adaptation input: {error}"))?;
            let input: Input = serde_json::from_str(&text)
                .map_err(|error| anyhow::anyhow!("parse adaptation input: {error}"))?;
            let arbitration = ramforge_runtime::runtime_intel::arbitrate_adaptations(
                &input.candidates,
                &input.snapshot,
            );
            if json {
                println!("{}", serde_json::to_string_pretty(&arbitration)?);
            } else {
                println!(
                    "adaptation arbitration: selected={:?} rejected={:?} conflicts={} feasible={} planning_ns={}",
                    arbitration.selected,
                    arbitration.rejected,
                    arbitration.conflicts.len(),
                    arbitration.feasible,
                    arbitration.planning_ns
                );
            }
            Ok(())
        }
        SupervisorCommands::OperationsSnapshot {
            journal,
            fault_window,
            json,
        } => {
            let journal_path = journal.clone();
            let journal = ramforge_runtime::runtime_intel::DurableJournal::open(
                &journal_path,
                ramforge_runtime::runtime_intel::DEFAULT_JOURNAL_CAPACITY,
            )
            .map_err(|error| anyhow::anyhow!(error))?;
            let registry = ramforge_runtime::runtime_intel::GlobalOperationRegistry::from_journal(
                journal.records(),
            );
            let problems = registry.verify();
            if !problems.is_empty() {
                return Err(anyhow::anyhow!(
                    "operation registry is inconsistent: {problems:?}"
                ));
            }
            let mut hit = false;
            let target = fault_window.clone();
            let mut hook = |phase: &str| {
                if target.as_deref() == Some(phase) {
                    hit = true;
                    std::process::exit(137);
                }
            };
            let snapshot = ramforge_runtime::runtime_intel::save_registry_snapshot_with_hook(
                &journal_path,
                &registry,
                journal.last_sequence(),
                &mut hook,
            )
            .map_err(|error| anyhow::anyhow!(error))?;
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "schema_version": snapshot.schema_version,
                        "generation": snapshot.generation,
                        "previous_generation": snapshot.previous_generation,
                        "journal_sequence": snapshot.journal_sequence,
                        "operations": snapshot.operations.len(),
                        "checksum": snapshot.checksum,
                        "hit": hit,
                    }))?
                );
            } else {
                println!(
                    "operations snapshot: sequence={} operations={} checksum={}",
                    snapshot.journal_sequence,
                    snapshot.operations.len(),
                    snapshot.checksum
                );
            }
            Ok(())
        }
        SupervisorCommands::OperationInspect {
            journal,
            operation,
            json,
        } => {
            let journal_path = journal.clone();
            let journal = ramforge_runtime::runtime_intel::DurableJournal::open(
                &journal_path,
                ramforge_runtime::runtime_intel::DEFAULT_JOURNAL_CAPACITY,
            )
            .map_err(|error| anyhow::anyhow!(error))?;
            let snapshot = ramforge_runtime::runtime_intel::load_registry_snapshot(&journal_path)
                .map_err(|error| anyhow::anyhow!(error))?;
            let registry = ramforge_runtime::runtime_intel::GlobalOperationRegistry::from_snapshot_and_journal(
                snapshot.as_ref(),
                journal.records(),
            );
            let record = registry
                .get(&operation)
                .ok_or_else(|| anyhow::anyhow!("operation {operation} not found"))?;
            let problems = registry.verify();
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "operation": record,
                        "problems": problems,
                    }))?
                );
            } else {
                println!(
                    "operation={} kind={:?} state={} decision={:?} authorization={:?} created_seq={} updated_seq={} detail={:?}",
                    record.operation_id,
                    record.kind,
                    record.state.label(),
                    record.decision,
                    record.authorization,
                    record.created_sequence,
                    record.updated_sequence,
                    record.detail
                );
            }
            Ok(())
        }
        SupervisorCommands::JournalVerify { journal, json } => {
            let journal = ramforge_runtime::runtime_intel::DurableJournal::open(
                &journal,
                ramforge_runtime::runtime_intel::DEFAULT_JOURNAL_CAPACITY,
            )
            .map_err(|error| anyhow::anyhow!(error))?;
            let health = journal.health();
            if json {
                println!("{}", serde_json::to_string_pretty(&health)?);
            } else {
                println!(
                    "journal verify: records={} retained={} last_sequence={} corrupt={} trailing={} duplicates={} out_of_order={}",
                    health.records,
                    health.retained,
                    health.last_sequence,
                    health.corrupt_records,
                    health.trailing_incomplete,
                    health.duplicate_records,
                    health.out_of_order_records
                );
            }
            if health.degraded() {
                return Err(anyhow::anyhow!("journal is degraded"));
            }
            Ok(())
        }
        SupervisorCommands::JournalLock { journal, json } => {
            let status = ramforge_runtime::runtime_intel::JournalLock::status(&journal)
                .map_err(|error| anyhow::anyhow!(error))?;
            if json {
                println!("{}", serde_json::to_string_pretty(&status)?);
            } else if let Some(status) = &status {
                println!(
                    "journal lock: path={} pid={} acquired_at_ms={} stale={}",
                    status.path, status.pid, status.acquired_at_unix_ms, status.stale
                );
            } else {
                println!("journal lock: unlocked");
            }
            Ok(())
        }
        SupervisorCommands::JournalCompact {
            state,
            journal,
            confirm,
            json,
        } => {
            if !confirm {
                return Err(anyhow::anyhow!("journal-compact requires --confirm"));
            }
            let snapshot = ramforge_runtime::runtime_intel::load_snapshot(&state)
                .map_err(|error| anyhow::anyhow!(error))?
                .ok_or_else(|| anyhow::anyhow!("supervisor snapshot does not exist"))?;
            let lock =
                ramforge_runtime::runtime_intel::JournalLock::acquire(&journal, 2_000, 600_000)
                    .map_err(|error| anyhow::anyhow!(error))?;
            let mut journal = ramforge_runtime::runtime_intel::DurableJournal::open(
                &journal,
                ramforge_runtime::runtime_intel::DEFAULT_JOURNAL_CAPACITY,
            )
            .map_err(|error| anyhow::anyhow!(error))?;
            let safe_sequence = snapshot.sequence.saturating_sub(64);
            let dropped = journal
                .compact_to(safe_sequence)
                .map_err(|error| anyhow::anyhow!(error))?;
            drop(lock);
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "dropped": dropped,
                        "safe_sequence": safe_sequence,
                        "retained": journal.health().retained,
                    }))?
                );
            } else {
                println!(
                    "journal compact: dropped={dropped} safe_sequence={safe_sequence} retained={}",
                    journal.health().retained
                );
            }
            Ok(())
        }
        SupervisorCommands::Compatibility {
            source,
            target,
            evidence,
            json,
        } => {
            let read = |path: &std::path::Path| -> anyhow::Result<
                ramforge_runtime::runtime_intel::ContinuousWorkloadKey,
            > {
                let text = std::fs::read_to_string(path)
                    .map_err(|error| anyhow::anyhow!("read workload key: {error}"))?;
                serde_json::from_str(&text)
                    .map_err(|error| anyhow::anyhow!("parse workload key: {error}"))
            };
            let source = read(&source)?;
            let target = read(&target)?;
            let compatibility = ramforge_runtime::runtime_intel::classify_workload_compatibility(
                &source, &target, evidence,
            );
            if json {
                println!("{}", serde_json::to_string_pretty(&compatibility)?);
            } else {
                println!(
                    "compatibility: class={} similarity_bps={} evidence={} transfer_allowed={} matched={:?} mismatched={:?}",
                    compatibility.class.label(),
                    compatibility.similarity_bps,
                    compatibility.evidence_count,
                    compatibility.transfer_allowed(),
                    compatibility.matched,
                    compatibility.mismatched
                );
            }
            Ok(())
        }
        SupervisorCommands::Snapshot { state, json } => {
            let manifest = ramforge_runtime::runtime_intel::load_snapshot_manifest(&state)
                .map_err(|error| anyhow::anyhow!(error))?;
            let generations = ramforge_runtime::runtime_intel::snapshot_generations(&state)
                .map_err(|error| anyhow::anyhow!(error))?;
            let loaded = ramforge_runtime::runtime_intel::load_snapshot(&state)
                .map_err(|error| anyhow::anyhow!(error))?;
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "manifest": manifest,
                        "generations": generations,
                        "primary_exists": state.exists(),
                        "loaded_generation": loaded.as_ref().map(|snapshot| snapshot.generation),
                        "loaded_sequence": loaded.as_ref().map(|snapshot| snapshot.sequence),
                    }))?
                );
            } else {
                match &manifest {
                    Some(manifest) => println!(
                        "snapshot: generation={} sequence={} previous={:?} checksum={} bytes={} generations={:?}",
                        manifest.generation,
                        manifest.sequence,
                        manifest.previous_generation,
                        manifest.checksum,
                        manifest.bytes,
                        generations
                    ),
                    None => println!(
                        "snapshot: no manifest (legacy primary={} generations={:?})",
                        state.exists(),
                        generations
                    ),
                }
            }
            Ok(())
        }
        SupervisorCommands::Health {
            state,
            journal,
            json,
        } => {
            let snapshot = ramforge_runtime::runtime_intel::load_snapshot(&state)
                .map_err(|error| anyhow::anyhow!(error))?
                .ok_or_else(|| anyhow::anyhow!("supervisor snapshot does not exist"))?;
            let journal = ramforge_runtime::runtime_intel::DurableJournal::open(
                &journal,
                ramforge_runtime::runtime_intel::DEFAULT_JOURNAL_CAPACITY,
            )
            .map_err(|error| anyhow::anyhow!(error))?;
            let report = ramforge_runtime::runtime_intel::supervisor_health(
                &snapshot,
                &journal.health(),
            );
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "health: healthy={} state={} journal_degraded={} recovery={} resource={} planner_abstained={} active={} queued={} host={}/{} reasons={:?}",
                    report.healthy,
                    report.state.label(),
                    report.journal_degraded,
                    report.recovery_required,
                    report.resource_constrained,
                    report.planner_abstained,
                    report.active_workloads,
                    report.queued_workloads,
                    report.reserved_host_bytes,
                    report.host_budget_bytes,
                    report.reasons
                );
            }
            Ok(())
        }
        SupervisorCommands::Provenance { state, json } => {
            let snapshot = ramforge_runtime::runtime_intel::load_snapshot(&state)
                .map_err(|error| anyhow::anyhow!(error))?
                .ok_or_else(|| anyhow::anyhow!("supervisor snapshot does not exist"))?;
            let provenance = snapshot
                .workloads
                .iter()
                .map(|workload| {
                    serde_json::json!({
                        "workload_id": workload.workload_id,
                        "state": workload.state.label(),
                        "operation_id": workload.operation_id,
                        "parent_operation_id": workload.parent_operation_id,
                        "parent_result_id": workload.parent_result_id,
                        "provenance": workload.provenance,
                    })
                })
                .collect::<Vec<_>>();
            if json {
                println!("{}", serde_json::to_string_pretty(&provenance)?);
            } else {
                for entry in &provenance {
                    println!("workload={} state={} provenance={}", entry["workload_id"], entry["state"], entry["provenance"]);
                }
            }
            Ok(())
        }
        SupervisorCommands::OutputExpose {
            state,
            journal,
            workload,
            tokens,
            confirm,
            json,
        } => {
            if !confirm {
                return Err(anyhow::anyhow!("output-expose requires --confirm"));
            }
            let snapshot = ramforge_runtime::runtime_intel::load_snapshot(&state)
                .map_err(|error| anyhow::anyhow!(error))?
                .ok_or_else(|| anyhow::anyhow!("supervisor snapshot does not exist"))?;
            let _ = snapshot;
            let mut supervisor = ramforge_runtime::runtime_intel::RuntimeSupervisor::load(
                &state,
                &journal,
                ramforge_runtime::runtime_intel::DEFAULT_JOURNAL_CAPACITY,
            )
            .map_err(|error| anyhow::anyhow!(error))?;
            let provenance = supervisor
                .record_output_exposure(&workload, tokens)
                .map_err(|error| anyhow::anyhow!(error))?;
            if json {
                println!("{}", serde_json::to_string_pretty(&provenance)?);
            } else {
                println!(
                    "output exposed: workload={} result={} exposed={}/{} state={}",
                    workload,
                    provenance.result_id,
                    provenance.exposed_tokens,
                    provenance.persisted_tokens,
                    provenance.output_state.label()
                );
            }
            Ok(())
        }
        SupervisorCommands::OutputAck {
            state,
            journal,
            workload,
            confirm,
            json,
        } => {
            if !confirm {
                return Err(anyhow::anyhow!("output-ack requires --confirm"));
            }
            let snapshot = ramforge_runtime::runtime_intel::load_snapshot(&state)
                .map_err(|error| anyhow::anyhow!(error))?
                .ok_or_else(|| anyhow::anyhow!("supervisor snapshot does not exist"))?;
            let _ = snapshot;
            let mut supervisor = ramforge_runtime::runtime_intel::RuntimeSupervisor::load(
                &state,
                &journal,
                ramforge_runtime::runtime_intel::DEFAULT_JOURNAL_CAPACITY,
            )
            .map_err(|error| anyhow::anyhow!(error))?;
            let provenance = supervisor
                .acknowledge_output(&workload)
                .map_err(|error| anyhow::anyhow!(error))?;
            if json {
                println!("{}", serde_json::to_string_pretty(&provenance)?);
            } else {
                println!(
                    "output acknowledged: workload={} result={} acknowledged={} state={}",
                    workload,
                    provenance.result_id,
                    provenance.acknowledged_tokens,
                    provenance.output_state.label()
                );
            }
            Ok(())
        }
        SupervisorCommands::Fairness { state, json } => {
            let snapshot = ramforge_runtime::runtime_intel::load_snapshot(&state)
                .map_err(|error| anyhow::anyhow!(error))?
                .ok_or_else(|| anyhow::anyhow!("supervisor snapshot does not exist"))?;
            let total = snapshot
                .workloads
                .iter()
                .map(|workload| u128::from(workload.served_tokens))
                .sum::<u128>();
            let shares = snapshot
                .workloads
                .iter()
                .map(|workload| {
                    let share_bps = u128::from(workload.served_tokens)
                        .saturating_mul(10_000)
                        .checked_div(total)
                        .unwrap_or(0)
                        .min(u128::from(u32::MAX)) as u32;
                    serde_json::json!({
                        "workload_id": workload.workload_id,
                        "priority": workload.priority,
                        "weight": workload.weight,
                        "served_tokens": workload.served_tokens,
                        "share_bps": share_bps,
                    })
                })
                .collect::<Vec<_>>();
            if json {
                println!("{}", serde_json::to_string_pretty(&shares)?);
            } else {
                for share in &shares {
                    println!(
                        "workload={} priority={} weight={} served={} share_bps={}",
                        share["workload_id"],
                        share["priority"],
                        share["weight"],
                        share["served_tokens"],
                        share["share_bps"]
                    );
                }
            }
            Ok(())
        }
    }
}

fn run_optimize(command: OptimizeCommands) -> anyhow::Result<()> {
    match command {
        OptimizeCommands::Bundle {
            file,
            config,
            journal,
            host_budget,
            vram_budget,
            host_used,
            vram_used,
            decode_latency_degraded,
            fail_after_apply,
            confirm,
            json,
        } => {
            if !confirm {
                return Err(anyhow::anyhow!("optimize bundle requires --confirm"));
            }
            let text = std::fs::read_to_string(&file)
                .map_err(|error| anyhow::anyhow!("read adaptation bundle: {error}"))?;
            let bundle: ramforge_runtime::runtime_intel::AdaptationBundle = serde_json::from_str(&text)
                .map_err(|error| anyhow::anyhow!("parse adaptation bundle: {error}"))?;
            let store = ramforge_runtime::runtime_intel::ConfigStore::new(config);
            let snapshot = ramforge_runtime::runtime_intel::AdaptationSnapshot {
                host_budget_bytes: host_budget,
                host_used_bytes: host_used,
                vram_budget_bytes: vram_budget,
                vram_used_bytes: vram_used,
                decode_latency_ok: !decode_latency_degraded,
                recovery_pending: false,
                min_confidence_bps: 6_000,
                min_evidence_count: 3,
            };
            let outcome = ramforge_runtime::runtime_intel::execute_adaptation(
                &bundle,
                &store,
                &snapshot,
                fail_after_apply,
            )
            .map_err(|error| anyhow::anyhow!(error))?;
            if let Some(journal) = journal.as_ref() {
                ramforge_runtime::runtime_intel::record_adaptation_operation(
                    journal, &bundle, &outcome,
                )
                .map_err(|error| anyhow::anyhow!(error))?;
            }
            if json {
                println!("{}", serde_json::to_string_pretty(&outcome)?);
            } else {
                println!(
                    "adaptation bundle: operation={} state={:?} version={:?} verification={}",
                    outcome.operation_id,
                    outcome.state,
                    outcome.applied_version,
                    outcome.verification
                );
                println!("  selected={:?}", outcome.selected_changes);
                println!("  rejected={:?}", outcome.rejected_changes);
            }
            if outcome.state
                == ramforge_runtime::runtime_intel::AdaptationOutcomeState::RecoveryRequired
            {
                return Err(anyhow::anyhow!(
                    "adaptation rollback could not be verified; recovery required"
                ));
            }
            Ok(())
        }
        OptimizeCommands::Cycle {
            model,
            context,
            batch,
            ubatch,
            device,
            gpu_layers,
            kv_type_k,
            kv_type_v,
            flash_attn,
            policy,
            max_active,
            max_queue,
            max_batch_tokens,
            baseline_prefill,
            candidate_prefill,
            candidate_active,
            candidate_batch,
            max_tokens,
            trials,
            requests_json,
            host_budget,
            vram_budget,
            headroom,
            performance_profile,
            min_improvement_bps,
            max_latency_regression_bps,
            min_promotion_interval_ms,
            min_experiment_interval_ms,
            min_rollback_interval_ms,
            confirm,
            json,
        } => run_optimize_cycle(
            model,
            context,
            batch,
            ubatch,
            device,
            gpu_layers,
            kv_type_k,
            kv_type_v,
            flash_attn,
            policy,
            max_active,
            max_queue,
            max_batch_tokens,
            baseline_prefill,
            candidate_prefill,
            candidate_active,
            candidate_batch,
            max_tokens,
            trials,
            requests_json,
            host_budget,
            vram_budget,
            headroom,
            performance_profile,
            min_improvement_bps,
            max_latency_regression_bps,
            min_promotion_interval_ms,
            min_experiment_interval_ms,
            min_rollback_interval_ms,
            confirm,
            json,
        ),
        OptimizeCommands::Dimensions { native_batch, json } => {
            run_optimize_dimensions(native_batch, json)
        }
        OptimizeCommands::Candidates {
            max_active,
            max_batch_tokens,
            max_prefill_tokens,
            policy,
            max_candidates,
            performance_profile,
            json,
        } => run_optimize_candidates(
            max_active,
            max_batch_tokens,
            max_prefill_tokens,
            policy,
            max_candidates,
            performance_profile,
            json,
        ),
        OptimizeCommands::Interaction {
            model,
            context,
            batch,
            ubatch,
            device,
            gpu_layers,
            kv_type_k,
            kv_type_v,
            flash_attn,
            policy,
            baseline_active,
            candidate_active,
            baseline_prefill,
            candidate_prefill,
            max_batch_tokens,
            max_tokens,
            trials,
            requests_json,
            host_budget,
            vram_budget,
            headroom,
            performance_profile,
            min_improvement_bps,
            max_latency_regression_bps,
            confirm,
            json,
        } => run_optimize_interaction(
            model,
            context,
            batch,
            ubatch,
            device,
            gpu_layers,
            kv_type_k,
            kv_type_v,
            flash_attn,
            policy,
            baseline_active,
            candidate_active,
            baseline_prefill,
            candidate_prefill,
            max_batch_tokens,
            max_tokens,
            trials,
            requests_json,
            host_budget,
            vram_budget,
            headroom,
            performance_profile,
            min_improvement_bps,
            max_latency_regression_bps,
            confirm,
            json,
        ),
        OptimizeCommands::Feedback {
            baseline,
            candidate,
            policy,
            state,
            bundle,
            config,
            journal,
            host_budget,
            vram_budget,
            apply,
            confirm,
            json,
        } => {
            if apply && !confirm {
                return Err(anyhow::anyhow!("feedback --apply requires --confirm"));
            }
            let read_report = |path: &PathBuf| -> anyhow::Result<serde_json::Value> {
                let text = std::fs::read_to_string(path)
                    .map_err(|error| anyhow::anyhow!("read report: {error}"))?;
                serde_json::from_str(&text)
                    .map_err(|error| anyhow::anyhow!("parse report: {error}"))
            };
            let observation = |report: &serde_json::Value| {
                let outcomes = report["outcomes"].as_array();
                let mut latencies = outcomes
                    .map(|outcomes| {
                        outcomes
                            .iter()
                            .filter_map(|outcome| {
                                let admitted = outcome["admitted_at_ns"].as_u64()?;
                                let completed = outcome["completed_at_ns"].as_u64()?;
                                Some(completed.saturating_sub(admitted) as f64 / 1_000_000.0)
                            })
                            .collect::<Vec<_>>()
                    })
                    .unwrap_or_default();
                latencies.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                let p95 = latencies
                    .get((latencies.len() * 95 / 100).min(latencies.len().saturating_sub(1)))
                    .copied()
                    .unwrap_or(0.0);
                let submitted = report["totals"]["submitted"].as_u64().unwrap_or(0);
                let completed = report["totals"]["completed"].as_u64().unwrap_or(0);
                let failed = report["totals"]["failed"].as_u64().unwrap_or(0)
                    + report["totals"]["rejected"].as_u64().unwrap_or(0);
                ramforge_runtime::runtime_intel::FeedbackObservation {
                    configuration_version: report["configuration_version"].as_u64().unwrap_or(0),
                    samples: outcomes.map(|outcomes| outcomes.len()).unwrap_or(0) as u32,
                    failed: failed as u32,
                    throughput_tokens_per_second: report["totals"]["tokens_per_second"]
                        .as_f64()
                        .unwrap_or(0.0),
                    p95_latency_ms: p95,
                    quality_bps: if submitted > 0 && completed == submitted && failed == 0 {
                        10_000
                    } else {
                        0
                    },
                }
            };
            let baseline_report = read_report(&baseline)?;
            let candidate_report = read_report(&candidate)?;
            let baseline_obs = observation(&baseline_report);
            let candidate_obs = observation(&candidate_report);
            let policy = match policy.as_ref() {
                Some(path) => {
                    let text = std::fs::read_to_string(path)
                        .map_err(|error| anyhow::anyhow!("read feedback policy: {error}"))?;
                    serde_json::from_str(&text)
                        .map_err(|error| anyhow::anyhow!("parse feedback policy: {error}"))?
                }
                None => ramforge_runtime::runtime_intel::FeedbackPolicy::default(),
            };
            let mut state_value =
                ramforge_runtime::runtime_intel::FeedbackState::load(&state)
                    .map_err(|error| anyhow::anyhow!(error))?;
            let now = ramforge_runtime::profiling::now_unix_ms().unwrap_or(0);
            let decision = ramforge_runtime::runtime_intel::evaluate_feedback(
                &baseline_obs,
                &candidate_obs,
                &policy,
                &state_value,
                now,
            );
            let mut applied = None;
            if apply
                && decision.verdict
                    == ramforge_runtime::runtime_intel::FeedbackVerdict::Promote
            {
                let bundle_path = bundle
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("feedback --apply requires --bundle"))?;
                let config_path = config
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("feedback --apply requires --config"))?;
                let text = std::fs::read_to_string(bundle_path)
                    .map_err(|error| anyhow::anyhow!("read bundle: {error}"))?;
                let bundle_value: ramforge_runtime::runtime_intel::AdaptationBundle =
                    serde_json::from_str(&text)
                        .map_err(|error| anyhow::anyhow!("parse bundle: {error}"))?;
                let store = ramforge_runtime::runtime_intel::ConfigStore::new(config_path.clone());
                let snapshot = ramforge_runtime::runtime_intel::AdaptationSnapshot {
                    host_budget_bytes: host_budget,
                    host_used_bytes: 0,
                    vram_budget_bytes: vram_budget,
                    vram_used_bytes: 0,
                    decode_latency_ok: true,
                    recovery_pending: false,
                    min_confidence_bps: 6_000,
                    min_evidence_count: 3,
                };
                let outcome = ramforge_runtime::runtime_intel::execute_adaptation(
                    &bundle_value,
                    &store,
                    &snapshot,
                    false,
                )
                .map_err(|error| anyhow::anyhow!(error))?;
                if outcome.state == ramforge_runtime::runtime_intel::AdaptationOutcomeState::Applied {
                    ramforge_runtime::runtime_intel::record_promotion(
                        &mut state_value,
                        now,
                        outcome.applied_version.unwrap_or(0),
                    );
                } else if outcome.state
                    == ramforge_runtime::runtime_intel::AdaptationOutcomeState::RolledBack
                {
                    ramforge_runtime::runtime_intel::record_rollback(&mut state_value, now);
                }
                if let Some(journal) = journal.as_ref() {
                    ramforge_runtime::runtime_intel::record_adaptation_operation(
                        journal,
                        &bundle_value,
                        &outcome,
                    )
                    .map_err(|error| anyhow::anyhow!(error))?;
                }
                applied = Some(outcome);
            }
            state_value.last_decision_unix_ms = Some(now);
            state_value
                .save(&state)
                .map_err(|error| anyhow::anyhow!(error))?;
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "baseline": baseline_obs,
                        "candidate": candidate_obs,
                        "decision": decision,
                        "applied": applied,
                        "state": state_value,
                    }))?
                );
            } else {
                println!(
                    "feedback: verdict={:?} reason={} improvement_bps={} latency_regression_bps={}",
                    decision.verdict,
                    decision.reason,
                    decision.improvement_bps,
                    decision.latency_regression_bps
                );
            }
            Ok(())
        }
        OptimizeCommands::Mutability { json } => {
            let inventory =
                ramforge_runtime::runtime_intel::parameter_mutability_inventory();
            if json {
                println!("{}", serde_json::to_string_pretty(&inventory)?);
            } else {
                for entry in &inventory {
                    println!(
                        "parameter={:?} mutability={:?} owner={} live={} reason={}",
                        entry.parameter,
                        entry.mutability,
                        entry.owner,
                        entry.live_mutation_supported,
                        entry.reason
                    );
                }
            }
            Ok(())
        }
        OptimizeCommands::Calibration { file, json } => {
            let text = std::fs::read_to_string(&file)
                .map_err(|error| anyhow::anyhow!("read calibration records: {error}"))?;
            let records: Vec<ramforge_runtime::runtime_intel::StageCalibrationRecord> =
                serde_json::from_str(&text)
                    .map_err(|error| anyhow::anyhow!("parse calibration records: {error}"))?;
            let report = ramforge_runtime::runtime_intel::evaluate_stage_calibration(&records);
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "calibration: samples={} coverage_bps={} mae_ns={:.2} mape_bps={} width_bps={} insufficient={}",
                    report.samples,
                    report.coverage_bps,
                    report.mae_ns,
                    report.mape_bps,
                    report.mean_width_bps,
                    report.insufficient_evidence
                );
            }
            Ok(())
        }
        OptimizeCommands::Validation {
            performance_profile,
            json,
        } => run_optimize_validation(performance_profile, json),
        OptimizeCommands::History {
            performance_profile,
            json,
        } => run_optimize_history(performance_profile, json),
        OptimizeCommands::Monitor {
            model,
            context,
            batch,
            ubatch,
            device,
            gpu_layers,
            kv_type_k,
            kv_type_v,
            flash_attn,
            max_tokens,
            trials,
            requests_json,
            host_budget,
            vram_budget,
            headroom,
            performance_profile,
            severity_bps,
            min_observations,
            cooldown_ms,
            enable_auto_recovery,
            autonomy,
            max_automatic_recoveries,
            confirm,
            json,
        } => run_optimize_monitor(
            model,
            context,
            batch,
            ubatch,
            device,
            gpu_layers,
            kv_type_k,
            kv_type_v,
            flash_attn,
            max_tokens,
            trials,
            requests_json,
            host_budget,
            vram_budget,
            headroom,
            performance_profile,
            severity_bps,
            min_observations,
            cooldown_ms,
            enable_auto_recovery,
            autonomy,
            max_automatic_recoveries,
            confirm,
            json,
        ),
        OptimizeCommands::Rollback {
            model,
            context,
            batch,
            ubatch,
            device,
            gpu_layers,
            kv_type_k,
            kv_type_v,
            flash_attn,
            max_tokens,
            requests_json,
            host_budget,
            vram_budget,
            headroom,
            performance_profile,
            reason,
            min_rollback_interval_ms,
            confirm,
            json,
        } => run_optimize_rollback(
            model,
            context,
            batch,
            ubatch,
            device,
            gpu_layers,
            kv_type_k,
            kv_type_v,
            flash_attn,
            max_tokens,
            requests_json,
            host_budget,
            vram_budget,
            headroom,
            performance_profile,
            reason,
            min_rollback_interval_ms,
            confirm,
            json,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn continuous_child_run(
    model: &std::path::Path,
    context: u32,
    batch: u32,
    ubatch: u32,
    device: &str,
    gpu_layers: u32,
    kv_type_k: &str,
    kv_type_v: &str,
    flash_attn: &str,
    policy: &str,
    max_active: usize,
    max_queue: usize,
    max_batch_tokens: u32,
    prefill: u32,
    max_tokens: u32,
    requests_json: &std::path::Path,
    host_budget: Option<&str>,
    vram_budget: Option<&str>,
    headroom: &str,
) -> anyhow::Result<ramforge_runtime::runtime_intel::ContinuousSessionReport> {
    let exe = std::env::current_exe()
        .map_err(|error| anyhow::anyhow!("resolve current executable: {error}"))?;
    let mut command = std::process::Command::new(exe);
    command.args([
        "schedule",
        "continuous",
        &model.to_string_lossy(),
        "--context",
        &context.to_string(),
        "--batch",
        &batch.to_string(),
        "--ubatch",
        &ubatch.to_string(),
        "--device",
        device,
        "--gpu-layers",
        &gpu_layers.to_string(),
        "--kv-type-k",
        kv_type_k,
        "--kv-type-v",
        kv_type_v,
        "--flash-attn",
        flash_attn,
        "--policy",
        policy,
        "--max-active",
        &max_active.to_string(),
        "--max-queue",
        &max_queue.to_string(),
        "--max-batch-tokens",
        &max_batch_tokens.to_string(),
        "--max-prefill-tokens",
        &prefill.to_string(),
        "--max-tokens",
        &max_tokens.to_string(),
        "--headroom",
        headroom,
        "--requests-json",
        &requests_json.to_string_lossy(),
        "--confirm",
        "--json",
    ]);
    if let Some(host) = host_budget {
        command.args(["--host-budget", host]);
    }
    if let Some(vram) = vram_budget {
        command.args(["--vram-budget", vram]);
    }
    let output = command
        .output()
        .map_err(|error| anyhow::anyhow!("run continuous child: {error}"))?;
    if !output.status.success() {
        return Err(anyhow::anyhow!(
            "continuous child failed: {}",
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    serde_json::from_slice(&output.stdout)
        .map_err(|error| anyhow::anyhow!("parse continuous child report: {error}"))
}

fn quality_groups(
    reports: &[ramforge_runtime::runtime_intel::ContinuousSessionReport],
) -> Vec<Vec<ramforge_runtime::intelligence::quality::OutputSample>> {
    let request_count = reports
        .iter()
        .map(|report| report.outcomes.len())
        .min()
        .unwrap_or(0);
    let mut groups = Vec::with_capacity(request_count);
    for index in 0..request_count {
        let request_id = index as u64 + 1;
        let mut samples = Vec::new();
        for report in reports {
            if let Some(outcome) = report
                .outcomes
                .iter()
                .find(|outcome| outcome.request_id == request_id)
            {
                samples.push(ramforge_runtime::intelligence::quality::OutputSample {
                    token_ids: outcome.generated_tokens.clone(),
                    text: outcome.text.clone(),
                    stop_reason: outcome.stop_reason.clone().unwrap_or_default(),
                });
            }
        }
        groups.push(samples);
    }
    groups
}

#[allow(clippy::too_many_arguments)]
fn run_optimize_cycle(
    model: PathBuf,
    context: u32,
    batch: u32,
    ubatch: u32,
    device: String,
    gpu_layers: u32,
    kv_type_k: String,
    kv_type_v: String,
    flash_attn: String,
    policy: String,
    max_active: usize,
    max_queue: usize,
    max_batch_tokens: u32,
    baseline_prefill: u32,
    candidate_prefill: u32,
    candidate_active: Option<usize>,
    candidate_batch: Option<u32>,
    max_tokens: u32,
    trials: u32,
    requests_json: PathBuf,
    host_budget: Option<String>,
    vram_budget: Option<String>,
    headroom: String,
    performance_profile: Option<PathBuf>,
    min_improvement_bps: u32,
    max_latency_regression_bps: u32,
    min_promotion_interval_ms: u64,
    min_experiment_interval_ms: u64,
    min_rollback_interval_ms: u64,
    confirm: bool,
    json: bool,
) -> anyhow::Result<()> {
    if !confirm {
        return Err(anyhow::anyhow!(
            "optimize cycle requires --confirm to authorize real experiments"
        ));
    }
    if trials < 2 {
        return Err(anyhow::anyhow!("--trials must be at least 2"));
    }
    if baseline_prefill == 0 || candidate_prefill == 0 {
        return Err(anyhow::anyhow!("prefill budgets must be positive"));
    }
    let host_limit = match host_budget.as_deref() {
        Some(value) => parse_memory_size(value)
            .map_err(|error| anyhow::anyhow!("invalid --host-budget: {error}"))?,
        None => 1 << 30,
    };
    let vram_limit = match vram_budget.as_deref() {
        Some(value) => parse_memory_size(value)
            .map_err(|error| anyhow::anyhow!("invalid --vram-budget: {error}"))?,
        None => 0,
    };
    if host_limit == 0 {
        return Err(anyhow::anyhow!("--host-budget must be positive"));
    }
    let policy = ramforge_runtime::runtime_intel::SchedulerPolicy::parse(&policy)
        .ok_or_else(|| anyhow::anyhow!("unknown scheduler policy {policy:?}"))?;
    let host_arg = host_budget.as_deref();
    let vram_arg = vram_budget.as_deref();
    // Warm page cache and model load before measured baseline trials.
    let _ = continuous_child_run(
        &model,
        context,
        batch,
        ubatch,
        &device,
        gpu_layers,
        &kv_type_k,
        &kv_type_v,
        &flash_attn,
        policy.label(),
        max_active,
        max_queue,
        max_batch_tokens,
        baseline_prefill,
        max_tokens,
        &requests_json,
        host_arg,
        vram_arg,
        &headroom,
    )?;
    let mut baseline_reports = Vec::new();
    for _ in 0..trials {
        baseline_reports.push(continuous_child_run(
            &model,
            context,
            batch,
            ubatch,
            &device,
            gpu_layers,
            &kv_type_k,
            &kv_type_v,
            &flash_attn,
            policy.label(),
            max_active,
            max_queue,
            max_batch_tokens,
            baseline_prefill,
            max_tokens,
            &requests_json,
            host_arg,
            vram_arg,
            &headroom,
        )?);
    }
    let baseline_summary =
        ramforge_runtime::runtime_intel::ContinuousRunSummary::from_reports(&baseline_reports)
            .map_err(|error| anyhow::anyhow!(error))?;
    let candidate_active = candidate_active.unwrap_or(max_active);
    let candidate_batch = candidate_batch.unwrap_or(max_batch_tokens);
    if candidate_active == 0 || candidate_active > 32 {
        return Err(anyhow::anyhow!("--candidate-active must be in 1..=32"));
    }
    if candidate_batch == 0 || candidate_batch > max_batch_tokens {
        return Err(anyhow::anyhow!(
            "--candidate-batch must be in 1..=max_batch_tokens"
        ));
    }
    let candidate_config = ramforge_runtime::runtime_intel::ContinuousConfig {
        policy,
        max_queue,
        max_active: candidate_active,
        max_batch_tokens: candidate_batch,
        max_prefill_tokens_per_iteration: candidate_prefill,
        ..ramforge_runtime::runtime_intel::ContinuousConfig::default()
    };
    let baseline_config = ramforge_runtime::runtime_intel::ContinuousConfig {
        policy,
        max_queue,
        max_active,
        max_batch_tokens,
        max_prefill_tokens_per_iteration: baseline_prefill,
        ..ramforge_runtime::runtime_intel::ContinuousConfig::default()
    };
    let prompt_tokens = baseline_reports
        .first()
        .map(|report| report.totals.prompt_tokens)
        .unwrap_or(0);
    let baseline_key = ramforge_runtime::runtime_intel::ContinuousWorkloadKey::from_config(
        &baseline_config,
        max_tokens,
        prompt_tokens,
        "scheduled",
    );
    let candidate_key = ramforge_runtime::runtime_intel::ContinuousWorkloadKey::from_config(
        &candidate_config,
        max_tokens,
        prompt_tokens,
        "scheduled",
    );
    let mut changes = Vec::new();
    if candidate_prefill != baseline_prefill {
        changes.push(ramforge_runtime::runtime_intel::ParameterChange {
            parameter: ramforge_runtime::runtime_intel::OptimizationParameter::MaxPrefillTokens,
            from: u64::from(baseline_prefill),
            to: u64::from(candidate_prefill),
        });
    }
    if candidate_active != max_active {
        changes.push(ramforge_runtime::runtime_intel::ParameterChange {
            parameter: ramforge_runtime::runtime_intel::OptimizationParameter::MaxActiveSequences,
            from: u64::try_from(max_active).unwrap_or(u64::MAX),
            to: u64::try_from(candidate_active).unwrap_or(u64::MAX),
        });
    }
    if candidate_batch != max_batch_tokens {
        changes.push(ramforge_runtime::runtime_intel::ParameterChange {
            parameter: ramforge_runtime::runtime_intel::OptimizationParameter::MaxBatchTokens,
            from: u64::from(max_batch_tokens),
            to: u64::from(candidate_batch),
        });
    }
    let candidate_id = format!(
        "cand-{}",
        ramforge_runtime::runtime_intel::candidate_signature(&changes)
    );
    let threads = resolve_thread_count(0)?;
    let format_k = ramforge_runtime::KvCacheType::parse(&kv_type_k)
        .map_err(|error| anyhow::anyhow!(error))?;
    let format_v = ramforge_runtime::KvCacheType::parse(&kv_type_v)
        .map_err(|error| anyhow::anyhow!(error))?;
    let flash = ramforge_runtime::FlashAttentionMode::parse(&flash_attn)
        .map_err(|error| anyhow::anyhow!(error))?;
    let context_config = ramforge_runtime::ContextConfig {
        kv_type_k: Some(format_k),
        kv_type_v: Some(format_v),
        flash_attn: Some(flash),
        batch_tokens: Some(batch),
        ubatch_tokens: Some(ubatch),
        sequence_max: Some(max_active as u32),
        ..ramforge_runtime::ContextConfig::default()
    };
    let inputs = collect_adaptive_inputs(
        &model,
        None,
        context,
        batch,
        threads,
        &context_config,
        None,
    )?;
    let workload = ramforge_runtime::profiling::WorkloadProfile {
        context_tokens: context,
        batch_tokens: batch,
        ubatch_tokens: ubatch,
        sequence_max: max_active as u32,
        threads,
        gpu_layers,
        kv_type_k: kv_type_k.clone(),
        kv_type_v: kv_type_v.clone(),
        load_mode: "mmap".to_string(),
        no_repack: false,
        backend: if gpu_layers == 0 { "cpu".to_string() } else { "forgecore".to_string() },
        device_id: device.clone(),
        residency: "continuous".to_string(),
        draft_model_fingerprint: None,
        draft_tokens: None,
        max_tokens: Some(max_tokens),
        ram_budget_bytes: host_budget.as_deref().and_then(|value| parse_memory_size(value).ok()),
    };
    let base_identity =
        ramforge_runtime::profiling::performance_identity(&inputs.model, &inputs.hardware, &workload);
    let baseline_identity =
        ramforge_runtime::runtime_intel::continuous_identity(base_identity.clone(), &baseline_key);
    let candidate_identity =
        ramforge_runtime::runtime_intel::continuous_identity(base_identity, &candidate_key);
    let quality_config = ramforge_runtime::intelligence::quality::QualityGateConfig::default();
    let baseline_groups = quality_groups(&baseline_reports);
    let (mut store, warnings) = match performance_profile.as_ref() {
        Some(path) => ramforge_runtime::PerformanceProfileStore::load_recovering(path),
        None => (ramforge_runtime::PerformanceProfileStore::default(), Vec::new()),
    };
    for warning in warnings {
        eprintln!("Profile warning: {warning}");
    }
    let baseline_quality_evidence = ramforge_runtime::profiling::QualityEvidence {
        status: "not-evaluated".to_string(),
        prompts: baseline_groups.len() as u32,
        exact_matches: 0,
        detail: vec!["quality is evaluated comparatively after the candidate runs".to_string()],
    };
    let baseline_record = ramforge_runtime::runtime_intel::optimization::performance_record(
        baseline_identity,
        &baseline_summary,
        Some(baseline_quality_evidence),
    )
    .map_err(|error| anyhow::anyhow!(error))?;
    store.records.push(baseline_record);
    let prediction_started = std::time::Instant::now();
    let predictor = ramforge_runtime::intelligence::predict::Predictor::with_context(
        &store,
        &inputs.model,
        &inputs.hardware,
    );
    let throughput_prediction = predictor.predict(
        &candidate_identity,
        ramforge_runtime::intelligence::predict::PredictionMetric::GenerationTokensPerSecond,
    );
    let ttft_prediction = predictor.predict(
        &candidate_identity,
        ramforge_runtime::intelligence::predict::PredictionMetric::TimeToFirstTokenNs,
    );
    let mut optimization_overhead_ns = prediction_started.elapsed().as_nanos() as u64;
    let per_sequence_kv = baseline_summary
        .max_host_reserved_bytes
        .checked_div(baseline_summary.config.max_active.max(1) as u64)
        .unwrap_or(0)
        .max(1);
    let mut proposal = ramforge_runtime::runtime_intel::OptimizationProposal {
        schema_version: ramforge_runtime::runtime_intel::OPTIMIZATION_SCHEMA_VERSION,
        proposal_id: format!("proposal-{candidate_id}"),
        source: "continuous-optimizer".to_string(),
        workload_key: candidate_key.clone(),
        base_version: store.optimization.active_version.clone(),
        candidate_id: candidate_id.clone(),
        candidate_config: ramforge_runtime::runtime_intel::RuntimeConfigValues::from(
            &ramforge_runtime::runtime_intel::ContinuousConfigSummary::from(&candidate_config),
        ),
        changes: changes.clone(),
        predicted_throughput: Some(ramforge_runtime::runtime_intel::PredictedInterval {
            estimate: throughput_prediction.estimate.unwrap_or(0.0),
            lower: throughput_prediction.lower,
            upper: throughput_prediction.upper,
            unit: throughput_prediction.unit.clone(),
        }),
        predicted_ttft: Some(ramforge_runtime::runtime_intel::PredictedInterval {
            estimate: ttft_prediction.estimate.unwrap_or(0.0),
            lower: ttft_prediction.lower,
            upper: ttft_prediction.upper,
            unit: ttft_prediction.unit.clone(),
        }),
        confidence_bps: throughput_prediction.confidence_bps,
        evidence_count: throughput_prediction.evidence_count,
        quality_required: true,
        quality_ready: true,
        estimated_host_bytes: per_sequence_kv.saturating_mul(candidate_active as u64),
        estimated_vram_bytes: 0,
        hard_constraints: Vec::new(),
        soft_objectives: vec![
            "throughput".to_string(),
            "ttft".to_string(),
            "p95".to_string(),
            "memory".to_string(),
        ],
        autonomy: "B".to_string(),
        reversible: true,
        requires_new_session: true,
        rationale: "bounded continuous optimization candidate".to_string(),
        created_at_unix_ms: ramforge_runtime::profiling::now_unix_ms(),
        expires_at_unix_ms: None,
    };
    let experiment_snapshot = ramforge_runtime::runtime_intel::OptimizationArbitrationSnapshot {
        stage: "experiment".to_string(),
        host_budget_bytes: host_limit,
        host_used_bytes: 0,
        vram_budget_bytes: vram_limit,
        vram_used_bytes: 0,
        per_sequence_kv_bytes: per_sequence_kv,
        batch_transient_bytes: 0,
        current_config: ramforge_runtime::runtime_intel::RuntimeConfigValues::from(
            &ramforge_runtime::runtime_intel::ContinuousConfigSummary::from(&baseline_config),
        ),
        baseline_tokens_per_second: baseline_summary.tokens_per_second_median as u64,
        active_sequences: baseline_summary.config.max_active as u32,
        promotion_available: true,
        rollback_pending: false,
        quality_ready: true,
        recovery_cooldown: false,
        capability_supported: true,
        min_confidence_bps: 0,
    };
    let unified = ramforge_runtime::runtime_intel::UnifiedPlanner::new(
        ramforge_runtime::runtime_intel::CapabilityMatrix::pinned(),
    );
    let experiment_arbitration =
        unified.arbitrate_optimization(&[proposal.clone()], &experiment_snapshot);
    if experiment_arbitration.selected.is_none() {
        return Err(anyhow::anyhow!(
            "GEP abstained from the optimization experiment: {}; decisions={:?}",
            experiment_arbitration.explanation,
            experiment_arbitration.decisions
        ));
    }
    let mut candidate_reports = Vec::new();
    for _ in 0..trials {
        candidate_reports.push(continuous_child_run(
            &model,
            context,
            batch,
            ubatch,
            &device,
            gpu_layers,
            &kv_type_k,
            &kv_type_v,
            &flash_attn,
            policy.label(),
            candidate_active,
            max_queue,
            candidate_batch,
            candidate_prefill,
            max_tokens,
            &requests_json,
            host_arg,
            vram_arg,
            &headroom,
        )?);
    }
    let candidate_summary =
        ramforge_runtime::runtime_intel::ContinuousRunSummary::from_reports(&candidate_reports)
            .map_err(|error| anyhow::anyhow!(error))?;
    let evaluation_started = std::time::Instant::now();
    let candidate_groups = quality_groups(&candidate_reports);
    let quality_report = ramforge_runtime::intelligence::quality::evaluate_quality_groups(
        &baseline_groups,
        &candidate_groups,
        &quality_config,
    );
    let quality_summary =
        ramforge_runtime::runtime_intel::QualitySummary::from_report(&quality_report);
    let throughput_scope = ramforge_runtime::runtime_intel::correction_scope(
        "generation.throughput",
        &changes,
    );
    let ttft_scope = ramforge_runtime::runtime_intel::correction_scope(
        "time-to-first-token",
        &changes,
    );
    let throughput_correction = store
        .optimization
        .correction_for(&throughput_scope, "generation.throughput")
        .cloned();
    let ttft_correction = store
        .optimization
        .correction_for(&ttft_scope, "time-to-first-token")
        .cloned();
    let mut predictions = vec![
        ramforge_runtime::runtime_intel::PredictionComparison::from_prediction(
            &throughput_prediction,
            candidate_summary.tokens_per_second_median,
        )
        .with_correction_optional(throughput_correction.as_ref()),
    ];
    if let Some(ttft) = candidate_summary.time_to_first_token_ns_median {
        predictions.push(
            ramforge_runtime::runtime_intel::PredictionComparison::from_prediction(
                &ttft_prediction,
                ttft as f64,
            )
            .with_correction_optional(ttft_correction.as_ref()),
        );
    }
    let now_ms = ramforge_runtime::profiling::now_unix_ms();
    for comparison in &predictions {
        let Some(predicted) = comparison.predicted else {
            continue;
        };
        if comparison.abstained {
            continue;
        }
        let scope = ramforge_runtime::runtime_intel::correction_scope(
            &comparison.metric,
            &changes,
        );
        let existing = store
            .optimization
            .correction_for(&scope, &comparison.metric)
            .cloned();
        let updated = ramforge_runtime::runtime_intel::update_correction(
            existing.as_ref(),
            scope,
            comparison.metric.clone(),
            predicted,
            comparison.observed,
            now_ms,
        );
        store.optimization.record_correction(updated);
    }
    let optimization_policy = ramforge_runtime::runtime_intel::OptimizationPolicy {
        min_improvement_bps,
        max_latency_regression_bps,
        min_trials: trials,
    };
    let (mut decision, mut rationale) = ramforge_runtime::runtime_intel::evaluate_optimization(
        &baseline_summary,
        &candidate_summary,
        &quality_summary,
        &optimization_policy,
    );
    let objectives = ramforge_runtime::runtime_intel::evaluate_objectives(
        &baseline_summary,
        &candidate_summary,
        &quality_summary,
    );
    if decision == ramforge_runtime::runtime_intel::OptimizationDecision::Promote
        && !objectives.hard_constraints_passed
    {
        decision = ramforge_runtime::runtime_intel::OptimizationDecision::Reject;
        rationale = format!(
            "hard constraint vetoed promotion: {}",
            objectives
                .hard_constraints
                .iter()
                .filter(|check| !check.passed)
                .map(|check| format!("{} ({})", check.name, check.detail))
                .collect::<Vec<_>>()
                .join("; ")
        );
    }
    let guards = ramforge_runtime::runtime_intel::OptimizationGuards {
        min_experiment_interval_ms,
        min_promotion_interval_ms,
        min_rollback_interval_ms,
        ..ramforge_runtime::runtime_intel::OptimizationGuards::default()
    };
    if !store.optimization.can_experiment(&guards) {
        return Err(anyhow::anyhow!(
            "experiment cooldown is active; wait before running another optimization cycle"
        ));
    }
    if decision == ramforge_runtime::runtime_intel::OptimizationDecision::Promote
        && !store.optimization.can_promote(&guards)
    {
        decision = ramforge_runtime::runtime_intel::OptimizationDecision::Abstain;
        rationale = format!(
            "{}; promotion cooldown prevented applying the candidate",
            rationale
        );
    }
    proposal.predicted_throughput = Some(ramforge_runtime::runtime_intel::PredictedInterval {
        estimate: candidate_summary.tokens_per_second_median,
        lower: None,
        upper: None,
        unit: "tokens/s".to_string(),
    });
    proposal.quality_ready = quality_summary.acceptable;
    proposal.hard_constraints = objectives
        .hard_constraints
        .iter()
        .filter(|check| !check.passed)
        .map(|check| format!("violated:{}:{}", check.name, check.detail))
        .collect();
    if let Some(prediction) = predictions.first() {
        proposal.confidence_bps = prediction.confidence_bps;
        proposal.evidence_count = prediction.evidence_count;
    }
    let promotion_snapshot = ramforge_runtime::runtime_intel::OptimizationArbitrationSnapshot {
        stage: "promotion".to_string(),
        promotion_available: decision
            == ramforge_runtime::runtime_intel::OptimizationDecision::Promote,
        quality_ready: quality_summary.acceptable,
        baseline_tokens_per_second: baseline_summary.tokens_per_second_median as u64,
        ..experiment_snapshot.clone()
    };
    let promotion_arbitration =
        unified.arbitrate_optimization(&[proposal.clone()], &promotion_snapshot);
    if decision == ramforge_runtime::runtime_intel::OptimizationDecision::Promote
        && promotion_arbitration.selected.is_none()
    {
        decision = ramforge_runtime::runtime_intel::OptimizationDecision::Reject;
        rationale = format!(
            "GEP promotion arbitration rejected the candidate: {}",
            promotion_arbitration.explanation
        );
    }
    optimization_overhead_ns = optimization_overhead_ns
        .saturating_add(evaluation_started.elapsed().as_nanos() as u64);
    let experiment_id = format!(
        "continuous-opt-{}",
        ramforge_runtime::profiling::now_unix_ms().unwrap_or(0)
    );
    let quality_evidence = ramforge_runtime::profiling::QualityEvidence {
        status: quality_summary.status.clone(),
        prompts: quality_summary.prompts,
        exact_matches: quality_summary.exact_matches,
        detail: quality_summary.reasons.clone(),
    };
    let candidate_record = ramforge_runtime::runtime_intel::optimization::performance_record(
        candidate_identity,
        &candidate_summary,
        Some(quality_evidence.clone()),
    )
    .map_err(|error| anyhow::anyhow!(error))?;
    store.records.push(candidate_record);
    let event_now = ramforge_runtime::profiling::now_unix_ms().unwrap_or(0);
    let mut optimization_events = Vec::new();
    let mut optimization_replans = Vec::new();
    let mut optimization_queue = ramforge_runtime::runtime_intel::RuntimeEventQueue::new(16, 0);
    let completed_event = optimization_runtime_event(
        ramforge_runtime::runtime_intel::RuntimeEventKind::ExperimentCompleted,
        format!("experiment:{}", experiment_id),
        180,
        event_now,
    );
    let decision_event = if decision == ramforge_runtime::runtime_intel::OptimizationDecision::Promote {
        optimization_runtime_event(
            ramforge_runtime::runtime_intel::RuntimeEventKind::CandidatePromoted,
            format!("promotion:{}", experiment_id),
            200,
            event_now,
        )
    } else if decision == ramforge_runtime::runtime_intel::OptimizationDecision::Reject {
        optimization_runtime_event(
            ramforge_runtime::runtime_intel::RuntimeEventKind::RegressionDetected,
            format!("regression:{}", experiment_id),
            220,
            event_now,
        )
    } else {
        optimization_runtime_event(
            ramforge_runtime::runtime_intel::RuntimeEventKind::Adaptation,
            format!("abstain:{}", experiment_id),
            100,
            event_now,
        )
    };
    for event in [completed_event, decision_event] {
        let replan = ramforge_runtime::runtime_intel::decide_replan(&event, true);
        optimization_queue.push(event.clone());
        optimization_events.push(event);
        if replan.action != ramforge_runtime::runtime_intel::ReplanAction::NoOp {
            optimization_replans.push(replan);
        }
    }
    let experiment = ramforge_runtime::runtime_intel::OptimizationExperiment {
        schema_version: ramforge_runtime::runtime_intel::OPTIMIZATION_SCHEMA_VERSION,
        experiment_id: experiment_id.clone(),
        workload_key: candidate_key,
        baseline: baseline_summary.clone(),
        candidate: candidate_summary.clone(),
        prediction: predictions,
        quality: quality_summary.clone(),
        decision,
        rationale: rationale.clone(),
        candidate_id,
        changes: changes.clone(),
        objectives: Some(objectives.clone()),
        interaction: None,
        components: Vec::new(),
        gep_plan_ids: baseline_reports
            .iter()
            .chain(candidate_reports.iter())
            .map(|report| report.gep.plan_id.clone())
            .collect(),
        gep_arbitrations: vec![experiment_arbitration.clone(), promotion_arbitration.clone()],
        optimization_events,
        optimization_replans: optimization_replans.clone(),
        replan_count: {
            let base: u64 = baseline_reports
                .iter()
                .chain(candidate_reports.iter())
                .map(|report| report.replans.len() as u64)
                .sum();
            optimization_replans.len() as u64 + base
        },
        event_drops: baseline_reports
            .iter()
            .chain(candidate_reports.iter())
            .map(|report| report.observation.event_stats.dropped)
            .sum(),
        config_version: None,
        parent_version: None,
        regression_signal: None,
        min_improvement_bps,
        max_latency_regression_bps,
        min_trials: trials,
        policy_id: "cli-optimize".to_string(),
        optimization_overhead_ns,
        created_at_unix_ms: ramforge_runtime::profiling::now_unix_ms(),
        limitations: vec![
            "experiments run as separate processes with fresh model contexts".to_string(),
            "prediction evidence is scoped by the continuous context key".to_string(),
        ],
    };
    experiment.validate().map_err(|error| anyhow::anyhow!(error))?;
    store
        .optimization
        .record_with_guards(experiment.clone(), &guards)
        .map_err(|error| anyhow::anyhow!(error))?;
    let persistence_started = std::time::Instant::now();
    if let Some(path) = performance_profile.as_ref() {
        store.save(path).map_err(|error| anyhow::anyhow!(error))?;
    }
    optimization_overhead_ns = optimization_overhead_ns
        .saturating_add(persistence_started.elapsed().as_nanos() as u64);
    if json {
        println!("{}", serde_json::to_string_pretty(&experiment)?);
    } else {
        println!(
            "Optimize cycle: id={} decision={} quality={}",
            experiment_id,
            decision.label(),
            quality_summary.status
        );
        println!(
            "  baseline: trials={} tok/s={:.3} ttft_ms={:?} p95_ms={:?} prefill={} active={}",
            baseline_summary.trials,
            baseline_summary.tokens_per_second_median,
            baseline_summary.time_to_first_token_ns_median.map(|value| value as f64 / 1e6),
            baseline_summary.completion_ns_p95.map(|value| value as f64 / 1e6),
            baseline_summary.config.max_prefill_tokens,
            baseline_summary.config.max_active
        );
        println!(
            "  candidate: trials={} tok/s={:.3} ttft_ms={:?} p95_ms={:?} prefill={} active={}",
            candidate_summary.trials,
            candidate_summary.tokens_per_second_median,
            candidate_summary.time_to_first_token_ns_median.map(|value| value as f64 / 1e6),
            candidate_summary.completion_ns_p95.map(|value| value as f64 / 1e6),
            candidate_summary.config.max_prefill_tokens,
            candidate_summary.config.max_active
        );
        for comparison in &experiment.prediction {
            println!(
                "  prediction {}: predicted={:?} observed={:.3} error_bps={:?} confidence={} abstained={}",
                comparison.metric,
                comparison.predicted,
                comparison.observed,
                comparison.relative_error_bps,
                comparison.confidence_bps,
                comparison.abstained
            );
        }
        println!(
            "  GEP: experiment={} promotion={} conflicts={}",
            experiment_arbitration
                .selected
                .as_ref()
                .map(|proposal| proposal.proposal_id.as_str())
                .unwrap_or("abstained"),
            promotion_arbitration
                .selected
                .as_ref()
                .map(|proposal| proposal.proposal_id.as_str())
                .unwrap_or("abstained"),
            promotion_arbitration.conflicts.len()
        );
        println!(
            "  objectives: pareto={} hard_pass={} throughput_delta_bps={} ttft_improvement_bps={} p95_improvement_bps={} memory_improvement_bps={}",
            objectives.pareto.label(),
            objectives.hard_constraints_passed,
            objectives.throughput_delta_bps,
            objectives.ttft_improvement_bps,
            objectives.p95_improvement_bps,
            objectives.memory_improvement_bps
        );
        for tradeoff in &objectives.tradeoffs {
            println!("  tradeoff: {tradeoff}");
        }
        for comparison in &experiment.prediction {
            if comparison.correction_applied {
                println!(
                    "  correction {}: raw={:?} corrected={:?} bias_bps={} samples={}",
                    comparison.metric,
                    comparison.predicted,
                    comparison.corrected_predicted,
                    comparison.correction_bps,
                    comparison.correction_samples
                );
            }
        }
        println!(
            "  quality: status={} prompts={} exact={} agreement_bps={} edit_bps={} deterministic={}/{}",
            quality_summary.status,
            quality_summary.prompts,
            quality_summary.exact_matches,
            quality_summary.mean_token_agreement_bps,
            quality_summary.mean_token_edit_similarity_bps,
            quality_summary.baseline_deterministic,
            quality_summary.candidate_deterministic
        );
        let execution_ns = baseline_summary
            .wall_ns_median
            .saturating_add(candidate_summary.wall_ns_median);
        println!(
            "  overhead: decision={:.3}ms execution={:.3}ms ratio={}bps",
            optimization_overhead_ns as f64 / 1e6,
            execution_ns as f64 / 1e6,
            optimization_overhead_ns
                .saturating_mul(10_000)
                .checked_div(execution_ns)
                .unwrap_or(0)
        );
        println!("  rationale: {rationale}");
        if let Some(promoted) = &store.optimization.promoted {
            println!(
                "  promoted: experiment={} prefill={} batch={} active={} policy={}",
                promoted.experiment_id,
                promoted.max_prefill_tokens,
                promoted.max_batch_tokens,
                promoted.max_active,
                promoted.policy
            );
        }
    }
    Ok(())
}

fn run_schedule(command: ScheduleCommands) -> anyhow::Result<()> {
    match command {
        ScheduleCommands::Continuous {
            model,
            context,
            batch,
            ubatch,
            device,
            gpu_layers,
            kv_type_k,
            kv_type_v,
            flash_attn,
            policy,
            max_active,
            max_queue,
            max_batch_tokens,
            max_prefill_tokens,
            max_iterations,
            max_tokens,
            temperature,
            priority,
            seed,
            request,
            requests_json,
            host_budget,
            vram_budget,
            headroom,
            performance_profile,
            runtime_config,
            use_promoted,
            confirm,
            json,
        } => run_schedule_continuous(
            model,
            context,
            batch,
            ubatch,
            device,
            gpu_layers,
            kv_type_k,
            kv_type_v,
            flash_attn,
            policy,
            max_active,
            max_queue,
            max_batch_tokens,
            max_prefill_tokens,
            max_iterations,
            max_tokens,
            temperature,
            priority,
            seed,
            request,
            requests_json,
            host_budget,
            vram_budget,
            headroom,
            performance_profile,
            runtime_config,
            use_promoted,
            confirm,
            json,
        ),
        other => run_schedule_batch(other),
    }
}

fn run_schedule_batch(command: ScheduleCommands) -> anyhow::Result<()> {
    let ScheduleCommands::Run {
        model,
        context,
        batch,
        ubatch,
        device,
        gpu_layers,
        kv_type_k,
        kv_type_v,
        flash_attn,
        policy,
        staged_layers,
        staged_budget,
        staged_auto,
        max_batch_requests,
        max_queue,
        max_tokens,
        priority,
        temperature,
        top_k,
        top_p,
        seed,
        request,
        requests_json,
        host_budget,
        vram_budget,
        headroom,
        performance_profile,
        json,
    } = command else { unreachable!("run_schedule_batch requires Run") };
    if request.is_empty() && requests_json.is_none() {
        return Err(anyhow::anyhow!(
            "provide at least one --request or --requests-json"
        ));
    }
    let policy = ramforge_runtime::runtime_intel::SchedulerPolicy::parse(&policy)
        .ok_or_else(|| anyhow::anyhow!("unknown scheduler policy {policy:?}"))?;
    let headroom_bytes = parse_memory_size(&headroom)
        .map_err(|error| anyhow::anyhow!("invalid --headroom: {error}"))?;
    let defaults = ScheduleRequestInput {
        prompt: String::new(),
        max_tokens,
        priority,
        temperature,
        top_k,
        top_p,
        seed,
        stop_tokens: Vec::new(),
        deadline_ms: None,
    };
    let mut request_inputs = Vec::new();
    if let Some(path) = requests_json.as_ref() {
        request_inputs.extend(schedule_requests_from_json(path, &defaults)?);
    }
    for (index, prompt) in request.iter().enumerate() {
        request_inputs.push(ScheduleRequestInput {
            prompt: prompt.clone(),
            max_tokens,
            priority,
            temperature,
            top_k,
            top_p,
            seed: seed.wrapping_add(index as u64),
            stop_tokens: Vec::new(),
            deadline_ms: None,
        });
    }
    if request_inputs.is_empty() {
        return Err(anyhow::anyhow!("no scheduler requests were parsed"));
    }
    if request_inputs.len() > 256 {
        return Err(anyhow::anyhow!("scheduler supports at most 256 requests"));
    }
    if request_inputs.len() > max_queue {
        return Err(anyhow::anyhow!(
            "{} requests exceed --max-queue {max_queue}",
            request_inputs.len()
        ));
    }
    let sequences = u32::try_from(request_inputs.len()).unwrap_or(u32::MAX);
    let format_k = ramforge_runtime::KvCacheType::parse(&kv_type_k)
        .map_err(|error| anyhow::anyhow!(error))?;
    let format_v = ramforge_runtime::KvCacheType::parse(&kv_type_v)
        .map_err(|error| anyhow::anyhow!(error))?;
    let flash = ramforge_runtime::FlashAttentionMode::parse(&flash_attn)
        .map_err(|error| anyhow::anyhow!(error))?;
    let context_config = ramforge_runtime::ContextConfig {
        kv_type_k: Some(format_k),
        kv_type_v: Some(format_v),
        flash_attn: Some(flash),
        batch_tokens: Some(batch),
        ubatch_tokens: Some(ubatch),
        sequence_max: Some(sequences),
        ..ramforge_runtime::ContextConfig::default()
    };
    context_config.validate().map_err(|error| anyhow::anyhow!(error))?;
    let threads = resolve_thread_count(0)?;
    let inputs = collect_adaptive_inputs(
        &model,
        None,
        context,
        batch,
        threads,
        &context_config,
        None,
    )?;
    let architecture = kv_architecture_for(&inputs.gguf, &inputs.model)?;
    let requirements = memory_requirements(&inputs, context, batch, &context_config)?;
    let target_device = if gpu_layers == 0 {
        "cpu".to_string()
    } else {
        device.clone()
    };
    let plan = RuntimePlan::resolve_with_context(
        &inputs.machine,
        &requirements,
        inputs.model.path.as_deref().unwrap_or_default(),
        RuntimeProfileKind::MaximumPerformance,
        &ramforge_runtime::CustomRuntimeRequest {
            context_tokens: Some(context),
            batch_tokens: Some(batch),
            threads: Some(threads),
            load_mode: Some("mmap".to_string()),
            no_repack: Some(false),
            device: Some(target_device),
            gpu_layers: Some(gpu_layers),
        },
        &context_config,
    )
    .map_err(|error| anyhow::anyhow!(error))?;
    let max_request_tokens = request_inputs
        .iter()
        .map(|request| request.max_tokens)
        .max()
        .unwrap_or(1);
    let executable = ramforge_runtime::execution_intel::ExecutableConfiguration::from_runtime_plan(
        &plan,
        &inputs.model,
        &inputs.hardware,
        max_request_tokens,
    );
    let mut store = match performance_profile.as_ref() {
        Some(path) => ramforge_runtime::PerformanceProfileStore::load(path)
            .map_err(|error| anyhow::anyhow!(error))?,
        None => ramforge_runtime::PerformanceProfileStore::default(),
    };
    let quality_ready = execution_kv_quality_allows(&store, &inputs, &executable).is_ok();
    if !quality_ready {
        return Err(anyhow::anyhow!(
            "scheduler quality gate is not satisfied: {}",
            execution_kv_quality_allows(&store, &inputs, &executable).unwrap_err()
        ));
    }
    let mut base_config = executable.clone();
    base_config.sequence_max = 1;
    base_config.kv_unified = executable.kv_unified;
    let base_estimate = estimate_for_execution_config(&inputs, &base_config)?;
    let (working_set, _, _, _) = runtime_working_set(
        &model,
        context,
        sequences,
        format_k,
        format_v,
    )?;
    let host_total = inputs
        .hardware
        .available_ram_bytes
        .or(inputs.hardware.total_ram_bytes)
        .ok_or_else(|| anyhow::anyhow!("host memory is unobservable"))?;
    let vram_total = if gpu_layers > 0 {
        inputs
            .hardware
            .best_executable_gpu()
            .and_then(|gpu| gpu.free_bytes)
            .ok_or_else(|| anyhow::anyhow!("VRAM free memory is unobservable"))?
    } else {
        0
    };
    let total_layers = inputs.model.layer_count.unwrap_or(1).max(1) as u32;
    let layer_share_bps = if gpu_layers > 0 {
        u64::from(gpu_layers.min(total_layers)) * 10_000 / u64::from(total_layers)
    } else {
        0
    };
    let base_kv_device = base_estimate
        .kv_cache_bytes
        .saturating_mul(layer_share_bps)
        / 10_000;
    let base_kv_host = base_estimate.kv_cache_bytes.saturating_sub(base_kv_device);
    let base_non_kv_host = base_estimate.host_required_bytes.saturating_sub(base_kv_host);
    let base_non_kv_vram = base_estimate.vram_required_bytes.saturating_sub(base_kv_device);
    let host_limit = match host_budget.as_deref() {
        Some(value) => parse_memory_size(value)
            .map_err(|error| anyhow::anyhow!("invalid --host-budget: {error}"))?,
        None => host_total.saturating_sub(base_non_kv_host),
    };
    let vram_limit = match vram_budget.as_deref() {
        Some(value) => parse_memory_size(value)
            .map_err(|error| anyhow::anyhow!("invalid --vram-budget: {error}"))?,
        None => vram_total.saturating_sub(base_non_kv_vram),
    };
    let limits = ramforge_runtime::runtime_intel::DualBudgetLimits::new(
        Some(host_limit),
        Some(vram_limit),
    )
    .with_headroom(headroom_bytes, if gpu_layers > 0 { headroom_bytes } else { 0 });
    let mut admission = ramforge_runtime::runtime_intel::DualAdmission::new(limits);
    let kv_total = architecture
        .estimate(format_k, format_v, u64::from(context), u64::from(sequences))
        .map_err(|error| anyhow::anyhow!(error))?
        .total_bytes;
    let per_request_kv = kv_total / u64::from(sequences.max(1));
    let per_sequence_context = architecture
        .estimate(format_k, format_v, u64::from(context), u64::from(sequences))
        .map_err(|error| anyhow::anyhow!(error))?
        .allocated_context_tokens_per_sequence;
    let vram_share = per_request_kv.saturating_mul(layer_share_bps) / 10_000;
    let tokenizer_set =
        discover_model_set(&model).map_err(|error| anyhow::anyhow!(error))?;
    let tokenizer_gguf = tokenizer_set.merged_model();
    let tokenizer = Tokenizer::from_gguf(&tokenizer_gguf)
        .map_err(|error| anyhow::anyhow!(error))?;
    let mut scheduler = ramforge_runtime::runtime_intel::Scheduler::new(
        ramforge_runtime::runtime_intel::SchedulerConfig {
            policy,
            max_queue,
            max_batch_requests,
            max_batch_tokens: batch,
            ..ramforge_runtime::runtime_intel::SchedulerConfig::default()
        },
    )
    .map_err(|error| anyhow::anyhow!(error))?;
    for (index, request) in request_inputs.iter().enumerate() {
        let prompt_tokens = tokenizer.encode(&request.prompt, true);
        let spec = ramforge_runtime::runtime_intel::RequestSpec {
            request_id: index as u64 + 1,
            prompt: request.prompt.clone(),
            prompt_tokens: u32::try_from(prompt_tokens.len()).unwrap_or(u32::MAX),
            max_tokens: request.max_tokens,
            priority: request.priority,
            deadline_ms: request.deadline_ms,
            sampling: ramforge_runtime::runtime_intel::scheduler::SamplingSpec {
                temperature: request.temperature,
                top_k: request.top_k,
                top_p: request.top_p,
                seed: request.seed,
            },
            stop_tokens: request.stop_tokens.clone(),
            estimated_host_bytes: per_request_kv.saturating_sub(vram_share),
            estimated_vram_bytes: vram_share,
        };
        if let Err(reason) = spec.validate() {
            scheduler
                .reject_unvalidated(spec, ramforge_runtime::profiling::now_unix_ms().unwrap_or(0), &reason)
                .map_err(|error| anyhow::anyhow!(error))?;
            continue;
        }
        let now_ms = ramforge_runtime::profiling::now_unix_ms().unwrap_or(0);
        if u64::from(spec.prompt_tokens) >= per_sequence_context {
            scheduler
                .reject(
                    spec,
                    now_ms,
                    &format!(
                        "prompt {} tokens fills per-sequence context {}",
                        prompt_tokens.len(),
                        per_sequence_context
                    ),
                )
                .map_err(|error| anyhow::anyhow!(error))?;
        } else {
            scheduler
                .submit(spec, now_ms)
                .map_err(|error| anyhow::anyhow!(error))?;
        }
    }
    let staged_layer_list = if staged_layers.trim().is_empty() {
        Vec::new()
    } else {
        staged_layers
            .split(',')
            .map(|value| {
                value
                    .trim()
                    .parse::<u32>()
                    .map_err(|error| anyhow::anyhow!("invalid --staged-layers: {error}"))
            })
            .collect::<anyhow::Result<Vec<_>>>()?
    };
    let staged_budget_bytes = staged_budget
        .as_deref()
        .map(parse_memory_size)
        .transpose()
        .map_err(|error| anyhow::anyhow!("invalid --staged-budget: {error}"))?;
    let mut service = ramforge_runtime::InferenceService::new(plan)
        .map_err(|error| anyhow::anyhow!(error))?;
    if staged_auto || !staged_layer_list.is_empty() || staged_budget_bytes.is_some() {
        service = service.with_staging_request(ramforge_runtime::staging_plan::StagingRequest {
            layers: staged_layer_list,
            budget_bytes: staged_budget_bytes,
            auto: staged_auto,
            safety_margin_bytes:
                ramforge_runtime::staging_plan::DEFAULT_STAGING_SAFETY_MARGIN_BYTES,
        });
    }
    service.load().map_err(|error| anyhow::anyhow!(error))?;
    service
        .ensure_session()
        .map_err(|error| anyhow::anyhow!(error))?;
    let resources = runtime_resources(&working_set, sequences, gpu_layers);
    let tiers = runtime_tiers(
        host_total,
        vram_total.max(1),
        Some(0),
        Some(0),
    );
    let oversized = ramforge_runtime::runtime_intel::plan_oversized(
        &ramforge_runtime::runtime_intel::OversizedPlanInput {
            working_set: &working_set,
            host_budget_bytes: host_total,
            vram_budget_bytes: vram_total,
            headroom_bytes,
            gpu_layers,
            controlled_layer_streaming_supported: false,
        },
    );
    let unified = ramforge_runtime::runtime_intel::UnifiedPlanner::new(
        ramforge_runtime::runtime_intel::CapabilityMatrix::pinned(),
    );
    let storage = runtime_storage(&model, None);
    let mut batch_reports = Vec::new();
    let mut batch_membership = Vec::<Vec<u64>>::new();
    let mut batches = 0u32;
    let mut panic_seen = false;
    let mut batch_cap_reached = false;
    let start_ms = ramforge_runtime::profiling::now_unix_ms().unwrap_or(0);
    loop {
        let unified_plan = unified
            .plan(
                &mut scheduler,
                &mut admission,
                &resources,
                &tiers,
                &working_set,
                Some(&storage),
                ramforge_runtime::runtime_intel::ResidencyObjective::MinLatency,
                ramforge_runtime::runtime_intel::IoObjective::Balanced,
                oversized.selected,
                batch as u64 * 1024,
                2,
                ramforge_runtime::profiling::now_unix_ms().unwrap_or(start_ms),
                true,
            )
            .map_err(|error| anyhow::anyhow!(error))?;
        let Some(batch_plan) = unified_plan.batch else {
            scheduler.fail_pending(
                ramforge_runtime::profiling::now_unix_ms().unwrap_or(start_ms),
                "no batch could be admitted; queue, policy or memory constraints blocked progress",
            );
            break;
        };
        scheduler
            .start_batch(
                &batch_plan,
                ramforge_runtime::profiling::now_unix_ms().unwrap_or(start_ms),
            )
            .map_err(|error| anyhow::anyhow!(error))?;
        for spec in &batch_plan.requests {
            scheduler.mark_decoding(
                spec.request_id,
                ramforge_runtime::profiling::now_unix_ms().unwrap_or(start_ms),
            );
        }
        batches = batches.saturating_add(1);
        batch_membership.push(
            batch_plan
                .requests
                .iter()
                .map(|spec| spec.request_id)
                .collect(),
        );
        let requests = batch_plan
            .requests
            .iter()
            .map(|spec| ramforge_runtime::BatchedGenerationRequest {
                prompt: spec.prompt.clone(),
                max_tokens: spec.max_tokens,
                temperature: spec.sampling.temperature,
                top_k: spec.sampling.top_k,
                top_p: spec.sampling.top_p,
                seed: spec.sampling.seed,
                stop_tokens: spec.stop_tokens.clone(),
            })
            .collect::<Vec<_>>();
        let generation = catch_unwind(AssertUnwindSafe(|| service.batched_generate(&requests)));
        let outcome = match generation {
            Ok(Ok(report)) => {
                batch_reports.push(report.clone());
                batch_plan
                    .requests
                    .iter()
                    .enumerate()
                    .map(|(batch_index, spec)| {
                        let output = report
                            .outputs
                            .iter()
                            .find(|output| output.request_index == batch_index);
                        ramforge_runtime::runtime_intel::BatchOutcome {
                            request_id: spec.request_id,
                            tokens: output.map(|output| output.tokens.clone()).unwrap_or_default(),
                            text: output.and_then(|output| output.text.clone()),
                            stop_reason: output.map(|output| output.stop_reason.clone()),
                            error: output
                                .is_none()
                                .then_some("batched output missing".to_string()),
                            first_token_ms: output
                                .and_then(|output| output.first_token_ns)
                                .map(|ns| ns / 1_000_000),
                        }
                    })
                    .collect::<Vec<_>>()
            }
            Ok(Err(error)) => batch_plan
                .requests
                .iter()
                .map(|spec| ramforge_runtime::runtime_intel::BatchOutcome {
                    request_id: spec.request_id,
                    tokens: Vec::new(),
                    text: None,
                    stop_reason: None,
                    error: Some(error.to_string()),
                    first_token_ms: None,
                })
                .collect(),
            Err(_) => {
                panic_seen = true;
                batch_plan
                    .requests
                    .iter()
                    .map(|spec| ramforge_runtime::runtime_intel::BatchOutcome {
                        request_id: spec.request_id,
                        tokens: Vec::new(),
                        text: None,
                        stop_reason: None,
                        error: Some("native generation panicked".to_string()),
                        first_token_ms: None,
                    })
                    .collect()
            }
        };
        scheduler.complete_batch(
            &batch_plan,
            &outcome,
            ramforge_runtime::profiling::now_unix_ms().unwrap_or(start_ms),
            &mut admission,
        );
        if batches >= 64 {
            batch_cap_reached = true;
            break;
        }
    }
    if panic_seen {
        scheduler.fail_pending(
            ramforge_runtime::profiling::now_unix_ms().unwrap_or(start_ms),
            "native execution panicked; remaining requests were not started",
        );
    }
    if batch_cap_reached {
        scheduler.fail_pending(
            ramforge_runtime::profiling::now_unix_ms().unwrap_or(start_ms),
            "scheduler batch cap reached before request could run",
        );
    }
    let staged_layers = service.staged_layers().to_vec();
    let staging_status = service.staging_lifecycle();
    let records = scheduler.records().cloned().collect::<Vec<_>>();
    let completed = records
        .iter()
        .filter(|record| record.state == ramforge_runtime::runtime_intel::RequestState::Completed)
        .count() as u32;
    let failed = records
        .iter()
        .filter(|record| record.state == ramforge_runtime::runtime_intel::RequestState::Failed)
        .count() as u32;
    let cancelled = records
        .iter()
        .filter(|record| record.state == ramforge_runtime::runtime_intel::RequestState::Cancelled)
        .count() as u32;
    let expired = records
        .iter()
        .filter(|record| record.state == ramforge_runtime::runtime_intel::RequestState::Expired)
        .count() as u32;
    let total_generated_tokens = records
        .iter()
        .map(|record| record.output_tokens.len() as u64)
        .sum::<u64>();
    let prefill_ns = batch_reports.iter().map(|report| report.prefill_ns).sum::<u64>();
    let decode_ns = batch_reports.iter().map(|report| report.decode_ns).sum::<u64>();
    let snapshot = admission.snapshot();
    let summaries = records
        .iter()
        .map(|record| ramforge_runtime::runtime_intel::RequestRunSummary {
            request_id: record.spec.request_id,
            priority: record.spec.priority,
            prompt_tokens: record.spec.prompt_tokens,
            max_tokens: record.spec.max_tokens,
            state: format!("{:?}", record.state).to_ascii_lowercase(),
            generated_tokens: record.output_tokens.len() as u32,
            stop_reason: record.stop_reason.clone(),
            queue_wait_ms: record.selected_at_ms.map(|selected| selected.saturating_sub(record.submitted_at_ms)),
            first_token_ms: record.first_token_latency_ms(),
            completion_ms: record.completion_latency_ms(),
            deadline_ms: record
                .deadline_at_ms
                .map(|deadline| deadline.saturating_sub(record.submitted_at_ms)),
            deadline_missed: record
                .deadline_at_ms
                .zip(record.completed_at_ms)
                .is_some_and(|(deadline, completed)| completed > deadline),
            error: record.error.clone(),
        })
        .collect::<Vec<_>>();
    let run = ramforge_runtime::runtime_intel::SchedulerRunRecord {
        schema_version: ramforge_runtime::runtime_intel::RUNTIME_REGISTRY_SCHEMA_VERSION,
        model_fingerprint: inputs.model.fingerprint.clone(),
        hardware_fingerprint: inputs.hardware.fingerprint.clone(),
        backend: executable.backend.clone(),
        device_id: executable.device_id.clone(),
        policy,
        requests: records.len() as u32,
        batches,
        batch_request_ids: batch_membership.clone(),
        staged_layers: staged_layers.clone(),
        completed,
        failed,
        cancelled,
        expired,
        admitted: snapshot.admitted,
        rejected: snapshot.rejected,
        host_reserved_peak_bytes: snapshot.host_peak_bytes,
        vram_reserved_peak_bytes: snapshot.vram_peak_bytes,
        total_generated_tokens,
        prefill_ns,
        decode_ns,
        summaries: summaries.clone(),
        captured_at_unix_ms: ramforge_runtime::profiling::now_unix_ms(),
        limitations: vec![
            "scheduler admission uses analytical per-request KV estimates".to_string(),
            "batched generation is benchmark-oriented, not a production daemon".to_string(),
            "no pause/resume or dynamic KV relocation is claimed".to_string(),
        ],
    };
    if let Some(path) = performance_profile.as_ref() {
        store
            .runtime
            .record_scheduler(run.clone())
            .map_err(|error| anyhow::anyhow!(error))?;
        store.save(path).map_err(|error| anyhow::anyhow!(error))?;
    }
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "run": run,
                "batches": batch_reports,
                "batch_request_ids": batch_membership,
                "staged_layers": staged_layers,
                "staging_status": staging_status,
                "unified_explanations": batch_reports.iter().map(|report| &report.notes).collect::<Vec<_>>(),
                "admission": snapshot,
                "quality_ready": quality_ready,
            }))?
        );
    } else {
        println!(
            "Schedule: policy={} requests={} batches={} completed={} failed={} admitted={} rejected={} tokens={} prefill_ms={:.3} decode_ms={:.3}",
            policy.label(),
            records.len(),
            batches,
            completed,
            failed,
            snapshot.admitted,
            snapshot.rejected,
            total_generated_tokens,
            prefill_ns as f64 / 1_000_000.0,
            decode_ns as f64 / 1_000_000.0
        );
        for summary in &summaries {
            println!(
                "  request={} state={} tokens={} queue_ms={:?} first_ms={:?} completion_ms={:?} deadline_ms={:?} missed={} stop={:?} error={:?}",
                summary.request_id,
                summary.state,
                summary.generated_tokens,
                summary.queue_wait_ms,
                summary.first_token_ms,
                summary.completion_ms,
                summary.deadline_ms,
                summary.deadline_missed,
                summary.stop_reason,
                summary.error
            );
        }
    }
    if panic_seen {
        return Err(anyhow::anyhow!(
            "native generation panicked; affected batch was marked failed and reservations were released"
        ));
    }
    if failed > 0 || expired > 0 {
        return Err(anyhow::anyhow!(
            "scheduler completed with {failed} failed and {expired} expired request(s); inspect the report"
        ));
    }
    Ok(())
}

fn residency_objective(value: &str) -> Option<ramforge_runtime::runtime_intel::ResidencyObjective> {
    Some(match value.trim().to_ascii_lowercase().as_str() {
        "min-latency" | "latency" => ramforge_runtime::runtime_intel::ResidencyObjective::MinLatency,
        "max-throughput" | "throughput" => ramforge_runtime::runtime_intel::ResidencyObjective::MaxThroughput,
        "min-memory" | "memory" => ramforge_runtime::runtime_intel::ResidencyObjective::MinMemoryPressure,
        "min-transfer" | "transfer" => ramforge_runtime::runtime_intel::ResidencyObjective::MinTransfer,
        "max-feasibility" | "feasibility" => ramforge_runtime::runtime_intel::ResidencyObjective::MaxFeasibility,
        "balanced" => ramforge_runtime::runtime_intel::ResidencyObjective::Balanced,
        _ => return None,
    })
}

fn io_objective(value: &str) -> Option<ramforge_runtime::runtime_intel::IoObjective> {
    Some(match value.trim().to_ascii_lowercase().as_str() {
        "min-latency" | "latency" => ramforge_runtime::runtime_intel::IoObjective::MinLatency,
        "max-throughput" | "throughput" => ramforge_runtime::runtime_intel::IoObjective::MaxThroughput,
        "min-memory" | "memory" => ramforge_runtime::runtime_intel::IoObjective::MinMemory,
        "balanced" => ramforge_runtime::runtime_intel::IoObjective::Balanced,
        _ => return None,
    })
}

fn residency_transfer_loop(
    engine: &ramforge_runtime::staging::Engine,
    host_source: &ramforge_runtime::staging::StagingBuffer,
    device: &ramforge_runtime::staging::StagingBuffer,
    host_destination: &ramforge_runtime::staging::StagingBuffer,
    bytes: u64,
    iterations: u32,
    warmup: u32,
    direction: &str,
) -> Result<(Vec<u64>, Vec<u64>), String> {
    for _ in 0..warmup {
        if direction != "d2h" {
            engine
                .submit(
                    host_source,
                    0,
                    device,
                    0,
                    bytes,
                    ramforge_runtime::staging::Direction::HostToDevice,
                )
                .map_err(|error| format!("warmup h2d submit: {error}"))?;
            engine
                .wait()
                .map_err(|error| format!("warmup h2d wait: {error}"))?;
        } else {
            engine
                .submit(
                    host_source,
                    0,
                    device,
                    0,
                    bytes,
                    ramforge_runtime::staging::Direction::HostToDevice,
                )
                .map_err(|error| format!("warmup prime submit: {error}"))?;
            engine
                .wait()
                .map_err(|error| format!("warmup prime wait: {error}"))?;
        }
        if direction != "h2d" {
            engine
                .submit(
                    device,
                    0,
                    host_destination,
                    0,
                    bytes,
                    ramforge_runtime::staging::Direction::DeviceToHost,
                )
                .map_err(|error| format!("warmup d2h submit: {error}"))?;
            engine
                .wait()
                .map_err(|error| format!("warmup d2h wait: {error}"))?;
        }
    }
    let mut h2d_ns = Vec::new();
    let mut d2h_ns = Vec::new();
    for _ in 0..iterations {
        if direction != "d2h" {
            let started = Instant::now();
            engine
                .submit(
                    host_source,
                    0,
                    device,
                    0,
                    bytes,
                    ramforge_runtime::staging::Direction::HostToDevice,
                )
                .map_err(|error| format!("submit h2d: {error}"))?;
            engine.wait().map_err(|error| format!("wait h2d: {error}"))?;
            h2d_ns.push(started.elapsed().as_nanos() as u64);
        } else if h2d_ns.is_empty() {
            engine
                .submit(
                    host_source,
                    0,
                    device,
                    0,
                    bytes,
                    ramforge_runtime::staging::Direction::HostToDevice,
                )
                .map_err(|error| format!("prime h2d: {error}"))?;
            engine.wait().map_err(|error| format!("wait prime h2d: {error}"))?;
        }
        if direction != "h2d" {
            let started = Instant::now();
            engine
                .submit(
                    device,
                    0,
                    host_destination,
                    0,
                    bytes,
                    ramforge_runtime::staging::Direction::DeviceToHost,
                )
                .map_err(|error| format!("submit d2h: {error}"))?;
            engine.wait().map_err(|error| format!("wait d2h: {error}"))?;
            d2h_ns.push(started.elapsed().as_nanos() as u64);
        }
    }
    Ok((h2d_ns, d2h_ns))
}

fn run_residency(command: ResidencyCommands) -> anyhow::Result<()> {
    match command {
        ResidencyCommands::Capabilities { json } => {
            let matrix = ramforge_runtime::runtime_intel::CapabilityMatrix::pinned();
            if json {
                println!("{}", serde_json::to_string_pretty(&matrix)?);
            } else {
                println!("Native pin: {}", matrix.native_pin);
                for contract in &matrix.contracts {
                    println!(
                        "  {:?}: {:?} observable={} preconditions={}",
                        contract.operation,
                        contract.status,
                        contract.observable,
                        contract.preconditions.join(", ")
                    );
                }
                for limitation in &matrix.limitations {
                    println!("  limitation: {limitation}");
                }
            }
            Ok(())
        }
        ResidencyCommands::Plan {
            model,
            ram,
            vram,
            gpu_layers,
            context,
            kv_type_k,
            kv_type_v,
            objective,
            performance_profile,
            json,
        } => {
            let objective = residency_objective(&objective)
                .ok_or_else(|| anyhow::anyhow!("unknown residency objective {objective:?}"))?;
            let ram_bytes = ram
                .as_deref()
                .map(parse_memory_size)
                .transpose()
                .map_err(|error| anyhow::anyhow!("invalid --ram: {error}"))?;
            let vram_bytes = vram
                .as_deref()
                .map(parse_memory_size)
                .transpose()
                .map_err(|error| anyhow::anyhow!("invalid --vram: {error}"))?;
            let format_k = ramforge_runtime::KvCacheType::parse(&kv_type_k)
                .map_err(|error| anyhow::anyhow!(error))?;
            let format_v = ramforge_runtime::KvCacheType::parse(&kv_type_v)
                .map_err(|error| anyhow::anyhow!(error))?;
            let machine = collect_machine_profile(&MachineProfileConfig {
                model_path: Some(model.clone()),
                ..MachineProfileConfig::default()
            });
            let hardware = ramforge_runtime::hardware_profile(&machine);
            let host_available = machine.memory.os_available_bytes.as_ref().copied();
            let host = ram_bytes
                .or(host_available)
                .unwrap_or(0);
            let host_pressure = hardware
                .total_ram_bytes
                .zip(host_available)
                .and_then(|(total, available)| {
                    (total > 0)
                        .then_some(((total.saturating_sub(available)) * 10_000 / total) as u32)
                });
            let gpu_free = hardware.gpus.first().and_then(|gpu| gpu.free_bytes);
            let gpu_total = hardware.gpus.first().and_then(|gpu| gpu.total_bytes);
            let vram_total = vram_bytes.or(gpu_free).unwrap_or(0);
            let vram_pressure = gpu_total.zip(gpu_free).and_then(|(total, free)| {
                (total > 0).then_some(((total.saturating_sub(free)) * 10_000 / total) as u32)
            });
            let (working_set, _, profile, _) = runtime_working_set(
                &model,
                context,
                1,
                format_k,
                format_v,
            )?;
            let resources = runtime_resources(&working_set, 0, gpu_layers);
            let tiers = runtime_tiers(
                host.max(1),
                vram_total.max(1),
                host_pressure,
                vram_pressure,
            );
            let planner = ramforge_runtime::runtime_intel::ResidencyPlanner::new(
                ramforge_runtime::runtime_intel::CapabilityMatrix::pinned(),
            );
            let mut plan = planner.plan(&resources, &tiers, objective);
            let mut store = match performance_profile.as_ref() {
                Some(path) => ramforge_runtime::PerformanceProfileStore::load(path)
                    .map_err(|error| anyhow::anyhow!(error))?,
                None => ramforge_runtime::PerformanceProfileStore::default(),
            };
            if let Some(observation) = store
                .kv
                .allocations
                .iter()
                .filter(|observation| {
                    observation.model_fingerprint == profile.fingerprint
                        && observation.hardware_fingerprint == hardware.fingerprint
                        && observation.context_tokens == context
                        && observation.sequences == 1
                })
                .max_by_key(|observation| observation.captured_at_unix_ms)
            {
                if let Some(native) = observation.native_context_bytes {
                    let estimated = working_set.kv_bytes;
                    let error_bps = if native == 0 {
                        None
                    } else {
                        Some(
                            ((estimated as i128 - native as i128) * 10_000 / native as i128)
                                as i64,
                        )
                    };
                    plan.explanations.push(format!(
                        "latest native KV allocation {} bytes vs planner estimate {} bytes (error {:?} bps)",
                        native, estimated, error_bps
                    ));
                    if error_bps.is_some_and(|error| error.abs() > 500) {
                        plan.limitations.push(
                            "planner KV estimate differs from latest native allocation by more than 5%"
                                .to_string(),
                        );
                    }
                }
            }
            if let Some(path) = performance_profile.as_ref() {
                store.register_model(&profile);
                store.register_hardware(&hardware);
                store
                    .runtime
                    .record_residency_plan(ramforge_runtime::runtime_intel::ResidencyPlanRecord {
                        schema_version:
                            ramforge_runtime::runtime_intel::RUNTIME_REGISTRY_SCHEMA_VERSION,
                        model_fingerprint: profile.fingerprint.clone(),
                        hardware_fingerprint: Some(hardware.fingerprint.clone()),
                        plan: plan.clone(),
                        captured_at_unix_ms: ramforge_runtime::profiling::now_unix_ms(),
                        limitations: vec![
                            "residency plan is analytical and is not executed by this command"
                                .to_string(),
                            "historical plan records do not imply current residency".to_string(),
                        ],
                    })
                    .map_err(|error| anyhow::anyhow!(error))?;
                store.save(path).map_err(|error| anyhow::anyhow!(error))?;
            }
            if json {
                println!("{}", serde_json::to_string_pretty(&plan)?);
            } else {
                println!(
                    "Residency plan: objective={:?} feasible={} decisions={}",
                    plan.objective,
                    plan.feasible,
                    plan.decisions.len()
                );
                for reason in &plan.infeasible_reasons {
                    println!("  infeasible: {reason}");
                }
                for decision in &plan.decisions {
                    println!(
                        "  {} {:?} -> {:?}: {}",
                        decision.resource_id, decision.current_tier, decision.action, decision.reason
                    );
                }
                for explanation in &plan.explanations {
                    println!("  explanation: {explanation}");
                }
                for limitation in &plan.limitations {
                    println!("  limitation: {limitation}");
                }
            }
            if !plan.feasible {
                return Err(anyhow::anyhow!(
                    "residency plan is infeasible under the supplied host/VRAM budgets"
                ));
            }
            Ok(())
        }
        ResidencyCommands::Moe {
            model,
            capacity_slots,
            json,
        } => {
            let model_set = discover_model_set(&model).map_err(|error| anyhow::anyhow!(error))?;
            let gguf = model_set.merged_model();
            let working_set =
                ramforge_runtime::memory_intel::analyze_moe(&gguf, None, capacity_slots);
            let advice = ramforge_runtime::runtime_intel::moe_residency_advice(
                &working_set,
                &ramforge_runtime::runtime_intel::CapabilityMatrix::pinned(),
            );
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "working_set": working_set,
                        "advice": advice,
                    }))?
                );
            } else {
                println!(
                    "MoE residency: executable={} blocker={} experts={:?} used={:?} capacity_slots={} working_set={:?}",
                    advice.executable,
                    advice.blocker,
                    working_set.expert_count,
                    working_set.expert_used_count,
                    advice.capacity_slots,
                    advice.working_set_bytes
                );
                for note in &advice.notes {
                    println!("  note: {note}");
                }
                for limitation in &advice.limitations {
                    println!("  limitation: {limitation}");
                }
            }
            Ok(())
        }
        ResidencyCommands::Transfer {
            bytes,
            iterations,
            warmup,
            memory,
            direction,
            device_index,
            performance_profile,
            json,
        } => {
            let bytes = parse_memory_size(&bytes)
                .map_err(|error| anyhow::anyhow!("invalid --bytes: {error}"))?;
            if bytes == 0 || bytes > 512 * 1024 * 1024 {
                return Err(anyhow::anyhow!(
                    "transfer bytes must be in 1..=512MiB"
                ));
            }
            if iterations == 0 || iterations > 50 {
                return Err(anyhow::anyhow!(
                    "transfer iterations must be in 1..=50"
                ));
            }
            if warmup > 10 {
                return Err(anyhow::anyhow!("transfer warmup must be at most 10"));
            }
            let memory_type = match memory.trim().to_ascii_lowercase().as_str() {
                "pinned" => ramforge_runtime::staging::MemoryType::PinnedHost,
                "pageable" => ramforge_runtime::staging::MemoryType::PageableHost,
                other => return Err(anyhow::anyhow!("unknown --memory {other:?}")),
            };
            let direction = match direction.trim().to_ascii_lowercase().as_str() {
                "both" => "both",
                "h2d" | "host-to-device" => "h2d",
                "d2h" | "device-to-host" => "d2h",
                other => return Err(anyhow::anyhow!("unknown --direction {other:?}")),
            };
            let engine = ramforge_runtime::staging::Engine::new(device_index)
                .map_err(|error| anyhow::anyhow!("staging engine unavailable: {error}"))?;
            let info = engine
                .info()
                .map_err(|error| anyhow::anyhow!("staging engine info: {error}"))?;
            let mut host_source = engine
                .allocate(memory_type, bytes)
                .map_err(|error| anyhow::anyhow!("allocate host source: {error}"))?;
            let mut host_destination = engine
                .allocate(memory_type, bytes)
                .map_err(|error| anyhow::anyhow!("allocate host destination: {error}"))?;
            let mut device = engine
                .allocate(ramforge_runtime::staging::MemoryType::Device, bytes)
                .map_err(|error| anyhow::anyhow!("allocate device: {error}"))?;
            let mut pattern = vec![0u8; bytes as usize];
            for (index, value) in pattern.iter_mut().enumerate() {
                *value = (index % 251) as u8;
            }
            host_source
                .write_host(0, &pattern)
                .map_err(|error| anyhow::anyhow!("write host source: {error}"))?;
            let transition_started = ramforge_runtime::profiling::now_unix_ms().unwrap_or(0);
            let mut ledger = ramforge_runtime::runtime_intel::TransitionLedger::default();
            let staging_resource = ramforge_runtime::runtime_intel::ResourceDescriptor {
                id: format!("staging:{bytes}"),
                kind: ramforge_runtime::runtime_intel::ResourceKind::Staging,
                model_fingerprint: None,
                bytes,
                current_tier: ramforge_runtime::runtime_intel::MemoryTier::HostRam,
                allowed_tiers: vec![
                    ramforge_runtime::runtime_intel::MemoryTier::HostRam,
                    ramforge_runtime::runtime_intel::MemoryTier::Vram,
                ],
                state: ramforge_runtime::runtime_intel::ResidencyState::Resident,
                priority: 128,
                access_count: 1,
                last_access_ms: Some(transition_started),
                estimated_transfer_ns: None,
                estimated_reload_ns: None,
                immutable: false,
                pinned: false,
                active_requests: 0,
                reconstructable: true,
                dependencies: Vec::new(),
                provenance: "residency transfer benchmark".to_string(),
            };
            let transition_index = ledger
                .begin(
                    &staging_resource,
                    ramforge_runtime::runtime_intel::MemoryTier::Vram,
                    ramforge_runtime::runtime_intel::ResidencyOperation::HostToDeviceTransfer,
                    &ramforge_runtime::runtime_intel::CapabilityMatrix::pinned(),
                    transition_started,
                )
                .ok();
            let (h2d_ns, d2h_ns) = match residency_transfer_loop(
                &engine,
                &host_source,
                &device,
                &host_destination,
                bytes,
                iterations,
                warmup,
                direction,
            ) {
                Ok(values) => values,
                Err(error) => {
                    if let Some(index) = transition_index {
                        let _ = ledger.fail(
                            index,
                            ramforge_runtime::profiling::now_unix_ms()
                                .unwrap_or(transition_started),
                            error.clone(),
                        );
                    }
                    return Err(anyhow::anyhow!(error));
                }
            };
            let mut verify = vec![0u8; bytes as usize];
            if let Err(error) = host_destination.read_host(0, &mut verify) {
                if let Some(index) = transition_index {
                    let _ = ledger.fail(
                        index,
                        ramforge_runtime::profiling::now_unix_ms().unwrap_or(transition_started),
                        error.to_string(),
                    );
                }
                return Err(anyhow::anyhow!("read host destination: {error}"));
            }
            let verified = direction == "h2d" || verify == pattern;
            if let Some(index) = transition_index {
                let completed_at = ramforge_runtime::profiling::now_unix_ms()
                    .unwrap_or(transition_started);
                if verified {
                    let _ = ledger.complete(index, completed_at);
                } else {
                    let _ = ledger.fail(index, completed_at, "transfer verification failed");
                }
            }
            let total_ns = h2d_ns.iter().chain(d2h_ns.iter()).copied().sum::<u64>();
            let total_bytes = (h2d_ns.len() + d2h_ns.len()) as u64 * bytes;
            let report = serde_json::json!({
                "engine": {
                    "device_index": info.device_index,
                    "device_name": info.device_name(),
                    "driver_version": info.driver_version,
                    "runtime_version": info.runtime_version,
                },
                "memory_type": format!("{:?}", memory_type),
                "direction": direction,
                "bytes": bytes,
                "iterations": iterations,
                "warmup_iterations": warmup,
                "verified": verified,
                "h2d_ns": h2d_ns,
                "d2h_ns": d2h_ns,
                "total_ns": total_ns,
                "total_bytes": total_bytes,
                "effective_bytes_per_second": if total_ns == 0 { serde_json::Value::Null } else { serde_json::json!(total_bytes as f64 / (total_ns as f64 / 1e9)) },
                "transition": ledger.records(),
                "stats": engine.stats().ok().map(|stats| serde_json::json!({
                    "allocation_requests": stats.allocation_requests,
                    "allocation_successes": stats.allocation_successes,
                    "allocation_failures": stats.allocation_failures,
                    "released": stats.released,
                    "current_bytes": stats.current_bytes,
                    "high_water_bytes": stats.high_water_bytes,
                    "transfer_requests": stats.transfer_requests,
                    "transfer_completed": stats.transfer_completed,
                    "transfer_failed": stats.transfer_failed,
                    "transfer_bytes": stats.transfer_bytes,
                    "last_duration_ns": stats.last_duration_ns,
                    "total_duration_ns": stats.total_duration_ns,
                })),
            });
            if let Some(path) = performance_profile.as_ref() {
                let mut store = ramforge_runtime::PerformanceProfileStore::load(path)
                    .map_err(|error| anyhow::anyhow!(error))?;
                store
                    .runtime
                    .record_residency(ramforge_runtime::runtime_intel::ResidencyRunRecord {
                        schema_version: ramforge_runtime::runtime_intel::RUNTIME_REGISTRY_SCHEMA_VERSION,
                        operation: format!("{direction}:{memory_type:?}"),
                        backend: "gpu".to_string(),
                        device_id: info.device_name(),
                        source_tier: "host".to_string(),
                        destination_tier: "vram".to_string(),
                        bytes,
                        iterations,
                        warmup_iterations: warmup,
                        duration_ns: Some(total_ns),
                        effective_bytes_per_second: if total_ns == 0 { None } else { Some(total_bytes as f64 / (total_ns as f64 / 1e9)) },
                        verified,
                        error: None,
                        captured_at_unix_ms: ramforge_runtime::profiling::now_unix_ms(),
                        limitations: vec![
                            "microbenchmark only; not end-to-end inference throughput".to_string(),
                            "source and destination buffers are explicit staging buffers".to_string(),
                        ],
                    })
                    .map_err(|error| anyhow::anyhow!(error))?;
                store.save(path).map_err(|error| anyhow::anyhow!(error))?;
            }
            let _ = (&mut host_source, &mut host_destination, &mut device);
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "Residency transfer: {} {} bytes x{} verified={} total={:.3}ms effective={:.2} GB/s",
                    direction,
                    bytes,
                    iterations,
                    verified,
                    total_ns as f64 / 1e6,
                    total_bytes as f64 / (total_ns as f64 / 1e9) / 1e9
                );
            }
            if !verified {
                return Err(anyhow::anyhow!(
                    "transfer verification failed; the transition was marked failed"
                ));
            }
            Ok(())
        }
    }
}

fn run_orchestrate(command: OrchestrateCommands) -> anyhow::Result<()> {
    match command {
        OrchestrateCommands::Shadow {
            model,
            ram,
            vram,
            context,
            sequences,
            prompt_tokens,
            max_tokens,
            backend,
            device,
            gpu_layers,
            kv_type_k,
            kv_type_v,
            objective,
            strict,
            min_confidence,
            performance_profile,
            json,
        } => run_shadow_plan(
            model,
            ram,
            vram,
            context,
            sequences,
            prompt_tokens,
            max_tokens,
            backend,
            device,
            gpu_layers,
            kv_type_k,
            kv_type_v,
            objective,
            strict,
            min_confidence,
            performance_profile,
            json,
        ),
        OrchestrateCommands::Execute {
            model,
            ram,
            vram,
            context,
            sequences,
            prompt_tokens,
            max_tokens,
            backend,
            device,
            gpu_layers,
            kv_type_k,
            kv_type_v,
            objective,
            strict,
            min_confidence,
            performance_profile,
            prompt,
            threads,
            temperature,
            top_k,
            top_p,
            reservation_ttl_ms,
            confirm,
            json,
        } => {
            if !confirm {
                return Err(anyhow::anyhow!(
                    "orchestrate execute requires --confirm to authorize a real execution"
                ));
            }
            let (plan, workload, _store) = build_orchestration_plan(
                model.clone(),
                ram,
                vram,
                context,
                sequences,
                prompt_tokens,
                u64::from(max_tokens),
                backend,
                device,
                gpu_layers,
                kv_type_k,
                kv_type_v,
                objective,
                strict,
                min_confidence,
                performance_profile,
            )?;
            let mut policy = workload.policy.clone();
            policy.policy_id = "cli-controller".to_string();
            let request = ramforge_runtime::runtime_intel::ControllerRequest {
                schema_version: ramforge_runtime::runtime_intel::CONTROLLER_SCHEMA_VERSION,
                request_id: format!(
                    "cli-execute-{}",
                    ramforge_runtime::profiling::now_unix_ms().unwrap_or(0)
                ),
                model_path: model.to_string_lossy().to_string(),
                prompt,
                max_tokens: max_tokens as usize,
                temperature,
                top_k,
                top_p,
                threads: threads.unwrap_or(0),
                policy,
                confirmed: confirm,
                reservation_ttl_ms,
                shadow_plan: plan,
                workload,
            };
            let mut controller =
                ramforge_runtime::runtime_intel::ExecutionController::new()
                    .with_ttl(reservation_ttl_ms);
            let run = controller
                .execute(&request, None)
                .map_err(|error| anyhow::anyhow!(error))?;
            if json {
                println!("{}", serde_json::to_string_pretty(&run)?);
            } else {
                println!(
                    "Controller run: id={} state={} plan={} candidate={}",
                    run.execution_id,
                    run.state.label(),
                    run.plan_id,
                    run.candidate_id
                );
                for transition in &run.transitions {
                    println!(
                        "  {} -> {}: {}",
                        transition.from.label(),
                        transition.to.label(),
                        transition.reason
                    );
                }
                if let Some(text) = &run.output_text {
                    println!("  output: {}", text.trim());
                }
                if let Some(reconciliation) = &run.reconciliation {
                    println!("  reconciliation={:?}", reconciliation.status);
                    for check in &reconciliation.checks {
                        println!("    {}: {:?} - {}", check.name, check.status, check.detail);
                    }
                }
                if let Some(error) = &run.error {
                    println!("  error: {error}");
                }
                for limitation in &run.limitations {
                    println!("  limitation: {limitation}");
                }
            }
            if !matches!(
                run.state,
                ramforge_runtime::runtime_intel::ControllerState::Completed
            ) {
                return Err(anyhow::anyhow!(
                    "controller finished in non-completed state {}",
                    run.state.label()
                ));
            }
            Ok(())
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_orchestration_plan(
    model: std::path::PathBuf,
    ram: String,
    vram: Option<String>,
    context: u32,
    sequences: u32,
    prompt_tokens: u64,
    max_tokens: u64,
    backend: InferenceBackend,
    device: String,
    gpu_layers: u32,
    kv_type_k: String,
    kv_type_v: String,
    objective: String,
    strict: bool,
    min_confidence: u16,
    performance_profile: Option<PathBuf>,
) -> anyhow::Result<(
    ramforge_runtime::runtime_intel::ShadowPlan,
    ramforge_runtime::runtime_intel::WorkloadDescriptor,
    ramforge_runtime::PerformanceProfileStore,
)> {
    let host_budget = parse_memory_size(&ram)
        .map_err(|error| anyhow::anyhow!("invalid --ram: {error}"))?;
    if host_budget == 0 {
        return Err(anyhow::anyhow!("--ram must be greater than zero"));
    }
    if sequences == 0 || max_tokens == 0 {
        return Err(anyhow::anyhow!(
            "--sequences and --max-tokens must be greater than zero"
        ));
    }
    let objective = ramforge_runtime::runtime_intel::PlanningObjective::parse(&objective)
        .ok_or_else(|| anyhow::anyhow!("unknown objective {objective:?}"))?;
    let format_k = ramforge_runtime::KvCacheType::parse(&kv_type_k)
        .map_err(|error| anyhow::anyhow!(error))?;
    let format_v = ramforge_runtime::KvCacheType::parse(&kv_type_v)
        .map_err(|error| anyhow::anyhow!(error))?;
    let (working_set, _, profile, _) =
        runtime_working_set(&model, context, sequences, format_k, format_v)?;
    if working_set.layers.is_empty() {
        return Err(anyhow::anyhow!("model has no layer tensors"));
    }
    let layer_count = u32::try_from(working_set.layers.len())
        .map_err(|_| anyhow::anyhow!("layer count exceeds u32"))?;
    let layer_bytes: u64 = working_set
        .layers
        .iter()
        .map(|layer| layer.tensor_bytes)
        .fold(0u64, u64::saturating_add);
    let average_layer_bytes = layer_bytes / u64::from(layer_count);
    let largest_layer_bytes = working_set.largest_layer_bytes();
    let machine = collect_machine_profile(&MachineProfileConfig {
        model_path: Some(model.clone()),
        ..MachineProfileConfig::default()
    });
    let hardware = ramforge_runtime::hardware_profile(&machine);
    let host_physical = machine.memory.physical_total_bytes.value;
    let gpu_free = hardware
        .gpus
        .iter()
        .filter(|gpu| gpu.selectable)
        .find_map(|gpu| gpu.free_bytes);
    let gpu_total = hardware
        .gpus
        .iter()
        .filter(|gpu| gpu.selectable)
        .find_map(|gpu| gpu.total_bytes);
    let selected_gpu = hardware
        .gpus
        .iter()
        .find(|gpu| gpu.selectable)
        .map(|gpu| gpu.id.clone());
    let device_name = if device.trim().is_empty() || device == "auto" {
        selected_gpu.clone().unwrap_or_else(|| "device0".to_string())
    } else {
        device.clone()
    };
    let mode = match backend {
        InferenceBackend::Legacy => ramforge_runtime::runtime_intel::ExecutionMode::LegacyCpu,
        InferenceBackend::ForgeCore => {
            if gpu_layers == 0 {
                ramforge_runtime::runtime_intel::ExecutionMode::ForgeCoreCpu
            } else if device_name == "cpu" {
                return Err(anyhow::anyhow!(
                    "--gpu-layers > 0 requires a device other than cpu"
                ));
            } else if u64::from(gpu_layers) >= u64::from(layer_count) {
                ramforge_runtime::runtime_intel::ExecutionMode::ForgeCoreDevice
            } else {
                ramforge_runtime::runtime_intel::ExecutionMode::ForgeCoreHybrid
            }
        }
    };
    let vram_budget = if mode == ramforge_runtime::runtime_intel::ExecutionMode::LegacyCpu
        || mode == ramforge_runtime::runtime_intel::ExecutionMode::ForgeCoreCpu
    {
        0
    } else {
        vram.as_deref()
            .map(parse_memory_size)
            .transpose()
            .map_err(|error| anyhow::anyhow!("invalid --vram: {error}"))?
            .or(gpu_free)
            .unwrap_or(0)
    };
    let (store, warnings) = match performance_profile.as_ref() {
        Some(path) => ramforge_runtime::PerformanceProfileStore::load_recovering(path),
        None => (ramforge_runtime::PerformanceProfileStore::default(), Vec::new()),
    };
    for warning in warnings {
        eprintln!("Profile warning: {warning}");
    }
    let backend_scope = match mode {
        ramforge_runtime::runtime_intel::ExecutionMode::LegacyCpu
        | ramforge_runtime::runtime_intel::ExecutionMode::ForgeCoreCpu => "cpu",
        _ => "gpu",
    };
    let quality = shadow_quality_requirement(
        &store,
        profile.fingerprint.as_deref(),
        &hardware.fingerprint,
        backend_scope,
        &device_name,
        &kv_type_k,
        &kv_type_v,
    );
    let prediction = shadow_prediction(
        &store,
        &profile,
        &hardware,
        context,
        sequences,
        gpu_layers,
        &kv_type_k,
        &kv_type_v,
        mode,
        &device_name,
        max_tokens,
        host_budget,
        objective,
    );
    let workload = ramforge_runtime::runtime_intel::WorkloadDescriptor {
        schema_version: ramforge_runtime::runtime_intel::SHADOW_PLANNER_SCHEMA_VERSION,
        workload_id: format!(
            "shadow:{}:{}:{}",
            profile.fingerprint.as_deref().unwrap_or("unknown"),
            context,
            objective.label()
        ),
        model_fingerprint: profile.fingerprint.clone(),
        architecture: profile.architecture.clone(),
        mode,
        device: if mode
            == ramforge_runtime::runtime_intel::ExecutionMode::LegacyCpu
            || mode == ramforge_runtime::runtime_intel::ExecutionMode::ForgeCoreCpu
        {
            None
        } else {
            Some(device_name.clone())
        },
        model_bytes: working_set.model_bytes,
        tensor_payload_bytes: working_set.tensor_payload_bytes,
        persistent_bytes: working_set.persistent_bytes,
        average_layer_bytes,
        largest_layer_bytes,
        layer_count,
        host_streaming: matches!(
            mode,
            ramforge_runtime::runtime_intel::ExecutionMode::LegacyCpu
                | ramforge_runtime::runtime_intel::ExecutionMode::ForgeCoreCpu
        ),
        context_tokens: u64::from(context),
        prompt_tokens,
        max_output_tokens: max_tokens,
        max_sequences: sequences,
        kv_bytes_per_sequence: working_set.kv_bytes / u64::from(sequences),
        kv_domain: if mode
            == ramforge_runtime::runtime_intel::ExecutionMode::LegacyCpu
            || mode == ramforge_runtime::runtime_intel::ExecutionMode::ForgeCoreCpu
        {
            ramforge_runtime::runtime_intel::MemoryDomain::Host
        } else {
            ramforge_runtime::runtime_intel::MemoryDomain::Device(device_name.clone())
        },
        scratch_bytes: 32 * 1024 * 1024,
        activation_bytes_per_sequence: profile.embedding_length.unwrap_or(0) * 4 * 16,
        host_budget_bytes: host_budget,
        vram_budget_bytes: vram_budget,
        storage_budget_bytes: 0,
        objective,
        policy: ramforge_runtime::runtime_intel::AutonomyPolicy {
            schema_version: ramforge_runtime::runtime_intel::AUTONOMY_POLICY_SCHEMA_VERSION,
            policy_id: "cli-shadow".to_string(),
            version: 1,
            allowed_classes: vec![
                ramforge_runtime::runtime_intel::AutonomyClass::A,
                ramforge_runtime::runtime_intel::AutonomyClass::B,
                ramforge_runtime::runtime_intel::AutonomyClass::C,
            ],
            forbidden_actions: Vec::new(),
            strict_unknowns: strict,
            min_confidence_bps: min_confidence,
            max_candidates: None,
            max_proposals_per_planner: None,
        },
    };
    let mut capacities = vec![ramforge_runtime::runtime_intel::DomainCapacity {
        domain: ramforge_runtime::runtime_intel::MemoryDomain::Host,
        physical_bytes: host_physical,
        budget_bytes: Some(host_budget),
        used_bytes: Some(0),
        peak_bytes: Some(0),
        reserved_bytes: 0,
        headroom_bytes: 0,
        provenance: vec![
            "host budget from --ram; no execution reserved".to_string(),
            "used=0 because this is a shadow planning snapshot".to_string(),
        ],
    }];
    if vram_budget > 0 {
        capacities.push(ramforge_runtime::runtime_intel::DomainCapacity {
            domain: ramforge_runtime::runtime_intel::MemoryDomain::Device(device_name.clone()),
            physical_bytes: gpu_total,
            budget_bytes: Some(vram_budget),
            used_bytes: Some(0),
            peak_bytes: Some(0),
            reserved_bytes: 0,
            headroom_bytes: 0,
            provenance: vec![
                "device budget from --vram or observed free memory".to_string(),
                "used=0 because this is a shadow planning snapshot".to_string(),
            ],
        });
    }
    let resources = vec![ramforge_runtime::runtime_intel::ResourceRecord {
        id: ramforge_runtime::runtime_intel::ResourceId::new(
            profile.fingerprint.clone(),
            ramforge_runtime::runtime_intel::CanonicalResourceKind::ModelWeights,
            "persistent",
        ),
        domain: ramforge_runtime::runtime_intel::MemoryDomain::Host,
        desired_domain: None,
        bytes: Some(working_set.persistent_bytes),
        state: ramforge_runtime::runtime_intel::ResourceResidencyState::Owned,
        ownership: ramforge_runtime::runtime_intel::ResourceOwnership::Model,
        lifetime: ramforge_runtime::runtime_intel::LifetimeClass::PersistentModel,
        measurement: ramforge_runtime::runtime_intel::MeasurementBasis::Estimated,
        confidence_bps: Some(8_000),
        active_refs: 0,
        pinned: false,
        reconstructable: false,
        shareable: false,
        parent: None,
        dependencies: Vec::new(),
        reservation: None,
        provenance: vec!["GGUF persistent-byte derivation".to_string()],
    }];
    let snapshot = ramforge_runtime::runtime_intel::PlanningSnapshot {
        schema_version: ramforge_runtime::runtime_intel::SHADOW_PLANNER_SCHEMA_VERSION,
        captured_at_unix_ms: ramforge_runtime::profiling::now_unix_ms(),
        resources: ramforge_runtime::runtime_intel::ResourceSnapshot {
            schema_version: ramforge_runtime::runtime_intel::RESOURCE_MODEL_SCHEMA_VERSION,
            captured_at_unix_ms: ramforge_runtime::profiling::now_unix_ms(),
            resources,
            capacities,
            provenance: vec![
                "machine profile and GGUF working set".to_string(),
                "no runtime reservation was created".to_string(),
            ],
        },
        capabilities: ramforge_runtime::runtime_intel::CapabilityRegistry::pinned(),
        quality,
        prediction,
        provenance: vec![
            "shadow snapshot; no native execution".to_string(),
        ],
    };
    let options = ramforge_runtime::runtime_intel::PlannerOptions::from_workload(&workload, &snapshot);
    let planners =
        ramforge_runtime::runtime_intel::default_planners_for(&workload, &snapshot, options);
    let planner = ramforge_runtime::runtime_intel::ShadowPlanner::new(
        planners,
        ramforge_runtime::runtime_intel::ShadowPlannerConfig::default(),
    )
    .map_err(|error| anyhow::anyhow!(error))?;
    let plan = planner
        .plan(&workload, &snapshot)
        .map_err(|error| anyhow::anyhow!(error))?;
    Ok((plan, workload, store))
}

#[allow(clippy::too_many_arguments)]
fn run_shadow_plan(
    model: std::path::PathBuf,
    ram: String,
    vram: Option<String>,
    context: u32,
    sequences: u32,
    prompt_tokens: u64,
    max_tokens: u64,
    backend: InferenceBackend,
    device: String,
    gpu_layers: u32,
    kv_type_k: String,
    kv_type_v: String,
    objective: String,
    strict: bool,
    min_confidence: u16,
    performance_profile: Option<PathBuf>,
    json: bool,
) -> anyhow::Result<()> {
    let (plan, _workload, store) = build_orchestration_plan(
        model,
        ram,
        vram,
        context,
        sequences,
        prompt_tokens,
        max_tokens,
        backend,
        device,
        gpu_layers,
        kv_type_k,
        kv_type_v,
        objective,
        strict,
        min_confidence,
        performance_profile.clone(),
    )?;
    if let Some(path) = performance_profile.as_ref() {
        let mut store = store;
        store
            .runtime
            .record_shadow(ramforge_runtime::runtime_intel::ShadowPlanRecord {
                schema_version: ramforge_runtime::runtime_intel::SHADOW_PLANNER_SCHEMA_VERSION,
                plan: plan.clone(),
                captured_at_unix_ms: ramforge_runtime::profiling::now_unix_ms(),
                limitations: vec![
                    "shadow plan is not execution evidence".to_string(),
                    "no reservation or native operation was applied".to_string(),
                ],
            })
            .map_err(|error| anyhow::anyhow!(error))?;
        store.save(path).map_err(|error| anyhow::anyhow!(error))?;
    }
    if json {
        println!("{}", serde_json::to_string_pretty(&plan)?);
    } else {
        println!(
            "Shadow plan: id={} workload={} objective={} executed={}",
            plan.plan_id,
            plan.workload_id,
            plan.objective.label(),
            plan.executed
        );
        println!(
            "  proposals={} candidates={} truncated={} complete={} planning={:.3}ms",
            plan.bounds.proposals_seen,
            plan.candidates.len(),
            plan.bounds.truncated,
            plan.bounds.complete,
            plan.bounds.planning_ns as f64 / 1e6
        );
        if let Some(selected) = plan.selected_candidate() {
            println!(
                "  selected={} feasibility={:?} batch_tokens={} sequences={} context={} gpu_layers={} total_bytes={} authorization={}",
                selected.candidate_id,
                selected.feasibility,
                selected.metrics.batch_tokens,
                selected.metrics.sequences,
                selected.metrics.context_tokens,
                selected.metrics.gpu_layers,
                selected.total_bytes(),
                selected.requires_authorization
            );
            println!(
                "  autonomy={} confidence={:?} reservations={}",
                selected.autonomy.label(),
                selected.confidence_bps,
                selected.reservations.len()
            );
            for reason in &selected.feasibility_reasons {
                println!("  reason: {reason}");
            }
            for limitation in &selected.limitations {
                println!("  limitation: {limitation}");
            }
        } else {
            println!(
                "  abstained: {}",
                plan.abstention_reason.as_deref().unwrap_or("unknown")
            );
        }
        for diagnostic in &plan.diagnostics {
            println!(
                "  diagnostic {} {}: {}",
                diagnostic.planner.label(),
                diagnostic.severity,
                diagnostic.message
            );
        }
    }
    Ok(())
}

fn shadow_quality_requirement(
    store: &ramforge_runtime::PerformanceProfileStore,
    model_fingerprint: Option<&str>,
    hardware_fingerprint: &str,
    backend: &str,
    device_id: &str,
    candidate_k: &str,
    candidate_v: &str,
) -> ramforge_runtime::runtime_intel::QualityRequirement {
    let mut selected = None;
    for record in &store.kv.quality {
        if !record.scope_complete() {
            continue;
        }
        if record.model_fingerprint.as_deref() != model_fingerprint
            || record.hardware_fingerprint != hardware_fingerprint
            || record.backend != backend
            || record.device_id.as_deref() != Some(device_id)
        {
            continue;
        }
        let k = record.candidate_format_k.as_deref().unwrap_or("");
        let v = record.candidate_format_v.as_deref().unwrap_or("");
        if k.eq_ignore_ascii_case(candidate_k) && v.eq_ignore_ascii_case(candidate_v) {
            selected = Some(record);
        }
    }
    let Some(record) = selected else {
        return ramforge_runtime::runtime_intel::QualityRequirement {
            status: ramforge_runtime::runtime_intel::QualityStatus::Unknown,
            scope: format!("kv:{candidate_k}/{candidate_v}:{backend}:{device_id}"),
            evidence: Vec::new(),
            policy: "strict evidence scope".to_string(),
        };
    };
    let status = match record.status {
        ramforge_runtime::intelligence::quality::QualityStatus::ExactValidated
        | ramforge_runtime::intelligence::quality::QualityStatus::QualityValidated => {
            ramforge_runtime::runtime_intel::QualityStatus::Pass
        }
        ramforge_runtime::intelligence::quality::QualityStatus::RegressionDetected => {
            ramforge_runtime::runtime_intel::QualityStatus::Fail
        }
        _ => ramforge_runtime::runtime_intel::QualityStatus::Unknown,
    };
    ramforge_runtime::runtime_intel::QualityRequirement {
        status,
        scope: format!("kv:{candidate_k}/{candidate_v}:{backend}:{device_id}"),
        evidence: vec![format!(
            "kv quality record {} status={:?}",
            record.captured_at_unix_ms.unwrap_or(0),
            record.status
        )],
        policy: "scope-complete R6.1 evidence".to_string(),
    }
}

#[allow(clippy::too_many_arguments)]
fn shadow_prediction(
    store: &ramforge_runtime::PerformanceProfileStore,
    model: &ramforge_runtime::ModelProfile,
    hardware: &ramforge_runtime::HardwareProfile,
    context: u32,
    sequences: u32,
    gpu_layers: u32,
    kv_type_k: &str,
    kv_type_v: &str,
    mode: ramforge_runtime::runtime_intel::ExecutionMode,
    device_id: &str,
    max_tokens: u64,
    host_budget: u64,
    objective: ramforge_runtime::runtime_intel::PlanningObjective,
) -> Option<ramforge_runtime::runtime_intel::PredictionRef> {
    if store.records.is_empty() {
        return Some(ramforge_runtime::runtime_intel::PredictionRef {
            metric: "decode_tokens_per_second".to_string(),
            value: None,
            interval_low: None,
            interval_high: None,
            confidence_bps: None,
            evidence_class: ramforge_runtime::runtime_intel::EvidenceClass::Unknown,
            evidence: Vec::new(),
            abstained: true,
        });
    }
    let workload = ramforge_runtime::WorkloadProfile {
        context_tokens: context,
        batch_tokens: context,
        ubatch_tokens: context,
        sequence_max: sequences,
        threads: 0,
        gpu_layers,
        kv_type_k: kv_type_k.to_string(),
        kv_type_v: kv_type_v.to_string(),
        load_mode: "mmap".to_string(),
        no_repack: false,
        backend: mode.backend().to_string(),
        device_id: device_id.to_string(),
        residency: "shadow".to_string(),
        draft_model_fingerprint: None,
        draft_tokens: None,
        max_tokens: Some(u32::try_from(max_tokens).unwrap_or(u32::MAX)),
        ram_budget_bytes: Some(host_budget),
    };
    let identity = ramforge_runtime::performance_identity(model, hardware, &workload);
    let prediction = ramforge_runtime::intelligence::predict::Predictor::new(store).predict(
        &identity,
        ramforge_runtime::intelligence::predict::PredictionMetric::DecodeTokensPerSecond,
    );
    let _ = objective;
    Some(ramforge_runtime::runtime_intel::PredictionRef {
        metric: "decode_tokens_per_second".to_string(),
        value: prediction.estimate,
        interval_low: prediction.lower,
        interval_high: prediction.upper,
        confidence_bps: Some(prediction.confidence_bps),
        evidence_class: ramforge_runtime::runtime_intel::EvidenceClass::AnalyticalEstimate,
        evidence: vec![format!(
            "R2 predictor basis={:?} evidence_count={}",
            prediction.basis, prediction.evidence_count
        )],
        abstained: prediction.abstained,
    })
}

fn run_io(command: IoCommands) -> anyhow::Result<()> {
    match command {
        IoCommands::Bench {
            model,
            bytes,
            offset,
            chunk,
            queue,
            iterations,
            performance_profile,
            json,
        } => {
            let offset_bytes = if offset.trim() == "0" {
                0
            } else {
                parse_memory_size(&offset)
                    .map_err(|error| anyhow::anyhow!("invalid --offset: {error}"))?
            };
            let bytes = parse_memory_size(&bytes)
                .map_err(|error| anyhow::anyhow!("invalid --bytes: {error}"))?;
            let chunk_bytes = parse_memory_size(&chunk)
                .map_err(|error| anyhow::anyhow!("invalid --chunk: {error}"))?;
            let report = ramforge_runtime::runtime_intel::run_read_pipeline(
                &model,
                ramforge_runtime::runtime_intel::ReadPipelineConfig {
                    offset_bytes,
                    bytes,
                    chunk_bytes,
                    queue_depth: queue,
                    iterations,
                },
            )
            .map_err(|error| anyhow::anyhow!(error))?;
            if let Some(path) = performance_profile.as_ref() {
                let mut store = ramforge_runtime::PerformanceProfileStore::load(path)
                    .map_err(|error| anyhow::anyhow!(error))?;
                store
                    .runtime
                    .record_io(ramforge_runtime::runtime_intel::IoRunRecord {
                        schema_version: ramforge_runtime::runtime_intel::RUNTIME_REGISTRY_SCHEMA_VERSION,
                        report: report.clone(),
                        captured_at_unix_ms: ramforge_runtime::profiling::now_unix_ms(),
                        limitations: vec![
                            "logical reads may be cached; physical read_bytes is process-wide"
                                .to_string(),
                        ],
                    })
                    .map_err(|error| anyhow::anyhow!(error))?;
                store.save(path).map_err(|error| anyhow::anyhow!(error))?;
            }
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "I/O pipeline: bytes={} chunks={} queue={} duration={:.3}ms throughput={:.2} MiB/s cache={} short_reads={}",
                    report.logical_bytes,
                    report.chunks,
                    report.queue_depth,
                    report.duration_ns as f64 / 1e6,
                    report.bytes_per_second / 1024.0 / 1024.0,
                    report.cache_state,
                    report.short_reads
                );
            }
            Ok(())
        }
        IoCommands::Plan {
            model,
            ram,
            vram,
            gpu_layers,
            context,
            kv_type_k,
            kv_type_v,
            chunk,
            queue,
            read_bytes_per_second,
            objective,
            json,
        } => {
            let objective = io_objective(&objective)
                .ok_or_else(|| anyhow::anyhow!("unknown I/O objective {objective:?}"))?;
            let chunk_bytes = parse_memory_size(&chunk)
                .map_err(|error| anyhow::anyhow!("invalid --chunk: {error}"))?;
            let format_k = ramforge_runtime::KvCacheType::parse(&kv_type_k)
                .map_err(|error| anyhow::anyhow!(error))?;
            let format_v = ramforge_runtime::KvCacheType::parse(&kv_type_v)
                .map_err(|error| anyhow::anyhow!(error))?;
            let machine = collect_machine_profile(&MachineProfileConfig {
                model_path: Some(model.clone()),
                ..MachineProfileConfig::default()
            });
            let host = ram
                .as_deref()
                .map(parse_memory_size)
                .transpose()
                .map_err(|error| anyhow::anyhow!("invalid --ram: {error}"))?
                .or(machine.memory.os_available_bytes.as_ref().copied())
                .unwrap_or(0);
            let gpu_free = ramforge_runtime::hardware_profile(&machine)
                .gpus
                .first()
                .and_then(|gpu| gpu.free_bytes);
            let vram = vram
                .as_deref()
                .map(parse_memory_size)
                .transpose()
                .map_err(|error| anyhow::anyhow!("invalid --vram: {error}"))?
                .or(gpu_free)
                .unwrap_or(0);
            let (working_set, _, _, _) = runtime_working_set(
                &model,
                context,
                1,
                format_k,
                format_v,
            )?;
            let plan = ramforge_runtime::runtime_intel::plan_oversized(
                &ramforge_runtime::runtime_intel::OversizedPlanInput {
                    working_set: &working_set,
                    host_budget_bytes: host,
                    vram_budget_bytes: vram,
                    headroom_bytes: 0,
                    gpu_layers,
                    controlled_layer_streaming_supported: false,
                },
            );
            let pipeline = ramforge_runtime::runtime_intel::plan_io_pipeline(
                plan.selected,
                objective,
                runtime_storage(&model, read_bytes_per_second),
                &working_set,
                chunk_bytes,
                queue,
            )
            .map_err(|error| anyhow::anyhow!(error))?;
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "oversized": plan,
                        "pipeline": pipeline,
                    }))?
                );
            } else {
                println!(
                    "Oversized plan: selected={:?} host={} vram={} working_set={}",
                    plan.selected, host, vram, working_set.total_required_bytes
                );
                for candidate in &plan.candidates {
                    println!(
                        "  {:?}: feasible={} {}",
                        candidate.strategy, candidate.feasible, candidate.reason
                    );
                }
                println!(
                    "I/O pipeline: chunk={} queue={} buffers={} overlap={}",
                    pipeline.chunk_bytes,
                    pipeline.queue_depth,
                    pipeline.buffer_bytes,
                    pipeline.overlap_supported
                );
            }
            Ok(())
        }
        IoCommands::Streaming {
            model,
            ram,
            vram,
            gpu_layers,
            context,
            kv_type_k,
            kv_type_v,
            chunk,
            queue,
            json,
        } => {
            let format_k = ramforge_runtime::KvCacheType::parse(&kv_type_k)
                .map_err(|error| anyhow::anyhow!(error))?;
            let format_v = ramforge_runtime::KvCacheType::parse(&kv_type_v)
                .map_err(|error| anyhow::anyhow!(error))?;
            let chunk_bytes = parse_memory_size(&chunk)
                .map_err(|error| anyhow::anyhow!("invalid --chunk: {error}"))?;
            let machine = collect_machine_profile(&MachineProfileConfig {
                model_path: Some(model.clone()),
                ..MachineProfileConfig::default()
            });
            let host = ram
                .as_deref()
                .map(parse_memory_size)
                .transpose()
                .map_err(|error| anyhow::anyhow!("invalid --ram: {error}"))?
                .or(machine.memory.os_available_bytes.as_ref().copied())
                .unwrap_or(0);
            let gpu_free = ramforge_runtime::hardware_profile(&machine)
                .gpus
                .first()
                .and_then(|gpu| gpu.free_bytes);
            let vram = vram
                .as_deref()
                .map(parse_memory_size)
                .transpose()
                .map_err(|error| anyhow::anyhow!("invalid --vram: {error}"))?
                .or(gpu_free)
                .unwrap_or(0);
            let (working_set, _, _, _) =
                runtime_working_set(&model, context, 1, format_k, format_v)?;
            let scratch = 32 * 1024 * 1024u64;
            let layers = working_set
                .layers
                .iter()
                .map(|layer| ramforge_runtime::runtime_intel::LayerStreamRange {
                    layer: layer.layer,
                    tensor_bytes: layer.tensor_bytes,
                    tensor_count: layer.tensor_count,
                })
                .collect::<Vec<_>>();
            let plan = ramforge_runtime::runtime_intel::plan_legacy_layer_streaming(
                working_set.model_bytes,
                working_set.persistent_bytes,
                working_set.tensor_payload_bytes,
                layers,
                working_set.kv_bytes,
                scratch,
                host,
                vram,
                chunk_bytes,
                queue,
            )
            .map_err(|error| anyhow::anyhow!(error))?;
            let mechanisms = ramforge_runtime::runtime_intel::access_mechanisms();
            let movement = ramforge_runtime::runtime_intel::movement_matrix();
            let policies = ramforge_runtime::runtime_intel::streaming_policies();
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "access_mechanisms": mechanisms,
                        "movement": movement,
                        "policies": policies,
                        "plan": plan,
                        "gpu_layers_requested": gpu_layers,
                        "notes": [
                            "the validated out-of-core path is the legacy CPU layer-streaming engine",
                            "ForgeCore mmap/demand paging is not controlled streaming",
                            "dynamic layer movement into VRAM is not supported at this pin"
                        ]
                    }))?
                );
            } else {
                println!(
                    "Controlled streaming plan: mechanism={} policy={} feasible={}",
                    plan.access_mechanism.label(),
                    plan.policy,
                    plan.feasible
                );
                println!(
                    "  model={} persistent={} payload={} kv={} scratch={} chunk={} queue={}",
                    format_bytes(plan.model_bytes),
                    format_bytes(plan.persistent_bytes),
                    format_bytes(plan.tensor_payload_bytes),
                    format_bytes(plan.kv_bytes),
                    format_bytes(plan.scratch_bytes),
                    format_bytes(plan.chunk_bytes),
                    plan.queue_depth
                );
                println!(
                    "  host peak estimate={} / budget={} vram peak estimate={} / budget={}",
                    format_bytes(plan.estimated_host_peak_bytes),
                    format_bytes(plan.host_budget_bytes),
                    format_bytes(plan.estimated_vram_peak_bytes),
                    format_bytes(plan.vram_budget_bytes)
                );
                for reason in &plan.infeasible_reasons {
                    println!("  infeasible: {reason}");
                }
                for explanation in &plan.explanations {
                    println!("  {explanation}");
                }
                for limitation in &plan.limitations {
                    println!("  limitation: {limitation}");
                }
                println!("Access mechanisms:");
                for mechanism in &mechanisms {
                    println!(
                        "  {}: controlled={} observable={} ({})",
                        mechanism.mechanism.label(),
                        mechanism.controlled,
                        mechanism.observable,
                        mechanism.description
                    );
                }
                println!("Resource movement:");
                for row in &movement {
                    println!(
                        "  {}: storage→RAM={} RAM→VRAM={} during-execution={} release={}",
                        row.resource,
                        row.storage_to_ram.label(),
                        row.ram_to_vram.label(),
                        row.during_execution.label(),
                        row.verified_release.label()
                    );
                }
            }
            Ok(())
        }
        IoCommands::Overlap {
            file,
            bytes,
            offset,
            chunk,
            queue,
            consumer_passes,
            json,
        } => {
            let offset_bytes = if offset.trim() == "0" {
                0
            } else {
                parse_memory_size(&offset)
                    .map_err(|error| anyhow::anyhow!("invalid --offset: {error}"))?
            };
            let bytes = parse_memory_size(&bytes)
                .map_err(|error| anyhow::anyhow!("invalid --bytes: {error}"))?;
            let chunk_bytes = parse_memory_size(&chunk)
                .map_err(|error| anyhow::anyhow!("invalid --chunk: {error}"))?;
            let config = ramforge_runtime::runtime_intel::OverlapConfig {
                offset_bytes,
                bytes,
                chunk_bytes,
                queue_depth: queue,
                consumer_passes,
            };
            let serial_first = ramforge_runtime::runtime_intel::run_overlap_pipeline(
                &file,
                ramforge_runtime::runtime_intel::OverlapMode::Serial,
                config,
            )
            .map_err(|error| anyhow::anyhow!(error))?;
            let pipelined = ramforge_runtime::runtime_intel::run_overlap_pipeline(
                &file,
                ramforge_runtime::runtime_intel::OverlapMode::Pipelined,
                config,
            )
            .map_err(|error| anyhow::anyhow!(error))?;
            let serial_warm = ramforge_runtime::runtime_intel::run_overlap_pipeline(
                &file,
                ramforge_runtime::runtime_intel::OverlapMode::Serial,
                config,
            )
            .map_err(|error| anyhow::anyhow!(error))?;
            let baseline_ns = serial_warm.wall_ns.min(serial_first.wall_ns).max(1);
            let speedup_bps = ((baseline_ns.saturating_mul(10_000)) / pipelined.wall_ns.max(1)) as u32;
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "serial_first": serial_first,
                        "pipelined": pipelined,
                        "serial_warm": serial_warm,
                        "speedup_bps": speedup_bps,
                        "notes": [
                            "consumer work is synthetic hashing, not model inference",
                            "page cache is not dropped; serial_first may be colder than later runs",
                            "speedup uses the faster of the two serial runs as the baseline"
                        ]
                    }))?
                );
            } else {
                println!(
                    "Overlap coordination: bytes={} chunk={} queue={} consumer_passes={} consumer=synthetic-hash",
                    pipelined.requested_bytes,
                    pipelined.chunk_bytes,
                    pipelined.queue_depth,
                    pipelined.consumer_passes
                );
                for report in [&serial_first, &pipelined, &serial_warm] {
                    println!(
                        "  {}: wall={:.3}ms read_busy={:.3}ms consume_busy={:.3}ms throughput={:.2} MiB/s overlap={}bps buffers={} reuses={} inflight={} cancelled={}",
                        report.mode.label(),
                        report.wall_ns as f64 / 1e6,
                        report.read_busy_ns as f64 / 1e6,
                        report.consume_busy_ns as f64 / 1e6,
                        report.bytes_per_second / 1024.0 / 1024.0,
                        report.overlap_bps(),
                        report.buffers_allocated,
                        report.buffer_reuses,
                        report.peak_inflight_bytes,
                        report.cancelled
                    );
                }
                println!(
                    "  pipelined/serial speedup={:.3}x; this measures read/consume overlap, not inference",
                    speedup_bps as f64 / 10_000.0
                );
            }
            Ok(())
        }
        IoCommands::OverlapModel {
            model,
            ram,
            threads,
            prompt,
            json,
        } => {
            let ram_budget = parse_memory_size(&ram)
                .map_err(|error| anyhow::anyhow!("invalid --ram: {error}"))?;
            let threads = threads.unwrap_or(0);
            let report = ramforge_runtime::run_forward_overlap(
                &model,
                ram_budget,
                threads,
                &prompt,
            )
            .map_err(|error| anyhow::anyhow!(error))?;
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "Real-model overlap: model={} budget={} threads={} token={} outputs_match={} max_abs_diff={:.6}",
                    report.path,
                    report.ram_budget_bytes,
                    report.threads,
                    report.token_id,
                    report.outputs_match,
                    report.hidden_max_abs_diff
                );
                println!(
                    "  serial: wall={:.3}ms read={} logical={}",
                    report.serial_wall_ns as f64 / 1e6,
                    report.serial_read_bytes,
                    report.serial_logical_bytes
                );
                println!(
                    "  overlapped: wall={:.3}ms read_busy={:.3}ms compute_busy={:.3}ms prefetched={} fallback={} windows={} overlap={:.3}ms temporal={}bps wall_savings={}bps",
                    report.overlapped_wall_ns as f64 / 1e6,
                    report.overlapped.read_busy_ns as f64 / 1e6,
                    report.overlapped.compute_busy_ns as f64 / 1e6,
                    report.overlapped.prefetched_layers,
                    report.overlapped.serial_fallback_layers,
                    report.overlapped.overlapped_windows,
                    report.overlapped.overlap_ns as f64 / 1e6,
                    report.overlapped.temporal_overlap_bps(),
                    report.overlapped.overlap_bps()
                );
                println!("  claim: {}", report.claim);
                for note in &report.notes {
                    println!("  note: {note}");
                }
            }
            Ok(())
        }
        IoCommands::History {
            performance_profile,
            limit,
            json,
        } => {
            let store = ramforge_runtime::PerformanceProfileStore::load(&performance_profile)
                .map_err(|error| anyhow::anyhow!(error))?;
            let scheduler = store.runtime.scheduler_runs.iter().rev().take(limit).cloned().collect::<Vec<_>>();
            let residency = store.runtime.residency_runs.iter().rev().take(limit).cloned().collect::<Vec<_>>();
            let plans = store.runtime.residency_plans.iter().rev().take(limit).cloned().collect::<Vec<_>>();
            let io = store.runtime.io_runs.iter().rev().take(limit).cloned().collect::<Vec<_>>();
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "scheduler": scheduler,
                        "residency": residency,
                        "residency_plans": plans,
                        "io": io,
                    }))?
                );
            } else {
                println!(
                    "Runtime evidence: scheduler={} residency={} plans={} io={}",
                    store.runtime.scheduler_runs.len(),
                    store.runtime.residency_runs.len(),
                    store.runtime.residency_plans.len(),
                    store.runtime.io_runs.len()
                );
                for run in scheduler {
                    println!(
                        "  scheduler policy={} requests={} batches={} completed={} failed={} tokens={}",
                        run.policy.label(),
                        run.requests,
                        run.batches,
                        run.completed,
                        run.failed,
                        run.total_generated_tokens
                    );
                }
                for run in residency {
                    println!(
                        "  residency {} {} bytes x{} bandwidth={:?} verified={}",
                        run.operation, run.bytes, run.iterations, run.effective_bytes_per_second, run.verified
                    );
                }
                for plan in plans {
                    println!(
                        "  plan objective={:?} feasible={} decisions={} reasons={:?}",
                        plan.plan.objective,
                        plan.plan.feasible,
                        plan.plan.decisions.len(),
                        plan.plan.infeasible_reasons
                    );
                }
                for run in io {
                    println!(
                        "  io {} bytes={} queue={} throughput={:.2} MiB/s cache={}",
                        run.report.path,
                        run.report.logical_bytes,
                        run.report.queue_depth,
                        run.report.bytes_per_second / 1024.0 / 1024.0,
                        run.report.cache_state
                    );
                }
            }
            Ok(())
        }
    }
}

fn run_execution(command: ExecutionCommands) -> anyhow::Result<()> {
    match command {
        ExecutionCommands::Plan {
            model,
            ram,
            context,
            context_args,
            device,
            gpu_layers,
            performance_profile,
            objective,
            max_ram,
            max_vram,
            max_tokens,
            kv_types,
            sequences,
            json,
        } => {
            if sequences == 0 || sequences > 256 {
                return Err(anyhow::anyhow!(
                    "--sequences must be between 1 and 256"
                ));
            }
            let objective = ramforge_runtime::memory_intel::MemoryObjective::parse(&objective)
                .ok_or_else(|| anyhow::anyhow!("unknown objective {objective:?}"))?;
            let ram_bytes = ram
                .as_deref()
                .map(parse_memory_size)
                .transpose()
                .map_err(|error| anyhow::anyhow!("invalid --ram: {error}"))?;
            let context_config = context_args.config()?;
            let threads = resolve_thread_count(context_args.threads)?;
            let batch = context_config.batch_tokens.unwrap_or(64).max(1);
            let inputs = collect_adaptive_inputs(
                &model,
                ram_bytes,
                context,
                batch,
                threads,
                &context_config,
                None,
            )?;
            let store = match performance_profile.as_ref() {
                Some(path) => ramforge_runtime::PerformanceProfileStore::load(path)
                    .map_err(|error| anyhow::anyhow!(error))?,
                None => ramforge_runtime::PerformanceProfileStore::default(),
            };
            let predictor = ramforge_runtime::intelligence::Predictor::with_context(
                &store,
                &inputs.model,
                &inputs.hardware,
            );
            let total_layers = inputs.model.layer_count.unwrap_or(1) as u32;
            let mut layer_options = vec![0u32];
            if gpu_layers > 0 || !device.eq_ignore_ascii_case("cpu") {
                layer_options.push(gpu_layers.max(1).min(total_layers + 1));
                if gpu_layers > 2 {
                    layer_options.push((gpu_layers / 2).max(1).min(total_layers + 1));
                }
                layer_options.push(total_layers + 1);
            }
            layer_options.sort_unstable();
            layer_options.dedup();
            let mut kv_configs = Vec::new();
            match kv_types.as_deref() {
                Some(list) => {
                    for (format_k, format_v) in kv_parse_pairs(list)? {
                        let mut config = context_config.clone();
                        config.kv_type_k = Some(format_k);
                        config.kv_type_v = Some(format_v);
                        config.sequence_max = Some(sequences);
                        config.validate().map_err(|error| anyhow::anyhow!(error))?;
                        kv_configs.push(config);
                    }
                }
                None => {
                    let mut config = context_config.clone();
                    config.sequence_max = Some(sequences);
                    config.validate().map_err(|error| anyhow::anyhow!(error))?;
                    kv_configs.push(config);
                }
            }
            let max_ram_bytes = max_ram
                .as_deref()
                .map(parse_memory_size)
                .transpose()
                .map_err(|error| anyhow::anyhow!("invalid --max-ram: {error}"))?;
            let max_vram_bytes = max_vram
                .as_deref()
                .map(parse_memory_size)
                .transpose()
                .map_err(|error| anyhow::anyhow!("invalid --max-vram: {error}"))?;
            let mut kv_notes: Vec<String> = Vec::new();
            let mut candidates: Vec<(
                ramforge_runtime::execution_intel::ExecutableConfiguration,
                ramforge_runtime::memory_intel::MemoryEstimate,
                std::collections::BTreeMap<
                    ramforge_runtime::intelligence::PredictionMetric,
                    ramforge_runtime::intelligence::Prediction,
                >,
                f64,
                Vec<String>,
            )> = Vec::new();
            for kv_context_config in &kv_configs {
                let requirements =
                    memory_requirements(&inputs, context, batch, kv_context_config)?;
                for &layers in &layer_options {
                    let target_device = if layers == 0 { "cpu" } else { device.as_str() };
                    let resolved = match RuntimePlan::resolve_with_context(
                        &inputs.machine,
                        &requirements,
                        inputs.model.path.as_deref().unwrap_or_default(),
                        RuntimeProfileKind::MaximumPerformance,
                        &ramforge_runtime::CustomRuntimeRequest {
                            context_tokens: Some(context),
                            batch_tokens: Some(batch),
                            threads: Some(threads),
                            load_mode: Some("mmap".to_string()),
                            no_repack: Some(false),
                            device: Some(target_device.to_string()),
                            gpu_layers: Some(layers),
                        },
                        kv_context_config,
                    ) {
                        Ok(plan) => plan,
                        Err(error) => {
                            eprintln!(
                                "Skipping {layers} GPU layers with KV {}/{}: {error}",
                                kv_context_config
                                    .kv_type_k
                                    .map(|format| format.label())
                                    .unwrap_or("default"),
                                kv_context_config
                                    .kv_type_v
                                    .map(|format| format.label())
                                    .unwrap_or("default")
                            );
                            continue;
                        }
                    };
                    let config =
                        ramforge_runtime::execution_intel::ExecutableConfiguration::from_runtime_plan(
                            &resolved,
                            &inputs.model,
                            &inputs.hardware,
                            max_tokens,
                        );
                    if let Err(reason) = execution_kv_quality_allows(&store, &inputs, &config) {
                        kv_notes.push(format!(
                            "skipped {}/{} at {} GPU layers on {}: {reason}",
                            config.kv_type_k, config.kv_type_v, config.gpu_layers, config.device_id
                        ));
                        continue;
                    }
                    let estimate = estimate_for_execution_config(&inputs, &config)?;
                    let identity = ramforge_runtime::performance_identity_with_plan(
                        &inputs.model,
                        &inputs.hardware,
                        &ramforge_runtime::workload_from_plan(
                            &resolved,
                            "off",
                            None,
                            Some(max_tokens),
                            ram_bytes,
                        ),
                        &resolved,
                    );
                    let mut predictions = std::collections::BTreeMap::new();
                    let mut decode = None;
                    let mut ttft = None;
                    for metric in [
                        ramforge_runtime::intelligence::PredictionMetric::DecodeTokensPerSecond,
                        ramforge_runtime::intelligence::PredictionMetric::PrefillTokensPerSecond,
                        ramforge_runtime::intelligence::PredictionMetric::GenerationTokensPerSecond,
                        ramforge_runtime::intelligence::PredictionMetric::TimeToFirstTokenNs,
                        ramforge_runtime::intelligence::PredictionMetric::PeakRamBytes,
                        ramforge_runtime::intelligence::PredictionMetric::PeakVramBytes,
                        ramforge_runtime::intelligence::PredictionMetric::GenerationLatencyNs,
                    ] {
                        let prediction = predictor.predict(&identity, metric);
                        if metric
                            == ramforge_runtime::intelligence::PredictionMetric::DecodeTokensPerSecond
                        {
                            decode = prediction.estimate;
                        }
                        if metric
                            == ramforge_runtime::intelligence::PredictionMetric::TimeToFirstTokenNs
                        {
                            ttft = prediction.estimate;
                        }
                        predictions.insert(metric, prediction);
                    }
                    let score = execution_score(
                        objective,
                        decode,
                        ttft,
                        estimate
                            .host_required_bytes
                            .saturating_add(estimate.vram_required_bytes),
                        context,
                    );
                    let mut reasons = Vec::new();
                    if let Some(max) = max_ram_bytes {
                        if estimate.host_required_bytes > max {
                            reasons.push(format!("host estimate exceeds {max} bytes"));
                        }
                    }
                    if let Some(max) = max_vram_bytes {
                        if estimate.vram_required_bytes > max {
                            reasons.push(format!("VRAM estimate exceeds {max} bytes"));
                        }
                    }
                    candidates.push((config, estimate, predictions, score, reasons));
                }
            }
            if candidates.is_empty() {
                return Err(anyhow::anyhow!("no executable candidate could be resolved"));
            }
            candidates.sort_by(|left, right| right.3.total_cmp(&left.3));
            let eligible: Vec<_> = candidates
                .iter()
                .filter(|candidate| candidate.4.is_empty())
                .cloned()
                .collect::<Vec<_>>();
            if eligible.is_empty() {
                return Err(anyhow::anyhow!(
                    "no candidate satisfies the requested memory constraints"
                ));
            }
            let mut pool = eligible;
            pool.sort_by(|left, right| right.3.total_cmp(&left.3));
            let (selected_config, selected_estimate, selected_predictions, _, selected_reasons) =
                pool.remove(0);
            let alternatives = pool
                .into_iter()
                .map(|(config, _, _, _, _)| config)
                .collect::<Vec<_>>();
            let plan_id = ramforge_runtime::execution_intel::lifecycle::plan_id(
                inputs.model.fingerprint.as_deref(),
                &inputs.hardware.fingerprint,
                &selected_config,
            );
            let mut explanations = vec![format!(
                "selected {} (KV {}/{}) by {}: host={} vram={}",
                selected_config.config_id,
                selected_config.kv_type_k,
                selected_config.kv_type_v,
                objective.label(),
                selected_estimate.host_required_bytes,
                selected_estimate.vram_required_bytes
            )];
            if selected_predictions
                .get(&ramforge_runtime::intelligence::PredictionMetric::DecodeTokensPerSecond)
                .map(|prediction| prediction.abstained)
                .unwrap_or(true)
            {
                explanations.push(
                    "no compatible measured decode prediction; selection is memory/feasibility based"
                        .to_string(),
                );
            }
            for reason in selected_reasons {
                explanations.push(format!("constraint warning: {reason}"));
            }
            explanations.extend(kv_notes);
            for (candidate_config, _, _, _, reasons) in &candidates {
                if !reasons.is_empty() {
                    explanations.push(format!(
                        "{} rejected: {}",
                        candidate_config.config_id,
                        reasons.join("; ")
                    ));
                }
            }
            let plan = ramforge_runtime::execution_intel::CompiledExecutionPlan {
                schema_version: ramforge_runtime::execution_intel::EXECUTION_PLAN_SCHEMA_VERSION,
                plan_id,
                model_path: inputs.model.path.clone().unwrap_or_default(),
                model_fingerprint: inputs.model.fingerprint.clone(),
                hardware_fingerprint: inputs.hardware.fingerprint.clone(),
                config: selected_config,
                alternatives,
                estimate: selected_estimate,
                predictions: selected_predictions,
                quality_status: store
                    .validation
                    .quality_status_for(inputs.model.fingerprint.as_deref().unwrap_or("")),
                memory_plan: None,
                preflight: None,
                explanations,
                unsupported_operations: ramforge_runtime::memory_intel::residency_capabilities()
                    .iter()
                    .filter(|capability| {
                        capability.capability
                            == ramforge_runtime::memory_intel::Capability::Unsupported
                    })
                    .map(|capability| capability.operation.label().to_string())
                    .collect(),
                created_at_unix_ms: ramforge_runtime::profiling::now_unix_ms(),
                limitations: vec![
                    "plan is not applied by this command".to_string(),
                    "estimates are not guarantees".to_string(),
                    "unobservable fields remain unverified after application".to_string(),
                ],
            };
            plan.validate().map_err(|error| anyhow::anyhow!(error))?;
            if let Some(path) = performance_profile.as_ref() {
                let mut store = ramforge_runtime::PerformanceProfileStore::load(path)
                    .map_err(|error| anyhow::anyhow!(error))?;
                store.register_hardware(&inputs.hardware);
                store.register_model(&inputs.model);
                store
                    .execution
                    .record_plan(plan.clone())
                    .map_err(|error| anyhow::anyhow!(error))?;
                store.save(path).map_err(|error| anyhow::anyhow!(error))?;
            }
            if json {
                println!("{}", serde_json::to_string_pretty(&plan)?);
            } else {
                print_execution_plan(&plan);
            }
            Ok(())
        }
        ExecutionCommands::Apply {
            plan_id,
            performance_profile,
            confirm,
            policy,
            prompt,
            max_tokens,
            runs,
            warmup,
            quality_expected,
            require_quality,
            allow_fallback,
            json,
        } => {
            let policy = ramforge_runtime::execution_intel::ApplicationPolicy::parse(&policy)
                .ok_or_else(|| anyhow::anyhow!("unknown application policy {policy:?}"))?;
            let mut store = ramforge_runtime::PerformanceProfileStore::load(&performance_profile)
                .map_err(|error| anyhow::anyhow!(error))?;
            let plan = store
                .execution
                .plan(&plan_id)
                .cloned()
                .ok_or_else(|| anyhow::anyhow!("execution plan {plan_id:?} was not found"))?;
            let model_path = PathBuf::from(&plan.model_path);
            let context_config = execution_context_config(&plan.config)?;
            let inputs = collect_adaptive_inputs(
                &model_path,
                None,
                plan.config.context_tokens,
                plan.config.batch_tokens,
                plan.config.threads,
                &context_config,
                None,
            )?;
            if plan.config.max_tokens != max_tokens {
                return Err(anyhow::anyhow!(
                    "apply output budget {} differs from compiled plan budget {}; recompile the plan with --max-tokens {} to keep predictions and measurements comparable",
                    max_tokens,
                    plan.config.max_tokens,
                    max_tokens
                ));
            }
            execution_kv_quality_allows(&store, &inputs, &plan.config).map_err(|reason| {
                anyhow::anyhow!(
                    "reduced-precision KV plan cannot be applied without passing quality evidence: {reason}"
                )
            })?;
            let mut config = plan.config.clone();
            let estimate = estimate_for_execution_config(&inputs, &config)?;
            let pressure = ramforge_runtime::memory_intel::classify_pressure(
                inputs.hardware.total_ram_bytes,
                inputs.hardware.available_ram_bytes,
                inputs.hardware.best_executable_gpu().and_then(|gpu| gpu.total_bytes),
                inputs.hardware.best_executable_gpu().and_then(|gpu| gpu.free_bytes),
                None,
            );
            let preflight_policy = ramforge_runtime::execution_intel::PreflightPolicy {
                strict: policy == ramforge_runtime::execution_intel::ApplicationPolicy::Strict,
                allow_unknown: policy == ramforge_runtime::execution_intel::ApplicationPolicy::BestEffort,
                require_quality,
                ..ramforge_runtime::execution_intel::PreflightPolicy::default()
            };
            let mut preflight = ramforge_runtime::execution_intel::preflight(
                &config,
                &estimate,
                &inputs.hardware,
                &inputs.model,
                Some(&pressure),
                plan.quality_status,
                &preflight_policy,
            );
            let mut fallback_reason = None;
            if !preflight.permissive_ok
                && allow_fallback
                && policy == ramforge_runtime::execution_intel::ApplicationPolicy::BestEffort
            {
                for alternative in plan.alternatives.iter().take(2) {
                    if execution_kv_quality_allows(&store, &inputs, alternative).is_err() {
                        continue;
                    }
                    let alternative_estimate = estimate_for_execution_config(&inputs, alternative)?;
                    let alternative_preflight = ramforge_runtime::execution_intel::preflight(
                        alternative,
                        &alternative_estimate,
                        &inputs.hardware,
                        &inputs.model,
                        Some(&pressure),
                        plan.quality_status,
                        &preflight_policy,
                    );
                    if alternative_preflight.permissive_ok {
                        fallback_reason = Some(format!(
                            "primary configuration failed preflight; fallback to {} GPU layers",
                            alternative.gpu_layers
                        ));
                        config = alternative.clone();
                        preflight = alternative_preflight;
                        break;
                    }
                }
            }
            let mut session = ramforge_runtime::execution_intel::ExecutionSession::new(&plan);
            session.config_id = config.config_id.clone();
            session.fallback_reason = fallback_reason.clone();
            if let Some(reason) = fallback_reason.as_ref() {
                session.notes.push(reason.clone());
            }
            session.preflight = Some(preflight.clone());
            if preflight.permissive_ok {
                session.transition(
                    ramforge_runtime::execution_intel::ApplicationState::PreflightPassed,
                    "preflight passed",
                );
            } else {
                session.transition(
                    ramforge_runtime::execution_intel::ApplicationState::PreflightFailed,
                    "preflight failed",
                );
            }
            session.transition(
                ramforge_runtime::execution_intel::ApplicationState::AwaitingConfirmation,
                "awaiting explicit authorization",
            );
            if !session.authorize(policy, confirm, &preflight) {
                store.execution.record_session(session);
                store.save(&performance_profile).map_err(|error| anyhow::anyhow!(error))?;
                return Err(anyhow::anyhow!(
                    "execution was not authorized; inspect the persisted session"
                ));
            }
            session.transition(
                ramforge_runtime::execution_intel::ApplicationState::Applying,
                "authorization granted",
            );
            let resolved = RuntimePlan::resolve_with_context(
                &inputs.machine,
                &memory_requirements(
                    &inputs,
                    config.context_tokens,
                    config.batch_tokens,
                    &context_config,
                )?,
                &plan.model_path,
                RuntimeProfileKind::MaximumPerformance,
                &ramforge_runtime::CustomRuntimeRequest {
                    context_tokens: Some(config.context_tokens),
                    batch_tokens: Some(config.batch_tokens),
                    threads: Some(config.threads),
                    load_mode: Some(config.load_mode.clone()),
                    no_repack: Some(config.no_repack),
                    device: Some(if config.gpu_layers == 0 {
                        "cpu".to_string()
                    } else {
                        config.device_id.clone()
                    }),
                    gpu_layers: Some(config.gpu_layers),
                },
                &context_config,
            )
            .map_err(|error| anyhow::anyhow!(error))?;
            let identity = ramforge_runtime::performance_identity_with_plan(
                &inputs.model,
                &inputs.hardware,
                &ramforge_runtime::workload_from_plan(
                    &resolved,
                    "off",
                    None,
                    Some(max_tokens),
                    None,
                ),
                &resolved,
            );
            let mut execution_predictions = plan.predictions.clone();
            if config.config_id != plan.config.config_id {
                execution_predictions.clear();
                let predictor = ramforge_runtime::intelligence::Predictor::with_context(
                    &store,
                    &inputs.model,
                    &inputs.hardware,
                );
                for metric in [
                    ramforge_runtime::intelligence::PredictionMetric::DecodeTokensPerSecond,
                    ramforge_runtime::intelligence::PredictionMetric::PrefillTokensPerSecond,
                    ramforge_runtime::intelligence::PredictionMetric::GenerationTokensPerSecond,
                    ramforge_runtime::intelligence::PredictionMetric::TimeToFirstTokenNs,
                    ramforge_runtime::intelligence::PredictionMetric::PeakRamBytes,
                    ramforge_runtime::intelligence::PredictionMetric::PeakVramBytes,
                    ramforge_runtime::intelligence::PredictionMetric::GenerationLatencyNs,
                ] {
                    execution_predictions.insert(metric, predictor.predict(&identity, metric));
                }
            }
            session.transition(
                ramforge_runtime::execution_intel::ApplicationState::LoadStarted,
                "benchmark load started",
            );
            let benchmark = ramforge_runtime::BenchmarkConfig {
                runs,
                warmup_runs: warmup,
                prompt: prompt.clone(),
                max_tokens,
                ..ramforge_runtime::BenchmarkConfig::default()
            };
            let report = ramforge_runtime::run_benchmark(resolved.clone(), benchmark)
                .map_err(|error| anyhow::anyhow!(error))?;
            session.transition(
                ramforge_runtime::execution_intel::ApplicationState::LoadSucceeded,
                "benchmark load and context creation succeeded",
            );
            session.transition(
                ramforge_runtime::execution_intel::ApplicationState::Applied,
                "native context accepted the configuration",
            );
            session.transition(
                ramforge_runtime::execution_intel::ApplicationState::ExecutionStarted,
                "generation started",
            );
            let snapshot = report.memory_observation.as_ref().map(|observation| {
                ramforge_runtime::memory_intel::build_snapshot(
                    observation,
                    &identity,
                    &inputs.model,
                    &inputs.hardware,
                )
            });
            let reconciliation = ramforge_runtime::execution_intel::reconcile(
                &mut config,
                &report,
            );
            let mut kv_note = None;
            if let (Ok(format_k), Ok(format_v)) = (
                ramforge_runtime::KvCacheType::parse(&config.kv_type_k),
                ramforge_runtime::KvCacheType::parse(&config.kv_type_v),
            ) {
                let architecture = kv_architecture_for(&inputs.gguf, &inputs.model)?;
                let allocation = kv_record_allocation(
                    &mut store,
                    &inputs,
                    &architecture,
                    format_k,
                    format_v,
                    if config.kv_unified {
                        ramforge_runtime::kv_intel::KvSequenceMode::Unified
                    } else {
                        ramforge_runtime::kv_intel::KvSequenceMode::PerSequence
                    },
                    config.context_tokens,
                    config.sequence_max,
                    config.batch_tokens,
                    config.ubatch_tokens,
                    config.offload_kqv,
                    &config.flash_attn,
                    &report,
                )?;
                if let Some(error_bps) = allocation.relative_error_bps {
                    if error_bps.abs() > 500 {
                        kv_note = Some(format!(
                            "KV allocation estimate differs from native context bytes by {error_bps} bps"
                        ));
                    }
                }
            }
            let observation = ramforge_runtime::execution_intel::ExecutionObservation::from_report(
                &report,
                snapshot.as_ref(),
            );
            let comparison = ramforge_runtime::execution_intel::compare_predictions(
                &execution_predictions,
                &report,
                snapshot.as_ref(),
            );
            let mut quality = plan.quality_status;
            if let Some(expected) = quality_expected.as_ref() {
                let scenario = ramforge_runtime::validation::manual_scenario(
                    prompt.clone(),
                    Some(expected.clone()),
                    max_tokens,
                    60_000,
                    1,
                    4_096,
                    1,
                )
                .map_err(|error| anyhow::anyhow!(error))?;
                let last = report.runs_detail.last();
                let generation = last.map(|run| {
                    ramforge_runtime::validation::GenerationResult::classify(
                        run.output_token_ids.clone(),
                        run.output_text.clone().unwrap_or_default(),
                        run.stop_reason.clone(),
                        run.generation_ns / 1_000_000,
                        None,
                    )
                });
                if let Some(generation) = generation {
                    let attempt =
                        ramforge_runtime::validation::quality_run::evaluate_attempt(
                            &scenario,
                            &[generation],
                        );
                    quality = attempt.status;
                }
            }
            let mut promotion = ramforge_runtime::execution_intel::promotion_decision(
                &config,
                &reconciliation,
                &report,
                quality,
                require_quality,
            );
            if let Err(reason) = execution_kv_quality_allows(&store, &inputs, &config) {
                promotion.decision =
                    ramforge_runtime::execution_intel::PromotionDecision::Rejected;
                promotion
                    .reasons
                    .push(format!("reduced-precision KV promotion blocked: {reason}"));
            }
            if promotion.decision
                == ramforge_runtime::execution_intel::PromotionDecision::Promoted
            {
                let mut record = ramforge_runtime::PerformanceRecord::from_benchmark(
                    identity,
                    &report,
                );
                if quality != ramforge_runtime::validation::QualityEvidenceStatus::NotRequested {
                    record.quality = Some(ramforge_runtime::QualityEvidence {
                        status: quality.label().to_string(),
                        prompts: 1,
                        exact_matches: 0,
                        detail: vec!["execution apply quality check".to_string()],
                    });
                }
                if let Err(error) = record.validate() {
                    session.error = Some(format!("evidence record invalid: {error}"));
                } else {
                    store.register_hardware(&inputs.hardware);
                    store.register_model(&inputs.model);
                    store.insert(record);
                }
            }
            session.reconciliation = Some(reconciliation);
            session.observation = Some(observation);
            session.prediction_comparison = Some(comparison);
            session.quality = quality;
            session.promotion = Some(promotion);
            if let Some(note) = kv_note {
                session.notes.push(note);
            }
            session.transition(
                ramforge_runtime::execution_intel::ApplicationState::ExecutionCompleted,
                "execution and reconciliation completed",
            );
            store.execution.record_session(session.clone());
            store.save(&performance_profile).map_err(|error| anyhow::anyhow!(error))?;
            if json {
                println!("{}", serde_json::to_string_pretty(&session)?);
            } else {
                print_execution_session(&session);
            }
            Ok(())
        }
        ExecutionCommands::Inspect {
            session_id,
            performance_profile,
            json,
        } => {
            let store = ramforge_runtime::PerformanceProfileStore::load(&performance_profile)
                .map_err(|error| anyhow::anyhow!(error))?;
            let session = store
                .execution
                .session(&session_id)
                .ok_or_else(|| anyhow::anyhow!("execution session {session_id:?} was not found"))?;
            if json {
                println!("{}", serde_json::to_string_pretty(session)?);
            } else {
                print_execution_session(session);
            }
            Ok(())
        }
        ExecutionCommands::History {
            performance_profile,
            limit,
            json,
        } => {
            let store = ramforge_runtime::PerformanceProfileStore::load(&performance_profile)
                .map_err(|error| anyhow::anyhow!(error))?;
            let sessions = store
                .execution
                .sessions
                .iter()
                .rev()
                .take(limit)
                .collect::<Vec<_>>();
            if json {
                println!("{}", serde_json::to_string_pretty(&sessions)?);
            } else {
                for session in sessions {
                    println!(
                        "{} plan={} state={} quality={} started={:?}",
                        session.session_id,
                        session.plan_id,
                        session.state.label(),
                        session.quality.label(),
                        session.started_at_unix_ms
                    );
                    if let Some(obs) = session.observation.as_ref() {
                        println!(
                            "  decode={:?} gen={:.3} pss={:?}",
                            obs.decode_tokens_per_second,
                            obs.generation_tokens_per_second,
                            obs.process_pss_bytes
                        );
                    }
                }
            }
            Ok(())
        }
        ExecutionCommands::Compare {
            a,
            b,
            performance_profile,
            json,
        } => {
            let store = ramforge_runtime::PerformanceProfileStore::load(&performance_profile)
                .map_err(|error| anyhow::anyhow!(error))?;
            let left = store
                .execution
                .session(&a)
                .ok_or_else(|| anyhow::anyhow!("execution session {a:?} was not found"))?;
            let right = store
                .execution
                .session(&b)
                .ok_or_else(|| anyhow::anyhow!("execution session {b:?} was not found"))?;
            let summary = serde_json::json!({
                "a": {"session_id": left.session_id, "state": left.state, "quality": left.quality, "observation": left.observation, "prediction_comparison": left.prediction_comparison},
                "b": {"session_id": right.session_id, "state": right.state, "quality": right.quality, "observation": right.observation, "prediction_comparison": right.prediction_comparison},
            });
            if json {
                println!("{}", serde_json::to_string_pretty(&summary)?);
            } else {
                println!("A: {}", left.session_id);
                if let Some(obs) = left.observation.as_ref() {
                    println!(
                        "  decode={:?} ttft={:?} pss={:?}",
                        obs.decode_tokens_per_second, obs.time_to_first_token_ns, obs.process_pss_bytes
                    );
                }
                println!("B: {}", right.session_id);
                if let Some(obs) = right.observation.as_ref() {
                    println!(
                        "  decode={:?} ttft={:?} pss={:?}",
                        obs.decode_tokens_per_second, obs.time_to_first_token_ns, obs.process_pss_bytes
                    );
                }
            }
            Ok(())
        }
    }
}


fn run_memory(command: MemoryCommands) -> anyhow::Result<()> {
    match command {
        MemoryCommands::Inspect {
            model,
            ram,
            context,
            context_args,
            device,
            gpu_layers,
            performance_profile,
            json,
        } => {
            let ram_bytes = ram
                .as_deref()
                .map(parse_memory_size)
                .transpose()
                .map_err(|error| anyhow::anyhow!("invalid --ram: {error}"))?;
            let context_config = context_args.config()?;
            let threads = resolve_thread_count(context_args.threads)?;
            let batch = context_config.batch_tokens.unwrap_or(64).max(1);
            let inputs = collect_adaptive_inputs(
                &model,
                ram_bytes,
                context,
                batch,
                threads,
                &context_config,
                None,
            )?;
            let snapshots = collect_memory_snapshot_for(
                &inputs,
                context,
                &context_config,
                threads,
                batch,
                &device,
                gpu_layers,
                ram_bytes,
            )?;
            if let Some(path) = performance_profile.as_ref() {
                let mut store = ramforge_runtime::PerformanceProfileStore::load(path)
                    .map_err(|error| anyhow::anyhow!(error))?;
                for snapshot in &snapshots {
                    store_memory_snapshot(&mut store, &inputs, snapshot)?;
                }
                store.save(path).map_err(|error| anyhow::anyhow!(error))?;
            }
            if json {
                println!("{}", serde_json::to_string_pretty(&snapshots)?);
            } else {
                for snapshot in &snapshots {
                    print_snapshot(snapshot);
                }
            }
            Ok(())
        }
        MemoryCommands::Estimate {
            model,
            ram,
            context,
            context_args,
            gpu_layers,
            sequences,
            json,
        } => {
            let ram_bytes = ram
                .as_deref()
                .map(parse_memory_size)
                .transpose()
                .map_err(|error| anyhow::anyhow!("invalid --ram: {error}"))?;
            let context_config = context_args.config()?;
            let threads = resolve_thread_count(context_args.threads)?;
            let batch = context_config.batch_tokens.unwrap_or(64).max(1);
            let inputs = collect_adaptive_inputs(
                &model,
                ram_bytes,
                context,
                batch,
                threads,
                &context_config,
                None,
            )?;
            let requirements = memory_requirements(&inputs, context, batch, &context_config)?;
            let kv_on_device = gpu_layers > 0
                && context_config.offload_kqv.unwrap_or(true);
            let estimate = ramforge_runtime::memory_intel::estimate_memory_named(
                &inputs.model,
                &requirements,
                gpu_layers,
                kv_on_device,
                sequences,
                context_config
                    .kv_type_k
                    .map(|value| value.label())
                    .unwrap_or("f16"),
                context_config
                    .kv_type_v
                    .map(|value| value.label())
                    .unwrap_or("f16"),
            );
            if json {
                println!("{}", serde_json::to_string_pretty(&estimate)?);
            } else {
                println!(
                    "Memory estimate: weights={} kv={} compute={} overhead={} repack={} host={} vram={} confidence={} bps",
                    estimate.weights_bytes,
                    estimate.kv_cache_bytes,
                    estimate.compute_bytes,
                    estimate.runtime_overhead_bytes,
                    estimate.repack_overhead_bytes,
                    estimate.host_required_bytes,
                    estimate.vram_required_bytes,
                    estimate.confidence_bps
                );
                for assumption in &estimate.assumptions {
                    println!("  assumption: {assumption}");
                }
                for unknown in &estimate.unknowns {
                    println!("  unknown: {unknown}");
                }
            }
            Ok(())
        }
        MemoryCommands::Plan {
            model,
            ram,
            context,
            context_args,
            device,
            gpu_layers,
            performance_profile,
            objective,
            max_ram,
            max_vram,
            json,
        } => {
            let objective = ramforge_runtime::memory_intel::MemoryObjective::parse(&objective)
                .ok_or_else(|| anyhow::anyhow!("unknown memory objective {objective:?}"))?;
            let ram_bytes = ram
                .as_deref()
                .map(parse_memory_size)
                .transpose()
                .map_err(|error| anyhow::anyhow!("invalid --ram: {error}"))?;
            let context_config = context_args.config()?;
            let threads = resolve_thread_count(context_args.threads)?;
            let batch = context_config.batch_tokens.unwrap_or(64).max(1);
            let inputs = collect_adaptive_inputs(
                &model,
                ram_bytes,
                context,
                batch,
                threads,
                &context_config,
                None,
            )?;
            let requirements = memory_requirements(&inputs, context, batch, &context_config)?;
            let store = match performance_profile.as_ref() {
                Some(path) => ramforge_runtime::PerformanceProfileStore::load(path)
                    .map_err(|error| anyhow::anyhow!(error))?,
                None => ramforge_runtime::PerformanceProfileStore::default(),
            };
            let predictor = ramforge_runtime::intelligence::Predictor::with_context(
                &store,
                &inputs.model,
                &inputs.hardware,
            );
            let total_layers = inputs.model.layer_count.unwrap_or(1) as u32;
            let mut layer_candidates = vec![0u32];
            if gpu_layers > 0 || !device.eq_ignore_ascii_case("cpu") {
                layer_candidates.push(gpu_layers.max(1).min(total_layers + 1));
                if gpu_layers > 2 {
                    layer_candidates.push((gpu_layers / 2).max(1).min(total_layers + 1));
                }
                layer_candidates.push(total_layers + 1);
            }
            layer_candidates.sort_unstable();
            layer_candidates.dedup();
            let mut candidates = Vec::new();
            for layers in layer_candidates {
                let target = match intelligence_identity(
                    &inputs,
                    context,
                    &context_config,
                    threads,
                    batch,
                    if layers == 0 { "cpu" } else { &device },
                    layers,
                    16,
                    ram_bytes,
                ) {
                    Ok(target) => target,
                    Err(error) => {
                        eprintln!("Skipping placement with {layers} GPU layers: {error}");
                        continue;
                    }
                };
                let decode = predictor.predict(
                    &target,
                    ramforge_runtime::intelligence::PredictionMetric::DecodeTokensPerSecond,
                );
                let ttft = predictor.predict(
                    &target,
                    ramforge_runtime::intelligence::PredictionMetric::TimeToFirstTokenNs,
                );
                let predicted = if decode.abstained && ttft.abstained {
                    None
                } else {
                    Some(ramforge_runtime::memory_intel::prediction(
                        decode.estimate,
                        ttft.estimate.map(|value| value as u64),
                        decode.confidence_bps.min(ttft.confidence_bps),
                        decode.evidence_count,
                        if decode.abstained {
                            "abstained"
                        } else {
                            "empirical"
                        },
                    ))
                };
                let kv_on_device = layers > 0 && context_config.offload_kqv.unwrap_or(true);
                let estimate = ramforge_runtime::memory_intel::estimate_memory_named(
                    &inputs.model,
                    &requirements,
                    layers,
                    kv_on_device,
                    1,
                    context_config.kv_type_k.map(|value| value.label()).unwrap_or("f16"),
                    context_config.kv_type_v.map(|value| value.label()).unwrap_or("f16"),
                );
                candidates.push(ramforge_runtime::memory_intel::PlacementCandidate {
                    id: if layers == 0 {
                        "cpu".to_string()
                    } else {
                        format!("gpu-{layers}l")
                    },
                    gpu_layers: layers,
                    context_tokens: context,
                    kv_type_k: estimate.kv_type_k.clone(),
                    kv_type_v: estimate.kv_type_v.clone(),
                    estimate,
                    feasible: true,
                    rejection_reasons: Vec::new(),
                    predicted,
                    residency: if layers == 0 {
                        ramforge_runtime::memory_intel::ResidencyState::HostResident
                    } else if layers >= total_layers {
                        ramforge_runtime::memory_intel::ResidencyState::DeviceResident
                    } else {
                        ramforge_runtime::memory_intel::ResidencyState::PartiallyResident
                    },
                    explanation: Vec::new(),
                });
            }
            let constraints = ramforge_runtime::memory_intel::MemoryConstraints {
                max_ram_bytes: max_ram
                    .as_deref()
                    .map(parse_memory_size)
                    .transpose()
                    .map_err(|error| anyhow::anyhow!("invalid --max-ram: {error}"))?,
                max_vram_bytes: max_vram
                    .as_deref()
                    .map(parse_memory_size)
                    .transpose()
                    .map_err(|error| anyhow::anyhow!("invalid --max-vram: {error}"))?,
                max_context_tokens: Some(context),
                objective,
                ..ramforge_runtime::memory_intel::MemoryConstraints::default()
            };
            let plan = ramforge_runtime::memory_intel::plan_memory(
                inputs.model.fingerprint.clone(),
                &inputs.hardware.fingerprint,
                candidates,
                &constraints,
            );
            if let Some(path) = performance_profile.as_ref() {
                let mut store = ramforge_runtime::PerformanceProfileStore::load(path)
                    .map_err(|error| anyhow::anyhow!(error))?;
                store.register_hardware(&inputs.hardware);
                store.register_model(&inputs.model);
                store
                    .memory
                    .record_plan(plan.clone())
                    .map_err(|error| anyhow::anyhow!(error))?;
                store.save(path).map_err(|error| anyhow::anyhow!(error))?;
            }
            if json {
                println!("{}", serde_json::to_string_pretty(&plan)?);
            } else {
                print_plan(&plan);
            }
            Ok(())
        }
        MemoryCommands::Calibrate {
            model,
            ram,
            context,
            max_contexts,
            mode,
            context_args,
            device,
            gpu_layers,
            performance_profile,
            json,
        } => {
            if !matches!(mode.as_str(), "quick" | "extended") {
                return Err(anyhow::anyhow!("--mode must be quick or extended"));
            }
            let ram_bytes = ram
                .as_deref()
                .map(parse_memory_size)
                .transpose()
                .map_err(|error| anyhow::anyhow!("invalid --ram: {error}"))?;
            let context_config = context_args.config()?;
            let threads = resolve_thread_count(context_args.threads)?;
            let batch = context_config.batch_tokens.unwrap_or(64).max(1);
            let inputs = collect_adaptive_inputs(
                &model,
                ram_bytes,
                context,
                batch,
                threads,
                &context_config,
                None,
            )?;
            let mut contexts = vec![context];
            if mode == "extended" {
                let model_max = inputs
                    .gguf
                    .info()
                    .context_length
                    .unwrap_or(8_192)
                    .min(8_192) as u32;
                let mut next = context;
                for _ in 1..max_contexts.min(4) {
                    next = next.saturating_mul(2).min(model_max).max(1);
                    if next <= *contexts.last().unwrap_or(&0) {
                        break;
                    }
                    contexts.push(next);
                }
            }
            let mut store = match performance_profile.as_ref() {
                Some(path) => ramforge_runtime::PerformanceProfileStore::load(path)
                    .map_err(|error| anyhow::anyhow!(error))?,
                None => ramforge_runtime::PerformanceProfileStore::default(),
            };
            let started = ramforge_runtime::profiling::now_unix_ms();
            let mut snapshots = Vec::new();
            let mut failures = Vec::new();
            for target_context in &contexts {
                match collect_memory_snapshot_for(
                    &inputs,
                    *target_context,
                    &context_config,
                    threads,
                    batch,
                    &device,
                    gpu_layers,
                    ram_bytes,
                ) {
                    Ok(mut context_snapshots) => {
                        for snapshot in &mut context_snapshots {
                            store_memory_snapshot(&mut store, &inputs, snapshot)?;
                        }
                        snapshots.extend(context_snapshots);
                    }
                    Err(error) => failures.push(format!("context {target_context}: {error}")),
                }
            }
            let status = if failures.is_empty() {
                "completed"
            } else if snapshots.is_empty() {
                "failed"
            } else {
                "partial"
            };
            let run = ramforge_runtime::memory_intel::MemoryCalibrationRun {
                schema_version: ramforge_runtime::memory_intel::MEMORY_REGISTRY_SCHEMA_VERSION,
                run_id: format!(
                    "mcal-{}-{}",
                    inputs
                        .model
                        .fingerprint
                        .as_deref()
                        .unwrap_or("unknown")
                        .chars()
                        .rev()
                        .take(8)
                        .collect::<String>(),
                    started.unwrap_or(0)
                ),
                model_fingerprint: inputs.model.fingerprint.clone(),
                hardware_fingerprint: inputs.hardware.fingerprint.clone(),
                mode: mode.clone(),
                contexts,
                snapshot_ids: snapshots.iter().map(|snapshot| snapshot.snapshot_id.clone()).collect(),
                status: status.to_string(),
                reason: if failures.is_empty() {
                    "all memory snapshots completed".to_string()
                } else {
                    failures.join("; ")
                },
                started_at_unix_ms: started,
                finished_at_unix_ms: ramforge_runtime::profiling::now_unix_ms(),
                notes: vec!["model load peak is not separated from steady-state in this run".to_string()],
            };
            store
                .memory
                .record_calibration(run.clone())
                .map_err(|error| anyhow::anyhow!(error))?;
            if let Some(path) = performance_profile.as_ref() {
                store.save(path).map_err(|error| anyhow::anyhow!(error))?;
            }
            if json {
                println!("{}", serde_json::to_string_pretty(&serde_json::json!({
                    "run": run,
                    "snapshots": snapshots,
                    "failures": failures,
                }))?);
            } else {
                println!(
                    "Memory calibration: status={} mode={} snapshots={} failures={}",
                    status,
                    mode,
                    snapshots.len(),
                    failures.len()
                );
                for snapshot in &snapshots {
                    print_snapshot(snapshot);
                }
                for failure in &failures {
                    println!("  failure: {failure}");
                }
            }
            Ok(())
        }
        MemoryCommands::Pressure { ram, json } => {
            let ram_bytes = ram
                .as_deref()
                .map(parse_memory_size)
                .transpose()
                .map_err(|error| anyhow::anyhow!("invalid --ram: {error}"))?;
            let machine = collect_machine_profile(&MachineProfileConfig {
                model_path: None,
                storage_paths: Vec::new(),
                ram_budget_bytes: ram_bytes,
                include_storage_benchmark: false,
                ..MachineProfileConfig::default()
            });
            let hardware = ramforge_runtime::hardware_profile(&machine);
            let device = hardware.best_executable_gpu();
            let pressure = ramforge_runtime::memory_intel::classify_pressure(
                hardware.total_ram_bytes,
                hardware.available_ram_bytes,
                device.and_then(|gpu| gpu.total_bytes),
                device.and_then(|gpu| gpu.free_bytes),
                None,
            );
            if json {
                println!("{}", serde_json::to_string_pretty(&pressure)?);
            } else {
                println!(
                    "Memory pressure: state={} host_used={:?} bps device_used={:?} bps",
                    pressure.state.label(),
                    pressure.host_used_bps,
                    pressure.device_used_bps
                );
                for reason in &pressure.reasons {
                    println!("  {reason}");
                }
                for limitation in &pressure.limitations {
                    println!("  limitation: {limitation}");
                }
            }
            Ok(())
        }
        MemoryCommands::TransferBench {
            device,
            bytes,
            iterations,
            performance_profile,
            json,
        } => {
            let measurement = ramforge_runtime::memory_intel::benchmark_transfer(
                &device,
                bytes,
                iterations,
            )
            .map_err(|error| anyhow::anyhow!(error))?;
            if let Some(path) = performance_profile.as_ref() {
                let mut store = ramforge_runtime::PerformanceProfileStore::load(path)
                    .map_err(|error| anyhow::anyhow!(error))?;
                store.memory.record_transfer(measurement.clone());
                store.save(path).map_err(|error| anyhow::anyhow!(error))?;
            }
            if json {
                println!("{}", serde_json::to_string_pretty(&measurement)?);
            } else {
                println!(
                    "Transfer: device={} bytes={} iterations={} verified={}",
                    measurement.device_name,
                    measurement.bytes,
                    measurement.iterations,
                    measurement.verified
                );
                println!(
                    "  H2D median={} ns bandwidth={:?} B/s",
                    measurement.median_host_to_device_ns,
                    measurement.host_to_device_bytes_per_second
                );
                println!(
                    "  D2H median={} ns bandwidth={:?} B/s",
                    measurement.median_device_to_host_ns,
                    measurement.device_to_host_bytes_per_second
                );
                for limitation in &measurement.limitations {
                    println!("  limitation: {limitation}");
                }
            }
            Ok(())
        }
        MemoryCommands::Capabilities { json } => {
            let capabilities = ramforge_runtime::memory_intel::residency_capabilities();
            if json {
                println!("{}", serde_json::to_string_pretty(&capabilities)?);
            } else {
                for capability in &capabilities {
                    println!(
                        "  {:<28} {:?} restart={} {}",
                        capability.operation.label(),
                        capability.capability,
                        capability.requires_restart,
                        capability.note
                    );
                }
            }
            Ok(())
        }
        MemoryCommands::Explain {
            plan_id,
            performance_profile,
            json,
        } => {
            let store = ramforge_runtime::PerformanceProfileStore::load(&performance_profile)
                .map_err(|error| anyhow::anyhow!(error))?;
            let plan = store
                .memory
                .plans
                .iter()
                .find(|plan| plan.plan_id == plan_id)
                .ok_or_else(|| anyhow::anyhow!("memory plan {plan_id:?} was not found"))?;
            if json {
                println!("{}", serde_json::to_string_pretty(plan)?);
            } else {
                print_plan(plan);
            }
            Ok(())
        }
    }
}

fn print_moe(analysis: &ramforge_runtime::memory_intel::MoeWorkingSet) {
    println!(
        "MoE: architecture={:?} experts={:?} used={:?} layers={} routed_bytes={} shared_bytes={}",
        analysis.architecture,
        analysis.expert_count,
        analysis.expert_used_count,
        analysis.layer_count,
        analysis.total_routed_bytes,
        analysis.total_shared_bytes
    );
    println!(
        "  per_expert_bytes={:?}..{:?} active_fraction_bps={:?} capacity_slots={} working_set_bytes={:?}",
        analysis.per_expert_min_bytes,
        analysis.per_expert_max_bytes,
        analysis.active_fraction_bps,
        analysis.capacity_slots,
        analysis.working_set_bytes
    );
    println!(
        "  observations={} lru_hit_bps={:?} frequency_hit_bps={:?} executable={}",
        analysis.observations,
        analysis.lru_hit_rate_bps,
        analysis.frequency_hit_rate_bps,
        analysis.executable
    );
    println!("  blocker: {}", analysis.blocker);
    for expert in analysis.hot_experts.iter().take(8) {
        println!(
            "  hot layer={} expert={} selections={} share_bps={}",
            expert.layer, expert.expert, expert.selections, expert.share_bps
        );
    }
    for limitation in &analysis.limitations {
        println!("  limitation: {limitation}");
    }
}

fn run_moe(command: MoeCommands) -> anyhow::Result<()> {
    match command {
        MoeCommands::Inspect {
            model,
            performance_profile,
            json,
        } => {
            let inputs = collect_adaptive_inputs(
                &model,
                None,
                256,
                64,
                resolve_thread_count(0)?,
                &ramforge_runtime::ContextConfig {
                    kv_type_k: Some(ramforge_runtime::KvCacheType::F16),
                    kv_type_v: Some(ramforge_runtime::KvCacheType::F16),
                    flash_attn: None,
                    batch_tokens: None,
                    ubatch_tokens: None,
                    sequence_max: None,
                    kv_unified: None,
                    threads_batch: None,
                    offload_kqv: None,
                    op_offload: None,
                },
                None,
            )?;
            let analysis = ramforge_runtime::memory_intel::analyze_moe(
                &inputs.gguf,
                None,
                256,
            );
            if let Some(path) = performance_profile.as_ref() {
                let mut store = ramforge_runtime::PerformanceProfileStore::load(path)
                    .map_err(|error| anyhow::anyhow!(error))?;
                store.register_model(&inputs.model);
                store.memory.record_moe_profile(analysis.clone());
                store.save(path).map_err(|error| anyhow::anyhow!(error))?;
            }
            if json {
                println!("{}", serde_json::to_string_pretty(&analysis)?);
            } else {
                print_moe(&analysis);
            }
            Ok(())
        }
        MoeCommands::Profile {
            model,
            routing_report,
            capacity,
            performance_profile,
            json,
        } => {
            let inputs = collect_adaptive_inputs(
                &model,
                None,
                256,
                64,
                resolve_thread_count(0)?,
                &ramforge_runtime::ContextConfig {
                    kv_type_k: Some(ramforge_runtime::KvCacheType::F16),
                    kv_type_v: Some(ramforge_runtime::KvCacheType::F16),
                    flash_attn: None,
                    batch_tokens: None,
                    ubatch_tokens: None,
                    sequence_max: None,
                    kv_unified: None,
                    threads_batch: None,
                    offload_kqv: None,
                    op_offload: None,
                },
                None,
            )?;
            let text = std::fs::read_to_string(&routing_report)
                .map_err(|error| anyhow::anyhow!("read routing report: {error}"))?;
            let value: serde_json::Value = serde_json::from_str(&text)
                .map_err(|error| anyhow::anyhow!("parse routing report: {error}"))?;
            let aggregate_value = value
                .get("aggregate")
                .cloned()
                .ok_or_else(|| anyhow::anyhow!("routing report has no aggregate"))?;
            let aggregate: ramforge_runtime::moe_routing::RoutingAggregate =
                serde_json::from_value(aggregate_value)
                    .map_err(|error| anyhow::anyhow!("parse routing aggregate: {error}"))?;
            let analysis = ramforge_runtime::memory_intel::analyze_moe(
                &inputs.gguf,
                Some(&aggregate),
                capacity,
            );
            if let Some(path) = performance_profile.as_ref() {
                let mut store = ramforge_runtime::PerformanceProfileStore::load(path)
                    .map_err(|error| anyhow::anyhow!(error))?;
                store.register_model(&inputs.model);
                store.memory.record_moe_profile(analysis.clone());
                store.save(path).map_err(|error| anyhow::anyhow!(error))?;
            }
            if json {
                println!("{}", serde_json::to_string_pretty(&analysis)?);
            } else {
                print_moe(&analysis);
            }
            Ok(())
        }
    }
}


fn run_profiles(
    performance_profile: PathBuf,
    prune: bool,
    max_age_days: u64,
    max_records: usize,
    import: Option<PathBuf>,
    export: Option<PathBuf>,
    json_output: bool,
) -> anyhow::Result<()> {
    let mut store = ramforge_runtime::PerformanceProfileStore::load(&performance_profile)
        .map_err(|error| anyhow::anyhow!(error))?;
    if let Some(import_path) = import.as_ref() {
        let other = ramforge_runtime::PerformanceProfileStore::load(import_path)
            .map_err(|error| anyhow::anyhow!(error))?;
        store = ramforge_runtime::onboarding::OnboardingRegistry::new(&store)
            .merge(&other)
            .map_err(|error| anyhow::anyhow!(error))?;
        store.save(&performance_profile).map_err(|error| anyhow::anyhow!(error))?;
    }
    if prune {
        let now = ramforge_runtime::profiling::now_unix_ms().unwrap_or(0);
        let removed = store.prune(
            max_age_days.saturating_mul(24 * 60 * 60 * 1000),
            now,
            max_records,
        );
        let removed_quality = store.validation.prune_quality_runs(max_records);
        let removed_memory = store.memory.prune(max_records, 2_000);
        let removed_sessions = store.execution.prune_sessions(max_records);
        store.save(&performance_profile).map_err(|error| anyhow::anyhow!(error))?;
        eprintln!(
            "Pruned {removed} record(s), {removed_quality} quality run(s), {removed_memory} memory snapshot(s) and {removed_sessions} execution session(s)"
        );
    }
    let summary = ramforge_runtime::onboarding::OnboardingRegistry::new(&store).summarize(
        ramforge_runtime::profiling::now_unix_ms(),
        180 * 24 * 60 * 60 * 1000,
    );
    if let Some(export_path) = export.as_ref() {
        store.save(export_path).map_err(|error| anyhow::anyhow!(error))?;
        eprintln!("Exported registry: {}", export_path.display());
    }
    if json_output {
        println!("{}", serde_json::to_string_pretty(&summary)?);
    } else {
        println!(
            "Registry: records={} models={} hardware={} calibrations={} stale={} scenarios={} quality_runs={} latest_quality={} memory_snapshots={} memory_plans={} moe_profiles={} transfers={} exec_plans={} exec_sessions={}",
            summary.records,
            summary.stored_models,
            summary.hardware_profiles,
            summary.calibration_runs,
            summary.stale_records,
            summary.validation.user_scenarios,
            summary.validation.quality_runs,
            summary.validation.latest_status.label(),
            summary.memory_snapshots,
            summary.memory_plans,
            summary.moe_profiles,
            summary.transfer_measurements,
            summary.execution_plans,
            summary.execution_sessions
        );
        for model in &summary.models {
            println!(
                "  model={:?} arch={:?} quant={:?} records={} exact={} stale={} runs={} completed={} skipped={} failed={}",
                model.fingerprint,
                model.architecture,
                model.quantization,
                model.records,
                model.exact_records,
                model.stale_records,
                model.calibration_runs,
                model.completed_calibrations,
                model.skipped_calibrations,
                model.failed_calibrations
            );
        }
        for warning in &summary.warnings {
            println!("  warning: {warning}");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{parse_sampling_strategy, resolve_adaptive_draft_tokens, NodeSamplingStrategy};

    #[test]
    fn adaptive_draft_length_policy_is_bounded_and_environment_aware() {
        assert_eq!(
            resolve_adaptive_draft_tokens(0, true, Some(1 << 30), 128),
            24
        );
        assert_eq!(
            resolve_adaptive_draft_tokens(0, true, Some(5 << 30), 128),
            20
        );
        assert_eq!(
            resolve_adaptive_draft_tokens(0, false, Some(5 << 30), 128),
            8
        );
        assert_eq!(resolve_adaptive_draft_tokens(8, true, None, 128), 8);
        assert_eq!(resolve_adaptive_draft_tokens(0, true, None, 8), 7);
    }

    #[test]
    fn sampling_strategy_parser_is_explicit() {
        assert_eq!(
            parse_sampling_strategy("systematic").unwrap(),
            NodeSamplingStrategy::Systematic
        );
        assert_eq!(
            parse_sampling_strategy("targeted").unwrap(),
            NodeSamplingStrategy::Targeted
        );
        assert_eq!(
            parse_sampling_strategy("adaptive").unwrap(),
            NodeSamplingStrategy::Adaptive
        );
        assert!(parse_sampling_strategy("other").is_err());
    }
}
