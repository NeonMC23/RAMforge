//! RAMforge paged-KV admission/preflight policy.
//!
//! Admission decides, before avoidable allocations, whether a requested
//! RAMforge paged-KV operation is compatible with the current operational
//! state, verified capability, device identity, model/context limits, pool
//! occupancy and the RAMforge-owned device budget. It is policy over the
//! existing ledger and forgeCORE observations; it is not a native allocator.
//! The manager/ledger and sequence table still revalidate at the actual
//! reservation/table boundary, so admission never relies on a time-of-check
//! capacity assumption for overcommit safety.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use serde::{Deserialize, Serialize};

use crate::cuda_paged_kv::{paged_kv_block_count_for_tokens, CudaPagedKvEvictionPolicy};
use crate::device_budget::DeviceBudgetSnapshot;
use crate::gpu_operational::{GpuDeviceReadiness, GpuOperationalState};
use crate::gpu_runtime::{GpuDeviceSnapshot, R12CapabilityState};

pub const GPU_ADMISSION_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuAdmissionOperation {
    BeginSequence,
    DecodeSequence,
    AllocateBlocks,
}

impl GpuAdmissionOperation {
    pub fn label(self) -> &'static str {
        match self {
            Self::BeginSequence => "begin_sequence",
            Self::DecodeSequence => "decode_sequence",
            Self::AllocateBlocks => "allocate_blocks",
        }
    }
}

/// Request presented to RAMforge admission. `required_tokens`/continuation
/// token counts plus existing manager state determine the number of blocks
/// needed before any native call or allocation is attempted.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "operation", rename_all = "snake_case")]
pub enum GpuPagedKvAdmissionRequest {
    BeginSequence {
        sequence: Option<u32>,
        required_tokens: u32,
        device_selector: Option<String>,
    },
    DecodeSequence {
        sequence: u32,
        continuation_tokens: u32,
        device_selector: Option<String>,
    },
    AllocateBlocks {
        blocks: u32,
        device_selector: Option<String>,
    },
}

impl GpuPagedKvAdmissionRequest {
    pub fn operation(&self) -> GpuAdmissionOperation {
        match self {
            Self::BeginSequence { .. } => GpuAdmissionOperation::BeginSequence,
            Self::DecodeSequence { .. } => GpuAdmissionOperation::DecodeSequence,
            Self::AllocateBlocks { .. } => GpuAdmissionOperation::AllocateBlocks,
        }
    }

    pub fn device_selector(&self) -> Option<&str> {
        match self {
            Self::BeginSequence { device_selector, .. }
            | Self::DecodeSequence { device_selector, .. }
            | Self::AllocateBlocks { device_selector, .. } => device_selector.as_deref(),
        }
    }
}

/// Existing sequence block binding that would require a COW destination if
/// the planned write touches its logical page.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuAdmissionCowBlock {
    pub logical_index: u32,
    pub block_id: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuAdmissionSequenceState {
    pub sequence: u32,
    pub capacity_tokens: u32,
    pub committed_tokens: u32,
    pub blocks: u32,
    /// Existing logical pages whose physical block is shared by more than one
    /// sequence or natively immutable. Admission intersects these entries with
    /// planned write positions and deduplicates by physical `block_id`.
    #[serde(default)]
    pub cow_blocks: Vec<GpuAdmissionCowBlock>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuAdmissionContext {
    pub operational_state: GpuOperationalState,
    pub operational_generation: u64,
    pub operational_reason: Option<String>,
    pub runtime_initialized: bool,
    pub execution_usable: bool,
    pub native_paged_kv_capability: R12CapabilityState,
    pub native_paged_kv_reason: Option<String>,
    pub runtime_device: Option<GpuDeviceSnapshot>,
    pub configured_device_selector: Option<String>,
    pub manager_device_matches_runtime: bool,
    pub managed_state_consistent: bool,
    pub block_tokens: u32,
    pub block_bytes: u64,
    pub context_per_sequence: u32,
    pub sequence_max: u32,
    pub active_sequences: Vec<GpuAdmissionSequenceState>,
    pub next_free_sequence_slot: Option<u32>,
    pub reusable_free_blocks: u32,
    pub free_blocks: u32,
    pub blocked_free_blocks: u32,
    pub pending_release_blocks: u32,
    pub budget: DeviceBudgetSnapshot,
    pub eviction_policy: CudaPagedKvEvictionPolicy,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuAdmissionRejectionCode {
    RuntimeNotReady,
    CapabilityUnavailable,
    DeviceMismatch,
    InvalidConfiguration,
    InvalidSequence,
    SequenceSlotUnavailable,
    ContextLimitExceeded,
    BlockGeometryInvalid,
    PoolCapacityExceeded,
    ManagedStateInconsistent,
    BudgetInsufficient,
    CowSpareCapacityInsufficient,
    PendingReleaseReserved,
    BoundaryRevalidationFailed,
}

impl GpuAdmissionRejectionCode {
    pub fn label(self) -> &'static str {
        match self {
            Self::RuntimeNotReady => "runtime_not_ready",
            Self::CapabilityUnavailable => "capability_unavailable",
            Self::DeviceMismatch => "device_mismatch",
            Self::InvalidConfiguration => "invalid_configuration",
            Self::InvalidSequence => "invalid_sequence",
            Self::SequenceSlotUnavailable => "sequence_slot_unavailable",
            Self::ContextLimitExceeded => "context_limit_exceeded",
            Self::BlockGeometryInvalid => "block_geometry_invalid",
            Self::PoolCapacityExceeded => "pool_capacity_exceeded",
            Self::ManagedStateInconsistent => "managed_state_inconsistent",
            Self::BudgetInsufficient => "budget_insufficient",
            Self::CowSpareCapacityInsufficient => "cow_spare_capacity_insufficient",
            Self::PendingReleaseReserved => "pending_release_reserved",
            Self::BoundaryRevalidationFailed => "boundary_revalidation_failed",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuAdmissionRejection {
    pub code: GpuAdmissionRejectionCode,
    pub message: String,
    pub operational_state: Option<GpuOperationalState>,
    pub native_paged_kv_capability: Option<R12CapabilityState>,
    pub sequence: Option<u32>,
    pub required_new_blocks: u32,
    #[serde(default)]
    pub logical_blocks_required: u32,
    #[serde(default)]
    pub logical_new_blocks: u32,
    #[serde(default)]
    pub cow_blocks_required: u32,
    #[serde(default)]
    pub planned_physical_new_blocks: u32,
    #[serde(default)]
    pub planned_physical_blocks_total: u32,
    pub reusable_free_blocks_applied: u32,
    pub required_new_bytes: u64,
    pub available_bytes: Option<u64>,
    pub capacity_bytes: Option<u64>,
    pub pending_release_bytes: Option<u64>,
    pub reusable_free_blocks_available: Option<u32>,
    pub active_sequences: Option<u32>,
    pub sequence_limit: Option<u32>,
    #[serde(default)]
    pub block_tokens: u32,
    #[serde(default)]
    pub block_bytes: u64,
    #[serde(default)]
    pub context_per_sequence: u32,
}

/// Derived physical block plan for one admission request. Logical page growth
/// and COW spare destinations are counted separately, then combined into the
/// physical demand that reusable/free capacity and the device budget must fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct AdmissionBlockPlan {
    logical_blocks_required: u32,
    logical_new_blocks: u32,
    cow_blocks_required: u32,
    planned_physical_new_blocks: u32,
    planned_physical_blocks_total: u32,
    reusable_free_blocks_applied: u32,
    new_blocks_required: u32,
    required_new_bytes: u64,
    logical_only_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuAdmissionDecision {
    pub schema_version: u32,
    pub accepted: bool,
    pub operation: GpuAdmissionOperation,
    pub evaluated_state: GpuOperationalState,
    pub lifecycle_generation: u64,
    #[serde(default)]
    pub logical_blocks_required: u32,
    #[serde(default)]
    pub logical_new_blocks: u32,
    #[serde(default)]
    pub cow_blocks_required: u32,
    #[serde(default)]
    pub planned_physical_new_blocks: u32,
    #[serde(default)]
    pub planned_physical_blocks_total: u32,
    pub reusable_free_blocks_applied: u32,
    pub new_blocks_required: u32,
    pub new_bytes_required: u64,
    pub available_bytes_at_evaluation: u64,
    pub pending_release_bytes_reserved: u64,
    #[serde(default)]
    pub reusable_free_blocks_available: u32,
    #[serde(default)]
    pub pending_release_blocks_at_evaluation: u32,
    #[serde(default)]
    pub blocked_free_blocks_at_evaluation: u32,
    pub active_sequences_at_evaluation: u32,
    #[serde(default)]
    pub block_tokens: u32,
    #[serde(default)]
    pub block_bytes: u64,
    #[serde(default)]
    pub context_per_sequence: u32,
    pub rejection: Option<GpuAdmissionRejection>,
    pub notes: Vec<String>,
}

impl fmt::Display for GpuAdmissionDecision {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.rejection.as_ref() {
            Some(rejection) => write!(
                formatter,
                "admission rejected for {}: [{}] {}",
                self.operation.label(),
                rejection.code.label(),
                rejection.message
            ),
            None => write!(
                formatter,
                "admission accepted for {} (logical_blocks_required={}, logical_new_blocks={}, cow_blocks_required={}, planned_physical_new_blocks={}, reusable_free_blocks_applied={}, new_blocks_required={}, new_bytes_required={})",
                self.operation.label(),
                self.logical_blocks_required,
                self.logical_new_blocks,
                self.cow_blocks_required,
                self.planned_physical_new_blocks,
                self.reusable_free_blocks_applied,
                self.new_blocks_required,
                self.new_bytes_required
            ),
        }
    }
}

impl GpuAdmissionDecision {
    fn base(
        context: &GpuAdmissionContext,
        operation: GpuAdmissionOperation,
        reusable_free_blocks_applied: u32,
        new_blocks_required: u32,
        new_bytes_required: u64,
    ) -> Self {
        Self {
            schema_version: GPU_ADMISSION_SCHEMA_VERSION,
            accepted: false,
            operation,
            evaluated_state: context.operational_state,
            lifecycle_generation: context.operational_generation,
            logical_blocks_required: 0,
            logical_new_blocks: 0,
            cow_blocks_required: 0,
            planned_physical_new_blocks: 0,
            planned_physical_blocks_total: 0,
            reusable_free_blocks_applied,
            new_blocks_required,
            new_bytes_required,
            available_bytes_at_evaluation: context.budget.available_bytes,
            pending_release_bytes_reserved: context.budget.pending_release_bytes,
            reusable_free_blocks_available: context.reusable_free_blocks,
            pending_release_blocks_at_evaluation: context.pending_release_blocks,
            blocked_free_blocks_at_evaluation: context.blocked_free_blocks,
            active_sequences_at_evaluation: context.active_sequences.len() as u32,
            block_tokens: context.block_tokens,
            block_bytes: context.block_bytes,
            context_per_sequence: context.context_per_sequence,
            rejection: None,
            notes: default_notes(context),
        }
    }

    fn with_plan(mut self, plan: &AdmissionBlockPlan) -> Self {
        self.logical_blocks_required = plan.logical_blocks_required;
        self.logical_new_blocks = plan.logical_new_blocks;
        self.cow_blocks_required = plan.cow_blocks_required;
        self.planned_physical_new_blocks = plan.planned_physical_new_blocks;
        self.planned_physical_blocks_total = plan.planned_physical_blocks_total;
        self.reusable_free_blocks_applied = plan.reusable_free_blocks_applied;
        self.new_blocks_required = plan.new_blocks_required;
        self.new_bytes_required = plan.required_new_bytes;
        self
    }

    fn reject(mut self, context: &GpuAdmissionContext, rejection: GpuAdmissionRejection) -> Self {
        self.accepted = false;
        self.rejection = Some(rejection);
        let _ = context;
        self
    }

    fn accept(mut self) -> Self {
        self.accepted = true;
        self.rejection = None;
        self
    }
}

fn default_notes(context: &GpuAdmissionContext) -> Vec<String> {
    let mut notes = vec![
        "Admission evaluates only RAMforge-owned operational state, validated model/config/context limits, the RAMforge DeviceMemoryBudget ledger, reusable quiescent blocks and optional host coordination; forgeCORE native model/context/compute allocations are outside this ledger and are not estimated or overcommitted."
            .to_string(),
        "Admission is a policy gate, not a native allocation guarantee: the manager, sequence table and DeviceMemoryBudget revalidate slot/device/quiescence/budget at the actual reservation boundary."
            .to_string(),
    ];
    if context.budget.pending_release_bytes > 0 {
        notes.push(format!(
            "pending_release_bytes={} remain charged until native owner views/leases drain and are excluded from immediately available capacity",
            context.budget.pending_release_bytes
        ));
    }
    if context.blocked_free_blocks > 0 {
        notes.push(format!(
            "blocked_free_blocks={} are not natively quiescent and are not counted as reusable capacity",
            context.blocked_free_blocks
        ));
    }
    notes
}

fn blocks_for_tokens(tokens: u32, block_tokens: u32) -> Option<u32> {
    paged_kv_block_count_for_tokens(tokens, block_tokens)
}

/// Count unique physical blocks requiring a COW destination among the logical
/// pages touched by a contiguous planned write range `[first_logical,
/// last_logical]`. Only existing pages (`logical_index < state.blocks`) are
/// considered; logical growth allocates fresh private blocks and never needs a
/// COW spare. Multiple positions in one shared block share one destination.
fn cow_blocks_for_logical_range(
    state: &GpuAdmissionSequenceState,
    first_logical: u32,
    last_logical: u32,
) -> u32 {
    let mut block_ids = BTreeSet::new();
    for cow in &state.cow_blocks {
        if cow.logical_index >= state.blocks {
            continue;
        }
        if cow.logical_index >= first_logical && cow.logical_index <= last_logical {
            block_ids.insert(cow.block_id);
        }
    }
    u32::try_from(block_ids.len()).unwrap_or(u32::MAX)
}

impl GpuAdmissionRejection {
    fn with_plan(mut self, plan: &AdmissionBlockPlan) -> Self {
        self.required_new_blocks = plan.new_blocks_required;
        self.logical_blocks_required = plan.logical_blocks_required;
        self.logical_new_blocks = plan.logical_new_blocks;
        self.cow_blocks_required = plan.cow_blocks_required;
        self.planned_physical_new_blocks = plan.planned_physical_new_blocks;
        self.planned_physical_blocks_total = plan.planned_physical_blocks_total;
        self.reusable_free_blocks_applied = plan.reusable_free_blocks_applied;
        self.required_new_bytes = plan.required_new_bytes;
        self
    }
}

fn base_rejection(
    context: &GpuAdmissionContext,
    code: GpuAdmissionRejectionCode,
    message: String,
    sequence: Option<u32>,
    new_blocks_required: u32,
    reusable_applied: u32,
    required_new_bytes: u64,
) -> GpuAdmissionRejection {
    GpuAdmissionRejection {
        code,
        message,
        operational_state: Some(context.operational_state),
        native_paged_kv_capability: Some(context.native_paged_kv_capability),
        sequence,
        required_new_blocks: new_blocks_required,
        logical_blocks_required: 0,
        logical_new_blocks: 0,
        cow_blocks_required: 0,
        planned_physical_new_blocks: 0,
        planned_physical_blocks_total: 0,
        reusable_free_blocks_applied: reusable_applied,
        required_new_bytes,
        available_bytes: Some(context.budget.available_bytes),
        capacity_bytes: Some(context.budget.effective_limit_bytes),
        pending_release_bytes: Some(context.budget.pending_release_bytes),
        reusable_free_blocks_available: Some(context.reusable_free_blocks),
        active_sequences: Some(context.active_sequences.len() as u32),
        sequence_limit: Some(context.sequence_max),
        block_tokens: context.block_tokens,
        block_bytes: context.block_bytes,
        context_per_sequence: context.context_per_sequence,
    }
}

/// Evaluate one admission request against a snapshot of RAMforge operational,
/// capability, model/context, pool and budget facts. This function is pure and
/// read-only; the caller records the resulting decision in admission counters.
pub fn evaluate_gpu_paged_kv_admission(
    context: &GpuAdmissionContext,
    request: &GpuPagedKvAdmissionRequest,
) -> GpuAdmissionDecision {
    let operation = request.operation();
    let base = GpuAdmissionDecision::base(context, operation, 0, 0, 0);

    // 1. Operational state gate: only Ready admits new work.
    if context.operational_state != GpuOperationalState::Ready {
        let reason = context
            .operational_reason
            .clone()
            .unwrap_or_else(|| "operational state does not admit new work".to_string());
        return base.reject(
            context,
            base_rejection(
                context,
                GpuAdmissionRejectionCode::RuntimeNotReady,
                format!(
                    "GPU runtime is not ready for {}: state={}, reason={}",
                    operation.label(),
                    context.operational_state.label(),
                    reason
                ),
                sequence_from_request(request),
                0,
                0,
                0,
            ),
        );
    }

    // 2. Runtime readiness / native capability gate. Generic CUDA presence is
    // never enough; device init, execution usability and verified R12.4
    // paged-KV capability are all required.
    let readiness = GpuDeviceReadiness::from_snapshot(
        context.runtime_device.as_ref(),
        context.runtime_initialized,
    );
    let capability_ok = context.runtime_initialized
        && context.execution_usable
        && readiness.execution_usable
        && context.native_paged_kv_capability == R12CapabilityState::Supported;
    if !capability_ok {
        let mut reasons = Vec::new();
        if !context.runtime_initialized {
            reasons.push("GPU runtime device is not initialized".to_string());
        }
        if !context.execution_usable {
            reasons.push("RAMforge execution usability assessment is false".to_string());
        }
        reasons.extend(readiness.reasons.iter().cloned());
        if context.native_paged_kv_capability != R12CapabilityState::Supported {
            reasons.push(format!(
                "native R12.4 paged-KV capability is '{}': {}",
                context.native_paged_kv_capability.label(),
                context
                    .native_paged_kv_reason
                    .clone()
                    .unwrap_or_else(|| "not verified".to_string())
            ));
        }
        return base.reject(
            context,
            base_rejection(
                context,
                GpuAdmissionRejectionCode::CapabilityUnavailable,
                format!(
                    "GPU capability unavailable for {}: capability={}, reasons={}",
                    operation.label(),
                    context.native_paged_kv_capability.label(),
                    reasons.join("; ")
                ),
                sequence_from_request(request),
                0,
                0,
                0,
            ),
        );
    }

    // 3. Device identity validation against initialized runtime and optional
    // configured/request selectors.
    let Some(device) = context.runtime_device.as_ref() else {
        return base.reject(
            context,
            base_rejection(
                context,
                GpuAdmissionRejectionCode::DeviceMismatch,
                "no initialized runtime device snapshot is available".to_string(),
                sequence_from_request(request),
                0,
                0,
                0,
            ),
        );
    };
    if !context.manager_device_matches_runtime {
        return base.reject(
            context,
            base_rejection(
                context,
                GpuAdmissionRejectionCode::DeviceMismatch,
                "paged-KV manager device id does not match initialized runtime device".to_string(),
                sequence_from_request(request),
                0,
                0,
                0,
            ),
        );
    }
    if let Some(configured) = context.configured_device_selector.as_deref() {
        if !device.matches_selector(configured) {
            return base.reject(
                context,
                base_rejection(
                    context,
                    GpuAdmissionRejectionCode::DeviceMismatch,
                    format!(
                        "configured device selector '{configured}' does not match initialized device cuda:{} '{}'",
                        device.ordinal, device.name
                    ),
                    sequence_from_request(request),
                    0,
                    0,
                    0,
                ),
            );
        }
    }
    if let Some(requested) = request.device_selector() {
        if !device.matches_selector(requested) {
            return base.reject(
                context,
                base_rejection(
                    context,
                    GpuAdmissionRejectionCode::DeviceMismatch,
                    format!(
                        "requested device selector '{requested}' does not match initialized device cuda:{} '{}'",
                        device.ordinal, device.name
                    ),
                    sequence_from_request(request),
                    0,
                    0,
                    0,
                ),
            );
        }
    }

    if !context.managed_state_consistent {
        return base.reject(
            context,
            base_rejection(
                context,
                GpuAdmissionRejectionCode::ManagedStateInconsistent,
                "managed/native paged-KV consistency check failed before admission".to_string(),
                sequence_from_request(request),
                0,
                0,
                0,
            ),
        );
    }

    // 4. Block geometry and context bounds.
    if context.block_tokens == 0 || context.block_bytes == 0 {
        return base.reject(
            context,
            base_rejection(
                context,
                GpuAdmissionRejectionCode::BlockGeometryInvalid,
                format!(
                    "invalid paged-KV block geometry: block_tokens={}, block_bytes={}",
                    context.block_tokens, context.block_bytes
                ),
                sequence_from_request(request),
                0,
                0,
                0,
            ),
        );
    }
    if context.context_per_sequence == 0 || context.sequence_max == 0 {
        return base.reject(
            context,
            base_rejection(
                context,
                GpuAdmissionRejectionCode::InvalidConfiguration,
                format!(
                    "invalid native context configuration: context_per_sequence={}, sequence_max={}",
                    context.context_per_sequence, context.sequence_max
                ),
                sequence_from_request(request),
                0,
                0,
                0,
            ),
        );
    }

    let active_count = u32::try_from(context.active_sequences.len()).unwrap_or(u32::MAX);
    let (sequence, existing_blocks, required_blocks_total, cow_blocks_required) = match request {
        GpuPagedKvAdmissionRequest::BeginSequence {
            sequence,
            required_tokens,
            ..
        } => {
            if *required_tokens == 0 {
                return base.reject(
                    context,
                    base_rejection(
                        context,
                        GpuAdmissionRejectionCode::InvalidConfiguration,
                        "begin_sequence required_tokens must be greater than zero".to_string(),
                        *sequence,
                        0,
                        0,
                        0,
                    ),
                );
            }
            if *required_tokens > context.context_per_sequence {
                return base.reject(
                    context,
                    base_rejection(
                        context,
                        GpuAdmissionRejectionCode::ContextLimitExceeded,
                        format!(
                            "begin_sequence required_tokens={} exceeds per-sequence context {}",
                            required_tokens, context.context_per_sequence
                        ),
                        *sequence,
                        0,
                        0,
                        0,
                    ),
                );
            }
            if let Some(seq) = sequence {
                if *seq >= context.sequence_max {
                    return base.reject(
                        context,
                        base_rejection(
                            context,
                            GpuAdmissionRejectionCode::InvalidSequence,
                            format!(
                                "sequence {seq} is outside n_seq_max {}",
                                context.sequence_max
                            ),
                            Some(*seq),
                            0,
                            0,
                            0,
                        ),
                    );
                }
                if context.active_sequences.iter().any(|state| state.sequence == *seq) {
                    return base.reject(
                        context,
                        base_rejection(
                            context,
                            GpuAdmissionRejectionCode::SequenceSlotUnavailable,
                            format!("sequence slot {seq} is already bound"),
                            Some(*seq),
                            0,
                            0,
                            0,
                        ),
                    );
                }
            } else {
                if active_count >= context.sequence_max {
                    return base.reject(
                        context,
                        base_rejection(
                            context,
                            GpuAdmissionRejectionCode::SequenceSlotUnavailable,
                            format!(
                                "no free sequence slot: active_sequences={} n_seq_max={}",
                                active_count, context.sequence_max
                            ),
                            None,
                            0,
                            0,
                            0,
                        ),
                    );
                }
                if context.next_free_sequence_slot.is_none() {
                    return base.reject(
                        context,
                        base_rejection(
                            context,
                            GpuAdmissionRejectionCode::SequenceSlotUnavailable,
                            "manager reported no free native sequence slot".to_string(),
                            None,
                            0,
                            0,
                            0,
                        ),
                    );
                }
            }
            let Some(blocks) = blocks_for_tokens(*required_tokens, context.block_tokens) else {
                return base.reject(
                    context,
                    base_rejection(
                        context,
                        GpuAdmissionRejectionCode::BlockGeometryInvalid,
                        "block count overflow while computing sequence capacity".to_string(),
                        *sequence,
                        0,
                        0,
                        0,
                    ),
                );
            };
            (*sequence, 0u32, blocks, 0u32)
        }
        GpuPagedKvAdmissionRequest::DecodeSequence {
            sequence,
            continuation_tokens,
            ..
        } => {
            if *continuation_tokens == 0 {
                return base.reject(
                    context,
                    base_rejection(
                        context,
                        GpuAdmissionRejectionCode::InvalidConfiguration,
                        "decode_sequence continuation_tokens must be greater than zero".to_string(),
                        Some(*sequence),
                        0,
                        0,
                        0,
                    ),
                );
            }
            let Some(state) = context
                .active_sequences
                .iter()
                .find(|state| state.sequence == *sequence)
            else {
                return base.reject(
                    context,
                    base_rejection(
                        context,
                        GpuAdmissionRejectionCode::InvalidSequence,
                        format!("sequence {sequence} is not bound"),
                        Some(*sequence),
                        0,
                        0,
                        0,
                    ),
                );
            };
            let Some(total_tokens) = state.committed_tokens.checked_add(*continuation_tokens) else {
                return base.reject(
                    context,
                    base_rejection(
                        context,
                        GpuAdmissionRejectionCode::ContextLimitExceeded,
                        format!("sequence {sequence} token count overflow"),
                        Some(*sequence),
                        0,
                        0,
                        0,
                    ),
                );
            };
            if total_tokens > context.context_per_sequence {
                return base.reject(
                    context,
                    base_rejection(
                        context,
                        GpuAdmissionRejectionCode::ContextLimitExceeded,
                        format!(
                            "sequence {sequence} would reach {total_tokens} tokens, exceeding per-sequence context {}",
                            context.context_per_sequence
                        ),
                        Some(*sequence),
                        0,
                        0,
                        0,
                    ),
                );
            }
            if state.committed_tokens > state.capacity_tokens
                || state.blocks == 0
                || blocks_for_tokens(state.committed_tokens, context.block_tokens)
                    .is_none_or(|committed_blocks| committed_blocks > state.blocks)
            {
                return base.reject(
                    context,
                    base_rejection(
                        context,
                        GpuAdmissionRejectionCode::ManagedStateInconsistent,
                        format!(
                            "sequence {sequence} managed geometry is inconsistent: committed_tokens={}, capacity_tokens={}, blocks={}, block_tokens={}",
                            state.committed_tokens,
                            state.capacity_tokens,
                            state.blocks,
                            context.block_tokens
                        ),
                        Some(*sequence),
                        0,
                        0,
                        0,
                    ),
                );
            }
            let Some(blocks) = blocks_for_tokens(total_tokens, context.block_tokens) else {
                return base.reject(
                    context,
                    base_rejection(
                        context,
                        GpuAdmissionRejectionCode::BlockGeometryInvalid,
                        "block count overflow while computing decode capacity".to_string(),
                        Some(*sequence),
                        0,
                        0,
                        0,
                    ),
                );
            };
            let first_logical = state.committed_tokens / context.block_tokens;
            let last_logical = (total_tokens - 1) / context.block_tokens;
            let cow_blocks_required =
                cow_blocks_for_logical_range(state, first_logical, last_logical);
            (Some(*sequence), state.blocks, blocks, cow_blocks_required)
        }
        GpuPagedKvAdmissionRequest::AllocateBlocks { blocks, .. } => {
            if *blocks == 0 {
                return base.reject(
                    context,
                    base_rejection(
                        context,
                        GpuAdmissionRejectionCode::InvalidConfiguration,
                        "allocate_blocks blocks must be greater than zero".to_string(),
                        None,
                        0,
                        0,
                        0,
                    ),
                );
            }
            (None, 0u32, *blocks, 0u32)
        }
    };

    let logical_new_blocks = required_blocks_total.saturating_sub(existing_blocks);
    let logical_blocks_required = existing_blocks.saturating_add(logical_new_blocks);
    let planned_physical_new_blocks = logical_new_blocks.saturating_add(cow_blocks_required);
    let planned_physical_blocks_total =
        logical_blocks_required.saturating_add(cow_blocks_required);
    let reusable_applied = planned_physical_new_blocks.min(context.reusable_free_blocks);
    let new_blocks_required = planned_physical_new_blocks.saturating_sub(reusable_applied);
    // Logical-growth-only demand is used only to classify a capacity rejection
    // as specifically COW-spare-driven when logical growth alone would fit.
    let logical_only_reusable = logical_new_blocks.min(context.reusable_free_blocks);
    let logical_only_new_blocks = logical_new_blocks.saturating_sub(logical_only_reusable);
    let logical_only_bytes = u64::from(logical_only_new_blocks)
        .saturating_mul(context.block_bytes);
    let mut plan = AdmissionBlockPlan {
        logical_blocks_required,
        logical_new_blocks,
        cow_blocks_required,
        planned_physical_new_blocks,
        planned_physical_blocks_total,
        reusable_free_blocks_applied: reusable_applied,
        new_blocks_required,
        required_new_bytes: 0,
        logical_only_bytes,
    };
    let Some(required_new_bytes) =
        u64::from(new_blocks_required).checked_mul(context.block_bytes)
    else {
        return base.reject(
            context,
            base_rejection(
                context,
                GpuAdmissionRejectionCode::PoolCapacityExceeded,
                "required block byte total overflow".to_string(),
                sequence,
                new_blocks_required,
                reusable_applied,
                0,
            )
            .with_plan(&plan),
        );
    };
    plan.required_new_bytes = required_new_bytes;
    let base = GpuAdmissionDecision::base(
        context,
        operation,
        reusable_applied,
        new_blocks_required,
        required_new_bytes,
    )
    .with_plan(&plan);

    // 5. Conservative device-budget gate: pending-release bytes are already in
    // `used_bytes` and are excluded from `available_bytes`; blocked free blocks
    // are not reusable. Only quiescent free blocks are applied above.
    if context.budget.used_bytes > context.budget.effective_limit_bytes {
        return base.reject(
            context,
            base_rejection(
                context,
                GpuAdmissionRejectionCode::InvalidConfiguration,
                format!(
                    "inconsistent device budget snapshot: used={} exceeds effective limit={}",
                    context.budget.used_bytes, context.budget.effective_limit_bytes
                ),
                sequence,
                new_blocks_required,
                reusable_applied,
                required_new_bytes,
            )
            .with_plan(&plan),
        );
    }
    if required_new_bytes > context.budget.available_bytes {
        let pending = context.budget.pending_release_bytes;
        let pending_could_cover = pending > 0
            && required_new_bytes
                <= context.budget.available_bytes.saturating_add(pending);
        let code = if pending_could_cover {
            GpuAdmissionRejectionCode::PendingReleaseReserved
        } else if cow_blocks_required > 0
            && plan.logical_only_bytes <= context.budget.available_bytes
        {
            // Logical growth alone fits; the shortfall is specifically the
            // additional COW spare-block demand on touched shared/immutable
            // pages.
            GpuAdmissionRejectionCode::CowSpareCapacityInsufficient
        } else {
            GpuAdmissionRejectionCode::BudgetInsufficient
        };
        let message = format!(
            "device budget rejected {}: code={}, logical_blocks_required={}, logical_new_blocks={}, cow_blocks_required={}, planned_physical_new_blocks={}, planned_physical_blocks_total={}, required_new_blocks={}, required_bytes={}, available_bytes={}, capacity_bytes={}, used_bytes={}, pending_release_bytes={}, pending_release_blocks={}, reusable_free_blocks_available={}, reusable_free_blocks_applied={}, blocked_free_blocks={}, eviction_policy={}",
            operation.label(),
            code.label(),
            plan.logical_blocks_required,
            plan.logical_new_blocks,
            plan.cow_blocks_required,
            plan.planned_physical_new_blocks,
            plan.planned_physical_blocks_total,
            new_blocks_required,
            required_new_bytes,
            context.budget.available_bytes,
            context.budget.effective_limit_bytes,
            context.budget.used_bytes,
            pending,
            context.pending_release_blocks,
            context.reusable_free_blocks,
            reusable_applied,
            context.blocked_free_blocks,
            context.eviction_policy.label()
        );
        return base.reject(
            context,
            base_rejection(
                context,
                code,
                message,
                sequence,
                new_blocks_required,
                reusable_applied,
                required_new_bytes,
            )
            .with_plan(&plan),
        );
    }

    base.accept()
}

/// Build an explicit rejection when no live attached session/manager is
/// available for full context evaluation. Read-only inspection paths use this
/// instead of inventing device/pool/budget facts.
pub fn reject_admission_without_runtime(
    operational_state: GpuOperationalState,
    lifecycle_generation: u64,
    reason: String,
    request: &GpuPagedKvAdmissionRequest,
) -> GpuAdmissionDecision {
    let operation = request.operation();
    let code = if operational_state == GpuOperationalState::Ready {
        GpuAdmissionRejectionCode::CapabilityUnavailable
    } else {
        GpuAdmissionRejectionCode::RuntimeNotReady
    };
    let message = if operational_state == GpuOperationalState::Ready {
        format!(
            "GPU admission cannot evaluate live paged-KV context for {}: {}",
            operation.label(),
            reason
        )
    } else {
        format!(
            "GPU runtime is not ready for {}: state={}, reason={}",
            operation.label(),
            operational_state.label(),
            reason
        )
    };
    let rejection = GpuAdmissionRejection {
        code,
        message,
        operational_state: Some(operational_state),
        native_paged_kv_capability: None,
        sequence: sequence_from_request(request),
        required_new_blocks: 0,
        logical_blocks_required: 0,
        logical_new_blocks: 0,
        cow_blocks_required: 0,
        planned_physical_new_blocks: 0,
        planned_physical_blocks_total: 0,
        reusable_free_blocks_applied: 0,
        required_new_bytes: 0,
        available_bytes: None,
        capacity_bytes: None,
        pending_release_bytes: None,
        reusable_free_blocks_available: None,
        active_sequences: None,
        sequence_limit: None,
        block_tokens: 0,
        block_bytes: 0,
        context_per_sequence: 0,
    };
    GpuAdmissionDecision {
        schema_version: GPU_ADMISSION_SCHEMA_VERSION,
        accepted: false,
        operation,
        evaluated_state: operational_state,
        lifecycle_generation,
        logical_blocks_required: 0,
        logical_new_blocks: 0,
        cow_blocks_required: 0,
        planned_physical_new_blocks: 0,
        planned_physical_blocks_total: 0,
        reusable_free_blocks_applied: 0,
        new_blocks_required: 0,
        new_bytes_required: 0,
        available_bytes_at_evaluation: 0,
        pending_release_bytes_reserved: 0,
        reusable_free_blocks_available: 0,
        pending_release_blocks_at_evaluation: 0,
        blocked_free_blocks_at_evaluation: 0,
        active_sequences_at_evaluation: 0,
        block_tokens: 0,
        block_bytes: 0,
        context_per_sequence: 0,
        rejection: Some(rejection),
        notes: vec![
            "No live initialized paged-KV attachment/session was available; no device, pool or budget facts were fabricated."
                .to_string(),
        ],
    }
}

fn sequence_from_request(request: &GpuPagedKvAdmissionRequest) -> Option<u32> {
    match request {
        GpuPagedKvAdmissionRequest::BeginSequence { sequence, .. } => *sequence,
        GpuPagedKvAdmissionRequest::DecodeSequence { sequence, .. } => Some(*sequence),
        GpuPagedKvAdmissionRequest::AllocateBlocks { .. } => None,
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuAdmissionSnapshot {
    pub schema_version: u32,
    pub requests_total: u64,
    pub accepted_total: u64,
    pub rejected_total: u64,
    pub boundary_rejections_total: u64,
    pub rejection_counts: BTreeMap<String, u64>,
    pub last_decision: Option<GpuAdmissionDecision>,
    pub last_rejection: Option<GpuAdmissionRejection>,
    pub last_boundary_rejection: Option<String>,
    pub notes: Vec<String>,
}

/// Bounded admission diagnostics. Only the last decision/rejection is retained
/// in full; aggregate counts are bounded by the rejection-code label set.
#[derive(Debug, Clone)]
pub struct GpuAdmissionState {
    requests_total: u64,
    accepted_total: u64,
    rejected_total: u64,
    boundary_rejections_total: u64,
    rejection_counts: BTreeMap<String, u64>,
    last_decision: Option<GpuAdmissionDecision>,
    last_rejection: Option<GpuAdmissionRejection>,
    last_boundary_rejection: Option<String>,
}

impl Default for GpuAdmissionState {
    fn default() -> Self {
        Self::new()
    }
}

impl GpuAdmissionState {
    pub fn new() -> Self {
        Self {
            requests_total: 0,
            accepted_total: 0,
            rejected_total: 0,
            boundary_rejections_total: 0,
            rejection_counts: BTreeMap::new(),
            last_decision: None,
            last_rejection: None,
            last_boundary_rejection: None,
        }
    }

    pub fn record_decision(&mut self, decision: GpuAdmissionDecision) {
        self.requests_total = self.requests_total.saturating_add(1);
        if decision.accepted {
            self.accepted_total = self.accepted_total.saturating_add(1);
        } else {
            self.rejected_total = self.rejected_total.saturating_add(1);
            if let Some(rejection) = decision.rejection.as_ref() {
                let key = rejection.code.label().to_string();
                let count = self.rejection_counts.entry(key).or_insert(0);
                *count = count.saturating_add(1);
                self.last_rejection = Some(rejection.clone());
            }
        }
        self.last_decision = Some(decision);
    }

    /// Record a failure at the actual reservation/table boundary after an
    /// admission accepted preflight. This is exceptional (single owner-thread
    /// execution), but visible if external native state or a race invalidated
    /// the preflight assumptions; the manager/ledger rolled back safely.
    pub fn record_boundary_rejection(&mut self, operation: &str, message: &str) {
        self.boundary_rejections_total = self.boundary_rejections_total.saturating_add(1);
        self.last_boundary_rejection = Some(format!("{operation}: {message}"));
    }

    pub fn snapshot(&self) -> GpuAdmissionSnapshot {
        GpuAdmissionSnapshot {
            schema_version: GPU_ADMISSION_SCHEMA_VERSION,
            requests_total: self.requests_total,
            accepted_total: self.accepted_total,
            rejected_total: self.rejected_total,
            boundary_rejections_total: self.boundary_rejections_total,
            rejection_counts: self.rejection_counts.clone(),
            last_decision: self.last_decision.clone(),
            last_rejection: self.last_rejection.clone(),
            last_boundary_rejection: self.last_boundary_rejection.clone(),
            notes: vec![
                "Only rejected/accepted policy decisions are counted; no admission result is a native allocation."
                    .to_string(),
                "Reservation-boundary rejections count operations that passed preflight but were rejected authoritatively by the manager/device ledger/table validation."
                    .to_string(),
            ],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device_budget::DeviceMemoryBudget;
    use std::sync::Arc;
    use crate::gpu_runtime::{
        GpuDeviceCapabilitiesSnapshot, GpuDeviceSnapshot, R12CapabilityState,
    };

    const BLOCK_BYTES: u64 = 86_016;

    fn device() -> GpuDeviceSnapshot {
        GpuDeviceSnapshot {
            index: 0,
            ordinal: 0,
            backend: "cuda".to_string(),
            kind: "gpu".to_string(),
            name: "NVIDIA GeForce RTX 3050 Laptop GPU".to_string(),
            backend_name: "CUDA0".to_string(),
            uuid: "GPU-TEST-3050".to_string(),
            total_bytes: 4 * 1024 * 1024 * 1024,
            free_bytes: 3 * 1024 * 1024 * 1024,
            compute_major: 8,
            compute_minor: 6,
            driver_version: 13050,
            initialized: true,
            available: true,
            healthy: true,
            last_error: String::new(),
            state: "available".to_string(),
            description: "test".to_string(),
            capabilities: GpuDeviceCapabilitiesSnapshot {
                bits: 0xffff,
                host_pageable: true,
                host_pinned: true,
                device_memory: true,
                async_transfers: true,
                device_to_device: true,
                streams: true,
                events: true,
                host_registration: true,
                device_registration: true,
                peer_to_peer: false,
                unified_memory: false,
                host_to_host: true,
            },
        }
    }

    fn budget(block_count_capacity: u64, committed_blocks: u64, pending_blocks: u64) -> DeviceBudgetSnapshot {
        let budget = DeviceMemoryBudget::new(
            "cuda:0 test",
            block_count_capacity * BLOCK_BYTES,
            0,
        )
        .expect("budget");
        for index in 0..committed_blocks {
            let id = budget
                .reserve(format!("committed:{index}"), BLOCK_BYTES)
                .unwrap();
            budget.commit(id).unwrap();
        }
        for index in 0..pending_blocks {
            let id = budget
                .reserve(format!("pending:{index}"), BLOCK_BYTES)
                .unwrap();
            budget.commit(id).unwrap();
            budget.mark_pending_release(id).unwrap();
        }
        budget.snapshot().unwrap()
    }

    fn context() -> GpuAdmissionContext {
        GpuAdmissionContext {
            operational_state: GpuOperationalState::Ready,
            operational_generation: 1,
            operational_reason: None,
            runtime_initialized: true,
            execution_usable: true,
            native_paged_kv_capability: R12CapabilityState::Supported,
            native_paged_kv_reason: Some("probe and context verified".to_string()),
            runtime_device: Some(device()),
            configured_device_selector: Some("cuda:0".to_string()),
            manager_device_matches_runtime: true,
            managed_state_consistent: true,
            block_tokens: 3,
            block_bytes: BLOCK_BYTES,
            context_per_sequence: 64,
            sequence_max: 2,
            active_sequences: Vec::new(),
            next_free_sequence_slot: Some(0),
            reusable_free_blocks: 0,
            free_blocks: 0,
            blocked_free_blocks: 0,
            pending_release_blocks: 0,
            budget: budget(8, 0, 0),
            eviction_policy: CudaPagedKvEvictionPolicy::EvictFreeLru,
        }
    }

    fn begin(sequence: Option<u32>, tokens: u32) -> GpuPagedKvAdmissionRequest {
        GpuPagedKvAdmissionRequest::BeginSequence {
            sequence,
            required_tokens: tokens,
            device_selector: Some("cuda:0".to_string()),
        }
    }

    fn decode(sequence: u32, tokens: u32) -> GpuPagedKvAdmissionRequest {
        GpuPagedKvAdmissionRequest::DecodeSequence {
            sequence,
            continuation_tokens: tokens,
            device_selector: Some("cuda:0".to_string()),
        }
    }

    #[test]
    fn accepts_ready_request_with_reusable_blocks_and_conservative_budget() {
        let mut ctx = context();
        ctx.reusable_free_blocks = 2;
        ctx.free_blocks = 2;
        ctx.budget = budget(4, 2, 0); // 2 used free blocks, 2 capacity left
        let decision = evaluate_gpu_paged_kv_admission(&ctx, &begin(None, 12));
        // 12 tokens / 3 = 4 blocks; 2 reused, 2 new blocks fit available capacity.
        assert!(decision.accepted, "{decision:?}");
        assert_eq!(decision.reusable_free_blocks_applied, 2);
        assert_eq!(decision.new_blocks_required, 2);
        assert_eq!(decision.new_bytes_required, 2 * BLOCK_BYTES);
        assert_eq!(decision.logical_blocks_required, 4);
        assert_eq!(decision.logical_new_blocks, 4);
        assert_eq!(decision.cow_blocks_required, 0);
        assert_eq!(decision.planned_physical_new_blocks, 4);
        assert_eq!(decision.planned_physical_blocks_total, 4);
        assert_eq!(decision.block_tokens, 3);
        assert_eq!(decision.block_bytes, BLOCK_BYTES);
        assert_eq!(decision.context_per_sequence, 64);
        assert_eq!(decision.reusable_free_blocks_available, 2);
        assert_eq!(decision.pending_release_blocks_at_evaluation, 0);
        assert_eq!(decision.blocked_free_blocks_at_evaluation, 0);
        assert!(decision.notes.iter().any(|note| note.contains("reservation boundary")));
    }

    #[test]
    fn rejects_non_ready_states_before_anything_else() {
        for state in [
            GpuOperationalState::Uninitialized,
            GpuOperationalState::Initializing,
            GpuOperationalState::Degraded,
            GpuOperationalState::Draining,
            GpuOperationalState::CleaningUp,
            GpuOperationalState::Shutdown,
            GpuOperationalState::Failed,
        ] {
            let mut ctx = context();
            ctx.operational_state = state;
            ctx.operational_reason = Some("last fault".to_string());
            let decision = evaluate_gpu_paged_kv_admission(&ctx, &begin(None, 3));
            assert!(!decision.accepted);
            let rejection = decision.rejection.unwrap();
            assert_eq!(rejection.code, GpuAdmissionRejectionCode::RuntimeNotReady);
            assert_eq!(rejection.operational_state, Some(state));
            assert!(rejection.message.contains(state.label()));
        }
    }

    #[test]
    fn rejects_unverified_or_unsupported_capability() {
        let mut ctx = context();
        ctx.native_paged_kv_capability = R12CapabilityState::RequiresProbe;
        ctx.native_paged_kv_reason = Some("no native probe yet".to_string());
        let decision = evaluate_gpu_paged_kv_admission(&ctx, &begin(None, 3));
        assert_eq!(
            decision.rejection.unwrap().code,
            GpuAdmissionRejectionCode::CapabilityUnavailable
        );
        assert!(decision.notes.iter().any(|note| note.contains("outside this ledger")));

        let mut ctx = context();
        ctx.runtime_initialized = false;
        ctx.execution_usable = false;
        let decision = evaluate_gpu_paged_kv_admission(&ctx, &begin(None, 3));
        assert_eq!(
            decision.rejection.unwrap().code,
            GpuAdmissionRejectionCode::CapabilityUnavailable
        );

        let mut ctx = context();
        ctx.native_paged_kv_capability = R12CapabilityState::Unsupported;
        ctx.native_paged_kv_reason = Some("missing native proc".to_string());
        let decision = evaluate_gpu_paged_kv_admission(&ctx, &begin(None, 3));
        let rejection = decision.rejection.unwrap();
        assert_eq!(rejection.code, GpuAdmissionRejectionCode::CapabilityUnavailable);
        assert!(rejection.message.contains("missing native proc"));
    }

    #[test]
    fn validates_device_identity_and_manager_identity() {
        let mut ctx = context();
        ctx.configured_device_selector = Some("cuda:1".to_string());
        let decision = evaluate_gpu_paged_kv_admission(&ctx, &begin(None, 3));
        assert_eq!(decision.rejection.unwrap().code, GpuAdmissionRejectionCode::DeviceMismatch);

        let mut ctx = context();
        ctx.manager_device_matches_runtime = false;
        let decision = evaluate_gpu_paged_kv_admission(&ctx, &begin(None, 3));
        assert_eq!(
            decision.rejection.unwrap().code,
            GpuAdmissionRejectionCode::DeviceMismatch
        );

        let ctx = context();
        let request = GpuPagedKvAdmissionRequest::BeginSequence {
            sequence: None,
            required_tokens: 3,
            device_selector: Some("GPU-OTHER".to_string()),
        };
        let decision = evaluate_gpu_paged_kv_admission(&ctx, &request);
        assert_eq!(decision.rejection.unwrap().code, GpuAdmissionRejectionCode::DeviceMismatch);

        let mut ctx = context();
        ctx.runtime_device = None;
        let decision = evaluate_gpu_paged_kv_admission(&ctx, &begin(None, 3));
        assert_eq!(
            decision.rejection.unwrap().code,
            GpuAdmissionRejectionCode::CapabilityUnavailable
        );
    }

    #[test]
    fn validates_context_geometry_and_sequence_slots() {
        let ctx = context();
        let decision = evaluate_gpu_paged_kv_admission(&ctx, &begin(None, 65));
        assert_eq!(decision.rejection.unwrap().code, GpuAdmissionRejectionCode::ContextLimitExceeded);

        let decision = evaluate_gpu_paged_kv_admission(&ctx, &begin(Some(2), 3));
        assert_eq!(decision.rejection.unwrap().code, GpuAdmissionRejectionCode::InvalidSequence);

        let mut full = context();
        full.active_sequences = vec![
            GpuAdmissionSequenceState { sequence: 0, capacity_tokens: 3, committed_tokens: 3, blocks: 1, cow_blocks: Vec::new() },
            GpuAdmissionSequenceState { sequence: 1, capacity_tokens: 3, committed_tokens: 3, blocks: 1, cow_blocks: Vec::new() },
        ];
        full.next_free_sequence_slot = None;
        let decision = evaluate_gpu_paged_kv_admission(&full, &begin(None, 3));
        assert_eq!(decision.rejection.unwrap().code, GpuAdmissionRejectionCode::SequenceSlotUnavailable);

        let decision = evaluate_gpu_paged_kv_admission(&full, &begin(Some(1), 3));
        assert_eq!(decision.rejection.unwrap().code, GpuAdmissionRejectionCode::SequenceSlotUnavailable);

        let mut bad = context();
        bad.block_bytes = 0;
        let decision = evaluate_gpu_paged_kv_admission(&bad, &begin(None, 3));
        assert_eq!(decision.rejection.unwrap().code, GpuAdmissionRejectionCode::BlockGeometryInvalid);

        let decision = evaluate_gpu_paged_kv_admission(&ctx, &decode(0, 1));
        assert_eq!(decision.rejection.unwrap().code, GpuAdmissionRejectionCode::InvalidSequence);

        let decision = evaluate_gpu_paged_kv_admission(
            &ctx,
            &GpuPagedKvAdmissionRequest::AllocateBlocks { blocks: 1, device_selector: None },
        );
        assert!(decision.accepted);
    }

    #[test]
    fn decode_extension_computes_only_new_blocks_and_respects_context() {
        let mut ctx = context();
        ctx.active_sequences = vec![GpuAdmissionSequenceState {
            sequence: 0,
            capacity_tokens: 9,
            committed_tokens: 8,
            blocks: 3,
            cow_blocks: Vec::new(),
        }];
        let decision = evaluate_gpu_paged_kv_admission(&ctx, &decode(0, 1));
        assert!(decision.accepted, "{decision:?}");
        assert_eq!(decision.new_blocks_required, 0);
        assert_eq!(decision.reusable_free_blocks_applied, 0);
        assert_eq!(decision.cow_blocks_required, 0);
        assert_eq!(decision.logical_new_blocks, 0);

        let mut ctx2 = ctx.clone();
        ctx2.reusable_free_blocks = 1;
        let decision = evaluate_gpu_paged_kv_admission(&ctx2, &decode(0, 4));
        // committed 8 + 4 = 12 => 4 blocks; 1 new block covered by reuse.
        assert!(decision.accepted, "{decision:?}");
        assert_eq!(decision.reusable_free_blocks_applied, 1);
        assert_eq!(decision.new_blocks_required, 0);
        assert_eq!(decision.logical_blocks_required, 4);
        assert_eq!(decision.logical_new_blocks, 1);
        assert_eq!(decision.cow_blocks_required, 0);
        assert_eq!(decision.planned_physical_new_blocks, 1);

        let decision = evaluate_gpu_paged_kv_admission(&ctx, &decode(0, 57));
        assert_eq!(decision.rejection.unwrap().code, GpuAdmissionRejectionCode::ContextLimitExceeded);
    }

    #[test]
    fn budget_rejection_is_explicit_and_accounts_for_pending_release_bytes() {
        let ctx = context();
        // Capacity 4 blocks, 3 committed blocks => only 1 block available.
        let mut low = ctx.clone();
        low.budget = budget(4, 3, 0);
        let decision = evaluate_gpu_paged_kv_admission(&low, &begin(None, 6)); // needs 2 blocks
        let rejection = decision.rejection.expect("budget rejection");
        assert_eq!(rejection.code, GpuAdmissionRejectionCode::BudgetInsufficient);
        assert!(rejection.message.contains("budget"));
        assert_eq!(rejection.required_new_blocks, 2);
        assert_eq!(rejection.required_new_bytes, 2 * BLOCK_BYTES);
        assert_eq!(rejection.available_bytes, Some(BLOCK_BYTES));

        // With 1 block pending release (charged), the extra capacity is not
        // assumed available: 2 used committed + 1 pending = 3 used, 1 available.
        let mut pending = ctx.clone();
        pending.budget = budget(4, 2, 1);
        let decision = evaluate_gpu_paged_kv_admission(&pending, &begin(None, 6));
        let rejection = decision.rejection.expect("pending rejection");
        assert_eq!(rejection.code, GpuAdmissionRejectionCode::PendingReleaseReserved);
        assert_eq!(rejection.pending_release_bytes, Some(BLOCK_BYTES));
        assert!(rejection.message.contains("pending_release_bytes=86016"));

        // One more capacity slot is enough; pending remains charged but is not
        // needed once the request fits the 2 available blocks.
        let mut fits = ctx.clone();
        fits.budget = budget(5, 2, 1);
        let decision = evaluate_gpu_paged_kv_admission(&fits, &begin(None, 6));
        assert!(decision.accepted, "{decision:?}");
        assert_eq!(decision.pending_release_bytes_reserved, BLOCK_BYTES);
        assert_eq!(decision.new_blocks_required, 2);

        // Pending bytes are not counted as reusable blocks; blocked free blocks
        // are not usable either.
        let mut blocked = ctx.clone();
        // One mapped block + one free block blocked by a lease fill capacity.
        blocked.budget = budget(2, 2, 0);
        blocked.blocked_free_blocks = 1;
        blocked.free_blocks = 1;
        blocked.reusable_free_blocks = 0;
        blocked.active_sequences = vec![GpuAdmissionSequenceState {
            sequence: 0,
            capacity_tokens: 3,
            committed_tokens: 3,
            blocks: 1,
            cow_blocks: Vec::new(),
        }];
        let decision = evaluate_gpu_paged_kv_admission(&blocked, &decode(0, 3));
        let rejection = decision.rejection.expect("needs one new block");
        assert_eq!(rejection.code, GpuAdmissionRejectionCode::BudgetInsufficient);
        assert_eq!(rejection.reusable_free_blocks_available, Some(0));
        assert_eq!(rejection.available_bytes, Some(0));

        let mut zero_tokens = ctx.clone();
        zero_tokens.active_sequences = vec![GpuAdmissionSequenceState {
            sequence: 0,
            capacity_tokens: 3,
            committed_tokens: 3,
            blocks: 1,
            cow_blocks: Vec::new(),
        }];
        let decision = evaluate_gpu_paged_kv_admission(&zero_tokens, &decode(0, 0));
        assert_eq!(
            decision.rejection.unwrap().code,
            GpuAdmissionRejectionCode::InvalidConfiguration
        );
    }

    #[test]
    fn managed_inconsistency_and_absent_runtime_rejections_are_explicit() {
        let mut ctx = context();
        ctx.managed_state_consistent = false;
        let decision = evaluate_gpu_paged_kv_admission(&ctx, &begin(None, 3));
        assert_eq!(
            decision.rejection.unwrap().code,
            GpuAdmissionRejectionCode::ManagedStateInconsistent
        );

        let request = begin(None, 3);
        let rejected = reject_admission_without_runtime(
            GpuOperationalState::Uninitialized,
            0,
            "no live attachment".to_string(),
            &request,
        );
        assert!(!rejected.accepted);
        let rejection = rejected.rejection.unwrap();
        assert_eq!(rejection.code, GpuAdmissionRejectionCode::RuntimeNotReady);
        assert!(rejection.message.contains("no live attachment"));

        let ready_without_context = reject_admission_without_runtime(
            GpuOperationalState::Ready,
            1,
            "live snapshot unavailable".to_string(),
            &request,
        );
        assert_eq!(
            ready_without_context.rejection.unwrap().code,
            GpuAdmissionRejectionCode::CapabilityUnavailable
        );
    }

    #[test]
    fn admission_state_counts_and_boundary_rejections_are_bounded() {
        let ctx = context();
        let mut state = GpuAdmissionState::new();
        let accepted = evaluate_gpu_paged_kv_admission(&ctx, &begin(None, 3));
        assert!(accepted.accepted);
        state.record_decision(accepted);
        let mut low_ctx = context();
        low_ctx.budget = budget(1, 1, 0);
        let rejected = evaluate_gpu_paged_kv_admission(&low_ctx, &begin(None, 3));
        assert!(!rejected.accepted);
        state.record_decision(rejected);
        state.record_boundary_rejection("begin_sequence", "reservation rejected by budget");
        let snapshot = state.snapshot();
        assert_eq!(snapshot.requests_total, 2);
        assert_eq!(snapshot.accepted_total, 1);
        assert_eq!(snapshot.rejected_total, 1);
        assert_eq!(snapshot.boundary_rejections_total, 1);
        assert_eq!(
            snapshot.rejection_counts.get("budget_insufficient"),
            Some(&1)
        );
        assert!(snapshot.last_rejection.is_some());
        assert!(snapshot.last_boundary_rejection.as_ref().is_some_and(|text| text.contains("reservation")));
        assert!(snapshot.last_decision.is_some());
        assert!(snapshot.notes.iter().any(|note| note.contains("authoritative")));
    }

    fn cow_block(logical_index: u32, block_id: u64) -> GpuAdmissionCowBlock {
        GpuAdmissionCowBlock {
            logical_index,
            block_id,
        }
    }

    fn sequence_state(
        sequence: u32,
        capacity_tokens: u32,
        committed_tokens: u32,
        blocks: u32,
        cow_blocks: Vec<GpuAdmissionCowBlock>,
    ) -> GpuAdmissionSequenceState {
        GpuAdmissionSequenceState {
            sequence,
            capacity_tokens,
            committed_tokens,
            blocks,
            cow_blocks,
        }
    }

    #[test]
    fn cow_demand_deduplicates_repeated_positions_and_duplicate_entries() {
        let mut ctx = context();
        ctx.active_sequences = vec![sequence_state(
            0,
            3,
            1,
            1,
            vec![
                cow_block(0, 10),
                cow_block(0, 10),
                cow_block(0, 10),
            ],
        )];
        // Two continuation tokens (positions 1 and 2) both touch logical page
        // 0; duplicate COW metadata for the same physical block is counted once.
        let decision = evaluate_gpu_paged_kv_admission(&ctx, &decode(0, 2));
        assert!(decision.accepted, "{decision:?}");
        assert_eq!(decision.logical_blocks_required, 1);
        assert_eq!(decision.logical_new_blocks, 0);
        assert_eq!(decision.cow_blocks_required, 1);
        assert_eq!(decision.planned_physical_new_blocks, 1);
        assert_eq!(decision.planned_physical_blocks_total, 2);
        assert_eq!(decision.new_blocks_required, 1);
        assert_eq!(decision.new_bytes_required, BLOCK_BYTES);
    }

    #[test]
    fn cow_demand_multiple_shared_blocks_and_logical_growth_are_separate() {
        let mut ctx = context();
        ctx.active_sequences = vec![sequence_state(
            0,
            6,
            2,
            2,
            vec![cow_block(0, 10), cow_block(1, 11)],
        )];
        // committed 2 + 5 = 7 => 3 logical blocks (one new logical block);
        // positions 2..7 touch shared logical pages 0 and 1 (two COW spares).
        let decision = evaluate_gpu_paged_kv_admission(&ctx, &decode(0, 5));
        assert!(decision.accepted, "{decision:?}");
        assert_eq!(decision.logical_blocks_required, 3);
        assert_eq!(decision.logical_new_blocks, 1);
        assert_eq!(decision.cow_blocks_required, 2);
        assert_eq!(decision.planned_physical_new_blocks, 3);
        assert_eq!(decision.planned_physical_blocks_total, 5);
        assert_eq!(decision.new_blocks_required, 3);
        assert_eq!(decision.new_bytes_required, 3 * BLOCK_BYTES);
    }

    #[test]
    fn suffices_for_logical_growth_and_cow_demand_or_rejects_cow_specifically() {
        let mut ctx = context();
        ctx.active_sequences = vec![sequence_state(0, 3, 2, 1, vec![cow_block(0, 10)])];
        // committed 2 + 4 = 6 => 2 logical blocks: one new logical block plus
        // one COW spare for shared page 0.
        ctx.budget = budget(3, 1, 0); // one existing block charged; 2 available
        let accepted = evaluate_gpu_paged_kv_admission(&ctx, &decode(0, 4));
        assert!(accepted.accepted, "{accepted:?}");
        assert_eq!(accepted.logical_blocks_required, 2);
        assert_eq!(accepted.logical_new_blocks, 1);
        assert_eq!(accepted.cow_blocks_required, 1);
        assert_eq!(accepted.planned_physical_new_blocks, 2);
        assert_eq!(accepted.planned_physical_blocks_total, 3);
        assert_eq!(accepted.new_blocks_required, 2);
        assert_eq!(accepted.new_bytes_required, 2 * BLOCK_BYTES);
        assert_eq!(accepted.available_bytes_at_evaluation, 2 * BLOCK_BYTES);

        let mut tight = ctx.clone();
        tight.budget = budget(2, 1, 0); // only one block available
        let rejected = evaluate_gpu_paged_kv_admission(&tight, &decode(0, 4));
        assert!(!rejected.accepted);
        let rejection = rejected.rejection.as_ref().expect("rejection detail");
        assert_eq!(
            rejection.code,
            GpuAdmissionRejectionCode::CowSpareCapacityInsufficient
        );
        assert_eq!(rejected.logical_blocks_required, 2);
        assert_eq!(rejected.logical_new_blocks, 1);
        assert_eq!(rejected.cow_blocks_required, 1);
        assert_eq!(rejected.planned_physical_new_blocks, 2);
        assert_eq!(rejected.planned_physical_blocks_total, 3);
        assert_eq!(rejected.new_blocks_required, 2);
        assert_eq!(rejected.new_bytes_required, 2 * BLOCK_BYTES);
        assert_eq!(rejection.required_new_blocks, 2);
        assert_eq!(rejection.logical_blocks_required, 2);
        assert_eq!(rejection.logical_new_blocks, 1);
        assert_eq!(rejection.cow_blocks_required, 1);
        assert_eq!(rejection.planned_physical_new_blocks, 2);
        assert_eq!(rejection.planned_physical_blocks_total, 3);
        assert_eq!(rejection.available_bytes, Some(BLOCK_BYTES));
        assert_eq!(rejection.reusable_free_blocks_available, Some(0));
        assert!(rejection.message.contains("cow_blocks_required=1"));
        assert!(rejection.message.contains("cow_spare_capacity_insufficient"));
    }

    #[test]
    fn cow_spare_demand_uses_reusable_blocks_and_respects_pending_release_bytes() {
        let mut reusable = context();
        reusable.active_sequences =
            vec![sequence_state(0, 3, 2, 1, vec![cow_block(0, 10)])];
        reusable.reusable_free_blocks = 1;
        reusable.free_blocks = 1;
        reusable.budget = budget(1, 1, 0); // full capacity, one reusable free block
        let decision = evaluate_gpu_paged_kv_admission(&reusable, &decode(0, 1));
        assert!(decision.accepted, "{decision:?}");
        assert_eq!(decision.logical_new_blocks, 0);
        assert_eq!(decision.cow_blocks_required, 1);
        assert_eq!(decision.planned_physical_new_blocks, 1);
        assert_eq!(decision.reusable_free_blocks_applied, 1);
        assert_eq!(decision.new_blocks_required, 0);
        assert_eq!(decision.new_bytes_required, 0);

        let mut pending = context();
        pending.active_sequences = vec![sequence_state(0, 3, 2, 1, vec![cow_block(0, 10)])];
        pending.pending_release_blocks = 1;
        pending.budget = budget(2, 1, 1); // 1 committed + 1 pending charged
        let rejected = evaluate_gpu_paged_kv_admission(&pending, &decode(0, 1));
        let rejection = rejected.rejection.as_ref().expect("pending detail");
        assert_eq!(
            rejection.code,
            GpuAdmissionRejectionCode::PendingReleaseReserved
        );
        assert_eq!(rejected.logical_new_blocks, 0);
        assert_eq!(rejected.cow_blocks_required, 1);
        assert_eq!(rejected.planned_physical_new_blocks, 1);
        assert_eq!(rejected.new_blocks_required, 1);
        assert_eq!(rejected.new_bytes_required, BLOCK_BYTES);
        assert_eq!(rejection.required_new_blocks, 1);
        assert_eq!(rejection.pending_release_bytes, Some(BLOCK_BYTES));
        assert_eq!(rejected.pending_release_bytes_reserved, BLOCK_BYTES);
        assert_eq!(rejected.pending_release_blocks_at_evaluation, 1);
        assert_eq!(rejected.available_bytes_at_evaluation, 0);
        assert!(rejection.message.contains("cow_blocks_required=1"));
        assert!(rejection.message.contains("pending_release_blocks=1"));
    }

    #[test]
    fn rejected_or_abandoned_admission_acquires_no_budget_reservation() {
        let budget = Arc::new(
            DeviceMemoryBudget::new("cuda:0 test", BLOCK_BYTES, 0).expect("budget"),
        );
        let mut ctx = context();
        ctx.budget = budget.snapshot().unwrap();
        let before = budget.snapshot().unwrap();

        let rejected = evaluate_gpu_paged_kv_admission(
            &ctx,
            &GpuPagedKvAdmissionRequest::AllocateBlocks {
                blocks: 2,
                device_selector: Some("cuda:0".to_string()),
            },
        );
        assert!(!rejected.accepted);
        assert_eq!(
            rejected.rejection.as_ref().map(|rejection| rejection.code),
            Some(GpuAdmissionRejectionCode::BudgetInsufficient)
        );
        assert_eq!(rejected.logical_blocks_required, 2);
        assert_eq!(rejected.cow_blocks_required, 0);
        assert_eq!(budget.snapshot().unwrap(), before);

        let accepted = evaluate_gpu_paged_kv_admission(
            &ctx,
            &GpuPagedKvAdmissionRequest::AllocateBlocks {
                blocks: 1,
                device_selector: Some("cuda:0".to_string()),
            },
        );
        assert!(accepted.accepted, "{accepted:?}");
        assert_eq!(accepted.new_blocks_required, 1);
        // Planning is read-only: abandoning/cancelling the accepted decision
        // leaves no reservation or charge behind.
        assert_eq!(budget.snapshot().unwrap(), before);
        assert_eq!(before.reservation_count, 0);
        assert_eq!(before.used_bytes, 0);
    }

    #[test]
    fn concurrent_admissions_compete_atomically_in_existing_budget_ledger() {
        let budget = Arc::new(
            DeviceMemoryBudget::new("cuda:0 test", BLOCK_BYTES, 0).expect("budget"),
        );
        let mut ctx = context();
        ctx.budget = budget.snapshot().unwrap();
        let request = GpuPagedKvAdmissionRequest::AllocateBlocks {
            blocks: 1,
            device_selector: Some("cuda:0".to_string()),
        };
        let left = evaluate_gpu_paged_kv_admission(&ctx, &request);
        let right = evaluate_gpu_paged_kv_admission(&ctx, &request);
        assert!(left.accepted && right.accepted);
        assert_eq!(budget.snapshot().unwrap().used_bytes, 0);

        let barrier = Arc::new(std::sync::Barrier::new(2));
        let results = std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for worker in 0..2 {
                let budget = Arc::clone(&budget);
                let barrier = Arc::clone(&barrier);
                handles.push(scope.spawn(move || {
                    barrier.wait();
                    budget.reserve(format!("concurrent:{worker}"), BLOCK_BYTES)
                }));
            }
            handles
                .into_iter()
                .map(|handle| handle.join().expect("worker"))
                .collect::<Vec<_>>()
        });
        let (winner, loser) = match results.as_slice() {
            [Ok(id), Err(error)] => (*id, error),
            [Err(error), Ok(id)] => (*id, error),
            other => panic!("expected exactly one reservation winner: {other:?}"),
        };
        assert!(
            loser.to_string().contains("insufficient")
                || loser.to_string().contains("capacity"),
            "{loser}"
        );
        let charged = budget.snapshot().unwrap();
        assert_eq!(charged.used_bytes, BLOCK_BYTES);
        assert_eq!(charged.reservation_count, 1);
        // Roll back the winning reservation (failed/cancelled caller path).
        assert_eq!(budget.cancel_reservation(winner).unwrap(), BLOCK_BYTES);
        let final_snapshot = budget.snapshot().unwrap();
        assert_eq!(final_snapshot.used_bytes, 0);
        assert_eq!(final_snapshot.reservation_count, 0);
        assert_eq!(final_snapshot.release_count, 1);
    }

    #[test]
    fn m34_geometry_boundaries_cover_partial_blocks_overflow_and_consistency() {
        // Block-token geometry: one token, exact block boundaries and a partial
        // final block all map to the intended logical block counts.
        let mut ctx = context();
        ctx.block_tokens = 4;
        ctx.block_bytes = 8192;
        ctx.budget = budget(16, 0, 0);
        for (tokens, expected_blocks) in [(1u32, 1u32), (4, 1), (5, 2), (8, 2), (9, 3), (64, 16)] {
            let decision = evaluate_gpu_paged_kv_admission(&ctx, &begin(None, tokens));
            assert!(decision.accepted, "{tokens}: {decision:?}");
            assert_eq!(decision.logical_blocks_required, expected_blocks);
            assert_eq!(decision.new_blocks_required, expected_blocks);
            assert_eq!(
                decision.new_bytes_required,
                u64::from(expected_blocks) * 8192
            );
            assert_eq!(decision.block_tokens, 4);
            assert_eq!(decision.block_bytes, 8192);
            assert_eq!(decision.context_per_sequence, 64);

            let rejection = evaluate_gpu_paged_kv_admission(&ctx, &begin(None, tokens + 1));
            if tokens == 64 {
                assert_eq!(
                    rejection.rejection.unwrap().code,
                    GpuAdmissionRejectionCode::ContextLimitExceeded
                );
            } else {
                assert!(rejection.accepted, "tokens+1: {rejection:?}");
            }
        }

        // Larger block geometry increases per-block bytes and physical demand
        // for the same context/token requirement.
        let small_geometry = evaluate_gpu_paged_kv_admission(&ctx, &begin(Some(0), 64));
        let mut large_ctx = ctx.clone();
        large_ctx.block_tokens = 64;
        large_ctx.block_bytes = 8192 * 16;
        let large_geometry = evaluate_gpu_paged_kv_admission(&large_ctx, &begin(Some(0), 64));
        assert_eq!(small_geometry.logical_blocks_required, 16);
        assert_eq!(large_geometry.logical_blocks_required, 1);
        assert_eq!(
            small_geometry.new_bytes_required,
            16 * 8192
        );
        assert_eq!(
            large_geometry.new_bytes_required,
            8192 * 16
        );

        // Decode at a full block boundary does not COW the previous full block;
        // writing into a partially committed shared block does.
        let mut partial = context();
        partial.block_tokens = 3;
        partial.active_sequences = vec![sequence_state(0, 3, 2, 1, vec![cow_block(0, 10)])];
        partial.budget = budget(4, 1, 0);
        let into_partial = evaluate_gpu_paged_kv_admission(&partial, &decode(0, 1));
        assert!(into_partial.accepted, "{into_partial:?}");
        assert_eq!(into_partial.logical_new_blocks, 0);
        assert_eq!(into_partial.cow_blocks_required, 1);
        assert_eq!(into_partial.new_blocks_required, 1);

        let mut full = context();
        full.block_tokens = 3;
        full.active_sequences = vec![sequence_state(0, 3, 3, 1, vec![cow_block(0, 10)])];
        full.budget = budget(4, 1, 0);
        let after_full = evaluate_gpu_paged_kv_admission(&full, &decode(0, 1));
        assert!(after_full.accepted, "{after_full:?}");
        assert_eq!(after_full.logical_blocks_required, 2);
        assert_eq!(after_full.logical_new_blocks, 1);
        assert_eq!(after_full.cow_blocks_required, 0);
        assert_eq!(after_full.new_blocks_required, 1);

        // Inconsistent managed geometry is rejected explicitly rather than
        // producing a rounded/understated allocation plan.
        let mut inconsistent = context();
        inconsistent.active_sequences =
            vec![sequence_state(0, 9, 8, 1, vec![cow_block(0, 10)])];
        let rejection =
            evaluate_gpu_paged_kv_admission(&inconsistent, &decode(0, 1)).rejection.unwrap();
        assert_eq!(
            rejection.code,
            GpuAdmissionRejectionCode::ManagedStateInconsistent
        );
        assert!(rejection.message.contains("blocks=1"));

        let mut overflow = context();
        overflow.block_tokens = u32::MAX;
        let rejection = evaluate_gpu_paged_kv_admission(&overflow, &begin(None, 2))
            .rejection
            .unwrap();
        assert_eq!(rejection.code, GpuAdmissionRejectionCode::BlockGeometryInvalid);
        assert_eq!(rejection.block_tokens, u32::MAX);
    }
}
