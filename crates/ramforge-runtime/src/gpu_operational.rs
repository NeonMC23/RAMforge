//! RAMforge-owned GPU operational state, readiness and recovery tracking.
//!
//! This module is an *operational policy view* over forgeCORE's existing safe
//! R12 GPU APIs. It does not duplicate native device state, native lifecycle,
//! resource registries, leases or synchronization. forgeCORE remains the sole
//! owner of those facts; RAMforge tracks whether its own orchestration may
//! safely admit, drain, clean up or report shutdown.

use std::collections::VecDeque;
use std::path::Path;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::cuda_paged_kv::{
    diagnose_model_compatibility, layout_for_model, validate_model_preflight,
    CudaPagedKvAttachment, CudaPagedKvCleanupReport, CudaPagedKvCompatibilityCode,
    CudaPagedKvCompatibilityDiagnostic, CudaPagedKvConfig, CudaPagedKvLayoutSnapshot,
};
use crate::forgecore::{ForgeCoreModelMetadata, ForgeCoreSession};
use crate::gpu_runtime::{
    discover_r12_gpu, GpuDeviceSnapshot, R12CapabilityState, R12GpuDiscoveryReport,
    R12PagedKvProbeResult,
};
use crate::model_architecture::inspect_architecture;

pub const GPU_OPERATIONAL_SCHEMA_VERSION: u32 = 1;
pub const GPU_OPERATIONAL_HISTORY_CAPACITY: usize = 64;

/// RAMforge operational view of the opted-in GPU runtime attachment.
///
/// This is not forgeCORE's native device state. It coordinates RAMforge
/// admission, draining, cleanup, recovery visibility and shutdown reporting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuOperationalState {
    Uninitialized,
    Initializing,
    Ready,
    Degraded,
    Draining,
    CleaningUp,
    Shutdown,
    Failed,
}

impl GpuOperationalState {
    pub fn label(self) -> &'static str {
        match self {
            Self::Uninitialized => "uninitialized",
            Self::Initializing => "initializing",
            Self::Ready => "ready",
            Self::Degraded => "degraded",
            Self::Draining => "draining",
            Self::CleaningUp => "cleaning_up",
            Self::Shutdown => "shutdown",
            Self::Failed => "failed",
        }
    }

    pub fn admits_new_work(self) -> bool {
        self == Self::Ready
    }

    pub fn label_vec() -> Vec<String> {
        [
            Self::Uninitialized,
            Self::Initializing,
            Self::Ready,
            Self::Degraded,
            Self::Draining,
            Self::CleaningUp,
            Self::Shutdown,
            Self::Failed,
        ]
        .into_iter()
        .map(|state| state.label().to_string())
        .collect()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuOperationalTrigger {
    InitializeRequested,
    InitializationRetryRequested,
    InitializationSucceeded,
    InitializationFailed,
    Degraded,
    FailureEscalated,
    DrainRequested,
    CleanupRequested,
    CleanupSucceeded,
    CleanupIncomplete,
    CleanupFailed,
    ShutdownFailed,
    RecoverySucceeded,
    RecoveryFailed,
}

impl GpuOperationalTrigger {
    pub fn label(self) -> &'static str {
        match self {
            Self::InitializeRequested => "initialize_requested",
            Self::InitializationRetryRequested => "initialization_retry_requested",
            Self::InitializationSucceeded => "initialization_succeeded",
            Self::InitializationFailed => "initialization_failed",
            Self::Degraded => "degraded",
            Self::FailureEscalated => "failure_escalated",
            Self::DrainRequested => "drain_requested",
            Self::CleanupRequested => "cleanup_requested",
            Self::CleanupSucceeded => "cleanup_succeeded",
            Self::CleanupIncomplete => "cleanup_incomplete",
            Self::CleanupFailed => "cleanup_failed",
            Self::ShutdownFailed => "shutdown_failed",
            Self::RecoverySucceeded => "recovery_succeeded",
            Self::RecoveryFailed => "recovery_failed",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuOperationalTransition {
    pub event_id: u64,
    pub from: GpuOperationalState,
    pub to: GpuOperationalState,
    pub trigger: GpuOperationalTrigger,
    pub detail: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuOperationalFault {
    pub code: String,
    pub message: String,
    pub state: GpuOperationalState,
    pub lifecycle_generation: u64,
    pub trigger: GpuOperationalTrigger,
}

#[derive(Debug, Error, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum GpuOperationalError {
    #[error("invalid GPU operational transition for {operation}: current={state:?}, reason={reason}")]
    InvalidTransition {
        operation: String,
        state: GpuOperationalState,
        reason: String,
    },
    #[error("GPU initialization conflict in state {state:?}: {detail}")]
    InitializationConflict {
        state: GpuOperationalState,
        detail: String,
    },
    #[error("GPU cleanup/shutdown conflict in state {state:?}: {detail}")]
    LifecycleConflict {
        state: GpuOperationalState,
        detail: String,
    },
    #[error("GPU runtime is not ready for {operation}: state={state:?}, reason={reason}")]
    NotReady {
        operation: String,
        state: GpuOperationalState,
        reason: String,
    },
    #[error("GPU capability unavailable for {capability}: state={state:?}, reason={reason}")]
    CapabilityUnavailable {
        capability: String,
        state: R12CapabilityState,
        reason: String,
    },
    #[error("GPU cleanup incomplete in state {state:?}: {summary}")]
    CleanupIncomplete {
        state: GpuOperationalState,
        summary: String,
    },
    #[error("GPU cleanup/shutdown failed in state {state:?} at stage {stage}: {detail}")]
    CleanupFailed {
        state: GpuOperationalState,
        stage: String,
        detail: String,
    },
    #[error("GPU recovery unavailable in state {state:?}: {reason}")]
    RecoveryUnavailable {
        state: GpuOperationalState,
        reason: String,
    },
    #[error("GPU operation {operation} failed and runtime degraded to {state:?}: original={original}; escalation={escalation}")]
    OperationEscalated {
        operation: String,
        state: GpuOperationalState,
        original: String,
        escalation: String,
    },
}

impl GpuOperationalError {
    pub fn code(&self) -> &'static str {
        match self {
            Self::InvalidTransition { .. } => "invalid_operational_transition",
            Self::InitializationConflict { .. } => "initialization_conflict",
            Self::LifecycleConflict { .. } => "lifecycle_conflict",
            Self::NotReady { .. } => "runtime_not_ready",
            Self::CapabilityUnavailable { .. } => "capability_unavailable",
            Self::CleanupIncomplete { .. } => "cleanup_incomplete",
            Self::CleanupFailed { .. } => "cleanup_failed",
            Self::RecoveryUnavailable { .. } => "recovery_unavailable",
            Self::OperationEscalated { .. } => "operation_escalated",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuRecoveryOutcome {
    pub schema_version: u32,
    pub attempt_id: u64,
    pub from_state: GpuOperationalState,
    pub to_state: GpuOperationalState,
    pub success: bool,
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuOperationalSnapshot {
    pub schema_version: u32,
    pub state: GpuOperationalState,
    pub lifecycle_generation: u64,
    pub transitions_total: u64,
    pub recent_transitions: Vec<GpuOperationalTransition>,
    pub history_capacity: u32,
    pub last_fault: Option<GpuOperationalFault>,
    pub last_cleanup_failure: Option<GpuOperationalFault>,
    pub last_operation_error: Option<String>,
    pub operation_errors_total: u64,
    pub initialization_attempts: u64,
    pub initialization_failures: u64,
    pub cleanup_attempts: u64,
    pub cleanup_successes: u64,
    pub cleanup_incomplete_total: u64,
    pub cleanup_failures: u64,
    pub recovery_attempts: u64,
    pub recovery_successes: u64,
    pub recovery_failures: u64,
    pub last_recovery_outcome: Option<GpuRecoveryOutcome>,
    pub shutdown_requests: u64,
    pub shutdown_successes: u64,
    pub idempotent_cleanup_requests: u64,
    pub notes: Vec<String>,
}

/// Bounded operational tracker. Histories are bounded and all transitions are
/// explicit; this tracker never claims or performs native cleanup itself.
#[derive(Debug, Clone)]
pub struct GpuOperationalTracker {
    state: GpuOperationalState,
    lifecycle_generation: u64,
    transitions: VecDeque<GpuOperationalTransition>,
    next_event_id: u64,
    transitions_total: u64,
    last_fault: Option<GpuOperationalFault>,
    last_cleanup_failure: Option<GpuOperationalFault>,
    last_operation_error: Option<String>,
    operation_errors_total: u64,
    initialization_attempts: u64,
    initialization_failures: u64,
    cleanup_attempts: u64,
    cleanup_successes: u64,
    cleanup_incomplete_total: u64,
    cleanup_failures: u64,
    recovery_attempts: u64,
    recovery_successes: u64,
    recovery_failures: u64,
    next_recovery_attempt_id: u64,
    last_recovery_outcome: Option<GpuRecoveryOutcome>,
    shutdown_requests: u64,
    shutdown_successes: u64,
    idempotent_cleanup_requests: u64,
}

impl Default for GpuOperationalTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl GpuOperationalTracker {
    pub fn new() -> Self {
        Self {
            state: GpuOperationalState::Uninitialized,
            lifecycle_generation: 0,
            transitions: VecDeque::new(),
            next_event_id: 1,
            transitions_total: 0,
            last_fault: None,
            last_cleanup_failure: None,
            last_operation_error: None,
            operation_errors_total: 0,
            initialization_attempts: 0,
            initialization_failures: 0,
            cleanup_attempts: 0,
            cleanup_successes: 0,
            cleanup_incomplete_total: 0,
            cleanup_failures: 0,
            recovery_attempts: 0,
            recovery_successes: 0,
            recovery_failures: 0,
            next_recovery_attempt_id: 1,
            last_recovery_outcome: None,
            shutdown_requests: 0,
            shutdown_successes: 0,
            idempotent_cleanup_requests: 0,
        }
    }

    pub fn state(&self) -> GpuOperationalState {
        self.state
    }

    pub fn lifecycle_generation(&self) -> u64 {
        self.lifecycle_generation
    }

    pub fn is_ready(&self) -> bool {
        self.state.admits_new_work()
    }

    pub fn last_fault(&self) -> Option<&GpuOperationalFault> {
        self.last_fault.as_ref()
    }

    pub fn last_operation_error(&self) -> Option<&str> {
        self.last_operation_error.as_deref()
    }

    pub fn last_recovery_outcome(&self) -> Option<&GpuRecoveryOutcome> {
        self.last_recovery_outcome.as_ref()
    }

    fn push_transition(
        &mut self,
        from: GpuOperationalState,
        to: GpuOperationalState,
        trigger: GpuOperationalTrigger,
        detail: Option<String>,
    ) {
        let event_id = self.next_event_id;
        self.next_event_id = self.next_event_id.saturating_add(1);
        self.transitions_total = self.transitions_total.saturating_add(1);
        if self.transitions.len() >= GPU_OPERATIONAL_HISTORY_CAPACITY {
            self.transitions.pop_front();
        }
        self.transitions.push_back(GpuOperationalTransition {
            event_id,
            from,
            to,
            trigger,
            detail,
        });
        self.state = to;
    }

    fn fault(
        &self,
        code: &str,
        message: String,
        trigger: GpuOperationalTrigger,
    ) -> GpuOperationalFault {
        GpuOperationalFault {
            code: code.to_string(),
            message,
            state: self.state,
            lifecycle_generation: self.lifecycle_generation,
            trigger,
        }
    }

    /// Explicit initialization request. Rejects conflicting initialization while
    /// an attachment/lifecycle is active and permits an explicit retry only
    /// from `Failed` when no live attachment remains.
    pub fn request_initialization(
        &mut self,
        has_live_attachment: bool,
    ) -> Result<bool, GpuOperationalError> {
        let from = self.state;
        let trigger = match from {
            GpuOperationalState::Uninitialized | GpuOperationalState::Shutdown => {
                GpuOperationalTrigger::InitializeRequested
            }
            GpuOperationalState::Failed if !has_live_attachment => {
                GpuOperationalTrigger::InitializationRetryRequested
            }
            GpuOperationalState::Failed => {
                return Err(GpuOperationalError::LifecycleConflict {
                    state: from,
                    detail: "failed state still has a live attachment; cleanup/recovery required before initialization"
                        .to_string(),
                })
            }
            GpuOperationalState::Initializing
            | GpuOperationalState::Ready
            | GpuOperationalState::Degraded
            | GpuOperationalState::Draining
            | GpuOperationalState::CleaningUp => {
                return Err(GpuOperationalError::InitializationConflict {
                    state: from,
                    detail: "initialization is only valid from uninitialized, shutdown, or failed-without-attachment"
                        .to_string(),
                })
            }
        };
        self.lifecycle_generation = self.lifecycle_generation.saturating_add(1);
        self.initialization_attempts = self.initialization_attempts.saturating_add(1);
        self.push_transition(
            from,
            GpuOperationalState::Initializing,
            trigger,
            Some(format!(
                "lifecycle generation {}; has_live_attachment={has_live_attachment}",
                self.lifecycle_generation
            )),
        );
        Ok(from == GpuOperationalState::Failed)
    }

    pub fn initialization_succeeded(&mut self, detail: String) -> Result<(), GpuOperationalError> {
        if self.state != GpuOperationalState::Initializing {
            return Err(GpuOperationalError::InvalidTransition {
                operation: "initialization_succeeded".to_string(),
                state: self.state,
                reason: "only initializing can succeed initialization".to_string(),
            });
        }
        self.push_transition(
            GpuOperationalState::Initializing,
            GpuOperationalState::Ready,
            GpuOperationalTrigger::InitializationSucceeded,
            Some(detail),
        );
        Ok(())
    }

    pub fn initialization_failed(&mut self, message: String) -> Result<(), GpuOperationalError> {
        if self.state != GpuOperationalState::Initializing {
            return Err(GpuOperationalError::InvalidTransition {
                operation: "initialization_failed".to_string(),
                state: self.state,
                reason: "only initializing can fail initialization".to_string(),
            });
        }
        let trigger = GpuOperationalTrigger::InitializationFailed;
        self.push_transition(
            GpuOperationalState::Initializing,
            GpuOperationalState::Failed,
            trigger,
            Some(message.clone()),
        );
        self.initialization_failures = self.initialization_failures.saturating_add(1);
        self.last_fault = Some(self.fault("initialization_failed", message, trigger));
        Ok(())
    }

    /// Enter Degraded from Ready (or refresh a Degraded fault).
    pub fn mark_degraded(&mut self, code: &str, message: String) -> Result<(), GpuOperationalError> {
        match self.state {
            GpuOperationalState::Ready => {
                self.push_transition(
                    GpuOperationalState::Ready,
                    GpuOperationalState::Degraded,
                    GpuOperationalTrigger::Degraded,
                    Some(message.clone()),
                );
                self.last_fault = Some(self.fault(code, message, GpuOperationalTrigger::Degraded));
                Ok(())
            }
            GpuOperationalState::Degraded => {
                self.last_fault = Some(self.fault(code, message, GpuOperationalTrigger::Degraded));
                Ok(())
            }
            other => Err(GpuOperationalError::InvalidTransition {
                operation: "mark_degraded".to_string(),
                state: other,
                reason: "only ready or degraded may record degradation".to_string(),
            }),
        }
    }

    /// Escalate from Ready or Degraded to Failed for a runtime-wide unsafe
    /// condition. Operation-local failures must not call this unless isolation
    /// or consistency verification failed.
    pub fn mark_failed(&mut self, code: &str, message: String) -> Result<(), GpuOperationalError> {
        match self.state {
            GpuOperationalState::Ready | GpuOperationalState::Degraded => {
                let from = self.state;
                self.push_transition(
                    from,
                    GpuOperationalState::Failed,
                    GpuOperationalTrigger::FailureEscalated,
                    Some(message.clone()),
                );
                self.last_fault = Some(self.fault(code, message, GpuOperationalTrigger::FailureEscalated));
                Ok(())
            }
            other => Err(GpuOperationalError::InvalidTransition {
                operation: "mark_failed".to_string(),
                state: other,
                reason: "only ready or degraded may escalate to failed".to_string(),
            }),
        }
    }

    /// Stop admissions and begin cleanup/shutdown. Repeated cleanup in
    /// `Shutdown`/`Uninitialized` is deterministic and reports `Ok(false)`.
    pub fn begin_cleanup(&mut self) -> Result<bool, GpuOperationalError> {
        match self.state {
            GpuOperationalState::Shutdown | GpuOperationalState::Uninitialized => {
                self.idempotent_cleanup_requests =
                    self.idempotent_cleanup_requests.saturating_add(1);
                Ok(false)
            }
            GpuOperationalState::Ready
            | GpuOperationalState::Degraded
            | GpuOperationalState::Failed => {
                let from = self.state;
                self.push_transition(
                    from,
                    GpuOperationalState::Draining,
                    GpuOperationalTrigger::DrainRequested,
                    Some("new admissions blocked for cleanup/shutdown".to_string()),
                );
                self.push_transition(
                    GpuOperationalState::Draining,
                    GpuOperationalState::CleaningUp,
                    GpuOperationalTrigger::CleanupRequested,
                    Some("RAMforge cleanup orchestration started".to_string()),
                );
                self.cleanup_attempts = self.cleanup_attempts.saturating_add(1);
                self.shutdown_requests = self.shutdown_requests.saturating_add(1);
                Ok(true)
            }
            GpuOperationalState::Draining => {
                self.push_transition(
                    GpuOperationalState::Draining,
                    GpuOperationalState::CleaningUp,
                    GpuOperationalTrigger::CleanupRequested,
                    Some("RAMforge cleanup orchestration started".to_string()),
                );
                self.cleanup_attempts = self.cleanup_attempts.saturating_add(1);
                self.shutdown_requests = self.shutdown_requests.saturating_add(1);
                Ok(true)
            }
            GpuOperationalState::Initializing | GpuOperationalState::CleaningUp => {
                Err(GpuOperationalError::LifecycleConflict {
                    state: self.state,
                    detail: "cannot start cleanup while initializing or already cleaning up"
                        .to_string(),
                })
            }
        }
    }

    pub fn cleanup_incomplete(&mut self, summary: String) -> Result<(), GpuOperationalError> {
        if self.state != GpuOperationalState::CleaningUp {
            return Err(GpuOperationalError::InvalidTransition {
                operation: "cleanup_incomplete".to_string(),
                state: self.state,
                reason: "cleanup incomplete is only valid from cleaning_up".to_string(),
            });
        }
        let trigger = GpuOperationalTrigger::CleanupIncomplete;
        self.push_transition(
            GpuOperationalState::CleaningUp,
            GpuOperationalState::Degraded,
            trigger,
            Some(summary.clone()),
        );
        self.cleanup_incomplete_total = self.cleanup_incomplete_total.saturating_add(1);
        let fault = self.fault("cleanup_incomplete", summary, trigger);
        self.last_fault = Some(fault.clone());
        self.last_cleanup_failure = Some(fault);
        Ok(())
    }

    pub fn cleanup_failed(
        &mut self,
        code: &str,
        stage: &str,
        detail: String,
    ) -> Result<(), GpuOperationalError> {
        if self.state != GpuOperationalState::CleaningUp {
            return Err(GpuOperationalError::InvalidTransition {
                operation: "cleanup_failed".to_string(),
                state: self.state,
                reason: "cleanup failure is only valid from cleaning_up".to_string(),
            });
        }
        let trigger = if code == "shutdown_failed" {
            GpuOperationalTrigger::ShutdownFailed
        } else {
            GpuOperationalTrigger::CleanupFailed
        };
        let message = format!("stage {stage}: {detail}");
        self.push_transition(
            GpuOperationalState::CleaningUp,
            GpuOperationalState::Failed,
            trigger,
            Some(message.clone()),
        );
        self.cleanup_failures = self.cleanup_failures.saturating_add(1);
        let fault = self.fault(code, message, trigger);
        self.last_fault = Some(fault.clone());
        self.last_cleanup_failure = Some(fault);
        Ok(())
    }

    pub fn cleanup_completed(&mut self, detail: String) -> Result<(), GpuOperationalError> {
        if self.state != GpuOperationalState::CleaningUp {
            return Err(GpuOperationalError::InvalidTransition {
                operation: "cleanup_completed".to_string(),
                state: self.state,
                reason: "cleanup completion is only valid from cleaning_up".to_string(),
            });
        }
        self.push_transition(
            GpuOperationalState::CleaningUp,
            GpuOperationalState::Shutdown,
            GpuOperationalTrigger::CleanupSucceeded,
            Some(detail),
        );
        self.cleanup_successes = self.cleanup_successes.saturating_add(1);
        self.shutdown_successes = self.shutdown_successes.saturating_add(1);
        Ok(())
    }

    /// Explicit explicit recovery/orchestration call after context drop could no
    /// longer verify native observations. Successful shutdown is recorded, while
    /// the fault history remains available.
    pub fn force_shutdown_after_context_drop(
        &mut self,
        succeeded: bool,
        detail: String,
    ) -> Result<(), GpuOperationalError> {
        match (self.state, succeeded) {
            (GpuOperationalState::Shutdown, _) => Ok(()),
            (GpuOperationalState::Degraded | GpuOperationalState::Failed, true) => {
                let from = self.state;
                self.push_transition(
                    from,
                    GpuOperationalState::Shutdown,
                    GpuOperationalTrigger::CleanupSucceeded,
                    Some(detail),
                );
                self.shutdown_successes = self.shutdown_successes.saturating_add(1);
                Ok(())
            }
            (GpuOperationalState::Degraded | GpuOperationalState::Failed, false) => {
                let from = self.state;
                let message = format!("forced unload after context drop failed: {detail}");
                self.push_transition(
                    from,
                    GpuOperationalState::Failed,
                    GpuOperationalTrigger::ShutdownFailed,
                    Some(message.clone()),
                );
                self.last_fault = Some(self.fault(
                    "shutdown_failed",
                    message,
                    GpuOperationalTrigger::ShutdownFailed,
                ));
                Ok(())
            }
            (other, _) => Err(GpuOperationalError::InvalidTransition {
                operation: "force_shutdown_after_context_drop".to_string(),
                state: other,
                reason: "forced shutdown is only valid from degraded, failed or shutdown"
                    .to_string(),
            }),
        }
    }

    /// Record an operation-local error without changing readiness. Sequence-local
    /// failures that were isolated successfully use this; escalated failures use
    /// `mark_degraded`/`mark_failed`.
    pub fn record_operation_error(&mut self, operation: &str, message: &str) {
        self.last_operation_error = Some(format!("{operation}: {message}"));
        self.operation_errors_total = self.operation_errors_total.saturating_add(1);
    }

    pub fn record_operation_rejection(&mut self, operation: &str, message: &str) {
        self.last_operation_error = Some(format!("{operation}: {message}"));
    }

    /// Begin an explicit recovery attempt from Degraded or Failed.
    pub fn begin_recovery_attempt(&mut self) -> Result<u64, GpuOperationalError> {
        if !matches!(
            self.state,
            GpuOperationalState::Degraded | GpuOperationalState::Failed
        ) {
            return Err(GpuOperationalError::RecoveryUnavailable {
                state: self.state,
                reason: "recovery is only meaningful from degraded or failed".to_string(),
            });
        }
        let attempt_id = self.next_recovery_attempt_id;
        self.next_recovery_attempt_id = self.next_recovery_attempt_id.saturating_add(1);
        self.recovery_attempts = self.recovery_attempts.saturating_add(1);
        Ok(attempt_id)
    }

    pub fn finish_recovery_attempt(
        &mut self,
        attempt_id: u64,
        from_state: GpuOperationalState,
        success: bool,
        detail: String,
    ) {
        if success {
            self.recovery_successes = self.recovery_successes.saturating_add(1);
        } else {
            self.recovery_failures = self.recovery_failures.saturating_add(1);
        }
        self.last_recovery_outcome = Some(GpuRecoveryOutcome {
            schema_version: GPU_OPERATIONAL_SCHEMA_VERSION,
            attempt_id,
            from_state,
            to_state: self.state,
            success,
            detail,
        });
    }

    pub fn snapshot(&self) -> GpuOperationalSnapshot {
        GpuOperationalSnapshot {
            schema_version: GPU_OPERATIONAL_SCHEMA_VERSION,
            state: self.state,
            lifecycle_generation: self.lifecycle_generation,
            transitions_total: self.transitions_total,
            recent_transitions: self.transitions.iter().cloned().collect(),
            history_capacity: GPU_OPERATIONAL_HISTORY_CAPACITY as u32,
            last_fault: self.last_fault.clone(),
            last_cleanup_failure: self.last_cleanup_failure.clone(),
            last_operation_error: self.last_operation_error.clone(),
            operation_errors_total: self.operation_errors_total,
            initialization_attempts: self.initialization_attempts,
            initialization_failures: self.initialization_failures,
            cleanup_attempts: self.cleanup_attempts,
            cleanup_successes: self.cleanup_successes,
            cleanup_incomplete_total: self.cleanup_incomplete_total,
            cleanup_failures: self.cleanup_failures,
            recovery_attempts: self.recovery_attempts,
            recovery_successes: self.recovery_successes,
            recovery_failures: self.recovery_failures,
            last_recovery_outcome: self.last_recovery_outcome.clone(),
            shutdown_requests: self.shutdown_requests,
            shutdown_successes: self.shutdown_successes,
            idempotent_cleanup_requests: self.idempotent_cleanup_requests,
            notes: vec![
                "Operational state is RAMforge orchestration policy over forgeCORE's native runtime; it is not a second native state machine."
                    .to_string(),
                "forgeCORE owns device initialization, native allocations/registries/leases, synchronization, deferred release and native cleanup guarantees; R15 exposes no native device reset or context recovery API."
                    .to_string(),
                "Transition history and recovery outcomes are bounded and diagnostic only; no automatic retry loop or CPU fallback is performed."
                    .to_string(),
            ],
        }
    }
}

/// Device/runtime readiness distinction derived only from public forgeCORE
/// observations. Discovery and feature capability are reported separately.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuDeviceReadiness {
    pub device_discovered: bool,
    pub device_initialized: bool,
    pub device_available: bool,
    pub device_healthy: bool,
    pub device_state: String,
    pub runtime_initialized: bool,
    pub execution_usable: bool,
    pub reasons: Vec<String>,
}

impl GpuDeviceReadiness {
    pub fn from_snapshot(device: Option<&GpuDeviceSnapshot>, runtime_initialized: bool) -> Self {
        let mut reasons = Vec::new();
        let Some(device) = device else {
            reasons.push("no selected CUDA device was discovered".to_string());
            return Self {
                device_discovered: false,
                device_initialized: false,
                device_available: false,
                device_healthy: false,
                device_state: "not_discovered".to_string(),
                runtime_initialized: false,
                execution_usable: false,
                reasons,
            };
        };
        if !runtime_initialized {
            reasons.push("RAMforge runtime initialization has not been performed; discovery alone does not establish execution usability".to_string());
        }
        if !device.initialized {
            reasons.push("forgeCORE reports the device is not initialized".to_string());
        }
        if !device.available {
            reasons.push("forgeCORE reports the device is unavailable".to_string());
        }
        if !device.healthy {
            reasons.push("forgeCORE reports the device is unhealthy".to_string());
        }
        if !matches!(device.state.as_str(), "initialized" | "available") {
            reasons.push(format!("forgeCORE device state is '{}'", device.state));
        }
        if !device.capabilities.device_memory {
            reasons.push("forgeCORE device lacks the DeviceMemory capability".to_string());
        }
        if !device.capabilities.streams {
            reasons.push("forgeCORE device lacks the Streams capability".to_string());
        }
        let execution_usable = runtime_initialized
            && device.initialized
            && device.available
            && device.healthy
            && matches!(device.state.as_str(), "initialized" | "available")
            && device.capabilities.device_memory
            && device.capabilities.streams;
        if execution_usable {
            reasons.clear();
        }
        Self {
            device_discovered: true,
            device_initialized: device.initialized,
            device_available: device.available,
            device_healthy: device.healthy,
            device_state: device.state.clone(),
            runtime_initialized,
            execution_usable,
            reasons,
        }
    }
}

/// RAMforge capability/readiness assessment of one initialized GPU runtime.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuCapabilityAssessment {
    pub schema_version: u32,
    pub requested_device_selector: Option<String>,
    pub device_identity_valid: bool,
    pub device: GpuDeviceSnapshot,
    pub readiness: GpuDeviceReadiness,
    pub runtime_contract_version: u32,
    pub native_paged_kv_capability: R12CapabilityState,
    pub native_paged_kv_reason: Option<String>,
    pub native_paged_kv_probe_performed: bool,
    pub native_paged_kv_context_open_verified: bool,
    pub probe_result: Option<R12PagedKvProbeResult>,
    pub loaded_cuda_library_paths: Vec<String>,
    pub loaded_cuda_library_sha256: Option<String>,
    pub notes: Vec<String>,
}

impl Default for GpuDeviceReadiness {
    fn default() -> Self {
        Self::from_snapshot(None, false)
    }
}

impl GpuCapabilityAssessment {
    /// Assess a runtime whose device was explicitly initialized and whose
    /// R12.4 paged-KV probe succeeded/failed via public APIs.
    pub fn from_probe(
        requested_device_selector: Option<&str>,
        device: &GpuDeviceSnapshot,
        runtime_contract_version: u32,
        probe: &R12PagedKvProbeResult,
        context_open_verified: bool,
    ) -> Self {
        let readiness = GpuDeviceReadiness::from_snapshot(Some(device), true);
        let device_identity_valid = match requested_device_selector {
            Some(selector) if !selector.trim().is_empty() => device.matches_selector(selector),
            _ => true,
        };
        let (native_paged_kv_capability, native_paged_kv_reason) = if !device_identity_valid {
            (
                R12CapabilityState::Unavailable,
                Some(format!(
                    "requested device selector '{}' does not match initialized device cuda:{} '{}'",
                    requested_device_selector.unwrap_or_default(),
                    device.ordinal,
                    device.name
                )),
            )
        } else if !readiness.execution_usable {
            (
                R12CapabilityState::Unavailable,
                Some(format!(
                    "initialized runtime is not execution-usable: {}",
                    readiness.reasons.join("; ")
                )),
            )
        } else if probe.state != R12CapabilityState::Supported {
            (
                probe.state,
                Some(
                    probe
                        .error
                        .clone()
                        .unwrap_or_else(|| "R12.4 paged-KV native procedure probe did not report supported".to_string()),
                ),
            )
        } else if !context_open_verified {
            (
                R12CapabilityState::RequiresProbe,
                Some("native R12.4 paged-KV probe succeeded but the model-level paged-KV context has not been verified open".to_string()),
            )
        } else {
            (
                R12CapabilityState::Supported,
                Some("forgeCORE R12.4 paged-KV native procedure probe and model-level context open both verified".to_string()),
            )
        };
        Self {
            schema_version: GPU_OPERATIONAL_SCHEMA_VERSION,
            requested_device_selector: requested_device_selector.map(str::to_string),
            device_identity_valid,
            device: device.clone(),
            readiness,
            runtime_contract_version,
            native_paged_kv_capability,
            native_paged_kv_reason,
            native_paged_kv_probe_performed: true,
            native_paged_kv_context_open_verified: context_open_verified,
            probe_result: Some(probe.clone()),
            loaded_cuda_library_paths: probe.loaded_cuda_library_paths.clone(),
            loaded_cuda_library_sha256: probe.loaded_cuda_library_sha256.clone(),
            notes: vec![
                "Device discovery/initialization and capability facts are owned by forgeCORE and observed through its safe public API."
                    .to_string(),
                "runtime_initialized is distinct from execution_usable and from native_paged_kv_capability; generic CUDA presence is not treated as R12.4 support."
                    .to_string(),
                "RAMforge assessed only its opted-in R12.0/R12.4 runtime; native model/context/compute allocations remain outside RAMforge ledgers."
                    .to_string(),
            ],
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuCleanupStage {
    OperationalGate,
    ManagerCleanup,
    NativeVerification,
    RuntimeShutdown,
}

impl GpuCleanupStage {
    pub fn label(self) -> &'static str {
        match self {
            Self::OperationalGate => "operational_gate",
            Self::ManagerCleanup => "manager_cleanup",
            Self::NativeVerification => "native_verification",
            Self::RuntimeShutdown => "runtime_shutdown",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuCleanupFailure {
    pub error: GpuOperationalError,
    pub report: Option<CudaPagedKvCleanupReport>,
    pub stage: GpuCleanupStage,
}

impl std::fmt::Display for GpuCleanupFailure {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "GPU cleanup failed at stage {}: {}",
            self.stage.label(),
            self.error
        )
    }
}

impl std::error::Error for GpuCleanupFailure {}

/// Deterministic cleanup/shutdown orchestration around existing forgeCORE safe
/// APIs. RAMforge stops admissions first (`Draining`/`CleaningUp`), asks the
/// manager to unbind/release sequences/blocks, drain pending releases and verify
/// managed/native consistency and its own budget, verifies public R12 runtime
/// counters are zero, then calls `GpuRuntime::shutdown`. On incomplete or
/// unverified cleanup the runtime remains attached and non-ready (`Degraded` or
/// `Failed`) so a later explicit cleanup/recovery attempt can retry. No native
/// resource is fabricated or force-freed by RAMforge.
pub fn orchestrate_paged_kv_cleanup(
    operational: &mut GpuOperationalTracker,
    attachment: &mut Option<CudaPagedKvAttachment>,
    session: Option<&mut ForgeCoreSession>,
) -> Result<Option<CudaPagedKvCleanupReport>, GpuCleanupFailure> {
    let state_before = operational.state();
    if attachment.is_none() {
        match state_before {
            GpuOperationalState::Uninitialized | GpuOperationalState::Shutdown => {
                let _ = operational.begin_cleanup();
                return Ok(None);
            }
            GpuOperationalState::Degraded | GpuOperationalState::Failed => {
                operational
                    .begin_cleanup()
                    .map_err(|error| GpuCleanupFailure {
                        error,
                        report: None,
                        stage: GpuCleanupStage::OperationalGate,
                    })?;
                operational
                    .cleanup_completed(
                        "no live GPU attachment; failed/degraded state cleared after explicit cleanup"
                            .to_string(),
                    )
                    .map_err(|error| GpuCleanupFailure {
                        error,
                        report: None,
                        stage: GpuCleanupStage::OperationalGate,
                    })?;
                return Ok(None);
            }
            _ => {
                return Err(GpuCleanupFailure {
                    error: GpuOperationalError::LifecycleConflict {
                        state: state_before,
                        detail: "cleanup requested without a live attachment outside failed/degraded/shutdown/uninitialized state"
                            .to_string(),
                    },
                    report: None,
                    stage: GpuCleanupStage::OperationalGate,
                })
            }
        }
    }
    operational
        .begin_cleanup()
        .map_err(|error| GpuCleanupFailure {
            error,
            report: None,
            stage: GpuCleanupStage::OperationalGate,
        })?;
    let attachment_ref = attachment.as_mut().expect("attachment checked above");
    let had_session = session.is_some();
    let report = if let Some(session) = session {
        match attachment_ref.manager.cleanup(session) {
            Ok(report) if report.complete => Some(report),
            Ok(report) => {
                let summary = format!(
                    "RAMforge paged-KV cleanup incomplete: blocks_remaining={}, sequences_remaining={}, budget_used={}, native_state_present={}, errors={:?}",
                    report.blocks_remaining,
                    report.sequences_remaining,
                    report.budget_after.used_bytes,
                    report.native_state_after.is_some(),
                    report.errors
                );
                let _ = operational.cleanup_incomplete(summary.clone());
                let error = GpuOperationalError::CleanupIncomplete {
                    state: operational.state(),
                    summary,
                };
                return Err(GpuCleanupFailure {
                    error,
                    report: Some(report),
                    stage: GpuCleanupStage::ManagerCleanup,
                });
            }
            Err(error) => {
                let detail = format!("RAMforge paged-KV manager cleanup failed: {error}");
                let _ = operational.cleanup_failed("cleanup_failed", "manager_cleanup", detail.clone());
                let error = GpuOperationalError::CleanupFailed {
                    state: operational.state(),
                    stage: "manager_cleanup".to_string(),
                    detail,
                };
                return Err(GpuCleanupFailure {
                    error,
                    report: None,
                    stage: GpuCleanupStage::ManagerCleanup,
                });
            }
        }
    } else {
        // The context was already dropped before unload; RAMforge owner records
        // can be finalized, but native paged-KV observations are unavailable.
        attachment_ref.manager.finalize_after_context_drop();
        None
    };

    // Verify only public native facts that are still available before claiming
    // successful shutdown. Context-dropped paths explicitly note unavailable
    // native paged observations rather than fabricating them.
    match attachment_ref.runtime.stats() {
        Err(error) => {
            let detail = format!(
                "observed R12 runtime stats before shutdown failed: {error}"
            );
            let _ = operational.cleanup_failed("cleanup_verification_failed", "native_verification", detail.clone());
            let error = GpuOperationalError::CleanupFailed {
                state: operational.state(),
                stage: "native_verification".to_string(),
                detail,
            };
            return Err(GpuCleanupFailure {
                error,
                report,
                stage: GpuCleanupStage::NativeVerification,
            });
        }
        Ok(stats)
            if stats.current_owned_bytes != 0
                || stats.current_registered_bytes != 0
                || stats.current_device_bytes != 0
                || stats.inflight_operations != 0
                || stats.active_leases != 0
                || stats.active_bindings != 0 =>
        {
            let detail = format!(
                "R12 runtime still reports non-zero state before shutdown: owned={}, registered={}, device={}, active_leases={}, active_bindings={}, inflight_operations={}; retry cleanup after native owners/leases/transfers release (forgeCORE exposes no native force-free/reset API)",
                stats.current_owned_bytes,
                stats.current_registered_bytes,
                stats.current_device_bytes,
                stats.active_leases,
                stats.active_bindings,
                stats.inflight_operations
            );
            let _ = operational.cleanup_incomplete(detail.clone());
            let error = GpuOperationalError::CleanupIncomplete {
                state: operational.state(),
                summary: detail,
            };
            return Err(GpuCleanupFailure {
                error,
                report,
                stage: GpuCleanupStage::NativeVerification,
            });
        }
        Ok(_) => {}
    }

    if let Err(error) = attachment_ref.runtime.shutdown() {
        let detail = format!("R12 runtime shutdown failed after manager cleanup: {error}");
        let _ = operational.cleanup_failed("shutdown_failed", "runtime_shutdown", detail.clone());
        let error = GpuOperationalError::CleanupFailed {
            state: operational.state(),
            stage: "runtime_shutdown".to_string(),
            detail,
        };
        return Err(GpuCleanupFailure {
            error,
            report,
            stage: GpuCleanupStage::RuntimeShutdown,
        });
    }

    *attachment = None;
    let detail = if had_session {
        "RAMforge sequences/blocks/pending releases/budget and native observations verified clean; R12 runtime shutdown succeeded"
            .to_string()
    } else {
        "context already dropped; RAMforge owner records finalized and R12 runtime stats/shutdown verified without native paged-KV observations"
            .to_string()
    };
    if let Err(error) = operational.cleanup_completed(detail) {
        return Err(GpuCleanupFailure {
            error,
            report,
            stage: GpuCleanupStage::RuntimeShutdown,
        });
    }
    Ok(report)
}

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum GpuReadinessInspectionError {
    #[error("model read failed: {0}")]
    Model(String),
    #[error("configuration error: {0}")]
    Configuration(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CudaPagedKvCapacityInformation {
    DeviceTotalAndFreeKnown,
    DeviceTotalKnownFreeUnknown,
    DeviceUnavailable,
}

impl CudaPagedKvCapacityInformation {
    pub fn label(self) -> &'static str {
        match self {
            Self::DeviceTotalAndFreeKnown => "device_total_and_free_known",
            Self::DeviceTotalKnownFreeUnknown => "device_total_known_free_unknown",
            Self::DeviceUnavailable => "device_unavailable",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CudaPagedKvCapacityCode {
    SufficientArtifactLowerBound,
    InsufficientDeviceTotalForArtifactLowerBound,
    InsufficientCurrentDeviceFreeForArtifactLowerBound,
    DeviceUnavailable,
    VramBudgetExceedsDeviceTotal,
    VramLedgerCapacityZero,
    VramLedgerInsufficientForContextGeometry,
}

impl CudaPagedKvCapacityCode {
    pub fn label(self) -> &'static str {
        match self {
            Self::SufficientArtifactLowerBound => "sufficient_artifact_lower_bound",
            Self::InsufficientDeviceTotalForArtifactLowerBound => {
                "insufficient_device_total_for_artifact_lower_bound"
            }
            Self::InsufficientCurrentDeviceFreeForArtifactLowerBound => {
                "insufficient_current_device_free_for_artifact_lower_bound"
            }
            Self::DeviceUnavailable => "device_unavailable",
            Self::VramBudgetExceedsDeviceTotal => "vram_budget_exceeds_device_total",
            Self::VramLedgerCapacityZero => "vram_ledger_capacity_zero",
            Self::VramLedgerInsufficientForContextGeometry => {
                "vram_ledger_insufficient_for_context_geometry"
            }
        }
    }
}

/// Bounded read-only capacity assessment for a model artifact and the
/// configured paged-KV ledger. The model file size is only a conservative
/// weight-storage lower bound; compute buffers, alignment and other device
/// allocations are not included, and readiness never initializes a runtime.
/// Optional block bytes/context metadata add a conservative ledger-vs-geometry
/// comparison without changing the artifact lower-bound meaning.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaPagedKvCapacityAssessment {
    pub schema_version: u32,
    pub code: CudaPagedKvCapacityCode,
    pub capacity_information: CudaPagedKvCapacityInformation,
    pub kv_type_k: String,
    pub kv_type_v: String,
    pub block_tokens: u32,
    pub block_bytes: Option<u64>,
    pub context_max_tokens: Option<u64>,
    pub blocks_required_for_context_max: Option<u64>,
    pub effective_ledger_blocks: Option<u64>,
    pub geometry_fits_effective_ledger: Option<bool>,
    pub artifact_bytes: u64,
    pub device_total_bytes: Option<u64>,
    pub device_free_bytes: Option<u64>,
    pub configured_vram_budget_bytes: Option<u64>,
    pub vram_headroom_bytes: u64,
    pub effective_ledger_capacity_bytes: Option<u64>,
    pub artifact_fits_device_total_lower_bound: Option<bool>,
    pub artifact_fits_device_free_lower_bound: Option<bool>,
    pub detail: String,
}

pub fn assess_cuda_paged_kv_capacity(
    artifact_bytes: u64,
    config: &CudaPagedKvConfig,
    device: Option<&GpuDeviceSnapshot>,
) -> CudaPagedKvCapacityAssessment {
    assess_cuda_paged_kv_capacity_with_geometry(
        artifact_bytes,
        config,
        device,
        None,
        None,
    )
}

pub fn assess_cuda_paged_kv_capacity_with_geometry(
    artifact_bytes: u64,
    config: &CudaPagedKvConfig,
    device: Option<&GpuDeviceSnapshot>,
    block_bytes: Option<u64>,
    context_max_tokens: Option<u64>,
) -> CudaPagedKvCapacityAssessment {
    let device_total = device.and_then(|value| (value.total_bytes > 0).then_some(value.total_bytes));
    // Read-only device discovery does not initialize the device; some drivers
    // report no usable current-free figure until initialization. Treat zero as
    // unknown rather than fabricating a zero-capacity verdict.
    let device_free = device.and_then(|value| (value.free_bytes > 0).then_some(value.free_bytes));
    let capacity_information = if device_total.is_none() {
        CudaPagedKvCapacityInformation::DeviceUnavailable
    } else if device_free.is_none() {
        CudaPagedKvCapacityInformation::DeviceTotalKnownFreeUnknown
    } else {
        CudaPagedKvCapacityInformation::DeviceTotalAndFreeKnown
    };
    let fits_total = device_total.map(|total| artifact_bytes <= total);
    let fits_free = device_free.map(|free| artifact_bytes <= free);
    let effective_ledger = match config.vram_budget_bytes {
        Some(capacity) => Some(capacity.saturating_sub(config.vram_headroom_bytes)),
        None => device_free.map(|free| free.saturating_sub(config.vram_headroom_bytes)),
    };
    let block_bytes = block_bytes.filter(|bytes| *bytes > 0);
    let blocks_required_for_context_max = match (context_max_tokens, config.block_tokens) {
        (Some(tokens), block_tokens) if tokens > 0 && block_tokens > 0 => {
            let block_tokens = u64::from(block_tokens);
            tokens
                .checked_add(block_tokens - 1)
                .map(|rounded| rounded / block_tokens)
        }
        _ => None,
    };
    let effective_ledger_blocks = match (effective_ledger, block_bytes) {
        (Some(capacity), Some(bytes)) => Some(capacity / bytes),
        _ => None,
    };
    let geometry_fits_effective_ledger = match (
        effective_ledger_blocks,
        blocks_required_for_context_max,
    ) {
        (Some(available_blocks), Some(required_blocks)) => {
            Some(available_blocks >= required_blocks)
        }
        _ => None,
    };
    let budget_exceeds_total = matches!(
        (config.vram_budget_bytes, device_total),
        (Some(capacity), Some(total)) if capacity > total
    );
    let (code, detail) = if budget_exceeds_total {
        (
            CudaPagedKvCapacityCode::VramBudgetExceedsDeviceTotal,
            format!(
                "configured paged-KV VRAM budget {} exceeds selected device total {}",
                config.vram_budget_bytes.unwrap_or(0),
                device_total.unwrap_or(0)
            ),
        )
    } else if device_total.is_none() {
        (
            CudaPagedKvCapacityCode::DeviceUnavailable,
            "no selected CUDA device with a reported total capacity is available for a read-only capacity comparison"
                .to_string(),
        )
    } else if fits_total == Some(false) {
        (
            CudaPagedKvCapacityCode::InsufficientDeviceTotalForArtifactLowerBound,
            format!(
                "model artifact lower bound {} exceeds selected device total {}; all-GPU paged-KV execution cannot fit without a larger device or smaller artifact",
                artifact_bytes,
                device_total.unwrap_or(0)
            ),
        )
    } else if fits_free == Some(false) {
        (
            CudaPagedKvCapacityCode::InsufficientCurrentDeviceFreeForArtifactLowerBound,
            format!(
                "model artifact lower bound {} exceeds currently free device memory {} (total {}); free memory or use a smaller artifact before attempting a full-GPU load",
                artifact_bytes,
                device_free.unwrap_or(0),
                device_total.unwrap_or(0)
            ),
        )
    } else if effective_ledger == Some(0) {
        (
            CudaPagedKvCapacityCode::VramLedgerCapacityZero,
            format!(
                "effective paged-KV ledger capacity is zero after {} bytes of configured headroom",
                config.vram_headroom_bytes
            ),
        )
    } else if geometry_fits_effective_ledger == Some(false) {
        (
            CudaPagedKvCapacityCode::VramLedgerInsufficientForContextGeometry,
            format!(
                "effective paged-KV ledger capacity {} bytes holds at most {} block(s) of {} bytes each, but context_max {} with block_tokens {} needs {} block(s) for one full-context sequence (dtype {}/{}); a larger ledger or smaller block geometry is required for full-context paged-KV residency (artifact lower bound {} also checked against device total {})",
                effective_ledger.unwrap_or(0),
                effective_ledger_blocks.unwrap_or(0),
                block_bytes.unwrap_or(0),
                context_max_tokens.unwrap_or(0),
                config.block_tokens,
                blocks_required_for_context_max.unwrap_or(0),
                config.kv_type_k.label(),
                config.kv_type_v.label(),
                artifact_bytes,
                device_total.unwrap_or(0)
            ),
        )
    } else {
        (
            CudaPagedKvCapacityCode::SufficientArtifactLowerBound,
            format!(
                "model artifact lower bound {} fits selected device total {}; current free memory is {} and effective paged-KV ledger capacity is {:?} (weights/compute/native allocations remain outside the ledger); block_tokens={}, block_bytes={:?}, context_max={:?}, blocks_required={:?}, ledger_blocks={:?}, geometry_fits_ledger={:?}",
                artifact_bytes,
                device_total.unwrap_or(0),
                device_free
                    .map(|value| value.to_string())
                    .unwrap_or_else(|| "not reported by read-only discovery".to_string()),
                effective_ledger,
                config.block_tokens,
                block_bytes,
                context_max_tokens,
                blocks_required_for_context_max,
                effective_ledger_blocks,
                geometry_fits_effective_ledger
            ),
        )
    };
    CudaPagedKvCapacityAssessment {
        schema_version: 1,
        code,
        capacity_information,
        kv_type_k: config.kv_type_k.label().to_string(),
        kv_type_v: config.kv_type_v.label().to_string(),
        block_tokens: config.block_tokens,
        block_bytes,
        context_max_tokens,
        blocks_required_for_context_max,
        effective_ledger_blocks,
        geometry_fits_effective_ledger,
        artifact_bytes,
        device_total_bytes: device_total,
        device_free_bytes: device_free,
        configured_vram_budget_bytes: config.vram_budget_bytes,
        vram_headroom_bytes: config.vram_headroom_bytes,
        effective_ledger_capacity_bytes: effective_ledger,
        artifact_fits_device_total_lower_bound: fits_total,
        artifact_fits_device_free_lower_bound: fits_free,
        detail,
    }
}

/// Read-only readiness and model/config compatibility report for operators.
/// It discovers devices through forgeCORE without initializing a runtime,
/// allocating resources or probing native paged-KV procedures. Live admission
/// is explicitly marked not evaluated because no live operational/ledger state
/// exists in a read-only inspection.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaPagedKvReadinessReport {
    pub schema_version: u32,
    pub model_path: String,
    pub model_size_bytes: u64,
    pub tensor_count: usize,
    pub architecture: Option<crate::model_architecture::ModelArchitecture>,
    pub config: CudaPagedKvConfig,
    pub layout: Option<CudaPagedKvLayoutSnapshot>,
    pub model_configuration_capability: R12CapabilityState,
    pub model_configuration_reason: Option<String>,
    #[serde(default)]
    pub model_configuration_diagnostic: Option<CudaPagedKvCompatibilityDiagnostic>,
    #[serde(default)]
    pub capacity_assessment: Option<CudaPagedKvCapacityAssessment>,
    pub device_discovery: Option<R12GpuDiscoveryReport>,
    pub discovery_error: Option<String>,
    pub selected_cuda_device: Option<GpuDeviceSnapshot>,
    pub device_readiness_at_discovery: GpuDeviceReadiness,
    pub operational_state: GpuOperationalState,
    pub runtime_initialized: bool,
    pub execution_usable: bool,
    pub native_paged_kv_capability: R12CapabilityState,
    pub native_paged_kv_reason: Option<String>,
    pub admission_evaluated: bool,
    pub admission_preflight: Option<crate::gpu_admission::GpuAdmissionDecision>,
    pub admission_note: String,
    pub loaded_cuda_library_paths: Vec<String>,
    pub loaded_cuda_library_sha256: Option<String>,
    pub notes: Vec<String>,
}

pub fn inspect_cuda_paged_kv_readiness(
    model_path: &Path,
    config: &CudaPagedKvConfig,
    selector: Option<&str>,
) -> Result<CudaPagedKvReadinessReport, GpuReadinessInspectionError> {
    config
        .validate()
        .map_err(|error| GpuReadinessInspectionError::Configuration(error.to_string()))?;
    let model_set = ramforge_core::discover_model_set(model_path)
        .map_err(|error| GpuReadinessInspectionError::Model(error.to_string()))?;
    let gguf = model_set.merged_model();
    let architecture = inspect_architecture(&gguf);
    let metadata = ForgeCoreModelMetadata {
        n_params: 0,
        vocab_size: 0,
        size_bytes: gguf.file_size,
        context_length: 0,
        embedding_length: u32::try_from(architecture.embedding_length.unwrap_or(0))
            .unwrap_or(u32::MAX),
        layer_count: u32::try_from(architecture.layer_count.unwrap_or(0)).unwrap_or(u32::MAX),
        head_count: u32::try_from(architecture.head_count.unwrap_or(0)).unwrap_or(u32::MAX),
        kv_head_count: u32::try_from(architecture.head_count_kv.unwrap_or(0))
            .unwrap_or(u32::MAX),
        load_mode: forge_core::ModelLoadMode::Mmap,
        use_extra_bufts: false,
        effective_gpu_layers: 0,
        gpu_transformer_layers: 0,
        cpu_transformer_layers: 0,
        output_device_type: String::new(),
        description: String::new(),
    };
    let model_configuration_diagnostic =
        Some(diagnose_model_compatibility(&gguf, Some(&architecture), config));
    let (model_configuration_capability, model_configuration_reason, layout) = {
        let diagnostic = model_configuration_diagnostic
            .as_ref()
            .expect("diagnostic constructed above");
        if diagnostic.code != CudaPagedKvCompatibilityCode::Supported {
            (
                R12CapabilityState::Unsupported,
                Some(diagnostic.detail.clone()),
                None,
            )
        } else {
            match validate_model_preflight(&gguf, Some(&architecture), config)
                .and_then(|_| layout_for_model(&metadata, config))
            {
                Ok(layout) => match layout.validate() {
                    Ok(derived) => (
                        R12CapabilityState::Supported,
                        None,
                        Some(CudaPagedKvLayoutSnapshot::from_layout(&layout, &derived)),
                    ),
                    Err(error) => (
                        R12CapabilityState::Unsupported,
                        Some(error.to_string()),
                        None,
                    ),
                },
                Err(error) => (
                    R12CapabilityState::Unsupported,
                    Some(error.to_string()),
                    None,
                ),
            }
        }
    };
    let effective_selector = selector.or(config.device_selector.as_deref());
    let (device_discovery, discovery_error, selected_cuda_device, device_readiness, native_paged_kv_capability, native_paged_kv_reason, paths, sha256) =
        match discover_r12_gpu(effective_selector) {
            Ok(report) => {
                let readiness = GpuDeviceReadiness::from_snapshot(
                    report.selected_device.as_ref(),
                    false,
                );
                let native_capability = report.native_paged_kv_capability;
                let native_reason = Some(report.native_paged_kv_reason.clone());
                let paths = report.loaded_cuda_library_paths.clone();
                let sha256 = report.loaded_cuda_library_sha256.clone();
                let selected = report.selected_device.clone();
                (
                    Some(report),
                    None,
                    selected,
                    readiness,
                    native_capability,
                    native_reason,
                    paths,
                    sha256,
                )
            }
            Err(error) => {
                let reason = format!("read-only forgeCORE GPU discovery failed: {error}");
                (
                    None,
                    Some(reason.clone()),
                    None,
                    GpuDeviceReadiness::from_snapshot(None, false),
                    R12CapabilityState::Unavailable,
                    Some(reason),
                    Vec::new(),
                    None,
                )
            }
        };
    let layout_block_bytes = layout
        .as_ref()
        .map(|layout| layout.total_block_bytes)
        .filter(|bytes| *bytes > 0);
    let capacity_assessment = Some(assess_cuda_paged_kv_capacity_with_geometry(
        gguf.file_size,
        config,
        selected_cuda_device.as_ref(),
        layout_block_bytes,
        architecture.context_max,
    ));
    Ok(CudaPagedKvReadinessReport {
        schema_version: GPU_OPERATIONAL_SCHEMA_VERSION,
        model_path: model_path.to_string_lossy().into_owned(),
        model_size_bytes: gguf.file_size,
        tensor_count: gguf.tensors.len(),
        architecture: Some(architecture),
        config: config.clone(),
        layout,
        model_configuration_capability,
        model_configuration_reason,
        model_configuration_diagnostic,
        capacity_assessment,
        device_discovery,
        discovery_error,
        selected_cuda_device,
        device_readiness_at_discovery: device_readiness,
        operational_state: GpuOperationalState::Uninitialized,
        runtime_initialized: false,
        execution_usable: false,
        native_paged_kv_capability,
        native_paged_kv_reason,
        admission_evaluated: false,
        admission_preflight: None,
        admission_note: "live admission requires an initialized service runtime with live ledger/pool observations; read-only inspection does not initialize a GPU runtime or fabricate budget/pool facts"
            .to_string(),
        loaded_cuda_library_paths: paths,
        loaded_cuda_library_sha256: sha256,
        notes: vec![
            "Read-only inspection performs forgeCORE device discovery only; it does not initialize a device, open a runtime, allocate memory or probe native R12.4 paged-KV procedures."
                .to_string(),
            "model_configuration and device readiness/capability are reported separately; discovery or a compatible model layout does not claim native R12.4 support."
                .to_string(),
            "capacity_assessment uses the model artifact byte size only as a conservative weight-storage lower bound; it excludes compute buffers, alignment and native allocations and is not an execution guarantee."
                .to_string(),
            "No live operational state, budget ledger or block pool exists in this inspection process; live admission is intentionally not evaluated."
                .to_string(),
        ],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu_runtime::{
        GpuDeviceCapabilitiesSnapshot, GpuDeviceSnapshot, R12CapabilityState, R12PagedKvProbeResult,
    };

    fn device(state: &str, initialized: bool, available: bool, healthy: bool) -> GpuDeviceSnapshot {
        GpuDeviceSnapshot {
            index: 0,
            ordinal: 0,
            backend: "cuda".to_string(),
            kind: "gpu".to_string(),
            name: "Test GPU".to_string(),
            backend_name: "CUDA0".to_string(),
            uuid: "GPU-TEST".to_string(),
            total_bytes: 4 * 1024 * 1024 * 1024,
            free_bytes: 3 * 1024 * 1024 * 1024,
            compute_major: 8,
            compute_minor: 6,
            driver_version: 13050,
            initialized,
            available,
            healthy,
            last_error: String::new(),
            state: state.to_string(),
            description: "test device".to_string(),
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

    fn probe(state: R12CapabilityState) -> R12PagedKvProbeResult {
        R12PagedKvProbeResult {
            schema_version: 1,
            state,
            runtime_contract_version: 1,
            device: device("available", true, true, true),
            paged_kv_contract_version: (state == R12CapabilityState::Supported).then_some(1),
            error: (state != R12CapabilityState::Supported)
                .then(|| "missing native paged-KV proc".to_string()),
            loaded_cuda_library_paths: vec!["/tmp/libggml-cuda.so".to_string()],
            loaded_cuda_library_sha256: Some("abc".to_string()),
            session_retirement_contract_version: Some(1),
            session_retirement_pending_handles: Some(0),
            session_retirement_clear: Some(true),
            session_shutdown_gate: "clear".to_string(),
        }
    }

    #[test]
    fn state_machine_validates_transitions_and_is_bounded() {
        let mut tracker = GpuOperationalTracker::new();
        assert_eq!(tracker.state(), GpuOperationalState::Uninitialized);
        assert!(!tracker.is_ready());
        let retry = tracker.request_initialization(false).expect("initialize");
        assert!(!retry);
        assert_eq!(tracker.state(), GpuOperationalState::Initializing);
        tracker
            .initialization_succeeded("runtime and capability verified".to_string())
            .expect("ready");
        assert!(tracker.is_ready());
        assert_eq!(tracker.lifecycle_generation(), 1);

        // Conflicting initialization is rejected without mutating state.
        let error = tracker
            .request_initialization(true)
            .expect_err("conflicting init");
        assert!(matches!(
            error,
            GpuOperationalError::InitializationConflict { .. }
        ));
        assert_eq!(tracker.state(), GpuOperationalState::Ready);
        assert_eq!(tracker.snapshot().transitions_total, 2);

        tracker.record_operation_error("decode", "sequence-local failure isolated");
        assert!(tracker.last_operation_error().is_some());
        assert_eq!(tracker.state(), GpuOperationalState::Ready);

        // Cleanup drains then cleans up; repeated cleanup is idempotent.
        assert!(tracker.begin_cleanup().expect("cleanup begin"));
        assert_eq!(tracker.state(), GpuOperationalState::CleaningUp);
        tracker
            .cleanup_completed("verified".to_string())
            .expect("cleanup complete");
        assert_eq!(tracker.state(), GpuOperationalState::Shutdown);
        let events = tracker.snapshot().transitions_total;
        assert!(!tracker.begin_cleanup().expect("idempotent cleanup"));
        assert_eq!(tracker.state(), GpuOperationalState::Shutdown);
        assert_eq!(tracker.snapshot().transitions_total, events);
        assert_eq!(tracker.snapshot().idempotent_cleanup_requests, 1);
    }

    #[test]
    fn cleanup_failure_enters_degraded_and_blocks_new_work() {
        let mut tracker = GpuOperationalTracker::new();
        tracker.request_initialization(false).unwrap();
        tracker.initialization_succeeded("ready".to_string()).unwrap();
        assert!(tracker.begin_cleanup().unwrap());
        tracker
            .cleanup_incomplete("blocks_remaining=1".to_string())
            .unwrap();
        assert_eq!(tracker.state(), GpuOperationalState::Degraded);
        assert!(!tracker.state().admits_new_work());
        assert_eq!(
            tracker
                .snapshot()
                .last_cleanup_failure
                .as_ref()
                .map(|fault| fault.code.as_str()),
            Some("cleanup_incomplete")
        );
        // Retry from Degraded is allowed; success reaches Shutdown.
        assert!(tracker.begin_cleanup().unwrap());
        tracker
            .cleanup_completed("retry verified".to_string())
            .unwrap();
        assert_eq!(tracker.state(), GpuOperationalState::Shutdown);
        assert_eq!(tracker.snapshot().cleanup_incomplete_total, 1);
        assert_eq!(tracker.snapshot().cleanup_successes, 1);
    }

    #[test]
    fn initialization_failure_and_recovery_attempts_are_observable() {
        let mut tracker = GpuOperationalTracker::new();
        tracker.request_initialization(false).unwrap();
        tracker
            .initialization_failed("probe unsupported".to_string())
            .unwrap();
        assert_eq!(tracker.state(), GpuOperationalState::Failed);
        assert_eq!(tracker.snapshot().initialization_failures, 1);
        assert!(tracker
            .last_fault()
            .is_some_and(|fault| fault.code == "initialization_failed"));

        // Explicit retry from Failed without live attachment is allowed.
        assert!(tracker.request_initialization(false).expect("retry"));
        assert_eq!(tracker.state(), GpuOperationalState::Initializing);
        tracker
            .initialization_failed("still unavailable".to_string())
            .unwrap();
        assert_eq!(tracker.state(), GpuOperationalState::Failed);

        // Recovery is only from Degraded/Failed and records outcome counters.
        let attempt = tracker.begin_recovery_attempt().unwrap();
        assert!(tracker.begin_cleanup().unwrap());
        tracker
            .cleanup_completed("failed init state cleared; no live attachment".to_string())
            .unwrap();
        tracker.finish_recovery_attempt(
            attempt,
            GpuOperationalState::Failed,
            true,
            "cleared failed initialization state".to_string(),
        );
        assert_eq!(tracker.state(), GpuOperationalState::Shutdown);
        let snapshot = tracker.snapshot();
        assert_eq!(snapshot.recovery_attempts, 1);
        assert_eq!(snapshot.recovery_successes, 1);
        assert!(snapshot.last_recovery_outcome.as_ref().is_some_and(|o| o.success));
    }

    #[test]
    fn failure_escalation_and_recovery_failure_are_explicit() {
        let mut tracker = GpuOperationalTracker::new();
        tracker.request_initialization(false).unwrap();
        tracker.initialization_succeeded("ready".to_string()).unwrap();
        tracker
            .mark_degraded("sequence_cleanup_failed", "sibling isolation failed".to_string())
            .unwrap();
        assert_eq!(tracker.state(), GpuOperationalState::Degraded);
        assert!(!tracker.state().admits_new_work());
        tracker
            .mark_failed("native_state_invalid", "native resource state invalid".to_string())
            .unwrap();
        assert_eq!(tracker.state(), GpuOperationalState::Failed);
        let attempt = tracker.begin_recovery_attempt().unwrap();
        // Native device reset/context recovery is unavailable in forgeCORE.
        let error = tracker
            .mark_degraded("recovery_unavailable", "native reset unavailable".to_string())
            .expect_err("cannot return directly to degraded from failed");
        assert!(matches!(error, GpuOperationalError::InvalidTransition { .. }));
        tracker.finish_recovery_attempt(
            attempt,
            GpuOperationalState::Failed,
            false,
            "no native device/context reset contract".to_string(),
        );
        let snapshot = tracker.snapshot();
        assert_eq!(snapshot.state, GpuOperationalState::Failed);
        assert_eq!(snapshot.recovery_failures, 1);
        assert!(snapshot
            .last_recovery_outcome
            .as_ref()
            .is_some_and(|outcome| !outcome.success));
    }

    #[test]
    fn history_is_bounded() {
        let mut tracker = GpuOperationalTracker::new();
        for _ in 0..(GPU_OPERATIONAL_HISTORY_CAPACITY + 10) {
            tracker.request_initialization(false).unwrap();
            tracker
                .initialization_failed("cycle".to_string())
                .unwrap();
        }
        let snapshot = tracker.snapshot();
        assert_eq!(snapshot.recent_transitions.len(), GPU_OPERATIONAL_HISTORY_CAPACITY);
        assert_eq!(
            snapshot.transitions_total,
            (GPU_OPERATIONAL_HISTORY_CAPACITY as u64 + 10) * 2
        );
        let ids: Vec<u64> = snapshot
            .recent_transitions
            .iter()
            .map(|event| event.event_id)
            .collect();
        assert!(ids.windows(2).all(|pair| pair[0] < pair[1]));
    }

    #[test]
    fn readiness_inspection_reports_missing_model_and_configuration_error() {
        let missing = std::path::Path::new("/definitely/not/a/model.gguf");
        let error = inspect_cuda_paged_kv_readiness(missing, &CudaPagedKvConfig::default(), None)
            .expect_err("missing model must fail");
        assert!(matches!(error, GpuReadinessInspectionError::Model(_)));
        let mut config = CudaPagedKvConfig::default();
        config.block_tokens = 0;
        let error = inspect_cuda_paged_kv_readiness(missing, &config, None)
            .expect_err("invalid config must fail first");
        assert!(matches!(
            error,
            GpuReadinessInspectionError::Configuration(_)
        ));
    }

    #[test]
    fn readiness_distinguishes_discovery_initialization_and_usability() {
        let discovered = device("discovered", false, true, true);
        assert_eq!(discovered.matches_selector("cuda:0"), true);
        assert_eq!(discovered.matches_selector("Test GPU"), true);
        let readiness = GpuDeviceReadiness::from_snapshot(Some(&discovered), false);
        assert!(readiness.device_discovered);
        assert!(!readiness.device_initialized);
        assert!(!readiness.runtime_initialized);
        assert!(!readiness.execution_usable);
        assert!(!readiness.reasons.is_empty());

        let ready = GpuDeviceReadiness::from_snapshot(Some(&device("available", true, true, true)), true);
        assert!(ready.runtime_initialized);
        assert!(ready.execution_usable);
        assert!(ready.reasons.is_empty());

        let mut bad_caps = device("available", true, true, true);
        bad_caps.capabilities.device_memory = false;
        let bad = GpuDeviceReadiness::from_snapshot(Some(&bad_caps), true);
        assert!(!bad.execution_usable);
        assert!(bad.reasons.iter().any(|reason| reason.contains("DeviceMemory")));
    }

    #[test]
    fn capability_assessment_requires_probe_and_context_verification() {
        let ready = device("available", true, true, true);
        let supported = GpuCapabilityAssessment::from_probe(
            Some("cuda:0"),
            &ready,
            1,
            &probe(R12CapabilityState::Supported),
            true,
        );
        assert!(supported.device_identity_valid);
        assert!(supported.readiness.execution_usable);
        assert_eq!(
            supported.native_paged_kv_capability,
            R12CapabilityState::Supported
        );

        let unverified = GpuCapabilityAssessment::from_probe(
            Some("cuda:0"),
            &ready,
            1,
            &probe(R12CapabilityState::Supported),
            false,
        );
        assert_eq!(
            unverified.native_paged_kv_capability,
            R12CapabilityState::RequiresProbe
        );
        assert!(!unverified.native_paged_kv_context_open_verified);

        let unsupported = GpuCapabilityAssessment::from_probe(
            Some("cuda:0"),
            &ready,
            1,
            &probe(R12CapabilityState::Unsupported),
            false,
        );
        assert_eq!(
            unsupported.native_paged_kv_capability,
            R12CapabilityState::Unsupported
        );
        assert!(unsupported.native_paged_kv_reason.is_some());

        let wrong_device = GpuCapabilityAssessment::from_probe(
            Some("GPU-OTHER"),
            &ready,
            1,
            &probe(R12CapabilityState::Supported),
            true,
        );
        assert!(!wrong_device.device_identity_valid);
        assert_eq!(
            wrong_device.native_paged_kv_capability,
            R12CapabilityState::Unavailable
        );
    }

    #[test]
    fn capacity_assessment_classifies_artifact_and_ledger_limits() {
        let config = CudaPagedKvConfig::default();
        let device = device("available", false, true, true);
        let sufficient = assess_cuda_paged_kv_capacity(1024 * 1024 * 1024, &config, Some(&device));
        assert_eq!(
            sufficient.code,
            CudaPagedKvCapacityCode::SufficientArtifactLowerBound
        );
        assert_eq!(
            sufficient.capacity_information,
            CudaPagedKvCapacityInformation::DeviceTotalAndFreeKnown
        );
        assert_eq!(sufficient.kv_type_k, "f16");
        assert_eq!(sufficient.block_tokens, 3);
        assert_eq!(sufficient.block_bytes, None);
        assert_eq!(sufficient.artifact_fits_device_total_lower_bound, Some(true));
        assert_eq!(sufficient.artifact_fits_device_free_lower_bound, Some(true));
        assert_eq!(
            sufficient.effective_ledger_capacity_bytes,
            Some(device.free_bytes - config.vram_headroom_bytes)
        );

        let exceeds_total =
            assess_cuda_paged_kv_capacity(device.total_bytes + 1, &config, Some(&device));
        assert_eq!(
            exceeds_total.code,
            CudaPagedKvCapacityCode::InsufficientDeviceTotalForArtifactLowerBound
        );
        assert_eq!(exceeds_total.artifact_fits_device_total_lower_bound, Some(false));

        let exceeds_free =
            assess_cuda_paged_kv_capacity(device.free_bytes + 1, &config, Some(&device));
        assert_eq!(
            exceeds_free.code,
            CudaPagedKvCapacityCode::InsufficientCurrentDeviceFreeForArtifactLowerBound
        );
        assert_eq!(exceeds_free.artifact_fits_device_total_lower_bound, Some(true));
        assert_eq!(exceeds_free.artifact_fits_device_free_lower_bound, Some(false));

        let budget_too_large = CudaPagedKvConfig {
            vram_budget_bytes: Some(device.total_bytes + 1),
            vram_headroom_bytes: 0,
            ..Default::default()
        };
        assert_eq!(
            assess_cuda_paged_kv_capacity(1024, &budget_too_large, Some(&device)).code,
            CudaPagedKvCapacityCode::VramBudgetExceedsDeviceTotal
        );

        let zero_ledger = CudaPagedKvConfig {
            vram_headroom_bytes: device.free_bytes,
            ..Default::default()
        };
        assert_eq!(
            assess_cuda_paged_kv_capacity(1024, &zero_ledger, Some(&device)).code,
            CudaPagedKvCapacityCode::VramLedgerCapacityZero
        );

        let no_device = assess_cuda_paged_kv_capacity(1024, &config, None);
        assert_eq!(no_device.code, CudaPagedKvCapacityCode::DeviceUnavailable);
        assert_eq!(
            no_device.capacity_information,
            CudaPagedKvCapacityInformation::DeviceUnavailable
        );
        assert_eq!(no_device.artifact_fits_device_total_lower_bound, None);
        assert_eq!(no_device.effective_ledger_capacity_bytes, None);

        // Read-only discovery can report zero free bytes before initialization;
        // that must be treated as unknown, not as a proven zero capacity.
        let mut uninitialized = device;
        uninitialized.free_bytes = 0;
        let unknown_free = assess_cuda_paged_kv_capacity(1024, &config, Some(&uninitialized));
        assert_eq!(
            unknown_free.code,
            CudaPagedKvCapacityCode::SufficientArtifactLowerBound
        );
        assert_eq!(
            unknown_free.capacity_information,
            CudaPagedKvCapacityInformation::DeviceTotalKnownFreeUnknown
        );
        assert_eq!(unknown_free.device_free_bytes, None);
        assert_eq!(unknown_free.artifact_fits_device_free_lower_bound, None);
        assert_eq!(unknown_free.effective_ledger_capacity_bytes, None);
    }

    #[test]
    fn capacity_assessment_reports_block_geometry_against_effective_ledger() {
        let device = device("available", false, true, true);
        let block_bytes = 6144u64;
        let context_max = 32768u64;
        let required_blocks = context_max.div_ceil(3);
        let required_bytes = required_blocks * block_bytes;

        let tight_config = CudaPagedKvConfig {
            vram_budget_bytes: Some(1024 * 1024),
            vram_headroom_bytes: 0,
            ..Default::default()
        };
        let tight = assess_cuda_paged_kv_capacity_with_geometry(
            1024 * 1024,
            &tight_config,
            Some(&device),
            Some(block_bytes),
            Some(context_max),
        );
        assert_eq!(
            tight.code,
            CudaPagedKvCapacityCode::VramLedgerInsufficientForContextGeometry
        );
        assert_eq!(tight.block_bytes, Some(block_bytes));
        assert_eq!(tight.context_max_tokens, Some(context_max));
        assert_eq!(tight.blocks_required_for_context_max, Some(required_blocks));
        assert_eq!(
            tight.effective_ledger_blocks,
            Some((1024 * 1024) / block_bytes)
        );
        assert_eq!(tight.geometry_fits_effective_ledger, Some(false));
        assert!(tight.detail.contains("block_tokens 3"));
        assert!(tight.detail.contains("context_max 32768"));

        let sufficient_config = CudaPagedKvConfig {
            vram_budget_bytes: Some(required_bytes),
            vram_headroom_bytes: 0,
            ..Default::default()
        };
        let sufficient = assess_cuda_paged_kv_capacity_with_geometry(
            1024 * 1024,
            &sufficient_config,
            Some(&device),
            Some(block_bytes),
            Some(context_max),
        );
        assert_eq!(
            sufficient.code,
            CudaPagedKvCapacityCode::SufficientArtifactLowerBound
        );
        assert_eq!(sufficient.effective_ledger_blocks, Some(required_blocks));
        assert_eq!(sufficient.geometry_fits_effective_ledger, Some(true));

        // Without a budget and with unknown free bytes the geometry comparison
        // remains explicitly unknown, not guessed.
        let mut unknown_device = device;
        unknown_device.free_bytes = 0;
        let unknown = assess_cuda_paged_kv_capacity_with_geometry(
            1024 * 1024,
            &CudaPagedKvConfig::default(),
            Some(&unknown_device),
            Some(block_bytes),
            Some(context_max),
        );
        assert_eq!(
            unknown.capacity_information,
            CudaPagedKvCapacityInformation::DeviceTotalKnownFreeUnknown
        );
        assert_eq!(unknown.blocks_required_for_context_max, Some(required_blocks));
        assert_eq!(unknown.effective_ledger_blocks, None);
        assert_eq!(unknown.geometry_fits_effective_ledger, None);
        assert_eq!(
            unknown.code,
            CudaPagedKvCapacityCode::SufficientArtifactLowerBound
        );
    }
}
