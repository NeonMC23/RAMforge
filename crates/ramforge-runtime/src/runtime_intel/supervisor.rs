//! R10.8 persistent runtime supervisor and durable event journal.
//!
//! The supervisor owns a durable lifecycle, a bounded workload registry and a
//! crash-safe append journal. It never replays an operation whose outcome is
//! unknown: interrupted work is classified and left in an explicit recovery
//! state.

use std::collections::BTreeMap;
use std::fs::{File, OpenOptions, TryLockError};
use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use super::optimization::ContinuousWorkloadKey;
use super::reconciliation::{ReconciliationReport, STARTUP_RECONCILIATION_AUTHORIZATION};

pub const SUPERVISOR_SCHEMA_VERSION: u32 = 1;
pub const SHUTDOWN_SCHEMA_VERSION: u32 = 1;
pub const DEFAULT_SHUTDOWN_DRAIN_TIMEOUT_MS: u64 = 30_000;
pub const JOURNAL_SCHEMA_VERSION: u32 = 1;
pub const DEFAULT_JOURNAL_CAPACITY: usize = 4096;
pub const MAX_WORKLOADS: usize = 128;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SupervisorState {
    Initializing,
    Recovering,
    Active,
    Idle,
    Degraded,
    ShuttingDown,
    Stopped,
    RecoveryRequired,
}

impl SupervisorState {
    pub fn label(self) -> &'static str {
        match self {
            Self::Initializing => "initializing",
            Self::Recovering => "recovering",
            Self::Active => "active",
            Self::Idle => "idle",
            Self::Degraded => "degraded",
            Self::ShuttingDown => "shutting-down",
            Self::Stopped => "stopped",
            Self::RecoveryRequired => "recovery-required",
        }
    }

    pub fn can_transition_to(self, next: Self) -> bool {
        use SupervisorState::*;
        matches!(
            (self, next),
            (Initializing, Recovering)
                | (Initializing, Active)
                | (Initializing, Degraded)
                | (Recovering, Active)
                | (Recovering, Idle)
                | (Recovering, Degraded)
                | (Recovering, RecoveryRequired)
                | (Active, Idle)
                | (Active, Degraded)
                | (Active, RecoveryRequired)
                | (Active, ShuttingDown)
                | (Idle, Active)
                | (Idle, Degraded)
                | (Idle, RecoveryRequired)
                | (Idle, ShuttingDown)
                | (Degraded, Active)
                | (Degraded, Recovering)
                | (Degraded, RecoveryRequired)
                | (Degraded, ShuttingDown)
                | (RecoveryRequired, Recovering)
                | (RecoveryRequired, ShuttingDown)
                | (ShuttingDown, Stopped)
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkloadState {
    Registered,
    Admitted,
    Running,
    Deferred,
    Rejected,
    Completed,
    Failed,
    Cancelled,
    RecoveryRequired,
}

impl WorkloadState {
    pub fn terminal(self) -> bool {
        matches!(
            self,
            Self::Completed | Self::Failed | Self::Cancelled | Self::Rejected
        )
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Registered => "registered",
            Self::Admitted => "admitted",
            Self::Running => "running",
            Self::Deferred => "deferred",
            Self::Rejected => "rejected",
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
            Self::RecoveryRequired => "recovery-required",
        }
    }
}

fn default_execution_kind() -> String {
    "continuous".to_string()
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkloadExecution {
    #[serde(default = "default_execution_kind")]
    pub execution_kind: String,
    #[serde(default)]
    pub prompt: Option<String>,
    pub model_path: String,
    pub requests_json: String,
    pub context: u32,
    pub batch: u32,
    pub ubatch: u32,
    pub max_tokens: u32,
    pub headroom_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorkloadOutcome {
    pub session_id: Option<String>,
    pub state: WorkloadState,
    pub generated_tokens: u64,
    pub completed: u64,
    pub failed: u64,
    pub ledger_active_bytes: u64,
    pub sequences_remaining: u64,
    pub detail: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutputState {
    None,
    Generated,
    Persisted,
    Exposed,
    Acknowledged,
}

impl OutputState {
    pub fn label(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Generated => "generated",
            Self::Persisted => "persisted",
            Self::Exposed => "exposed",
            Self::Acknowledged => "acknowledged",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutputProvenance {
    pub result_id: String,
    pub attempt: u32,
    pub generated_tokens: u64,
    pub committed_tokens: u64,
    pub persisted_tokens: u64,
    pub exposed_tokens: u64,
    pub acknowledged_tokens: u64,
    pub output_state: OutputState,
    /// Token text is not persisted by the supervisor; only counts and outcome
    /// metadata are. This must remain false unless token text is durably stored.
    pub text_persisted: bool,
    pub parent_result_id: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SupervisedWorkload {
    pub workload_id: String,
    pub workload_key: Option<ContinuousWorkloadKey>,
    pub state: WorkloadState,
    pub priority: u8,
    pub weight: u32,
    pub estimated_host_bytes: u64,
    pub estimated_vram_bytes: u64,
    pub execution: Option<WorkloadExecution>,
    pub served_tokens: u64,
    pub created_at_unix_ms: Option<u64>,
    pub admitted_at_unix_ms: Option<u64>,
    pub completed_at_unix_ms: Option<u64>,
    pub last_reconciled_unix_ms: Option<u64>,
    pub outcome: Option<WorkloadOutcome>,
    pub error: Option<String>,
    pub recovery_required: bool,
    #[serde(default)]
    pub attempts: u32,
    #[serde(default)]
    pub operation_id: Option<String>,
    #[serde(default)]
    pub parent_operation_id: Option<String>,
    #[serde(default)]
    pub output_exposed: bool,
    #[serde(default)]
    pub recovery_decision: Option<String>,
    #[serde(default)]
    pub provenance: Option<OutputProvenance>,
    #[serde(default)]
    pub parent_result_id: Option<String>,
}

impl SupervisedWorkload {
    pub fn validate(&self) -> Result<(), String> {
        if self.workload_id.trim().is_empty() {
            return Err("supervised workload id is empty".to_string());
        }
        if self.state == WorkloadState::Admitted && self.execution.is_none() {
            return Err(format!(
                "admitted workload {} has no execution descriptor",
                self.workload_id
            ));
        }
        if self.weight == 0 {
            return Err(format!(
                "supervised workload {} has zero weight",
                self.workload_id
            ));
        }
        if self.estimated_host_bytes == 0 && self.estimated_vram_bytes == 0 {
            return Err(format!(
                "supervised workload {} has no resource estimate",
                self.workload_id
            ));
        }
        Ok(())
    }

    pub fn fair_score(&self) -> u128 {
        u128::from(self.served_tokens) / u128::from(self.weight.max(1))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SupervisorPolicy {
    pub schema_version: u32,
    pub policy_id: String,
    pub version: u32,
    pub host_budget_bytes: u64,
    pub vram_budget_bytes: u64,
    pub max_active_workloads: usize,
    pub max_queue: usize,
    pub weights: BTreeMap<String, u32>,
    pub automatic_recovery: bool,
    pub recovery_cooldown_ms: u64,
}

impl Default for SupervisorPolicy {
    fn default() -> Self {
        Self {
            schema_version: SUPERVISOR_SCHEMA_VERSION,
            policy_id: "default-supervisor".to_string(),
            version: 1,
            host_budget_bytes: 1 << 30,
            vram_budget_bytes: 0,
            max_active_workloads: 2,
            max_queue: 32,
            weights: BTreeMap::new(),
            automatic_recovery: false,
            recovery_cooldown_ms: 60_000,
        }
    }
}

impl SupervisorPolicy {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != SUPERVISOR_SCHEMA_VERSION {
            return Err("unsupported supervisor policy schema".to_string());
        }
        if self.policy_id.trim().is_empty() || self.version == 0 {
            return Err("supervisor policy identity is empty".to_string());
        }
        if self.host_budget_bytes == 0 || self.max_active_workloads == 0 || self.max_queue == 0 {
            return Err("supervisor policy bounds must be positive".to_string());
        }
        if self.max_active_workloads > MAX_WORKLOADS || self.max_queue > MAX_WORKLOADS {
            return Err("supervisor policy bounds exceed the workload limit".to_string());
        }
        Ok(())
    }

    pub fn weight_for(&self, priority: u8) -> u32 {
        self.weights
            .get(&priority.to_string())
            .copied()
            .unwrap_or(1)
            .max(1)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SupervisorSnapshot {
    pub schema_version: u32,
    pub supervisor_id: String,
    pub state: SupervisorState,
    pub clean_shutdown: bool,
    pub started_at_unix_ms: Option<u64>,
    pub last_heartbeat_unix_ms: Option<u64>,
    pub sequence: u64,
    #[serde(default)]
    pub generation: u64,
    pub policy: SupervisorPolicy,
    pub workloads: Vec<SupervisedWorkload>,
    pub pending_recovery: Vec<String>,
    pub journal_path: String,
    #[serde(default)]
    pub last_gep_decision: Option<super::unified::SupervisionArbitration>,
    #[serde(default)]
    pub admission_paused: bool,
    #[serde(default)]
    pub active_session_id: String,
    #[serde(default)]
    pub session_generation: u64,
    #[serde(default)]
    pub configuration_version: u64,
    #[serde(default)]
    pub transition_phase: String,
    #[serde(default)]
    pub config_path: Option<String>,
    #[serde(default)]
    pub last_startup_reconciliation: Option<ReconciliationReport>,
    #[serde(default)]
    pub last_shutdown: Option<ShutdownReport>,
    pub limitations: Vec<String>,
}

impl SupervisorSnapshot {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != SUPERVISOR_SCHEMA_VERSION {
            return Err("unsupported supervisor snapshot schema".to_string());
        }
        if self.supervisor_id.trim().is_empty() {
            return Err("supervisor id is empty".to_string());
        }
        self.policy.validate()?;
        if self.workloads.len() > MAX_WORKLOADS {
            return Err("supervisor snapshot exceeds the workload bound".to_string());
        }
        let mut ids = std::collections::BTreeSet::new();
        for workload in &self.workloads {
            workload.validate()?;
            if !ids.insert(workload.workload_id.clone()) {
                return Err(format!("duplicate supervised workload {}", workload.workload_id));
            }
        }
        if self.clean_shutdown {
            if self.state != SupervisorState::Stopped {
                return Err("clean shutdown requires stopped supervisor state".to_string());
            }
            if !self.pending_recovery.is_empty() {
                return Err(
                    "clean shutdown cannot coexist with pending recovery".to_string(),
                );
            }
            for workload in &self.workloads {
                if matches!(
                    workload.state,
                    WorkloadState::Admitted
                        | WorkloadState::Running
                        | WorkloadState::RecoveryRequired
                ) {
                    return Err(format!(
                        "clean shutdown cannot coexist with unresolved workload {} ({})",
                        workload.workload_id,
                        workload.state.label()
                    ));
                }
                if let Some(outcome) = workload.outcome.as_ref() {
                    if outcome.ledger_active_bytes != 0 || outcome.sequences_remaining != 0 {
                        return Err(format!(
                            "clean shutdown cannot coexist with resource residue on workload {}",
                            workload.workload_id
                        ));
                    }
                }
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JournalKind {
    SupervisorStarted,
    SupervisorRecovered,
    SupervisorHeartbeat,
    SupervisorDegraded,
    SupervisorShutdown,
    WorkloadRegistered,
    WorkloadAdmitted,
    WorkloadDeferred,
    WorkloadRejected,
    WorkloadIntent,
    WorkloadCompleted,
    WorkloadFailed,
    WorkloadCancelled,
    WorkloadRecoveryRequired,
    WorkloadRecoveryAuthorized,
    AdmissionPaused,
    AdmissionResumed,
    SessionTransitionStarted,
    SessionTransitionCompleted,
    OperationProposed,
    OperationArbitrated,
    OperationAuthorized,
    OperationCompleted,
    OperationFailed,
    OperationCancelled,
    OperationExpired,
    OutputExposed,
    OutputAcknowledged,
    RecoveryClassification,
    Decision,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JournalRecord {
    pub schema_version: u32,
    pub record_id: String,
    pub sequence: u64,
    pub kind: JournalKind,
    pub at_unix_ms: Option<u64>,
    pub supervisor_id: String,
    pub workload_id: Option<String>,
    pub session_id: Option<String>,
    pub plan_id: Option<String>,
    pub outcome: Option<String>,
    pub detail: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct JournalLine {
    payload: JournalRecord,
    checksum: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct JournalHealth {
    pub records: u64,
    pub trailing_incomplete: u64,
    pub corrupt_records: u64,
    pub duplicate_records: u64,
    pub out_of_order_records: u64,
    pub last_sequence: u64,
    pub retained: u64,
    pub max_records: u64,
}

impl JournalHealth {
    pub fn degraded(self) -> bool {
        self.trailing_incomplete > 0
            || self.corrupt_records > 0
            || self.duplicate_records > 0
            || self.out_of_order_records > 0
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JournalLockStatus {
    pub path: String,
    pub pid: u32,
    pub acquired_at_unix_ms: u64,
    pub stale: bool,
}

/// Cross-process single-writer ownership via an OS advisory exclusive lock on
/// the journal lock file, held for the lifetime of this guard. The process
/// kernel releases the lock if the owner exits or is killed, so a live owner is
/// never considered stale based on elapsed time alone. Ownership diagnostics
/// (pid and acquisition time) are written inside the locked file, but the OS
/// lock itself is the authority and the lock file is never unlinked on release.
pub struct JournalLock {
    path: PathBuf,
    file: Option<File>,
    pid: u32,
    owned: bool,
}

#[cfg(unix)]
fn same_lock_file(path: &Path, file: &File) -> bool {
    use std::os::unix::fs::MetadataExt;
    match (std::fs::metadata(path), file.metadata()) {
        (Ok(path_meta), Ok(file_meta)) => {
            path_meta.dev() == file_meta.dev() && path_meta.ino() == file_meta.ino()
        }
        _ => false,
    }
}

#[cfg(not(unix))]
fn same_lock_file(path: &Path, file: &File) -> bool {
    match (std::fs::metadata(path), file.metadata()) {
        (Ok(path_meta), Ok(file_meta)) => path_meta.len() == file_meta.len(),
        _ => false,
    }
}

fn read_lock_metadata(path: &Path) -> (u32, u64) {
    let Ok(text) = std::fs::read_to_string(path) else {
        return (0, 0);
    };
    let mut lines = text.lines();
    let pid = lines
        .next()
        .and_then(|value| value.trim().parse::<u32>().ok())
        .unwrap_or(0);
    let acquired_at_unix_ms = lines
        .next()
        .and_then(|value| value.trim().parse::<u64>().ok())
        .unwrap_or(0);
    (pid, acquired_at_unix_ms)
}

impl JournalLock {
    /// Acquire the exclusive journal lock. Reclamation is driven by the OS
    /// lock (`try_lock`), not by age: a lock file whose owner process is alive
    /// remains unreclaimable regardless of how long it has been held.
    pub fn acquire(
        journal_path: &Path,
        timeout_ms: u64,
        _stale_after_ms: u64,
    ) -> Result<Self, String> {
        let path = journal_path.with_extension("lock");
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|error| error.to_string())?;
            }
        }
        let started = Instant::now();
        loop {
            let file = OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .open(&path)
                .map_err(|error| format!("open journal lock: {error}"))?;
            match file.try_lock() {
                Ok(()) => {
                    // A previous owner or external actor may have unlinked and
                    // recreated the path between open and lock; only accept
                    // ownership if the locked descriptor is still the path.
                    if !same_lock_file(&path, &file) {
                        let _ = file.unlock();
                        if started.elapsed() >= Duration::from_millis(timeout_ms) {
                            return Err(format!(
                                "journal lock path changed while acquiring at {}",
                                path.display()
                            ));
                        }
                        std::thread::sleep(Duration::from_millis(10));
                        continue;
                    }
                    let now = crate::profiling::now_unix_ms().unwrap_or(0);
                    let body = format!("{}\n{now}\n", std::process::id());
                    let mut writer = &file;
                    writer
                        .set_len(0)
                        .map_err(|error| format!("write journal lock metadata: {error}"))?;
                    writer
                        .seek(SeekFrom::Start(0))
                        .map_err(|error| format!("write journal lock metadata: {error}"))?;
                    writer
                        .write_all(body.as_bytes())
                        .map_err(|error| format!("write journal lock metadata: {error}"))?;
                    writer
                        .sync_data()
                        .map_err(|error| format!("write journal lock metadata: {error}"))?;
                    return Ok(Self {
                        path,
                        file: Some(file),
                        pid: std::process::id(),
                        owned: true,
                    });
                }
                Err(TryLockError::WouldBlock) => {
                    if started.elapsed() >= Duration::from_millis(timeout_ms) {
                        return Err(format!(
                            "journal is locked by another process at {}",
                            path.display()
                        ));
                    }
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(TryLockError::Error(error)) => {
                    return Err(format!("acquire journal lock: {error}"));
                }
            }
        }
    }

    pub fn status(path: &Path) -> Result<Option<JournalLockStatus>, String> {
        Self::status_with_stale(path, 600_000)
    }

    fn status_with_stale(
        path: &Path,
        _stale_after_ms: u64,
    ) -> Result<Option<JournalLockStatus>, String> {
        let lock_path = path.with_extension("lock");
        if !lock_path.exists() {
            return Ok(None);
        }
        let file = match OpenOptions::new().read(true).write(true).open(&lock_path) {
            Ok(file) => file,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(_) => {
                // Read-only fallback for diagnostics on unwritable lock files.
                OpenOptions::new()
                    .read(true)
                    .open(&lock_path)
                    .map_err(|error| error.to_string())?
            }
        };
        let stale = match file.try_lock() {
            Ok(()) => {
                let _ = file.unlock();
                true
            }
            Err(TryLockError::WouldBlock) => false,
            Err(TryLockError::Error(error)) => return Err(error.to_string()),
        };
        let (pid, acquired_at_unix_ms) = read_lock_metadata(&lock_path);
        Ok(Some(JournalLockStatus {
            path: lock_path.to_string_lossy().to_string(),
            pid,
            acquired_at_unix_ms,
            stale,
        }))
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn pid(&self) -> u32 {
        self.pid
    }
}

impl JournalLock {
    /// Release ownership. Hook names are retained for fault-injection
    /// compatibility; the lock file itself is intentionally kept so another
    /// process can never race an unlink against a new owner.
    pub fn release_with_hook(&mut self, hook: &mut dyn FnMut(&str)) {
        if self.owned {
            hook("lock-release-before-unlink");
            if let Some(file) = self.file.take() {
                let _ = file.unlock();
                drop(file);
            }
            hook("lock-release-after-unlink");
            self.owned = false;
        }
    }
}

impl Drop for JournalLock {
    fn drop(&mut self) {
        self.release_with_hook(&mut |_| {});
    }
}

pub struct DurableJournal {
    path: PathBuf,
    records: Vec<JournalRecord>,
    health: JournalHealth,
    max_records: usize,
    trailing_repair: Option<TrailingRepair>,
}

/// Bookkeeping for an unterminated trailing journal fragment observed at
/// open time. Read-only opens never mutate; the first mutation (append or an
/// explicit repair under the journal lock) truncates to `valid_len`.
#[derive(Debug, Clone, Copy)]
struct TrailingRepair {
    valid_len: u64,
    corrupt_counted: bool,
    trailing_counted: bool,
}

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn record_checksum(record: &JournalRecord) -> Result<u64, String> {
    let bytes = serde_json::to_vec(record).map_err(|error| error.to_string())?;
    Ok(fnv1a(&bytes))
}

fn default_supervisor_id() -> String {
    format!(
        "supervisor-{}",
        crate::profiling::now_unix_ms().unwrap_or(0)
    )
}

impl DurableJournal {
    pub fn open(path: &Path, max_records: usize) -> Result<Self, String> {
        let mut journal = Self {
            path: path.to_path_buf(),
            records: Vec::new(),
            health: JournalHealth {
                max_records: max_records.max(1) as u64,
                ..JournalHealth::default()
            },
            max_records: max_records.max(1),
            trailing_repair: None,
        };
        if !path.exists() {
            if let Some(parent) = path.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent).map_err(|error| error.to_string())?;
                }
            }
            return Ok(journal);
        }
        let bytes = std::fs::read(path).map_err(|error| error.to_string())?;
        let mut expected_sequence = 1u64;
        let mut last_accepted = 0u64;
        let mut offset = 0usize;
        while offset < bytes.len() {
            let newline = bytes[offset..].iter().position(|&byte| byte == b'\n');
            let (line_end, terminated) = match newline {
                Some(position) => (offset + position, true),
                None => (bytes.len(), false),
            };
            let raw = &bytes[offset..line_end];
            let line = raw.strip_suffix(b"\r").unwrap_or(raw);
            let next_offset = if terminated {
                line_end.saturating_add(1)
            } else {
                bytes.len()
            };
            if line.iter().all(|byte| byte.is_ascii_whitespace()) {
                if !terminated && !raw.is_empty() {
                    journal.health.trailing_incomplete += 1;
                    journal.trailing_repair = Some(TrailingRepair {
                        valid_len: offset as u64,
                        corrupt_counted: false,
                        trailing_counted: true,
                    });
                }
                offset = next_offset;
                continue;
            }
            let parsed = std::str::from_utf8(line)
                .ok()
                .and_then(|text| serde_json::from_str::<JournalLine>(text).ok());
            let Some(parsed) = parsed else {
                journal.health.corrupt_records += 1;
                if !terminated {
                    journal.health.trailing_incomplete += 1;
                    journal.trailing_repair = Some(TrailingRepair {
                        valid_len: offset as u64,
                        corrupt_counted: true,
                        trailing_counted: true,
                    });
                }
                offset = next_offset;
                continue;
            };
            if !terminated {
                // A record without its terminating newline is a torn tail;
                // never trust/replay it and repair the boundary before append.
                journal.health.trailing_incomplete += 1;
                journal.trailing_repair = Some(TrailingRepair {
                    valid_len: offset as u64,
                    corrupt_counted: false,
                    trailing_counted: true,
                });
                offset = next_offset;
                continue;
            }
            let expected = record_checksum(&parsed.payload)?;
            if expected != parsed.checksum {
                journal.health.corrupt_records += 1;
                offset = next_offset;
                continue;
            }
            let sequence = parsed.payload.sequence;
            if last_accepted != 0 && sequence == last_accepted {
                journal.health.duplicate_records += 1;
            } else if sequence < expected_sequence {
                journal.health.out_of_order_records += 1;
            } else {
                if sequence > expected_sequence {
                    journal.health.out_of_order_records += 1;
                }
                expected_sequence = sequence.saturating_add(1);
                last_accepted = sequence;
                journal.records.push(parsed.payload);
            }
            offset = next_offset;
        }
        journal.health.last_sequence = last_accepted;
        journal.health.records = journal.records.len() as u64;
        journal.health.retained = journal.records.len() as u64;
        Ok(journal)
    }

    /// Repair an unterminated trailing fragment by truncating to the last
    /// complete newline boundary. Must only be called while holding the
    /// single-writer journal lock (or from mutation paths already serialized
    /// by the caller). Read-only diagnostics leave the file untouched.
    pub fn repair_trailing_incomplete(&mut self) -> Result<bool, String> {
        let Some(repair) = self.trailing_repair.take() else {
            return Ok(false);
        };
        let file = OpenOptions::new()
            .write(true)
            .open(&self.path)
            .map_err(|error| error.to_string())?;
        file.set_len(repair.valid_len)
            .and_then(|_| file.sync_data())
            .map_err(|error| error.to_string())?;
        if repair.trailing_counted {
            self.health.trailing_incomplete = self.health.trailing_incomplete.saturating_sub(1);
        }
        if repair.corrupt_counted {
            self.health.corrupt_records = self.health.corrupt_records.saturating_sub(1);
        }
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn append(
        &mut self,
        supervisor_id: &str,
        kind: JournalKind,
        workload_id: Option<String>,
        session_id: Option<String>,
        plan_id: Option<String>,
        outcome: Option<String>,
        detail: Option<String>,
    ) -> Result<JournalRecord, String> {
        self.append_with_hook(
            supervisor_id,
            kind,
            workload_id,
            session_id,
            plan_id,
            outcome,
            detail,
            &mut |_| {},
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn append_with_hook(
        &mut self,
        supervisor_id: &str,
        kind: JournalKind,
        workload_id: Option<String>,
        session_id: Option<String>,
        plan_id: Option<String>,
        outcome: Option<String>,
        detail: Option<String>,
        hook: &mut dyn FnMut(&str),
    ) -> Result<JournalRecord, String> {
        hook("journal-before-append");
        // A torn trailing fragment must never be concatenated with a new
        // record; repair the boundary before computing/writing the record.
        self.repair_trailing_incomplete()?;
        let sequence = self
            .health
            .last_sequence
            .saturating_add(1);
        let record = JournalRecord {
            schema_version: JOURNAL_SCHEMA_VERSION,
            record_id: format!("{supervisor_id}-{sequence}"),
            sequence,
            kind,
            at_unix_ms: crate::profiling::now_unix_ms(),
            supervisor_id: supervisor_id.to_string(),
            workload_id,
            session_id,
            plan_id,
            outcome,
            detail,
        };
        let checksum = record_checksum(&record)?;
        let line = JournalLine {
            payload: record.clone(),
            checksum,
        };
        let mut bytes = serde_json::to_vec(&line).map_err(|error| error.to_string())?;
        bytes.push(b'\n');
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)
            .map_err(|error| error.to_string())?;
        file.write_all(&bytes)
            .map_err(|error| error.to_string())?;
        hook("journal-after-append");
        file.sync_data()
            .map_err(|error| error.to_string())?;
        hook("journal-after-sync");
        self.health.last_sequence = sequence;
        self.health.records = self.health.records.saturating_add(1);
        self.records.push(record.clone());
        self.health.retained = self.records.len() as u64;
        Ok(record)
    }

    /// Drop records at or before `safe_sequence`. The caller must have a
    /// snapshot that already covers this sequence; otherwise recovery would
    /// lose the only copy of required state.
    pub fn compact_to(&mut self, safe_sequence: u64) -> Result<usize, String> {
        self.compact_to_with_hook(safe_sequence, &mut |_| {})
    }

    /// Compact records at or before `safe_sequence`. The caller must have a
    /// snapshot that already covers this sequence. Hooks expose each durable
    /// phase for child-process crash injection.
    pub fn compact_to_with_hook(
        &mut self,
        safe_sequence: u64,
        hook: &mut dyn FnMut(&str),
    ) -> Result<usize, String> {
        let drop_count = self
            .records
            .iter()
            .take_while(|record| record.sequence <= safe_sequence)
            .count();
        if drop_count == 0 {
            return Ok(0);
        }
        hook("compaction-before-temp");
        let mut compacted = self.records.clone();
        compacted.drain(0..drop_count);
        let temp = self.path.with_extension("compact.tmp");
        let mut file = File::create(&temp).map_err(|error| error.to_string())?;
        for record in &compacted {
            let checksum = record_checksum(record)?;
            let line = serde_json::to_vec(&JournalLine {
                payload: record.clone(),
                checksum,
            })
            .map_err(|error| error.to_string())?;
            file.write_all(&line)
                .and_then(|_| file.write_all(b"\n"))
                .map_err(|error| error.to_string())?;
        }
        file.sync_all().map_err(|error| error.to_string())?;
        hook("compaction-after-temp-sync");
        std::fs::rename(&temp, &self.path).map_err(|error| error.to_string())?;
        hook("compaction-after-rename");
        if let Some(parent) = self.path.parent() {
            if !parent.as_os_str().is_empty() {
                if let Ok(directory) = File::open(parent) {
                    let _ = directory.sync_all();
                }
            }
        }
        hook("compaction-after-directory-sync");
        self.records = compacted;
        self.health.retained = self.records.len() as u64;
        Ok(drop_count)
    }

    /// Compact only when the journal exceeds its bound and only up to a
    /// snapshot-safe sequence.
    pub fn compact_if_needed(&mut self, safe_sequence: u64) -> Result<usize, String> {
        if self.records.len() <= self.max_records {
            return Ok(0);
        }
        self.compact_to(safe_sequence)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn records(&self) -> &[JournalRecord] {
        &self.records
    }

    pub fn health(&self) -> JournalHealth {
        self.health
    }

    pub fn last_sequence(&self) -> u64 {
        self.health.last_sequence
    }
}

pub const SNAPSHOT_GENERATIONS_RETAINED: u64 = 3;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnapshotManifest {
    pub schema_version: u32,
    pub generation: u64,
    pub sequence: u64,
    pub checksum: u64,
    pub bytes: u64,
    pub previous_generation: Option<u64>,
    pub created_at_unix_ms: u64,
}

fn generation_path(path: &Path, generation: u64) -> PathBuf {
    PathBuf::from(format!("{}.gen.{}", path.to_string_lossy(), generation))
}

fn manifest_path(path: &Path) -> PathBuf {
    PathBuf::from(format!("{}.manifest", path.to_string_lossy()))
}

fn sync_parent(path: &Path) {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            if let Ok(directory) = File::open(parent) {
                let _ = directory.sync_all();
            }
        }
    }
}

fn write_atomic(
    path: &Path,
    bytes: &[u8],
    phase: &str,
    hook: &mut dyn FnMut(&str),
) -> Result<(), String> {
    let temp = PathBuf::from(format!(
        "{}.tmp.{}",
        path.to_string_lossy(),
        std::process::id()
    ));
    let mut file = File::create(&temp).map_err(|error| error.to_string())?;
    file.write_all(bytes)
        .and_then(|_| file.sync_all())
        .map_err(|error| error.to_string())?;
    hook(&format!("{phase}-before-rename"));
    std::fs::rename(&temp, path).map_err(|error| error.to_string())?;
    hook(&format!("{phase}-after-rename"));
    sync_parent(path);
    hook(&format!("{phase}-after-dir-sync"));
    hook("atomic-write-committed");
    Ok(())
}

pub fn load_snapshot_manifest(path: &Path) -> Result<Option<SnapshotManifest>, String> {
    let path = manifest_path(path);
    if !path.exists() {
        return Ok(None);
    }
    let bytes = std::fs::read(&path).map_err(|error| error.to_string())?;
    let manifest: SnapshotManifest =
        serde_json::from_slice(&bytes).map_err(|error| format!("snapshot manifest: {error}"))?;
    if manifest.schema_version != SUPERVISOR_SCHEMA_VERSION {
        return Err(format!(
            "snapshot manifest schema {} is not supported",
            manifest.schema_version
        ));
    }
    Ok(Some(manifest))
}

pub fn snapshot_generations(path: &Path) -> Result<Vec<u64>, String> {
    let file_name = path
        .file_name()
        .map(|name| name.to_string_lossy().to_string())
        .unwrap_or_else(|| path.to_string_lossy().to_string());
    let prefix = format!("{file_name}.gen.");
    let mut generations = Vec::new();
    if let Some(parent) = path.parent() {
        let parent = if parent.as_os_str().is_empty() {
            Path::new(".")
        } else {
            parent
        };
        if let Ok(entries) = std::fs::read_dir(parent) {
            for entry in entries.flatten() {
                let name = entry.file_name().to_string_lossy().to_string();
                if let Some(suffix) = name.strip_prefix(&prefix) {
                    if let Ok(generation) = suffix.parse::<u64>() {
                        generations.push(generation);
                    }
                }
            }
        }
    }
    generations.sort_unstable();
    Ok(generations)
}

fn cleanup_generations(path: &Path, current: u64) {
    let keep_from = current.saturating_sub(SNAPSHOT_GENERATIONS_RETAINED - 1);
    if let Ok(generations) = snapshot_generations(path) {
        for generation in generations {
            if generation < keep_from {
                let _ = std::fs::remove_file(generation_path(path, generation));
            }
        }
    }
}

/// Write a durable snapshot generation, then a manifest, then the compatibility
/// primary file. The previous generation remains valid until the manifest names
/// a newer generation and that generation is fsynced and renamed.
pub fn save_snapshot(path: &Path, snapshot: &SupervisorSnapshot) -> Result<(), String> {
    save_snapshot_with_hook(path, snapshot, &mut |_| {})
}

pub fn save_snapshot_with_hook(
    path: &Path,
    snapshot: &SupervisorSnapshot,
    hook: &mut dyn FnMut(&str),
) -> Result<(), String> {
    snapshot.validate()?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|error| error.to_string())?;
        }
    }
    let previous = load_snapshot_manifest(path)?;
    let generation = previous
        .as_ref()
        .map(|manifest| manifest.generation.saturating_add(1))
        .unwrap_or(1);
    let mut stored = snapshot.clone();
    stored.generation = generation;
    stored.validate()?;
    let bytes = serde_json::to_vec_pretty(&stored).map_err(|error| error.to_string())?;
    let generation_file = generation_path(path, generation);
    write_atomic(&generation_file, &bytes, "generation", hook)?;
    hook("snapshot-after-generation");
    let manifest = SnapshotManifest {
        schema_version: SUPERVISOR_SCHEMA_VERSION,
        generation,
        sequence: stored.sequence,
        checksum: fnv1a(&bytes),
        bytes: bytes.len() as u64,
        previous_generation: previous.as_ref().map(|manifest| manifest.generation),
        created_at_unix_ms: crate::profiling::now_unix_ms().unwrap_or(0),
    };
    let manifest_bytes = serde_json::to_vec_pretty(&manifest).map_err(|error| error.to_string())?;
    write_atomic(&manifest_path(path), &manifest_bytes, "manifest", hook)?;
    hook("snapshot-after-manifest");
    write_atomic(path, &bytes, "primary", hook)?;
    hook("snapshot-after-primary");
    cleanup_generations(path, generation);
    Ok(())
}

fn read_generation(
    path: &Path,
    generation: u64,
    expected_checksum: Option<u64>,
) -> Result<SupervisorSnapshot, String> {
    let file = generation_path(path, generation);
    let bytes = std::fs::read(&file).map_err(|error| error.to_string())?;
    if let Some(expected) = expected_checksum {
        if fnv1a(&bytes) != expected {
            return Err(format!(
                "snapshot generation {generation} checksum mismatch at {}",
                file.display()
            ));
        }
    }
    let mut snapshot: SupervisorSnapshot = serde_json::from_slice(&bytes)
        .map_err(|error| format!("snapshot generation {generation}: {error}"))?;
    snapshot.validate()?;
    snapshot.generation = generation;
    Ok(snapshot)
}

pub fn load_snapshot(path: &Path) -> Result<Option<SupervisorSnapshot>, String> {
    if let Some(manifest) = load_snapshot_manifest(path)? {
        let mut candidates = vec![manifest.generation];
        if let Some(previous) = manifest.previous_generation {
            candidates.push(previous);
        }
        let mut errors = Vec::new();
        for generation in candidates {
            let expected = if generation == manifest.generation {
                Some(manifest.checksum)
            } else {
                None
            };
            match read_generation(path, generation, expected) {
                Ok(snapshot) => {
                    if snapshot.sequence > manifest.sequence && generation == manifest.generation {
                        errors.push(format!(
                            "snapshot generation {generation} sequence {} exceeds manifest {}",
                            snapshot.sequence, manifest.sequence
                        ));
                        continue;
                    }
                    return Ok(Some(snapshot));
                }
                Err(error) => errors.push(error),
            }
        }
        return Err(format!(
            "no valid snapshot generation recoverable: {}",
            errors.join("; ")
        ));
    }
    if !path.exists() {
        return Ok(None);
    }
    let bytes = std::fs::read(path).map_err(|error| error.to_string())?;
    let snapshot: SupervisorSnapshot =
        serde_json::from_slice(&bytes).map_err(|error| format!("supervisor snapshot: {error}"))?;
    snapshot.validate()?;
    Ok(Some(snapshot))
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecoveryClassification {
    pub workload_id: String,
    pub previous_state: WorkloadState,
    pub classification: String,
    pub terminal_state: Option<WorkloadState>,
    pub replayed: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SupervisorRecoveryReport {
    pub supervisor_id: String,
    pub interrupted: bool,
    pub state: SupervisorState,
    pub journal_health: JournalHealth,
    pub classifications: Vec<RecoveryClassification>,
    pub recovery_required: Vec<String>,
    pub replayed_operations: u64,
}

fn terminal_from_journal(
    records: &[JournalRecord],
    workload_id: &str,
    after_sequence: u64,
) -> Option<(WorkloadState, Option<String>, u64)> {
    records
        .iter()
        .rev()
        .find(|record| {
            record.workload_id.as_deref() == Some(workload_id)
                && record.sequence > after_sequence
                && matches!(
                    record.kind,
                    JournalKind::WorkloadCompleted
                        | JournalKind::WorkloadFailed
                        | JournalKind::WorkloadCancelled
                )
        })
        .map(|record| {
            let state = match record.kind {
                JournalKind::WorkloadCompleted => WorkloadState::Completed,
                JournalKind::WorkloadFailed => WorkloadState::Failed,
                JournalKind::WorkloadCancelled => WorkloadState::Cancelled,
                _ => WorkloadState::RecoveryRequired,
            };
            (state, record.outcome.clone(), record.sequence)
        })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecoveryMode {
    Inspect,
    Resume,
    RestartFromBeginning,
    Abandon,
    RequireIntervention,
}

impl RecoveryMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Inspect => "inspect",
            Self::Resume => "resume",
            Self::RestartFromBeginning => "restart-from-beginning",
            Self::Abandon => "abandon",
            Self::RequireIntervention => "require-intervention",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecoveryAuthorization {
    pub workload_id: String,
    pub mode: RecoveryMode,
    pub authorization: String,
    pub attempts: u32,
    pub operation_id: Option<String>,
    pub parent_operation_id: Option<String>,
    pub applied: bool,
    pub reason: String,
}

pub fn supervisor_health(
    snapshot: &SupervisorSnapshot,
    journal_health: &JournalHealth,
) -> SupervisorHealthReport {
    let active = snapshot
        .workloads
        .iter()
        .filter(|workload| {
            matches!(
                workload.state,
                WorkloadState::Admitted | WorkloadState::Running
            )
        })
        .count();
    let queued = snapshot
        .workloads
        .iter()
        .filter(|workload| {
            matches!(
                workload.state,
                WorkloadState::Registered | WorkloadState::Deferred
            )
        })
        .count();
    let reserved_host: u64 = snapshot
        .workloads
        .iter()
        .filter(|workload| {
            matches!(
                workload.state,
                WorkloadState::Admitted | WorkloadState::Running
            )
        })
        .map(|workload| workload.estimated_host_bytes)
        .sum();
    let hard_limit = snapshot.policy.host_budget_bytes;
    let resource_constrained = reserved_host > hard_limit;
    let planner_abstained = snapshot
        .last_gep_decision
        .as_ref()
        .map(|decision| decision.abstained || !decision.feasible)
        .unwrap_or(false);
    let journal_degraded = journal_health.degraded();
    let recovery_required = !snapshot.pending_recovery.is_empty()
        || snapshot.state == SupervisorState::RecoveryRequired;
    let healthy = !journal_degraded
        && !recovery_required
        && !resource_constrained
        && matches!(
            snapshot.state,
            SupervisorState::Active | SupervisorState::Idle
        );
    let mut reasons = Vec::new();
    if journal_degraded {
        reasons.push("journal is degraded or corrupt".to_string());
    }
    if recovery_required {
        reasons.push("recovery-required work is pending".to_string());
    }
    if resource_constrained {
        reasons.push("admitted workloads exceed the hard host budget".to_string());
    }
    if planner_abstained {
        reasons.push("the last GEP decision abstained or was infeasible".to_string());
    }
    if !matches!(
        snapshot.state,
        SupervisorState::Active | SupervisorState::Idle
    ) {
        reasons.push(format!("supervisor state is {}", snapshot.state.label()));
    }
    SupervisorHealthReport {
        supervisor_id: snapshot.supervisor_id.clone(),
        state: snapshot.state,
        healthy,
        journal_degraded,
        recovery_required,
        resource_constrained,
        planner_abstained,
        active_workloads: active,
        queued_workloads: queued,
        reserved_host_bytes: reserved_host,
        host_budget_bytes: hard_limit,
        reasons,
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SupervisorHealthReport {
    pub supervisor_id: String,
    pub state: SupervisorState,
    pub healthy: bool,
    pub journal_degraded: bool,
    pub recovery_required: bool,
    pub resource_constrained: bool,
    pub planner_abstained: bool,
    pub active_workloads: usize,
    pub queued_workloads: usize,
    pub reserved_host_bytes: u64,
    pub host_budget_bytes: u64,
    pub reasons: Vec<String>,
}

struct AdmittedExecutionOutcome {
    completed: Vec<String>,
    failed: Vec<String>,
    deadline_exceeded: bool,
}

pub struct RuntimeSupervisor {
    snapshot_path: PathBuf,
    journal: DurableJournal,
    snapshot: SupervisorSnapshot,
    _lock: Option<JournalLock>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SupervisorTick {
    pub state: SupervisorState,
    pub admitted: Vec<String>,
    pub deferred: Vec<String>,
    pub completed: Vec<String>,
    pub failed: Vec<String>,
    pub remaining: usize,
    pub journal_sequence: u64,
    #[serde(default)]
    pub gep_selected: Vec<String>,
    #[serde(default)]
    pub gep_planning_ns: u64,
    #[serde(default)]
    pub gep_explanation: String,
}

pub struct WorkloadExecutionResult {
    pub session_id: Option<String>,
    pub state: WorkloadState,
    pub generated_tokens: u64,
    pub completed: u64,
    pub failed: u64,
    pub ledger_active_bytes: u64,
    pub sequences_remaining: u64,
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WorkloadExecutorError {
    DeadlineExceeded(String),
    Failed(String),
}

impl std::fmt::Display for WorkloadExecutorError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::DeadlineExceeded(message) | Self::Failed(message) => {
                formatter.write_str(message)
            }
        }
    }
}

impl std::error::Error for WorkloadExecutorError {}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct ChildProcessCleanup {
    pub owned: u64,
    pub reaped: u64,
    pub outstanding: u64,
    pub detail: String,
}

impl ChildProcessCleanup {
    pub fn none() -> Self {
        Self {
            owned: 0,
            reaped: 0,
            outstanding: 0,
            detail: "no owned child processes".to_string(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChildProcessSummary {
    pub source: String,
    pub state: String,
    pub owned: Option<u64>,
    pub reaped: Option<u64>,
    pub outstanding: Option<u64>,
    pub detail: String,
}

impl ChildProcessSummary {
    pub fn none_owned_persisted(detail: impl Into<String>) -> Self {
        Self {
            source: "persisted-supervisor".to_string(),
            state: "none-owned".to_string(),
            owned: Some(0),
            reaped: Some(0),
            outstanding: Some(0),
            detail: detail.into(),
        }
    }

    pub fn unavailable(detail: impl Into<String>) -> Self {
        Self {
            source: "persisted-supervisor".to_string(),
            state: "unavailable".to_string(),
            owned: None,
            reaped: None,
            outstanding: None,
            detail: detail.into(),
        }
    }

    pub fn from_cleanup(cleanup: &ChildProcessCleanup) -> Self {
        let all_reaped = cleanup.outstanding == 0 && cleanup.reaped == cleanup.owned;
        Self {
            source: "workload-executor".to_string(),
            state: if all_reaped {
                "all-owned-reaped".to_string()
            } else {
                "unreaped-owned".to_string()
            },
            owned: Some(cleanup.owned),
            reaped: Some(cleanup.reaped),
            outstanding: Some(cleanup.outstanding),
            detail: cleanup.detail.clone(),
        }
    }

    pub fn all_reaped(&self) -> bool {
        self.state != "unavailable"
            && self.outstanding.unwrap_or(1) == 0
            && self.owned == self.reaped
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShutdownOptions {
    pub schema_version: u32,
    pub graceful: bool,
    pub drain_timeout_ms: u64,
    pub drain_admitted: bool,
}

impl Default for ShutdownOptions {
    fn default() -> Self {
        Self {
            schema_version: SHUTDOWN_SCHEMA_VERSION,
            graceful: true,
            drain_timeout_ms: DEFAULT_SHUTDOWN_DRAIN_TIMEOUT_MS,
            drain_admitted: false,
        }
    }
}

impl ShutdownOptions {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != SHUTDOWN_SCHEMA_VERSION {
            return Err("unsupported shutdown options schema".to_string());
        }
        if self.drain_timeout_ms == 0 {
            return Err("shutdown drain timeout must be positive".to_string());
        }
        if self.drain_admitted && !self.graceful {
            return Err("drain_admitted requires graceful shutdown".to_string());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShutdownReport {
    pub schema_version: u32,
    pub graceful: bool,
    pub requested_at_unix_ms: u64,
    pub completed_at_unix_ms: u64,
    pub drain_timeout_ms: u64,
    pub drain_requested: bool,
    pub drain_state: String,
    pub deadline_exceeded: bool,
    pub drained_workloads: Vec<String>,
    pub requeued_workloads: Vec<String>,
    pub recovery_required_workloads: Vec<String>,
    pub unresolved_workloads: Vec<String>,
    pub active_unresolved_workloads: Vec<String>,
    pub queued_workloads: Vec<String>,
    pub pending_recovery: Vec<String>,
    pub ledger_active_bytes: u64,
    pub sequences_remaining: u64,
    pub resource_observation_complete: bool,
    pub resource_cleanup_ok: bool,
    pub child_processes: ChildProcessSummary,
    pub clean_shutdown: bool,
    pub already_stopped: bool,
    pub reasons: Vec<String>,
}

pub trait WorkloadExecutor {
    fn execute(
        &mut self,
        workload: &SupervisedWorkload,
    ) -> Result<WorkloadExecutionResult, String>;

    /// Execute one workload for a drain with an optional absolute deadline.
    /// Executors that own child processes should override this to enforce the
    /// deadline, terminate and reap the child, and return DeadlineExceeded.
    fn execute_for_shutdown(
        &mut self,
        workload: &SupervisedWorkload,
        deadline: Option<Instant>,
    ) -> Result<WorkloadExecutionResult, WorkloadExecutorError> {
        if deadline.is_some_and(|deadline| Instant::now() >= deadline) {
            return Err(WorkloadExecutorError::DeadlineExceeded(
                "shutdown drain deadline expired before workload execution".to_string(),
            ));
        }
        self.execute(workload)
            .map_err(WorkloadExecutorError::Failed)
    }

    fn child_process_cleanup(&mut self) -> Result<ChildProcessCleanup, String> {
        Ok(ChildProcessCleanup::none())
    }
}

impl RuntimeSupervisor {
    pub fn start(
        snapshot_path: &Path,
        journal_path: &Path,
        policy: SupervisorPolicy,
        journal_capacity: usize,
    ) -> Result<Self, String> {
        Self::start_with_config(
            snapshot_path,
            journal_path,
            None,
            policy,
            journal_capacity,
        )
    }

    pub fn start_with_config(
        snapshot_path: &Path,
        journal_path: &Path,
        config_path: Option<&Path>,
        policy: SupervisorPolicy,
        journal_capacity: usize,
    ) -> Result<Self, String> {
        policy.validate()?;
        let lock = JournalLock::acquire(journal_path, 2_000, 600_000)?;
        let mut journal = DurableJournal::open(journal_path, journal_capacity)?;
        journal.repair_trailing_incomplete()?;
        let existing = load_snapshot(snapshot_path)?;
        let interrupted = existing
            .as_ref()
            .map(|snapshot| !snapshot.clean_shutdown)
            .unwrap_or(false);
        let mut snapshot = match existing {
            Some(mut snapshot) => {
                if interrupted {
                    snapshot.state = SupervisorState::Recovering;
                    reconcile_snapshot(&mut snapshot, &journal);
                }
                snapshot
            }
            None => SupervisorSnapshot {
                schema_version: SUPERVISOR_SCHEMA_VERSION,
                supervisor_id: default_supervisor_id(),
                state: SupervisorState::Active,
                clean_shutdown: false,
                started_at_unix_ms: crate::profiling::now_unix_ms(),
                last_heartbeat_unix_ms: crate::profiling::now_unix_ms(),
                sequence: 0,
                generation: 0,
                policy,
                workloads: Vec::new(),
                pending_recovery: Vec::new(),
                journal_path: journal_path.to_string_lossy().to_string(),
                last_gep_decision: None,
                admission_paused: false,
                active_session_id: "session-0".to_string(),
                session_generation: 0,
                configuration_version: 0,
                transition_phase: "idle".to_string(),
                config_path: None,
                last_startup_reconciliation: None,
                last_shutdown: None,
                limitations: vec![
                    "foreground supervisor only; no system service installation".to_string(),
                    "committed native operations are never replayed after interruption".to_string(),
                ],
            },
        };
        if let Some(path) = config_path {
            snapshot.config_path = Some(path.to_string_lossy().to_string());
        }
        let effective_config_path = snapshot
            .config_path
            .as_ref()
            .map(PathBuf::from);
        let supervisor_configuration_version = (snapshot.configuration_version != 0)
            .then_some(snapshot.configuration_version);
        let reconciliation = match super::reconciliation::reconcile_runtime_state_locked(
            effective_config_path.as_deref(),
            &mut journal,
            &snapshot.supervisor_id,
            supervisor_configuration_version,
            true,
            STARTUP_RECONCILIATION_AUTHORIZATION,
            &mut |_| {},
        ) {
            Ok(report) => report,
            Err(error) => super::reconciliation::failed_reconciliation_report(
                snapshot.config_path.as_deref(),
                supervisor_configuration_version,
                journal.health().degraded(),
                format!("automatic startup reconciliation failed: {error}"),
            ),
        };
        let journal_health = journal.health();
        let has_recovery = !snapshot.pending_recovery.is_empty()
            || snapshot
                .workloads
                .iter()
                .any(|workload| workload.state == WorkloadState::RecoveryRequired);
        let final_state = if !reconciliation.consistent || journal_health.degraded() {
            if reconciliation.journal_degraded || journal_health.degraded() {
                SupervisorState::Degraded
            } else {
                SupervisorState::RecoveryRequired
            }
        } else if has_recovery {
            SupervisorState::RecoveryRequired
        } else {
            SupervisorState::Active
        };
        snapshot.state = final_state;
        snapshot.last_startup_reconciliation = Some(reconciliation.clone());
        snapshot.clean_shutdown = false;
        let record = journal.append(
            &snapshot.supervisor_id,
            if interrupted {
                JournalKind::SupervisorRecovered
            } else {
                JournalKind::SupervisorStarted
            },
            None,
            None,
            None,
            Some(snapshot.state.label().to_string()),
            if reconciliation.consistent {
                interrupted.then(|| {
                    "interrupted previous supervisor state recovered".to_string()
                })
            } else {
                Some(format!(
                    "startup reconciliation failed closed: {}",
                    reconciliation.failure_reasons.join("; ")
                ))
            },
        )?;
        snapshot.sequence = record.sequence;
        save_snapshot(snapshot_path, &snapshot)?;
        Ok(Self {
            snapshot_path: snapshot_path.to_path_buf(),
            journal,
            snapshot,
            _lock: Some(lock),
        })
    }

    pub fn startup_reconciliation(&self) -> Option<&ReconciliationReport> {
        self.snapshot.last_startup_reconciliation.as_ref()
    }

    pub fn set_config_path(&mut self, path: Option<&Path>) -> Result<(), String> {
        self.snapshot.config_path = path.map(|value| value.to_string_lossy().to_string());
        self.persist()
    }

    pub fn load(
        snapshot_path: &Path,
        journal_path: &Path,
        journal_capacity: usize,
    ) -> Result<Self, String> {
        // Lock first: reading the snapshot before establishing single-writer
        // ownership could observe a stale sequence and later persist over a
        // newer journal/snapshot published by the previous owner.
        let lock = JournalLock::acquire(journal_path, 2_000, 600_000)?;
        let snapshot = load_snapshot(snapshot_path)?
            .ok_or_else(|| "supervisor snapshot does not exist".to_string())?;
        let journal = DurableJournal::open(journal_path, journal_capacity)?;
        Ok(Self {
            snapshot_path: snapshot_path.to_path_buf(),
            journal,
            snapshot,
            _lock: Some(lock),
        })
    }

    pub fn snapshot(&self) -> &SupervisorSnapshot {
        &self.snapshot
    }

    pub fn journal(&self) -> &DurableJournal {
        &self.journal
    }

    pub fn register_workloads(
        &mut self,
        workloads: Vec<SupervisedWorkload>,
    ) -> Result<Vec<String>, String> {
        if self.snapshot.workloads.len().saturating_add(workloads.len()) > MAX_WORKLOADS {
            return Err("supervisor workload registry would exceed its bound".to_string());
        }
        let mut registered = Vec::new();
        for mut workload in workloads {
            workload.validate()?;
            if self
                .snapshot
                .workloads
                .iter()
                .any(|existing| existing.workload_id == workload.workload_id)
            {
                return Err(format!(
                    "supervised workload {} already exists",
                    workload.workload_id
                ));
            }
            workload.state = WorkloadState::Registered;
            workload.created_at_unix_ms = crate::profiling::now_unix_ms();
            if workload.operation_id.is_none() {
                workload.operation_id = Some(format!("{}:attempt-1", workload.workload_id));
            }
            let record = self.journal.append(
                &self.snapshot.supervisor_id,
                JournalKind::WorkloadRegistered,
                Some(workload.workload_id.clone()),
                None,
                None,
                Some(workload.state.label().to_string()),
                Some(format!(
                    "priority={} weight={} host_bytes={}",
                    workload.priority, workload.weight, workload.estimated_host_bytes
                )),
            )?;
            self.snapshot.sequence = record.sequence;
            registered.push(workload.workload_id.clone());
            self.snapshot.workloads.push(workload);
        }
        self.persist()?;
        Ok(registered)
    }

    pub fn tick(
        &mut self,
        executor: Option<&mut dyn WorkloadExecutor>,
    ) -> Result<SupervisorTick, String> {
        self.tick_with_hook(executor, &mut |_| {})
    }

    pub fn tick_with_hook(
        &mut self,
        executor: Option<&mut dyn WorkloadExecutor>,
        hook: &mut dyn FnMut(&str),
    ) -> Result<SupervisorTick, String> {
        if !matches!(
            self.snapshot.state,
            SupervisorState::Active | SupervisorState::Idle
        ) {
            return Err(format!(
                "supervisor cannot tick in state {}",
                self.snapshot.state.label()
            ));
        }
        self.snapshot.last_heartbeat_unix_ms = crate::profiling::now_unix_ms();
        let heartbeat = self.journal.append(
            &self.snapshot.supervisor_id,
            JournalKind::SupervisorHeartbeat,
            None,
            None,
            None,
            None,
            None,
        )?;
        self.snapshot.sequence = heartbeat.sequence;

        let active_count = self
            .snapshot
            .workloads
            .iter()
            .filter(|workload| {
                matches!(
                    workload.state,
                    WorkloadState::Admitted | WorkloadState::Running
                )
            })
            .count();
        let candidates = if self.snapshot.admission_paused {
            Vec::new()
        } else {
            self.snapshot
                .workloads
                .iter()
                .filter(|workload| {
                    matches!(
                        workload.state,
                        WorkloadState::Registered | WorkloadState::Deferred
                    )
                })
                .cloned()
                .collect::<Vec<_>>()
        };
        let used_host = self
            .snapshot
            .workloads
            .iter()
            .filter(|workload| {
                matches!(
                    workload.state,
                    WorkloadState::Admitted | WorkloadState::Running
                )
            })
            .map(|workload| workload.estimated_host_bytes)
            .fold(0u64, u64::saturating_add);
        let used_vram = self
            .snapshot
            .workloads
            .iter()
            .filter(|workload| {
                matches!(
                    workload.state,
                    WorkloadState::Admitted | WorkloadState::Running
                )
            })
            .map(|workload| workload.estimated_vram_bytes)
            .fold(0u64, u64::saturating_add);
        let proposals = candidates
            .iter()
            .map(|workload| super::unified::SupervisionProposal {
                workload_id: workload.workload_id.clone(),
                priority: workload.priority,
                weight: workload.weight,
                served_tokens: workload.served_tokens,
                estimated_host_bytes: workload.estimated_host_bytes,
                estimated_vram_bytes: workload.estimated_vram_bytes,
                quality_ready: true,
                streaming: workload
                    .execution
                    .as_ref()
                    .map(|execution| execution.execution_kind == "streaming-overlap")
                    .unwrap_or(false),
                estimated_cost_ns: workload
                    .provenance
                    .as_ref()
                    .map(|provenance| provenance.persisted_tokens)
                    .unwrap_or(0),
                deadline_ms: None,
            })
            .collect::<Vec<_>>();
        let supervision_snapshot = super::unified::SupervisionSnapshot {
            host_budget_bytes: self.snapshot.policy.host_budget_bytes,
            host_used_bytes: used_host,
            vram_budget_bytes: self.snapshot.policy.vram_budget_bytes,
            vram_used_bytes: used_vram,
            max_active: self.snapshot.policy.max_active_workloads,
            active: active_count,
            safe_boundary: true,
            rollback_pending: self.snapshot.state == SupervisorState::RecoveryRequired,
            decode_active: self
                .snapshot
                .workloads
                .iter()
                .filter(|workload| {
                    workload.state == WorkloadState::Running
                        && workload
                            .execution
                            .as_ref()
                            .map(|execution| execution.execution_kind != "streaming-overlap")
                            .unwrap_or(true)
                })
                .count(),
            decode_latency_ok: self.snapshot.state != SupervisorState::Degraded
                && self.snapshot.pending_recovery.is_empty(),
        };
        let gep = super::unified::UnifiedPlanner::new(
            super::residency::CapabilityMatrix::pinned(),
        )
        .arbitrate_supervision(&proposals, &supervision_snapshot);
        let mut admitted = Vec::new();
        let mut deferred = Vec::new();
        for decision in &gep.decisions {
            match decision.verdict {
                super::unified::SupervisionVerdict::Admit => {
                    if let Some(workload) = self
                        .snapshot
                        .workloads
                        .iter_mut()
                        .find(|workload| workload.workload_id == decision.workload_id)
                    {
                        workload.state = WorkloadState::Admitted;
                        workload.admitted_at_unix_ms = crate::profiling::now_unix_ms();
                        let record = self.journal.append(
                            &self.snapshot.supervisor_id,
                            JournalKind::WorkloadAdmitted,
                            Some(workload.workload_id.clone()),
                            None,
                            None,
                            Some("admitted".to_string()),
                            Some(format!(
                                "fair_score={} priority={} weight={} gep={}",
                                workload.fair_score(),
                                workload.priority,
                                workload.weight,
                                gep.arbitration_id
                            )),
                        )?;
                        self.snapshot.sequence = record.sequence;
                        admitted.push(workload.workload_id.clone());
                    }
                }
                super::unified::SupervisionVerdict::Defer => {
                    deferred.push(decision.workload_id.clone());
                }
                super::unified::SupervisionVerdict::Reject
                | super::unified::SupervisionVerdict::Abstain => {
                    deferred.push(decision.workload_id.clone());
                }
            }
        }
        let record = self.journal.append(
            &self.snapshot.supervisor_id,
            JournalKind::Decision,
            None,
            None,
            Some(gep.arbitration_id.clone()),
            Some(gep.explanation.clone()),
            Some(format!(
                "admitted={:?} deferred={:?} planning_ns={}",
                admitted, deferred, gep.planning_ns
            )),
        )?;
        self.snapshot.sequence = record.sequence;
        self.snapshot.last_gep_decision = Some(gep.clone());
        // Persist the admission decision before any execution intent so a
        // crash after admission is visible to restart recovery.
        self.persist()?;
        hook("after-admission");
        let mut completed = Vec::new();
        let mut failed = Vec::new();
        if let Some(executor) = executor {
            let admitted_ids = self
                .snapshot
                .workloads
                .iter()
                .filter(|workload| workload.state == WorkloadState::Admitted)
                .map(|workload| workload.workload_id.clone())
                .collect::<Vec<_>>();
            let outcome =
                self.execute_admitted_workloads(admitted_ids, executor, None, hook)?;
            completed = outcome.completed;
            failed = outcome.failed;
        }
        let remaining = self
            .snapshot
            .workloads
            .iter()
            .filter(|workload| !workload.state.terminal())
            .count();
        self.snapshot.state = if remaining == 0 {
            SupervisorState::Idle
        } else {
            SupervisorState::Active
        };
        self.persist()?;
        hook("after-snapshot");
        Ok(SupervisorTick {
            state: self.snapshot.state,
            admitted,
            deferred,
            completed,
            failed,
            remaining,
            journal_sequence: self.snapshot.sequence,
            gep_selected: gep.selected.clone(),
            gep_planning_ns: gep.planning_ns,
            gep_explanation: gep.explanation.clone(),
        })
    }

    fn execute_admitted_workloads(
        &mut self,
        admitted_ids: Vec<String>,
        executor: &mut dyn WorkloadExecutor,
        deadline: Option<Instant>,
        hook: &mut dyn FnMut(&str),
    ) -> Result<AdmittedExecutionOutcome, String> {
        let mut completed = Vec::new();
        let mut failed = Vec::new();
        let mut deadline_exceeded = false;
        for workload_id in admitted_ids {
            let snapshot = self
                .snapshot
                .workloads
                .iter()
                .find(|workload| workload.workload_id == workload_id)
                .cloned()
                .ok_or_else(|| "admitted workload disappeared".to_string())?;
            if deadline.is_some_and(|deadline| Instant::now() >= deadline) {
                let reason =
                    "shutdown drain deadline exceeded before workload execution started".to_string();
                if let Some(workload) = self
                    .snapshot
                    .workloads
                    .iter_mut()
                    .find(|workload| workload.workload_id == workload_id)
                {
                    workload.state = WorkloadState::RecoveryRequired;
                    workload.recovery_required = true;
                    workload.error = Some(reason.clone());
                    workload.completed_at_unix_ms = crate::profiling::now_unix_ms();
                    workload.last_reconciled_unix_ms = crate::profiling::now_unix_ms();
                    if !self
                        .snapshot
                        .pending_recovery
                        .iter()
                        .any(|id| id == &workload.workload_id)
                    {
                        self.snapshot.pending_recovery.push(workload.workload_id.clone());
                    }
                }
                let record = self.journal.append(
                    &self.snapshot.supervisor_id,
                    JournalKind::WorkloadRecoveryRequired,
                    Some(workload_id.clone()),
                    None,
                    None,
                    Some("recovery-required".to_string()),
                    Some(reason),
                )?;
                self.snapshot.sequence = record.sequence;
                hook("after-completion");
                deadline_exceeded = true;
                continue;
            }
            let mut streaming_operation: Option<super::operations::GlobalOperationRecord> = None;
            if snapshot
                .execution
                .as_ref()
                .map(|execution| execution.execution_kind == "streaming-overlap")
                .unwrap_or(false)
            {
                let operation_id = format!(
                    "{workload_id}:streaming:attempt-{}",
                    snapshot.attempts.saturating_add(1)
                );
                let mut operation = super::operations::GlobalOperationRecord::proposal(
                    operation_id.clone(),
                    format!("{workload_id}:streaming-proposal"),
                    workload_id.clone(),
                    super::unified::GlobalOperationKind::StreamingAdmit,
                    "supervisor.streaming",
                    self.journal.last_sequence().saturating_add(1),
                    None,
                );
                operation.authorization = Some("supervisor.streaming".to_string());
                let record = self.journal.append(
                    &self.snapshot.supervisor_id,
                    JournalKind::OperationProposed,
                    Some(workload_id.clone()),
                    None,
                    Some(operation_id.clone()),
                    Some("proposed".to_string()),
                    Some(serde_json::to_string(&operation).map_err(|error| error.to_string())?),
                )?;
                self.snapshot.sequence = record.sequence;
                let proposal = super::unified::GlobalOperationProposal {
                    operation_id: operation_id.clone(),
                    workload_id: workload_id.clone(),
                    kind: super::unified::GlobalOperationKind::StreamingAdmit,
                    authorized: true,
                    reversible: true,
                    estimated_host_bytes: snapshot.estimated_host_bytes,
                    estimated_vram_bytes: snapshot.estimated_vram_bytes,
                };
                let gsnap = super::unified::GlobalOperationSnapshot {
                    safe_boundary: true,
                    rollback_pending: false,
                    journal_degraded: self.journal.health().degraded(),
                    workload_in_recovery: false,
                    host_budget_bytes: self.snapshot.policy.host_budget_bytes,
                    host_used_bytes: self
                        .snapshot
                        .workloads
                        .iter()
                        .filter(|workload| {
                            matches!(
                                workload.state,
                                WorkloadState::Admitted | WorkloadState::Running
                            )
                        })
                        .map(|workload| workload.estimated_host_bytes)
                        .fold(0u64, u64::saturating_add),
                    vram_budget_bytes: self.snapshot.policy.vram_budget_bytes,
                    vram_used_bytes: self
                        .snapshot
                        .workloads
                        .iter()
                        .filter(|workload| {
                            matches!(
                                workload.state,
                                WorkloadState::Admitted | WorkloadState::Running
                            )
                        })
                        .map(|workload| workload.estimated_vram_bytes)
                        .fold(0u64, u64::saturating_add),
                    decode_active: self
                        .snapshot
                        .workloads
                        .iter()
                        .filter(|workload| workload.state == WorkloadState::Running)
                        .count(),
                    decode_latency_ok: self.snapshot.state != SupervisorState::Degraded,
                    streaming_active: true,
                };
                let planner = super::unified::UnifiedPlanner::new(
                    super::residency::CapabilityMatrix::pinned(),
                );
                let arbitration = planner.arbitrate_global_operation(&proposal, &gsnap);
                operation.transition(
                    super::operations::verdict_state(arbitration.verdict),
                    self.journal.last_sequence().saturating_add(1),
                    Some(arbitration.verdict),
                    Some("supervisor.streaming".to_string()),
                    Some(arbitration.reason.clone()),
                )?;
                let record = self.journal.append(
                    &self.snapshot.supervisor_id,
                    JournalKind::OperationArbitrated,
                    Some(workload_id.clone()),
                    None,
                    Some(operation_id.clone()),
                    Some(arbitration.verdict.label().to_string()),
                    Some(serde_json::to_string(&operation).map_err(|error| error.to_string())?),
                )?;
                self.snapshot.sequence = record.sequence;
                if arbitration.verdict != super::unified::SupervisionVerdict::Admit {
                    hook("after-admission");
                    continue;
                }
                operation.transition(
                    super::operations::GlobalOperationState::Authorized,
                    self.journal.last_sequence().saturating_add(1),
                    Some(super::unified::SupervisionVerdict::Admit),
                    Some("supervisor.streaming".to_string()),
                    Some("streaming admission authorized".to_string()),
                )?;
                let record = self.journal.append(
                    &self.snapshot.supervisor_id,
                    JournalKind::OperationAuthorized,
                    Some(workload_id.clone()),
                    None,
                    Some(operation_id.clone()),
                    Some("authorized".to_string()),
                    Some(serde_json::to_string(&operation).map_err(|error| error.to_string())?),
                )?;
                self.snapshot.sequence = record.sequence;
                streaming_operation = Some(operation);
            }
            hook("before-intent");
            let intent = self.journal.append(
                &self.snapshot.supervisor_id,
                JournalKind::WorkloadIntent,
                Some(workload_id.clone()),
                None,
                None,
                Some("started".to_string()),
                Some(format!(
                    "durable intent before execution; operation_id={:?} attempt={}",
                    snapshot.operation_id, snapshot.attempts
                )),
            )?;
            self.snapshot.sequence = intent.sequence;
            hook("after-intent");
            if let Some(workload) = self
                .snapshot
                .workloads
                .iter_mut()
                .find(|workload| workload.workload_id == workload_id)
            {
                workload.state = WorkloadState::Running;
            }
            // Persist Running + intent before native execution. A crash
            // after this point is recoverable as unknown-outcome.
            self.persist()?;
            let result = if deadline.is_some() {
                executor.execute_for_shutdown(&snapshot, deadline).map_err(|error| match error {
                    WorkloadExecutorError::DeadlineExceeded(message) => (message, true),
                    WorkloadExecutorError::Failed(message) => (message, false),
                })
            } else {
                executor.execute(&snapshot).map_err(|error| (error, false))
            };
            hook("after-execution");
            match result {
                Ok(result) => {
                    let leak = result.ledger_active_bytes > 0 || result.sequences_remaining > 0;
                    let state = if leak {
                        WorkloadState::RecoveryRequired
                    } else {
                        result.state
                    };
                    if let Some(workload) = self
                        .snapshot
                        .workloads
                        .iter_mut()
                        .find(|workload| workload.workload_id == workload_id)
                    {
                        workload.state = state;
                        workload.completed_at_unix_ms = crate::profiling::now_unix_ms();
                        workload.last_reconciled_unix_ms = crate::profiling::now_unix_ms();
                        workload.served_tokens = workload
                            .served_tokens
                            .saturating_add(result.generated_tokens);
                        workload.outcome = Some(WorkloadOutcome {
                            session_id: result.session_id.clone(),
                            state,
                            generated_tokens: result.generated_tokens,
                            completed: result.completed,
                            failed: result.failed,
                            ledger_active_bytes: result.ledger_active_bytes,
                            sequences_remaining: result.sequences_remaining,
                            detail: result.detail.clone(),
                        });
                        let attempt = workload.attempts.saturating_add(1);
                        let result_id = format!("{workload_id}:result:attempt-{attempt}");
                        workload.provenance = Some(OutputProvenance {
                            result_id,
                            attempt,
                            generated_tokens: result.generated_tokens,
                            committed_tokens: result.generated_tokens,
                            persisted_tokens: result.generated_tokens,
                            exposed_tokens: 0,
                            acknowledged_tokens: 0,
                            output_state: OutputState::Persisted,
                            text_persisted: false,
                            parent_result_id: workload.parent_result_id.clone(),
                        });
                        workload.recovery_required = leak;
                        if leak {
                            self.snapshot
                                .pending_recovery
                                .push(workload_id.clone());
                        }
                    }
                    let kind = if state == WorkloadState::Completed {
                        JournalKind::WorkloadCompleted
                    } else if state == WorkloadState::RecoveryRequired {
                        JournalKind::WorkloadRecoveryRequired
                    } else {
                        JournalKind::WorkloadFailed
                    };
                    let record = self.journal.append(
                        &self.snapshot.supervisor_id,
                        kind,
                        Some(workload_id.clone()),
                        result.session_id.clone(),
                        None,
                        Some(state.label().to_string()),
                        Some(result.detail.clone()),
                    )?;
                    self.snapshot.sequence = record.sequence;
                    hook("after-completion");
                    if let Some(mut operation) = streaming_operation.take() {
                        let terminal = if state == WorkloadState::Completed {
                            super::operations::GlobalOperationState::Completed
                        } else {
                            super::operations::GlobalOperationState::Failed
                        };
                        operation.transition(
                            terminal,
                            self.journal.last_sequence().saturating_add(1),
                            Some(super::unified::SupervisionVerdict::Admit),
                            Some("supervisor.streaming".to_string()),
                            Some(result.detail.clone()),
                        )?;
                        let kind = if terminal
                            == super::operations::GlobalOperationState::Completed
                        {
                            JournalKind::OperationCompleted
                        } else {
                            JournalKind::OperationFailed
                        };
                        let record = self.journal.append(
                            &self.snapshot.supervisor_id,
                            kind,
                            Some(workload_id.clone()),
                            None,
                            Some(operation.operation_id.clone()),
                            Some(terminal.label().to_string()),
                            Some(serde_json::to_string(&operation).map_err(|error| error.to_string())?),
                        )?;
                        self.snapshot.sequence = record.sequence;
                    }
                    if state == WorkloadState::Completed {
                        completed.push(workload_id);
                    } else {
                        failed.push(workload_id);
                    }
                }
                Err((error, timed_out)) => {
                    if let Some(workload) = self
                        .snapshot
                        .workloads
                        .iter_mut()
                        .find(|workload| workload.workload_id == workload_id)
                    {
                        if timed_out {
                            workload.state = WorkloadState::RecoveryRequired;
                            workload.recovery_required = true;
                            if !self
                                .snapshot
                                .pending_recovery
                                .iter()
                                .any(|id| id == &workload.workload_id)
                            {
                                self.snapshot.pending_recovery.push(workload.workload_id.clone());
                            }
                        } else {
                            workload.state = WorkloadState::Failed;
                        }
                        workload.error = Some(error.clone());
                        workload.completed_at_unix_ms = crate::profiling::now_unix_ms();
                        workload.last_reconciled_unix_ms = crate::profiling::now_unix_ms();
                    }
                    let (kind, outcome, detail) = if timed_out {
                        (
                            JournalKind::WorkloadRecoveryRequired,
                            "recovery-required".to_string(),
                            error.clone(),
                        )
                    } else {
                        (
                            JournalKind::WorkloadFailed,
                            "failed".to_string(),
                            error.clone(),
                        )
                    };
                    let record = self.journal.append(
                        &self.snapshot.supervisor_id,
                        kind,
                        Some(workload_id.clone()),
                        None,
                        None,
                        Some(outcome),
                        Some(detail),
                    )?;
                    self.snapshot.sequence = record.sequence;
                    hook("after-completion");
                    if let Some(mut operation) = streaming_operation.take() {
                        operation.transition(
                            super::operations::GlobalOperationState::Failed,
                            self.journal.last_sequence().saturating_add(1),
                            Some(super::unified::SupervisionVerdict::Admit),
                            Some("supervisor.streaming".to_string()),
                            Some(error.clone()),
                        )?;
                        let record = self.journal.append(
                            &self.snapshot.supervisor_id,
                            JournalKind::OperationFailed,
                            Some(workload_id.clone()),
                            None,
                            Some(operation.operation_id.clone()),
                            Some("failed".to_string()),
                            Some(serde_json::to_string(&operation).map_err(|error| error.to_string())?),
                        )?;
                        self.snapshot.sequence = record.sequence;
                    }
                    if timed_out {
                        deadline_exceeded = true;
                    } else {
                        failed.push(workload_id);
                    }
                }
            }
        }
        Ok(AdmittedExecutionOutcome {
            completed,
            failed,
            deadline_exceeded,
        })
    }

    fn persist(&mut self) -> Result<(), String> {
        save_snapshot(&self.snapshot_path, &self.snapshot)?;
        let safe_sequence = self.snapshot.sequence.saturating_sub(64);
        self.journal
            .compact_if_needed(safe_sequence)
            .map_err(|error| error.to_string())?;
        Ok(())
    }

    pub fn authorize_recovery(
        &mut self,
        workload_id: &str,
        mode: RecoveryMode,
        authorization: &str,
    ) -> Result<RecoveryAuthorization, String> {
        let workload = self
            .snapshot
            .workloads
            .iter()
            .find(|workload| workload.workload_id == workload_id)
            .cloned()
            .ok_or_else(|| format!("supervised workload {workload_id} not found"))?;
        if workload.state != WorkloadState::RecoveryRequired && mode != RecoveryMode::Inspect {
            return Err(format!(
                "workload {workload_id} is not in recovery-required state ({})",
                workload.state.label()
            ));
        }
        let mut operation_record: Option<super::operations::GlobalOperationRecord> = None;
        if mode != RecoveryMode::Inspect {
            let kind = match mode {
                RecoveryMode::RestartFromBeginning => {
                    super::unified::GlobalOperationKind::RecoveryRestart
                }
                RecoveryMode::Abandon => super::unified::GlobalOperationKind::RecoveryAbandon,
                RecoveryMode::RequireIntervention => {
                    super::unified::GlobalOperationKind::RecoveryIntervene
                }
                RecoveryMode::Resume => super::unified::GlobalOperationKind::RecoveryResume,
                RecoveryMode::Inspect => unreachable!(),
            };
            let used_host = self
                .snapshot
                .workloads
                .iter()
                .filter(|workload| {
                    matches!(
                        workload.state,
                        WorkloadState::Admitted | WorkloadState::Running
                    )
                })
                .map(|workload| workload.estimated_host_bytes)
                .fold(0u64, u64::saturating_add);
            let used_vram = self
                .snapshot
                .workloads
                .iter()
                .filter(|workload| {
                    matches!(
                        workload.state,
                        WorkloadState::Admitted | WorkloadState::Running
                    )
                })
                .map(|workload| workload.estimated_vram_bytes)
                .fold(0u64, u64::saturating_add);
            let proposal = super::unified::GlobalOperationProposal {
                operation_id: format!(
                    "{workload_id}:recovery:{}:attempt-{}",
                    mode.label(),
                    workload.attempts.saturating_add(1)
                ),
                workload_id: workload_id.to_string(),
                kind,
                authorized: !authorization.trim().is_empty(),
                reversible: mode != RecoveryMode::Abandon,
                estimated_host_bytes: workload.estimated_host_bytes,
                estimated_vram_bytes: workload.estimated_vram_bytes,
            };
            let snapshot = super::unified::GlobalOperationSnapshot {
                safe_boundary: true,
                rollback_pending: false,
                journal_degraded: self.journal.health().degraded(),
                workload_in_recovery: workload.state == WorkloadState::RecoveryRequired,
                host_budget_bytes: self.snapshot.policy.host_budget_bytes,
                host_used_bytes: used_host,
                vram_budget_bytes: self.snapshot.policy.vram_budget_bytes,
                vram_used_bytes: used_vram,
                decode_active: self
                    .snapshot
                    .workloads
                    .iter()
                    .filter(|workload| workload.state == WorkloadState::Running)
                    .count(),
                decode_latency_ok: true,
                streaming_active: self.snapshot.workloads.iter().any(|workload| {
                    workload.state == WorkloadState::Running
                        && workload
                            .execution
                            .as_ref()
                            .map(|execution| execution.execution_kind == "streaming-overlap")
                            .unwrap_or(false)
                }),
            };
            let planner = super::unified::UnifiedPlanner::new(
                super::residency::CapabilityMatrix::pinned(),
            );
            let proposal_sequence = self.journal.last_sequence().saturating_add(1);
            let mut operation = super::operations::GlobalOperationRecord::proposal(
                proposal.operation_id.clone(),
                format!("{workload_id}:recovery-proposal"),
                workload_id.to_string(),
                proposal.kind,
                "supervisor.recovery",
                proposal_sequence,
                None,
            );
            operation.authorization = Some(authorization.to_string());
            let record = self.journal.append(
                &self.snapshot.supervisor_id,
                JournalKind::OperationProposed,
                Some(workload_id.to_string()),
                None,
                Some(proposal.operation_id.clone()),
                Some(operation.state.label().to_string()),
                Some(serde_json::to_string(&operation).map_err(|error| error.to_string())?),
            )?;
            self.snapshot.sequence = record.sequence;
            let arbitration = planner.arbitrate_global_operation(&proposal, &snapshot);
            let decision_state = super::operations::verdict_state(arbitration.verdict);
            let decision_sequence = self.journal.last_sequence().saturating_add(1);
            operation.transition(
                decision_state,
                decision_sequence,
                Some(arbitration.verdict),
                Some(authorization.to_string()),
                Some(arbitration.reason.clone()),
            )?;
            let record = self.journal.append(
                &self.snapshot.supervisor_id,
                JournalKind::OperationArbitrated,
                Some(workload_id.to_string()),
                None,
                Some(arbitration.arbitration_id.clone()),
                Some(arbitration.verdict.label().to_string()),
                Some(serde_json::to_string(&operation).map_err(|error| error.to_string())?),
            )?;
            self.snapshot.sequence = record.sequence;
            if arbitration.verdict != super::unified::SupervisionVerdict::Admit {
                return Err(format!(
                    "GEP rejected recovery operation: {}",
                    arbitration.reason
                ));
            }
            let authorized_sequence = self.journal.last_sequence().saturating_add(1);
            operation.transition(
                super::operations::GlobalOperationState::Authorized,
                authorized_sequence,
                Some(super::unified::SupervisionVerdict::Admit),
                Some(authorization.to_string()),
                Some("GEP selected and controller authorized".to_string()),
            )?;
            let record = self.journal.append(
                &self.snapshot.supervisor_id,
                JournalKind::OperationAuthorized,
                Some(workload_id.to_string()),
                None,
                Some(operation.operation_id.clone()),
                Some(operation.state.label().to_string()),
                Some(serde_json::to_string(&operation).map_err(|error| error.to_string())?),
            )?;
            self.snapshot.sequence = record.sequence;
            operation_record = Some(operation);
        }
        let mut result = RecoveryAuthorization {
            workload_id: workload_id.to_string(),
            mode,
            authorization: authorization.to_string(),
            attempts: workload.attempts,
            operation_id: workload.operation_id.clone(),
            parent_operation_id: workload.parent_operation_id.clone(),
            applied: false,
            reason: String::new(),
        };
        if mode == RecoveryMode::Inspect {
            result.reason = "inspection only; no state changed".to_string();
            return Ok(result);
        }
        if mode == RecoveryMode::Resume {
            return Err(
                "resume is unsupported: no durable native checkpoint (token history, RNG, KV and session state) exists"
                    .to_string(),
            );
        }
        let exposed = workload.output_exposed
            || workload
                .provenance
                .as_ref()
                .map(|provenance| provenance.exposed_tokens > 0)
                .unwrap_or(false);
        if mode == RecoveryMode::RestartFromBeginning && exposed {
            return Err("cannot restart: output was already exposed".to_string());
        }
        let now = crate::profiling::now_unix_ms();
        if let Some(workload) = self
            .snapshot
            .workloads
            .iter_mut()
            .find(|workload| workload.workload_id == workload_id)
        {
            match mode {
                RecoveryMode::RestartFromBeginning => {
                    workload.attempts = workload.attempts.saturating_add(1);
                    workload.parent_operation_id = workload.operation_id.clone();
                    workload.operation_id =
                        Some(format!("{workload_id}:attempt-{}", workload.attempts + 1));
                    workload.parent_result_id = workload
                        .provenance
                        .as_ref()
                        .map(|provenance| provenance.result_id.clone())
                        .or_else(|| workload.parent_result_id.clone());
                    workload.provenance = None;
                    workload.state = WorkloadState::Registered;
                    workload.recovery_required = false;
                    workload.output_exposed = false;
                    workload.recovery_decision = Some(format!(
                        "restart-from-beginning authorized by {authorization}"
                    ));
                    result.attempts = workload.attempts;
                    result.operation_id = workload.operation_id.clone();
                    result.parent_operation_id = workload.parent_operation_id.clone();
                    result.reason =
                        "workload reset to registered for a new logical attempt".to_string();
                }
                RecoveryMode::Abandon => {
                    workload.state = WorkloadState::Cancelled;
                    workload.recovery_required = false;
                    workload.recovery_decision =
                        Some(format!("abandon authorized by {authorization}"));
                    result.reason = "workload abandoned".to_string();
                }
                RecoveryMode::RequireIntervention => {
                    workload.recovery_decision =
                        Some(format!("manual intervention required by {authorization}"));
                    result.reason = "manual intervention required".to_string();
                }
                RecoveryMode::Inspect | RecoveryMode::Resume => {}
            }
        }
        self.snapshot
            .pending_recovery
            .retain(|id| id != workload_id);
        if self.snapshot.pending_recovery.is_empty()
            && self.snapshot.state == SupervisorState::RecoveryRequired
        {
            self.snapshot.state = SupervisorState::Active;
        }
        let record = self.journal.append(
            &self.snapshot.supervisor_id,
            JournalKind::WorkloadRecoveryAuthorized,
            Some(workload_id.to_string()),
            None,
            None,
            Some(mode.label().to_string()),
            Some(format!(
                "authorization={authorization} attempts={} operation_id={:?}",
                result.attempts, result.operation_id
            )),
        )?;
        self.snapshot.sequence = record.sequence;
        result.applied = true;
        result.reason = format!("{} at {:?}", result.reason, now);
        if let Some(mut operation) = operation_record {
            let completion_sequence = self.journal.last_sequence().saturating_add(1);
            operation.transition(
                super::operations::GlobalOperationState::Completed,
                completion_sequence,
                Some(super::unified::SupervisionVerdict::Admit),
                Some(authorization.to_string()),
                Some(result.reason.clone()),
            )?;
            let record = self.journal.append(
                &self.snapshot.supervisor_id,
                JournalKind::OperationCompleted,
                Some(workload_id.to_string()),
                None,
                Some(operation.operation_id.clone()),
                Some(operation.state.label().to_string()),
                Some(serde_json::to_string(&operation).map_err(|error| error.to_string())?),
            )?;
            self.snapshot.sequence = record.sequence;
        }
        self.persist()?;
        Ok(result)
    }

    #[cfg(test)]
    fn snapshot_mut(&mut self) -> &mut SupervisorSnapshot {
        &mut self.snapshot
    }

    pub fn release_lock_with_hook(&mut self, hook: &mut dyn FnMut(&str)) {
        if let Some(mut lock) = self._lock.take() {
            lock.release_with_hook(hook);
        }
    }

    pub fn journal_heartbeat_with_hook(
        &mut self,
        hook: &mut dyn FnMut(&str),
    ) -> Result<(), String> {
        self.snapshot.last_heartbeat_unix_ms = crate::profiling::now_unix_ms();
        let record = self.journal.append_with_hook(
            &self.snapshot.supervisor_id,
            JournalKind::SupervisorHeartbeat,
            None,
            None,
            None,
            Some(self.snapshot.state.label().to_string()),
            Some("fault-injection heartbeat".to_string()),
            hook,
        )?;
        self.snapshot.sequence = record.sequence;
        Ok(())
    }

    pub fn compact_journal_with_hook(
        &mut self,
        safe_sequence: u64,
        hook: &mut dyn FnMut(&str),
    ) -> Result<usize, String> {
        let dropped = self.journal.compact_to_with_hook(safe_sequence, hook)?;
        self.persist()?;
        Ok(dropped)
    }

    pub fn record_output_exposure(
        &mut self,
        workload_id: &str,
        tokens: u64,
    ) -> Result<OutputProvenance, String> {
        if tokens == 0 {
            return Err("exposure token count must be positive".to_string());
        }
        let workload = self
            .snapshot
            .workloads
            .iter_mut()
            .find(|workload| workload.workload_id == workload_id)
            .ok_or_else(|| format!("supervised workload {workload_id} not found"))?;
        let provenance = workload
            .provenance
            .as_mut()
            .ok_or_else(|| format!("workload {workload_id} has no durable output provenance"))?;
        if provenance
            .exposed_tokens
            .saturating_add(tokens)
            > provenance.persisted_tokens
        {
            return Err(format!(
                "exposure {tokens} exceeds persisted output {} for {workload_id}",
                provenance.persisted_tokens
            ));
        }
        provenance.exposed_tokens = provenance.exposed_tokens.saturating_add(tokens);
        provenance.output_state = OutputState::Exposed;
        workload.output_exposed = true;
        let provenance = provenance.clone();
        let record = self.journal.append(
            &self.snapshot.supervisor_id,
            JournalKind::OutputExposed,
            Some(workload_id.to_string()),
            None,
            None,
            Some(provenance.output_state.label().to_string()),
            Some(format!(
                "result_id={} exposed_tokens={} persisted_tokens={}",
                provenance.result_id, provenance.exposed_tokens, provenance.persisted_tokens
            )),
        )?;
        self.snapshot.sequence = record.sequence;
        self.persist()?;
        Ok(provenance)
    }

    pub fn acknowledge_output(
        &mut self,
        workload_id: &str,
    ) -> Result<OutputProvenance, String> {
        let workload = self
            .snapshot
            .workloads
            .iter_mut()
            .find(|workload| workload.workload_id == workload_id)
            .ok_or_else(|| format!("supervised workload {workload_id} not found"))?;
        let provenance = workload
            .provenance
            .as_mut()
            .ok_or_else(|| format!("workload {workload_id} has no durable output provenance"))?;
        if provenance.exposed_tokens == 0 {
            return Err(format!(
                "workload {workload_id} has no exposed output to acknowledge"
            ));
        }
        provenance.acknowledged_tokens = provenance.exposed_tokens;
        provenance.output_state = OutputState::Acknowledged;
        let provenance = provenance.clone();
        let record = self.journal.append(
            &self.snapshot.supervisor_id,
            JournalKind::OutputAcknowledged,
            Some(workload_id.to_string()),
            None,
            None,
            Some(provenance.output_state.label().to_string()),
            Some(format!(
                "result_id={} acknowledged_tokens={}",
                provenance.result_id, provenance.acknowledged_tokens
            )),
        )?;
        self.snapshot.sequence = record.sequence;
        self.persist()?;
        Ok(provenance)
    }

    pub fn health(&self, journal_health: &JournalHealth) -> SupervisorHealthReport {
        supervisor_health(&self.snapshot, journal_health)
    }

    pub fn adopt_initial_configuration(&mut self, version: u64) -> Result<(), String> {
        if version == 0 {
            return Err("initial configuration version must be positive".to_string());
        }
        if self.snapshot.configuration_version != 0
            && self.snapshot.configuration_version != version
        {
            return Err("supervisor already has a different configuration version".to_string());
        }
        if self.snapshot.configuration_version == version {
            return Ok(());
        }
        self.snapshot.configuration_version = version;
        let operation_id = format!("initial-config-v{version}");
        let mut operation = super::operations::GlobalOperationRecord::proposal(
            operation_id.clone(),
            format!("initial-config-v{version}:proposal"),
            "runtime-config",
            super::unified::GlobalOperationKind::SessionTransition,
            "supervisor.transition",
            self.journal.last_sequence().saturating_add(1),
            None,
        );
        operation.authorization = Some("initial".to_string());
        let record = self.journal.append(
            &self.snapshot.supervisor_id,
            JournalKind::OperationProposed,
            Some("runtime-config".to_string()),
            None,
            Some(operation_id.clone()),
            Some("proposed".to_string()),
            Some(serde_json::to_string(&operation).map_err(|error| error.to_string())?),
        )?;
        self.snapshot.sequence = record.sequence;
        for (kind, state, verdict) in [
            (JournalKind::OperationArbitrated, super::operations::GlobalOperationState::Selected, super::unified::SupervisionVerdict::Admit),
            (JournalKind::OperationAuthorized, super::operations::GlobalOperationState::Authorized, super::unified::SupervisionVerdict::Admit),
        ] {
            operation.transition(state, self.journal.last_sequence().saturating_add(1), Some(verdict), Some("initial".to_string()), Some(format!("initial configuration version {version}"))).map_err(|error| error.to_string())?;
            let record = self.journal.append(&self.snapshot.supervisor_id, kind, Some("runtime-config".to_string()), None, Some(operation_id.clone()), Some(operation.state.label().to_string()), Some(serde_json::to_string(&operation).map_err(|error| error.to_string())?))?;
            self.snapshot.sequence = record.sequence;
        }
        operation.transition(super::operations::GlobalOperationState::Completed, self.journal.last_sequence().saturating_add(1), Some(super::unified::SupervisionVerdict::Admit), Some("initial".to_string()), Some(format!("initial configuration version {version} applied_version={version}"))).map_err(|error| error.to_string())?;
        let record = self.journal.append(
            &self.snapshot.supervisor_id,
            JournalKind::OperationCompleted,
            Some("runtime-config".to_string()),
            None,
            Some(operation_id.clone()),
            Some("initial".to_string()),
            Some(serde_json::to_string(&operation).map_err(|error| error.to_string())?),
        )?;
        self.snapshot.sequence = record.sequence;
        self.persist()
    }

    pub fn pause_admission(&mut self) -> Result<(), String> {
        if self.snapshot.admission_paused {
            return Ok(());
        }
        self.snapshot.admission_paused = true;
        self.snapshot.transition_phase = "draining".to_string();
        let record = self.journal.append(
            &self.snapshot.supervisor_id,
            JournalKind::AdmissionPaused,
            None,
            None,
            None,
            Some("paused".to_string()),
            Some("session transition admission pause".to_string()),
        )?;
        self.snapshot.sequence = record.sequence;
        self.persist()
    }

    pub fn resume_admission(&mut self) -> Result<(), String> {
        if !self.snapshot.admission_paused {
            return Err("admission is not paused".to_string());
        }
        self.snapshot.admission_paused = false;
        self.snapshot.transition_phase = "idle".to_string();
        let record = self.journal.append(
            &self.snapshot.supervisor_id,
            JournalKind::AdmissionResumed,
            None,
            None,
            None,
            Some("resumed".to_string()),
            Some("session transition admission resume".to_string()),
        )?;
        self.snapshot.sequence = record.sequence;
        self.persist()
    }

    pub fn admit_existing_for_drain(&mut self) -> Result<SupervisorTick, String> {
        let paused = self.snapshot.admission_paused;
        self.snapshot.admission_paused = false;
        let result = self.tick(None);
        self.snapshot.admission_paused = paused;
        if result.is_ok() {
            self.persist()?;
        }
        result
    }

    pub fn unresolved_workloads(&self) -> Vec<String> {
        self.snapshot
            .workloads
            .iter()
            .filter(|workload| !workload.state.terminal())
            .map(|workload| workload.workload_id.clone())
            .collect()
    }

    pub fn commit_session_transition(
        &mut self,
        target_config: &super::adaptation::VersionedAdaptationConfig,
        new_session_id: &str,
    ) -> Result<(), String> {
        if !self.snapshot.admission_paused {
            return Err("session transition requires paused admission".to_string());
        }
        let unresolved = self.unresolved_workloads();
        if !unresolved.is_empty() {
            return Err(format!(
                "cannot commit session transition with unresolved workloads: {unresolved:?}"
            ));
        }
        if target_config.version <= self.snapshot.configuration_version {
            return Err("target configuration version must advance".to_string());
        }
        if new_session_id.trim().is_empty() {
            return Err("new session id is empty".to_string());
        }
        let old_session = self.snapshot.active_session_id.clone();
        let operation_id = format!("{old_session}->{new_session_id}:transition");
        let mut operation = super::operations::GlobalOperationRecord::proposal(
            operation_id.clone(),
            format!("{new_session_id}:transition-proposal"),
            "runtime-config",
            super::unified::GlobalOperationKind::SessionTransition,
            "supervisor.transition",
            self.journal.last_sequence().saturating_add(1),
            None,
        );
        operation.authorization = Some("session-transition".to_string());
        let record = self.journal.append(
            &self.snapshot.supervisor_id,
            JournalKind::OperationProposed,
            Some("runtime-config".to_string()),
            None,
            Some(operation_id.clone()),
            Some("proposed".to_string()),
            Some(serde_json::to_string(&operation).map_err(|error| error.to_string())?),
        )?;
        self.snapshot.sequence = record.sequence;
        for (kind, state, verdict) in [
            (
                JournalKind::OperationArbitrated,
                super::operations::GlobalOperationState::Selected,
                super::unified::SupervisionVerdict::Admit,
            ),
            (
                JournalKind::OperationAuthorized,
                super::operations::GlobalOperationState::Authorized,
                super::unified::SupervisionVerdict::Admit,
            ),
        ] {
            operation
                .transition(
                    state,
                    self.journal.last_sequence().saturating_add(1),
                    Some(verdict),
                    Some("session-transition".to_string()),
                    Some(format!(
                        "target_version={} new_session={new_session_id}",
                        target_config.version
                    )),
                )
                .map_err(|error| error.to_string())?;
            let record = self.journal.append(
                &self.snapshot.supervisor_id,
                kind,
                Some("runtime-config".to_string()),
                None,
                Some(operation_id.clone()),
                Some(operation.state.label().to_string()),
                Some(serde_json::to_string(&operation).map_err(|error| error.to_string())?),
            )?;
            self.snapshot.sequence = record.sequence;
        }
        let record = self.journal.append(
            &self.snapshot.supervisor_id,
            JournalKind::SessionTransitionStarted,
            None,
            None,
            Some(new_session_id.to_string()),
            Some("transition".to_string()),
            Some(format!(
                "old_session={old_session} new_session={new_session_id} old_version={} new_version={}",
                self.snapshot.configuration_version, target_config.version
            )),
        )?;
        self.snapshot.sequence = record.sequence;
        self.snapshot.active_session_id = new_session_id.to_string();
        self.snapshot.session_generation = self.snapshot.session_generation.saturating_add(1);
        self.snapshot.configuration_version = target_config.version;
        self.snapshot.transition_phase = "committed".to_string();
        let record = self.journal.append(
            &self.snapshot.supervisor_id,
            JournalKind::SessionTransitionCompleted,
            None,
            None,
            Some(new_session_id.to_string()),
            Some("committed".to_string()),
            Some(format!(
                "session_generation={} configuration_version={}",
                self.snapshot.session_generation, self.snapshot.configuration_version
            )),
        )?;
        self.snapshot.sequence = record.sequence;
        operation
            .transition(
                super::operations::GlobalOperationState::Completed,
                self.journal.last_sequence().saturating_add(1),
                Some(super::unified::SupervisionVerdict::Admit),
                Some("session-transition".to_string()),
                Some(format!(
                    "session_generation={} configuration_version={} applied_version={}",
                    self.snapshot.session_generation,
                    self.snapshot.configuration_version,
                    target_config.version
                )),
            )
            .map_err(|error| error.to_string())?;
        let record = self.journal.append(
            &self.snapshot.supervisor_id,
            JournalKind::OperationCompleted,
            Some("runtime-config".to_string()),
            None,
            Some(operation_id.clone()),
            Some("completed".to_string()),
            Some(serde_json::to_string(&operation).map_err(|error| error.to_string())?),
        )?;
        self.snapshot.sequence = record.sequence;
        self.persist()
    }

    pub fn shutdown(&mut self, graceful: bool) -> Result<ShutdownReport, String> {
        let options = ShutdownOptions {
            graceful,
            ..ShutdownOptions::default()
        };
        self.shutdown_with_options(options, None)
    }

    pub fn shutdown_with_options(
        &mut self,
        options: ShutdownOptions,
        executor: Option<&mut dyn WorkloadExecutor>,
    ) -> Result<ShutdownReport, String> {
        self.shutdown_with_options_and_hook(options, executor, &mut |_| {})
    }

    pub fn shutdown_with_options_and_hook(
        &mut self,
        options: ShutdownOptions,
        mut executor: Option<&mut dyn WorkloadExecutor>,
        hook: &mut dyn FnMut(&str),
    ) -> Result<ShutdownReport, String> {
        options.validate()?;
        let requested_at_unix_ms = crate::profiling::now_unix_ms().unwrap_or(0);
        if options.graceful && options.drain_admitted && executor.is_none() {
            return Err("graceful shutdown drain requires a workload executor".to_string());
        }
        if self.snapshot.state == SupervisorState::Stopped {
            if self.snapshot.clean_shutdown
                && (!self.snapshot.pending_recovery.is_empty()
                    || self.snapshot.workloads.iter().any(|workload| {
                        matches!(
                            workload.state,
                            WorkloadState::Admitted
                                | WorkloadState::Running
                                | WorkloadState::RecoveryRequired
                        )
                    }))
            {
                return Err(
                    "persisted stopped snapshot violates clean-shutdown invariants".to_string(),
                );
            }
            if let Some(mut report) = self.snapshot.last_shutdown.clone() {
                report.already_stopped = true;
                return Ok(report);
            }
            return Ok(self.synthesize_shutdown_report(options, requested_at_unix_ms));
        }
        let entered_state = self.snapshot.state;
        let entered_unhealthy = !matches!(
            entered_state,
            SupervisorState::Active | SupervisorState::Idle | SupervisorState::ShuttingDown
        );
        if entered_state != SupervisorState::ShuttingDown
            && !entered_state.can_transition_to(SupervisorState::ShuttingDown)
        {
            return Err(format!(
                "supervisor cannot shut down from {}",
                entered_state.label()
            ));
        }

        let active_at_entry: Vec<String> = self
            .snapshot
            .workloads
            .iter()
            .filter(|workload| {
                matches!(
                    workload.state,
                    WorkloadState::Admitted | WorkloadState::Running
                )
            })
            .map(|workload| workload.workload_id.clone())
            .collect();
        self.snapshot.state = SupervisorState::ShuttingDown;
        self.snapshot.clean_shutdown = false;
        self.persist()?;
        hook("shutdown-before-drain");

        let mut reasons: Vec<String> = Vec::new();
        let push_reason = |reasons: &mut Vec<String>, reason: String| {
            if !reasons.contains(&reason) {
                reasons.push(reason);
            }
        };

        // Drain active work from durable terminal records before deciding a
        // workload needs recovery. This covers the crash window between a
        // durable completion record and the next snapshot write.
        let workload_ids: Vec<String> = self
            .snapshot
            .workloads
            .iter()
            .filter(|workload| {
                matches!(
                    workload.state,
                    WorkloadState::Running | WorkloadState::Admitted
                )
            })
            .map(|workload| workload.workload_id.clone())
            .collect();
        for workload_id in workload_ids {
            if let Some((state, outcome, sequence)) = terminal_from_journal(
                self.journal.records(),
                &workload_id,
                self.snapshot.sequence,
            ) {
                if let Some(workload) = self
                    .snapshot
                    .workloads
                    .iter_mut()
                    .find(|workload| workload.workload_id == workload_id)
                {
                    workload.state = state;
                    workload.recovery_required = false;
                    workload.completed_at_unix_ms = crate::profiling::now_unix_ms();
                    workload.last_reconciled_unix_ms = crate::profiling::now_unix_ms();
                    if let Some(outcome) = outcome {
                        workload.error = None;
                        workload.outcome = Some(WorkloadOutcome {
                            session_id: None,
                            state,
                            generated_tokens: 0,
                            completed: 0,
                            failed: 0,
                            ledger_active_bytes: 0,
                            sequences_remaining: 0,
                            detail: outcome,
                        });
                    }
                }
                self.snapshot.sequence = self.snapshot.sequence.max(sequence);
            }
        }

        let unresolved_running_ids: Vec<String> = self
            .snapshot
            .workloads
            .iter()
            .filter(|workload| workload.state == WorkloadState::Running)
            .map(|workload| workload.workload_id.clone())
            .collect();
        let had_unresolved_running = !unresolved_running_ids.is_empty();
        for workload_id in unresolved_running_ids {
            self.mark_workload_recovery_required(
                &workload_id,
                "shutdown observed an in-flight running workload with no terminal record; unknown outcome is not replayed",
                hook,
            )?;
        }

        let mut requeued_ids: Vec<String> = Vec::new();
        let admitted_ids: Vec<String> = self
            .snapshot
            .workloads
            .iter()
            .filter(|workload| workload.state == WorkloadState::Admitted)
            .map(|workload| workload.workload_id.clone())
            .collect();
        let mut deadline_exceeded = false;
        let mut drain_admitted_attempted = false;
        if !admitted_ids.is_empty() {
            if options.graceful && options.drain_admitted {
                let Some(executor_ref) = executor.as_deref_mut() else {
                    return Err("graceful shutdown drain requires a workload executor".to_string());
                };
                drain_admitted_attempted = true;
                let deadline = Instant::now()
                    .checked_add(Duration::from_millis(options.drain_timeout_ms))
                    .ok_or_else(|| "shutdown drain deadline overflow".to_string())?;
                let outcome = self.execute_admitted_workloads(
                    admitted_ids.clone(),
                    executor_ref,
                    Some(deadline),
                    hook,
                )?;
                deadline_exceeded = outcome.deadline_exceeded;
            } else {
                // Admitted work has no durable execution intent/native start.
                // Safe shutdown returns it to the registered queue rather than
                // claiming it ran or manufacturing recovery-required work.
                for workload_id in admitted_ids {
                    if let Some(workload) = self
                        .snapshot
                        .workloads
                        .iter_mut()
                        .find(|workload| workload.workload_id == workload_id)
                    {
                        workload.state = WorkloadState::Registered;
                    }
                    requeued_ids.push(workload_id);
                }
            }
        }
        hook("shutdown-after-drain");

        let child_processes = if had_unresolved_running && executor.is_none() {
            ChildProcessSummary::unavailable(
                "no executor attached; ownership/reaping of previously in-flight child processes cannot be verified",
            )
        } else if let Some(executor_ref) = executor.as_deref_mut() {
            match executor_ref.child_process_cleanup() {
                Ok(cleanup) => {
                    let summary = ChildProcessSummary::from_cleanup(&cleanup);
                    if had_unresolved_running {
                        ChildProcessSummary::unavailable(format!(
                            "pre-existing running workload had no tracked child handle; executor reported {} owned/{} reaped/{} outstanding ({})",
                            cleanup.owned, cleanup.reaped, cleanup.outstanding, cleanup.detail
                        ))
                    } else {
                        summary
                    }
                }
                Err(error) => {
                    push_reason(
                        &mut reasons,
                        format!("child process cleanup failed: {error}"),
                    );
                    ChildProcessSummary::unavailable(format!(
                        "child process cleanup failed: {error}"
                    ))
                }
            }
        } else if had_unresolved_running {
            ChildProcessSummary::unavailable(
                "no executor attached; previously in-flight child process state is unknown",
            )
        } else {
            ChildProcessSummary::none_owned_persisted(
                "persisted supervisor state owns no child processes",
            )
        };
        if !child_processes.all_reaped() {
            push_reason(
                &mut reasons,
                format!(
                    "child process state is not cleanly reaped: {} ({})",
                    child_processes.state, child_processes.detail
                ),
            );
        }
        if had_unresolved_running {
            push_reason(
                &mut reasons,
                "in-flight running workloads were classified recovery-required without replay".to_string(),
            );
        }
        if deadline_exceeded {
            push_reason(
                &mut reasons,
                format!(
                    "shutdown drain deadline of {} ms expired; remaining work is recovery-required",
                    options.drain_timeout_ms
                ),
            );
        }
        if !options.graceful {
            push_reason(
                &mut reasons,
                "non-graceful shutdown requested; active work is not drained".to_string(),
            );
        }
        if entered_unhealthy {
            push_reason(
                &mut reasons,
                format!(
                    "supervisor entered shutdown from unhealthy state {}",
                    entered_state.label()
                ),
            );
        }
        let final_journal_health = self.journal.health();
        if final_journal_health.degraded() {
            push_reason(
                &mut reasons,
                format!(
                    "journal is degraded: corrupt={} trailing_incomplete={} duplicate={} out_of_order={}",
                    final_journal_health.corrupt_records,
                    final_journal_health.trailing_incomplete,
                    final_journal_health.duplicate_records,
                    final_journal_health.out_of_order_records
                ),
            );
        }

        let pending_recovery = self.snapshot.pending_recovery.clone();
        if !pending_recovery.is_empty() {
            push_reason(
                &mut reasons,
                format!("pending recovery remains: {pending_recovery:?}"),
            );
        }

        let mut drained_workloads = Vec::new();
        let mut recovery_required_workloads = Vec::new();
        let mut requeued_workloads = Vec::new();
        let mut unresolved_workloads = Vec::new();
        let mut active_unresolved_workloads = Vec::new();
        let mut queued_workloads = Vec::new();
        for workload in &self.snapshot.workloads {
            if !workload.state.terminal() {
                unresolved_workloads.push(workload.workload_id.clone());
            }
            match workload.state {
                WorkloadState::Admitted
                | WorkloadState::Running
                | WorkloadState::RecoveryRequired => {
                    active_unresolved_workloads.push(workload.workload_id.clone());
                    if workload.state == WorkloadState::RecoveryRequired {
                        recovery_required_workloads.push(workload.workload_id.clone());
                    }
                }
                WorkloadState::Registered | WorkloadState::Deferred => {
                    queued_workloads.push(workload.workload_id.clone());
                }
                _ => {}
            }
            if active_at_entry.contains(&workload.workload_id) {
                if requeued_ids.contains(&workload.workload_id) {
                    requeued_workloads.push(workload.workload_id.clone());
                } else if workload.state == WorkloadState::RecoveryRequired {
                    // already reported above
                } else if workload.state.terminal() {
                    drained_workloads.push(workload.workload_id.clone());
                }
            }
        }
        for workload_id in requeued_ids {
            if !requeued_workloads.contains(&workload_id) {
                requeued_workloads.push(workload_id);
            }
        }

        let mut ledger_active_bytes = 0u64;
        let mut sequences_remaining = 0u64;
        let mut observation_complete = true;
        let mut residue_detected = false;
        for workload in &self.snapshot.workloads {
            let active = matches!(
                workload.state,
                WorkloadState::Admitted | WorkloadState::Running | WorkloadState::RecoveryRequired
            );
            let terminal_requires_outcome = matches!(
                workload.state,
                WorkloadState::Completed
                    | WorkloadState::Failed
                    | WorkloadState::Cancelled
                    | WorkloadState::Rejected
            );
            if let Some(outcome) = workload.outcome.as_ref() {
                ledger_active_bytes =
                    ledger_active_bytes.saturating_add(outcome.ledger_active_bytes);
                sequences_remaining =
                    sequences_remaining.saturating_add(outcome.sequences_remaining);
                if outcome.ledger_active_bytes != 0 || outcome.sequences_remaining != 0 {
                    residue_detected = true;
                }
            } else if active || terminal_requires_outcome {
                observation_complete = false;
            }
        }
        if !observation_complete {
            push_reason(
                &mut reasons,
                "ledger/sequence cleanup observation is incomplete for unresolved or unreported workloads"
                    .to_string(),
            );
        }
        if residue_detected || ledger_active_bytes != 0 || sequences_remaining != 0 {
            push_reason(
                &mut reasons,
                format!(
                    "resource cleanup residue remains: ledger_active_bytes={ledger_active_bytes} sequences_remaining={sequences_remaining}"
                ),
            );
        }
        let resource_cleanup_ok =
            observation_complete && ledger_active_bytes == 0 && sequences_remaining == 0;
        if !resource_cleanup_ok && !reasons.iter().any(|reason| reason.starts_with("resource cleanup")) && !reasons.iter().any(|reason| reason.starts_with("ledger/sequence")) {
            push_reason(
                &mut reasons,
                "resource cleanup is not verified".to_string(),
            );
        }

        let drain_state = if !options.graceful {
            "not_requested".to_string()
        } else if deadline_exceeded {
            "deadline_exceeded".to_string()
        } else if drain_admitted_attempted {
            if recovery_required_workloads.is_empty() && active_unresolved_workloads.is_empty() {
                "drained".to_string()
            } else {
                "incomplete".to_string()
            }
        } else if !requeued_workloads.is_empty() {
            "requeued_admitted".to_string()
        } else {
            "no_active_workloads".to_string()
        };

        let clean_shutdown = options.graceful
            && !deadline_exceeded
            && active_unresolved_workloads.is_empty()
            && pending_recovery.is_empty()
            && resource_cleanup_ok
            && child_processes.all_reaped()
            && reasons.is_empty()
            && !final_journal_health.degraded();

        self.snapshot.state = SupervisorState::Stopped;
        self.snapshot.clean_shutdown = clean_shutdown;
        let completed_at_unix_ms = crate::profiling::now_unix_ms().unwrap_or(requested_at_unix_ms);
        let report = ShutdownReport {
            schema_version: SHUTDOWN_SCHEMA_VERSION,
            graceful: options.graceful,
            requested_at_unix_ms,
            completed_at_unix_ms,
            drain_timeout_ms: options.drain_timeout_ms,
            drain_requested: options.graceful && options.drain_admitted,
            drain_state,
            deadline_exceeded,
            drained_workloads,
            requeued_workloads,
            recovery_required_workloads,
            unresolved_workloads,
            active_unresolved_workloads,
            queued_workloads,
            pending_recovery,
            ledger_active_bytes,
            sequences_remaining,
            resource_observation_complete: observation_complete,
            resource_cleanup_ok,
            child_processes,
            clean_shutdown,
            already_stopped: false,
            reasons,
        };
        self.snapshot.last_shutdown = Some(report.clone());
        let shutdown_outcome = if clean_shutdown {
            "graceful".to_string()
        } else if options.graceful {
            "recovery-required".to_string()
        } else {
            "interrupted".to_string()
        };
        let shutdown_detail = if clean_shutdown {
            None
        } else {
            Some(format!(
                "clean_shutdown=false reasons={}",
                report.reasons.join("; ")
            ))
        };
        hook("shutdown-before-terminal-record");
        let record = self.journal.append(
            &self.snapshot.supervisor_id,
            JournalKind::SupervisorShutdown,
            None,
            None,
            None,
            Some(shutdown_outcome),
            shutdown_detail,
        )?;
        self.snapshot.sequence = record.sequence;
        self.persist()?;
        hook("shutdown-after-terminal-record");
        Ok(report)
    }

    fn mark_workload_recovery_required(
        &mut self,
        workload_id: &str,
        reason: &str,
        hook: &mut dyn FnMut(&str),
    ) -> Result<(), String> {
        let newly_marked = if let Some(workload) = self
            .snapshot
            .workloads
            .iter_mut()
            .find(|workload| workload.workload_id == workload_id)
        {
            let newly = !(workload.state == WorkloadState::RecoveryRequired
                && workload.recovery_required);
            workload.state = WorkloadState::RecoveryRequired;
            workload.recovery_required = true;
            workload.error = Some(reason.to_string());
            workload.completed_at_unix_ms = crate::profiling::now_unix_ms();
            workload.last_reconciled_unix_ms = crate::profiling::now_unix_ms();
            newly
        } else {
            return Err(format!("workload {workload_id} not found during shutdown"));
        };
        if !self
            .snapshot
            .pending_recovery
            .iter()
            .any(|id| id == workload_id)
        {
            self.snapshot.pending_recovery.push(workload_id.to_string());
        }
        if newly_marked {
            let record = self.journal.append(
                &self.snapshot.supervisor_id,
                JournalKind::WorkloadRecoveryRequired,
                Some(workload_id.to_string()),
                None,
                None,
                Some("recovery-required".to_string()),
                Some(reason.to_string()),
            )?;
            self.snapshot.sequence = record.sequence;
            hook("after-completion");
        }
        Ok(())
    }

    fn synthesize_shutdown_report(
        &self,
        options: ShutdownOptions,
        requested_at_unix_ms: u64,
    ) -> ShutdownReport {
        let unresolved_workloads = self
            .snapshot
            .workloads
            .iter()
            .filter(|workload| !workload.state.terminal())
            .map(|workload| workload.workload_id.clone())
            .collect::<Vec<_>>();
        let active_unresolved_workloads = self
            .snapshot
            .workloads
            .iter()
            .filter(|workload| {
                matches!(
                    workload.state,
                    WorkloadState::Admitted
                        | WorkloadState::Running
                        | WorkloadState::RecoveryRequired
                )
            })
            .map(|workload| workload.workload_id.clone())
            .collect::<Vec<_>>();
        let queued_workloads = self
            .snapshot
            .workloads
            .iter()
            .filter(|workload| {
                matches!(
                    workload.state,
                    WorkloadState::Registered | WorkloadState::Deferred
                )
            })
            .map(|workload| workload.workload_id.clone())
            .collect::<Vec<_>>();
        let recovery_required_workloads = self
            .snapshot
            .workloads
            .iter()
            .filter(|workload| workload.state == WorkloadState::RecoveryRequired)
            .map(|workload| workload.workload_id.clone())
            .collect::<Vec<_>>();
        let mut ledger_active_bytes = 0u64;
        let mut sequences_remaining = 0u64;
        for workload in &self.snapshot.workloads {
            if let Some(outcome) = workload.outcome.as_ref() {
                ledger_active_bytes =
                    ledger_active_bytes.saturating_add(outcome.ledger_active_bytes);
                sequences_remaining =
                    sequences_remaining.saturating_add(outcome.sequences_remaining);
            }
        }
        ShutdownReport {
            schema_version: SHUTDOWN_SCHEMA_VERSION,
            graceful: options.graceful,
            requested_at_unix_ms,
            completed_at_unix_ms: crate::profiling::now_unix_ms()
                .unwrap_or(requested_at_unix_ms),
            drain_timeout_ms: options.drain_timeout_ms,
            drain_requested: options.graceful && options.drain_admitted,
            drain_state: "already_stopped".to_string(),
            deadline_exceeded: false,
            drained_workloads: Vec::new(),
            requeued_workloads: Vec::new(),
            recovery_required_workloads,
            unresolved_workloads,
            active_unresolved_workloads,
            queued_workloads,
            pending_recovery: self.snapshot.pending_recovery.clone(),
            ledger_active_bytes,
            sequences_remaining,
            resource_observation_complete: true,
            resource_cleanup_ok: ledger_active_bytes == 0
                && sequences_remaining == 0
                && self.snapshot.pending_recovery.is_empty(),
            child_processes: ChildProcessSummary::none_owned_persisted(
                "already stopped; no owned child processes",
            ),
            clean_shutdown: self.snapshot.clean_shutdown,
            already_stopped: true,
            reasons: if self.snapshot.clean_shutdown {
                Vec::new()
            } else {
                vec!["supervisor was already stopped with clean_shutdown=false".to_string()]
            },
        }
    }

    pub fn recover(
        snapshot_path: &Path,
        journal_path: &Path,
        journal_capacity: usize,
    ) -> Result<SupervisorRecoveryReport, String> {
        Self::recover_with_hook(snapshot_path, journal_path, journal_capacity, &mut |_| {})
    }

    pub fn recover_with_hook(
        snapshot_path: &Path,
        journal_path: &Path,
        journal_capacity: usize,
        hook: &mut dyn FnMut(&str),
    ) -> Result<SupervisorRecoveryReport, String> {
        let _lock = JournalLock::acquire(journal_path, 2_000, 600_000)?;
        let mut journal = DurableJournal::open(journal_path, journal_capacity)?;
        journal.repair_trailing_incomplete()?;
        let mut snapshot = load_snapshot(snapshot_path)?
            .ok_or_else(|| "supervisor snapshot does not exist".to_string())?;
        let interrupted = !snapshot.clean_shutdown;
        snapshot.state = if interrupted {
            SupervisorState::Recovering
        } else {
            SupervisorState::Active
        };
        let mut classifications = Vec::new();
        snapshot.pending_recovery.clear();
        for workload in &mut snapshot.workloads {
            if workload.state == WorkloadState::RecoveryRequired {
                workload.recovery_required = true;
                snapshot.pending_recovery.push(workload.workload_id.clone());
                continue;
            }
            if !matches!(
                workload.state,
                WorkloadState::Running | WorkloadState::Admitted
            ) {
                continue;
            }
            let previous = workload.state;
            if let Some((state, outcome, sequence)) =
                terminal_from_journal(journal.records(), &workload.workload_id, snapshot.sequence)
            {
                workload.state = state;
                workload.recovery_required = false;
                workload.completed_at_unix_ms = crate::profiling::now_unix_ms();
                workload.last_reconciled_unix_ms = crate::profiling::now_unix_ms();
                if let Some(outcome) = outcome {
                    workload.error = None;
                    workload.outcome = Some(WorkloadOutcome {
                        session_id: None,
                        state,
                        generated_tokens: 0,
                        completed: 0,
                        failed: 0,
                        ledger_active_bytes: 0,
                        sequences_remaining: 0,
                        detail: outcome,
                    });
                }
                classifications.push(RecoveryClassification {
                    workload_id: workload.workload_id.clone(),
                    previous_state: previous,
                    classification: "terminal-record-found".to_string(),
                    terminal_state: Some(state),
                    replayed: false,
                });
                snapshot.sequence = snapshot.sequence.max(sequence);
            } else {
                workload.state = WorkloadState::RecoveryRequired;
                workload.recovery_required = true;
                snapshot.pending_recovery.push(workload.workload_id.clone());
                classifications.push(RecoveryClassification {
                    workload_id: workload.workload_id.clone(),
                    previous_state: previous,
                    classification: "unknown-outcome".to_string(),
                    terminal_state: Some(WorkloadState::RecoveryRequired),
                    replayed: false,
                });
                let record = journal.append(
                    &snapshot.supervisor_id,
                    JournalKind::WorkloadRecoveryRequired,
                    Some(workload.workload_id.clone()),
                    None,
                    None,
                    Some("recovery-required".to_string()),
                    Some("no terminal journal record; operation is not replayed".to_string()),
                )?;
                snapshot.sequence = record.sequence;
            }
        }
        snapshot.state = if journal.health().degraded() {
            SupervisorState::Degraded
        } else if snapshot.pending_recovery.is_empty() {
            SupervisorState::Active
        } else {
            SupervisorState::RecoveryRequired
        };
        snapshot.clean_shutdown = false;
        let record = journal.append(
            &snapshot.supervisor_id,
            JournalKind::SupervisorRecovered,
            None,
            None,
            None,
            Some(snapshot.state.label().to_string()),
            Some(format!(
                "interrupted={interrupted} classifications={}",
                classifications.len()
            )),
        )?;
        snapshot.sequence = record.sequence;
        hook("recovery-before-save");
        save_snapshot(snapshot_path, &snapshot)?;
        hook("recovery-after-save");
        let _ = journal.compact_if_needed(snapshot.sequence.saturating_sub(64));
        Ok(SupervisorRecoveryReport {
            supervisor_id: snapshot.supervisor_id,
            interrupted,
            state: snapshot.state,
            journal_health: journal.health(),
            classifications,
            recovery_required: snapshot.pending_recovery,
            replayed_operations: 0,
        })
    }
}

fn reconcile_snapshot(snapshot: &mut SupervisorSnapshot, journal: &DurableJournal) {
    snapshot.pending_recovery.clear();
    for workload in &mut snapshot.workloads {
        if workload.state == WorkloadState::RecoveryRequired {
            workload.recovery_required = true;
            if !snapshot
                .pending_recovery
                .iter()
                .any(|id| id == &workload.workload_id)
            {
                snapshot.pending_recovery.push(workload.workload_id.clone());
            }
            continue;
        }
        if !matches!(
            workload.state,
            WorkloadState::Running | WorkloadState::Admitted
        ) {
            continue;
        }
        if let Some((state, _, sequence)) =
            terminal_from_journal(journal.records(), &workload.workload_id, snapshot.sequence)
        {
            workload.state = state;
            workload.recovery_required = false;
            workload.completed_at_unix_ms = crate::profiling::now_unix_ms();
            workload.last_reconciled_unix_ms = crate::profiling::now_unix_ms();
            snapshot.sequence = snapshot.sequence.max(sequence);
        } else {
            workload.state = WorkloadState::RecoveryRequired;
            workload.recovery_required = true;
            if !snapshot
                .pending_recovery
                .iter()
                .any(|id| id == &workload.workload_id)
            {
                snapshot.pending_recovery.push(workload.workload_id.clone());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct FakeExecutor {
        fail: Vec<String>,
        tokens: u64,
    }

    impl WorkloadExecutor for FakeExecutor {
        fn execute(
            &mut self,
            workload: &SupervisedWorkload,
        ) -> Result<WorkloadExecutionResult, String> {
            if self.fail.contains(&workload.workload_id) {
                return Err("injected executor failure".to_string());
            }
            Ok(WorkloadExecutionResult {
                session_id: Some(format!("session-{}", workload.workload_id)),
                state: WorkloadState::Completed,
                generated_tokens: self.tokens,
                completed: 1,
                failed: 0,
                ledger_active_bytes: 0,
                sequences_remaining: 0,
                detail: "fake completion".to_string(),
            })
        }
    }

    fn workload(id: &str, priority: u8, weight: u32, host: u64) -> SupervisedWorkload {
        SupervisedWorkload {
            workload_id: id.to_string(),
            workload_key: None,
            state: WorkloadState::Registered,
            priority,
            weight,
            estimated_host_bytes: host,
            estimated_vram_bytes: 0,
            execution: Some(WorkloadExecution {
                execution_kind: "continuous".to_string(),
                prompt: None,
                model_path: "model".to_string(),
                requests_json: "requests".to_string(),
                context: 512,
                batch: 512,
                ubatch: 512,
                max_tokens: 4,
                headroom_bytes: 0,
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
        }
    }

    fn temp_paths(name: &str) -> (PathBuf, PathBuf) {
        let base =
            std::env::temp_dir().join(format!("ramforge-supervisor-{name}-{}", std::process::id()));
        (
            base.with_extension("state.json"),
            base.with_extension("journal.jsonl"),
        )
    }

    fn policy(max_active: usize, host: u64) -> SupervisorPolicy {
        SupervisorPolicy {
            max_active_workloads: max_active,
            host_budget_bytes: host,
            ..SupervisorPolicy::default()
        }
    }

    #[test]
    fn journal_round_trips_and_detects_checksum_corruption() {
        let (_, journal_path) = temp_paths("journal");
        let mut journal = DurableJournal::open(&journal_path, 32).unwrap();
        journal
            .append(
                "sup",
                JournalKind::SupervisorStarted,
                None,
                None,
                None,
                Some("active".to_string()),
                None,
            )
            .unwrap();
        let health = journal.health();
        assert_eq!(health.records, 1);
        assert_eq!(health.last_sequence, 1);
        let mut text = std::fs::read_to_string(&journal_path).unwrap();
        text.push_str("{\"payload\":{\"schema_version\":1},\"checksum\":0}\n");
        std::fs::write(&journal_path, text).unwrap();
        let reloaded = DurableJournal::open(&journal_path, 32).unwrap();
        assert!(reloaded.health().corrupt_records >= 1);
        assert!(reloaded.health().degraded());
        let _ = std::fs::remove_file(journal_path);
    }

    #[test]
    fn supervisor_lifecycle_and_weighted_admission() {
        let (state, journal) = temp_paths("lifecycle");
        let mut supervisor =
            RuntimeSupervisor::start(&state, &journal, policy(1, 10_000), 64).unwrap();
        supervisor
            .register_workloads(vec![
                workload("low", 0, 1, 1_000),
                workload("high", 3, 4, 1_000),
            ])
            .unwrap();
        let tick = supervisor.tick(None).unwrap();
        assert_eq!(tick.admitted, vec!["high".to_string()]);
        assert_eq!(tick.deferred, vec!["low".to_string()]);
        supervisor.shutdown(true).unwrap();
        let snapshot = load_snapshot(&state).unwrap().unwrap();
        assert_eq!(snapshot.state, SupervisorState::Stopped);
        assert!(snapshot.clean_shutdown);
        let _ = std::fs::remove_file(state);
        let _ = std::fs::remove_file(journal);
    }

    #[test]
    fn failed_workload_does_not_corrupt_siblings() {
        let (state, journal) = temp_paths("isolation");
        let mut supervisor =
            RuntimeSupervisor::start(&state, &journal, policy(2, 10_000), 64).unwrap();
        supervisor
            .register_workloads(vec![
                workload("bad", 1, 1, 1_000),
                workload("good", 1, 1, 1_000),
            ])
            .unwrap();
        let mut executor = FakeExecutor {
            fail: vec!["bad".to_string()],
            tokens: 7,
        };
        let tick = supervisor.tick(Some(&mut executor)).unwrap();
        assert!(tick.failed.contains(&"bad".to_string()));
        assert!(tick.completed.contains(&"good".to_string()));
        let snapshot = supervisor.snapshot();
        let good = snapshot
            .workloads
            .iter()
            .find(|workload| workload.workload_id == "good")
            .unwrap();
        assert_eq!(good.state, WorkloadState::Completed);
        assert_eq!(good.served_tokens, 7);
        let _ = std::fs::remove_file(state);
        let _ = std::fs::remove_file(journal);
    }

    #[test]
    fn interrupted_supervisor_requires_recovery_and_does_not_replay() {
        let (state, journal) = temp_paths("recovery");
        let mut supervisor =
            RuntimeSupervisor::start(&state, &journal, policy(2, 10_000), 64).unwrap();
        supervisor
            .register_workloads(vec![workload("active", 1, 1, 1_000)])
            .unwrap();
        // Simulate an interruption after admission but before execution by not
        // calling shutdown and leaving the workload admitted.
        let tick = supervisor.tick(None).unwrap();
        assert_eq!(tick.admitted, vec!["active".to_string()]);
        drop(supervisor);
        let report = RuntimeSupervisor::recover(&state, &journal, 64).unwrap();
        assert!(report.interrupted);
        assert_eq!(report.replayed_operations, 0);
        assert!(report
            .classifications
            .iter()
            .any(|classification| classification.classification == "unknown-outcome"));
        let snapshot = load_snapshot(&state).unwrap().unwrap();
        assert_eq!(snapshot.state, SupervisorState::RecoveryRequired);
        assert!(snapshot
            .workloads
            .iter()
            .any(|workload| workload.state == WorkloadState::RecoveryRequired));
        let _ = std::fs::remove_file(state);
        let _ = std::fs::remove_file(journal);
    }

    #[test]
    fn graceful_shutdown_is_distinguishable_from_interruption() {
        let (state, journal) = temp_paths("shutdown");
        let mut supervisor =
            RuntimeSupervisor::start(&state, &journal, policy(1, 10_000), 64).unwrap();
        supervisor.shutdown(true).unwrap();
        let snapshot = load_snapshot(&state).unwrap().unwrap();
        assert!(snapshot.clean_shutdown);
        drop(supervisor);
        let report = RuntimeSupervisor::recover(&state, &journal, 64).unwrap();
        assert!(!report.interrupted);
        let _ = std::fs::remove_file(state);
        let _ = std::fs::remove_file(journal);
    }

    #[test]
    fn live_owner_lock_is_never_stale_by_age_and_release_keeps_ownership_safe() {
        let (state, journal) = temp_paths("live-lock-age");
        let lock_path = journal.with_extension("lock");
        let mut first = JournalLock::acquire(&journal, 200, 1_000_000).unwrap();
        // Simulate an ancient acquisition timestamp in metadata; a live OS
        // lock must still prevent reclamation.
        std::fs::write(&lock_path, format!("{}\n1\n", std::process::id())).unwrap();
        let status = JournalLock::status(&journal).unwrap().unwrap();
        assert!(!status.stale, "live owner must not be reported stale by age");
        assert_eq!(status.pid, std::process::id());
        let second = JournalLock::acquire(&journal, 120, 1_000_000);
        assert!(second.is_err(), "second writer must not steal a live lock");
        // Lock-first ordering: load must report the lock conflict even when
        // the snapshot path is missing, rather than reading snapshot state.
        let missing_state = state.with_extension("missing-state.json");
        let load_error = match RuntimeSupervisor::load(&missing_state, &journal, 32) {
            Ok(_) => panic!("load must not succeed while another supervisor holds the lock"),
            Err(error) => error,
        };
        assert!(load_error.contains("locked by another process"), "{load_error}");
        first.release_with_hook(&mut |_| {});
        let after_release = JournalLock::status(&journal).unwrap().unwrap();
        assert!(after_release.stale, "released lock file has no live owner");
        let third = JournalLock::acquire(&journal, 120, 1_000_000);
        assert!(third.is_ok(), "unlocked orphan lock file is reclaimable");
        drop(third);
        let _ = std::fs::remove_file(&lock_path);
        let _ = std::fs::remove_file(&state);
        let _ = std::fs::remove_file(&journal);
    }

    #[test]
    fn journal_reports_and_repairs_torn_trailing_fragments() {
        let (_, journal_path) = temp_paths("torn-tail");
        let mut journal = DurableJournal::open(&journal_path, 32).unwrap();
        journal
            .append(
                "sup",
                JournalKind::SupervisorStarted,
                None,
                None,
                None,
                Some("active".to_string()),
                None,
            )
            .unwrap();
        let mut bytes = std::fs::read(&journal_path).unwrap();
        bytes.extend_from_slice(br#"{"payload":{"schema_version":1},"checksum":0"#);
        std::fs::write(&journal_path, &bytes).unwrap();
        // Read-only open diagnoses the malformed torn tail without mutating.
        let read_only = DurableJournal::open(&journal_path, 32).unwrap();
        assert_eq!(read_only.health().trailing_incomplete, 1);
        assert!(read_only.health().degraded());
        assert_eq!(std::fs::read(&journal_path).unwrap(), bytes);
        // Valid JSON without its terminating newline is also a torn tail.
        let valid_record = JournalRecord {
            schema_version: JOURNAL_SCHEMA_VERSION,
            record_id: "sup-2".to_string(),
            sequence: 2,
            kind: JournalKind::SupervisorHeartbeat,
            at_unix_ms: Some(1),
            supervisor_id: "sup".to_string(),
            workload_id: None,
            session_id: None,
            plan_id: None,
            outcome: None,
            detail: None,
        };
        let valid_checksum = record_checksum(&valid_record).unwrap();
        let valid_line = serde_json::to_vec(&JournalLine {
            payload: valid_record,
            checksum: valid_checksum,
        })
        .unwrap();
        // Replace the malformed fragment with valid JSON missing its newline.
        let mut unterminated = std::fs::read(&journal_path).unwrap();
        let first_line_end = unterminated
            .iter()
            .position(|&byte| byte == b'\n')
            .unwrap()
            + 1;
        unterminated.truncate(first_line_end);
        unterminated.extend_from_slice(&valid_line);
        std::fs::write(&journal_path, &unterminated).unwrap();
        let mut reopened = DurableJournal::open(&journal_path, 32).unwrap();
        assert_eq!(reopened.health().trailing_incomplete, 1);
        assert_eq!(reopened.health().corrupt_records, 0);
        assert_eq!(reopened.records().len(), 1);
        reopened.repair_trailing_incomplete().unwrap();
        assert!(!reopened.health().degraded());
        let next = reopened
            .append(
                "sup",
                JournalKind::SupervisorHeartbeat,
                None,
                None,
                None,
                Some("next".to_string()),
                None,
            )
            .unwrap();
        assert_eq!(next.sequence, 2);
        let final_journal = DurableJournal::open(&journal_path, 32).unwrap();
        assert_eq!(final_journal.records().len(), 2);
        assert_eq!(final_journal.health().last_sequence, 2);
        assert_eq!(final_journal.health().corrupt_records, 0);
        assert_eq!(final_journal.health().trailing_incomplete, 0);
        let _ = std::fs::remove_file(&journal_path);
    }

    #[test]
    fn journal_diagnostics_distinguish_duplicates_gaps_and_out_of_order() {
        let (_, journal_path) = temp_paths("sequence-diagnostics");
        let mut journal = DurableJournal::open(&journal_path, 32).unwrap();
        for index in 0..2u64 {
            journal
                .append(
                    "sup",
                    JournalKind::SupervisorHeartbeat,
                    None,
                    None,
                    None,
                    Some(index.to_string()),
                    None,
                )
                .unwrap();
        }
        let lines: Vec<Vec<u8>> = std::fs::read(&journal_path)
            .unwrap()
            .split(|&byte| byte == b'\n')
            .filter(|line| !line.is_empty())
            .map(|line| line.to_vec())
            .collect();
        assert_eq!(lines.len(), 2);
        let write_lines = |lines: &[&Vec<u8>]| {
            let mut bytes = Vec::new();
            for line in lines {
                bytes.extend_from_slice(line);
                bytes.push(b'\n');
            }
            std::fs::write(&journal_path, bytes).unwrap();
        };
        write_lines(&[&lines[0], &lines[0]]);
        let duplicate = DurableJournal::open(&journal_path, 32).unwrap();
        assert_eq!(duplicate.health().duplicate_records, 1);
        assert_eq!(duplicate.health().out_of_order_records, 0);
        assert_eq!(duplicate.records().len(), 1);
        write_lines(&[&lines[0], &lines[1], &lines[0]]);
        let out_of_order = DurableJournal::open(&journal_path, 32).unwrap();
        assert_eq!(out_of_order.health().out_of_order_records, 1);
        assert_eq!(out_of_order.records().len(), 2);
        // A sequence gap (1 then 3) is accepted but diagnosed as degraded.
        let gap_first = lines[0].clone();
        let mut gap_line: serde_json::Value = serde_json::from_slice(&lines[1]).unwrap();
        let mut payload = gap_line["payload"].clone();
        payload["sequence"] = serde_json::json!(3);
        payload["record_id"] = serde_json::json!("sup-3");
        let payload_record: JournalRecord = serde_json::from_value(payload.clone()).unwrap();
        let checksum = record_checksum(&payload_record).unwrap();
        gap_line["payload"] = payload;
        gap_line["checksum"] = serde_json::json!(checksum);
        let gap_bytes = serde_json::to_vec(&gap_line).unwrap();
        write_lines(&[&gap_first, &gap_bytes]);
        let gap = DurableJournal::open(&journal_path, 32).unwrap();
        assert_eq!(gap.health().out_of_order_records, 1);
        assert_eq!(gap.records().len(), 2);
        assert_eq!(gap.health().last_sequence, 3);
        let _ = std::fs::remove_file(&journal_path);
    }

    #[test]
    fn second_writer_is_rejected_and_lock_recovers_after_drop() {
        let (state, journal) = temp_paths("lock");
        let first = RuntimeSupervisor::start(&state, &journal, policy(1, 10_000), 64).unwrap();
        let second = RuntimeSupervisor::start(&state, &journal, policy(1, 10_000), 64);
        assert!(second.is_err());
        drop(first);
        let third = RuntimeSupervisor::start(&state, &journal, policy(1, 10_000), 64);
        assert!(third.is_ok());
        drop(third);
        let _ = std::fs::remove_file(state);
        let _ = std::fs::remove_file(journal);
    }

    #[test]
    fn stale_lock_is_reclaimed() {
        let (state, journal) = temp_paths("stale-lock");
        let lock_path = journal.with_extension("lock");
        std::fs::write(&lock_path, "999999\n1\n").unwrap();
        let supervisor = RuntimeSupervisor::start(&state, &journal, policy(1, 10_000), 64);
        assert!(supervisor.is_ok());
        drop(supervisor);
        let _ = std::fs::remove_file(state);
        let _ = std::fs::remove_file(journal);
    }

    #[test]
    fn compaction_drops_only_snapshot_safe_records() {
        let (_, journal_path) = temp_paths("compaction");
        let mut journal = DurableJournal::open(&journal_path, 100).unwrap();
        for index in 0..10u64 {
            journal
                .append(
                    "sup",
                    JournalKind::SupervisorHeartbeat,
                    None,
                    None,
                    None,
                    Some(index.to_string()),
                    None,
                )
                .unwrap();
        }
        let dropped = journal.compact_to(5).unwrap();
        assert_eq!(dropped, 5);
        assert!(journal.records().iter().all(|record| record.sequence > 5));
        let reloaded = DurableJournal::open(&journal_path, 100).unwrap();
        assert_eq!(reloaded.records().len(), 5);
        assert_eq!(reloaded.health().last_sequence, 10);
        let _ = std::fs::remove_file(journal_path);
    }

    #[test]
    fn recovery_authorization_is_idempotent_and_refuses_exposed_output() {
        let (state, journal) = temp_paths("recovery-auth");
        {
            let mut supervisor =
                RuntimeSupervisor::start(&state, &journal, policy(1, 10_000), 64).unwrap();
            supervisor
                .register_workloads(vec![workload("w1", 0, 1, 128)])
                .unwrap();
            let tick = supervisor.tick(None).unwrap();
            assert_eq!(tick.admitted, vec!["w1".to_string()]);
        }
        let report = RuntimeSupervisor::recover(&state, &journal, 64).unwrap();
        assert!(report.interrupted);
        let mut supervisor = RuntimeSupervisor::load(&state, &journal, 64).unwrap();
        // Interrupted work is not silently retried.
        assert_eq!(
            supervisor.snapshot().workloads[0].state,
            WorkloadState::RecoveryRequired
        );
        let inspect = supervisor
            .authorize_recovery("w1", RecoveryMode::Inspect, "manual")
            .unwrap();
        assert!(!inspect.applied);
        let first = supervisor
            .authorize_recovery("w1", RecoveryMode::RestartFromBeginning, "manual")
            .unwrap();
        assert!(first.applied);
        assert_eq!(first.attempts, 1);
        assert_eq!(first.operation_id.as_deref(), Some("w1:attempt-2"));
        // Retrying is rejected: the workload is no longer recovery-required.
        assert!(supervisor
            .authorize_recovery("w1", RecoveryMode::RestartFromBeginning, "manual")
            .is_err());
        let _ = std::fs::remove_file(&state);
        let _ = std::fs::remove_file(&journal);
        let _ = std::fs::remove_file(journal.with_extension("lock"));
    }

    #[test]
    fn recovery_authorization_refuses_to_restart_exposed_output() {
        let (state, journal) = temp_paths("recovery-exposed");
        let mut supervisor =
            RuntimeSupervisor::start(&state, &journal, policy(1, 10_000), 64).unwrap();
        supervisor
            .register_workloads(vec![workload("w1", 0, 1, 128)])
            .unwrap();
        {
            let w = &mut supervisor.snapshot_mut().workloads[0];
            w.state = WorkloadState::RecoveryRequired;
            w.output_exposed = true;
        }
        let error = supervisor
            .authorize_recovery("w1", RecoveryMode::RestartFromBeginning, "manual")
            .unwrap_err();
        assert!(error.contains("already exposed"));
        drop(supervisor);
        let _ = std::fs::remove_file(&state);
        let _ = std::fs::remove_file(&journal);
        let _ = std::fs::remove_file(journal.with_extension("lock"));
    }

    #[test]
    fn recovery_authorization_abandons_and_requires_intervention() {
        let (state, journal) = temp_paths("recovery-abandon");
        {
            let mut supervisor =
                RuntimeSupervisor::start(&state, &journal, policy(1, 10_000), 64).unwrap();
            supervisor
                .register_workloads(vec![workload("w1", 0, 1, 128)])
                .unwrap();
            {
                let snapshot = supervisor.snapshot_mut();
                snapshot.workloads[0].state = WorkloadState::RecoveryRequired;
                snapshot.workloads[0].recovery_required = true;
                snapshot.pending_recovery.push("w1".to_string());
            }
            let abandoned = supervisor
                .authorize_recovery("w1", RecoveryMode::Abandon, "operator")
                .unwrap();
            assert!(abandoned.applied);
            assert_eq!(
                supervisor.snapshot().workloads[0].state,
                WorkloadState::Cancelled
            );
            assert!(supervisor.snapshot().pending_recovery.is_empty());
        }
        let reloaded = RuntimeSupervisor::load(&state, &journal, 64).unwrap();
        assert_eq!(
            reloaded.snapshot().workloads[0].state,
            WorkloadState::Cancelled
        );
        drop(reloaded);
        let _ = std::fs::remove_file(&state);
        let _ = std::fs::remove_file(&journal);
        let _ = std::fs::remove_file(journal.with_extension("lock"));
    }

    fn cleanup_generation_files(state: &Path) {
        let _ = std::fs::remove_file(state);
        let _ = std::fs::remove_file(manifest_path(state));
        for generation in snapshot_generations(state).unwrap_or_default() {
            let _ = std::fs::remove_file(generation_path(state, generation));
        }
    }

    #[test]
    fn multi_generation_snapshot_falls_back_to_previous() {
        let (state, journal) = temp_paths("generations");
        cleanup_generation_files(&state);
        let mut snapshot = SupervisorSnapshot {
            schema_version: SUPERVISOR_SCHEMA_VERSION,
            supervisor_id: "sup-gen".to_string(),
            state: SupervisorState::Active,
            clean_shutdown: false,
            started_at_unix_ms: crate::profiling::now_unix_ms(),
            last_heartbeat_unix_ms: crate::profiling::now_unix_ms(),
            sequence: 10,
            generation: 0,
            policy: policy(1, 10_000),
            workloads: Vec::new(),
            pending_recovery: Vec::new(),
            journal_path: journal.to_string_lossy().to_string(),
            last_gep_decision: None,
            admission_paused: false,
            active_session_id: "session-0".to_string(),
            session_generation: 0,
            configuration_version: 0,
            transition_phase: "idle".to_string(),
            config_path: None,
            last_startup_reconciliation: None,
            last_shutdown: None,
            limitations: Vec::new(),
        };
        save_snapshot(&state, &snapshot).unwrap();
        snapshot.sequence = 20;
        save_snapshot(&state, &snapshot).unwrap();
        let manifest = load_snapshot_manifest(&state).unwrap().unwrap();
        assert_eq!(manifest.generation, 2);
        assert_eq!(manifest.previous_generation, Some(1));
        assert_eq!(manifest.sequence, 20);
        assert!(snapshot_generations(&state).unwrap().contains(&1));
        // Corrupt the newest generation; recovery must use the previous one.
        std::fs::write(generation_path(&state, 2), b"{not-json").unwrap();
        let recovered = load_snapshot(&state).unwrap().unwrap();
        assert_eq!(recovered.generation, 1);
        assert_eq!(recovered.sequence, 10);
        cleanup_generation_files(&state);
    }

    #[test]
    fn snapshot_generations_are_bounded() {
        let (state, journal) = temp_paths("generation-bound");
        cleanup_generation_files(&state);
        let mut snapshot = SupervisorSnapshot {
            schema_version: SUPERVISOR_SCHEMA_VERSION,
            supervisor_id: "sup-bound".to_string(),
            state: SupervisorState::Active,
            clean_shutdown: false,
            started_at_unix_ms: None,
            last_heartbeat_unix_ms: None,
            sequence: 0,
            generation: 0,
            policy: policy(1, 10_000),
            workloads: Vec::new(),
            pending_recovery: Vec::new(),
            journal_path: journal.to_string_lossy().to_string(),
            last_gep_decision: None,
            admission_paused: false,
            active_session_id: "session-0".to_string(),
            session_generation: 0,
            configuration_version: 0,
            transition_phase: "idle".to_string(),
            config_path: None,
            last_startup_reconciliation: None,
            last_shutdown: None,
            limitations: Vec::new(),
        };
        for index in 0..8u64 {
            snapshot.sequence = index;
            save_snapshot(&state, &snapshot).unwrap();
        }
        let generations = snapshot_generations(&state).unwrap();
        assert_eq!(generations.len(), SNAPSHOT_GENERATIONS_RETAINED as usize);
        assert_eq!(*generations.last().unwrap(), 8);
        cleanup_generation_files(&state);
    }

    #[test]
    fn corrupt_manifest_is_an_explicit_error() {
        let (state, journal) = temp_paths("manifest-corrupt");
        cleanup_generation_files(&state);
        let snapshot = SupervisorSnapshot {
            schema_version: SUPERVISOR_SCHEMA_VERSION,
            supervisor_id: "sup-corrupt".to_string(),
            state: SupervisorState::Active,
            clean_shutdown: false,
            started_at_unix_ms: None,
            last_heartbeat_unix_ms: None,
            sequence: 1,
            generation: 0,
            policy: policy(1, 10_000),
            workloads: Vec::new(),
            pending_recovery: Vec::new(),
            journal_path: journal.to_string_lossy().to_string(),
            last_gep_decision: None,
            admission_paused: false,
            active_session_id: "session-0".to_string(),
            session_generation: 0,
            configuration_version: 0,
            transition_phase: "idle".to_string(),
            config_path: None,
            last_startup_reconciliation: None,
            last_shutdown: None,
            limitations: Vec::new(),
        };
        save_snapshot(&state, &snapshot).unwrap();
        std::fs::write(manifest_path(&state), b"{}").unwrap();
        assert!(load_snapshot(&state).is_err());
        cleanup_generation_files(&state);
    }

    #[test]
    fn output_provenance_is_durable_and_exposure_is_bounded() {
        let (state, journal) = temp_paths("provenance");
        {
            let mut supervisor =
                RuntimeSupervisor::start(&state, &journal, policy(1, 10_000), 64).unwrap();
            supervisor
                .register_workloads(vec![workload("w1", 0, 1, 128)])
                .unwrap();
            supervisor
                .tick_with_hook(
                    Some(&mut FakeExecutor {
                        fail: Vec::new(),
                        tokens: 4,
                    }),
                    &mut |_| {},
                )
                .unwrap();
            let provenance = supervisor.snapshot().workloads[0]
                .provenance
                .as_ref()
                .expect("provenance");
            assert_eq!(provenance.generated_tokens, 4);
            assert_eq!(provenance.persisted_tokens, 4);
            assert_eq!(provenance.exposed_tokens, 0);
            assert_eq!(provenance.output_state, OutputState::Persisted);
            assert!(!provenance.text_persisted);
            assert!(supervisor
                .record_output_exposure("w1", 5)
                .is_err());
            let exposed = supervisor.record_output_exposure("w1", 2).unwrap();
            assert_eq!(exposed.exposed_tokens, 2);
            assert_eq!(exposed.output_state, OutputState::Exposed);
            let acknowledged = supervisor.acknowledge_output("w1").unwrap();
            assert_eq!(acknowledged.output_state, OutputState::Acknowledged);
            assert_eq!(acknowledged.acknowledged_tokens, 2);
        }
        let reloaded = RuntimeSupervisor::load(&state, &journal, 64).unwrap();
        let provenance = reloaded.snapshot().workloads[0]
            .provenance
            .as_ref()
            .unwrap();
        assert_eq!(provenance.output_state, OutputState::Acknowledged);
        assert_eq!(provenance.exposed_tokens, 2);
        drop(reloaded);
        let _ = std::fs::remove_file(&state);
        let _ = std::fs::remove_file(&journal);
        let _ = std::fs::remove_file(journal.with_extension("lock"));
        let _ = std::fs::remove_file(manifest_path(&state));
        for generation in snapshot_generations(&state).unwrap_or_default() {
            let _ = std::fs::remove_file(generation_path(&state, generation));
        }
    }

    #[test]
    fn resume_is_explicitly_unsupported() {
        let (state, journal) = temp_paths("resume");
        let mut supervisor =
            RuntimeSupervisor::start(&state, &journal, policy(1, 10_000), 64).unwrap();
        supervisor
            .register_workloads(vec![workload("w1", 0, 1, 128)])
            .unwrap();
        let _ = supervisor.tick(None).unwrap();
        let mut supervisor = {
            drop(supervisor);
            let _ = RuntimeSupervisor::recover(&state, &journal, 64).unwrap();
            RuntimeSupervisor::load(&state, &journal, 64).unwrap()
        };
        let error = supervisor
            .authorize_recovery("w1", RecoveryMode::Resume, "manual")
            .unwrap_err();
        assert!(error.contains("native checkpoint"));
        let _ = std::fs::remove_file(&state);
        let _ = std::fs::remove_file(&journal);
        let _ = std::fs::remove_file(journal.with_extension("lock"));
        let _ = std::fs::remove_file(manifest_path(&state));
        for generation in snapshot_generations(&state).unwrap_or_default() {
            let _ = std::fs::remove_file(generation_path(&state, generation));
        }
    }

    #[test]
    fn recovery_authorization_passes_through_gep() {
        let (state, journal) = temp_paths("recovery-gep");
        {
            let mut supervisor =
                RuntimeSupervisor::start(&state, &journal, policy(1, 10_000), 64).unwrap();
            supervisor
                .register_workloads(vec![workload("w1", 0, 1, 128)])
                .unwrap();
            let _ = supervisor.tick(None).unwrap();
        }
        let _ = RuntimeSupervisor::recover(&state, &journal, 64).unwrap();
        let mut supervisor = RuntimeSupervisor::load(&state, &journal, 64).unwrap();
        let error = supervisor
            .authorize_recovery("w1", RecoveryMode::RestartFromBeginning, "  ")
            .unwrap_err();
        assert!(error.contains("lacks explicit authorization"));
        let applied = supervisor
            .authorize_recovery("w1", RecoveryMode::RestartFromBeginning, "manual")
            .unwrap();
        assert!(applied.applied);
        let arbitrated = supervisor
            .journal()
            .records()
            .iter()
            .filter(|record| record.kind == JournalKind::OperationArbitrated)
            .count();
        assert_eq!(arbitrated, 2);
        drop(supervisor);
        let _ = std::fs::remove_file(&state);
        let _ = std::fs::remove_file(&journal);
        let _ = std::fs::remove_file(journal.with_extension("lock"));
        let _ = std::fs::remove_file(manifest_path(&state));
        for generation in snapshot_generations(&state).unwrap_or_default() {
            let _ = std::fs::remove_file(generation_path(&state, generation));
        }
    }
    struct TimeoutExecutor {
        owned: u64,
        reaped: u64,
        outstanding: u64,
    }

    impl WorkloadExecutor for TimeoutExecutor {
        fn execute(
            &mut self,
            _workload: &SupervisedWorkload,
        ) -> Result<WorkloadExecutionResult, String> {
            Err("timeout executor must use execute_for_shutdown".to_string())
        }

        fn execute_for_shutdown(
            &mut self,
            _workload: &SupervisedWorkload,
            _deadline: Option<Instant>,
        ) -> Result<WorkloadExecutionResult, WorkloadExecutorError> {
            Err(WorkloadExecutorError::DeadlineExceeded(
                "shutdown drain deadline expired; child killed and reaped".to_string(),
            ))
        }

        fn child_process_cleanup(&mut self) -> Result<ChildProcessCleanup, String> {
            Ok(ChildProcessCleanup {
                owned: self.owned,
                reaped: self.reaped,
                outstanding: self.outstanding,
                detail: "test child cleanup".to_string(),
            })
        }
    }

    struct LeakyCleanupExecutor {
        executed: bool,
    }

    impl WorkloadExecutor for LeakyCleanupExecutor {
        fn execute(
            &mut self,
            workload: &SupervisedWorkload,
        ) -> Result<WorkloadExecutionResult, String> {
            self.executed = true;
            Ok(WorkloadExecutionResult {
                session_id: Some("session-leak".to_string()),
                state: WorkloadState::Completed,
                generated_tokens: 2,
                completed: 1,
                failed: 0,
                ledger_active_bytes: 0,
                sequences_remaining: 0,
                detail: format!("completed {}", workload.workload_id),
            })
        }

        fn child_process_cleanup(&mut self) -> Result<ChildProcessCleanup, String> {
            Ok(ChildProcessCleanup {
                owned: 1,
                reaped: 0,
                outstanding: 1,
                detail: "one child not reaped".to_string(),
            })
        }
    }

    fn cleanup_paths(state: &Path, journal: &Path) {
        cleanup_generation_files(state);
        let _ = std::fs::remove_file(journal);
        let _ = std::fs::remove_file(journal.with_extension("lock"));
        let _ = std::fs::remove_file(format!("{}.ops.json", journal.to_string_lossy()));
        let _ = std::fs::remove_file(format!("{}.ops.manifest", journal.to_string_lossy()));
        let prefix = format!(
            "{}.ops.gen.",
            journal
                .file_name()
                .map(|name| name.to_string_lossy().to_string())
                .unwrap_or_default()
        );
        if let Some(parent) = journal.parent() {
            if let Ok(entries) = std::fs::read_dir(parent) {
                for entry in entries.flatten() {
                    if entry
                        .file_name()
                        .to_string_lossy()
                        .starts_with(&prefix)
                    {
                        let _ = std::fs::remove_file(entry.path());
                    }
                }
            }
        }
    }

    fn startup_reconcile_workload_fixture() -> (PathBuf, PathBuf) {
        static COUNTER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let counter = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let (state, journal) = temp_paths(&format!("startup-reconcile-{counter}"));
        cleanup_paths(&state, &journal);
        (state, journal)
    }

    #[test]
    fn graceful_shutdown_drains_admitted_workload_with_executor() {
        let (state, journal) = temp_paths("drain-ok");
        let mut supervisor =
            RuntimeSupervisor::start(&state, &journal, policy(1, 10_000), 128).unwrap();
        supervisor
            .register_workloads(vec![workload("w1", 1, 1, 1_000)])
            .unwrap();
        let tick = supervisor.tick(None).unwrap();
        assert_eq!(tick.admitted, vec!["w1".to_string()]);
        let mut executor = FakeExecutor {
            fail: Vec::new(),
            tokens: 5,
        };
        let options = ShutdownOptions {
            graceful: true,
            drain_timeout_ms: 5_000,
            drain_admitted: true,
            ..ShutdownOptions::default()
        };
        let report = supervisor
            .shutdown_with_options(options, Some(&mut executor))
            .unwrap();
        assert!(report.clean_shutdown, "reasons: {:?}", report.reasons);
        assert!(!report.already_stopped);
        assert_eq!(report.drain_state, "drained");
        assert_eq!(report.drained_workloads, vec!["w1".to_string()]);
        assert!(report.recovery_required_workloads.is_empty());
        assert!(report.pending_recovery.is_empty());
        assert_eq!(report.ledger_active_bytes, 0);
        assert_eq!(report.sequences_remaining, 0);
        assert!(report.resource_cleanup_ok);
        assert_eq!(report.child_processes.state, "all-owned-reaped");
        assert!(report.child_processes.all_reaped());
        let snapshot = load_snapshot(&state).unwrap().unwrap();
        assert_eq!(snapshot.state, SupervisorState::Stopped);
        assert!(snapshot.clean_shutdown);
        assert!(snapshot.pending_recovery.is_empty());
        let workload = snapshot
            .workloads
            .iter()
            .find(|workload| workload.workload_id == "w1")
            .unwrap();
        assert_eq!(workload.state, WorkloadState::Completed);
        assert_eq!(workload.served_tokens, 5);
        let completed_records = supervisor
            .journal()
            .records()
            .iter()
            .filter(|record| {
                record.kind == JournalKind::WorkloadCompleted
                    && record.workload_id.as_deref() == Some("w1")
            })
            .count();
        assert_eq!(completed_records, 1);
        cleanup_paths(&state, &journal);
    }

    #[test]
    fn shutdown_drain_timeout_marks_recovery_required_and_never_clean() {
        let (state, journal) = temp_paths("drain-timeout");
        let mut supervisor =
            RuntimeSupervisor::start(&state, &journal, policy(1, 10_000), 128).unwrap();
        supervisor
            .register_workloads(vec![workload("w1", 1, 1, 1_000)])
            .unwrap();
        let tick = supervisor.tick(None).unwrap();
        assert_eq!(tick.admitted, vec!["w1".to_string()]);
        let mut executor = TimeoutExecutor {
            owned: 1,
            reaped: 1,
            outstanding: 0,
        };
        let options = ShutdownOptions {
            graceful: true,
            drain_timeout_ms: 100,
            drain_admitted: true,
            ..ShutdownOptions::default()
        };
        let report = supervisor
            .shutdown_with_options(options, Some(&mut executor))
            .unwrap();
        assert!(!report.clean_shutdown);
        assert!(report.deadline_exceeded);
        assert_eq!(report.drain_state, "deadline_exceeded");
        assert!(report.drained_workloads.is_empty());
        assert_eq!(
            report.recovery_required_workloads,
            vec!["w1".to_string()]
        );
        assert_eq!(report.pending_recovery, vec!["w1".to_string()]);
        assert!(report
            .reasons
            .iter()
            .any(|reason| reason.contains("deadline")));
        let snapshot = load_snapshot(&state).unwrap().unwrap();
        assert_eq!(snapshot.state, SupervisorState::Stopped);
        assert!(!snapshot.clean_shutdown);
        assert_eq!(snapshot.workloads[0].state, WorkloadState::RecoveryRequired);
        assert!(snapshot.workloads[0].recovery_required);
        assert_eq!(snapshot.pending_recovery, vec!["w1".to_string()]);
        let sequence = snapshot.sequence;
        let records = supervisor.journal().records().len();
        let second = supervisor
            .shutdown_with_options(
                ShutdownOptions {
                    graceful: true,
                    drain_timeout_ms: 100,
                    drain_admitted: false,
                    ..ShutdownOptions::default()
                },
                None,
            )
            .unwrap();
        assert!(second.already_stopped);
        assert!(!second.clean_shutdown);
        assert_eq!(supervisor.journal().last_sequence(), sequence);
        assert_eq!(supervisor.journal().records().len(), records);
        let shutdown_records = supervisor
            .journal()
            .records()
            .iter()
            .filter(|record| record.kind == JournalKind::SupervisorShutdown)
            .count();
        assert_eq!(shutdown_records, 1);
        let recovery_records = supervisor
            .journal()
            .records()
            .iter()
            .filter(|record| {
                record.kind == JournalKind::WorkloadRecoveryRequired
                    && record.workload_id.as_deref() == Some("w1")
            })
            .count();
        assert_eq!(recovery_records, 1);
        cleanup_paths(&state, &journal);
    }

    #[test]
    fn running_workload_shutdown_is_unclean_and_clean_snapshot_invariant_holds() {
        let (state, journal) = temp_paths("running-shutdown");
        let mut supervisor =
            RuntimeSupervisor::start(&state, &journal, policy(1, 10_000), 128).unwrap();
        supervisor
            .register_workloads(vec![workload("w1", 1, 1, 1_000)])
            .unwrap();
        let _ = supervisor.tick(None).unwrap();
        supervisor.snapshot_mut().workloads[0].state = WorkloadState::Running;
        supervisor.persist().unwrap();
        let report = supervisor.shutdown(true).unwrap();
        assert!(!report.clean_shutdown);
        assert_eq!(
            report.recovery_required_workloads,
            vec!["w1".to_string()]
        );
        assert!(report
            .reasons
            .iter()
            .any(|reason| reason.contains("in-flight running")));
        let snapshot = load_snapshot(&state).unwrap().unwrap();
        assert_eq!(snapshot.state, SupervisorState::Stopped);
        assert!(!snapshot.clean_shutdown);
        assert_eq!(snapshot.workloads[0].state, WorkloadState::RecoveryRequired);
        assert!(!snapshot.clean_shutdown);
        // A persisted stopped/clean snapshot with pending recovery is rejected.
        let mut invalid = snapshot.clone();
        invalid.state = SupervisorState::Stopped;
        invalid.clean_shutdown = true;
        invalid.pending_recovery = vec!["w1".to_string()];
        let error = save_snapshot(&state, &invalid).unwrap_err();
        assert!(error.contains("pending recovery"), "{error}");
        // And one with an unresolved active workload is also rejected.
        let mut invalid_active = snapshot.clone();
        invalid_active.clean_shutdown = true;
        invalid_active.pending_recovery.clear();
        invalid_active.workloads[0].state = WorkloadState::Running;
        let error = save_snapshot(&state, &invalid_active).unwrap_err();
        assert!(error.contains("unresolved workload"), "{error}");
        cleanup_paths(&state, &journal);
    }

    #[test]
    fn repeated_graceful_shutdown_is_idempotent_without_duplicate_records() {
        let (state, journal) = temp_paths("shutdown-idempotent");
        let mut supervisor =
            RuntimeSupervisor::start(&state, &journal, policy(1, 10_000), 128).unwrap();
        let first = supervisor.shutdown(true).unwrap();
        assert!(first.clean_shutdown);
        let sequence = supervisor.journal().last_sequence();
        let records = supervisor.journal().records().len();
        let second = supervisor
            .shutdown_with_options(ShutdownOptions::default(), None)
            .unwrap();
        assert!(second.already_stopped);
        assert!(second.clean_shutdown);
        assert_eq!(supervisor.journal().last_sequence(), sequence);
        assert_eq!(supervisor.journal().records().len(), records);
        assert_eq!(
            supervisor
                .journal()
                .records()
                .iter()
                .filter(|record| record.kind == JournalKind::SupervisorShutdown)
                .count(),
            1
        );
        cleanup_paths(&state, &journal);
    }

    #[test]
    fn shutdown_reports_unreaped_child_processes_as_unclean() {
        let (state, journal) = temp_paths("shutdown-child-cleanup");
        let mut supervisor =
            RuntimeSupervisor::start(&state, &journal, policy(1, 10_000), 128).unwrap();
        supervisor
            .register_workloads(vec![workload("w1", 1, 1, 1_000)])
            .unwrap();
        let _ = supervisor.tick(None).unwrap();
        let mut executor = LeakyCleanupExecutor { executed: false };
        let options = ShutdownOptions {
            graceful: true,
            drain_timeout_ms: 5_000,
            drain_admitted: true,
            ..ShutdownOptions::default()
        };
        let report = supervisor
            .shutdown_with_options(options, Some(&mut executor))
            .unwrap();
        assert!(executor.executed);
        assert!(!report.clean_shutdown);
        assert_eq!(report.child_processes.state, "unreaped-owned");
        assert_eq!(report.child_processes.outstanding, Some(1));
        assert!(report
            .reasons
            .iter()
            .any(|reason| reason.contains("child process")));
        cleanup_paths(&state, &journal);
    }

    #[test]
    fn shutdown_drains_terminal_journal_record_without_replaying() {
        let (state, journal) = temp_paths("shutdown-terminal-record");
        let mut supervisor =
            RuntimeSupervisor::start(&state, &journal, policy(1, 10_000), 128).unwrap();
        supervisor
            .register_workloads(vec![workload("w1", 1, 1, 1_000)])
            .unwrap();
        let _ = supervisor.tick(None).unwrap();
        supervisor.snapshot_mut().workloads[0].state = WorkloadState::Running;
        supervisor.persist().unwrap();
        let snapshot_sequence = supervisor.snapshot().sequence;
        let supervisor_id = supervisor.snapshot().supervisor_id.clone();
        let record = supervisor
            .journal
            .append(
                &supervisor_id,
                JournalKind::WorkloadCompleted,
                Some("w1".to_string()),
                None,
                None,
                Some("completed".to_string()),
                Some("completed durably before snapshot".to_string()),
            )
            .unwrap();
        assert!(record.sequence > snapshot_sequence);
        let report = supervisor.shutdown(true).unwrap();
        assert!(report.clean_shutdown, "reasons: {:?}", report.reasons);
        assert_eq!(report.drained_workloads, vec!["w1".to_string()]);
        let snapshot = load_snapshot(&state).unwrap().unwrap();
        assert_eq!(snapshot.workloads[0].state, WorkloadState::Completed);
        assert!(snapshot.clean_shutdown);
        assert_eq!(
            supervisor
                .journal()
                .records()
                .iter()
                .filter(|record| record.kind == JournalKind::WorkloadCompleted)
                .count(),
            1
        );
        cleanup_paths(&state, &journal);
    }

    #[test]
    fn startup_reconciliation_repairs_config_without_operation_idempotently() {
        let (state, journal) = startup_reconcile_workload_fixture();
        let config = std::env::temp_dir().join(format!(
            "ramforge-startup-config-repair-{}.json",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&config);
        crate::runtime_intel::restore_config_version(
            &config,
            1,
            crate::runtime_intel::AdaptationConfig {
                max_active: 4,
                max_batch_tokens: 512,
                max_prefill_tokens: 128,
                policy: "balanced".to_string(),
            },
        )
        .unwrap();
        let first = RuntimeSupervisor::start_with_config(
            &state,
            &journal,
            Some(&config),
            policy(1, 10_000),
            128,
        )
        .unwrap();
        let report = first.startup_reconciliation().unwrap().clone();
        assert!(report.consistent, "reasons: {:?}", report.failure_reasons);
        assert!(report.repaired);
        assert_eq!(report.recorded_operation_versions, vec![1]);
        assert!(report.missing_operation_versions.is_empty());
        assert!(!report.recovery_actions.is_empty());
        assert_eq!(report.repair_operation_ids.len(), 1);
        assert_eq!(first.snapshot().state, SupervisorState::Active);
        let operation_count = first.journal().records().iter().filter(|record| {
            super::super::operations::operation_record_kind(record.kind)
        }).count();
        drop(first);
        let second = RuntimeSupervisor::start_with_config(
            &state,
            &journal,
            Some(&config),
            policy(1, 10_000),
            128,
        )
        .unwrap();
        let second_report = second.startup_reconciliation().unwrap().clone();
        assert!(second_report.consistent);
        assert!(!second_report.repaired);
        assert!(second_report.recovery_actions.is_empty());
        assert!(second_report.repair_operation_ids.is_empty());
        assert_eq!(second_report.recorded_operation_versions, vec![1]);
        let second_operation_count = second.journal().records().iter().filter(|record| {
            super::super::operations::operation_record_kind(record.kind)
        }).count();
        assert_eq!(second_operation_count, operation_count);
        let registry = super::super::operations::GlobalOperationRegistry::from_journal(
            second.journal().records(),
        );
        assert!(registry.verify().is_empty());
        assert_eq!(registry.operations.len(), 1);
        assert_eq!(
            registry
                .operations
                .values()
                .next()
                .unwrap()
                .state,
            super::super::operations::GlobalOperationState::Completed
        );
        drop(second);
        cleanup_paths(&state, &journal);
        let _ = std::fs::remove_file(&config);
    }

    #[test]
    fn startup_reconciliation_rolls_back_pending_adaptation_transaction() {
        let (state, journal) = startup_reconcile_workload_fixture();
        let config = std::env::temp_dir().join(format!(
            "ramforge-startup-config-adapt-{}.json",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&config);
        let baseline_config = crate::runtime_intel::AdaptationConfig {
            max_active: 4,
            max_batch_tokens: 512,
            max_prefill_tokens: 256,
            policy: "balanced".to_string(),
        };
        crate::runtime_intel::restore_config_version(&config, 0, baseline_config.clone()).unwrap();
        let store = crate::runtime_intel::ConfigStore::new(&config);
        let bundle = crate::runtime_intel::AdaptationBundle {
            schema_version: crate::runtime_intel::ADAPTATION_SCHEMA_VERSION,
            proposal_id: "p1".to_string(),
            operation_id: "op-startup".to_string(),
            base_version: 0,
            workload_scope: "smollm2".to_string(),
            authorization: "test".to_string(),
            reversible: true,
            expiry_unix_ms: None,
            changes: vec![crate::runtime_intel::AdaptationChange {
                parameter: super::super::unified::AdaptationParameter::PrefillBudgetTokens,
                from: 256,
                to: 128,
                min_value: 1,
                max_value: 4096,
                confidence_bps: 9_000,
                evidence_count: 6,
                stale: false,
                resource_delta_host_bytes: 0,
                resource_delta_vram_bytes: 0,
            }],
        };
        let baseline = store.load().unwrap();
        crate::runtime_intel::begin_adaptation_operation(&journal, &bundle, &baseline).unwrap();
        let outcome = crate::runtime_intel::execute_adaptation(
            &bundle,
            &store,
            &crate::runtime_intel::AdaptationSnapshot {
                host_budget_bytes: 10_000,
                host_used_bytes: 0,
                vram_budget_bytes: 0,
                vram_used_bytes: 0,
                decode_latency_ok: true,
                recovery_pending: false,
                min_confidence_bps: 6_000,
                min_evidence_count: 3,
            },
            false,
        )
        .unwrap();
        assert_eq!(outcome.state, crate::runtime_intel::AdaptationOutcomeState::Applied);
        assert_eq!(store.load().unwrap().version, 1);
        // Crash before finish_adaptation_operation: startup must roll back to
        // the durable baseline and close the original operation.
        let first = RuntimeSupervisor::start_with_config(
            &state,
            &journal,
            Some(&config),
            policy(1, 10_000),
            128,
        )
        .unwrap();
        let report = first.startup_reconciliation().unwrap().clone();
        assert!(report.consistent, "reasons: {:?}", report.failure_reasons);
        assert!(report.repaired);
        assert!(report.pending_adaptations.is_empty());
        assert!(report.missing_operation_versions.is_empty());
        assert!(!report.recovery_actions.is_empty());
        let effective = store.load().unwrap();
        assert_eq!(effective.config, baseline_config);
        assert!(effective.version >= 1);
        let registry = super::super::operations::GlobalOperationRegistry::from_journal(
            first.journal().records(),
        );
        assert!(registry.verify().is_empty());
        assert_eq!(
            registry.get("op-startup").unwrap().state,
            super::super::operations::GlobalOperationState::Failed
        );
        assert!(registry
            .operations
            .values()
            .any(|operation| operation.source == "reconcile"
                && operation.state == super::super::operations::GlobalOperationState::Completed));
        drop(first);
        let repair_ops_before = 1usize;
        let second = RuntimeSupervisor::start_with_config(
            &state,
            &journal,
            Some(&config),
            policy(1, 10_000),
            128,
        )
        .unwrap();
        let second_report = second.startup_reconciliation().unwrap().clone();
        assert!(second_report.consistent, "reasons: {:?}", second_report.failure_reasons);
        assert!(!second_report.repaired);
        assert!(second_report.recovery_actions.is_empty());
        let registry2 = super::super::operations::GlobalOperationRegistry::from_journal(
            second.journal().records(),
        );
        assert_eq!(
            registry2
                .operations
                .values()
                .filter(|operation| operation.source == "reconcile")
                .count(),
            repair_ops_before
        );
        assert_eq!(store.load().unwrap().config, baseline_config);
        drop(second);
        cleanup_paths(&state, &journal);
        let _ = std::fs::remove_file(&config);
    }

    #[test]
    fn startup_reconciliation_fails_closed_on_incomplete_operation_and_degraded_journal() {
        let (state, journal) = startup_reconcile_workload_fixture();
        let mut writable = DurableJournal::open(&journal, 128).unwrap();
        let mut operation = super::super::operations::GlobalOperationRecord::proposal(
            "pending-custom",
            "pending-custom:proposal",
            "w-custom",
            super::super::unified::GlobalOperationKind::RecoveryRestart,
            "test",
            writable.last_sequence().saturating_add(1),
            None,
        );
        operation.authorization = Some("test".to_string());
        writable
            .append(
                "test",
                JournalKind::OperationProposed,
                Some("w-custom".to_string()),
                None,
                Some("pending-custom".to_string()),
                Some("proposed".to_string()),
                Some(serde_json::to_string(&operation).unwrap()),
            )
            .unwrap();
        drop(writable);
        let first = RuntimeSupervisor::start(&state, &journal, policy(1, 10_000), 128).unwrap();
        let report = first.startup_reconciliation().unwrap().clone();
        assert!(!report.consistent);
        assert_eq!(first.snapshot().state, SupervisorState::RecoveryRequired);
        assert!(report
            .failure_reasons
            .iter()
            .any(|reason| reason.contains("incomplete")));
        assert!(report.repair_operation_ids.is_empty());
        let op_records_before = first
            .journal()
            .records()
            .iter()
            .filter(|record| super::super::operations::operation_record_kind(record.kind))
            .count();
        drop(first);
        let second = RuntimeSupervisor::start(&state, &journal, policy(1, 10_000), 128).unwrap();
        assert!(!second.startup_reconciliation().unwrap().consistent);
        assert_eq!(second.snapshot().state, SupervisorState::RecoveryRequired);
        let op_records_after = second
            .journal()
            .records()
            .iter()
            .filter(|record| super::super::operations::operation_record_kind(record.kind))
            .count();
        assert_eq!(op_records_before, op_records_after);
        drop(second);
        cleanup_paths(&state, &journal);

        let (state_corrupt, journal_corrupt) =
            startup_reconcile_workload_fixture();
        std::fs::write(&journal_corrupt, "not-json\n").unwrap();
        let degraded = RuntimeSupervisor::start(
            &state_corrupt,
            &journal_corrupt,
            policy(1, 10_000),
            128,
        )
        .unwrap();
        let degraded_report = degraded.startup_reconciliation().unwrap().clone();
        assert!(!degraded_report.consistent);
        assert!(degraded_report.journal_degraded);
        assert_eq!(degraded.snapshot().state, SupervisorState::Degraded);
        assert!(!degraded_report
            .failure_reasons
            .is_empty());
        drop(degraded);
        let degraded2 = RuntimeSupervisor::start(
            &state_corrupt,
            &journal_corrupt,
            policy(1, 10_000),
            128,
        )
        .unwrap();
        assert!(!degraded2.startup_reconciliation().unwrap().consistent);
        assert_eq!(degraded2.snapshot().state, SupervisorState::Degraded);
        drop(degraded2);
        cleanup_paths(&state_corrupt, &journal_corrupt);
    }

    #[test]
    fn startup_reconciliation_fails_closed_on_bad_baseline_and_preserves_pending_recovery() {
        let (state, journal) = startup_reconcile_workload_fixture();
        let config = std::env::temp_dir().join(format!(
            "ramforge-startup-config-bad-{}.json",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&config);
        crate::runtime_intel::restore_config_version(
            &config,
            1,
            crate::runtime_intel::AdaptationConfig::default(),
        )
        .unwrap();
        let mut writable = DurableJournal::open(&journal, 128).unwrap();
        let mut operation = super::super::operations::GlobalOperationRecord::proposal(
            "bad-pending",
            "bad-pending:proposal",
            "smollm2",
            super::super::unified::GlobalOperationKind::RecoveryIntervene,
            "adaptation.controller",
            writable.last_sequence().saturating_add(1),
            None,
        );
        operation.authorization = Some("test".to_string());
        operation.context = Some("not-a-config".to_string());
        writable
            .append(
                "adaptation-controller",
                JournalKind::OperationProposed,
                Some("smollm2".to_string()),
                None,
                Some("bad-pending".to_string()),
                Some("proposed".to_string()),
                Some(serde_json::to_string(&operation).unwrap()),
            )
            .unwrap();
        drop(writable);
        // Create an interrupted supervisor snapshot carrying a completed
        // workload plus a RecoveryRequired workload and pending recovery.
        let mut supervisor =
            RuntimeSupervisor::start_with_config(&state, &journal, Some(&config), policy(1, 10_000), 128)
                .unwrap();
        // Startup must already fail closed because of the undecodable baseline.
        assert!(!supervisor.startup_reconciliation().unwrap().consistent);
        assert_eq!(supervisor.snapshot().state, SupervisorState::RecoveryRequired);
        assert!(supervisor
            .startup_reconciliation()
            .unwrap()
            .failure_reasons
            .iter()
            .any(|reason| reason.contains("undecodable")));
        // No configuration mutation occurred.
        assert_eq!(
            crate::runtime_intel::ConfigStore::new(&config)
                .load()
                .unwrap()
                .version,
            1
        );
        // Add and persist recovery-preservation state after startup.
        {
            let snapshot = supervisor.snapshot_mut();
            snapshot.workloads.push(workload("recovered", 1, 1, 1_000));
            snapshot.workloads[0].state = WorkloadState::RecoveryRequired;
            snapshot.workloads[0].recovery_required = true;
            snapshot.pending_recovery.push("recovered".to_string());
        }
        supervisor.persist().unwrap();
        drop(supervisor);
        let mut restarted = RuntimeSupervisor::start_with_config(
            &state,
            &journal,
            Some(&config),
            policy(1, 10_000),
            128,
        )
        .unwrap();
        assert_eq!(restarted.snapshot().state, SupervisorState::RecoveryRequired);
        assert!(restarted
            .snapshot()
            .pending_recovery
            .contains(&"recovered".to_string()));
        assert_eq!(
            restarted
                .snapshot()
                .workloads
                .iter()
                .find(|workload| workload.workload_id == "recovered")
                .unwrap()
                .state,
            WorkloadState::RecoveryRequired
        );
        let authorization_error = restarted
            .authorize_recovery("recovered", RecoveryMode::RestartFromBeginning, "   ")
            .unwrap_err();
        assert!(
            authorization_error.contains("explicit authorization"),
            "{authorization_error}"
        );
        assert_eq!(
            restarted
                .snapshot()
                .workloads
                .iter()
                .find(|workload| workload.workload_id == "recovered")
                .unwrap()
                .state,
            WorkloadState::RecoveryRequired
        );
        assert_eq!(
            restarted
                .journal()
                .records()
                .iter()
                .filter(|record| record.kind == JournalKind::WorkloadRecoveryAuthorized)
                .count(),
            0
        );
        drop(restarted);
        cleanup_paths(&state, &journal);
        let _ = std::fs::remove_file(&config);
    }

    #[test]
    fn startup_reconciliation_resumes_interrupted_repair_authorization() {
        let (state, journal) = startup_reconcile_workload_fixture();
        let config = std::env::temp_dir().join(format!(
            "ramforge-startup-config-resume-{}.json",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&config);
        crate::runtime_intel::restore_config_version(
            &config,
            1,
            crate::runtime_intel::AdaptationConfig::default(),
        )
        .unwrap();
        // Crash after the durable repair authorization record is appended but
        // before the repair completion record.
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut journal = DurableJournal::open(&journal, 128).unwrap();
            crate::runtime_intel::reconcile_runtime_state_locked(
                Some(&config),
                &mut journal,
                "test-supervisor",
                None,
                true,
                "test-reconcile",
                &mut |phase| {
                    if phase == "reconcile-after-repair-authorized" {
                        panic!("simulated child exit after repair authorization");
                    }
                },
            )
        }));
        assert!(result.is_err());
        let journal_after_crash = DurableJournal::open(&journal, 128).unwrap();
        let registry = super::super::operations::GlobalOperationRegistry::from_journal(
            journal_after_crash.records(),
        );
        assert!(registry.verify().is_empty());
        assert!(registry.active().iter().any(|operation| {
            operation.source == "reconcile"
                && operation.state == super::super::operations::GlobalOperationState::Authorized
        }));
        let state_after_crash = crate::runtime_intel::ConfigStore::new(&config)
            .load()
            .unwrap();
        assert_eq!(state_after_crash.version, 1);
        let resumed = RuntimeSupervisor::start_with_config(
            &state,
            &journal,
            Some(&config),
            policy(1, 10_000),
            128,
        )
        .unwrap();
        let report = resumed.startup_reconciliation().unwrap().clone();
        assert!(report.consistent, "reasons: {:?}", report.failure_reasons);
        assert!(report.repaired);
        assert!(report.missing_operation_versions.is_empty());
        assert!(report.pending_adaptations.is_empty());
        let registry2 = super::super::operations::GlobalOperationRegistry::from_journal(
            resumed.journal().records(),
        );
        assert!(registry2.verify().is_empty());
        assert!(registry2.active().is_empty());
        assert_eq!(
            registry2
                .operations
                .values()
                .filter(|operation| {
                    operation.source == "reconcile"
                        && operation.state
                            == super::super::operations::GlobalOperationState::Completed
                })
                .count(),
            1
        );
        assert_eq!(
            registry2
                .operations
                .values()
                .filter(|operation| operation.source == "reconcile")
                .count(),
            1
        );
        let operation_record_count = resumed
            .journal()
            .records()
            .iter()
            .filter(|record| super::super::operations::operation_record_kind(record.kind))
            .count();
        drop(resumed);
        let second = RuntimeSupervisor::start_with_config(
            &state,
            &journal,
            Some(&config),
            policy(1, 10_000),
            128,
        )
        .unwrap();
        assert!(second.startup_reconciliation().unwrap().consistent);
        assert!(!second.startup_reconciliation().unwrap().repaired);
        assert_eq!(
            second
                .journal()
                .records()
                .iter()
                .filter(|record| {
                    super::super::operations::operation_record_kind(record.kind)
                })
                .count(),
            operation_record_count
        );
        drop(second);
        cleanup_paths(&state, &journal);
        let _ = std::fs::remove_file(&config);
    }

    #[test]
    fn startup_reconciliation_fails_closed_on_inconsistent_operation_record_and_unreadable_config() {
        let (state, journal) = startup_reconcile_workload_fixture();
        let config = std::env::temp_dir().join(format!(
            "ramforge-startup-config-inconsistent-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&config);
        crate::runtime_intel::restore_config_version(&config, 1, crate::runtime_intel::AdaptationConfig::default())
            .unwrap();
        // Give the config a matching completed operation only in a separate
        // clean journal path: here use a fresh state/journal for the bad
        // operation record case.
        let (state_bad, journal_bad) = startup_reconcile_workload_fixture();
        let config_bad = std::env::temp_dir().join(format!(
            "ramforge-startup-config-bad-record-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&config_bad);
        crate::runtime_intel::restore_config_version(&config_bad, 0, crate::runtime_intel::AdaptationConfig::default())
            .unwrap();
        let mut writable = DurableJournal::open(&journal_bad, 128).unwrap();
        writable
            .append(
                "test",
                JournalKind::OperationProposed,
                Some("runtime-config".to_string()),
                None,
                Some("broken-op".to_string()),
                Some("proposed".to_string()),
                Some("{not-valid-operation-json".to_string()),
            )
            .unwrap();
        drop(writable);
        let supervisor = RuntimeSupervisor::start_with_config(
            &state_bad,
            &journal_bad,
            Some(&config_bad),
            policy(1, 10_000),
            128,
        )
        .unwrap();
        let report = supervisor.startup_reconciliation().unwrap().clone();
        assert!(!report.consistent);
        assert_eq!(supervisor.snapshot().state, SupervisorState::RecoveryRequired);
        assert!(!report.registry_problems.is_empty());
        assert!(report
            .failure_reasons
            .iter()
            .any(|reason| reason.contains("operation registry")));
        assert!(report.repair_operation_ids.is_empty());
        assert_eq!(
            crate::runtime_intel::ConfigStore::new(&config_bad)
                .load()
                .unwrap()
                .version,
            0
        );
        drop(supervisor);
        cleanup_paths(&state_bad, &journal_bad);
        let _ = std::fs::remove_file(&config_bad);

        // Unreadable configuration path (a directory) fails closed explicitly.
        let (state_dir, journal_dir) = startup_reconcile_workload_fixture();
        let config_dir = std::env::temp_dir().join(format!(
            "ramforge-startup-config-dir-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&config_dir);
        std::fs::create_dir_all(&config_dir).unwrap();
        let supervisor = RuntimeSupervisor::start_with_config(
            &state_dir,
            &journal_dir,
            Some(&config_dir),
            policy(1, 10_000),
            128,
        )
        .unwrap();
        let report = supervisor.startup_reconciliation().unwrap().clone();
        assert!(!report.consistent);
        assert_eq!(supervisor.snapshot().state, SupervisorState::RecoveryRequired);
        assert!(!report.config_checked);
        assert!(report
            .failure_reasons
            .iter()
            .any(|reason| reason.contains("configuration store load failed")));
        assert!(report.repair_operation_ids.is_empty());
        drop(supervisor);
        cleanup_paths(&state_dir, &journal_dir);
        let _ = std::fs::remove_dir_all(&config_dir);
        cleanup_paths(&state, &journal);
        let _ = std::fs::remove_file(&config);
    }

    #[test]
    fn startup_reconciliation_preserves_completed_work_without_replay() {
        let (state, journal) = startup_reconcile_workload_fixture();
        let mut supervisor =
            RuntimeSupervisor::start(&state, &journal, policy(1, 10_000), 128).unwrap();
        supervisor
            .register_workloads(vec![workload("w1", 1, 1, 1_000)])
            .unwrap();
        let mut executor = FakeExecutor {
            fail: Vec::new(),
            tokens: 4,
        };
        let tick = supervisor.tick(Some(&mut executor)).unwrap();
        assert_eq!(tick.completed, vec!["w1".to_string()]);
        let shutdown = supervisor.shutdown(true).unwrap();
        assert!(shutdown.clean_shutdown);
        let completed_records = supervisor
            .journal()
            .records()
            .iter()
            .filter(|record| {
                record.kind == JournalKind::WorkloadCompleted
                    && record.workload_id.as_deref() == Some("w1")
            })
            .count();
        let intent_records = supervisor
            .journal()
            .records()
            .iter()
            .filter(|record| {
                record.kind == JournalKind::WorkloadIntent
                    && record.workload_id.as_deref() == Some("w1")
            })
            .count();
        assert_eq!(completed_records, 1);
        assert_eq!(intent_records, 1);
        drop(supervisor);
        let restarted = RuntimeSupervisor::start_with_config(
            &state,
            &journal,
            None,
            policy(1, 10_000),
            128,
        )
        .unwrap();
        let workload = restarted
            .snapshot()
            .workloads
            .iter()
            .find(|workload| workload.workload_id == "w1")
            .unwrap();
        assert_eq!(workload.state, WorkloadState::Completed);
        assert_eq!(workload.served_tokens, 4);
        assert_eq!(
            restarted
                .journal()
                .records()
                .iter()
                .filter(|record| {
                    record.kind == JournalKind::WorkloadCompleted
                        && record.workload_id.as_deref() == Some("w1")
                })
                .count(),
            1
        );
        assert_eq!(
            restarted
                .journal()
                .records()
                .iter()
                .filter(|record| {
                    record.kind == JournalKind::WorkloadIntent
                        && record.workload_id.as_deref() == Some("w1")
                })
                .count(),
            1
        );
        assert_eq!(restarted.snapshot().state, SupervisorState::Active);
        drop(restarted);
        cleanup_paths(&state, &journal);
    }

    #[cfg(unix)]
    #[test]
    fn startup_reconciliation_repair_failure_fails_closed_without_claiming_consistency() {
        use std::os::unix::fs::PermissionsExt;
        let (state, journal) = startup_reconcile_workload_fixture();
        let dir = std::env::temp_dir().join(format!(
            "ramforge-startup-repair-fail-dir-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let config = dir.join("config.json");
        let baseline_config = crate::runtime_intel::AdaptationConfig {
            max_active: 4,
            max_batch_tokens: 512,
            max_prefill_tokens: 256,
            policy: "balanced".to_string(),
        };
        crate::runtime_intel::restore_config_version(&config, 0, baseline_config).unwrap();
        let store = crate::runtime_intel::ConfigStore::new(&config);
        let baseline = store.load().unwrap();
        let bundle = crate::runtime_intel::AdaptationBundle {
            schema_version: crate::runtime_intel::ADAPTATION_SCHEMA_VERSION,
            proposal_id: "p-fail".to_string(),
            operation_id: "op-fail".to_string(),
            base_version: 0,
            workload_scope: "smollm2".to_string(),
            authorization: "test".to_string(),
            reversible: true,
            expiry_unix_ms: None,
            changes: vec![crate::runtime_intel::AdaptationChange {
                parameter: super::super::unified::AdaptationParameter::PrefillBudgetTokens,
                from: 256,
                to: 128,
                min_value: 1,
                max_value: 4096,
                confidence_bps: 9_000,
                evidence_count: 6,
                stale: false,
                resource_delta_host_bytes: 0,
                resource_delta_vram_bytes: 0,
            }],
        };
        crate::runtime_intel::begin_adaptation_operation(&journal, &bundle, &baseline).unwrap();
        let outcome = crate::runtime_intel::execute_adaptation(
            &bundle,
            &store,
            &crate::runtime_intel::AdaptationSnapshot {
                host_budget_bytes: 10_000,
                host_used_bytes: 0,
                vram_budget_bytes: 0,
                vram_used_bytes: 0,
                decode_latency_ok: true,
                recovery_pending: false,
                min_confidence_bps: 6_000,
                min_evidence_count: 3,
            },
            false,
        )
        .unwrap();
        assert_eq!(outcome.state, crate::runtime_intel::AdaptationOutcomeState::Applied);
        assert_eq!(store.load().unwrap().version, 1);
        let mut perms = std::fs::metadata(&dir).unwrap().permissions();
        perms.set_mode(0o555);
        std::fs::set_permissions(&dir, perms).unwrap();
        let supervisor = RuntimeSupervisor::start_with_config(
            &state,
            &journal,
            Some(&config),
            policy(1, 10_000),
            128,
        )
        .unwrap();
        let report = supervisor.startup_reconciliation().unwrap().clone();
        // Restore directory permissions before assertions/cleanup.
        let mut perms = std::fs::metadata(&dir).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&dir, perms).unwrap();
        assert!(!report.consistent);
        assert_eq!(supervisor.snapshot().state, SupervisorState::RecoveryRequired);
        assert!(report.pending_adaptations.contains(&"op-fail".to_string()));
        assert!(report.repair_operation_ids.is_empty());
        assert!(report
            .failure_reasons
            .iter()
            .any(|reason| reason.contains("repair failed") || reason.contains("rollback repair failed")));
        let registry = super::super::operations::GlobalOperationRegistry::from_journal(
            supervisor.journal().records(),
        );
        assert!(registry.verify().is_empty());
        assert_eq!(
            registry.get("op-fail").unwrap().state,
            super::super::operations::GlobalOperationState::Authorized
        );
        assert!(registry
            .operations
            .values()
            .any(|operation| operation.source == "reconcile"
                && operation.state == super::super::operations::GlobalOperationState::Failed));
        // Configuration remains at the candidate version because the repair
        // failed before mutation; no false consistency is claimed.
        let after = store.load().unwrap();
        assert_eq!(after.version, 1);
        assert_eq!(after.config.max_prefill_tokens, 128);
        drop(supervisor);
        cleanup_paths(&state, &journal);
        let _ = std::fs::remove_dir_all(&dir);
    }

}
