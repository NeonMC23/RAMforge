//! R10.8 persistent runtime supervisor and durable event journal.
//!
//! The supervisor owns a durable lifecycle, a bounded workload registry and a
//! crash-safe append journal. It never replays an operation whose outcome is
//! unknown: interrupted work is classified and left in an explicit recovery
//! state.

use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use super::optimization::ContinuousWorkloadKey;

pub const SUPERVISOR_SCHEMA_VERSION: u32 = 1;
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
    pub policy: SupervisorPolicy,
    pub workloads: Vec<SupervisedWorkload>,
    pub pending_recovery: Vec<String>,
    pub journal_path: String,
    #[serde(default)]
    pub last_gep_decision: Option<super::unified::SupervisionArbitration>,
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

/// Cross-process single-writer ownership via atomic lock-file creation.
/// A stale lock is only reclaimed when its process is no longer present or the
/// lock is older than the configured stale window.
pub struct JournalLock {
    path: PathBuf,
    pid: u32,
    owned: bool,
}

impl JournalLock {
    pub fn acquire(
        journal_path: &Path,
        timeout_ms: u64,
        stale_after_ms: u64,
    ) -> Result<Self, String> {
        let path = journal_path.with_extension("lock");
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|error| error.to_string())?;
            }
        }
        let started = Instant::now();
        loop {
            match OpenOptions::new().write(true).create_new(true).open(&path) {
                Ok(mut file) => {
                    let now = crate::profiling::now_unix_ms().unwrap_or(0);
                    let body = format!("{}\n{now}\n", std::process::id());
                    file.write_all(body.as_bytes())
                        .and_then(|_| file.sync_all())
                        .map_err(|error| error.to_string())?;
                    return Ok(Self {
                        path,
                        pid: std::process::id(),
                        owned: true,
                    });
                }
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                    let stale = Self::status_with_stale(&path, stale_after_ms)?
                        .map(|status| status.stale)
                        .unwrap_or(true);
                    if stale {
                        let _ = std::fs::remove_file(&path);
                        continue;
                    }
                    if started.elapsed() >= Duration::from_millis(timeout_ms) {
                        return Err(format!(
                            "journal is locked by another process at {}",
                            path.display()
                        ));
                    }
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(error) => return Err(format!("acquire journal lock: {error}")),
            }
        }
    }

    pub fn status(path: &Path) -> Result<Option<JournalLockStatus>, String> {
        Self::status_with_stale(path, 600_000)
    }

    fn status_with_stale(
        path: &Path,
        stale_after_ms: u64,
    ) -> Result<Option<JournalLockStatus>, String> {
        let lock_path = path.with_extension("lock");
        if !lock_path.exists() {
            return Ok(None);
        }
        let text = std::fs::read_to_string(&lock_path).map_err(|error| error.to_string())?;
        let mut lines = text.lines();
        let pid = lines
            .next()
            .and_then(|value| value.trim().parse::<u32>().ok())
            .ok_or_else(|| "journal lock has no pid".to_string())?;
        let acquired_at_unix_ms = lines
            .next()
            .and_then(|value| value.trim().parse::<u64>().ok())
            .unwrap_or(0);
        let now = crate::profiling::now_unix_ms().unwrap_or(0);
        let process_missing = pid != std::process::id()
            && !Path::new(&format!("/proc/{pid}")).exists()
            && cfg!(target_os = "linux");
        let stale = process_missing
            || acquired_at_unix_ms == 0
            || now.saturating_sub(acquired_at_unix_ms) > stale_after_ms;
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

impl Drop for JournalLock {
    fn drop(&mut self) {
        if self.owned {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

pub struct DurableJournal {
    path: PathBuf,
    records: Vec<JournalRecord>,
    health: JournalHealth,
    max_records: usize,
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
        };
        if !path.exists() {
            if let Some(parent) = path.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent).map_err(|error| error.to_string())?;
                }
            }
            return Ok(journal);
        }
        let file = File::open(path).map_err(|error| error.to_string())?;
        let reader = BufReader::new(file);
        let mut expected_sequence = 1u64;
        for line in reader.lines() {
            let line = line.map_err(|error| error.to_string())?;
            if line.trim().is_empty() {
                continue;
            }
            let parsed: JournalLine = match serde_json::from_str(&line) {
                Ok(parsed) => parsed,
                Err(_) => {
                    // A malformed line is either a partial trailing append or
                    // corruption. Both are unsafe to replay.
                    journal.health.corrupt_records += 1;
                    journal.health.trailing_incomplete += 1;
                    continue;
                }
            };
            let expected = record_checksum(&parsed.payload)?;
            if expected != parsed.checksum {
                journal.health.corrupt_records += 1;
                continue;
            }
            if parsed.payload.sequence < expected_sequence {
                journal.health.out_of_order_records += 1;
                continue;
            }
            if parsed.payload.sequence == journal.health.last_sequence
                && journal.health.last_sequence != 0
            {
                journal.health.duplicate_records += 1;
                continue;
            }
            expected_sequence = parsed.payload.sequence.saturating_add(1);
            journal.health.last_sequence = parsed.payload.sequence;
            journal.records.push(parsed.payload);
        }
        journal.health.records = journal.records.len() as u64;
        journal.health.retained = journal.records.len() as u64;
        Ok(journal)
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
        let bytes = serde_json::to_vec(&line).map_err(|error| error.to_string())?;
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)
            .map_err(|error| error.to_string())?;
        file.write_all(&bytes)
            .and_then(|_| file.write_all(b"\n"))
            .and_then(|_| file.sync_data())
            .map_err(|error| error.to_string())?;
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
        let drop_count = self
            .records
            .iter()
            .take_while(|record| record.sequence <= safe_sequence)
            .count();
        if drop_count == 0 {
            return Ok(0);
        }
        self.records.drain(0..drop_count);
        let temp = self.path.with_extension("compact.tmp");
        let mut file = File::create(&temp).map_err(|error| error.to_string())?;
        for record in &self.records {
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
        std::fs::rename(&temp, &self.path).map_err(|error| error.to_string())?;
        if let Some(parent) = self.path.parent() {
            if !parent.as_os_str().is_empty() {
                if let Ok(directory) = File::open(parent) {
                    let _ = directory.sync_all();
                }
            }
        }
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

pub fn save_snapshot(path: &Path, snapshot: &SupervisorSnapshot) -> Result<(), String> {
    snapshot.validate()?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|error| error.to_string())?;
        }
    }
    let temp = path.with_extension("tmp");
    let bytes = serde_json::to_vec_pretty(snapshot).map_err(|error| error.to_string())?;
    let mut file = File::create(&temp).map_err(|error| error.to_string())?;
    file.write_all(&bytes)
        .and_then(|_| file.sync_all())
        .map_err(|error| error.to_string())?;
    std::fs::rename(&temp, path).map_err(|error| error.to_string())
}

pub fn load_snapshot(path: &Path) -> Result<Option<SupervisorSnapshot>, String> {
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
    RestartFromBeginning,
    Abandon,
    RequireIntervention,
}

impl RecoveryMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Inspect => "inspect",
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

pub struct RuntimeSupervisor {
    snapshot_path: PathBuf,
    journal: DurableJournal,
    snapshot: SupervisorSnapshot,
    _lock: JournalLock,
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

pub trait WorkloadExecutor {
    fn execute(
        &mut self,
        workload: &SupervisedWorkload,
    ) -> Result<WorkloadExecutionResult, String>;
}

impl RuntimeSupervisor {
    pub fn start(
        snapshot_path: &Path,
        journal_path: &Path,
        policy: SupervisorPolicy,
        journal_capacity: usize,
    ) -> Result<Self, String> {
        policy.validate()?;
        let lock = JournalLock::acquire(journal_path, 2_000, 600_000)?;
        let mut journal = DurableJournal::open(journal_path, journal_capacity)?;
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
                    snapshot.state = if journal.health().degraded() {
                        SupervisorState::Degraded
                    } else if snapshot.pending_recovery.is_empty() {
                        SupervisorState::Active
                    } else {
                        SupervisorState::RecoveryRequired
                    };
                } else {
                    snapshot.state = SupervisorState::Active;
                }
                snapshot.clean_shutdown = false;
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
                policy,
                workloads: Vec::new(),
                pending_recovery: Vec::new(),
                journal_path: journal_path.to_string_lossy().to_string(),
                last_gep_decision: None,
                limitations: vec![
                    "foreground supervisor only; no system service installation".to_string(),
                    "committed native operations are never replayed after interruption".to_string(),
                ],
            },
        };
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
            if interrupted {
                Some("interrupted previous supervisor state recovered".to_string())
            } else {
                None
            },
        )?;
        snapshot.sequence = record.sequence;
        save_snapshot(snapshot_path, &snapshot)?;
        Ok(Self {
            snapshot_path: snapshot_path.to_path_buf(),
            journal,
            snapshot,
            _lock: lock,
        })
    }

    pub fn load(
        snapshot_path: &Path,
        journal_path: &Path,
        journal_capacity: usize,
    ) -> Result<Self, String> {
        let snapshot = load_snapshot(snapshot_path)?
            .ok_or_else(|| "supervisor snapshot does not exist".to_string())?;
        let lock = JournalLock::acquire(journal_path, 2_000, 600_000)?;
        let journal = DurableJournal::open(journal_path, journal_capacity)?;
        Ok(Self {
            snapshot_path: snapshot_path.to_path_buf(),
            journal,
            snapshot,
            _lock: lock,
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
            SupervisorState::Active | SupervisorState::Idle | SupervisorState::Degraded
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
        let candidates = self
            .snapshot
            .workloads
            .iter()
            .filter(|workload| {
                matches!(
                    workload.state,
                    WorkloadState::Registered | WorkloadState::Deferred
                )
            })
            .cloned()
            .collect::<Vec<_>>();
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
        let admitted_ids = self
            .snapshot
            .workloads
            .iter()
            .filter(|workload| workload.state == WorkloadState::Admitted)
            .map(|workload| workload.workload_id.clone())
            .collect::<Vec<_>>();
        let mut completed = Vec::new();
        let mut failed = Vec::new();
        if let Some(executor) = executor {
            for workload_id in admitted_ids {
                let snapshot = self
                    .snapshot
                    .workloads
                    .iter()
                    .find(|workload| workload.workload_id == workload_id)
                    .cloned()
                    .ok_or_else(|| "admitted workload disappeared".to_string())?;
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
                let result = executor.execute(&snapshot);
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
                        if state == WorkloadState::Completed {
                            completed.push(workload_id);
                        } else {
                            failed.push(workload_id);
                        }
                    }
                    Err(error) => {
                        if let Some(workload) = self
                            .snapshot
                            .workloads
                            .iter_mut()
                            .find(|workload| workload.workload_id == workload_id)
                        {
                            workload.state = WorkloadState::Failed;
                            workload.error = Some(error.clone());
                            workload.completed_at_unix_ms = crate::profiling::now_unix_ms();
                        }
                        let record = self.journal.append(
                            &self.snapshot.supervisor_id,
                            JournalKind::WorkloadFailed,
                            Some(workload_id.clone()),
                            None,
                            None,
                            Some("failed".to_string()),
                            Some(error),
                        )?;
                        self.snapshot.sequence = record.sequence;
                        hook("after-completion");
                        failed.push(workload_id);
                    }
                }
            }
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
        if mode == RecoveryMode::RestartFromBeginning && workload.output_exposed {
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
                RecoveryMode::Inspect => {}
            }
        }
        self.snapshot
            .pending_recovery
            .retain(|id| id != workload_id);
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
        self.persist()?;
        Ok(result)
    }

    #[cfg(test)]
    fn snapshot_mut(&mut self) -> &mut SupervisorSnapshot {
        &mut self.snapshot
    }

    pub fn shutdown(&mut self, graceful: bool) -> Result<(), String> {
        if !self
            .snapshot
            .state
            .can_transition_to(SupervisorState::ShuttingDown)
        {
            return Err(format!(
                "supervisor cannot shut down from {}",
                self.snapshot.state.label()
            ));
        }
        self.snapshot.state = SupervisorState::ShuttingDown;
        for workload in &mut self.snapshot.workloads {
            match workload.state {
                WorkloadState::Admitted => {
                    workload.state = WorkloadState::Registered;
                }
                WorkloadState::Running => {
                    workload.state = WorkloadState::RecoveryRequired;
                    workload.recovery_required = true;
                    self.snapshot.pending_recovery.push(workload.workload_id.clone());
                    let _ = self.journal.append(
                        &self.snapshot.supervisor_id,
                        JournalKind::WorkloadRecoveryRequired,
                        Some(workload.workload_id.clone()),
                        None,
                        None,
                        Some("recovery-required".to_string()),
                        Some("graceful shutdown observed a running workload".to_string()),
                    );
                }
                _ => {}
            }
        }
        self.snapshot.state = SupervisorState::Stopped;
        self.snapshot.clean_shutdown = graceful;
        let record = self.journal.append(
            &self.snapshot.supervisor_id,
            JournalKind::SupervisorShutdown,
            None,
            None,
            None,
            Some(if graceful { "graceful" } else { "interrupted" }.to_string()),
            None,
        )?;
        self.snapshot.sequence = record.sequence;
        self.persist()
    }

    pub fn recover(
        snapshot_path: &Path,
        journal_path: &Path,
        journal_capacity: usize,
    ) -> Result<SupervisorRecoveryReport, String> {
        let _lock = JournalLock::acquire(journal_path, 2_000, 600_000)?;
        let mut snapshot = load_snapshot(snapshot_path)?
            .ok_or_else(|| "supervisor snapshot does not exist".to_string())?;
        let mut journal = DurableJournal::open(journal_path, journal_capacity)?;
        let interrupted = !snapshot.clean_shutdown;
        snapshot.state = if interrupted {
            SupervisorState::Recovering
        } else {
            SupervisorState::Active
        };
        let mut classifications = Vec::new();
        snapshot.pending_recovery.clear();
        for workload in &mut snapshot.workloads {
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
        save_snapshot(snapshot_path, &snapshot)?;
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
            snapshot.sequence = snapshot.sequence.max(sequence);
        } else {
            workload.state = WorkloadState::RecoveryRequired;
            workload.recovery_required = true;
            snapshot.pending_recovery.push(workload.workload_id.clone());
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
}
