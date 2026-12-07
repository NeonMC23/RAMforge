//! Bounded persistent evidence for R7-R9 runtime decisions and measurements.

use serde::{Deserialize, Serialize};

use super::io::ReadPipelineReport;
use super::scheduler::SchedulerPolicy;
use super::shadow_planner::ShadowPlan;

pub const RUNTIME_REGISTRY_SCHEMA_VERSION: u32 = 1;
pub const MAX_SCHEDULER_RUNS: usize = 2_000;
pub const MAX_RESIDENCY_RUNS: usize = 5_000;
pub const MAX_RESIDENCY_PLANS: usize = 2_000;
pub const MAX_IO_RUNS: usize = 2_000;
pub const MAX_SHADOW_PLANS: usize = 128;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RequestRunSummary {
    pub request_id: u64,
    pub priority: u8,
    pub prompt_tokens: u32,
    pub max_tokens: u32,
    pub state: String,
    pub generated_tokens: u32,
    pub stop_reason: Option<String>,
    pub queue_wait_ms: Option<u64>,
    pub first_token_ms: Option<u64>,
    pub completion_ms: Option<u64>,
    pub deadline_ms: Option<u64>,
    pub deadline_missed: bool,
    pub error: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SchedulerRunRecord {
    pub schema_version: u32,
    pub model_fingerprint: Option<String>,
    pub hardware_fingerprint: String,
    pub backend: String,
    pub device_id: String,
    pub policy: SchedulerPolicy,
    pub requests: u32,
    pub batches: u32,
    #[serde(default)]
    pub batch_request_ids: Vec<Vec<u64>>,
    #[serde(default)]
    pub staged_layers: Vec<u32>,
    pub completed: u32,
    pub failed: u32,
    pub cancelled: u32,
    pub expired: u32,
    pub admitted: u64,
    pub rejected: u64,
    pub host_reserved_peak_bytes: u64,
    pub vram_reserved_peak_bytes: u64,
    pub total_generated_tokens: u64,
    pub prefill_ns: u64,
    pub decode_ns: u64,
    pub summaries: Vec<RequestRunSummary>,
    pub captured_at_unix_ms: Option<u64>,
    pub limitations: Vec<String>,
}

impl SchedulerRunRecord {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != RUNTIME_REGISTRY_SCHEMA_VERSION {
            return Err(format!(
                "unsupported scheduler run schema {}",
                self.schema_version
            ));
        }
        if self.hardware_fingerprint.is_empty() || self.backend.is_empty() {
            return Err("scheduler run identity is empty".to_string());
        }
        if self.summaries.len() > 256 {
            return Err("scheduler run summary exceeds 256 requests".to_string());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResidencyRunRecord {
    pub schema_version: u32,
    pub operation: String,
    pub backend: String,
    pub device_id: String,
    pub source_tier: String,
    pub destination_tier: String,
    pub bytes: u64,
    pub iterations: u32,
    #[serde(default)]
    pub warmup_iterations: u32,
    pub duration_ns: Option<u64>,
    pub effective_bytes_per_second: Option<f64>,
    pub verified: bool,
    pub error: Option<String>,
    pub captured_at_unix_ms: Option<u64>,
    pub limitations: Vec<String>,
}

impl ResidencyRunRecord {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != RUNTIME_REGISTRY_SCHEMA_VERSION {
            return Err(format!(
                "unsupported residency run schema {}",
                self.schema_version
            ));
        }
        if self.operation.is_empty() || self.backend.is_empty() {
            return Err("residency run identity is empty".to_string());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResidencyPlanRecord {
    pub schema_version: u32,
    pub model_fingerprint: Option<String>,
    pub hardware_fingerprint: Option<String>,
    pub plan: super::residency::ResidencyPlan,
    pub captured_at_unix_ms: Option<u64>,
    pub limitations: Vec<String>,
}

impl ResidencyPlanRecord {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != RUNTIME_REGISTRY_SCHEMA_VERSION {
            return Err(format!(
                "unsupported residency plan schema {}",
                self.schema_version
            ));
        }
        self.plan.validate()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IoRunRecord {
    pub schema_version: u32,
    pub report: ReadPipelineReport,
    pub captured_at_unix_ms: Option<u64>,
    pub limitations: Vec<String>,
}

impl IoRunRecord {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != RUNTIME_REGISTRY_SCHEMA_VERSION {
            return Err(format!(
                "unsupported I/O run schema {}",
                self.schema_version
            ));
        }
        if self.report.path.is_empty() {
            return Err("I/O run path is empty".to_string());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShadowPlanRecord {
    pub schema_version: u32,
    pub plan: ShadowPlan,
    pub captured_at_unix_ms: Option<u64>,
    pub limitations: Vec<String>,
}

impl ShadowPlanRecord {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != super::shadow_planner::SHADOW_PLANNER_SCHEMA_VERSION {
            return Err(format!(
                "unsupported shadow plan record schema {}",
                self.schema_version
            ));
        }
        self.plan.validate()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RuntimeRegistry {
    pub schema_version: u32,
    pub scheduler_runs: Vec<SchedulerRunRecord>,
    pub residency_runs: Vec<ResidencyRunRecord>,
    #[serde(default)]
    pub residency_plans: Vec<ResidencyPlanRecord>,
    pub io_runs: Vec<IoRunRecord>,
    /// Additive R10.1 shadow-planning evidence. Old stores deserialize to an
    /// empty vector; loading a shadow record never makes it executable.
    #[serde(default)]
    pub shadow_plans: Vec<ShadowPlanRecord>,
}

impl Default for RuntimeRegistry {
    fn default() -> Self {
        Self {
            schema_version: RUNTIME_REGISTRY_SCHEMA_VERSION,
            scheduler_runs: Vec::new(),
            residency_runs: Vec::new(),
            residency_plans: Vec::new(),
            io_runs: Vec::new(),
            shadow_plans: Vec::new(),
        }
    }
}

impl RuntimeRegistry {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != RUNTIME_REGISTRY_SCHEMA_VERSION {
            return Err(format!(
                "unsupported runtime registry schema {}",
                self.schema_version
            ));
        }
        if self.scheduler_runs.len() > MAX_SCHEDULER_RUNS
            || self.residency_runs.len() > MAX_RESIDENCY_RUNS
            || self.residency_plans.len() > MAX_RESIDENCY_PLANS
            || self.io_runs.len() > MAX_IO_RUNS
            || self.shadow_plans.len() > MAX_SHADOW_PLANS
        {
            return Err("runtime registry exceeds a bounded collection".to_string());
        }
        for run in &self.scheduler_runs {
            run.validate()?;
        }
        for run in &self.residency_runs {
            run.validate()?;
        }
        for run in &self.residency_plans {
            run.validate()?;
        }
        for run in &self.io_runs {
            run.validate()?;
        }
        for run in &self.shadow_plans {
            run.validate()?;
        }
        Ok(())
    }

    pub fn record_scheduler(&mut self, run: SchedulerRunRecord) -> Result<(), String> {
        run.validate()?;
        self.scheduler_runs.push(run);
        if self.scheduler_runs.len() > MAX_SCHEDULER_RUNS {
            let excess = self.scheduler_runs.len() - MAX_SCHEDULER_RUNS;
            self.scheduler_runs.drain(0..excess);
        }
        Ok(())
    }

    pub fn record_residency(&mut self, run: ResidencyRunRecord) -> Result<(), String> {
        run.validate()?;
        self.residency_runs.push(run);
        if self.residency_runs.len() > MAX_RESIDENCY_RUNS {
            let excess = self.residency_runs.len() - MAX_RESIDENCY_RUNS;
            self.residency_runs.drain(0..excess);
        }
        Ok(())
    }

    pub fn record_residency_plan(&mut self, run: ResidencyPlanRecord) -> Result<(), String> {
        run.validate()?;
        self.residency_plans.push(run);
        if self.residency_plans.len() > MAX_RESIDENCY_PLANS {
            let excess = self.residency_plans.len() - MAX_RESIDENCY_PLANS;
            self.residency_plans.drain(0..excess);
        }
        Ok(())
    }

    pub fn record_io(&mut self, run: IoRunRecord) -> Result<(), String> {
        run.validate()?;
        self.io_runs.push(run);
        if self.io_runs.len() > MAX_IO_RUNS {
            let excess = self.io_runs.len() - MAX_IO_RUNS;
            self.io_runs.drain(0..excess);
        }
        Ok(())
    }

    pub fn record_shadow(&mut self, run: ShadowPlanRecord) -> Result<(), String> {
        run.validate()?;
        self.shadow_plans.push(run);
        if self.shadow_plans.len() > MAX_SHADOW_PLANS {
            let excess = self.shadow_plans.len() - MAX_SHADOW_PLANS;
            self.shadow_plans.drain(0..excess);
        }
        Ok(())
    }

    pub fn merge(&mut self, other: &RuntimeRegistry) -> Result<(), String> {
        for run in &other.scheduler_runs {
            if !self.scheduler_runs.contains(run) {
                self.record_scheduler(run.clone())?;
            }
        }
        for run in &other.residency_runs {
            if !self.residency_runs.contains(run) {
                self.record_residency(run.clone())?;
            }
        }
        for run in &other.residency_plans {
            if !self.residency_plans.contains(run) {
                self.record_residency_plan(run.clone())?;
            }
        }
        for run in &other.io_runs {
            if !self.io_runs.contains(run) {
                self.record_io(run.clone())?;
            }
        }
        for run in &other.shadow_plans {
            if !self.shadow_plans.contains(run) {
                self.record_shadow(run.clone())?;
            }
        }
        self.validate()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_registry_validates() {
        assert!(RuntimeRegistry::default().validate().is_ok());
    }

    #[test]
    fn bounded_records_drop_oldest() {
        let mut registry = RuntimeRegistry::default();
        for index in 0..3 {
            registry
                .record_residency(ResidencyRunRecord {
                    schema_version: RUNTIME_REGISTRY_SCHEMA_VERSION,
                    operation: "h2d".to_string(),
                    backend: "gpu".to_string(),
                    device_id: "cuda0".to_string(),
                    source_tier: "host".to_string(),
                    destination_tier: "vram".to_string(),
                    bytes: index,
                    iterations: 1,
                    warmup_iterations: 0,
                    duration_ns: Some(1),
                    effective_bytes_per_second: Some(1.0),
                    verified: true,
                    error: None,
                    captured_at_unix_ms: Some(index),
                    limitations: Vec::new(),
                })
                .unwrap();
        }
        assert_eq!(registry.residency_runs.len(), 3);
    }
}
