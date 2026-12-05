//! Persistent compiled execution plans and application sessions.

use serde::{Deserialize, Serialize};

use super::lifecycle::{CompiledExecutionPlan, ExecutionSession};

pub const EXECUTION_REGISTRY_SCHEMA_VERSION: u32 = 1;
pub const MAX_EXECUTION_PLANS: usize = 10_000;
pub const MAX_EXECUTION_SESSIONS: usize = 10_000;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExecutionRegistry {
    pub schema_version: u32,
    pub plans: Vec<CompiledExecutionPlan>,
    pub sessions: Vec<ExecutionSession>,
}

impl Default for ExecutionRegistry {
    fn default() -> Self {
        Self {
            schema_version: EXECUTION_REGISTRY_SCHEMA_VERSION,
            plans: Vec::new(),
            sessions: Vec::new(),
        }
    }
}

impl ExecutionRegistry {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != EXECUTION_REGISTRY_SCHEMA_VERSION {
            return Err(format!(
                "unsupported execution registry schema {}",
                self.schema_version
            ));
        }
        if self.plans.len() > MAX_EXECUTION_PLANS || self.sessions.len() > MAX_EXECUTION_SESSIONS {
            return Err("execution registry exceeds a bounded collection".to_string());
        }
        for plan in &self.plans {
            plan.validate()?;
        }
        Ok(())
    }

    pub fn record_plan(&mut self, plan: CompiledExecutionPlan) -> Result<(), String> {
        plan.validate()?;
        if let Some(existing) = self.plans.iter_mut().find(|p| p.plan_id == plan.plan_id) {
            *existing = plan;
        } else {
            self.plans.push(plan);
        }
        if self.plans.len() > MAX_EXECUTION_PLANS {
            let excess = self.plans.len() - MAX_EXECUTION_PLANS;
            self.plans.drain(0..excess);
        }
        Ok(())
    }

    pub fn record_session(&mut self, session: ExecutionSession) {
        if let Some(existing) = self
            .sessions
            .iter_mut()
            .find(|s| s.session_id == session.session_id)
        {
            *existing = session;
        } else {
            self.sessions.push(session);
        }
        if self.sessions.len() > MAX_EXECUTION_SESSIONS {
            let excess = self.sessions.len() - MAX_EXECUTION_SESSIONS;
            self.sessions.drain(0..excess);
        }
    }

    pub fn plan(&self, id: &str) -> Option<&CompiledExecutionPlan> {
        self.plans.iter().find(|plan| plan.plan_id == id)
    }

    pub fn session(&self, id: &str) -> Option<&ExecutionSession> {
        self.sessions
            .iter()
            .find(|session| session.session_id == id)
    }

    pub fn prune_sessions(&mut self, max: usize) -> usize {
        let before = self.sessions.len();
        if before > max {
            self.sessions
                .sort_by(|a, b| a.started_at_unix_ms.cmp(&b.started_at_unix_ms));
            let excess = before - max;
            self.sessions.drain(0..excess);
        }
        before.saturating_sub(self.sessions.len())
    }

    pub fn merge(&mut self, other: &ExecutionRegistry) -> Result<(), String> {
        for plan in &other.plans {
            self.record_plan(plan.clone())?;
        }
        for session in &other.sessions {
            if !self.sessions.contains(session) {
                self.record_session(session.clone());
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
        assert!(ExecutionRegistry::default().validate().is_ok());
    }
}
