//! Explicit session-transition contracts for configuration adoption.
//!
//! RAMforge currently has execution-start configuration. A newer config can be
//! adopted by a new session; active requests are not migrated in place. This
//! module makes that policy typed and reject unsafe requests explicitly.

use serde::{Deserialize, Serialize};

use super::adaptation::AdaptationChange;

pub const SESSION_TRANSITION_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionTransitionStrategy {
    NewSessionOnly,
    DrainThenRestart,
    Migrate,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionTransitionState {
    Proposed,
    Validated,
    Rejected,
    RequiresIntervention,
    Draining,
    Committed,
    Failed,
    RolledBack,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TransitionCompatibility {
    Compatible,
    RequiresDrain,
    RequiresRestart,
    Incompatible,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionTransitionRequest {
    pub schema_version: u32,
    pub transition_id: String,
    pub source_session_id: String,
    pub target_session_id: String,
    pub workload_scope: String,
    pub source_configuration_version: u64,
    pub target_configuration_version: u64,
    pub changes: Vec<AdaptationChange>,
    pub active_requests: usize,
    pub host_budget_bytes: u64,
    pub host_used_bytes: u64,
    pub vram_budget_bytes: u64,
    pub vram_used_bytes: u64,
    pub overlap_host_bytes: u64,
    pub overlap_vram_bytes: u64,
    pub migration_requested: bool,
    pub authorization: String,
    pub rollback_configuration_version: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionTransitionPlan {
    pub schema_version: u32,
    pub transition_id: String,
    pub state: SessionTransitionState,
    pub strategy: SessionTransitionStrategy,
    pub compatibility: TransitionCompatibility,
    pub reasons: Vec<String>,
    pub active_requests_preserved: bool,
    pub requires_pause: bool,
    pub estimated_downtime_ms: u64,
    pub source_configuration_version: u64,
    pub target_configuration_version: u64,
    pub rollback_configuration_version: Option<u64>,
}

pub fn plan_session_transition(
    request: &SessionTransitionRequest,
) -> Result<SessionTransitionPlan, String> {
    if request.schema_version != SESSION_TRANSITION_SCHEMA_VERSION {
        return Err(format!(
            "unsupported session transition schema {}",
            request.schema_version
        ));
    }
    if request.authorization.trim().is_empty() {
        return Err("session transition lacks authorization".to_string());
    }
    if request.target_configuration_version <= request.source_configuration_version {
        return Err("target configuration version must advance".to_string());
    }
    let plan = |state,
                strategy,
                compatibility,
                reasons: Vec<String>,
                preserved,
                pause,
                downtime| SessionTransitionPlan {
        schema_version: SESSION_TRANSITION_SCHEMA_VERSION,
        transition_id: request.transition_id.clone(),
        state,
        strategy,
        compatibility,
        reasons,
        active_requests_preserved: preserved,
        requires_pause: pause,
        estimated_downtime_ms: downtime,
        source_configuration_version: request.source_configuration_version,
        target_configuration_version: request.target_configuration_version,
        rollback_configuration_version: request.rollback_configuration_version,
    };
    if request.migration_requested {
        return Ok(plan(
            SessionTransitionState::RequiresIntervention,
            SessionTransitionStrategy::Migrate,
            TransitionCompatibility::Incompatible,
            vec![
                "native context/request migration is not implemented; no request may silently change configuration".to_string(),
            ],
            false,
            true,
            0,
        ));
    }
    let overlap_host = request
        .host_used_bytes
        .saturating_add(request.overlap_host_bytes);
    let overlap_vram = request
        .vram_used_bytes
        .saturating_add(request.overlap_vram_bytes);
    if overlap_host > request.host_budget_bytes || overlap_vram > request.vram_budget_bytes {
        return Ok(plan(
            SessionTransitionState::Rejected,
            SessionTransitionStrategy::DrainThenRestart,
            TransitionCompatibility::Incompatible,
            vec!["transition overlap would exceed a hard resource budget".to_string()],
            false,
            true,
            0,
        ));
    }
    if request.changes.is_empty() {
        return Ok(plan(
            SessionTransitionState::Rejected,
            SessionTransitionStrategy::NewSessionOnly,
            TransitionCompatibility::Compatible,
            vec!["no parameter changes were supplied".to_string()],
            true,
            false,
            0,
        ));
    }
    if request.active_requests == 0 {
        return Ok(plan(
            SessionTransitionState::Committed,
            SessionTransitionStrategy::NewSessionOnly,
            TransitionCompatibility::Compatible,
            vec![
                "no active requests; a new session can adopt the target configuration".to_string(),
            ],
            true,
            false,
            0,
        ));
    }
    Ok(plan(
        SessionTransitionState::Validated,
        SessionTransitionStrategy::DrainThenRestart,
        TransitionCompatibility::RequiresDrain,
        vec![
            "active requests retain their original configuration identity".to_string(),
            "new admissions pause until the target session is created".to_string(),
            "existing requests drain; no KV/request migration is performed".to_string(),
        ],
        true,
        true,
        250,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime_intel::unified::AdaptationParameter;

    fn request(active: usize, migration: bool, overlap: u64) -> SessionTransitionRequest {
        SessionTransitionRequest {
            schema_version: SESSION_TRANSITION_SCHEMA_VERSION,
            transition_id: "t1".to_string(),
            source_session_id: "s1".to_string(),
            target_session_id: "s2".to_string(),
            workload_scope: "smollm2".to_string(),
            source_configuration_version: 1,
            target_configuration_version: 2,
            changes: vec![AdaptationChange {
                parameter: AdaptationParameter::PrefillBudgetTokens,
                from: 64,
                to: 32,
                min_value: 1,
                max_value: 4096,
                confidence_bps: 9_000,
                evidence_count: 6,
                stale: false,
                resource_delta_host_bytes: 0,
                resource_delta_vram_bytes: 0,
            }],
            active_requests: active,
            host_budget_bytes: 10_000,
            host_used_bytes: 4_000,
            vram_budget_bytes: 10_000,
            vram_used_bytes: 0,
            overlap_host_bytes: overlap,
            overlap_vram_bytes: 0,
            migration_requested: migration,
            authorization: "test".to_string(),
            rollback_configuration_version: Some(1),
        }
    }

    #[test]
    fn no_active_requests_adopts_new_session() {
        let plan = plan_session_transition(&request(0, false, 0)).unwrap();
        assert_eq!(plan.state, SessionTransitionState::Committed);
        assert_eq!(plan.strategy, SessionTransitionStrategy::NewSessionOnly);
    }

    #[test]
    fn active_requests_drain_without_migration() {
        let plan = plan_session_transition(&request(4, false, 1_000)).unwrap();
        assert_eq!(plan.state, SessionTransitionState::Validated);
        assert_eq!(plan.strategy, SessionTransitionStrategy::DrainThenRestart);
        assert!(plan.active_requests_preserved);
        assert!(plan.requires_pause);
    }

    #[test]
    fn migration_and_resource_overlap_are_rejected() {
        let plan = plan_session_transition(&request(4, true, 0)).unwrap();
        assert_eq!(plan.state, SessionTransitionState::RequiresIntervention);
        let plan = plan_session_transition(&request(4, false, 7_000)).unwrap();
        assert_eq!(plan.state, SessionTransitionState::Rejected);
        assert!(plan.reasons[0].contains("hard resource"));
    }
}
