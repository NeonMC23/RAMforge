//! Persistent scenario, suite and quality-run registry.
//!
//! This is stored inside the existing `PerformanceProfileStore` as a typed
//! validation domain. It is not a second performance database.

use serde::{Deserialize, Serialize};

use super::quality_run::{QualityEvidenceStatus, QualityRunRecord};
use super::scenario::{Scenario, ScenarioSource, SCENARIO_SCHEMA_VERSION};

pub const VALIDATION_REGISTRY_SCHEMA_VERSION: u32 = 1;
pub const MAX_USER_SCENARIOS: usize = 512;
pub const MAX_SUITES: usize = 128;
pub const MAX_QUALITY_RUNS: usize = 10_000;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScenarioSuite {
    pub schema_version: u32,
    pub id: String,
    pub version: u32,
    pub name: String,
    pub description: String,
    pub scenario_ids: Vec<String>,
    pub source: ScenarioSource,
    pub created_at_unix_ms: Option<u64>,
    pub updated_at_unix_ms: Option<u64>,
}

impl ScenarioSuite {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != SCENARIO_SCHEMA_VERSION {
            return Err(format!("unsupported suite schema {}", self.schema_version));
        }
        if self.id.trim().is_empty() || self.name.trim().is_empty() {
            return Err("suite identity is empty".to_string());
        }
        if self.version == 0 {
            return Err("suite version must be greater than zero".to_string());
        }
        if self.scenario_ids.is_empty() || self.scenario_ids.len() > 32 {
            return Err("suite must contain 1..=32 scenarios".to_string());
        }
        Ok(())
    }
}

pub fn builtin_suites() -> Vec<ScenarioSuite> {
    vec![
        ScenarioSuite {
            schema_version: SCENARIO_SCHEMA_VERSION,
            id: "builtin.smoke.v1".to_string(),
            version: 1,
            name: "Smoke suite".to_string(),
            description: "Short execution checks for text-generation models".to_string(),
            scenario_ids: vec![
                "builtin.smoke.ready.v1".to_string(),
                "builtin.echo.ready.v1".to_string(),
            ],
            source: ScenarioSource::BuiltIn,
            created_at_unix_ms: None,
            updated_at_unix_ms: None,
        },
        ScenarioSuite {
            schema_version: SCENARIO_SCHEMA_VERSION,
            id: "builtin.basic.v1".to_string(),
            version: 1,
            name: "Basic suite".to_string(),
            description: "Smoke plus short factual/arithmetic checks".to_string(),
            scenario_ids: vec![
                "builtin.smoke.ready.v1".to_string(),
                "builtin.factual.capital.v1".to_string(),
                "builtin.math.add.v1".to_string(),
            ],
            source: ScenarioSource::BuiltIn,
            created_at_unix_ms: None,
            updated_at_unix_ms: None,
        },
    ]
}

pub fn builtin_suite(id: &str) -> Option<ScenarioSuite> {
    builtin_suites().into_iter().find(|suite| suite.id == id)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ValidationRegistry {
    pub schema_version: u32,
    pub scenarios: Vec<Scenario>,
    pub suites: Vec<ScenarioSuite>,
    pub quality_runs: Vec<QualityRunRecord>,
}

impl Default for ValidationRegistry {
    fn default() -> Self {
        Self {
            schema_version: VALIDATION_REGISTRY_SCHEMA_VERSION,
            scenarios: Vec::new(),
            suites: Vec::new(),
            quality_runs: Vec::new(),
        }
    }
}

impl ValidationRegistry {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != VALIDATION_REGISTRY_SCHEMA_VERSION {
            return Err(format!(
                "unsupported validation registry schema {}",
                self.schema_version
            ));
        }
        if self.scenarios.len() > MAX_USER_SCENARIOS {
            return Err(format!(
                "validation registry has {} user scenarios; limit is {}",
                self.scenarios.len(),
                MAX_USER_SCENARIOS
            ));
        }
        if self.suites.len() > MAX_SUITES {
            return Err(format!(
                "validation registry has {} suites; limit is {}",
                self.suites.len(),
                MAX_SUITES
            ));
        }
        if self.quality_runs.len() > MAX_QUALITY_RUNS {
            return Err(format!(
                "validation registry has {} quality runs; limit is {}",
                self.quality_runs.len(),
                MAX_QUALITY_RUNS
            ));
        }
        for scenario in &self.scenarios {
            scenario.validate()?;
            if scenario.is_builtin() {
                return Err("built-in scenarios must not be stored as user scenarios".to_string());
            }
        }
        for suite in &self.suites {
            suite.validate()?;
        }
        for run in &self.quality_runs {
            run.validate()?;
        }
        Ok(())
    }

    pub fn upsert_scenario(&mut self, scenario: Scenario, replace: bool) -> Result<(), String> {
        scenario.validate()?;
        if scenario.is_builtin() {
            return Err("cannot store a built-in scenario as user-defined".to_string());
        }
        if let Some(existing) = self
            .scenarios
            .iter_mut()
            .find(|existing| existing.id == scenario.id)
        {
            if !replace && existing.version == scenario.version {
                return Err(format!(
                    "scenario {} version {} already exists; use replace or a new version",
                    scenario.id, scenario.version
                ));
            }
            *existing = scenario;
        } else {
            self.scenarios.push(scenario);
        }
        if self.scenarios.len() > MAX_USER_SCENARIOS {
            return Err("scenario limit reached".to_string());
        }
        Ok(())
    }

    pub fn remove_scenario(&mut self, id: &str) -> bool {
        let before = self.scenarios.len();
        self.scenarios.retain(|scenario| scenario.id != id);
        self.scenarios.len() != before
    }

    pub fn scenario(&self, id: &str) -> Option<Scenario> {
        self.scenarios
            .iter()
            .find(|scenario| scenario.id == id)
            .cloned()
            .or_else(|| super::scenario::builtin_scenario(id))
    }

    pub fn all_scenarios(&self) -> Vec<Scenario> {
        let mut scenarios = super::scenario::builtin_scenarios();
        scenarios.extend(self.scenarios.iter().cloned());
        scenarios
    }

    pub fn upsert_suite(&mut self, suite: ScenarioSuite, replace: bool) -> Result<(), String> {
        suite.validate()?;
        if suite.source == ScenarioSource::BuiltIn {
            return Err("cannot store a built-in suite as user-defined".to_string());
        }
        if let Some(existing) = self
            .suites
            .iter_mut()
            .find(|existing| existing.id == suite.id)
        {
            if !replace && existing.version == suite.version {
                return Err(format!(
                    "suite {} version {} already exists",
                    suite.id, suite.version
                ));
            }
            *existing = suite;
        } else {
            self.suites.push(suite);
        }
        if self.suites.len() > MAX_SUITES {
            return Err("suite limit reached".to_string());
        }
        Ok(())
    }

    pub fn suite(&self, id: &str) -> Option<ScenarioSuite> {
        self.suites
            .iter()
            .find(|suite| suite.id == id)
            .cloned()
            .or_else(|| builtin_suite(id))
    }

    pub fn all_suites(&self) -> Vec<ScenarioSuite> {
        let mut suites = builtin_suites();
        suites.extend(self.suites.iter().cloned());
        suites
    }

    pub fn record_quality_run(&mut self, run: QualityRunRecord) -> Result<(), String> {
        run.validate()?;
        self.quality_runs.push(run);
        if self.quality_runs.len() > MAX_QUALITY_RUNS {
            let excess = self.quality_runs.len() - MAX_QUALITY_RUNS;
            self.quality_runs.drain(0..excess);
        }
        Ok(())
    }

    pub fn latest_quality_run(&self, model_fingerprint: &str) -> Option<&QualityRunRecord> {
        self.quality_runs
            .iter()
            .filter(|run| run.model_fingerprint.as_deref() == Some(model_fingerprint))
            .max_by_key(|run| run.finished_at_unix_ms)
    }

    pub fn quality_status_for(&self, model_fingerprint: &str) -> QualityEvidenceStatus {
        self.latest_quality_run(model_fingerprint)
            .map(|run| run.status)
            .unwrap_or(QualityEvidenceStatus::NotRequested)
    }

    pub fn merge(&mut self, other: &ValidationRegistry) -> Result<(), String> {
        for scenario in &other.scenarios {
            if let Some(existing) = self
                .scenarios
                .iter()
                .find(|existing| existing.id == scenario.id && existing.version == scenario.version)
            {
                if existing != scenario {
                    return Err(format!(
                        "conflicting scenario {} version {}",
                        scenario.id, scenario.version
                    ));
                }
            } else {
                self.scenarios.push(scenario.clone());
            }
        }
        for suite in &other.suites {
            if let Some(existing) = self
                .suites
                .iter()
                .find(|existing| existing.id == suite.id && existing.version == suite.version)
            {
                if existing != suite {
                    return Err(format!(
                        "conflicting suite {} version {}",
                        suite.id, suite.version
                    ));
                }
            } else {
                self.suites.push(suite.clone());
            }
        }
        for run in &other.quality_runs {
            if !self.quality_runs.contains(run) {
                self.quality_runs.push(run.clone());
            }
        }
        self.validate()
    }

    pub fn prune_quality_runs(&mut self, max_records: usize) -> usize {
        let before = self.quality_runs.len();
        if before > max_records {
            self.quality_runs
                .sort_by(|left, right| left.finished_at_unix_ms.cmp(&right.finished_at_unix_ms));
            let excess = before - max_records;
            self.quality_runs.drain(0..excess);
        }
        before.saturating_sub(self.quality_runs.len())
    }

    pub fn summary(&self) -> ValidationSummary {
        ValidationSummary {
            schema_version: VALIDATION_REGISTRY_SCHEMA_VERSION,
            user_scenarios: self.scenarios.len() as u32,
            user_suites: self.suites.len() as u32,
            quality_runs: self.quality_runs.len() as u32,
            latest_status: self
                .quality_runs
                .last()
                .map(|run| run.status)
                .unwrap_or(QualityEvidenceStatus::NotRequested),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValidationSummary {
    pub schema_version: u32,
    pub user_scenarios: u32,
    pub user_suites: u32,
    pub quality_runs: u32,
    pub latest_status: QualityEvidenceStatus,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::validation::scenario::manual_scenario;

    #[test]
    fn default_registry_is_empty_and_valid() {
        let registry = ValidationRegistry::default();
        assert!(registry.validate().is_ok());
        assert_eq!(registry.all_scenarios().len(), 5);
        assert_eq!(registry.all_suites().len(), 2);
    }

    #[test]
    fn user_scenario_conflict_requires_replace() {
        let mut registry = ValidationRegistry::default();
        let scenario = manual_scenario("hello".to_string(), None, 8, 1_000, 0, 100, 1).unwrap();
        registry.upsert_scenario(scenario.clone(), false).unwrap();
        assert!(registry.upsert_scenario(scenario.clone(), false).is_err());
        registry.upsert_scenario(scenario, true).unwrap();
    }

    #[test]
    fn builtins_are_not_stored_as_user_scenarios() {
        let mut registry = ValidationRegistry::default();
        let scenario = super::super::scenario::builtin_scenario("builtin.smoke.ready.v1").unwrap();
        assert!(registry.upsert_scenario(scenario, false).is_err());
    }

    #[test]
    fn merge_conflict_is_explicit() {
        let mut left = ValidationRegistry::default();
        let mut right = ValidationRegistry::default();
        let mut scenario = manual_scenario("hello".to_string(), None, 8, 1_000, 0, 100, 1).unwrap();
        left.upsert_scenario(scenario.clone(), false).unwrap();
        scenario.name = "different".to_string();
        right.upsert_scenario(scenario, false).unwrap();
        assert!(left.merge(&right).is_err());
    }
}
