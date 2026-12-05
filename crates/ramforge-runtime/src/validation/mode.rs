//! Explicit user-selected validation mode.
//!
//! Quality testing and performance calibration are independent operations.
//! The default is `None`: inspect and register only, never execute a prompt or
//! benchmark without an explicit user request.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ValidationMode {
    #[default]
    None,
    QualityOnly,
    CalibrationOnly,
    Full,
}

impl ValidationMode {
    pub fn parse(value: &str) -> Option<Self> {
        match value.to_ascii_lowercase().replace('_', "-").as_str() {
            "none" | "inspect" => Some(Self::None),
            "quality" | "quality-only" => Some(Self::QualityOnly),
            "calibration" | "calibration-only" | "calibrate" => Some(Self::CalibrationOnly),
            "full" | "quality-and-calibration" => Some(Self::Full),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::QualityOnly => "quality-only",
            Self::CalibrationOnly => "calibration-only",
            Self::Full => "full",
        }
    }

    pub fn includes_quality(self) -> bool {
        matches!(self, Self::QualityOnly | Self::Full)
    }

    pub fn includes_calibration(self) -> bool {
        matches!(self, Self::CalibrationOnly | Self::Full)
    }

    pub fn is_default(self) -> bool {
        self == Self::None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_is_none() {
        assert_eq!(ValidationMode::default(), ValidationMode::None);
        assert!(!ValidationMode::default().includes_quality());
        assert!(!ValidationMode::default().includes_calibration());
    }

    #[test]
    fn modes_are_independent() {
        assert!(ValidationMode::QualityOnly.includes_quality());
        assert!(!ValidationMode::QualityOnly.includes_calibration());
        assert!(!ValidationMode::CalibrationOnly.includes_quality());
        assert!(ValidationMode::CalibrationOnly.includes_calibration());
        assert!(ValidationMode::Full.includes_quality());
        assert!(ValidationMode::Full.includes_calibration());
    }

    #[test]
    fn parses_user_facing_names() {
        assert_eq!(ValidationMode::parse("none"), Some(ValidationMode::None));
        assert_eq!(
            ValidationMode::parse("quality_only"),
            Some(ValidationMode::QualityOnly)
        );
        assert_eq!(
            ValidationMode::parse("calibration-only"),
            Some(ValidationMode::CalibrationOnly)
        );
        assert_eq!(ValidationMode::parse("full"), Some(ValidationMode::Full));
        assert_eq!(ValidationMode::parse("other"), None);
    }
}
