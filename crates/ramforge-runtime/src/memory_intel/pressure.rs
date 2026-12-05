//! Memory-pressure classification from point-in-time capacity observations.

use super::types::{MemoryPressure, MemoryPressureState, MEMORY_INTEL_SCHEMA_VERSION};

fn used_bps(total: Option<u64>, available: Option<u64>) -> Option<u32> {
    let total = total.filter(|value| *value > 0)?;
    let available = available?;
    let used = total.saturating_sub(available.min(total));
    Some(
        ((used as f64 / total as f64) * 10_000.0)
            .round()
            .clamp(0.0, 10_000.0) as u32,
    )
}

fn state_for(used_bps: Option<u32>, available: Option<u64>) -> MemoryPressureState {
    let Some(used) = used_bps else {
        return MemoryPressureState::Unknown;
    };
    if used >= 9_500 || available.is_some_and(|bytes| bytes < 256 * 1024 * 1024) {
        MemoryPressureState::Critical
    } else if used >= 8_500 {
        MemoryPressureState::High
    } else if used >= 7_000 {
        MemoryPressureState::Elevated
    } else {
        MemoryPressureState::Normal
    }
}

/// Classify host and device pressure. A single unknown dimension does not
/// hide known pressure; the worst known state is reported.
pub fn classify_pressure(
    host_total: Option<u64>,
    host_available: Option<u64>,
    device_total: Option<u64>,
    device_available: Option<u64>,
    swap_used_bps: Option<u32>,
) -> MemoryPressure {
    let host_used = used_bps(host_total, host_available);
    let device_used = used_bps(device_total, device_available);
    let host_state = state_for(host_used, host_available);
    let device_state = state_for(device_used, device_available);
    let rank = |state: MemoryPressureState| match state {
        MemoryPressureState::Normal => 0,
        MemoryPressureState::Elevated => 1,
        MemoryPressureState::High => 2,
        MemoryPressureState::Critical => 3,
        MemoryPressureState::Unknown => -1,
    };
    let state = [host_state, device_state]
        .into_iter()
        .max_by_key(|state| rank(*state))
        .unwrap_or(MemoryPressureState::Unknown);
    let mut reasons = Vec::new();
    if let Some(used) = host_used {
        reasons.push(format!("host memory used {used} bps"));
    } else {
        reasons.push("host available memory is unknown".to_string());
    }
    if let Some(used) = device_used {
        reasons.push(format!("device memory used {used} bps"));
    } else {
        reasons.push("device available memory is unknown".to_string());
    }
    if let Some(swap) = swap_used_bps {
        reasons.push(format!("swap used {swap} bps"));
    }
    MemoryPressure {
        schema_version: MEMORY_INTEL_SCHEMA_VERSION,
        state,
        host_used_bps: host_used,
        device_used_bps: device_used,
        slot_used_bps: None,
        sampled_at_unix_ms: crate::profiling::now_unix_ms(),
        reasons,
        limitations: vec![
            "aggregate free memory does not expose fragmentation".to_string(),
            "free device memory is point-in-time and may include other processes".to_string(),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normal_pressure() {
        let pressure = classify_pressure(
            Some(16 * 1024 * 1024 * 1024),
            Some(12 * 1024 * 1024 * 1024),
            Some(4 * 1024 * 1024 * 1024),
            Some(3 * 1024 * 1024 * 1024),
            None,
        );
        assert_eq!(pressure.state, MemoryPressureState::Normal);
    }

    #[test]
    fn high_host_pressure_wins() {
        let pressure = classify_pressure(
            Some(16 * 1024 * 1024 * 1024),
            Some(1 * 1024 * 1024 * 1024),
            Some(4 * 1024 * 1024 * 1024),
            Some(3 * 1024 * 1024 * 1024),
            None,
        );
        assert!(matches!(
            pressure.state,
            MemoryPressureState::High | MemoryPressureState::Critical
        ));
    }

    #[test]
    fn missing_values_are_unknown() {
        let pressure = classify_pressure(None, None, None, None, None);
        assert_eq!(pressure.state, MemoryPressureState::Unknown);
    }
}
