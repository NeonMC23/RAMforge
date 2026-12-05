//! Measured host/device transfer primitives through forgeCORE.
//!
//! This measures raw tensor upload/download. It does not move model weights and
//! is not a claim of decode-time transfer overlap.

use serde::{Deserialize, Serialize};
use std::time::Instant;

use forge_core::backend::Backend;
use forge_core::device::{enumerate_devices, DeviceInfo};
use forge_core::dtype::DType;
use forge_core::tensor::Tensor;

pub const TRANSFER_SCHEMA_VERSION: u32 = 1;
pub const MIN_TRANSFER_BYTES: usize = 1024 * 1024;
pub const MAX_TRANSFER_BYTES: usize = 256 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TransferMeasurement {
    pub schema_version: u32,
    pub device_name: String,
    pub device_id: Option<String>,
    pub bytes: u64,
    pub iterations: u32,
    pub host_to_device_ns: Vec<u64>,
    pub device_to_host_ns: Vec<u64>,
    pub median_host_to_device_ns: u64,
    pub median_device_to_host_ns: u64,
    pub host_to_device_bytes_per_second: Option<f64>,
    pub device_to_host_bytes_per_second: Option<f64>,
    pub verified: bool,
    pub source: String,
    pub limitations: Vec<String>,
}

fn median(mut values: Vec<u64>) -> u64 {
    if values.is_empty() {
        return 0;
    }
    values.sort_unstable();
    values[values.len() / 2]
}

fn pick_device(selector: &str) -> Result<DeviceInfo, String> {
    let devices = enumerate_devices();
    if devices.is_empty() {
        return Err("no native devices registered".to_string());
    }
    let selector = selector.to_ascii_lowercase();
    if selector == "auto" {
        return devices
            .into_iter()
            .filter(|device| !matches!(device.device_type, forge_core::device::DeviceType::Cpu))
            .max_by_key(|device| device.memory_total)
            .or_else(|| enumerate_devices().into_iter().next())
            .ok_or_else(|| "no device available".to_string());
    }
    if selector == "cpu" {
        return devices
            .into_iter()
            .find(|device| matches!(device.device_type, forge_core::device::DeviceType::Cpu))
            .ok_or_else(|| "CPU backend is not registered".to_string());
    }
    devices
        .into_iter()
        .find(|device| {
            device.name.to_ascii_lowercase().contains(&selector)
                || device.description.to_ascii_lowercase().contains(&selector)
                || device
                    .device_id
                    .as_deref()
                    .is_some_and(|id| id.to_ascii_lowercase().contains(&selector))
        })
        .ok_or_else(|| format!("no device matches selector {selector:?}"))
}

/// Measure upload and download for one bounded tensor. The data is verified by
/// readback; an unverified transfer is not reported as successful evidence.
pub fn benchmark_transfer(
    selector: &str,
    bytes: usize,
    iterations: u32,
) -> Result<TransferMeasurement, String> {
    if !(MIN_TRANSFER_BYTES..=MAX_TRANSFER_BYTES).contains(&bytes) {
        return Err(format!(
            "transfer size must be within {}..={} bytes",
            MIN_TRANSFER_BYTES, MAX_TRANSFER_BYTES
        ));
    }
    let iterations = iterations.clamp(1, 10);
    let device = pick_device(selector)?;
    let backend = Backend::open_device(&device)
        .map_err(|error| format!("open device {}: {error}", device.name))?;
    let host: Vec<u8> = (0..bytes).map(|index| (index % 251) as u8).collect();
    let tensor = Tensor::empty(&backend, DType::I8, &[bytes])
        .map_err(|error| format!("allocate transfer tensor: {error}"))?;
    // Warm up both directions.
    tensor
        .upload_bytes(&host)
        .map_err(|error| format!("warmup upload failed: {error}"))?;
    backend.synchronize();
    let _ = tensor
        .to_bytes()
        .map_err(|error| format!("warmup download failed: {error}"))?;
    backend.synchronize();
    let mut h2d = Vec::with_capacity(iterations as usize);
    let mut d2h = Vec::with_capacity(iterations as usize);
    let mut verified = true;
    for _ in 0..iterations {
        let started = Instant::now();
        tensor
            .upload_bytes(&host)
            .map_err(|error| format!("upload failed: {error}"))?;
        backend.synchronize();
        h2d.push(started.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64);
        let started = Instant::now();
        let downloaded = tensor
            .to_bytes()
            .map_err(|error| format!("download failed: {error}"))?;
        backend.synchronize();
        d2h.push(started.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64);
        verified &= downloaded.len() == host.len()
            && downloaded
                .iter()
                .zip(host.iter())
                .all(|(left, right)| left == right);
    }
    let median_h2d = median(h2d.clone());
    let median_d2h = median(d2h.clone());
    let per_second = |ns: u64| (ns > 0).then(|| (bytes as f64) / (ns as f64 / 1_000_000_000.0));
    Ok(TransferMeasurement {
        schema_version: TRANSFER_SCHEMA_VERSION,
        device_name: device.name,
        device_id: device.device_id,
        bytes: bytes as u64,
        iterations,
        host_to_device_ns: h2d,
        device_to_host_ns: d2h,
        median_host_to_device_ns: median_h2d,
        median_device_to_host_ns: median_d2h,
        host_to_device_bytes_per_second: per_second(median_h2d),
        device_to_host_bytes_per_second: per_second(median_d2h),
        verified,
        source: "forgeCORE Tensor upload_bytes/to_bytes with backend synchronize".to_string(),
        limitations: vec![
            "raw tensor transfer, not model-weight movement".to_string(),
            "does not prove compute/transfer overlap".to_string(),
            "point-in-time device state; concurrency is not controlled".to_string(),
        ],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transfer_size_is_bounded() {
        assert!(benchmark_transfer("cpu", 100, 1).is_err());
        assert!(benchmark_transfer("cpu", MAX_TRANSFER_BYTES + 1, 1).is_err());
    }
}
