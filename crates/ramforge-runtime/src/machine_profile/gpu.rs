//! OS-level GPU inventory.
//!
//! The native backend registry remains the authority for *executable* devices.
//! This module describes the physical GPUs the operating system exposes, which
//! is a different question: a machine can have an integrated and a discrete GPU
//! while the current inference build registers neither, or only one.
//!
//! Nothing here is an execution claim. A detected GPU is reported with
//! `backend_selectable = false` when no registered inference backend can use
//! it. Integrated GPUs frequently have no dedicated VRAM; that is reported as
//! unknown rather than as zero.
//!
//! Sources: DRM sysfs (vendor/device/driver/PCIe link), optional `nvidia-smi`
//! for NVIDIA telemetry, and `/usr/share/hwdata/pci.ids` for human names. All
//! reads are non-destructive.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use super::{Freshness, Observed, Provenance};

/// Current exported GPU-inventory schema.
pub const GPU_INVENTORY_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuClass {
    Integrated,
    Discrete,
    Virtual,
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PcieLinkProfile {
    pub current_generation: Observed<u32>,
    pub max_generation: Observed<u32>,
    pub current_width: Observed<u32>,
    pub max_width: Observed<u32>,
    /// Link speed in hundredths of a GT/s (`1600` = 16 GT/s).
    pub current_speed_gt_per_second_x100: Observed<u32>,
    pub max_speed_gt_per_second_x100: Observed<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuTelemetry {
    pub utilization_percent: Observed<u32>,
    pub memory_utilization_percent: Observed<u32>,
    pub temperature_celsius: Observed<i32>,
    pub power_milliwatts: Observed<u64>,
    pub graphics_clock_mhz: Observed<u32>,
    pub memory_clock_mhz: Observed<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuDeviceProfile {
    /// Stable inventory identifier (`drm:card1`, or `nvidia:0` fallback).
    pub id: String,
    pub name: Observed<String>,
    pub vendor: Observed<String>,
    pub vendor_id: Observed<String>,
    pub device_id: Observed<String>,
    pub pci_address: Observed<String>,
    pub driver: Observed<String>,
    pub class: Observed<GpuClass>,
    pub memory_total_bytes: Observed<u64>,
    pub memory_free_bytes: Observed<u64>,
    pub compute_capability: Observed<String>,
    pub pcie: PcieLinkProfile,
    pub telemetry: GpuTelemetry,
    /// Native backend IDs that claim a matching device, if any.
    pub backends: Vec<String>,
    /// True only when at least one registered backend can execute on this GPU.
    pub backend_selectable: Observed<bool>,
    pub notes: Vec<String>,
}

impl GpuDeviceProfile {
    pub fn validate(&self) -> Result<(), String> {
        for observation in [
            self.name.validate().map_err(|error| error.to_string()),
            self.vendor.validate().map_err(|error| error.to_string()),
            self.class.validate().map_err(|error| error.to_string()),
            self.memory_total_bytes
                .validate()
                .map_err(|error| error.to_string()),
            self.memory_free_bytes
                .validate()
                .map_err(|error| error.to_string()),
            self.backend_selectable
                .validate()
                .map_err(|error| error.to_string()),
        ] {
            observation?;
        }
        Ok(())
    }

    pub fn is_integrated(&self) -> bool {
        matches!(self.class.as_ref(), Some(GpuClass::Integrated))
    }
}

/// One row parsed from `nvidia-smi`.
#[derive(Debug, Clone, Default, PartialEq)]
struct NvidiaRow {
    index: u32,
    name: String,
    pci_bus_id: Option<String>,
    memory_total_bytes: Option<u64>,
    memory_free_bytes: Option<u64>,
    compute_capability: Option<String>,
    temperature_celsius: Option<i32>,
    power_milliwatts: Option<u64>,
    utilization_percent: Option<u32>,
    memory_utilization_percent: Option<u32>,
    graphics_clock_mhz: Option<u32>,
    memory_clock_mhz: Option<u32>,
    pcie_generation_current: Option<u32>,
    pcie_generation_max: Option<u32>,
    pcie_width_current: Option<u32>,
    pcie_width_max: Option<u32>,
}

const NVIDIA_QUERY_FIELDS: &str = "index,name,pci.bus_id,memory.total,memory.free,compute_cap,\
temperature.gpu,power.draw,utilization.gpu,utilization.memory,clocks.sm,clocks.mem,\
pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max";

/// A lightweight runtime telemetry sample. Unlike [`GpuDeviceProfile`], this
/// is intended for repeated sampling and contains only dynamic counters.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuTelemetrySample {
    pub index: u32,
    pub name: String,
    pub utilization_percent: Option<u32>,
    pub memory_utilization_percent: Option<u32>,
    pub memory_total_bytes: Option<u64>,
    pub memory_free_bytes: Option<u64>,
    pub temperature_celsius: Option<i32>,
    pub power_milliwatts: Option<u64>,
    pub graphics_clock_mhz: Option<u32>,
    pub memory_clock_mhz: Option<u32>,
}

/// Query dynamic NVIDIA telemetry with one `nvidia-smi` call.
///
/// Returns an empty vector when the tool or driver is unavailable. Callers
/// must keep missing values as unknown.
pub fn query_gpu_telemetry() -> Vec<GpuTelemetrySample> {
    query_nvidia_smi()
        .rows
        .into_iter()
        .map(|row| GpuTelemetrySample {
            index: row.index,
            name: row.name,
            utilization_percent: row.utilization_percent,
            memory_utilization_percent: row.memory_utilization_percent,
            memory_total_bytes: row.memory_total_bytes,
            memory_free_bytes: row.memory_free_bytes,
            temperature_celsius: row.temperature_celsius,
            power_milliwatts: row.power_milliwatts,
            graphics_clock_mhz: row.graphics_clock_mhz,
            memory_clock_mhz: row.memory_clock_mhz,
        })
        .collect()
}

/// Collect the physical GPU inventory and bind it to registered backends.
pub fn collect_gpu_inventory(
    native_devices: &[crate::execution::DeviceInfo],
    sequence: u64,
) -> Vec<GpuDeviceProfile> {
    let nvidia = query_nvidia_smi();
    let names = pci_names();
    let mut profiles = collect_drm_profiles(&nvidia, names, native_devices, sequence);
    // Containers and broken DRM links can hide cards from sysfs. Report the
    // NVIDIA rows that were actually observed instead of dropping them.
    let seen: Vec<String> = profiles
        .iter()
        .filter_map(|profile| profile.pci_address.as_ref().cloned())
        .collect();
    for row in &nvidia.rows {
        let address = row.pci_bus_id.as_deref().map(normalize_pci);
        if address
            .as_ref()
            .is_some_and(|address| seen.iter().any(|seen| same_pci(seen, address)))
        {
            continue;
        }
        if profiles
            .iter()
            .any(|profile| profile.id == format!("nvidia:{}", row.index))
        {
            continue;
        }
        profiles.push(profile_from_nvidia_row(row, sequence));
    }
    profiles.sort_by(|left, right| left.id.cmp(&right.id));
    profiles
}

#[derive(Debug, Clone, Default)]
struct NvidiaQuery {
    rows: Vec<NvidiaRow>,
}

impl NvidiaQuery {
    fn row_for_pci(&self, address: &str) -> Option<&NvidiaRow> {
        self.rows.iter().find(|row| {
            row.pci_bus_id
                .as_deref()
                .is_some_and(|row_address| same_pci(row_address, address))
        })
    }
}

fn collect_drm_profiles(
    nvidia: &NvidiaQuery,
    names: Option<&PciNames>,
    native_devices: &[crate::execution::DeviceInfo],
    sequence: u64,
) -> Vec<GpuDeviceProfile> {
    let mut profiles = Vec::new();
    let Ok(entries) = std::fs::read_dir("/sys/class/drm") else {
        return profiles;
    };
    let mut cards: Vec<(String, PathBuf)> = entries
        .filter_map(Result::ok)
        .filter_map(|entry| {
            let name = entry.file_name().into_string().ok()?;
            let number = name.strip_prefix("card")?;
            if number.is_empty() || !number.chars().all(|character| character.is_ascii_digit()) {
                return None;
            }
            Some((name, entry.path()))
        })
        .collect();
    cards.sort();
    for (name, path) in cards {
        let device = path.join("device");
        if !device.exists() {
            continue;
        }
        let class_id = read_trim(&device.join("class")).unwrap_or_default();
        // 0x0300xx = display controller, 0x0302xx = 3D controller.
        if !(class_id.starts_with("0x0300") || class_id.starts_with("0x0302")) {
            continue;
        }
        let vendor_id = read_trim(&device.join("vendor"))
            .map(|value| normalize_hex(&value))
            .unwrap_or_default();
        let device_id = read_trim(&device.join("device"))
            .map(|value| normalize_hex(&value))
            .unwrap_or_default();
        let driver = std::fs::read_link(device.join("driver"))
            .ok()
            .and_then(|path| {
                path.file_name()
                    .map(|name| name.to_string_lossy().to_string())
            });
        let pci_address = std::fs::read_link(&device)
            .ok()
            .and_then(|path| {
                path.file_name()
                    .map(|name| name.to_string_lossy().to_string())
            })
            .filter(|value| value.contains(':'));
        let row = pci_address
            .as_deref()
            .and_then(|address| nvidia.row_for_pci(address));
        let vendor = vendor_name(&vendor_id, names);
        let name_value = row
            .map(|row| row.name.clone())
            .or_else(|| names.and_then(|names| names.device(&vendor_id, &device_id)))
            .or_else(|| vendor.clone());
        let class = classify_gpu(&vendor_id, driver.as_deref(), &device);
        let class_observation =
            Observed::known(class, Provenance::Derived, Freshness::Stable, sequence);
        let (total, free) = gpu_memory(&device, row, sequence);
        let nvidia_telemetry = row;
        let telemetry = GpuTelemetry {
            utilization_percent: observed_u32(
                nvidia_telemetry.and_then(|row| row.utilization_percent),
                "nvidia-smi utilization.gpu",
                sequence,
            ),
            memory_utilization_percent: observed_u32(
                nvidia_telemetry.and_then(|row| row.memory_utilization_percent),
                "nvidia-smi utilization.memory",
                sequence,
            ),
            temperature_celsius: nvidia_telemetry
                .and_then(|row| row.temperature_celsius)
                .map(|value| {
                    Observed::known(
                        value,
                        Provenance::OperatingSystem,
                        Freshness::Dynamic,
                        sequence,
                    )
                })
                .unwrap_or_else(|| Observed::unavailable("temperature not exposed", sequence)),
            power_milliwatts: nvidia_telemetry
                .and_then(|row| row.power_milliwatts)
                .map(|value| {
                    Observed::known(
                        value,
                        Provenance::OperatingSystem,
                        Freshness::Dynamic,
                        sequence,
                    )
                })
                .unwrap_or_else(|| Observed::unavailable("power draw not exposed", sequence)),
            graphics_clock_mhz: observed_u32(
                nvidia_telemetry.and_then(|row| row.graphics_clock_mhz),
                "nvidia-smi clocks.sm",
                sequence,
            ),
            memory_clock_mhz: observed_u32(
                nvidia_telemetry.and_then(|row| row.memory_clock_mhz),
                "nvidia-smi clocks.mem",
                sequence,
            ),
        };
        let backend_binding = bind_backend(&vendor_id, &name_value, native_devices, sequence);
        let pcie = PcieLinkProfile {
            current_generation: observed_u32(
                row.and_then(|row| row.pcie_generation_current).or_else(|| {
                    read_trim(&device.join("current_link_speed"))
                        .and_then(|value| parse_link_generation(&value))
                }),
                "sysfs or nvidia-smi PCIe generation",
                sequence,
            ),
            max_generation: observed_u32(
                row.and_then(|row| row.pcie_generation_max).or_else(|| {
                    read_trim(&device.join("max_link_speed"))
                        .and_then(|value| parse_link_generation(&value))
                }),
                "sysfs or nvidia-smi PCIe generation",
                sequence,
            ),
            current_width: observed_u32(
                row.and_then(|row| row.pcie_width_current).or_else(|| {
                    read_trim(&device.join("current_link_width"))
                        .and_then(|value| value.parse::<u32>().ok())
                        .filter(|width| *width <= 64)
                }),
                "sysfs or nvidia-smi PCIe width",
                sequence,
            ),
            max_width: observed_u32(
                row.and_then(|row| row.pcie_width_max).or_else(|| {
                    read_trim(&device.join("max_link_width"))
                        .and_then(|value| value.parse::<u32>().ok())
                        .filter(|width| *width <= 64)
                }),
                "sysfs or nvidia-smi PCIe width",
                sequence,
            ),
            current_speed_gt_per_second_x100: read_trim(&device.join("current_link_speed"))
                .and_then(|value| parse_link_speed_x100(&value))
                .map(|value| {
                    Observed::known(
                        value,
                        Provenance::OperatingSystem,
                        Freshness::Dynamic,
                        sequence,
                    )
                })
                .unwrap_or_else(|| Observed::unavailable("link speed not exposed", sequence)),
            max_speed_gt_per_second_x100: read_trim(&device.join("max_link_speed"))
                .and_then(|value| parse_link_speed_x100(&value))
                .map(|value| {
                    Observed::known(
                        value,
                        Provenance::OperatingSystem,
                        Freshness::Stable,
                        sequence,
                    )
                })
                .unwrap_or_else(|| Observed::unavailable("link speed not exposed", sequence)),
        };
        let mut notes = Vec::new();
        if class == GpuClass::Integrated {
            notes.push(
                "integrated graphics usually share system RAM; VRAM may be unknown".to_string(),
            );
        }
        if backend_binding.backends.is_empty() {
            notes.push("no registered inference backend claims this device".to_string());
        }
        profiles.push(GpuDeviceProfile {
            id: format!("drm:{name}"),
            name: observed_string(name_value, "DRM sysfs / pci.ids", sequence),
            vendor: observed_string(vendor, "DRM sysfs / pci.ids", sequence),
            vendor_id: observed_string(Some(vendor_id), "DRM sysfs", sequence),
            device_id: observed_string(Some(device_id), "DRM sysfs", sequence),
            pci_address: observed_string(pci_address, "DRM sysfs", sequence),
            driver: observed_string(driver, "DRM sysfs", sequence),
            class: class_observation,
            memory_total_bytes: total,
            memory_free_bytes: free,
            compute_capability: nvidia_telemetry
                .and_then(|row| row.compute_capability.clone())
                .map(|value| {
                    Observed::known(
                        value,
                        Provenance::OperatingSystem,
                        Freshness::Stable,
                        sequence,
                    )
                })
                .unwrap_or_else(|| {
                    Observed::unavailable("compute capability not exposed", sequence)
                }),
            pcie,
            telemetry,
            backends: backend_binding.backends,
            backend_selectable: Observed::known(
                backend_binding.selectable,
                Provenance::Derived,
                Freshness::Dynamic,
                sequence,
            ),
            notes,
        });
    }
    profiles
}

fn profile_from_nvidia_row(row: &NvidiaRow, sequence: u64) -> GpuDeviceProfile {
    GpuDeviceProfile {
        id: format!("nvidia:{}", row.index),
        name: observed_string(Some(row.name.clone()), "nvidia-smi", sequence),
        vendor: observed_string(Some("NVIDIA".to_string()), "nvidia-smi", sequence),
        vendor_id: observed_string(Some("10de".to_string()), "nvidia-smi", sequence),
        device_id: Observed::unavailable("nvidia-smi does not report a PCI device id", sequence),
        pci_address: observed_string(row.pci_bus_id.clone(), "nvidia-smi", sequence),
        driver: Observed::unavailable("nvidia-smi does not report the kernel driver", sequence),
        class: Observed::known(
            GpuClass::Discrete,
            Provenance::Derived,
            Freshness::Stable,
            sequence,
        ),
        memory_total_bytes: row
            .memory_total_bytes
            .map(|value| {
                Observed::known(
                    value,
                    Provenance::OperatingSystem,
                    Freshness::Stable,
                    sequence,
                )
            })
            .unwrap_or_else(|| Observed::unavailable("VRAM total not reported", sequence)),
        memory_free_bytes: row
            .memory_free_bytes
            .map(|value| {
                Observed::known(
                    value,
                    Provenance::OperatingSystem,
                    Freshness::Dynamic,
                    sequence,
                )
            })
            .unwrap_or_else(|| Observed::unavailable("VRAM free not reported", sequence)),
        compute_capability: row
            .compute_capability
            .clone()
            .map(|value| {
                Observed::known(
                    value,
                    Provenance::OperatingSystem,
                    Freshness::Stable,
                    sequence,
                )
            })
            .unwrap_or_else(|| Observed::unavailable("compute capability not exposed", sequence)),
        pcie: PcieLinkProfile {
            current_generation: observed_u32(row.pcie_generation_current, "nvidia-smi", sequence),
            max_generation: observed_u32(row.pcie_generation_max, "nvidia-smi", sequence),
            current_width: observed_u32(row.pcie_width_current, "nvidia-smi", sequence),
            max_width: observed_u32(row.pcie_width_max, "nvidia-smi", sequence),
            current_speed_gt_per_second_x100: Observed::unavailable(
                "nvidia-smi does not expose the link speed",
                sequence,
            ),
            max_speed_gt_per_second_x100: Observed::unavailable(
                "nvidia-smi does not expose the link speed",
                sequence,
            ),
        },
        telemetry: GpuTelemetry {
            utilization_percent: observed_u32(row.utilization_percent, "nvidia-smi", sequence),
            memory_utilization_percent: observed_u32(
                row.memory_utilization_percent,
                "nvidia-smi",
                sequence,
            ),
            temperature_celsius: row
                .temperature_celsius
                .map(|value| {
                    Observed::known(
                        value,
                        Provenance::OperatingSystem,
                        Freshness::Dynamic,
                        sequence,
                    )
                })
                .unwrap_or_else(|| Observed::unavailable("temperature not exposed", sequence)),
            power_milliwatts: row
                .power_milliwatts
                .map(|value| {
                    Observed::known(
                        value,
                        Provenance::OperatingSystem,
                        Freshness::Dynamic,
                        sequence,
                    )
                })
                .unwrap_or_else(|| Observed::unavailable("power draw not exposed", sequence)),
            graphics_clock_mhz: observed_u32(row.graphics_clock_mhz, "nvidia-smi", sequence),
            memory_clock_mhz: observed_u32(row.memory_clock_mhz, "nvidia-smi", sequence),
        },
        backends: Vec::new(),
        backend_selectable: Observed::known(
            false,
            Provenance::Derived,
            Freshness::Dynamic,
            sequence,
        ),
        notes: vec!["reported from nvidia-smi without a matching DRM sysfs node".to_string()],
    }
}

struct BackendBinding {
    backends: Vec<String>,
    selectable: bool,
}

fn bind_backend(
    vendor_id: &str,
    name: &Option<String>,
    native_devices: &[crate::execution::DeviceInfo],
    _sequence: u64,
) -> BackendBinding {
    let vendor_hint = match vendor_id {
        "10de" => "nvidia",
        "8086" => "intel",
        "1002" => "amd",
        _ => "",
    };
    let name_hint = name.as_deref().unwrap_or_default().to_ascii_lowercase();
    let mut backends = Vec::new();
    let mut selectable = false;
    for device in native_devices {
        if device.kind == crate::execution::DeviceKind::Cpu {
            continue;
        }
        let native_name = format!(
            "{} {} {}",
            device.name, device.description, device.backend_id
        )
        .to_ascii_lowercase();
        let matches_vendor = !vendor_hint.is_empty() && native_name.contains(vendor_hint);
        let matches_name = !name_hint.is_empty()
            && (native_name.contains(&name_hint)
                || name_hint.contains(&device.name.to_ascii_lowercase()));
        if matches_vendor || matches_name {
            backends.push(device.backend_id.to_string());
            selectable |= device.selectable;
        }
    }
    backends.sort();
    backends.dedup();
    BackendBinding {
        backends,
        selectable,
    }
}

fn gpu_memory(
    device: &Path,
    row: Option<&NvidiaRow>,
    sequence: u64,
) -> (Observed<u64>, Observed<u64>) {
    if let Some(row) = row {
        let total = row
            .memory_total_bytes
            .map(|value| {
                Observed::known(
                    value,
                    Provenance::OperatingSystem,
                    Freshness::Stable,
                    sequence,
                )
            })
            .unwrap_or_else(|| Observed::unavailable("VRAM total not reported", sequence));
        let free = row
            .memory_free_bytes
            .map(|value| {
                Observed::known(
                    value,
                    Provenance::OperatingSystem,
                    Freshness::Dynamic,
                    sequence,
                )
            })
            .unwrap_or_else(|| Observed::unavailable("VRAM free not reported", sequence));
        return (total, free);
    }
    let total: Option<u64> =
        read_trim(&device.join("mem_info_vram_total")).and_then(|value| value.parse().ok());
    let used: Option<u64> =
        read_trim(&device.join("mem_info_vram_used")).and_then(|value| value.parse().ok());
    let total = total
        .map(|value| {
            Observed::known(
                value,
                Provenance::OperatingSystem,
                Freshness::Stable,
                sequence,
            )
        })
        .unwrap_or_else(|| {
            Observed::unavailable(
                "no dedicated VRAM is exposed for this device (shared memory or probe unavailable)",
                sequence,
            )
        });
    let free = match (total.as_ref(), used) {
        (Some(total), Some(used)) => Observed::derived(
            total.saturating_sub(used),
            "VRAM total minus observed used",
            Freshness::Dynamic,
            sequence,
        ),
        _ => Observed::unavailable("VRAM free requires total and used counters", sequence),
    };
    (total, free)
}

fn classify_gpu(vendor_id: &str, driver: Option<&str>, device: &Path) -> GpuClass {
    let driver = driver.unwrap_or_default().to_ascii_lowercase();
    if driver.contains("virtio") || driver.contains("vmwgfx") || driver.contains("qxl") {
        return GpuClass::Virtual;
    }
    if vendor_id == "8086" {
        return GpuClass::Integrated;
    }
    if vendor_id == "10de" {
        return GpuClass::Discrete;
    }
    if vendor_id == "1002" {
        // AMD APUs expose a small VRAM aperture; a dedicated card exposes a
        // large one. Prefer an explicit counter over guessing from the name.
        let vram = read_trim(&device.join("mem_info_vram_total"))
            .and_then(|value| value.parse::<u64>().ok());
        return match vram {
            Some(bytes) if bytes >= 256 * 1024 * 1024 => GpuClass::Discrete,
            Some(_) => GpuClass::Integrated,
            None => GpuClass::Unknown,
        };
    }
    GpuClass::Unknown
}

fn observed_string(value: Option<String>, source: &str, sequence: u64) -> Observed<String> {
    value
        .map(|value| {
            Observed::known(
                value,
                Provenance::OperatingSystem,
                Freshness::Stable,
                sequence,
            )
        })
        .unwrap_or_else(|| Observed::unavailable(format!("{source}: value unavailable"), sequence))
}

fn observed_u32(value: Option<u32>, source: &str, sequence: u64) -> Observed<u32> {
    value
        .map(|value| {
            Observed::known(
                value,
                Provenance::OperatingSystem,
                Freshness::Dynamic,
                sequence,
            )
        })
        .unwrap_or_else(|| Observed::unavailable(format!("{source}: value unavailable"), sequence))
}

fn read_trim(path: &Path) -> Option<String> {
    std::fs::read_to_string(path)
        .ok()
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
}

fn normalize_hex(value: &str) -> String {
    value
        .trim()
        .trim_start_matches("0x")
        .trim_start_matches("0X")
        .to_ascii_lowercase()
}

fn normalize_pci(value: &str) -> String {
    let value = value.trim().to_ascii_lowercase();
    match value.split_once(':') {
        Some((domain, rest)) => {
            let domain = u32::from_str_radix(domain, 16).unwrap_or(0);
            format!("{domain:x}:{rest}")
        }
        None => value,
    }
}

fn same_pci(left: &str, right: &str) -> bool {
    normalize_pci(left) == normalize_pci(right)
}

fn parse_link_generation(value: &str) -> Option<u32> {
    // sysfs: "16.0 GT/s PCIe"; nvidia-smi: "4".
    let value = value.trim();
    if let Ok(generation) = value.parse::<u32>() {
        return Some(generation);
    }
    let speed = parse_link_speed_x100(value)?;
    Some(match speed {
        250..=399 => 1,
        500..=799 => 2,
        800..=1599 => 3,
        1600..=3199 => 4,
        3200..=6399 => 5,
        _ => 0,
    })
}

fn parse_link_speed_x100(value: &str) -> Option<u32> {
    let token = value.split_whitespace().next()?;
    let speed = token.parse::<f64>().ok()?;
    if !speed.is_finite() || speed <= 0.0 {
        return None;
    }
    Some((speed * 100.0).round() as u32)
}

fn query_nvidia_smi() -> NvidiaQuery {
    let mut command = Command::new("nvidia-smi");
    command.args([
        format!("--query-gpu={NVIDIA_QUERY_FIELDS}").as_str(),
        "--format=csv,noheader,nounits",
    ]);
    let output = run_with_timeout(command, Duration::from_millis(2_500));
    match output {
        Ok(output) if output.status.success() => {
            let text = String::from_utf8_lossy(&output.stdout);
            NvidiaQuery {
                rows: parse_nvidia_csv(&text),
            }
        }
        Ok(_) | Err(_) => NvidiaQuery { rows: Vec::new() },
    }
}

fn run_with_timeout(
    mut command: Command,
    timeout: Duration,
) -> Result<std::process::Output, String> {
    let mut child = command
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .map_err(|error| format!("cannot start nvidia-smi: {error}"))?;
    let started = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(_)) => {
                return child
                    .wait_with_output()
                    .map_err(|error| format!("nvidia-smi output unavailable: {error}"));
            }
            Ok(None) if started.elapsed() >= timeout => {
                let _ = child.kill();
                let _ = child.wait();
                return Err("nvidia-smi timed out".to_string());
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(25)),
            Err(error) => return Err(format!("nvidia-smi wait failed: {error}")),
        }
    }
}

fn parse_nvidia_csv(text: &str) -> Vec<NvidiaRow> {
    let mut rows = Vec::new();
    for line in text.lines() {
        let fields: Vec<&str> = line.split(',').map(str::trim).collect();
        if fields.len() < 16 {
            continue;
        }
        let Some(index) = fields[0].parse::<u32>().ok() else {
            continue;
        };
        rows.push(NvidiaRow {
            index,
            name: fields[1].to_string(),
            pci_bus_id: optional_text(fields[2]),
            memory_total_bytes: optional_mib(fields[3]),
            memory_free_bytes: optional_mib(fields[4]),
            compute_capability: optional_text(fields[5]),
            temperature_celsius: fields[6]
                .parse::<f64>()
                .ok()
                .map(|value| value.round() as i32),
            power_milliwatts: fields[7]
                .parse::<f64>()
                .ok()
                .map(|watts| (watts * 1000.0).round() as u64),
            utilization_percent: fields[8].parse::<u32>().ok(),
            memory_utilization_percent: fields[9].parse::<u32>().ok(),
            graphics_clock_mhz: fields[10].parse::<u32>().ok(),
            memory_clock_mhz: fields[11].parse::<u32>().ok(),
            pcie_generation_current: fields[12].parse::<u32>().ok(),
            pcie_generation_max: fields[13].parse::<u32>().ok(),
            pcie_width_current: fields[14].parse::<u32>().ok(),
            pcie_width_max: fields[15].parse::<u32>().ok(),
        });
    }
    rows
}

fn optional_text(value: &str) -> Option<String> {
    let value = value.trim();
    if value.is_empty()
        || value.eq_ignore_ascii_case("[N/A]")
        || value.eq_ignore_ascii_case("[Not Supported]")
    {
        None
    } else {
        Some(value.to_string())
    }
}

fn optional_mib(value: &str) -> Option<u64> {
    value
        .trim()
        .parse::<u64>()
        .ok()
        .and_then(|mib| mib.checked_mul(1024 * 1024))
}

struct PciNames {
    vendors: BTreeMap<String, String>,
    devices: BTreeMap<(String, String), String>,
}

impl PciNames {
    fn device(&self, vendor: &str, device: &str) -> Option<String> {
        self.devices
            .get(&(vendor.to_string(), device.to_string()))
            .cloned()
    }

    fn vendor(&self, vendor: &str) -> Option<String> {
        self.vendors.get(vendor).cloned()
    }
}

fn pci_names() -> Option<&'static PciNames> {
    static NAMES: OnceLock<Option<PciNames>> = OnceLock::new();
    NAMES
        .get_or_init(|| {
            let text = std::fs::read_to_string("/usr/share/hwdata/pci.ids")
                .or_else(|_| std::fs::read_to_string("/usr/share/misc/pci.ids"))
                .ok()?;
            let mut vendors = BTreeMap::new();
            let mut devices = BTreeMap::new();
            let mut current_vendor: Option<String> = None;
            for line in text.lines() {
                if line.starts_with('#') || line.trim().is_empty() {
                    continue;
                }
                if !line.starts_with('\t') {
                    let mut parts = line.splitn(2, ' ');
                    let id = parts.next().unwrap_or_default();
                    let name = parts.next().unwrap_or_default().trim();
                    if id.len() == 4 && !name.is_empty() {
                        vendors.insert(id.to_ascii_lowercase(), name.to_string());
                        current_vendor = Some(id.to_ascii_lowercase());
                    }
                } else if line.starts_with("\t\t") {
                    continue;
                } else if let Some(vendor) = &current_vendor {
                    let trimmed = line.trim_start_matches('\t');
                    let mut parts = trimmed.splitn(2, ' ');
                    let id = parts.next().unwrap_or_default();
                    let name = parts.next().unwrap_or_default().trim();
                    if id.len() == 4 && !name.is_empty() {
                        devices.insert((vendor.clone(), id.to_ascii_lowercase()), name.to_string());
                    }
                }
            }
            Some(PciNames { vendors, devices })
        })
        .as_ref()
}

fn vendor_name(vendor_id: &str, names: Option<&PciNames>) -> Option<String> {
    names
        .and_then(|names| names.vendor(vendor_id))
        .or_else(|| match vendor_id {
            "8086" => Some("Intel Corporation".to_string()),
            "10de" => Some("NVIDIA Corporation".to_string()),
            "1002" => Some("Advanced Micro Devices, Inc.".to_string()),
            _ => None,
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_nvidia_csv_row() {
        let text = "0, NVIDIA GeForce RTX 3050 Laptop GPU, 00000000:01:00.0, 4096, 3702, 8.6, \
49, 7.11, 12, 0, 210, 6000, 1, 4, 8, 16\n";
        let rows = parse_nvidia_csv(text);
        assert_eq!(rows.len(), 1);
        let row = &rows[0];
        assert_eq!(row.index, 0);
        assert_eq!(row.memory_total_bytes, Some(4096 * 1024 * 1024));
        assert_eq!(row.memory_free_bytes, Some(3702 * 1024 * 1024));
        assert_eq!(row.compute_capability.as_deref(), Some("8.6"));
        assert_eq!(row.power_milliwatts, Some(7110));
        assert_eq!(row.pcie_generation_current, Some(1));
        assert_eq!(row.pcie_width_current, Some(8));
    }

    #[test]
    fn tolerates_unavailable_nvidia_fields() {
        let text = "1, Fake GPU, 00000000:02:00.0, 1024, 1000, 7.5, [N/A], [N/A], 0, 0, \
[N/A], [N/A], 3, 3, 16, 16\n";
        let rows = parse_nvidia_csv(text);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].temperature_celsius, None);
        assert_eq!(rows[0].power_milliwatts, None);
    }

    #[test]
    fn pci_addresses_match_across_formats() {
        assert!(same_pci("00000000:01:00.0", "0000:01:00.0"));
        assert!(!same_pci("0000:01:00.0", "0000:02:00.0"));
    }

    #[test]
    fn link_speed_and_generation_parse() {
        assert_eq!(parse_link_speed_x100("16.0 GT/s PCIe"), Some(1600));
        assert_eq!(parse_link_generation("16.0 GT/s PCIe"), Some(4));
        assert_eq!(parse_link_generation("4"), Some(4));
        assert_eq!(parse_link_generation("2.5 GT/s PCIe"), Some(1));
    }

    #[test]
    fn inventory_entries_validate() {
        let devices = collect_gpu_inventory(&[], 1);
        for device in &devices {
            device.validate().expect("valid GPU inventory entry");
            assert!(!device.id.is_empty());
        }
    }
}
