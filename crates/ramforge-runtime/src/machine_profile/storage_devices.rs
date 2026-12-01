//! Read-only block-device inventory.
//!
//! The [`StorageProfile`](super::StorageProfile) answers "what backs this
//! path?". This module answers the wider question required by residency
//! planning: which block devices exist, which are rotational, what is mounted
//! where, and how much space is free. It never mounts, formats, or writes.
//!
//! The inventory is deliberately independent of the model path so an unmounted
//! HDD is still visible to the planner as a *potential* tier. An unmounted
//! device is reported with an unavailable mount point, never with a guessed
//! one.

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

use super::storage::StorageKind;
use super::{Freshness, Observed, Provenance};

/// Current exported storage-inventory schema.
pub const STORAGE_INVENTORY_SCHEMA_VERSION: u32 = 1;

/// How a block device is attached, when the kernel exposes it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StorageTransport {
    Nvme,
    Sata,
    Usb,
    Virtual,
    Memory,
    Unknown,
}

/// One mounted (or unmounted) partition.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoragePartitionProfile {
    pub name: String,
    pub size_bytes: Observed<u64>,
    /// Filesystem type from the mount table. Unknown when unmounted: the
    /// kernel does not expose a filesystem type for a device that is not
    /// mounted without privileged probing.
    pub filesystem: Observed<String>,
    pub mount_point: Observed<String>,
    pub read_only: Observed<bool>,
    /// Free space at the mount point. Unknown when unmounted.
    pub available_bytes: Observed<u64>,
    /// True when this partition could be a storage tier for this runtime.
    /// It does not imply that writes are authorized.
    pub candidate_tier: bool,
}

/// One whole block device.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StorageDeviceProfile {
    pub name: String,
    pub kind: Observed<StorageKind>,
    pub transport: Observed<StorageTransport>,
    pub size_bytes: Observed<u64>,
    pub rotational: Observed<bool>,
    pub removable: Observed<bool>,
    pub model: Observed<String>,
    pub vendor: Observed<String>,
    pub partitions: Vec<StoragePartitionProfile>,
    /// Every mount point currently backed by one of this device's partitions.
    pub mount_points: Vec<String>,
}

impl StorageDeviceProfile {
    pub fn validate(&self) -> Result<(), String> {
        self.kind.validate().map_err(|error| error.to_string())?;
        self.transport
            .validate()
            .map_err(|error| error.to_string())?;
        self.size_bytes
            .validate()
            .map_err(|error| error.to_string())?;
        self.rotational
            .validate()
            .map_err(|error| error.to_string())?;
        self.removable
            .validate()
            .map_err(|error| error.to_string())?;
        self.model.validate().map_err(|error| error.to_string())?;
        self.vendor.validate().map_err(|error| error.to_string())?;
        for partition in &self.partitions {
            partition
                .size_bytes
                .validate()
                .map_err(|error| error.to_string())?;
            partition
                .filesystem
                .validate()
                .map_err(|error| error.to_string())?;
            partition
                .mount_point
                .validate()
                .map_err(|error| error.to_string())?;
            partition
                .read_only
                .validate()
                .map_err(|error| error.to_string())?;
            partition
                .available_bytes
                .validate()
                .map_err(|error| error.to_string())?;
        }
        Ok(())
    }

    pub fn is_rotational(&self) -> bool {
        self.rotational.as_ref().copied().unwrap_or(false)
    }

    pub fn is_mounted(&self) -> bool {
        !self.mount_points.is_empty()
    }
}

/// Enumerate whole block devices. Failures degrade to an empty inventory with
/// a reason rather than to invented devices.
pub fn collect_storage_devices(sequence: u64) -> Vec<StorageDeviceProfile> {
    let mounts = read_mount_table(sequence);
    let mut devices = Vec::new();
    let Ok(entries) = std::fs::read_dir("/sys/block") else {
        return devices;
    };
    let mut names: Vec<String> = entries
        .filter_map(Result::ok)
        .filter_map(|entry| entry.file_name().into_string().ok())
        .collect();
    names.sort();
    for name in names {
        if name.starts_with("loop") || name.starts_with("ram") {
            continue;
        }
        if let Some(device) = read_device(&name, &mounts, sequence) {
            devices.push(device);
        }
    }
    devices
}

fn read_device(
    name: &str,
    mounts: &BTreeMap<String, Vec<MountRecord>>,
    sequence: u64,
) -> Option<StorageDeviceProfile> {
    let base = Path::new("/sys/block").join(name);
    if !base.exists() {
        return None;
    }
    let size_bytes = read_trim(&base.join("size"))
        .and_then(|value| value.parse::<u64>().ok())
        .and_then(|sectors| sectors.checked_mul(512))
        .map(|bytes| {
            Observed::known(
                bytes,
                Provenance::OperatingSystem,
                Freshness::Stable,
                sequence,
            )
        })
        .unwrap_or_else(|| Observed::unavailable("block size unavailable", sequence));
    let rotational = read_trim(&base.join("queue/rotational"))
        .and_then(|value| value.parse::<u8>().ok())
        .map(|value| value == 1);
    let removable = read_trim(&base.join("removable"))
        .and_then(|value| value.parse::<u8>().ok())
        .map(|value| value == 1);
    // SCSI sysfs splits the product name across fixed-width `vendor` and
    // `model` fields (for example `WDC WD50` + `00AZLX-08K2TA0`). Preserve
    // the original spacing instead of trimming the two halves.
    let raw_vendor = read_raw(&base.join("device/vendor"));
    let raw_model = read_raw(&base.join("device/model"))
        .or_else(|| read_raw(&base.join("device/device/model")));
    let model = match (raw_vendor, raw_model) {
        (Some(vendor), Some(model)) => {
            let combined = format!("{}{}", vendor, model.trim_start());
            Some(combined.trim().to_string()).filter(|value| !value.is_empty())
        }
        (None, Some(model)) => Some(model.trim().to_string()),
        (Some(vendor), None) => Some(vendor.trim().to_string()),
        (None, None) => None,
    };
    let vendor = read_trim(&base.join("device/vendor"));
    let transport = classify_transport(name, &base, removable);
    let kind = classify_kind(name, transport, rotational);

    let mut partitions = Vec::new();
    let mut mount_points = Vec::new();
    if let Ok(entries) = std::fs::read_dir(&base) {
        let mut partition_names: Vec<String> = entries
            .filter_map(Result::ok)
            .filter_map(|entry| entry.file_name().into_string().ok())
            .filter(|child| is_partition_of(name, child))
            .collect();
        partition_names.sort();
        for partition in partition_names {
            let path = base.join(&partition);
            let size = read_trim(&path.join("size"))
                .and_then(|value| value.parse::<u64>().ok())
                .and_then(|sectors| sectors.checked_mul(512));
            let mount_records = mounts.get(&partition);
            let mount = mount_records.and_then(|records| records.first());
            let filesystem = mount
                .map(|record| record.filesystem.clone())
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
                        "partition is not mounted; filesystem not probed",
                        sequence,
                    )
                });
            let mount_point = mount
                .map(|record| record.mount_point.clone())
                .map(|value| {
                    Observed::known(
                        value,
                        Provenance::OperatingSystem,
                        Freshness::Dynamic,
                        sequence,
                    )
                })
                .unwrap_or_else(|| Observed::unavailable("not mounted", sequence));
            let read_only = mount
                .map(|record| record.read_only)
                .map(|value| {
                    Observed::known(
                        value,
                        Provenance::OperatingSystem,
                        Freshness::Dynamic,
                        sequence,
                    )
                })
                .unwrap_or_else(|| Observed::unavailable("not mounted", sequence));
            let available = mount
                .and_then(|record| statvfs_available(&record.mount_point))
                .map(|value| {
                    Observed::known(
                        value,
                        Provenance::OperatingSystem,
                        Freshness::Dynamic,
                        sequence,
                    )
                })
                .unwrap_or_else(|| {
                    Observed::unavailable("free space requires a mounted filesystem", sequence)
                });
            if let Some(records) = mount_records {
                for record in records {
                    mount_points.push(record.mount_point.clone());
                }
            }
            let candidate_tier =
                mount_records.is_some_and(|records| records.iter().any(|record| !record.read_only));
            partitions.push(StoragePartitionProfile {
                name: partition,
                size_bytes: size
                    .map(|value| {
                        Observed::known(
                            value,
                            Provenance::OperatingSystem,
                            Freshness::Stable,
                            sequence,
                        )
                    })
                    .unwrap_or_else(|| {
                        Observed::unavailable("partition size unavailable", sequence)
                    }),
                filesystem,
                mount_point,
                read_only,
                available_bytes: available,
                candidate_tier,
            });
        }
    }

    Some(StorageDeviceProfile {
        name: name.to_string(),
        kind: Observed::known(kind, Provenance::Derived, Freshness::Stable, sequence),
        transport: Observed::known(
            transport,
            Provenance::OperatingSystem,
            Freshness::Stable,
            sequence,
        ),
        size_bytes,
        rotational: rotational
            .map(|value| {
                Observed::known(
                    value,
                    Provenance::OperatingSystem,
                    Freshness::Stable,
                    sequence,
                )
            })
            .unwrap_or_else(|| Observed::unavailable("rotational flag unavailable", sequence)),
        removable: removable
            .map(|value| {
                Observed::known(
                    value,
                    Provenance::OperatingSystem,
                    Freshness::Stable,
                    sequence,
                )
            })
            .unwrap_or_else(|| Observed::unavailable("removable flag unavailable", sequence)),
        model: model
            .map(|value| {
                Observed::known(
                    value,
                    Provenance::OperatingSystem,
                    Freshness::Stable,
                    sequence,
                )
            })
            .unwrap_or_else(|| Observed::unavailable("device model unavailable", sequence)),
        vendor: vendor
            .map(|value| {
                Observed::known(
                    value,
                    Provenance::OperatingSystem,
                    Freshness::Stable,
                    sequence,
                )
            })
            .unwrap_or_else(|| Observed::unavailable("device vendor unavailable", sequence)),
        partitions,
        mount_points,
    })
}

fn is_partition_of(device: &str, child: &str) -> bool {
    let Some(rest) = child.strip_prefix(device) else {
        return false;
    };
    if rest.is_empty() {
        return false;
    }
    if let Some(number) = rest.strip_prefix('p') {
        return !number.is_empty() && number.chars().all(|character| character.is_ascii_digit());
    }
    rest.chars().all(|character| character.is_ascii_digit())
}

fn classify_transport(name: &str, base: &Path, removable: Option<bool>) -> StorageTransport {
    if name.starts_with("nvme") {
        return StorageTransport::Nvme;
    }
    if name.starts_with("zram") {
        return StorageTransport::Memory;
    }
    if name.starts_with("dm-") || name.starts_with("md") {
        return StorageTransport::Virtual;
    }
    if removable == Some(true) {
        return StorageTransport::Usb;
    }
    // SATA and USB both use the SCSI layer; the kernel does not expose a
    // single portable "is SATA" flag. `/sys/block/sdX/device/../..` is the
    // host controller, whose name distinguishes ata from usb.
    let canonical = std::fs::canonicalize(base.join("device")).ok();
    let host = canonical.as_ref().and_then(|path| {
        // .../0000:00:17.0/ata1/host0/target0:0:0/0:0:0:0
        // .../usb3/3-3/.../host3/target3:0:0/3:0:0:0
        path.components()
            .filter_map(|component| component.as_os_str().to_str())
            .find(|name| name.starts_with("ata") || name.starts_with("usb"))
            .map(str::to_string)
    });
    match host {
        Some(host) if host.starts_with("usb") => StorageTransport::Usb,
        Some(host) if host.starts_with("ata") => StorageTransport::Sata,
        _ => StorageTransport::Unknown,
    }
}

fn classify_kind(name: &str, transport: StorageTransport, rotational: Option<bool>) -> StorageKind {
    match transport {
        StorageTransport::Nvme => StorageKind::Nvme,
        StorageTransport::Memory => StorageKind::MemoryBacked,
        StorageTransport::Virtual => StorageKind::Virtual,
        StorageTransport::Usb => match rotational {
            Some(true) => StorageKind::Rotational,
            Some(false) => StorageKind::SolidState,
            None => StorageKind::Unknown,
        },
        StorageTransport::Sata => match rotational {
            Some(true) => StorageKind::Rotational,
            Some(false) => StorageKind::SolidState,
            None => StorageKind::Unknown,
        },
        StorageTransport::Unknown => {
            if name.starts_with("nvme") {
                StorageKind::Nvme
            } else {
                match rotational {
                    Some(true) => StorageKind::Rotational,
                    Some(false) => StorageKind::SolidState,
                    None => StorageKind::Unknown,
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
struct MountRecord {
    filesystem: String,
    mount_point: String,
    read_only: bool,
}

fn read_mount_table(sequence: u64) -> BTreeMap<String, Vec<MountRecord>> {
    let mut table = BTreeMap::new();
    let Ok(text) = std::fs::read_to_string("/proc/self/mountinfo") else {
        return table;
    };
    for line in text.lines() {
        let Some((before, after)) = line.split_once(" - ") else {
            continue;
        };
        let before_fields: Vec<&str> = before.split_whitespace().collect();
        let after_fields: Vec<&str> = after.split_whitespace().collect();
        if before_fields.len() < 6 || after_fields.len() < 3 {
            continue;
        }
        let source = after_fields[1];
        let filesystem = after_fields[0].to_string();
        let mount_point = unescape(before_fields[4]);
        let mount_options = before_fields[5];
        let super_options = after_fields[2];
        let read_only = mount_options.split(',').any(|option| option == "ro")
            || super_options.split(',').any(|option| option == "ro");
        // Map both /dev/<name> and the bare basename. Device-mapper sources
        // such as /dev/mapper/foo are intentionally not attached to a
        // physical partition here; the physical devices remain visible.
        let Some(basename) = source.strip_prefix("/dev/").map(|value| value.to_string()) else {
            continue;
        };
        let basename = basename
            .strip_prefix("mapper/")
            .map(|value| value.to_string())
            .unwrap_or(basename);
        table.entry(basename).or_default().push(MountRecord {
            filesystem,
            mount_point,
            read_only,
        });
        // Keep the sequence parameter meaningful for future cache
        // invalidation; observations are stamped by callers.
        let _ = sequence;
    }
    table
}

fn unescape(value: &str) -> String {
    value
        .replace("\\040", " ")
        .replace("\\011", "\t")
        .replace("\\012", "\n")
        .replace("\\134", "\\")
}

fn read_trim(path: &Path) -> Option<String> {
    std::fs::read_to_string(path)
        .ok()
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
}

fn read_raw(path: &Path) -> Option<String> {
    std::fs::read_to_string(path)
        .ok()
        .map(|value| value.trim_end_matches(['\n', '\r']).to_string())
        .filter(|value| !value.trim().is_empty())
}

fn statvfs_available(mount_point: &str) -> Option<u64> {
    let path = std::ffi::CString::new(mount_point).ok()?;
    let mut stat: libc::statvfs = unsafe { std::mem::zeroed() };
    // SAFETY: path is NUL-terminated and stat is a valid out pointer.
    if unsafe { libc::statvfs(path.as_ptr(), &mut stat) } != 0 {
        return None;
    }
    let unit = if stat.f_frsize > 0 {
        stat.f_frsize
    } else {
        stat.f_bsize
    };
    (stat.f_bavail as u64).checked_mul(unit as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partition_naming_matches_common_schemes() {
        assert!(is_partition_of("sda", "sda1"));
        assert!(is_partition_of("nvme0n1", "nvme0n1p1"));
        assert!(!is_partition_of("sda", "sda"));
        assert!(!is_partition_of("sda", "sdab"));
        assert!(!is_partition_of("nvme0n1", "nvme0n1p"));
    }

    #[test]
    fn transport_classification_is_conservative() {
        assert_eq!(
            classify_transport("nvme0n1", Path::new("/nonexistent"), None),
            StorageTransport::Nvme
        );
        assert_eq!(
            classify_transport("zram0", Path::new("/nonexistent"), None),
            StorageTransport::Memory
        );
        assert_eq!(
            classify_transport("sda", Path::new("/nonexistent"), Some(true)),
            StorageTransport::Usb
        );
        assert_eq!(
            classify_transport("sda", Path::new("/nonexistent"), Some(false)),
            StorageTransport::Unknown
        );
    }

    #[test]
    fn rotational_devices_are_never_reported_as_nvme() {
        assert_eq!(
            classify_kind("sdb", StorageTransport::Sata, Some(true)),
            StorageKind::Rotational
        );
        assert_eq!(
            classify_kind("sdc", StorageTransport::Sata, Some(false)),
            StorageKind::SolidState
        );
    }

    #[test]
    fn inventory_is_read_only_and_never_requires_mounts() {
        // The host may have no block devices in a container; the function
        // must still return a valid (possibly empty) inventory.
        let devices = collect_storage_devices(1);
        for device in &devices {
            device.validate().expect("valid inventory entry");
            assert!(!device.name.starts_with("loop"));
            assert!(!device.name.starts_with("ram"));
        }
    }
}
