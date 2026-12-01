//! Multi-GPU placement planning and validation.
//!
//! The pinned forgeCORE API exposes the native split mode, device list and
//! tensor-split inputs, and the RAMforge adapter now forwards them. This module
//! computes a *plan* from device capacities. It does not execute anything and
//! it does not claim validation: no machine in this campaign had two
//! selectable inference devices.
//!
//! The default recommendation is layer split, which is the safest choice for
//! heterogeneous devices. Tensor split is exposed because the backend accepts
//! it, but it is marked unvalidated and requires explicit selection.

use serde::{Deserialize, Serialize};

use crate::profiling::GpuProfile;

pub const MULTI_GPU_PLAN_SCHEMA_VERSION: u32 = 1;
pub const MULTI_GPU_DEVICE_OVERHEAD_BYTES: u64 = 256 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MultiGpuSplitMode {
    Layer,
    Row,
    Tensor,
}

impl MultiGpuSplitMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Layer => "layer",
            Self::Row => "row",
            Self::Tensor => "tensor",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value.trim().to_ascii_lowercase().as_str() {
            "layer" => Ok(Self::Layer),
            "row" => Ok(Self::Row),
            "tensor" => Ok(Self::Tensor),
            other => Err(format!(
                "unknown split mode '{other}'; expected layer, row, or tensor"
            )),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GpuAssignment {
    pub device_id: String,
    pub name: String,
    pub free_bytes: u64,
    pub share: f32,
    pub layers: u32,
    /// Estimated VRAM used by this device's share of the weights.
    pub weight_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MultiGpuPlan {
    pub schema_version: u32,
    pub split_mode: MultiGpuSplitMode,
    pub total_layers: u32,
    pub offloaded_layers: u32,
    pub assignments: Vec<GpuAssignment>,
    pub tensor_split: Vec<f32>,
    pub total_free_bytes: u64,
    pub estimated_weight_bytes: u64,
    pub feasible: bool,
    /// True when the caller supplied measured performance weights. False means
    /// the split follows free memory and is a capacity estimate only.
    pub performance_weighted: bool,
    /// The adapter forwards these inputs, but no real multi-GPU execution has
    /// been validated in this campaign.
    pub hardware_validated: bool,
    pub notes: Vec<String>,
}

impl MultiGpuPlan {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != MULTI_GPU_PLAN_SCHEMA_VERSION {
            return Err(format!(
                "unsupported multi-GPU plan schema {}",
                self.schema_version
            ));
        }
        if self.assignments.len() < 2 {
            return Err("a multi-GPU plan needs at least two assignments".to_string());
        }
        if self.tensor_split.len() != self.assignments.len() {
            return Err("tensor split length does not match assignments".to_string());
        }
        if self
            .tensor_split
            .iter()
            .any(|value| !value.is_finite() || *value < 0.0)
        {
            return Err("tensor split entries must be finite and non-negative".to_string());
        }
        let sum: f32 = self.tensor_split.iter().sum();
        if (sum - 1.0).abs() > 1e-4 {
            return Err(format!("tensor split must sum to 1.0, got {sum}"));
        }
        let layers: u32 = self.assignments.iter().map(|entry| entry.layers).sum();
        if layers != self.offloaded_layers {
            return Err("per-device layers do not sum to offloaded_layers".to_string());
        }
        Ok(())
    }
}

/// Plan a layer split across executable GPUs.
///
/// Returns `None` when fewer than two GPUs are selectable. Layers are allocated
/// proportionally to usable free memory; each device reserves a fixed overhead.
/// The result is an estimate for planning and benchmark design, never a claim
/// that the native backend has been observed executing on these devices.
pub fn plan_multi_gpu(
    model_layers: u32,
    layer_bytes: u64,
    gpus: &[GpuProfile],
    split_mode: MultiGpuSplitMode,
) -> Option<MultiGpuPlan> {
    plan_multi_gpu_weighted(model_layers, layer_bytes, gpus, split_mode, None)
}

/// Performance-weighted variant. `weights` must contain one non-negative
/// relative-speed entry per selectable GPU in the same order as `gpus`.
///
/// Measured on this host: an equal free-VRAM split across Intel UHD and RTX
/// 3050 delivered 13.5 tok/s on a 1.5B model, while 10% Intel / 90% NVIDIA
/// reached 47.3 and NVIDIA-only reached 132. Free VRAM is therefore a capacity
/// constraint, not a performance model. Callers without measurements should
/// treat an unweighted plan as advisory and prefer a single device.
pub fn plan_multi_gpu_weighted(
    model_layers: u32,
    layer_bytes: u64,
    gpus: &[GpuProfile],
    split_mode: MultiGpuSplitMode,
    weights: Option<&[f32]>,
) -> Option<MultiGpuPlan> {
    let executable: Vec<&GpuProfile> = gpus.iter().filter(|gpu| gpu.selectable).collect();
    if executable.len() < 2 {
        return None;
    }
    let usable: Vec<u64> = executable
        .iter()
        .map(|gpu| {
            gpu.free_bytes
                .unwrap_or(0)
                .saturating_sub(MULTI_GPU_DEVICE_OVERHEAD_BYTES)
        })
        .collect();
    let total_usable: u64 = usable.iter().sum();
    if total_usable == 0 || layer_bytes == 0 || model_layers == 0 {
        return Some(MultiGpuPlan {
            schema_version: MULTI_GPU_PLAN_SCHEMA_VERSION,
            split_mode,
            total_layers: model_layers,
            offloaded_layers: 0,
            assignments: executable
                .iter()
                .zip(usable.iter())
                .map(|(gpu, _usable)| GpuAssignment {
                    device_id: gpu.id.clone(),
                    name: gpu.name.clone(),
                    free_bytes: gpu.free_bytes.unwrap_or(0),
                    share: 0.0,
                    layers: 0,
                    weight_bytes: 0,
                })
                .collect(),
            tensor_split: vec![0.0; executable.len()],
            total_free_bytes: executable
                .iter()
                .map(|gpu| gpu.free_bytes.unwrap_or(0))
                .sum(),
            estimated_weight_bytes: 0,
            feasible: false,
            hardware_validated: false,
            performance_weighted: weights.is_some(),
            notes: vec![
                "no usable VRAM or layer size; multi-GPU placement is not feasible".to_string(),
            ],
        });
    }
    let capacity_layers: Vec<u32> = usable
        .iter()
        .map(|bytes| {
            let layers = *bytes / layer_bytes.max(1);
            u32::try_from(layers).unwrap_or(u32::MAX)
        })
        .collect();
    let total_capacity: u32 = capacity_layers.iter().sum();
    let offloaded = total_capacity.min(model_layers);
    let normalized_weights: Option<Vec<f64>> = weights.and_then(|weights| {
        if weights.len() != usable.len()
            || weights
                .iter()
                .any(|value| !value.is_finite() || *value < 0.0)
        {
            return None;
        }
        let total: f32 = weights.iter().sum();
        if total <= 0.0 {
            return None;
        }
        Some(
            weights
                .iter()
                .map(|value| (*value as f64) / (total as f64))
                .collect(),
        )
    });
    // Largest-remainder allocation so the sum is exact.
    let raw: Vec<f64> = match normalized_weights.as_ref() {
        Some(weights) => weights
            .iter()
            .map(|share| share * f64::from(offloaded))
            .collect(),
        None => usable
            .iter()
            .map(|bytes| (*bytes as f64 / total_usable as f64) * f64::from(offloaded))
            .collect(),
    };
    let mut layers: Vec<u32> = raw.iter().map(|value| value.floor() as u32).collect();
    let assigned: u32 = layers.iter().sum();
    let mut remainder = offloaded.saturating_sub(assigned);
    // Distribute remaining layers by largest fractional part.
    let mut order: Vec<usize> = (0..raw.len()).collect();
    order.sort_by(|left, right| {
        let left_frac = raw[*left] - raw[*left].floor();
        let right_frac = raw[*right] - raw[*right].floor();
        right_frac
            .partial_cmp(&left_frac)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    for index in order {
        if remainder == 0 {
            break;
        }
        if layers[index] < capacity_layers[index] {
            layers[index] += 1;
            remainder -= 1;
        }
    }
    let sum_layers: u32 = layers.iter().sum();
    let tensor_split: Vec<f32> = layers
        .iter()
        .map(|value| {
            if sum_layers == 0 {
                0.0
            } else {
                *value as f32 / sum_layers as f32
            }
        })
        .collect();
    let assignments: Vec<GpuAssignment> = executable
        .iter()
        .zip(usable.iter())
        .zip(layers.iter())
        .map(|((gpu, usable), layers)| GpuAssignment {
            device_id: gpu.id.clone(),
            name: gpu.name.clone(),
            free_bytes: gpu.free_bytes.unwrap_or(0),
            share: if total_usable == 0 {
                0.0
            } else {
                *usable as f32 / total_usable as f32
            },
            layers: *layers,
            weight_bytes: u64::from(*layers).saturating_mul(layer_bytes),
        })
        .collect();
    let mut notes = vec![
        "Layer split capacity is computed from free VRAM; native readback is still required after load."
            .to_string(),
        format!(
            "{} of {model_layers} transformer layers fit by capacity; remaining layers stay on CPU",
            offloaded
        ),
    ];
    if normalized_weights.is_some() {
        notes.push(
            "Layer shares use caller-supplied performance weights, not free-VRAM proportions."
                .to_string(),
        );
    } else {
        notes.push(
            "No performance weights were supplied: this is a free-VRAM capacity plan, not a performance recommendation. A single device may be faster."
                .to_string(),
        );
    }
    Some(MultiGpuPlan {
        schema_version: MULTI_GPU_PLAN_SCHEMA_VERSION,
        split_mode,
        total_layers: model_layers,
        offloaded_layers: sum_layers,
        assignments,
        tensor_split,
        total_free_bytes: executable
            .iter()
            .map(|gpu| gpu.free_bytes.unwrap_or(0))
            .sum(),
        estimated_weight_bytes: u64::from(sum_layers).saturating_mul(layer_bytes),
        feasible: sum_layers > 0,
        hardware_validated: false,
        performance_weighted: normalized_weights.is_some(),
        notes,
    })
}

/// Build the explicit tensor-split vector for a layer split. Kept separate so
/// tests can check normalization independently of capacity rounding.
pub fn normalized_split(layers: &[u32]) -> Vec<f32> {
    let total: u32 = layers.iter().sum();
    if total == 0 {
        return vec![0.0; layers.len()];
    }
    layers
        .iter()
        .map(|value| *value as f32 / total as f32)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gpu(id: &str, free: u64) -> GpuProfile {
        GpuProfile {
            id: id.to_string(),
            backend: "cuda".to_string(),
            name: id.to_string(),
            total_bytes: Some(free),
            free_bytes: Some(free),
            selectable: true,
        }
    }

    #[test]
    fn fewer_than_two_gpus_has_no_plan() {
        assert!(plan_multi_gpu(
            32,
            100 << 20,
            &[gpu("a", 4 << 30)],
            MultiGpuSplitMode::Layer
        )
        .is_none());
        assert!(plan_multi_gpu(32, 100 << 20, &[], MultiGpuSplitMode::Layer).is_none());
    }

    #[test]
    fn layer_split_is_proportional_and_valid() {
        let gpus = [gpu("a", 5 << 30), gpu("b", 3 << 30)];
        let plan = plan_multi_gpu(40, 100 << 20, &gpus, MultiGpuSplitMode::Layer).expect("plan");
        plan.validate().expect("valid plan");
        assert!(plan.feasible);
        assert_eq!(plan.assignments.len(), 2);
        assert!(plan.assignments[0].layers >= plan.assignments[1].layers);
        assert_eq!(plan.offloaded_layers, 40);
        assert!(!plan.hardware_validated);
    }

    #[test]
    fn oversized_model_leaves_layers_on_cpu() {
        let gpus = [gpu("a", 2 << 30), gpu("b", 2 << 30)];
        let plan = plan_multi_gpu(100, 500 << 20, &gpus, MultiGpuSplitMode::Layer).expect("plan");
        plan.validate().expect("valid plan");
        assert!(plan.offloaded_layers < 100);
        assert!(plan.feasible);
        assert!(plan
            .notes
            .iter()
            .any(|note| note.contains("remaining layers stay on CPU")));
    }

    #[test]
    fn zero_free_memory_is_infeasible_not_zero_bytes_success() {
        let gpus = [gpu("a", 0), gpu("b", 0)];
        let plan = plan_multi_gpu(32, 1 << 20, &gpus, MultiGpuSplitMode::Layer).expect("plan");
        assert!(!plan.feasible);
        assert_eq!(plan.offloaded_layers, 0);
    }

    #[test]
    fn measured_weights_drive_layer_share_not_free_vram() {
        let gpus = [gpu("intel", 10 << 30), gpu("nvidia", 4 << 30)];
        let plan = plan_multi_gpu_weighted(
            40,
            100 << 20,
            &gpus,
            MultiGpuSplitMode::Layer,
            Some(&[0.1, 0.9]),
        )
        .expect("plan");
        plan.validate().expect("valid");
        assert!(plan.performance_weighted);
        assert!(plan.assignments[1].layers > plan.assignments[0].layers);
        assert!(
            plan.notes
                .iter()
                .any(|note| note.contains("performance weights")),
            "weighted plan must name its basis"
        );
    }

    #[test]
    fn unweighted_plan_is_capacity_only() {
        let gpus = [gpu("intel", 10 << 30), gpu("nvidia", 4 << 30)];
        let plan = plan_multi_gpu(40, 100 << 20, &gpus, MultiGpuSplitMode::Layer).expect("plan");
        assert!(!plan.performance_weighted);
        assert!(
            plan.notes
                .iter()
                .any(|note| note.contains("not a performance recommendation")),
            "unweighted plan must warn that free VRAM is not performance"
        );
    }

    #[test]
    fn malformed_weights_fall_back_to_capacity_with_warning() {
        let gpus = [gpu("a", 4 << 30), gpu("b", 4 << 30)];
        let plan =
            plan_multi_gpu_weighted(20, 100 << 20, &gpus, MultiGpuSplitMode::Layer, Some(&[1.0]))
                .expect("plan");
        assert!(!plan.performance_weighted);
        assert!(plan.feasible);
    }

    #[test]
    fn split_normalization_sums_to_one() {
        let split = normalized_split(&[3, 1]);
        assert!((split.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert_eq!(normalized_split(&[0, 0]), vec![0.0, 0.0]);
    }
}
