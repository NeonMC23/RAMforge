//! R6 advanced KV cache and context intelligence.

pub mod architecture;
pub mod formats;
pub mod registry;

pub use architecture::{AttentionKind, KvArchitecture, KvEstimate, KV_ARCH_SCHEMA_VERSION};
pub use formats::{
    format_matrix, format_supported, KvFormatCapability, KvSupport, KV_FORMAT_SCHEMA_VERSION,
};
pub use registry::{
    KvAllocationObservation, KvQualityComparison, KvRegistry, KvReuseObservation,
    KV_REGISTRY_SCHEMA_VERSION, MAX_KV_ALLOCATIONS, MAX_KV_ARCHITECTURES, MAX_KV_QUALITY,
    MAX_KV_REUSE,
};
