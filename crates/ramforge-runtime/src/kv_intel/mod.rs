//! R6 advanced KV cache and context intelligence.

pub mod architecture;
pub mod formats;
pub mod registry;

pub use architecture::{
    allocated_context_tokens, allocated_context_tokens_checked, AttentionKind, HybridStateLayout,
    HybridStatePlacementSplit, KvArchitecture, KvEstimate, KvSequenceMode, KvStateBreakdown,
    KV_ARCH_SCHEMA_VERSION,
};
pub use formats::{
    format_matrix, format_supported, format_supported_for_side, KvFormatCapability, KvSide,
    KvSupport, KV_FORMAT_SCHEMA_VERSION,
};
pub use registry::{
    KvAllocationObservation, KvBufferPlacement, KvQualityComparison, KvQualityQuery, KvRegistry,
    KvReuseObservation, KV_QUALITY_EVIDENCE_VERSION, KV_REGISTRY_SCHEMA_VERSION,
    MAX_KV_ALLOCATIONS, MAX_KV_ARCHITECTURES, MAX_KV_BUFFERS, MAX_KV_QUALITY, MAX_KV_REUSE,
    MIN_KV_QUALITY_PROMPTS,
};
