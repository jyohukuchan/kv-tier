pub mod engine;
pub mod ffi;
pub mod index;
pub mod ram_tier;
pub mod scheduler;
pub mod ssd_tier;
pub mod types;

pub use engine::{BatchGetResult, KvTierEngine, StateGetResult};
pub use index::{
    chain_chunk_hash, chain_state_hash, compute_chunk_keys, scope_root_hash, BlockEntry,
    InflightIoGuard, LeaseGuard, PrefixIndex, PrefixMatchResult, SsdExtent, TierResidency,
    NUM_PIN_SLOTS,
};
pub use ram_tier::{
    align_up_4096, AlignedBuffer, L1SlotTracker, L2RamPool, StagingBufferPool, StagingLease,
    PAGE_ALIGN,
};
pub use scheduler::{RequestScheduler, ScheduledDecision, SchedulerRequest};
pub use ssd_tier::{DirectIoRequest, SsdSlabStore};
pub use types::{
    BlockKey, BlockKind, EngineConfig, EngineStats, IoBackendKind, KvTierError, L2EvictionPolicy,
    Result, SchedulerPolicy, TenantScope, TierLevel,
};
