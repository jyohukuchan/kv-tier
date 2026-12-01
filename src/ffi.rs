use std::ffi::{c_char, CStr};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::PathBuf;
use std::ptr;
use std::slice;

use crate::engine::KvTierEngine;
use crate::index::{chain_chunk_hash, chain_state_hash, scope_root_hash, LeaseGuard};
use crate::scheduler::SchedulerRequest;
use crate::types::{
    BlockKey, EngineConfig, EngineStats, IoBackendKind, KvTierError, L2EvictionPolicy,
    SchedulerPolicy, TenantScope,
};

pub const KV_TIER_OK: i32 = 0;
pub const KV_TIER_ERR_INVALID_ARG: i32 = -1;
pub const KV_TIER_ERR_NOT_FOUND: i32 = -2;
pub const KV_TIER_ERR_OOM: i32 = -3;
pub const KV_TIER_ERR_IO: i32 = -4;
pub const KV_TIER_ERR_CRC: i32 = -5;
pub const KV_TIER_ERR_DEADLINE: i32 = -6;
pub const KV_TIER_ERR_COST_ABORTED: i32 = -7;
pub const KV_TIER_ERR_INTERNAL: i32 = -8;

#[repr(C)]
pub struct kv_tier_handle {
    engine: KvTierEngine,
}

#[repr(C)]
pub struct kv_tier_lease {
    _guard: LeaseGuard,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct kv_tier_scope_t {
    pub tenant_id: u64,
    pub shared_namespace: u64,
}

impl From<kv_tier_scope_t> for TenantScope {
    fn from(s: kv_tier_scope_t) -> Self {
        TenantScope::new(s.tenant_id, s.shared_namespace)
    }
}

#[repr(C)]
pub struct kv_tier_config_t {
    pub page_size_bytes: usize,
    pub l1_capacity_bytes: usize,
    pub l2_capacity_bytes: usize,
    pub staging_pool_bytes: usize,
    pub l2_eviction_policy: u8,
    pub l3_dir: *const c_char,
    pub l3_capacity_bytes: u64,
    pub l3_slab_size_bytes: u64,
    pub l3_queue_depth: u32,
    pub l3_ring_count: u32,
    pub l3_o_direct: bool,
    pub l3_io_backend: u8,
    pub two_hit_admission: bool,
    pub enable_crc32: bool,
    pub default_prefetch_deadline_us: u64,
    pub assumed_ssd_bandwidth_gbps: f64,
    pub recompute_us_per_token: f64,
    pub enable_prefetch_cost_cutoff: bool,
    pub scheduler_policy: u8,
    pub max_wait_turns: u32,
    pub cleanup_l3_on_drop: bool,
}

#[repr(C)]
pub struct kv_tier_prefix_result_t {
    pub matched_chunks: usize,
    pub l1_chunks: usize,
    pub l2_chunks: usize,
    pub l3_chunks: usize,
    pub has_state_hit: bool,
    pub state_tier: u8,
    pub state_key: [u8; 32],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct kv_tier_sched_req_t {
    pub request_id: u64,
    pub scope: kv_tier_scope_t,
    pub total_tokens: u32,
    pub matched_l1_blocks: u32,
    pub matched_l2_blocks: u32,
    pub matched_l3_blocks: u32,
    pub has_state_hit: bool,
    pub estimated_restore_us: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct kv_tier_sched_decision_t {
    pub request_id: u64,
    pub wait_turns: u32,
    pub starved_promoted: bool,
    pub affinity_score: u64,
}

#[repr(C)]
pub struct kv_tier_stats_t {
    pub l1_hits: u64,
    pub l2_hits: u64,
    pub l3_hits: u64,
    pub misses: u64,
    pub l1_entries: u64,
    pub l2_entries: u64,
    pub l3_entries: u64,
    pub l1_bytes_used: u64,
    pub l2_bytes_used: u64,
    pub l3_bytes_used: u64,
    pub l3_bytes_written: u64,
    pub l3_bytes_read: u64,
    pub lazy_spills: u64,
    pub two_hit_skipped_spills: u64,
    pub l2_evictions: u64,
    pub l3_evictions: u64,
    pub prefetch_aborted_deadline: u64,
    pub prefetch_aborted_cost: u64,
    pub crc_failures: u64,
    pub active_leases: u64,
}

impl From<EngineStats> for kv_tier_stats_t {
    fn from(s: EngineStats) -> Self {
        Self {
            l1_hits: s.l1_hits,
            l2_hits: s.l2_hits,
            l3_hits: s.l3_hits,
            misses: s.misses,
            l1_entries: s.l1_entries,
            l2_entries: s.l2_entries,
            l3_entries: s.l3_entries,
            l1_bytes_used: s.l1_bytes_used,
            l2_bytes_used: s.l2_bytes_used,
            l3_bytes_used: s.l3_bytes_used,
            l3_bytes_written: s.l3_bytes_written,
            l3_bytes_read: s.l3_bytes_read,
            lazy_spills: s.lazy_spills,
            two_hit_skipped_spills: s.two_hit_skipped_spills,
            l2_evictions: s.l2_evictions,
            l3_evictions: s.l3_evictions,
            prefetch_aborted_deadline: s.prefetch_aborted_deadline,
            prefetch_aborted_cost: s.prefetch_aborted_cost,
            crc_failures: s.crc_failures,
            active_leases: s.active_leases,
        }
    }
}

fn map_err(err: KvTierError) -> i32 {
    match err {
        KvTierError::InvalidArgument(_) => KV_TIER_ERR_INVALID_ARG,
        KvTierError::NotFound => KV_TIER_ERR_NOT_FOUND,
        KvTierError::OutOfMemory(_) => KV_TIER_ERR_OOM,
        KvTierError::Io(_) => KV_TIER_ERR_IO,
        KvTierError::CrcMismatch { .. } => KV_TIER_ERR_CRC,
        KvTierError::DeadlineExceeded => KV_TIER_ERR_DEADLINE,
        KvTierError::PrefetchCostAborted => KV_TIER_ERR_COST_ABORTED,
    }
}

fn ffi_guard<F: FnOnce() -> i32>(f: F) -> i32 {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(rc) => rc,
        Err(_) => KV_TIER_ERR_INTERNAL,
    }
}

#[no_mangle]
pub unsafe extern "C" fn kv_tier_config_default(out_cfg: *mut kv_tier_config_t) {
    if out_cfg.is_null() {
        return;
    }
    let def = EngineConfig::default();
    *out_cfg = kv_tier_config_t {
        page_size_bytes: def.page_size_bytes,
        l1_capacity_bytes: def.l1_capacity_bytes,
        l2_capacity_bytes: def.l2_capacity_bytes,
        staging_pool_bytes: def.staging_pool_bytes,
        l2_eviction_policy: def.l2_eviction_policy as u8,
        l3_dir: ptr::null(),
        l3_capacity_bytes: def.l3_capacity_bytes,
        l3_slab_size_bytes: def.l3_slab_size_bytes,
        l3_queue_depth: def.l3_queue_depth,
        l3_ring_count: def.l3_ring_count as u32,
        l3_o_direct: def.l3_o_direct,
        l3_io_backend: def.l3_io_backend as u8,
        two_hit_admission: def.two_hit_admission,
        enable_crc32: def.enable_crc32,
        default_prefetch_deadline_us: def.default_prefetch_deadline_us,
        assumed_ssd_bandwidth_gbps: def.assumed_ssd_bandwidth_gbps,
        recompute_us_per_token: def.recompute_us_per_token,
        enable_prefetch_cost_cutoff: def.enable_prefetch_cost_cutoff,
        scheduler_policy: def.scheduler_policy as u8,
        max_wait_turns: def.max_wait_turns,
        cleanup_l3_on_drop: def.cleanup_l3_on_drop,
    };
}

#[no_mangle]
pub unsafe extern "C" fn kv_tier_create(
    cfg: *const kv_tier_config_t,
    out_handle: *mut *mut kv_tier_handle,
) -> i32 {
    ffi_guard(|| {
        if out_handle.is_null() {
            return KV_TIER_ERR_INVALID_ARG;
        }
        *out_handle = ptr::null_mut();

        let mut rust_cfg = EngineConfig::default();
        if !cfg.is_null() {
            let c = &*cfg;
            rust_cfg.page_size_bytes = c.page_size_bytes;
            rust_cfg.l1_capacity_bytes = c.l1_capacity_bytes;
            rust_cfg.l2_capacity_bytes = c.l2_capacity_bytes;
            rust_cfg.staging_pool_bytes = c.staging_pool_bytes;
            rust_cfg.l2_eviction_policy = if c.l2_eviction_policy == 1 {
                L2EvictionPolicy::Clock
            } else {
                L2EvictionPolicy::Slru
            };
            if !c.l3_dir.is_null() {
                let Ok(s) = CStr::from_ptr(c.l3_dir).to_str() else {
                    return KV_TIER_ERR_INVALID_ARG;
                };
                if !s.is_empty() {
                    rust_cfg.l3_dir = PathBuf::from(s);
                }
            }
            rust_cfg.l3_capacity_bytes = c.l3_capacity_bytes;
            rust_cfg.l3_slab_size_bytes = c.l3_slab_size_bytes;
            rust_cfg.l3_queue_depth = c.l3_queue_depth;
            rust_cfg.l3_ring_count = c.l3_ring_count.max(1) as usize;
            rust_cfg.l3_o_direct = c.l3_o_direct;
            rust_cfg.l3_io_backend = if c.l3_io_backend == 1 {
                IoBackendKind::SyncPosix
            } else {
                IoBackendKind::IoUring
            };
            rust_cfg.two_hit_admission = c.two_hit_admission;
            rust_cfg.enable_crc32 = c.enable_crc32;
            rust_cfg.default_prefetch_deadline_us = c.default_prefetch_deadline_us;
            rust_cfg.assumed_ssd_bandwidth_gbps = c.assumed_ssd_bandwidth_gbps;
            rust_cfg.recompute_us_per_token = c.recompute_us_per_token;
            rust_cfg.enable_prefetch_cost_cutoff = c.enable_prefetch_cost_cutoff;
            rust_cfg.scheduler_policy = if c.scheduler_policy == 0 {
                SchedulerPolicy::Fifo
            } else {
                SchedulerPolicy::BoundedLpm
            };
            rust_cfg.max_wait_turns = c.max_wait_turns;
            rust_cfg.cleanup_l3_on_drop = c.cleanup_l3_on_drop;
        }

        match KvTierEngine::new(rust_cfg) {
            Ok(engine) => {
                let boxed = Box::new(kv_tier_handle { engine });
                *out_handle = Box::into_raw(boxed);
                KV_TIER_OK
            }
            Err(e) => map_err(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn kv_tier_destroy(handle: *mut kv_tier_handle) {
    if !handle.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            drop(Box::from_raw(handle));
        }));
    }
}

#[no_mangle]
pub unsafe extern "C" fn kv_tier_compute_chunk_key(
    scope: kv_tier_scope_t,
    parent_key_or_null: *const u8,
    tokens: *const u32,
    token_len: usize,
    out_key: *mut u8,
) -> i32 {
    ffi_guard(|| {
        if out_key.is_null() || (token_len > 0 && tokens.is_null()) {
            return KV_TIER_ERR_INVALID_ARG;
        }
        let sc: TenantScope = scope.into();
        let parent = if parent_key_or_null.is_null() {
            scope_root_hash(sc)
        } else {
            let mut arr = [0u8; 32];
            arr.copy_from_slice(slice::from_raw_parts(parent_key_or_null, 32));
            BlockKey(arr)
        };
        let tok_slice = if token_len == 0 {
            &[]
        } else {
            slice::from_raw_parts(tokens, token_len)
        };
        let key = chain_chunk_hash(sc, &parent, tok_slice);
        slice::from_raw_parts_mut(out_key, 32).copy_from_slice(&key.0);
        KV_TIER_OK
    })
}

#[no_mangle]
pub unsafe extern "C" fn kv_tier_compute_state_key(
    scope: kv_tier_scope_t,
    prefix_key: *const u8,
    state_tag: u64,
    out_key: *mut u8,
) -> i32 {
    ffi_guard(|| {
        if prefix_key.is_null() || out_key.is_null() {
            return KV_TIER_ERR_INVALID_ARG;
        }
        let mut p = [0u8; 32];
        p.copy_from_slice(slice::from_raw_parts(prefix_key, 32));
        let key = chain_state_hash(scope.into(), &BlockKey(p), state_tag);
        slice::from_raw_parts_mut(out_key, 32).copy_from_slice(&key.0);
        KV_TIER_OK
    })
}

#[no_mangle]
pub unsafe extern "C" fn kv_tier_lookup_prefix(
    handle: *mut kv_tier_handle,
    scope: kv_tier_scope_t,
    chunk_keys_32: *const u8,
    num_chunks: usize,
    check_state: bool,
    state_tag: u64,
    out_chunk_tiers_or_null: *mut u8,
    out_result: *mut kv_tier_prefix_result_t,
) -> i32 {
    ffi_guard(|| {
        if handle.is_null() || out_result.is_null() || (num_chunks > 0 && chunk_keys_32.is_null()) {
            return KV_TIER_ERR_INVALID_ARG;
        }
        let eng = &(*handle).engine;
        let mut keys = Vec::with_capacity(num_chunks);
        if num_chunks > 0 {
            let raw = slice::from_raw_parts(chunk_keys_32, num_chunks * 32);
            for chunk in raw.chunks_exact(32) {
                let mut arr = [0u8; 32];
                arr.copy_from_slice(chunk);
                keys.push(BlockKey(arr));
            }
        }
        let res = eng.lookup_prefix(scope.into(), &keys, check_state.then_some(state_tag));
        if !out_chunk_tiers_or_null.is_null() && !res.per_chunk_tier.is_empty() {
            let dst = slice::from_raw_parts_mut(out_chunk_tiers_or_null, res.matched_chunks);
            for (i, &t) in res.per_chunk_tier.iter().enumerate() {
                dst[i] = t as u8;
            }
        }
        let mut state_key_bytes = [0u8; 32];
        let has_state_hit = if let Some(sk) = res.state_key {
            state_key_bytes = sk.0;
            true
        } else {
            false
        };
        *out_result = kv_tier_prefix_result_t {
            matched_chunks: res.matched_chunks,
            l1_chunks: res.l1_chunks,
            l2_chunks: res.l2_chunks,
            l3_chunks: res.l3_chunks,
            has_state_hit,
            state_tier: res.state_tier as u8,
            state_key: state_key_bytes,
        };
        KV_TIER_OK
    })
}

#[no_mangle]
pub unsafe extern "C" fn kv_tier_put_page(
    handle: *mut kv_tier_handle,
    scope: kv_tier_scope_t,
    key: *const u8,
    data: *const u8,
    data_len: usize,
    token_count: u32,
    pin_slot: i32,
    promote_to_l1: bool,
    out_lease: *mut *mut kv_tier_lease,
) -> i32 {
    ffi_guard(|| {
        if handle.is_null() || key.is_null() || data.is_null() || data_len == 0 {
            return KV_TIER_ERR_INVALID_ARG;
        }
        let eng = &(*handle).engine;
        let mut k = [0u8; 32];
        k.copy_from_slice(slice::from_raw_parts(key, 32));
        let bytes = slice::from_raw_parts(data, data_len);
        let pin = if pin_slot >= 0 && pin_slot < 8 {
            Some(pin_slot as u8)
        } else {
            None
        };
        match eng.put_page(scope.into(), BlockKey(k), bytes, token_count, pin, promote_to_l1) {
            Ok(lease) => {
                if !out_lease.is_null() {
                    *out_lease = Box::into_raw(Box::new(kv_tier_lease { _guard: lease }));
                }
                KV_TIER_OK
            }
            Err(e) => map_err(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn kv_tier_get_pages_batch(
    handle: *mut kv_tier_handle,
    scope: kv_tier_scope_t,
    keys_32: *const u8,
    count: usize,
    out_ptrs: *mut *mut u8,
    out_caps: *const usize,
    out_lens: *mut usize,
    out_tiers: *mut u8,
    deadline_us: u64,
    out_leases: *mut *mut kv_tier_lease,
) -> i32 {
    ffi_guard(|| {
        if handle.is_null() {
            return KV_TIER_ERR_INVALID_ARG;
        }
        if count == 0 {
            return KV_TIER_OK;
        }
        if keys_32.is_null() || out_ptrs.is_null() || out_caps.is_null() {
            return KV_TIER_ERR_INVALID_ARG;
        }

        let eng = &(*handle).engine;
        let raw_keys = slice::from_raw_parts(keys_32, count * 32);
        let mut keys = Vec::with_capacity(count);
        for chunk in raw_keys.chunks_exact(32) {
            let mut k = [0u8; 32];
            k.copy_from_slice(chunk);
            keys.push(BlockKey(k));
        }

        let ptrs = slice::from_raw_parts(out_ptrs, count);
        let caps = slice::from_raw_parts(out_caps, count);
        let mut out_slices: Vec<&mut [u8]> = Vec::with_capacity(count);
        for i in 0..count {
            if ptrs[i].is_null() {
                return KV_TIER_ERR_INVALID_ARG;
            }
            out_slices.push(slice::from_raw_parts_mut(ptrs[i], caps[i]));
        }

        let dl = if deadline_us == 0 { None } else { Some(deadline_us) };
        match eng.get_pages_batch(scope.into(), &keys, &mut out_slices, dl) {
            Ok(res) => {
                if !out_lens.is_null() {
                    let lens = slice::from_raw_parts_mut(out_lens, count);
                    lens.copy_from_slice(&res.lens);
                }
                if !out_tiers.is_null() {
                    let tiers = slice::from_raw_parts_mut(out_tiers, count);
                    for (i, &t) in res.tiers.iter().enumerate() {
                        tiers[i] = t as u8;
                    }
                }
                if !out_leases.is_null() {
                    let leases_out = slice::from_raw_parts_mut(out_leases, count);
                    for (i, l_opt) in res.leases.into_iter().enumerate() {
                        leases_out[i] = match l_opt {
                            Some(guard) => {
                                Box::into_raw(Box::new(kv_tier_lease { _guard: guard }))
                            }
                            None => ptr::null_mut(),
                        };
                    }
                }
                if res.aborted_by_deadline {
                    KV_TIER_ERR_DEADLINE
                } else if res.aborted_by_cost {
                    KV_TIER_ERR_COST_ABORTED
                } else {
                    KV_TIER_OK
                }
            }
            Err(e) => map_err(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn kv_tier_put_state(
    handle: *mut kv_tier_handle,
    scope: kv_tier_scope_t,
    key: *const u8,
    data: *const u8,
    data_len: usize,
    pin_slot: i32,
    promote_to_l1: bool,
    out_lease: *mut *mut kv_tier_lease,
) -> i32 {
    ffi_guard(|| {
        if handle.is_null() || key.is_null() || data.is_null() || data_len == 0 {
            return KV_TIER_ERR_INVALID_ARG;
        }
        let eng = &(*handle).engine;
        let mut k = [0u8; 32];
        k.copy_from_slice(slice::from_raw_parts(key, 32));
        let bytes = slice::from_raw_parts(data, data_len);
        let pin = if pin_slot >= 0 && pin_slot < 8 {
            Some(pin_slot as u8)
        } else {
            None
        };
        match eng.put_state(scope.into(), BlockKey(k), bytes, pin, promote_to_l1) {
            Ok(lease) => {
                if !out_lease.is_null() {
                    *out_lease = Box::into_raw(Box::new(kv_tier_lease { _guard: lease }));
                }
                KV_TIER_OK
            }
            Err(e) => map_err(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn kv_tier_get_state(
    handle: *mut kv_tier_handle,
    scope: kv_tier_scope_t,
    key: *const u8,
    out_buf: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
    out_tier: *mut u8,
    deadline_us: u64,
    out_lease: *mut *mut kv_tier_lease,
) -> i32 {
    ffi_guard(|| {
        if handle.is_null() || key.is_null() || out_buf.is_null() || out_cap == 0 {
            return KV_TIER_ERR_INVALID_ARG;
        }
        let eng = &(*handle).engine;
        let mut k = [0u8; 32];
        k.copy_from_slice(slice::from_raw_parts(key, 32));
        let buf = slice::from_raw_parts_mut(out_buf, out_cap);
        let dl = if deadline_us == 0 { None } else { Some(deadline_us) };
        match eng.get_state(scope.into(), BlockKey(k), buf, dl) {
            Ok(res) => {
                if !out_len.is_null() {
                    *out_len = res.len;
                }
                if !out_tier.is_null() {
                    *out_tier = res.tier as u8;
                }
                if !out_lease.is_null() {
                    *out_lease = match res.lease {
                        Some(guard) => Box::into_raw(Box::new(kv_tier_lease { _guard: guard })),
                        None => ptr::null_mut(),
                    };
                }
                KV_TIER_OK
            }
            Err(e) => map_err(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn kv_tier_pin_block(
    handle: *mut kv_tier_handle,
    scope: kv_tier_scope_t,
    key: *const u8,
    pin_slot: u8,
) -> i32 {
    ffi_guard(|| {
        if handle.is_null() || key.is_null() {
            return KV_TIER_ERR_INVALID_ARG;
        }
        let mut k = [0u8; 32];
        k.copy_from_slice(slice::from_raw_parts(key, 32));
        if (*handle).engine.pin_block(scope.into(), &BlockKey(k), pin_slot) {
            KV_TIER_OK
        } else {
            KV_TIER_ERR_NOT_FOUND
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn kv_tier_unpin_block(
    handle: *mut kv_tier_handle,
    scope: kv_tier_scope_t,
    key: *const u8,
    pin_slot: u8,
) -> i32 {
    ffi_guard(|| {
        if handle.is_null() || key.is_null() {
            return KV_TIER_ERR_INVALID_ARG;
        }
        let mut k = [0u8; 32];
        k.copy_from_slice(slice::from_raw_parts(key, 32));
        if (*handle).engine.unpin_block(scope.into(), &BlockKey(k), pin_slot) {
            KV_TIER_OK
        } else {
            KV_TIER_ERR_NOT_FOUND
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn kv_tier_enqueue_request(
    handle: *mut kv_tier_handle,
    req: *const kv_tier_sched_req_t,
) -> i32 {
    ffi_guard(|| {
        if handle.is_null() || req.is_null() {
            return KV_TIER_ERR_INVALID_ARG;
        }
        let r = &*req;
        (*handle).engine.enqueue_request(SchedulerRequest {
            request_id: r.request_id,
            scope: r.scope.into(),
            total_tokens: r.total_tokens,
            matched_l1_blocks: r.matched_l1_blocks,
            matched_l2_blocks: r.matched_l2_blocks,
            matched_l3_blocks: r.matched_l3_blocks,
            has_state_hit: r.has_state_hit,
            estimated_restore_us: r.estimated_restore_us,
        });
        KV_TIER_OK
    })
}

#[no_mangle]
pub unsafe extern "C" fn kv_tier_schedule_batch(
    handle: *mut kv_tier_handle,
    max_batch: usize,
    out_decisions: *mut kv_tier_sched_decision_t,
    out_count: *mut usize,
) -> i32 {
    ffi_guard(|| {
        if handle.is_null() || out_count.is_null() || (max_batch > 0 && out_decisions.is_null()) {
            return KV_TIER_ERR_INVALID_ARG;
        }
        let decisions = (*handle).engine.schedule_batch(max_batch);
        let n = decisions.len();
        *out_count = n;
        if n > 0 {
            let dst = slice::from_raw_parts_mut(out_decisions, n);
            for (i, d) in decisions.into_iter().enumerate() {
                dst[i] = kv_tier_sched_decision_t {
                    request_id: d.request_id,
                    wait_turns: d.wait_turns,
                    starved_promoted: d.starved_promoted,
                    affinity_score: d.affinity_score,
                };
            }
        }
        KV_TIER_OK
    })
}

#[no_mangle]
pub unsafe extern "C" fn kv_tier_release_lease(lease: *mut kv_tier_lease) {
    if !lease.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            drop(Box::from_raw(lease));
        }));
    }
}

#[no_mangle]
pub unsafe extern "C" fn kv_tier_demote_from_l1(
    handle: *mut kv_tier_handle,
    scope: kv_tier_scope_t,
    key: *const u8,
) -> i32 {
    ffi_guard(|| {
        if handle.is_null() || key.is_null() {
            return KV_TIER_ERR_INVALID_ARG;
        }
        let mut k = [0u8; 32];
        k.copy_from_slice(slice::from_raw_parts(key, 32));
        if (*handle).engine.demote_from_l1(scope.into(), &BlockKey(k)) {
            KV_TIER_OK
        } else {
            KV_TIER_ERR_NOT_FOUND
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn kv_tier_drain_l2_to_l3(
    handle: *mut kv_tier_handle,
    out_drained: *mut usize,
) -> i32 {
    ffi_guard(|| {
        if handle.is_null() {
            return KV_TIER_ERR_INVALID_ARG;
        }
        match (*handle).engine.drain_l2_to_l3() {
            Ok(n) => {
                if !out_drained.is_null() {
                    *out_drained = n;
                }
                KV_TIER_OK
            }
            Err(e) => map_err(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn kv_tier_stats(
    handle: *mut kv_tier_handle,
    out_stats: *mut kv_tier_stats_t,
) -> i32 {
    ffi_guard(|| {
        if handle.is_null() || out_stats.is_null() {
            return KV_TIER_ERR_INVALID_ARG;
        }
        *out_stats = (*handle).engine.stats().into();
        KV_TIER_OK
    })
}
