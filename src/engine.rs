use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use parking_lot::Mutex;

use crate::index::{
    BlockEntry, InflightIoGuard, LeaseGuard, PrefixIndex, PrefixMatchResult, SsdExtent,
};
use crate::ram_tier::{AlignedBuffer, L1SlotTracker, L2RamPool, StagingBufferPool, StagingLease};
use crate::scheduler::{RequestScheduler, ScheduledDecision, SchedulerRequest};
use crate::ssd_tier::{DirectIoRequest, SsdSlabStore};
use crate::types::{
    BlockKey, BlockKind, EngineConfig, EngineStats, KvTierError, Result, TenantScope, TierLevel,
};

/// バッチ取得の結果。
pub struct BatchGetResult {
    pub tiers: Vec<TierLevel>,
    pub lens: Vec<usize>,
    pub leases: Vec<Option<LeaseGuard>>,
    pub aborted_by_deadline: bool,
    pub aborted_by_cost: bool,
}

/// 単一チェックポイント状態取得の結果。
pub struct StateGetResult {
    pub len: usize,
    pub tier: TierLevel,
    pub lease: Option<LeaseGuard>,
}

/// 3 階層 KV キャッシュ + Hybrid 状態管理エンジン本体（単一ノード完結・ゼロ RPC）。
pub struct KvTierEngine {
    config: EngineConfig,
    index: PrefixIndex,
    l1: L1SlotTracker,
    l2: L2RamPool,
    staging: Arc<StagingBufferPool>,
    l3: SsdSlabStore,
    scheduler: RequestScheduler,
    eviction_lock: Mutex<()>,

    l1_hits: AtomicU64,
    l2_hits: AtomicU64,
    l3_hits: AtomicU64,
    misses: AtomicU64,
    lazy_spills: AtomicU64,
    two_hit_skipped_spills: AtomicU64,
    l2_evictions: AtomicU64,
    prefetch_aborted_deadline: AtomicU64,
    prefetch_aborted_cost: AtomicU64,
    crc_failures: AtomicU64,
}

impl KvTierEngine {
    pub fn new(config: EngineConfig) -> Result<Self> {
        if config.page_size_bytes == 0 {
            return Err(KvTierError::InvalidArgument(
                "page_size_bytes must be > 0".to_string(),
            ));
        }
        let l3 = SsdSlabStore::new(
            &config.l3_dir,
            config.l3_capacity_bytes,
            config.l3_slab_size_bytes,
            config.l3_queue_depth,
            config.l3_ring_count,
            config.l3_o_direct,
            config.l3_io_backend,
            config.cleanup_l3_on_drop,
        )?;
        let l1 = L1SlotTracker::new(config.l1_capacity_bytes);
        let l2 = L2RamPool::new(config.l2_capacity_bytes, config.l2_eviction_policy);
        let staging = Arc::new(StagingBufferPool::new(config.staging_pool_bytes));
        let scheduler = RequestScheduler::new(config.scheduler_policy, config.max_wait_turns);

        Ok(Self {
            config,
            index: PrefixIndex::new(),
            l1,
            l2,
            staging,
            l3,
            scheduler,
            eviction_lock: Mutex::new(()),
            l1_hits: AtomicU64::new(0),
            l2_hits: AtomicU64::new(0),
            l3_hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            lazy_spills: AtomicU64::new(0),
            two_hit_skipped_spills: AtomicU64::new(0),
            l2_evictions: AtomicU64::new(0),
            prefetch_aborted_deadline: AtomicU64::new(0),
            prefetch_aborted_cost: AtomicU64::new(0),
            crc_failures: AtomicU64::new(0),
        })
    }

    pub fn config(&self) -> &EngineConfig {
        &self.config
    }

    pub fn ssd_store(&self) -> &SsdSlabStore {
        &self.l3
    }

    pub fn index(&self) -> &PrefixIndex {
        &self.index
    }

    /// L1 / L2 / L3 横断の最長プレフィックス一致検索（O(1)/チャンク）。
    pub fn lookup_prefix(
        &self,
        scope: TenantScope,
        chunk_keys: &[BlockKey],
        state_tag: Option<u64>,
    ) -> PrefixMatchResult {
        self.index.lookup_prefix(scope, chunk_keys, state_tag)
    }

    /// ページブロックを格納する（L2 RAM へ書き込み、容量超過時は 2-Hit + Lazy Spill で L3 へ退避）。
    pub fn put_page(
        &self,
        scope: TenantScope,
        key: BlockKey,
        data: &[u8],
        token_count: u32,
        pin_slot: Option<u8>,
        promote_to_l1: bool,
    ) -> Result<LeaseGuard> {
        self.put_block(
            scope,
            key,
            BlockKind::PageBlob,
            data,
            token_count,
            pin_slot,
            promote_to_l1,
        )
    }

    /// Hybrid チェックポイント状態塊（`StateBlob`）を格納する。
    pub fn put_state(
        &self,
        scope: TenantScope,
        key: BlockKey,
        data: &[u8],
        pin_slot: Option<u8>,
        promote_to_l1: bool,
    ) -> Result<LeaseGuard> {
        self.put_block(
            scope,
            key,
            BlockKind::StateBlob,
            data,
            0,
            pin_slot,
            promote_to_l1,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn put_block(
        &self,
        scope: TenantScope,
        key: BlockKey,
        kind: BlockKind,
        data: &[u8],
        token_count: u32,
        pin_slot: Option<u8>,
        promote_to_l1: bool,
    ) -> Result<LeaseGuard> {
        if data.is_empty() {
            return Err(KvTierError::InvalidArgument(
                "block data must not be empty".to_string(),
            ));
        }
        let crc = if self.config.enable_crc32 {
            crc32fast::hash(data)
        } else {
            0
        };

        let global_leases = self.index.global_lease_counter();
        let (entry, inserted) = self.index.get_or_insert_with(key, || {
            BlockEntry::new(key, scope, kind, data.len(), token_count, crc, global_leases)
        });

        if entry.scope != scope {
            return Err(KvTierError::InvalidArgument(
                "tenant scope mismatch on block key".to_string(),
            ));
        }

        // 先にリースを確保し、挿入・昇格中の追い出しを型レベルで禁止する
        let lease = entry.acquire_lease();

        if !inserted {
            entry.record_hit();
            if let Some(slot) = pin_slot {
                entry.pin(slot);
            }
            if let Some((slot_id, _)) = self.l2.get_and_touch(&key) {
                entry.residency.lock().l2_slot = Some(slot_id);
                if promote_to_l1 {
                    self.promote_entry_to_l1(key, &entry, data.len())?;
                }
                return Ok(lease);
            }
        }

        // L2 に不在のため、4096B アライン済みバッファを構築して L2 へ格納
        let buf = Arc::new(AlignedBuffer::from_slice(data)?);
        self.insert_into_l2_with_evict(key, &entry, buf)?;

        if let Some(slot) = pin_slot {
            entry.pin(slot);
        }
        if promote_to_l1 {
            self.promote_entry_to_l1(key, &entry, data.len())?;
        }

        Ok(lease)
    }

    fn promote_entry_to_l1(
        &self,
        key: BlockKey,
        entry: &Arc<BlockEntry>,
        payload_len: usize,
    ) -> Result<()> {
        let (l1_slot, evicted) = self.l1.allocate_slot(key, Arc::clone(entry), payload_len)?;
        entry.residency.lock().l1_slot = Some(l1_slot);
        for (ev_key, ev_entry) in evicted {
            if ev_key != key {
                ev_entry.residency.lock().l1_slot = None;
            }
        }
        Ok(())
    }

    /// L1 抽象スロットを明示的に解放して L2 以降のみに降格する。
    pub fn demote_from_l1(&self, scope: TenantScope, key: &BlockKey) -> bool {
        let Some(entry) = self.index.get_scoped(scope, key) else {
            return false;
        };
        let removed = self.l1.remove(key);
        entry.residency.lock().l1_slot = None;
        removed
    }

    fn insert_into_l2_with_evict(
        &self,
        key: BlockKey,
        entry: &Arc<BlockEntry>,
        buf: Arc<AlignedBuffer>,
    ) -> Result<()> {
        if let Ok(slot_id) = self.l2.insert_if_fits(key, Arc::clone(entry), Arc::clone(&buf)) {
            entry.residency.lock().l2_slot = Some(slot_id);
            return Ok(());
        }

        let _ev_guard = self.eviction_lock.lock();
        // ロック獲得後に再試行
        if let Ok(slot_id) = self.l2.insert_if_fits(key, Arc::clone(entry), Arc::clone(&buf)) {
            entry.residency.lock().l2_slot = Some(slot_id);
            return Ok(());
        }

        let needed = buf.aligned_cap();
        let victims = self.l2.collect_eviction_candidates(needed, &[key])?;

        // 2-Hit Admission Filter + Lazy Spill:
        // two_hit_admission が有効なら access_count >= 2 の温ブロックのみ L3 へ退避する。
        let mut to_spill = Vec::new();
        let mut skip_spill = Vec::new();
        for v in victims {
            let already_on_l3 = v.entry.residency.lock().l3_extent.is_some();
            let warm = !self.config.two_hit_admission || v.entry.access_count() >= 2;
            if warm && !already_on_l3 {
                to_spill.push(v);
            } else {
                if !already_on_l3 && !warm {
                    self.two_hit_skipped_spills.fetch_add(1, Ordering::Relaxed);
                }
                skip_spill.push(v);
            }
        }

        // 1. まず L3 退避不要なブロックを追い出しリストへ集める
        let mut commit_list: Vec<(BlockKey, u64)> = Vec::with_capacity(skip_spill.len() + to_spill.len());
        for v in &skip_spill {
            commit_list.push((v.key, v.slot_id));
        }

        // 2. 退避対象を io_uring バッチで L3 SSD へ書き込む
        let mut io_guards: Vec<InflightIoGuard> = Vec::with_capacity(to_spill.len());
        if !to_spill.is_empty() {
            let mut extents: Vec<SsdExtent> = Vec::with_capacity(to_spill.len());
            let mut reqs: Vec<DirectIoRequest> = Vec::with_capacity(to_spill.len());

            for v in &to_spill {
                io_guards.push(v.entry.acquire_inflight_io());
                match self.l3.allocate_extent(v.entry.payload_len) {
                    Ok(ext) => {
                        reqs.push(DirectIoRequest {
                            extent: ext,
                            buf_ptr: v.buffer.as_ptr() as *mut u8,
                            len: ext.aligned_len,
                            is_write: true,
                        });
                        extents.push(ext);
                    }
                    Err(e) => {
                        for free_ext in extents {
                            self.l3.free_extent(free_ext);
                        }
                        for rem in &skip_spill {
                            self.l2.requeue_candidate(rem.key);
                        }
                        for rem in &to_spill {
                            self.l2.requeue_candidate(rem.key);
                        }
                        return Err(e);
                    }
                }
            }

            if let Err(e) = self.l3.execute_batch(&reqs, None) {
                for free_ext in extents {
                    self.l3.free_extent(free_ext);
                }
                for rem in &skip_spill {
                    self.l2.requeue_candidate(rem.key);
                }
                for rem in &to_spill {
                    self.l2.requeue_candidate(rem.key);
                }
                return Err(e);
            }

            for (v, ext) in to_spill.iter().zip(extents.into_iter()) {
                {
                    let mut res = v.entry.residency.lock();
                    res.l3_extent = Some(ext);
                }
                self.l3.register_resident(v.key, Arc::clone(&v.entry), ext);
                self.lazy_spills.fetch_add(1, Ordering::Relaxed);
                commit_list.push((v.key, v.slot_id));
            }
        }

        // 3. 追い出し確定と新ブロック挿入を原子的に実行（空き領域横取り防止）
        let (evicted_entries, slot_id) = self.l2.commit_evicts_and_insert(
            &commit_list,
            key,
            Arc::clone(entry),
            buf,
        )?;
        drop(io_guards);

        for (ev_key, ev_entry) in evicted_entries {
            ev_entry.residency.lock().l2_slot = None;
            self.index.remove_if_empty(&ev_key);
            self.l2_evictions.fetch_add(1, Ordering::Relaxed);
        }

        entry.residency.lock().l2_slot = Some(slot_id);
        Ok(())
    }

    /// 複数ページを一括取得する（L1 -> L2 -> L3 `io_uring` バッチ昇格）。
    pub fn get_pages_batch(
        &self,
        scope: TenantScope,
        keys: &[BlockKey],
        out_buffers: &mut [&mut [u8]],
        deadline_us: Option<u64>,
    ) -> Result<BatchGetResult> {
        if keys.len() != out_buffers.len() {
            return Err(KvTierError::InvalidArgument(
                "keys and out_buffers length mismatch".to_string(),
            ));
        }

        let start = Instant::now();
        let n = keys.len();
        let mut tiers = vec![TierLevel::None; n];
        let mut lens = vec![0usize; n];
        let mut leases: Vec<Option<LeaseGuard>> = (0..n).map(|_| None).collect();

        struct L3Pending {
            idx: usize,
            key: BlockKey,
            entry: Arc<BlockEntry>,
            extent: SsdExtent,
            _io_guard: InflightIoGuard,
            staging: StagingLease,
        }

        let mut l3_pending: Vec<L3Pending> = Vec::new();

        for i in 0..n {
            let key = keys[i];
            let Some(entry) = self.index.get_scoped(scope, &key) else {
                self.misses.fetch_add(1, Ordering::Relaxed);
                continue;
            };

            let lease = entry.acquire_lease();
            entry.record_hit();

            let (in_l1, l3_ext) = {
                let res = entry.residency.lock();
                (res.l1_slot.is_some(), res.l3_extent)
            };

            // L2（または L1+L2 共存）からの高速コピー
            if let Some((_, buf)) = self.l2.get_and_touch(&key) {
                let plen = buf.payload_len();
                if out_buffers[i].len() < plen {
                    return Err(KvTierError::InvalidArgument(format!(
                        "output buffer {i} too small: {} < {plen}",
                        out_buffers[i].len()
                    )));
                }
                let src = buf.as_slice();
                if self.config.enable_crc32 {
                    let actual = crc32fast::hash(src);
                    if actual != entry.crc32 {
                        self.crc_failures.fetch_add(1, Ordering::Relaxed);
                        return Err(KvTierError::CrcMismatch {
                            expected: entry.crc32,
                            actual,
                        });
                    }
                }
                out_buffers[i][..plen].copy_from_slice(src);
                lens[i] = plen;
                if in_l1 {
                    tiers[i] = TierLevel::L1Vram;
                    self.l1_hits.fetch_add(1, Ordering::Relaxed);
                } else {
                    tiers[i] = TierLevel::L2Ram;
                    self.l2_hits.fetch_add(1, Ordering::Relaxed);
                }
                leases[i] = Some(lease);
                continue;
            }

            // L3 SSD に存在する場合はバッチ Read キューへ積む
            if let Some(ext) = l3_ext {
                if out_buffers[i].len() < ext.payload_len as usize {
                    return Err(KvTierError::InvalidArgument(format!(
                        "output buffer {i} too small for L3 payload: {} < {}",
                        out_buffers[i].len(),
                        ext.payload_len
                    )));
                }
                let io_guard = entry.acquire_inflight_io();
                let staging = self.staging.acquire(ext.payload_len as usize)?;
                leases[i] = Some(lease);
                l3_pending.push(L3Pending {
                    idx: i,
                    key,
                    entry,
                    extent: ext,
                    _io_guard: io_guard,
                    staging,
                });
            } else {
                self.misses.fetch_add(1, Ordering::Relaxed);
            }
        }

        let mut aborted_by_deadline = false;
        let mut aborted_by_cost = false;

        if !l3_pending.is_empty() {
            let eff_deadline = deadline_us.unwrap_or(self.config.default_prefetch_deadline_us);
            let elapsed_us = start.elapsed().as_micros() as u64;
            let total_bytes: u64 = l3_pending.iter().map(|p| p.extent.aligned_len as u64).sum();
            let total_tokens: u64 = l3_pending.iter().map(|p| p.entry.token_count as u64).sum();
            let est_ssd_us = (total_bytes as f64)
                / (self.config.assumed_ssd_bandwidth_gbps.max(0.1) * 1000.0);
            let recompute_us = (total_tokens as f64) * self.config.recompute_us_per_token;

            let remaining_us = eff_deadline.saturating_sub(elapsed_us);
            if eff_deadline > 0 && (elapsed_us >= eff_deadline || est_ssd_us > remaining_us as f64)
            {
                aborted_by_deadline = true;
                self.prefetch_aborted_deadline
                    .fetch_add(l3_pending.len() as u64, Ordering::Relaxed);
                for item in &l3_pending {
                    leases[item.idx] = None;
                }
            } else if self.config.enable_prefetch_cost_cutoff
                && total_tokens > 0
                && est_ssd_us >= recompute_us
            {
                aborted_by_cost = true;
                self.prefetch_aborted_cost
                    .fetch_add(l3_pending.len() as u64, Ordering::Relaxed);
                for item in &l3_pending {
                    leases[item.idx] = None;
                }
            } else {
                let mut reqs = Vec::with_capacity(l3_pending.len());
                for item in &mut l3_pending {
                    reqs.push(DirectIoRequest {
                        extent: item.extent,
                        buf_ptr: item.staging.as_mut_ptr(),
                        len: item.extent.aligned_len,
                        is_write: false,
                    });
                }
                self.l3.execute_batch(&reqs, None)?;

                for item in l3_pending {
                    let plen = item.extent.payload_len as usize;
                    {
                        let slice = &item.staging.as_slice()[..plen];
                        if self.config.enable_crc32 {
                            let actual = crc32fast::hash(slice);
                            if actual != item.entry.crc32 {
                                self.crc_failures.fetch_add(1, Ordering::Relaxed);
                                return Err(KvTierError::CrcMismatch {
                                    expected: item.entry.crc32,
                                    actual,
                                });
                            }
                        }
                        out_buffers[item.idx][..plen].copy_from_slice(slice);
                    }
                    lens[item.idx] = plen;
                    tiers[item.idx] = TierLevel::L3Ssd;
                    self.l3_hits.fetch_add(1, Ordering::Relaxed);

                    // Staging バッファをゼロコピーで L2 RAM へ昇格
                    let aligned_buf = Arc::new(item.staging.into_aligned_buffer());
                    let _ = self.insert_into_l2_with_evict(item.key, &item.entry, aligned_buf);
                }
            }
        }

        Ok(BatchGetResult {
            tiers,
            lens,
            leases,
            aborted_by_deadline,
            aborted_by_cost,
        })
    }

    /// Hybrid チェックポイント状態（`StateBlob`）を取得する。
    pub fn get_state(
        &self,
        scope: TenantScope,
        key: BlockKey,
        out_buf: &mut [u8],
        deadline_us: Option<u64>,
    ) -> Result<StateGetResult> {
        let mut bufs = [out_buf];
        let mut res = self.get_pages_batch(scope, &[key], &mut bufs, deadline_us)?;
        if res.aborted_by_deadline {
            return Err(KvTierError::DeadlineExceeded);
        }
        if res.aborted_by_cost {
            return Err(KvTierError::PrefetchCostAborted);
        }
        let tier = res.tiers[0];
        if tier == TierLevel::None {
            return Err(KvTierError::NotFound);
        }
        Ok(StateGetResult {
            len: res.lens[0],
            tier,
            lease: res.leases[0].take(),
        })
    }

    pub fn pin_block(&self, scope: TenantScope, key: &BlockKey, slot: u8) -> bool {
        let Some(entry) = self.index.get_scoped(scope, key) else {
            return false;
        };
        entry.pin(slot)
    }

    pub fn unpin_block(&self, scope: TenantScope, key: &BlockKey, slot: u8) -> bool {
        let Some(entry) = self.index.get_scoped(scope, key) else {
            return false;
        };
        entry.unpin(slot)
    }

    pub fn acquire_lease(&self, scope: TenantScope, key: &BlockKey) -> Option<LeaseGuard> {
        let entry = self.index.get_scoped(scope, key)?;
        Some(entry.acquire_lease())
    }

    pub fn enqueue_request(&self, spec: SchedulerRequest) {
        self.scheduler.enqueue(spec);
    }

    pub fn schedule_batch(&self, max_batch: usize) -> Vec<ScheduledDecision> {
        self.scheduler.schedule_batch(max_batch)
    }

    pub fn stats(&self) -> EngineStats {
        EngineStats {
            l1_hits: self.l1_hits.load(Ordering::Relaxed),
            l2_hits: self.l2_hits.load(Ordering::Relaxed),
            l3_hits: self.l3_hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            l1_entries: self.l1.entry_count() as u64,
            l2_entries: self.l2.entry_count() as u64,
            l3_entries: self.l3.entry_count() as u64,
            l1_bytes_used: self.l1.used_bytes() as u64,
            l2_bytes_used: self.l2.used_bytes() as u64,
            l3_bytes_used: self.l3.used_bytes(),
            l3_bytes_written: self.l3.bytes_written(),
            l3_bytes_read: self.l3.bytes_read(),
            lazy_spills: self.lazy_spills.load(Ordering::Relaxed),
            two_hit_skipped_spills: self.two_hit_skipped_spills.load(Ordering::Relaxed),
            l2_evictions: self.l2_evictions.load(Ordering::Relaxed),
            l3_evictions: self.l3.evictions(),
            prefetch_aborted_deadline: self.prefetch_aborted_deadline.load(Ordering::Relaxed),
            prefetch_aborted_cost: self.prefetch_aborted_cost.load(Ordering::Relaxed),
            crc_failures: self.crc_failures.load(Ordering::Relaxed),
            active_leases: self.index.active_lease_count(),
        }
    }

    /// L2 の追い出し可能ブロックをすべて L3 へバッチ退避して L2 を空にする（ドレイン・ベンチ用）。
    pub fn drain_l2_to_l3(&self) -> Result<usize> {
        let _ev_guard = self.eviction_lock.lock();
        let used = self.l2.used_bytes();
        if used == 0 {
            return Ok(0);
        }
        // 全容量分の追い出し候補を収集するため、一時的に全使用量相当を要求
        let mut drained = 0usize;
        let keys_and_slots = self.l2.snapshot_evictable();
        if keys_and_slots.is_empty() {
            return Ok(0);
        }

        let mut io_guards = Vec::with_capacity(keys_and_slots.len());
        let mut extents = Vec::with_capacity(keys_and_slots.len());
        let mut reqs = Vec::with_capacity(keys_and_slots.len());
        let mut spilled_indices = Vec::new();

        for (i, v) in keys_and_slots.iter().enumerate() {
            let already_on_l3 = v.entry.residency.lock().l3_extent.is_some();
            if !already_on_l3 {
                io_guards.push(v.entry.acquire_inflight_io());
                let ext = self.l3.allocate_extent(v.entry.payload_len)?;
                reqs.push(DirectIoRequest {
                    extent: ext,
                    buf_ptr: v.buffer.as_ptr() as *mut u8,
                    len: ext.aligned_len,
                    is_write: true,
                });
                extents.push(ext);
                spilled_indices.push(i);
            }
        }

        if !reqs.is_empty() {
            self.l3.execute_batch(&reqs, None)?;
            for (&orig_idx, ext) in spilled_indices.iter().zip(extents.into_iter()) {
                let v = &keys_and_slots[orig_idx];
                v.entry.residency.lock().l3_extent = Some(ext);
                self.l3.register_resident(v.key, Arc::clone(&v.entry), ext);
                self.lazy_spills.fetch_add(1, Ordering::Relaxed);
            }
        }

        for v in keys_and_slots {
            if let Some(ev_entry) = self.l2.commit_evict(&v.key, v.slot_id) {
                ev_entry.residency.lock().l2_slot = None;
                self.l2_evictions.fetch_add(1, Ordering::Relaxed);
                drained += 1;
            }
        }
        drop(io_guards);
        Ok(drained)
    }

    pub fn cleanup_l3(&self) -> std::io::Result<()> {
        self.l3.cleanup_files()
    }
}
