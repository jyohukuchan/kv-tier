use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::collections::{BTreeMap, VecDeque};
use std::ptr::NonNull;
use std::sync::Arc;

use hashbrown::HashMap;
use parking_lot::Mutex;

use crate::index::BlockEntry;
use crate::types::{BlockKey, KvTierError, L2EvictionPolicy, Result};

/// `O_DIRECT` およびページ境界の要件（4096 バイト）。
pub const PAGE_ALIGN: usize = 4096;

#[inline]
pub const fn align_up_4096(len: usize) -> usize {
    let min_len = if len == 0 { PAGE_ALIGN } else { len };
    (min_len + PAGE_ALIGN - 1) & !(PAGE_ALIGN - 1)
}

/// 4096B アライン済みの Host RAM バッファ。
/// L2 キャッシュおよび L2<->L3 `O_DIRECT` `io_uring` 転送でゼロコピー共用する。
pub struct AlignedBuffer {
    ptr: NonNull<u8>,
    aligned_cap: usize,
    payload_len: usize,
}

unsafe impl Send for AlignedBuffer {}
unsafe impl Sync for AlignedBuffer {}

impl AlignedBuffer {
    pub fn new(payload_len: usize) -> Result<Self> {
        let aligned_cap = align_up_4096(payload_len);
        let layout = Layout::from_size_align(aligned_cap, PAGE_ALIGN)
            .map_err(|e| KvTierError::InvalidArgument(format!("invalid layout: {e}")))?;
        let raw = unsafe { alloc_zeroed(layout) };
        let Some(ptr) = NonNull::new(raw) else {
            return Err(KvTierError::OutOfMemory(format!(
                "failed to allocate {aligned_cap} bytes (4096B aligned)"
            )));
        };
        Ok(Self {
            ptr,
            aligned_cap,
            payload_len,
        })
    }

    pub fn from_slice(data: &[u8]) -> Result<Self> {
        let mut buf = Self::new(data.len())?;
        if !data.is_empty() {
            buf.as_mut_aligned_slice()[..data.len()].copy_from_slice(data);
        }
        Ok(buf)
    }

    #[inline]
    pub fn payload_len(&self) -> usize {
        self.payload_len
    }

    #[inline]
    pub fn set_payload_len(&mut self, len: usize) -> Result<()> {
        if len > self.aligned_cap {
            return Err(KvTierError::InvalidArgument(format!(
                "payload_len {len} exceeds aligned_cap {}",
                self.aligned_cap
            )));
        }
        self.payload_len = len;
        Ok(())
    }

    #[inline]
    pub fn aligned_cap(&self) -> usize {
        self.aligned_cap
    }

    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.payload_len) }
    }

    #[inline]
    pub fn as_aligned_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.aligned_cap) }
    }

    #[inline]
    pub fn as_mut_aligned_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.aligned_cap) }
    }
}

impl Drop for AlignedBuffer {
    fn drop(&mut self) {
        if let Ok(layout) = Layout::from_size_align(self.aligned_cap, PAGE_ALIGN) {
            unsafe {
                dealloc(self.ptr.as_ptr(), layout);
            }
        }
    }
}

/// Pinned Staging 想定の専用バッファプール（L2 キャッシュ本体とは厳格分離）。
pub struct StagingBufferPool {
    capacity_bytes: usize,
    inner: Mutex<StagingPoolInner>,
}

struct StagingPoolInner {
    in_use_bytes: usize,
    pooled_bytes: usize,
    free_buckets: BTreeMap<usize, Vec<AlignedBuffer>>,
}

impl StagingBufferPool {
    pub fn new(capacity_bytes: usize) -> Self {
        Self {
            capacity_bytes: capacity_bytes.max(PAGE_ALIGN),
            inner: Mutex::new(StagingPoolInner {
                in_use_bytes: 0,
                pooled_bytes: 0,
                free_buckets: BTreeMap::new(),
            }),
        }
    }

    pub fn acquire(self: &Arc<Self>, payload_len: usize) -> Result<StagingLease> {
        let needed = align_up_4096(payload_len);
        let mut guard = self.inner.lock();

        if guard.in_use_bytes + needed > self.capacity_bytes {
            return Err(KvTierError::OutOfMemory(format!(
                "staging pool exhausted: in_use={}, needed={}, cap={}",
                guard.in_use_bytes, needed, self.capacity_bytes
            )));
        }

        // 完全一致バケットから再利用を試みる
        let reused = if let Some(vec) = guard.free_buckets.get_mut(&needed) {
            vec.pop()
        } else {
            None
        };

        let mut buf = if let Some(b) = reused {
            guard.pooled_bytes -= b.aligned_cap();
            b
        } else {
            // 新規確保前に、プール済みバッファの合計が上限を超えないよう余剰を解放する
            while guard.in_use_bytes + guard.pooled_bytes + needed > self.capacity_bytes {
                let first_key = guard.free_buckets.keys().next().copied();
                let Some(k) = first_key else { break };
                let (dropped_cap, is_empty) = if let Some(vec) = guard.free_buckets.get_mut(&k) {
                    let cap = vec.pop().map(|d| d.aligned_cap()).unwrap_or(0);
                    (cap, vec.is_empty())
                } else {
                    (0, false)
                };
                guard.pooled_bytes = guard.pooled_bytes.saturating_sub(dropped_cap);
                if is_empty {
                    guard.free_buckets.remove(&k);
                }
            }
            drop(guard);
            let b = AlignedBuffer::new(payload_len)?;
            guard = self.inner.lock();
            if guard.in_use_bytes + b.aligned_cap() > self.capacity_bytes {
                return Err(KvTierError::OutOfMemory(
                    "staging pool exhausted concurrently".to_string(),
                ));
            }
            b
        };

        buf.set_payload_len(payload_len)?;
        guard.in_use_bytes += buf.aligned_cap();

        Ok(StagingLease {
            pool: Arc::clone(self),
            buf: Some(buf),
        })
    }

    fn release(&self, buf: AlignedBuffer) {
        let cap = buf.aligned_cap();
        let mut guard = self.inner.lock();
        guard.in_use_bytes = guard.in_use_bytes.saturating_sub(cap);
        if guard.in_use_bytes + guard.pooled_bytes + cap <= self.capacity_bytes {
            guard.pooled_bytes += cap;
            guard.free_buckets.entry(cap).or_default().push(buf);
        }
        // 上限を超える場合はそのまま Drop して OS へ返却する
    }

    pub fn in_use_bytes(&self) -> usize {
        self.inner.lock().in_use_bytes
    }
}

/// Staging バッファの RAII リース。Drop 時に自動的にプールへ返却される。
pub struct StagingLease {
    pool: Arc<StagingBufferPool>,
    buf: Option<AlignedBuffer>,
}

impl StagingLease {
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        self.buf.as_ref().expect("staging buffer present").as_slice()
    }

    #[inline]
    pub fn as_aligned_slice(&self) -> &[u8] {
        self.buf
            .as_ref()
            .expect("staging buffer present")
            .as_aligned_slice()
    }

    #[inline]
    pub fn as_mut_aligned_slice(&mut self) -> &mut [u8] {
        self.buf
            .as_mut()
            .expect("staging buffer present")
            .as_mut_aligned_slice()
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.buf
            .as_mut()
            .expect("staging buffer present")
            .as_mut_ptr()
    }

    #[inline]
    pub fn aligned_cap(&self) -> usize {
        self.buf.as_ref().expect("staging buffer present").aligned_cap()
    }

    #[inline]
    pub fn payload_len(&self) -> usize {
        self.buf.as_ref().expect("staging buffer present").payload_len()
    }

    /// Staging バッファを直接 `Arc<AlignedBuffer>` に昇格して L2 昇格時のコピーを省く。
    pub fn into_aligned_buffer(mut self) -> AlignedBuffer {
        let buf = self.buf.take().expect("staging buffer present");
        let cap = buf.aligned_cap();
        let mut guard = self.pool.inner.lock();
        guard.in_use_bytes = guard.in_use_bytes.saturating_sub(cap);
        buf
    }
}

impl Drop for StagingLease {
    fn drop(&mut self) {
        if let Some(buf) = self.buf.take() {
            self.pool.release(buf);
        }
    }
}

/// L1 抽象スロット（GPU VRAM 常駐追跡用）の軽量マネージャ。
pub struct L1SlotTracker {
    capacity_bytes: usize,
    inner: Mutex<L1TrackerInner>,
}

struct L1TrackerInner {
    used_bytes: usize,
    next_slot_id: u64,
    fifo: VecDeque<(BlockKey, Arc<BlockEntry>, usize)>,
    present: HashMap<BlockKey, (u64, usize)>,
}

impl L1SlotTracker {
    pub fn new(capacity_bytes: usize) -> Self {
        Self {
            capacity_bytes,
            inner: Mutex::new(L1TrackerInner {
                used_bytes: 0,
                next_slot_id: 1,
                fifo: VecDeque::new(),
                present: HashMap::new(),
            }),
        }
    }

    pub fn used_bytes(&self) -> usize {
        self.inner.lock().used_bytes
    }

    pub fn entry_count(&self) -> usize {
        self.inner.lock().present.len()
    }

    /// L1 スロットへ登録し、容量超過時は Evict 可能な古い L1 エントリを降格対象として返す。
    pub fn allocate_slot(
        &self,
        key: BlockKey,
        entry: Arc<BlockEntry>,
        bytes: usize,
    ) -> Result<(u64, Vec<(BlockKey, Arc<BlockEntry>)>)> {
        if bytes > self.capacity_bytes {
            return Err(KvTierError::OutOfMemory(format!(
                "block size {bytes} exceeds L1 capacity {}",
                self.capacity_bytes
            )));
        }
        let mut guard = self.inner.lock();
        if let Some(&(slot_id, _)) = guard.present.get(&key) {
            return Ok((slot_id, Vec::new()));
        }

        let mut evicted = Vec::new();
        let max_scan = guard.fifo.len().saturating_mul(2).max(16);
        let mut scanned = 0usize;
        while guard.used_bytes + bytes > self.capacity_bytes && !guard.fifo.is_empty() {
            if scanned >= max_scan {
                return Err(KvTierError::OutOfMemory(
                    "all L1 slots are pinned or leased".to_string(),
                ));
            }
            scanned += 1;
            let Some((cand_key, cand_entry, cand_bytes)) = guard.fifo.pop_front() else {
                break;
            };
            if !guard.present.contains_key(&cand_key) {
                continue;
            }
            if !cand_entry.is_evictable() {
                // リース中・ピン留め中のため再投入して次候補へ
                guard.fifo.push_back((cand_key, cand_entry, cand_bytes));
                continue;
            }
            guard.present.remove(&cand_key);
            guard.used_bytes = guard.used_bytes.saturating_sub(cand_bytes);
            evicted.push((cand_key, cand_entry));
        }

        if guard.used_bytes + bytes > self.capacity_bytes {
            return Err(KvTierError::OutOfMemory(
                "insufficient evictable L1 capacity".to_string(),
            ));
        }

        let slot_id = guard.next_slot_id;
        guard.next_slot_id += 1;
        guard.used_bytes += bytes;
        guard.present.insert(key, (slot_id, bytes));
        guard.fifo.push_back((key, entry, bytes));

        Ok((slot_id, evicted))
    }

    pub fn remove(&self, key: &BlockKey) -> bool {
        let mut guard = self.inner.lock();
        if let Some((_, bytes)) = guard.present.remove(key) {
            guard.used_bytes = guard.used_bytes.saturating_sub(bytes);
            true
        } else {
            false
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Segment {
    Probation,
    Protected,
    Clock,
}

struct L2Node {
    entry: Arc<BlockEntry>,
    slot_id: u64,
    buffer: Arc<AlignedBuffer>,
    bytes: usize,
    segment: Segment,
    referenced: bool,
    queue_seq: u64,
}

/// L2 Host RAM 階層（4096B アラインプール + SLRU / CLOCK 追い出し）。
pub struct L2RamPool {
    capacity_bytes: usize,
    protected_limit_bytes: usize,
    policy: L2EvictionPolicy,
    inner: Mutex<L2PoolInner>,
}

struct L2PoolInner {
    used_bytes: usize,
    protected_bytes: usize,
    next_slot_id: u64,
    next_seq: u64,
    map: HashMap<BlockKey, L2Node>,
    probation_queue: VecDeque<(BlockKey, u64)>,
    protected_queue: VecDeque<(BlockKey, u64)>,
    clock_ring: VecDeque<BlockKey>,
}

/// L2 追い出し候補（Lazy Spill 判定前）。
pub struct L2Victim {
    pub key: BlockKey,
    pub entry: Arc<BlockEntry>,
    pub slot_id: u64,
    pub buffer: Arc<AlignedBuffer>,
    pub bytes: usize,
}

impl L2RamPool {
    pub fn new(capacity_bytes: usize, policy: L2EvictionPolicy) -> Self {
        let protected_limit_bytes = (capacity_bytes * 3) / 4;
        Self {
            capacity_bytes,
            protected_limit_bytes,
            policy,
            inner: Mutex::new(L2PoolInner {
                used_bytes: 0,
                protected_bytes: 0,
                next_slot_id: 1,
                next_seq: 1,
                map: HashMap::new(),
                probation_queue: VecDeque::new(),
                protected_queue: VecDeque::new(),
                clock_ring: VecDeque::new(),
            }),
        }
    }

    pub fn capacity_bytes(&self) -> usize {
        self.capacity_bytes
    }

    pub fn used_bytes(&self) -> usize {
        self.inner.lock().used_bytes
    }

    pub fn entry_count(&self) -> usize {
        self.inner.lock().map.len()
    }

    /// 既存ブロックを読み取り、SLRU 昇格または CLOCK 参照ビットを更新する。
    pub fn get_and_touch(&self, key: &BlockKey) -> Option<(u64, Arc<AlignedBuffer>)> {
        let mut guard = self.inner.lock();
        let policy = self.policy;
        let protected_limit = self.protected_limit_bytes;

        let new_seq = guard.next_seq;
        guard.next_seq += 1;

        let (slot_id, buf, was_probation, bytes) = {
            let node = guard.map.get_mut(key)?;
            node.referenced = true;
            if policy == L2EvictionPolicy::Slru {
                node.queue_seq = new_seq;
            }
            (
                node.slot_id,
                Arc::clone(&node.buffer),
                node.segment == Segment::Probation,
                node.bytes,
            )
        };

        match policy {
            L2EvictionPolicy::Slru => {
                if was_probation {
                    if let Some(node) = guard.map.get_mut(key) {
                        node.segment = Segment::Protected;
                    }
                    guard.protected_bytes += bytes;
                    guard.protected_queue.push_back((*key, new_seq));
                    // Protected 上限超過分は Probation へ降格する
                    while guard.protected_bytes > protected_limit {
                        let Some((demote_key, dseq)) = guard.protected_queue.pop_front() else {
                            break;
                        };
                        let demote_seq = guard.next_seq;
                        let mut demoted = false;
                        let mut dbytes = 0usize;
                        if let Some(dnode) = guard.map.get_mut(&demote_key) {
                            if dnode.segment == Segment::Protected && dnode.queue_seq == dseq {
                                dnode.segment = Segment::Probation;
                                dnode.queue_seq = demote_seq;
                                dbytes = dnode.bytes;
                                demoted = true;
                            }
                        }
                        if demoted {
                            guard.next_seq += 1;
                            guard.protected_bytes = guard.protected_bytes.saturating_sub(dbytes);
                            guard.probation_queue.push_back((demote_key, demote_seq));
                        }
                    }
                } else {
                    guard.protected_queue.push_back((*key, new_seq));
                }
            }
            L2EvictionPolicy::Clock => {
                // CLOCK ビットのみ更新済み
            }
        }

        Some((slot_id, buf))
    }

    /// 容量確保のために追い出し可能な候補を取り出す（まだ map からは削除せず、呼び出し元が Spill 後に `commit_evict` する）。
    /// これにより、Lazy Spill 中の並列リーダに対しても L2 ヒットを維持しつつ二重追い出しを防ぐ。
    pub fn collect_eviction_candidates(
        &self,
        needed_bytes: usize,
        exclude_keys: &[BlockKey],
    ) -> Result<Vec<L2Victim>> {
        let mut guard = self.inner.lock();
        if needed_bytes > self.capacity_bytes {
            return Err(KvTierError::OutOfMemory(format!(
                "requested {needed_bytes} bytes exceeds L2 capacity {}",
                self.capacity_bytes
            )));
        }

        let mut victims = Vec::new();
        let mut freed = 0usize;
        let target_free = (guard.used_bytes + needed_bytes).saturating_sub(self.capacity_bytes);
        if target_free == 0 {
            return Ok(victims);
        }

        let mut selected_set: Vec<BlockKey> = exclude_keys.to_vec();

        match self.policy {
            L2EvictionPolicy::Slru => {
                // まず Probation から、足りなければ Protected からスキャンする
                let prob_limit = guard.probation_queue.len().saturating_mul(2).max(16);
                let mut scanned = 0usize;
                while freed < target_free && scanned < prob_limit {
                    let Some((k, seq)) = guard.probation_queue.pop_front() else {
                        break;
                    };
                    let Some(node) = guard.map.get(&k) else {
                        continue;
                    };
                    if node.segment != Segment::Probation || node.queue_seq != seq {
                        continue;
                    }
                    scanned += 1;
                    if selected_set.contains(&k) || !node.entry.is_evictable() {
                        guard.probation_queue.push_back((k, seq));
                        continue;
                    }
                    selected_set.push(k);
                    freed += node.bytes;
                    victims.push(L2Victim {
                        key: k,
                        entry: Arc::clone(&node.entry),
                        slot_id: node.slot_id,
                        buffer: Arc::clone(&node.buffer),
                        bytes: node.bytes,
                    });
                }

                let prot_limit = guard.protected_queue.len().saturating_mul(2).max(16);
                let mut prot_scanned = 0usize;
                while freed < target_free && prot_scanned < prot_limit {
                    let Some((k, seq)) = guard.protected_queue.pop_front() else {
                        break;
                    };
                    let Some(node) = guard.map.get(&k) else {
                        continue;
                    };
                    if node.segment != Segment::Protected || node.queue_seq != seq {
                        continue;
                    }
                    prot_scanned += 1;
                    if selected_set.contains(&k) || !node.entry.is_evictable() {
                        guard.protected_queue.push_back((k, seq));
                        continue;
                    }
                    selected_set.push(k);
                    freed += node.bytes;
                    victims.push(L2Victim {
                        key: k,
                        entry: Arc::clone(&node.entry),
                        slot_id: node.slot_id,
                        buffer: Arc::clone(&node.buffer),
                        bytes: node.bytes,
                    });
                }
            }
            L2EvictionPolicy::Clock => {
                let limit = guard.clock_ring.len().saturating_mul(3).max(32);
                let mut scanned = 0usize;
                while freed < target_free && scanned < limit {
                    let Some(k) = guard.clock_ring.pop_front() else {
                        break;
                    };
                    let Some(node) = guard.map.get_mut(&k) else {
                        continue;
                    };
                    scanned += 1;
                    if selected_set.contains(&k) || !node.entry.is_evictable() {
                        guard.clock_ring.push_back(k);
                        continue;
                    }
                    if node.referenced {
                        node.referenced = false;
                        guard.clock_ring.push_back(k);
                        continue;
                    }
                    selected_set.push(k);
                    freed += node.bytes;
                    victims.push(L2Victim {
                        key: k,
                        entry: Arc::clone(&node.entry),
                        slot_id: node.slot_id,
                        buffer: Arc::clone(&node.buffer),
                        bytes: node.bytes,
                    });
                }
            }
        }

        if freed < target_free {
            // 未コミット候補をキューへ戻す
            for v in &victims {
                match self.policy {
                    L2EvictionPolicy::Slru => {
                        let info = guard.map.get(&v.key).map(|n| (n.segment, n.queue_seq));
                        if let Some((seg, seq)) = info {
                            match seg {
                                Segment::Probation => {
                                    guard.probation_queue.push_back((v.key, seq))
                                }
                                Segment::Protected => {
                                    guard.protected_queue.push_back((v.key, seq))
                                }
                                Segment::Clock => {}
                            }
                        }
                    }
                    L2EvictionPolicy::Clock => guard.clock_ring.push_back(v.key),
                }
            }
            return Err(KvTierError::OutOfMemory(format!(
                "L2 pinned/leased blocks prevent freeing {target_free} bytes (only {freed} evictable)"
            )));
        }

        Ok(victims)
    }

    /// 確定した複数の追い出し候補を削除し、同時に新ブロックを原子的に挿入する（空き枠横取り防止）。
    pub fn commit_evicts_and_insert(
        &self,
        victims: &[(BlockKey, u64)],
        new_key: BlockKey,
        new_entry: Arc<BlockEntry>,
        new_buffer: Arc<AlignedBuffer>,
    ) -> Result<(Vec<(BlockKey, Arc<BlockEntry>)>, u64)> {
        let new_bytes = new_buffer.aligned_cap();
        let mut guard = self.inner.lock();
        let mut removed = Vec::with_capacity(victims.len());

        for &(vkey, expected_slot_id) in victims {
            let should_remove = guard
                .map
                .get(&vkey)
                .is_some_and(|n| n.slot_id == expected_slot_id);
            if should_remove {
                if let Some(node) = guard.map.remove(&vkey) {
                    guard.used_bytes = guard.used_bytes.saturating_sub(node.bytes);
                    if node.segment == Segment::Protected {
                        guard.protected_bytes = guard.protected_bytes.saturating_sub(node.bytes);
                    }
                    removed.push((vkey, node.entry));
                }
            }
        }

        if let Some(existing) = guard.map.get(&new_key) {
            return Ok((removed, existing.slot_id));
        }

        if guard.used_bytes + new_bytes > self.capacity_bytes {
            return Err(KvTierError::OutOfMemory(format!(
                "L2 insert after evict needs {new_bytes} bytes (used={}, cap={})",
                guard.used_bytes, self.capacity_bytes
            )));
        }

        let slot_id = guard.next_slot_id;
        guard.next_slot_id += 1;
        let seq = guard.next_seq;
        guard.next_seq += 1;
        guard.used_bytes += new_bytes;

        let segment = match self.policy {
            L2EvictionPolicy::Slru => {
                guard.probation_queue.push_back((new_key, seq));
                Segment::Probation
            }
            L2EvictionPolicy::Clock => {
                guard.clock_ring.push_back(new_key);
                Segment::Clock
            }
        };

        guard.map.insert(
            new_key,
            L2Node {
                entry: new_entry,
                slot_id,
                buffer: new_buffer,
                bytes: new_bytes,
                segment,
                referenced: false,
                queue_seq: seq,
            },
        );

        Ok((removed, slot_id))
    }

    /// 現在 L2 にある追い出し可能ブロックの全スナップショットを返す（ドレイン用）。
    pub fn snapshot_evictable(&self) -> Vec<L2Victim> {
        let guard = self.inner.lock();
        guard
            .map
            .iter()
            .filter(|(_, n)| n.entry.is_evictable())
            .map(|(&key, n)| L2Victim {
                key,
                entry: Arc::clone(&n.entry),
                slot_id: n.slot_id,
                buffer: Arc::clone(&n.buffer),
                bytes: n.bytes,
            })
            .collect()
    }

    /// 確定した追い出し候補を L2 から実際に削除する。
    pub fn commit_evict(&self, key: &BlockKey, expected_slot_id: u64) -> Option<Arc<BlockEntry>> {
        let mut guard = self.inner.lock();
        let should_remove = guard
            .map
            .get(key)
            .is_some_and(|n| n.slot_id == expected_slot_id);
        if !should_remove {
            return None;
        }
        let node = guard.map.remove(key)?;
        guard.used_bytes = guard.used_bytes.saturating_sub(node.bytes);
        if node.segment == Segment::Protected {
            guard.protected_bytes = guard.protected_bytes.saturating_sub(node.bytes);
        }
        Some(node.entry)
    }

    /// 追い出しをキャンセルし、候補キーをキューへ戻す。
    pub fn requeue_candidate(&self, key: BlockKey) {
        let mut guard = self.inner.lock();
        let info = guard.map.get(&key).map(|n| (n.segment, n.queue_seq));
        if let Some((s, seq)) = info {
            match s {
                Segment::Probation => guard.probation_queue.push_back((key, seq)),
                Segment::Protected => guard.protected_queue.push_back((key, seq)),
                Segment::Clock => guard.clock_ring.push_back(key),
            }
        }
    }

    /// 十分な空き容量がある前提で L2 へブロックを挿入する。
    pub fn insert_if_fits(
        &self,
        key: BlockKey,
        entry: Arc<BlockEntry>,
        buffer: Arc<AlignedBuffer>,
    ) -> Result<u64> {
        let bytes = buffer.aligned_cap();
        let mut guard = self.inner.lock();
        if let Some(existing) = guard.map.get(&key) {
            return Ok(existing.slot_id);
        }
        if guard.used_bytes + bytes > self.capacity_bytes {
            return Err(KvTierError::OutOfMemory(format!(
                "L2 insert needs {bytes} bytes (used={}, cap={})",
                guard.used_bytes, self.capacity_bytes
            )));
        }
        let slot_id = guard.next_slot_id;
        guard.next_slot_id += 1;
        let seq = guard.next_seq;
        guard.next_seq += 1;
        guard.used_bytes += bytes;

        let segment = match self.policy {
            L2EvictionPolicy::Slru => {
                guard.probation_queue.push_back((key, seq));
                Segment::Probation
            }
            L2EvictionPolicy::Clock => {
                guard.clock_ring.push_back(key);
                Segment::Clock
            }
        };

        guard.map.insert(
            key,
            L2Node {
                entry,
                slot_id,
                buffer,
                bytes,
                segment,
                referenced: false,
                queue_seq: seq,
            },
        );

        Ok(slot_id)
    }
}
