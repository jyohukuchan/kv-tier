use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;

use hashbrown::HashMap;
use parking_lot::{Mutex, RwLock};
use sha2::{Digest, Sha256};

use crate::types::{BlockKey, BlockKind, TenantScope, TierLevel};

/// 複数 Pin 枠の数（例: 0=SystemPrompt, 1=ActiveDecode, 2=Prefetch, 3..7=ユーザー定義）。
pub const NUM_PIN_SLOTS: usize = 8;

const INDEX_SHARDS: usize = 64;

/// スコープ固有のルートハッシュを生成する。
pub fn scope_root_hash(scope: TenantScope) -> BlockKey {
    let mut hasher = Sha256::new();
    hasher.update(b"kv-tier:root:v1");
    hasher.update(scope.tenant_id.to_le_bytes());
    hasher.update(scope.shared_namespace.to_le_bytes());
    let digest: [u8; 32] = hasher.finalize().into();
    BlockKey(digest)
}

/// `tenant_scope + parent_hash + token_chunk` の連鎖ハッシュを計算する。
pub fn chain_chunk_hash(
    scope: TenantScope,
    parent_hash: &BlockKey,
    token_chunk: &[u32],
) -> BlockKey {
    let mut hasher = Sha256::new();
    hasher.update(b"kv-tier:page:v1");
    hasher.update(scope.tenant_id.to_le_bytes());
    hasher.update(scope.shared_namespace.to_le_bytes());
    hasher.update(parent_hash.0);
    hasher.update((token_chunk.len() as u64).to_le_bytes());
    for &tok in token_chunk {
        hasher.update(tok.to_le_bytes());
    }
    let digest: [u8; 32] = hasher.finalize().into();
    BlockKey(digest)
}

/// トークン列をチャンク単位で連鎖ハッシュ列へ変換する。
pub fn compute_chunk_keys(
    scope: TenantScope,
    tokens: &[u32],
    chunk_tokens: usize,
) -> Vec<BlockKey> {
    if chunk_tokens == 0 || tokens.is_empty() {
        return Vec::new();
    }
    let mut keys = Vec::with_capacity(tokens.len().div_ceil(chunk_tokens));
    let mut parent = scope_root_hash(scope);
    for chunk in tokens.chunks(chunk_tokens) {
        let key = chain_chunk_hash(scope, &parent, chunk);
        keys.push(key);
        parent = key;
    }
    keys
}

/// プレフィックス終端に対する Hybrid 状態チェックポイント（`StateBlob`）用ハッシュを計算する。
pub fn chain_state_hash(
    scope: TenantScope,
    prefix_hash: &BlockKey,
    state_tag: u64,
) -> BlockKey {
    let mut hasher = Sha256::new();
    hasher.update(b"kv-tier:state:v1");
    hasher.update(scope.tenant_id.to_le_bytes());
    hasher.update(scope.shared_namespace.to_le_bytes());
    hasher.update(prefix_hash.0);
    hasher.update(state_tag.to_le_bytes());
    let digest: [u8; 32] = hasher.finalize().into();
    BlockKey(digest)
}

/// L3 SSD スラブ上の配置情報。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SsdExtent {
    pub slab_id: u16,
    pub offset: u64,
    pub payload_len: u32,
    pub aligned_len: u32,
}

/// ブロックの階層別常駐状態。
#[derive(Clone, Copy, Debug, Default)]
pub struct TierResidency {
    pub l1_slot: Option<u64>,
    pub l2_slot: Option<u64>,
    pub l3_extent: Option<SsdExtent>,
}

impl TierResidency {
    /// 最も高速な常駐階層を返す。
    #[inline]
    pub fn highest_tier(&self) -> TierLevel {
        if self.l1_slot.is_some() {
            TierLevel::L1Vram
        } else if self.l2_slot.is_some() {
            TierLevel::L2Ram
        } else if self.l3_extent.is_some() {
            TierLevel::L3Ssd
        } else {
            TierLevel::None
        }
    }

    #[inline]
    pub fn is_anywhere(&self) -> bool {
        self.l1_slot.is_some() || self.l2_slot.is_some() || self.l3_extent.is_some()
    }
}

/// 索引上の各ブロックメタデータとピン/リース状態。
pub struct BlockEntry {
    pub key: BlockKey,
    pub scope: TenantScope,
    pub kind: BlockKind,
    pub payload_len: usize,
    pub token_count: u32,
    pub crc32: u32,
    access_count: AtomicU64,
    lease_count: AtomicU32,
    inflight_io: AtomicU32,
    pin_slots: [AtomicU32; NUM_PIN_SLOTS],
    pub residency: Mutex<TierResidency>,
    global_active_leases: Arc<AtomicU64>,
}

impl BlockEntry {
    pub fn new(
        key: BlockKey,
        scope: TenantScope,
        kind: BlockKind,
        payload_len: usize,
        token_count: u32,
        crc32: u32,
        global_active_leases: Arc<AtomicU64>,
    ) -> Self {
        Self {
            key,
            scope,
            kind,
            payload_len,
            token_count,
            crc32,
            access_count: AtomicU64::new(1),
            lease_count: AtomicU32::new(0),
            inflight_io: AtomicU32::new(0),
            pin_slots: std::array::from_fn(|_| AtomicU32::new(0)),
            residency: Mutex::new(TierResidency::default()),
            global_active_leases,
        }
    }

    #[inline]
    pub fn record_hit(&self) -> u64 {
        self.access_count.fetch_add(1, Ordering::Relaxed) + 1
    }

    #[inline]
    pub fn access_count(&self) -> u64 {
        self.access_count.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn lease_count(&self) -> u32 {
        self.lease_count.load(Ordering::Acquire)
    }

    #[inline]
    pub fn inflight_io(&self) -> u32 {
        self.inflight_io.load(Ordering::Acquire)
    }

    pub fn pin(&self, slot: u8) -> bool {
        let idx = slot as usize;
        if idx >= NUM_PIN_SLOTS {
            return false;
        }
        self.pin_slots[idx].fetch_add(1, Ordering::AcqRel);
        true
    }

    pub fn unpin(&self, slot: u8) -> bool {
        let idx = slot as usize;
        if idx >= NUM_PIN_SLOTS {
            return false;
        }
        let mut cur = self.pin_slots[idx].load(Ordering::Acquire);
        while cur > 0 {
            match self.pin_slots[idx].compare_exchange_weak(
                cur,
                cur - 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return true,
                Err(next) => cur = next,
            }
        }
        false
    }

    #[inline]
    pub fn total_pins(&self) -> u32 {
        self.pin_slots
            .iter()
            .map(|s| s.load(Ordering::Acquire))
            .sum()
    }

    /// リース中、ピン留め中、または転送中 I/O がある場合は Evict 不可。
    #[inline]
    pub fn is_evictable(&self) -> bool {
        self.lease_count.load(Ordering::Acquire) == 0
            && self.inflight_io.load(Ordering::Acquire) == 0
            && self.total_pins() == 0
    }

    pub fn acquire_lease(self: &Arc<Self>) -> LeaseGuard {
        self.lease_count.fetch_add(1, Ordering::AcqRel);
        self.global_active_leases.fetch_add(1, Ordering::Relaxed);
        LeaseGuard {
            entry: Arc::clone(self),
        }
    }

    pub fn acquire_inflight_io(self: &Arc<Self>) -> InflightIoGuard {
        self.inflight_io.fetch_add(1, Ordering::AcqRel);
        InflightIoGuard {
            entry: Arc::clone(self),
        }
    }
}

/// 呼び出し元（推論ランタイムや C ABI 利用側）がブロック参照中に保持する RAII リースガード。
/// 生存している間は `BlockEntry::is_evictable()` が必ず `false` となり、
/// 型レベルで L1/L2/L3 からの追い出しと解放後使用（UAF）を防止する。
pub struct LeaseGuard {
    entry: Arc<BlockEntry>,
}

impl LeaseGuard {
    #[inline]
    pub fn key(&self) -> BlockKey {
        self.entry.key
    }

    #[inline]
    pub fn scope(&self) -> TenantScope {
        self.entry.scope
    }

    #[inline]
    pub fn entry(&self) -> &Arc<BlockEntry> {
        &self.entry
    }
}

impl Drop for LeaseGuard {
    fn drop(&mut self) {
        self.entry.lease_count.fetch_sub(1, Ordering::Release);
        self.entry
            .global_active_leases
            .fetch_sub(1, Ordering::Relaxed);
    }
}

/// 非同期 I/O（`io_uring` DMA 転送等）の完了までブロックの追い出しを禁止するガード。
pub struct InflightIoGuard {
    entry: Arc<BlockEntry>,
}

impl Drop for InflightIoGuard {
    fn drop(&mut self) {
        self.entry.inflight_io.fetch_sub(1, Ordering::Release);
    }
}

/// 最長プレフィックス一致検索の結果。
#[derive(Clone, Debug)]
pub struct PrefixMatchResult {
    pub matched_chunks: usize,
    pub l1_chunks: usize,
    pub l2_chunks: usize,
    pub l3_chunks: usize,
    pub per_chunk_tier: Vec<TierLevel>,
    pub matched_keys: Vec<BlockKey>,
    pub state_key: Option<BlockKey>,
    pub state_tier: TierLevel,
}

/// シャード分割された O(1) プレフィックス索引。
pub struct PrefixIndex {
    shards: Vec<RwLock<HashMap<BlockKey, Arc<BlockEntry>>>>,
    global_active_leases: Arc<AtomicU64>,
}

impl PrefixIndex {
    pub fn new() -> Self {
        let mut shards = Vec::with_capacity(INDEX_SHARDS);
        for _ in 0..INDEX_SHARDS {
            shards.push(RwLock::new(HashMap::new()));
        }
        Self {
            shards,
            global_active_leases: Arc::new(AtomicU64::new(0)),
        }
    }

    #[inline]
    fn shard_idx(key: &BlockKey) -> usize {
        (key.0[0] as usize) & (INDEX_SHARDS - 1)
    }

    #[inline]
    pub fn active_lease_count(&self) -> u64 {
        self.global_active_leases.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn global_lease_counter(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.global_active_leases)
    }

    pub fn get(&self, key: &BlockKey) -> Option<Arc<BlockEntry>> {
        let shard = self.shards[Self::shard_idx(key)].read();
        shard.get(key).cloned()
    }

    pub fn get_scoped(&self, scope: TenantScope, key: &BlockKey) -> Option<Arc<BlockEntry>> {
        let entry = self.get(key)?;
        if entry.scope == scope {
            Some(entry)
        } else {
            None
        }
    }

    pub fn get_or_insert_with<F>(&self, key: BlockKey, make_entry: F) -> (Arc<BlockEntry>, bool)
    where
        F: FnOnce() -> BlockEntry,
    {
        let idx = Self::shard_idx(&key);
        {
            let shard = self.shards[idx].read();
            if let Some(existing) = shard.get(&key) {
                return (Arc::clone(existing), false);
            }
        }
        let mut shard = self.shards[idx].write();
        if let Some(existing) = shard.get(&key) {
            return (Arc::clone(existing), false);
        }
        let entry = Arc::new(make_entry());
        shard.insert(key, Arc::clone(&entry));
        (entry, true)
    }

    /// どの階層にも常駐していない場合に索引から削除する（空きメタデータ回収）。
    pub fn remove_if_empty(&self, key: &BlockKey) -> bool {
        let idx = Self::shard_idx(key);
        let mut shard = self.shards[idx].write();
        if let Some(entry) = shard.get(key) {
            if !entry.is_evictable() {
                return false;
            }
            let res = entry.residency.lock();
            if !res.is_anywhere() {
                drop(res);
                shard.remove(key);
                return true;
            }
        }
        false
    }

    /// 連鎖ハッシュ列に対して L1 / L2 / L3 横断の最長プレフィックス一致を実行する（O(1)/チャンク）。
    pub fn lookup_prefix(
        &self,
        scope: TenantScope,
        chunk_keys: &[BlockKey],
        state_tag: Option<u64>,
    ) -> PrefixMatchResult {
        let mut per_chunk_tier = Vec::with_capacity(chunk_keys.len());
        let mut matched_keys = Vec::with_capacity(chunk_keys.len());
        let mut l1_chunks = 0usize;
        let mut l2_chunks = 0usize;
        let mut l3_chunks = 0usize;

        for &key in chunk_keys {
            let Some(entry) = self.get_scoped(scope, &key) else {
                break;
            };
            let tier = entry.residency.lock().highest_tier();
            if tier == TierLevel::None {
                break;
            }
            match tier {
                TierLevel::L1Vram => l1_chunks += 1,
                TierLevel::L2Ram => l2_chunks += 1,
                TierLevel::L3Ssd => l3_chunks += 1,
                TierLevel::None => break,
            }
            per_chunk_tier.push(tier);
            matched_keys.push(key);
        }

        let mut state_key = None;
        let mut state_tier = TierLevel::None;
        if let (Some(tag), Some(last_key)) = (state_tag, matched_keys.last()) {
            let candidate = chain_state_hash(scope, last_key, tag);
            if let Some(entry) = self.get_scoped(scope, &candidate) {
                let t = entry.residency.lock().highest_tier();
                if t != TierLevel::None {
                    state_key = Some(candidate);
                    state_tier = t;
                }
            }
        }

        PrefixMatchResult {
            matched_chunks: matched_keys.len(),
            l1_chunks,
            l2_chunks,
            l3_chunks,
            per_chunk_tier,
            matched_keys,
            state_key,
            state_tier,
        }
    }
}

impl Default for PrefixIndex {
    fn default() -> Self {
        Self::new()
    }
}
