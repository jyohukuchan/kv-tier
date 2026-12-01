use std::fmt;
use std::path::PathBuf;

/// テナントおよび共有名前空間による厳格な分離スコープ。
/// `tenant_id` と `shared_namespace` の組がすべてのブロックハッシュに組み込まれるため、
/// 同一トークン列でもスコープが異なればキー衝突・データ漏洩が発生しない。
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
pub struct TenantScope {
    pub tenant_id: u64,
    pub shared_namespace: u64,
}

impl TenantScope {
    #[inline]
    pub const fn new(tenant_id: u64, shared_namespace: u64) -> Self {
        Self {
            tenant_id,
            shared_namespace,
        }
    }
}

/// 32 バイトの連鎖 SHA-256 ブロックキー。
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
pub struct BlockKey(pub [u8; 32]);

impl BlockKey {
    pub const ZERO: Self = Self([0u8; 32]);

    #[inline]
    pub const fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    #[inline]
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

impl fmt::Debug for BlockKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BlockKey({:02x}{:02x}{:02x}{:02x}..)", self.0[0], self.0[1], self.0[2], self.0[3])
    }
}

/// 管理対象ブロックの種別（モデル・GPU 非依存の抽象型）。
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BlockKind {
    /// 固定長相当の KV ページチャンク（例: 64-tok Oct4 = 256 KiB、BF16 = 1 MiB）。
    PageBlob = 0,
    /// Hybrid モデルのチェックポイント塊（例: Hybrid GDN INT8 状態 ~16 MiB、SWA+Conv）。
    StateBlob = 1,
}

/// ブロックが存在する階層。
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TierLevel {
    None = 0,
    L1Vram = 1,
    L2Ram = 2,
    L3Ssd = 3,
}

/// L3 SSD バックエンド実装の選択。
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IoBackendKind {
    /// Linux `io_uring` + `O_DIRECT` による高 QD 非同期並列 I/O。
    IoUring = 0,
    /// 比較用・フォールバック用の同期 `pread`/`pwrite` + `O_DIRECT`。
    SyncPosix = 1,
}

/// L2 Host RAM の追い出しポリシー。
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum L2EvictionPolicy {
    /// Segmented LRU（Probation + Protected による 1-hit 分離）。
    Slru = 0,
    /// Second-chance CLOCK アルゴリズム。
    Clock = 1,
}

/// リクエストスケジューラのポリシー。
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SchedulerPolicy {
    /// 単純 FIFO 順。
    Fifo = 0,
    /// Bounded Longest-Prefix-Match（最大待機ターン数による飢餓防止付き）。
    BoundedLpm = 1,
}

/// エンジン全体の設定。
#[derive(Clone, Debug)]
pub struct EngineConfig {
    /// 標準ページサイズ（バイト）。例: 256 KiB (Oct4 64-tok) または 1 MiB (BF16 64-tok)。
    pub page_size_bytes: usize,
    /// L1 抽象スロットの論理上限（バイト）。
    pub l1_capacity_bytes: usize,
    /// L2 Host RAM キャッシュプールの容量上限（バイト）。
    pub l2_capacity_bytes: usize,
    /// L2 Pinned Staging 想定バッファプールの容量上限（バイト）。
    pub staging_pool_bytes: usize,
    /// L2 追い出しアルゴリズム。
    pub l2_eviction_policy: L2EvictionPolicy,
    /// L3 NVMe スラブファイルを配置するディレクトリ。
    pub l3_dir: PathBuf,
    /// L3 NVMe キャッシュ総容量上限（バイト）。
    pub l3_capacity_bytes: u64,
    /// 1 本あたりの事前確保スラブファイルサイズ（バイト）。
    pub l3_slab_size_bytes: u64,
    /// L3 `io_uring` キュー深度（QD）。
    pub l3_queue_depth: u32,
    /// 並列 `io_uring` リング数。
    pub l3_ring_count: usize,
    /// `O_DIRECT` を有効にするか（通常 true）。
    pub l3_o_direct: bool,
    /// L3 I/O バックエンド（`IoUring` / `SyncPosix`）。
    pub l3_io_backend: IoBackendKind,
    /// 2-Hit Admission Filter + Lazy Spill を有効にするか。
    pub two_hit_admission: bool,
    /// ブロック整合性チェック（CRC32）を有効にするか。
    pub enable_crc32: bool,
    /// 既定の Prefetch デッドライン（マイクロ秒、0 なら無制限）。
    pub default_prefetch_deadline_us: u64,
    /// コスト判定用の想定 SSD 読み出し帯域（GB/s）。
    pub assumed_ssd_bandwidth_gbps: f64,
    /// コスト判定用の 1 トークンあたり GPU Prefill 再計算時間（マイクロ秒）。
    /// 例: 35B MoE 32K (9,930 ms / 32,768 tok) ≒ 303.0 us/tok。
    pub recompute_us_per_token: f64,
    /// 最小コスト閾値チェックを有効にするか（SSD 読込推定 >= 再計算推定なら打ち切り）。
    pub enable_prefetch_cost_cutoff: bool,
    /// スケジューラポリシー。
    pub scheduler_policy: SchedulerPolicy,
    /// Bounded LPM の最大待機ターン数（飢餓防止閾値）。
    pub max_wait_turns: u32,
    /// Engine Drop 時に L3 スラブファイルを自動削除するか。
    pub cleanup_l3_on_drop: bool,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            page_size_bytes: 256 * 1024,
            l1_capacity_bytes: 256 * 1024 * 1024,
            l2_capacity_bytes: 1024 * 1024 * 1024,
            staging_pool_bytes: 128 * 1024 * 1024,
            l2_eviction_policy: L2EvictionPolicy::Slru,
            l3_dir: std::env::var_os("KV_TIER_L3_DIR")
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
                .unwrap_or_else(|| std::env::temp_dir().join("kv-tier")),
            l3_capacity_bytes: 4 * 1024 * 1024 * 1024,
            l3_slab_size_bytes: 1024 * 1024 * 1024,
            l3_queue_depth: 32,
            l3_ring_count: 4,
            l3_o_direct: true,
            l3_io_backend: IoBackendKind::IoUring,
            two_hit_admission: true,
            enable_crc32: true,
            default_prefetch_deadline_us: 0,
            assumed_ssd_bandwidth_gbps: 6.0,
            recompute_us_per_token: 303.0,
            enable_prefetch_cost_cutoff: true,
            scheduler_policy: SchedulerPolicy::BoundedLpm,
            max_wait_turns: 8,
            cleanup_l3_on_drop: false,
        }
    }
}

/// エンジン統計情報。
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct EngineStats {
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

/// エンジン固有エラー。
#[derive(Debug)]
pub enum KvTierError {
    InvalidArgument(String),
    NotFound,
    OutOfMemory(String),
    Io(std::io::Error),
    CrcMismatch { expected: u32, actual: u32 },
    DeadlineExceeded,
    PrefetchCostAborted,
}

impl fmt::Display for KvTierError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidArgument(msg) => write!(f, "invalid argument: {msg}"),
            Self::NotFound => write!(f, "block not found"),
            Self::OutOfMemory(msg) => write!(f, "out of memory/capacity: {msg}"),
            Self::Io(err) => write!(f, "I/O error: {err}"),
            Self::CrcMismatch { expected, actual } => {
                write!(f, "CRC32 mismatch: expected {expected:#010x}, got {actual:#010x}")
            }
            Self::DeadlineExceeded => write!(f, "prefetch deadline exceeded"),
            Self::PrefetchCostAborted => write!(f, "prefetch aborted by cost cutoff"),
        }
    }
}

impl std::error::Error for KvTierError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<std::io::Error> for KvTierError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

pub type Result<T> = std::result::Result<T, KvTierError>;
