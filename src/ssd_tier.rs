use std::collections::{BTreeMap, VecDeque};
use std::fs::{self, File, OpenOptions};
use std::io;
use std::os::fd::{AsRawFd, RawFd};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

use io_uring::{opcode, types::Fd, IoUring};
use parking_lot::Mutex;

use crate::index::{BlockEntry, SsdExtent};
use crate::ram_tier::{align_up_4096, AlignedBuffer, PAGE_ALIGN};
use crate::types::{BlockKey, IoBackendKind, KvTierError, Result};

/// L3 SSD 1 回のバッチ I/O 記述子。
#[derive(Clone, Copy)]
pub struct DirectIoRequest {
    pub extent: SsdExtent,
    pub buf_ptr: *mut u8,
    pub len: u32,
    pub is_write: bool,
}

unsafe impl Send for DirectIoRequest {}

struct SlabFile {
    id: u16,
    path: PathBuf,
    file: File,
    fd: RawFd,
    capacity: u64,
    bump_offset: u64,
    /// 空き領域（offset -> len）を管理し、解放時に隣接領域を結合する。
    free_by_offset: BTreeMap<u64, u64>,
}

impl SlabFile {
    fn allocate_space(&mut self, aligned_len: u64) -> Option<u64> {
        // 1. 既存フリーエクステントから first-fit で探索
        let found = self
            .free_by_offset
            .iter()
            .find(|(_, &len)| len >= aligned_len)
            .map(|(&off, &len)| (off, len));

        if let Some((off, len)) = found {
            self.free_by_offset.remove(&off);
            let rem = len - aligned_len;
            if rem > 0 {
                self.free_by_offset.insert(off + aligned_len, rem);
            }
            return Some(off);
        }

        // 2. バンプポインタから切り出し
        if self.bump_offset + aligned_len <= self.capacity {
            let off = self.bump_offset;
            self.bump_offset += aligned_len;
            return Some(off);
        }

        None
    }

    fn free_space(&mut self, offset: u64, aligned_len: u64) {
        let mut new_off = offset;
        let mut new_len = aligned_len;

        // 左隣と結合可能か確認
        let left = self
            .free_by_offset
            .range(..new_off)
            .next_back()
            .map(|(&o, &l)| (o, l));
        if let Some((lo, ll)) = left {
            if lo + ll == new_off {
                self.free_by_offset.remove(&lo);
                new_off = lo;
                new_len += ll;
            }
        }

        // 右隣と結合可能か確認
        let right_off = new_off + new_len;
        if let Some(rl) = self.free_by_offset.remove(&right_off) {
            new_len += rl;
        }

        // 末尾が bump_offset に接していればバンプポインタを巻き戻す
        if new_off + new_len == self.bump_offset {
            self.bump_offset = new_off;
        } else {
            self.free_by_offset.insert(new_off, new_len);
        }
    }
}

struct AllocatorInner {
    slabs: Vec<SlabFile>,
    next_slab_cursor: usize,
    used_bytes: u64,
    resident_queue: VecDeque<(BlockKey, Arc<BlockEntry>, SsdExtent)>,
}

/// NVMe SSD 向けの固定長スラブ + `io_uring` + `O_DIRECT` ストア。
pub struct SsdSlabStore {
    dir: PathBuf,
    capacity_bytes: u64,
    queue_depth: u32,
    o_direct: bool,
    backend: IoBackendKind,
    cleanup_on_drop: bool,
    alloc: Mutex<AllocatorInner>,
    rings: Vec<Mutex<IoUring>>,
    ring_rr: AtomicUsize,
    bytes_written: AtomicU64,
    bytes_read: AtomicU64,
    evictions: AtomicU64,
}

impl SsdSlabStore {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        dir: impl AsRef<Path>,
        capacity_bytes: u64,
        slab_size_bytes: u64,
        queue_depth: u32,
        ring_count: usize,
        o_direct: bool,
        backend: IoBackendKind,
        cleanup_on_drop: bool,
    ) -> Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        fs::create_dir_all(&dir)?;

        let slab_unit = (slab_size_bytes.max(PAGE_ALIGN as u64)) & !((PAGE_ALIGN as u64) - 1);
        let total_cap = (capacity_bytes.max(PAGE_ALIGN as u64)) & !((PAGE_ALIGN as u64) - 1);
        let num_slabs = total_cap.div_ceil(slab_unit).max(1) as usize;

        let mut slabs = Vec::with_capacity(num_slabs);
        let mut remaining = total_cap;
        for idx in 0..num_slabs {
            let cap = remaining.min(slab_unit);
            remaining -= cap;

            let path = dir.join(format!("kv_slab_{idx:04}.dat"));
            let flags = if o_direct { libc::O_DIRECT } else { 0 };
            let file = OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(true)
                .custom_flags(flags)
                .open(&path)?;

            let fd = file.as_raw_fd();
            // fallocate で実エクステントを事前確保（スパース・メタデータ更新ストール回避）
            let rc = unsafe { libc::fallocate(fd, 0, 0, cap as libc::off_t) };
            if rc != 0 {
                let err = io::Error::last_os_error();
                if err.raw_os_error() == Some(libc::EOPNOTSUPP) {
                    let prc = unsafe { libc::posix_fallocate(fd, 0, cap as libc::off_t) };
                    if prc != 0 {
                        return Err(KvTierError::Io(io::Error::from_raw_os_error(prc)));
                    }
                } else {
                    return Err(KvTierError::Io(err));
                }
            }

            slabs.push(SlabFile {
                id: idx as u16,
                path,
                file,
                fd,
                capacity: cap,
                bump_offset: 0,
                free_by_offset: BTreeMap::new(),
            });
        }

        let qd = queue_depth.max(1);
        let ring_entries = (qd * 2).max(128).next_power_of_two();
        let rc = ring_count.max(1);
        let mut rings = Vec::with_capacity(rc);
        for _ in 0..rc {
            let ring = IoUring::new(ring_entries)?;
            rings.push(Mutex::new(ring));
        }

        Ok(Self {
            dir,
            capacity_bytes: total_cap,
            queue_depth: qd,
            o_direct,
            backend,
            cleanup_on_drop,
            alloc: Mutex::new(AllocatorInner {
                slabs,
                next_slab_cursor: 0,
                used_bytes: 0,
                resident_queue: VecDeque::new(),
            }),
            rings,
            ring_rr: AtomicUsize::new(0),
            bytes_written: AtomicU64::new(0),
            bytes_read: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
        })
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn o_direct(&self) -> bool {
        self.o_direct
    }

    pub fn capacity_bytes(&self) -> u64 {
        self.capacity_bytes
    }

    pub fn used_bytes(&self) -> u64 {
        self.alloc.lock().used_bytes
    }

    pub fn entry_count(&self) -> usize {
        self.alloc.lock().resident_queue.len()
    }

    pub fn bytes_written(&self) -> u64 {
        self.bytes_written.load(Ordering::Relaxed)
    }

    pub fn bytes_read(&self) -> u64 {
        self.bytes_read.load(Ordering::Relaxed)
    }

    pub fn evictions(&self) -> u64 {
        self.evictions.load(Ordering::Relaxed)
    }

    /// スラブ上の 4096B アライン済みエクステントを確保する（必要なら古い未リース L3 エントリを追い出す）。
    pub fn allocate_extent(&self, payload_len: usize) -> Result<SsdExtent> {
        let aligned_len = align_up_4096(payload_len) as u64;
        if aligned_len > self.capacity_bytes {
            return Err(KvTierError::OutOfMemory(format!(
                "L3 extent {aligned_len} exceeds total capacity {}",
                self.capacity_bytes
            )));
        }

        let mut guard = self.alloc.lock();
        if let Some(ext) = Self::try_alloc_from_slabs(&mut guard, payload_len, aligned_len) {
            return Ok(ext);
        }

        // 容量不足時は古い未ピン留め L3 エントリを追い出して領域を回収する
        let max_scan = guard.resident_queue.len().saturating_mul(2).max(16);
        let mut scanned = 0usize;
        while scanned < max_scan && !guard.resident_queue.is_empty() {
            scanned += 1;
            let Some((vkey, ventry, vext)) = guard.resident_queue.pop_front() else {
                break;
            };
            if !ventry.is_evictable() {
                guard.resident_queue.push_back((vkey, ventry, vext));
                continue;
            }
            let mut res = ventry.residency.lock();
            if res.l3_extent != Some(vext) {
                continue;
            }
            res.l3_extent = None;
            drop(res);

            let slab_idx = vext.slab_id as usize;
            guard.slabs[slab_idx].free_space(vext.offset, vext.aligned_len as u64);
            guard.used_bytes = guard.used_bytes.saturating_sub(vext.aligned_len as u64);
            self.evictions.fetch_add(1, Ordering::Relaxed);

            if let Some(ext) = Self::try_alloc_from_slabs(&mut guard, payload_len, aligned_len) {
                return Ok(ext);
            }
        }

        Err(KvTierError::OutOfMemory(
            "L3 SSD slab pool exhausted (remaining extents pinned/leased)".to_string(),
        ))
    }

    fn try_alloc_from_slabs(
        guard: &mut AllocatorInner,
        payload_len: usize,
        aligned_len: u64,
    ) -> Option<SsdExtent> {
        let n = guard.slabs.len();
        for step in 0..n {
            let idx = (guard.next_slab_cursor + step) % n;
            if let Some(off) = guard.slabs[idx].allocate_space(aligned_len) {
                guard.next_slab_cursor = (idx + 1) % n;
                guard.used_bytes += aligned_len;
                return Some(SsdExtent {
                    slab_id: guard.slabs[idx].id,
                    offset: off,
                    payload_len: payload_len as u32,
                    aligned_len: aligned_len as u32,
                });
            }
        }
        None
    }

    pub fn free_extent(&self, ext: SsdExtent) {
        let mut guard = self.alloc.lock();
        if let Some(slab) = guard.slabs.get_mut(ext.slab_id as usize) {
            slab.free_space(ext.offset, ext.aligned_len as u64);
            guard.used_bytes = guard.used_bytes.saturating_sub(ext.aligned_len as u64);
        }
    }

    pub fn register_resident(&self, key: BlockKey, entry: Arc<BlockEntry>, ext: SsdExtent) {
        let mut guard = self.alloc.lock();
        guard.resident_queue.push_back((key, entry, ext));
    }

    #[inline]
    fn slab_fd(&self, slab_id: u16) -> Result<RawFd> {
        let guard = self.alloc.lock();
        guard
            .slabs
            .get(slab_id as usize)
            .map(|s| s.fd)
            .ok_or_else(|| KvTierError::InvalidArgument(format!("invalid slab_id {slab_id}")))
    }

    /// バッチ単位で `O_DIRECT` + `io_uring`（または `SyncPosix`）Read/Write を実行する。
    /// 呼び出し元は `reqs` が指すバッファおよびエントリに対して `InflightIoGuard` を保持すること。
    pub fn execute_batch(&self, reqs: &[DirectIoRequest], qd_override: Option<u32>) -> Result<()> {
        if reqs.is_empty() {
            return Ok(());
        }

        // FD をスラブごとに事前解決
        let fds: Vec<RawFd> = {
            let guard = self.alloc.lock();
            guard.slabs.iter().map(|s| s.fd).collect()
        };

        for r in reqs {
            if (r.extent.slab_id as usize) >= fds.len() {
                return Err(KvTierError::InvalidArgument(format!(
                    "slab_id {} out of range",
                    r.extent.slab_id
                )));
            }
            if self.o_direct {
                let addr = r.buf_ptr as usize;
                if addr % PAGE_ALIGN != 0
                    || (r.extent.offset as usize) % PAGE_ALIGN != 0
                    || (r.len as usize) % PAGE_ALIGN != 0
                {
                    return Err(KvTierError::InvalidArgument(format!(
                        "O_DIRECT alignment violation: ptr={addr:#x}, off={}, len={}",
                        r.extent.offset, r.len
                    )));
                }
            }
        }

        match self.backend {
            IoBackendKind::IoUring => self.execute_batch_uring(reqs, &fds, qd_override),
            IoBackendKind::SyncPosix => self.execute_batch_sync(reqs, &fds),
        }
    }

    fn execute_batch_uring(
        &self,
        reqs: &[DirectIoRequest],
        fds: &[RawFd],
        qd_override: Option<u32>,
    ) -> Result<()> {
        let ring_idx = self.ring_rr.fetch_add(1, Ordering::Relaxed) % self.rings.len();
        let mut ring = self.rings[ring_idx].lock();
        let sq_cap = ring.params().sq_entries() as usize;
        let qd = qd_override.unwrap_or(self.queue_depth).max(1) as usize;
        let max_inflight = qd.min(sq_cap).max(1);

        let total = reqs.len();
        let mut next_idx = 0usize;
        let mut inflight = 0usize;
        let mut completed = 0usize;
        let mut first_err: Option<io::Error> = None;

        while completed < total {
            // SQ を max_inflight まで埋める
            while next_idx < total && inflight < max_inflight {
                let r = &reqs[next_idx];
                let fd = Fd(fds[r.extent.slab_id as usize]);
                let sqe = if r.is_write {
                    opcode::Write::new(fd, r.buf_ptr as *const u8, r.len)
                        .offset(r.extent.offset)
                        .build()
                } else {
                    opcode::Read::new(fd, r.buf_ptr, r.len)
                        .offset(r.extent.offset)
                        .build()
                }
                .user_data(next_idx as u64);

                let push_res = unsafe { ring.submission().push(&sqe) };
                if push_res.is_err() {
                    break;
                }
                next_idx += 1;
                inflight += 1;
            }

            if inflight == 0 {
                break;
            }

            // 1 syscall でまとめて submit し、最低 1 件の完了を待つ
            ring.submit_and_wait(1)?;

            let mut cq = ring.completion();
            for cqe in &mut cq {
                completed += 1;
                inflight = inflight.saturating_sub(1);
                let idx = cqe.user_data() as usize;
                let res = cqe.result();
                if res < 0 {
                    if first_err.is_none() {
                        first_err = Some(io::Error::from_raw_os_error(-res));
                    }
                } else {
                    let req = &reqs[idx];
                    if (res as u32) != req.len && first_err.is_none() {
                        first_err = Some(io::Error::new(
                            io::ErrorKind::UnexpectedEof,
                            format!("short I/O: expected {}, got {res}", req.len),
                        ));
                    }
                    if req.is_write {
                        self.bytes_written.fetch_add(res as u64, Ordering::Relaxed);
                    } else {
                        self.bytes_read.fetch_add(res as u64, Ordering::Relaxed);
                    }
                }
            }
        }

        if let Some(err) = first_err {
            Err(KvTierError::Io(err))
        } else {
            Ok(())
        }
    }

    fn execute_batch_sync(&self, reqs: &[DirectIoRequest], fds: &[RawFd]) -> Result<()> {
        for r in reqs {
            let fd = fds[r.extent.slab_id as usize];
            let mut done = 0usize;
            let total = r.len as usize;
            while done < total {
                let rc = unsafe {
                    if r.is_write {
                        libc::pwrite(
                            fd,
                            r.buf_ptr.add(done) as *const libc::c_void,
                            total - done,
                            (r.extent.offset + done as u64) as libc::off_t,
                        )
                    } else {
                        libc::pread(
                            fd,
                            r.buf_ptr.add(done) as *mut libc::c_void,
                            total - done,
                            (r.extent.offset + done as u64) as libc::off_t,
                        )
                    }
                };
                if rc < 0 {
                    let err = io::Error::last_os_error();
                    if err.kind() == io::ErrorKind::Interrupted {
                        continue;
                    }
                    return Err(KvTierError::Io(err));
                }
                if rc == 0 {
                    return Err(KvTierError::Io(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "unexpected EOF in pread/pwrite",
                    )));
                }
                done += rc as usize;
            }
            if r.is_write {
                self.bytes_written.fetch_add(total as u64, Ordering::Relaxed);
            } else {
                self.bytes_read.fetch_add(total as u64, Ordering::Relaxed);
            }
        }
        Ok(())
    }

    /// 1 ブロックを直接書き込み（テスト・補助用途）。
    pub fn write_direct(&self, extent: SsdExtent, buf: &AlignedBuffer) -> Result<()> {
        let req = DirectIoRequest {
            extent,
            buf_ptr: buf.as_ptr() as *mut u8,
            len: extent.aligned_len,
            is_write: true,
        };
        self.execute_batch(&[req], None)
    }

    /// 1 ブロックを直接読み込み（テスト・補助用途）。
    pub fn read_direct(&self, extent: SsdExtent, buf: &mut AlignedBuffer) -> Result<()> {
        let req = DirectIoRequest {
            extent,
            buf_ptr: buf.as_mut_ptr(),
            len: extent.aligned_len,
            is_write: false,
        };
        self.execute_batch(&[req], None)
    }

    /// すべてのスラブファイルを明示的にクローズ・削除する。
    pub fn cleanup_files(&self) -> io::Result<()> {
        let mut guard = self.alloc.lock();
        let slabs = std::mem::take(&mut guard.slabs);
        guard.resident_queue.clear();
        guard.used_bytes = 0;
        drop(guard);

        for slab in slabs {
            let path = slab.path.clone();
            drop(slab.file);
            if path.exists() {
                fs::remove_file(path)?;
            }
        }
        Ok(())
    }

    /// `SlabFile` の生ファイルディスクリプタを取得（ベンチマーク時の状態検証用）。
    pub fn raw_fd(&self, slab_id: u16) -> Result<RawFd> {
        self.slab_fd(slab_id)
    }
}

impl Drop for SsdSlabStore {
    fn drop(&mut self) {
        if self.cleanup_on_drop {
            let _ = self.cleanup_files();
        }
    }
}
