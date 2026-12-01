use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use kv_tier::{
    chain_state_hash, compute_chunk_keys, AlignedBuffer, DirectIoRequest, EngineConfig,
    IoBackendKind, KvTierEngine, SchedulerPolicy, SchedulerRequest, SsdExtent,
    SsdSlabStore, TenantScope, TierLevel,
};

fn bench_dir() -> PathBuf {
    std::env::var_os("KV_TIER_BENCH_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("kv-tier-bench"))
}

fn percentile_ms(sorted_ns: &[u64], pct: f64) -> f64 {
    if sorted_ns.is_empty() {
        return 0.0;
    }
    let idx = ((sorted_ns.len() - 1) as f64 * pct).round() as usize;
    sorted_ns[idx.min(sorted_ns.len() - 1)] as f64 / 1_000_000.0
}

fn fill_fast(buf: &mut [u8], seed: u64) {
    let mut x = seed ^ 0x9e37_79b9_7f4a_7c15;
    for chunk in buf.chunks_exact_mut(8) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        chunk.copy_from_slice(&x.to_le_bytes());
    }
}

fn verify_o_direct_flag(store: &SsdSlabStore) -> bool {
    let Ok(fd) = store.raw_fd(0) else {
        return false;
    };
    let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
    (flags >= 0) && ((flags & libc::O_DIRECT) != 0)
}

/// 1. NVMe L3 実測ベンチマーク（4 GiB スラブ、O_DIRECT + io_uring、QD=1/8/32/64、256 KiB / 1 MiB / 16 MiB）
fn bench_nvme_raw() {
    println!("\n=== [1] NVMe 4 GiB Pre-allocated Slab Benchmark (O_DIRECT) ===");
    let dir = bench_dir().join("raw_4g");
    let _ = fs::remove_dir_all(&dir);

    let slab_total: u64 = 4 * 1024 * 1024 * 1024; // 4 GiB
    let slab_unit: u64 = 1024 * 1024 * 1024;      // 1 GiB x 4 slabs

    for &backend in &[IoBackendKind::IoUring, IoBackendKind::SyncPosix] {
        let backend_name = match backend {
            IoBackendKind::IoUring => "io_uring",
            IoBackendKind::SyncPosix => "sync_pread_pwrite",
        };
        let store = SsdSlabStore::new(
            &dir,
            slab_total,
            slab_unit,
            64,
            1,
            true,
            backend,
            true,
        )
        .expect("create 4 GiB slab store");

        let is_o_direct = verify_o_direct_flag(&store);
        println!("Backend={backend_name}, O_DIRECT_verified={is_o_direct}, slab_bytes={slab_total}");

        let qds: &[u32] = match backend {
            IoBackendKind::IoUring => &[1, 8, 32, 64],
            IoBackendKind::SyncPosix => &[1],
        };

        for &block_size in &[256 * 1024usize, 1024 * 1024usize, 16 * 1024 * 1024usize] {
            // 各 QD で少なくとも合計 1 GiB（16 MiB 時は 4 GiB=256 ブロック、または QD=1 時は 512 MiB）を転送
            let max_blocks_4g = (slab_total / block_size as u64) as usize;
            let num_ops = match (block_size, backend) {
                (16_777_216, IoBackendKind::IoUring) => 256.min(max_blocks_4g), // 4.0 GiB
                (16_777_216, IoBackendKind::SyncPosix) => 64.min(max_blocks_4g), // 1.0 GiB
                (1_048_576, IoBackendKind::IoUring) => 2048.min(max_blocks_4g), // 2.0 GiB
                (1_048_576, IoBackendKind::SyncPosix) => 512.min(max_blocks_4g), // 512 MiB
                (_, IoBackendKind::IoUring) => 4096.min(max_blocks_4g),          // 1.0 GiB (4096 x 256KiB)
                (_, IoBackendKind::SyncPosix) => 1024.min(max_blocks_4g),        // 256 MiB
            };

            // 毎回スラブの異なる領域へオフセットを割り当てるためテスト用エクステント群を生成
            let mut extents = Vec::with_capacity(num_ops);
            for i in 0..num_ops {
                let slab_id = ((i as u64 * block_size as u64) / slab_unit) as u16;
                let offset = (i as u64 * block_size as u64) % slab_unit;
                extents.push(SsdExtent {
                    slab_id,
                    offset,
                    payload_len: block_size as u32,
                    aligned_len: block_size as u32,
                });
            }

            // プール用 4096B アラインバッファ（最大 64 並列分を循環使用）
            let buf_count = 64usize.min(num_ops);
            let mut bufs: Vec<AlignedBuffer> = (0..buf_count)
                .map(|b| {
                    let mut ab = AlignedBuffer::new(block_size).unwrap();
                    fill_fast(ab.as_mut_aligned_slice(), 42 + b as u64);
                    ab
                })
                .collect();

            for &qd in qds {
                let wave_size = qd as usize;
                // Write benchmark
                let mut write_lat_ns = Vec::new();
                let w_start = Instant::now();
                for chunk in extents.chunks(wave_size) {
                    let reqs: Vec<DirectIoRequest> = chunk
                        .iter()
                        .enumerate()
                        .map(|(j, &ext)| DirectIoRequest {
                            extent: ext,
                            buf_ptr: bufs[j % buf_count].as_ptr() as *mut u8,
                            len: ext.aligned_len,
                            is_write: true,
                        })
                        .collect();
                    let t0 = Instant::now();
                    store.execute_batch(&reqs, Some(qd)).unwrap();
                    write_lat_ns.push(t0.elapsed().as_nanos() as u64);
                }
                let w_elapsed = w_start.elapsed().as_secs_f64();
                let total_bytes = (num_ops as f64) * (block_size as f64);
                let w_gbps = total_bytes / w_elapsed / 1e9;
                write_lat_ns.sort_unstable();

                // Read benchmark
                let mut read_lat_ns = Vec::new();
                let r_start = Instant::now();
                for chunk in extents.chunks(wave_size) {
                    let reqs: Vec<DirectIoRequest> = chunk
                        .iter()
                        .enumerate()
                        .map(|(j, &ext)| DirectIoRequest {
                            extent: ext,
                            buf_ptr: bufs[j % buf_count].as_mut_ptr(),
                            len: ext.aligned_len,
                            is_write: false,
                        })
                        .collect();
                    let t0 = Instant::now();
                    store.execute_batch(&reqs, Some(qd)).unwrap();
                    read_lat_ns.push(t0.elapsed().as_nanos() as u64);
                }
                let r_elapsed = r_start.elapsed().as_secs_f64();
                let r_gbps = total_bytes / r_elapsed / 1e9;
                read_lat_ns.sort_unstable();

                // 内容整合性スポット検証
                let mut verify_buf = AlignedBuffer::new(block_size).unwrap();
                store.read_direct(extents[0], &mut verify_buf).unwrap();
                let mut expected_buf = AlignedBuffer::new(block_size).unwrap();
                fill_fast(expected_buf.as_mut_aligned_slice(), 42);
                assert_eq!(verify_buf.as_slice(), expected_buf.as_slice());

                println!(
                    "  backend={backend_name:17} | blk={:5} KiB | QD={qd:2} | ops={num_ops:4} ({:.2} GiB) | Write: {:5.2} GB/s (wave p50={:.3} p95={:.3} p99={:.3} ms) | Read: {:5.2} GB/s (wave p50={:.3} p95={:.3} p99={:.3} ms)",
                    block_size / 1024,
                    total_bytes / (1024.0 * 1024.0 * 1024.0),
                    w_gbps,
                    percentile_ms(&write_lat_ns, 0.50),
                    percentile_ms(&write_lat_ns, 0.95),
                    percentile_ms(&write_lat_ns, 0.99),
                    r_gbps,
                    percentile_ms(&read_lat_ns, 0.50),
                    percentile_ms(&read_lat_ns, 0.95),
                    percentile_ms(&read_lat_ns, 0.99),
                );
            }
        }
        drop(store);
        let _ = fs::remove_dir_all(&dir);
    }
}

/// 2. 35B-A3B MoE 32K コンテキスト復元ベンチマーク（L2 RAM vs L3 NVMe vs Prefill 9,930 ms）
fn bench_32k_restore() {
    println!("\n=== [2] 35B-A3B 32K Context Restore Benchmark (vs 9,930 ms Prefill) ===");

    for &(label, page_bytes, state_bytes) in &[
        ("Oct4 + INT8 GDN (512x256KiB + 16MiB)", 256 * 1024usize, 16 * 1024 * 1024usize),
        ("BF16 + INT8 GDN (512x1MiB + 16MiB)", 1024 * 1024usize, 16 * 1024 * 1024usize),
    ] {
        let dir = bench_dir().join(format!("ctx32k_{page_bytes}"));
        let _ = fs::remove_dir_all(&dir);

        let num_pages = 512usize; // 512 x 64 tok = 32,768 tokens
        let total_ctx_bytes = num_pages * page_bytes + state_bytes;

        let mut cfg = EngineConfig::default();
        cfg.l3_dir = dir.clone();
        cfg.page_size_bytes = page_bytes;
        cfg.l1_capacity_bytes = 64 * 1024 * 1024;
        cfg.l2_capacity_bytes = total_ctx_bytes + 64 * 1024 * 1024;
        cfg.staging_pool_bytes = 256 * 1024 * 1024;
        cfg.l3_capacity_bytes = 2 * 1024 * 1024 * 1024;
        cfg.l3_slab_size_bytes = 1024 * 1024 * 1024;
        cfg.l3_queue_depth = 32;
        cfg.two_hit_admission = false;
        cfg.enable_crc32 = true;
        cfg.enable_prefetch_cost_cutoff = false;
        cfg.cleanup_l3_on_drop = true;

        let engine = KvTierEngine::new(cfg).unwrap();
        let scope = TenantScope::new(36, 0);
        let tokens: Vec<u32> = (0..(num_pages as u32 * 64)).collect();
        let keys = compute_chunk_keys(scope, &tokens, 64);
        let state_key = chain_state_hash(scope, keys.last().unwrap(), 1);

        let mut page_payload = vec![0u8; page_bytes];
        fill_fast(&mut page_payload, 100);
        let mut state_payload = vec![0u8; state_bytes];
        fill_fast(&mut state_payload, 200);

        for &k in &keys {
            drop(engine.put_page(scope, k, &page_payload, 64, None, false).unwrap());
        }
        drop(engine.put_state(scope, state_key, &state_payload, None, false).unwrap());

        // L2 RAM 復元時間計測（3 回平均）
        let mut out_pages: Vec<Vec<u8>> = (0..num_pages).map(|_| vec![0u8; page_bytes]).collect();
        let mut out_state = vec![0u8; state_bytes];

        let mut l2_times_ms = Vec::new();
        for _ in 0..3 {
            let t0 = Instant::now();
            {
                let mut refs: Vec<&mut [u8]> = out_pages.iter_mut().map(|v| v.as_mut_slice()).collect();
                let res = engine.get_pages_batch(scope, &keys, &mut refs, None).unwrap();
                assert_eq!(res.tiers[0], TierLevel::L2Ram);
            }
            let st_res = engine.get_state(scope, state_key, &mut out_state, None).unwrap();
            assert_eq!(st_res.tier, TierLevel::L2Ram);
            l2_times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        let l2_ms = l2_times_ms.iter().sum::<f64>() / l2_times_ms.len() as f64;
        drop(engine);
        let _ = fs::remove_dir_all(&dir);

        // L3 NVMe 冷復元時間計測:
        // 対象 32K コンテキストを格納後に L2->L3 ドレインし、L2 が空の状態で L3 NVMe からのバッチ復元を実測する
        let mut cfg_l3 = EngineConfig::default();
        cfg_l3.l3_dir = dir.clone();
        cfg_l3.page_size_bytes = page_bytes;
        cfg_l3.l1_capacity_bytes = 16 * 1024 * 1024;
        cfg_l3.l2_capacity_bytes = total_ctx_bytes + 64 * 1024 * 1024;
        cfg_l3.staging_pool_bytes = total_ctx_bytes + 64 * 1024 * 1024;
        cfg_l3.l3_capacity_bytes = 3 * 1024 * 1024 * 1024;
        cfg_l3.l3_slab_size_bytes = 1024 * 1024 * 1024;
        cfg_l3.l3_queue_depth = 32;
        cfg_l3.two_hit_admission = false;
        cfg_l3.enable_crc32 = true;
        cfg_l3.enable_prefetch_cost_cutoff = false;
        cfg_l3.cleanup_l3_on_drop = true;

        let engine_l3 = KvTierEngine::new(cfg_l3).unwrap();
        for &k in &keys {
            drop(engine_l3.put_page(scope, k, &page_payload, 64, None, false).unwrap());
        }
        drop(engine_l3.put_state(scope, state_key, &state_payload, None, false).unwrap());

        let drained = engine_l3.drain_l2_to_l3().unwrap();
        assert_eq!(drained, num_pages + 1);

        // 全 512 ページ + 1 StateBlob が L3 に存在することを確認
        let pm = engine_l3.lookup_prefix(scope, &keys, Some(1));
        assert_eq!(pm.matched_chunks, num_pages);
        assert_eq!(pm.l3_chunks, num_pages);
        assert_eq!(pm.state_tier, TierLevel::L3Ssd);

        // L3 NVMe からの実測復元（io_uring QD=32 + O_DIRECT + CRC32 検証 + L2 昇格込み）
        let t0 = Instant::now();
        {
            let mut refs: Vec<&mut [u8]> = out_pages.iter_mut().map(|v| v.as_mut_slice()).collect();
            let res = engine_l3.get_pages_batch(scope, &keys, &mut refs, None).unwrap();
            assert_eq!(res.tiers[0], TierLevel::L3Ssd);
            assert_eq!(res.tiers[num_pages - 1], TierLevel::L3Ssd);
        }
        let st_res = engine_l3.get_state(scope, state_key, &mut out_state, None).unwrap();
        assert_eq!(st_res.tier, TierLevel::L3Ssd);
        let l3_ms = t0.elapsed().as_secs_f64() * 1000.0;

        // 復元データ整合性チェック
        assert_eq!(out_pages[0], page_payload);
        assert_eq!(out_pages[num_pages - 1], page_payload);
        assert_eq!(out_state, state_payload);

        let prefill_ms = 9930.0;
        let total_mib = total_ctx_bytes as f64 / (1024.0 * 1024.0);
        println!(
            "  {label}: size={total_mib:.1} MiB | L2 RAM={l2_ms:.2} ms ({:.1}x vs Prefill) | L3 NVMe={l3_ms:.2} ms ({:.1}x vs Prefill)",
            prefill_ms / l2_ms,
            prefill_ms / l3_ms,
        );

        drop(engine_l3);
        let _ = fs::remove_dir_all(&dir);
    }
}

/// 3. 大量ユーザー模擬ワークロード（3,000 ユーザー: 共通システムプロンプト + マルチターン + ワンショット混在）
struct SimResult {
    name: String,
    l1_hits: u64,
    l2_hits: u64,
    l3_hits: u64,
    misses: u64,
    hit_rate_pct: f64,
    l3_written_mib: f64,
    l3_read_mib: f64,
    two_hit_skipped: u64,
    restore_total_ms: f64,
    max_wait_turns: u32,
}

fn run_workload_sim(
    name: &str,
    sched_policy: SchedulerPolicy,
    two_hit_admission: bool,
) -> SimResult {
    let dir = bench_dir().join(format!(
        "sim_{}_{}",
        match sched_policy {
            SchedulerPolicy::Fifo => "fifo",
            SchedulerPolicy::BoundedLpm => "blpm",
        },
        if two_hit_admission { "2hit_on" } else { "2hit_off" }
    ));
    let _ = fs::remove_dir_all(&dir);

    // 高速かつ大規模シミュレーションを行うため 1 ブロック = 16 KiB (64-tok 相当の縮尺モデル、実データ O_DIRECT あり)
    // ユーザー数 = 3,000（マルチターン 1,200 人 x 4 ターン + ワンショット 1,800 人 x 1 ターン = 6,600 リクエスト）
    let page_bytes = 16 * 1024usize;
    let mut cfg = EngineConfig::default();
    cfg.l3_dir = dir.clone();
    cfg.page_size_bytes = page_bytes;
    cfg.l1_capacity_bytes = 256 * page_bytes;   // L1: 256 ブロック
    cfg.l2_capacity_bytes = 1536 * page_bytes;  // L2: 1,536 ブロック (24 MiB) -> 適度に L2 Evict が起きるサイズ
    cfg.staging_pool_bytes = 64 * 1024 * 1024;
    cfg.l3_capacity_bytes = 512 * 1024 * 1024;
    cfg.l3_slab_size_bytes = 512 * 1024 * 1024;
    cfg.l3_queue_depth = 32;
    cfg.two_hit_admission = two_hit_admission;
    cfg.enable_crc32 = false;
    cfg.enable_prefetch_cost_cutoff = false;
    cfg.scheduler_policy = sched_policy;
    cfg.max_wait_turns = 8;
    cfg.cleanup_l3_on_drop = true;

    let engine = KvTierEngine::new(cfg).unwrap();
    let shared_ns = 1u64;
    let num_users = 3_000usize;
    let multi_turn_users = 1_200usize; // 40% マルチターン (4 turns each)
    let oneshot_users = num_users - multi_turn_users; // 60% ワンショット

    // 4 種類の共通システムプロンプト（各 8 チャンク = 512 tok）
    let mut sys_prompts = Vec::new();
    for p in 0..4u32 {
        let toks: Vec<u32> = (0..512).map(|t| 100_000 + p * 1000 + t).collect();
        let sc = TenantScope::new(0, shared_ns);
        let keys = compute_chunk_keys(sc, &toks, 64);
        sys_prompts.push((sc, keys));
    }

    let payload = vec![0xABu8; page_bytes];
    for (sc, keys) in &sys_prompts {
        for &k in keys {
            drop(engine.put_page(*sc, k, &payload, 64, Some(0), true).unwrap());
        }
    }

    #[derive(Clone)]
    struct UserSession {
        scope: TenantScope,
        sys_idx: usize,
        turn: u32,
        max_turns: u32,
        user_keys: Vec<kv_tier::BlockKey>,
        cached_turn_blocks: usize,
    }

    let mut sessions = Vec::with_capacity(num_users);
    for u in 0..multi_turn_users {
        let sc = TenantScope::new(1000 + u as u64, shared_ns);
        // 4 ターン x 4 チャンク/ターン = 16 チャンク (1024 tok)
        let toks: Vec<u32> = (0..1024).map(|t| 2_000_000 + (u as u32) * 2000 + t).collect();
        let keys = compute_chunk_keys(sc, &toks, 64);
        sessions.push(UserSession {
            scope: sc,
            sys_idx: u % 4,
            turn: 0,
            max_turns: 4,
            user_keys: keys,
            cached_turn_blocks: 0,
        });
    }
    for u in 0..oneshot_users {
        let sc = TenantScope::new(10_000 + u as u64, shared_ns);
        // ワンショット 12 チャンク (768 tok)
        let toks: Vec<u32> = (0..768).map(|t| 9_000_000 + (u as u32) * 2000 + t).collect();
        let keys = compute_chunk_keys(sc, &toks, 64);
        sessions.push(UserSession {
            scope: sc,
            sys_idx: u % 4,
            turn: 0,
            max_turns: 1,
            user_keys: keys,
            cached_turn_blocks: 0,
        });
    }

    // 決定的シャッフルでマルチターンとワンショットを混在到着させる
    let mut rng = 0x1234_5678_9abc_def0u64;
    for i in (1..sessions.len()).rev() {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        let j = (rng as usize) % (i + 1);
        sessions.swap(i, j);
    }

    let mut next_arrival = 0usize;
    let total_sessions = sessions.len();
    let mut max_wait_turns = 0u32;
    let mut out_bufs: Vec<Vec<u8>> = (0..24).map(|_| vec![0u8; page_bytes]).collect();
    let mut total_expected_blocks = 0u64;

    let sim_t0 = Instant::now();
    let mut active_pool: Vec<usize> = Vec::new();
    let window_cap = 128usize;

    while next_arrival < total_sessions || !active_pool.is_empty() {
        while active_pool.len() < window_cap && next_arrival < total_sessions {
            let sid = next_arrival;
            next_arrival += 1;
            let s = &sessions[sid];
            let (sys_sc, ref sys_keys) = sys_prompts[s.sys_idx];
            let m_sys = engine.lookup_prefix(sys_sc, sys_keys, None);
            let m_usr = if s.cached_turn_blocks > 0 {
                engine.lookup_prefix(s.scope, &s.user_keys[..s.cached_turn_blocks], None)
            } else {
                engine.lookup_prefix(s.scope, &[], None)
            };
            engine.enqueue_request(SchedulerRequest {
                request_id: sid as u64,
                scope: s.scope,
                total_tokens: ((s.turn + 1) * 256) + 512,
                matched_l1_blocks: (m_sys.l1_chunks + m_usr.l1_chunks) as u32,
                matched_l2_blocks: (m_sys.l2_chunks + m_usr.l2_chunks) as u32,
                matched_l3_blocks: (m_sys.l3_chunks + m_usr.l3_chunks) as u32,
                has_state_hit: s.turn > 0,
                estimated_restore_us: 100,
            });
            active_pool.push(sid);
        }

        let decisions = engine.schedule_batch(16);
        for d in decisions {
            max_wait_turns = max_wait_turns.max(d.wait_turns);
            let sid = d.request_id as usize;
            if let Some(pos) = active_pool.iter().position(|&x| x == sid) {
                active_pool.swap_remove(pos);
            }

            let s = &mut sessions[sid];
            // 1. 共通システムプロンプト参照
            let (sys_sc, ref sys_keys) = sys_prompts[s.sys_idx];
            {
                let mut refs: Vec<&mut [u8]> =
                    out_bufs[..sys_keys.len()].iter_mut().map(|v| v.as_mut_slice()).collect();
                let _ = engine.get_pages_batch(sys_sc, sys_keys, &mut refs, None).unwrap();
            }

            // 2. 前ターンまでのユーザー KV を復元（ヒット率測定対象）
            if s.cached_turn_blocks > 0 {
                total_expected_blocks += s.cached_turn_blocks as u64;
                let prev_keys = &s.user_keys[..s.cached_turn_blocks];
                let mut refs: Vec<&mut [u8]> =
                    out_bufs[..prev_keys.len()].iter_mut().map(|v| v.as_mut_slice()).collect();
                let res = engine.get_pages_batch(s.scope, prev_keys, &mut refs, None).unwrap();
                // ミスしたチャンクは再計算して格納し直す
                for (idx, &tier) in res.tiers.iter().enumerate() {
                    if tier == TierLevel::None {
                        drop(
                            engine
                                .put_page(s.scope, prev_keys[idx], &payload, 64, None, false)
                                .unwrap(),
                        );
                    }
                }
            }

            // 3. 今ターンの新規チャンクを格納
            let new_end = if s.max_turns == 1 {
                s.user_keys.len()
            } else {
                ((s.turn as usize + 1) * 4).min(s.user_keys.len())
            };
            for &k in &s.user_keys[s.cached_turn_blocks..new_end] {
                drop(
                    engine
                        .put_page(s.scope, k, &payload, 64, None, s.turn == 0 && s.max_turns > 1)
                        .unwrap(),
                );
            }
            s.cached_turn_blocks = new_end;
            s.turn += 1;

            if s.turn < s.max_turns {
                let m_usr = engine.lookup_prefix(s.scope, &s.user_keys[..s.cached_turn_blocks], None);
                engine.enqueue_request(SchedulerRequest {
                    request_id: sid as u64,
                    scope: s.scope,
                    total_tokens: ((s.turn + 1) * 256) + 512,
                    matched_l1_blocks: (sys_keys.len() + m_usr.l1_chunks) as u32,
                    matched_l2_blocks: m_usr.l2_chunks as u32,
                    matched_l3_blocks: m_usr.l3_chunks as u32,
                    has_state_hit: true,
                    estimated_restore_us: 100,
                });
                active_pool.push(sid);
            }
        }
    }

    let restore_total_ms = sim_t0.elapsed().as_secs_f64() * 1000.0;
    let st = engine.stats();
    let total_lookups = st.l1_hits + st.l2_hits + st.l3_hits + st.misses;
    let hit_rate_pct = if total_lookups > 0 {
        ((st.l1_hits + st.l2_hits + st.l3_hits) as f64 / total_lookups as f64) * 100.0
    } else {
        0.0
    };
    let _ = total_expected_blocks;

    drop(engine);
    let _ = fs::remove_dir_all(&dir);

    SimResult {
        name: name.to_string(),
        l1_hits: st.l1_hits,
        l2_hits: st.l2_hits,
        l3_hits: st.l3_hits,
        misses: st.misses,
        hit_rate_pct,
        l3_written_mib: st.l3_bytes_written as f64 / (1024.0 * 1024.0),
        l3_read_mib: st.l3_bytes_read as f64 / (1024.0 * 1024.0),
        two_hit_skipped: st.two_hit_skipped_spills,
        restore_total_ms,
        max_wait_turns,
    }
}

fn bench_multi_user_workload() {
    println!("\n=== [3] Multi-User Mixed Workload (3,000 users: 40% Multi-Turn + 60% One-Shot + Shared SysPrompt) ===");
    let r_fifo_off = run_workload_sim("FIFO + 2Hit OFF", SchedulerPolicy::Fifo, false);
    let r_fifo_on = run_workload_sim("FIFO + 2Hit ON ", SchedulerPolicy::Fifo, true);
    let r_blpm_off = run_workload_sim("BLPM + 2Hit OFF", SchedulerPolicy::BoundedLpm, false);
    let r_blpm_on = run_workload_sim("BLPM + 2Hit ON ", SchedulerPolicy::BoundedLpm, true);

    for r in [&r_fifo_off, &r_fifo_on, &r_blpm_off, &r_blpm_on] {
        println!(
            "  {} | Hit={:5.2}% (L1={}, L2={}, L3={}, Miss={}) | L3_Write={:6.2} MiB | L3_Read={:6.2} MiB | 2HitSkipped={} | Time={:.1} ms | MaxWait={}",
            r.name,
            r.hit_rate_pct,
            r.l1_hits,
            r.l2_hits,
            r.l3_hits,
            r.misses,
            r.l3_written_mib,
            r.l3_read_mib,
            r.two_hit_skipped,
            r.restore_total_ms,
            r.max_wait_turns,
        );
    }

    if r_blpm_off.l3_written_mib > 0.0 {
        let reduction = (1.0 - r_blpm_on.l3_written_mib / r_blpm_off.l3_written_mib) * 100.0;
        println!(
            "  => NVMe Write Reduction (BLPM: 2-Hit OFF {:.2} MiB -> ON {:.2} MiB): {:.1}% reduction!",
            r_blpm_off.l3_written_mib, r_blpm_on.l3_written_mib, reduction
        );
    }
}

fn main() {
    let root = bench_dir();
    let _ = fs::create_dir_all(&root);
    bench_nvme_raw();
    bench_32k_restore();
    bench_multi_user_workload();
    let _ = fs::remove_dir_all(&root);
}
