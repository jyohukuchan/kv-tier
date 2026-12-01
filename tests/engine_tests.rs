use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;

use kv_tier::{
    compute_chunk_keys, chain_state_hash, EngineConfig, IoBackendKind, KvTierEngine,
    KvTierError, L2EvictionPolicy, SchedulerPolicy, SchedulerRequest, TenantScope, TierLevel,
};

static TEST_SEQ: AtomicU64 = AtomicU64::new(1);

fn temp_ssd_dir(name: &str) -> PathBuf {
    let id = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    let base = std::env::var_os("KV_TIER_TEST_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("kv-tier-tests"));
    base.join(format!("test_{name}_{}_{}", std::process::id(), id))
}

fn fill_pattern(seed: u64, len: usize) -> Vec<u8> {
    let mut out = vec![0u8; len];
    let mut x = seed ^ 0x9e37_79b9_7f4a_7c15;
    for chunk in out.chunks_mut(8) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let bytes = x.to_le_bytes();
        let n = chunk.len();
        chunk.copy_from_slice(&bytes[..n]);
    }
    out
}

fn cleanup_dir(dir: &PathBuf) {
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn test_tenant_isolation_and_radix_prefix_lookup() {
    let dir = temp_ssd_dir("tenant_radix");
    let mut cfg = EngineConfig::default();
    cfg.l3_dir = dir.clone();
    cfg.page_size_bytes = 4096;
    cfg.l1_capacity_bytes = 8192;
    cfg.l2_capacity_bytes = 12288; // 3 blocks max in L2
    cfg.l3_capacity_bytes = 1024 * 1024;
    cfg.l3_slab_size_bytes = 1024 * 1024;
    cfg.two_hit_admission = false; // すぐ L3 退避させる
    cfg.cleanup_l3_on_drop = true;

    let engine = KvTierEngine::new(cfg).unwrap();
    let scope_a = TenantScope::new(1001, 0);
    let scope_b = TenantScope::new(2002, 0);

    let tokens: Vec<u32> = (0..256).collect(); // 4 chunks x 64 tokens
    let keys_a = compute_chunk_keys(scope_a, &tokens, 64);
    let keys_b = compute_chunk_keys(scope_b, &tokens, 64);
    assert_ne!(keys_a, keys_b);

    // 4 チャンクを格納（chunk 0 は 2 回触って L1+L2、chunk 1..3 で古いものを L3 へ押し出す）
    let p0 = fill_pattern(10, 4096);
    let p1 = fill_pattern(11, 4096);
    let p2 = fill_pattern(12, 4096);
    let p3 = fill_pattern(13, 4096);

    drop(engine.put_page(scope_a, keys_a[0], &p0, 64, None, false).unwrap());
    drop(engine.put_page(scope_a, keys_a[1], &p1, 64, None, false).unwrap());
    drop(engine.put_page(scope_a, keys_a[2], &p2, 64, None, false).unwrap());
    // chunk 3 を入れると chunk 0 が L2 -> L3 へ追い出される
    drop(engine.put_page(scope_a, keys_a[3], &p3, 64, None, true).unwrap());

    // chunk 3 に StateBlob を紐付け
    let state_key = chain_state_hash(scope_a, &keys_a[3], 1);
    let state_data = fill_pattern(99, 4096);
    drop(engine.put_state(scope_a, state_key, &state_data, None, false).unwrap());

    let m_a = engine.lookup_prefix(scope_a, &keys_a, Some(1));
    assert_eq!(m_a.matched_chunks, 4);
    assert!(m_a.l3_chunks >= 1);
    assert_eq!(m_a.state_key, Some(state_key));

    // 別テナント B は同一トークンでもヒットしないこと
    let m_b = engine.lookup_prefix(scope_b, &keys_b, Some(1));
    assert_eq!(m_b.matched_chunks, 0);
    assert_eq!(m_b.state_key, None);

    // テナント B でテナント A のキーを引いても拒否される
    let m_cross = engine.lookup_prefix(scope_b, &keys_a, Some(1));
    assert_eq!(m_cross.matched_chunks, 0);

    drop(engine);
    cleanup_dir(&dir);
}

#[test]
fn test_lease_guard_and_multi_pin_prevent_eviction() {
    let dir = temp_ssd_dir("lease_pin");
    let mut cfg = EngineConfig::default();
    cfg.l3_dir = dir.clone();
    cfg.page_size_bytes = 4096;
    cfg.l1_capacity_bytes = 8192;
    cfg.l2_capacity_bytes = 8192; // 2 blocks max
    cfg.l3_capacity_bytes = 1024 * 1024;
    cfg.l3_slab_size_bytes = 1024 * 1024;
    cfg.cleanup_l3_on_drop = true;

    let engine = KvTierEngine::new(cfg).unwrap();
    let scope = TenantScope::new(1, 0);
    let keys = compute_chunk_keys(scope, &(0..256).collect::<Vec<_>>(), 64);

    // block 0 は LeaseGuard を保持、block 1 は Pin 枠 0 と 1 の両方でピン留め
    let lease0 = engine
        .put_page(scope, keys[0], &fill_pattern(1, 4096), 64, None, false)
        .unwrap();
    let lease1 = engine
        .put_page(scope, keys[1], &fill_pattern(2, 4096), 64, Some(0), false)
        .unwrap();
    assert!(engine.pin_block(scope, &keys[1], 1));
    drop(lease1); // リース解放後も Pin 枠 0 と 1 が残っている

    // 両方とも Evict 不可なので block 2 の挿入は OOM になるはず
    let res = engine.put_page(scope, keys[2], &fill_pattern(3, 4096), 64, None, false);
    assert!(matches!(res, Err(KvTierError::OutOfMemory(_))));

    // Pin 枠 0 だけ解除しても Pin 枠 1 が残るので依然として Evict 不可
    assert!(engine.unpin_block(scope, &keys[1], 0));
    let res2 = engine.put_page(scope, keys[2], &fill_pattern(3, 4096), 64, None, false);
    assert!(matches!(res2, Err(KvTierError::OutOfMemory(_))));

    // Pin 枠 1 も解除すると block 1 は Evict 可能になり block 2 が入る（block 0 は LeaseGuard により生存）
    assert!(engine.unpin_block(scope, &keys[1], 1));
    let lease2 = engine
        .put_page(scope, keys[2], &fill_pattern(3, 4096), 64, None, false)
        .unwrap();

    // block 0 はまだ L2 に残っていることを検証
    let m = engine.lookup_prefix(scope, &keys[..1], None);
    assert_eq!(m.per_chunk_tier, vec![TierLevel::L2Ram]);

    drop(lease0);
    drop(lease2);
    drop(engine);
    cleanup_dir(&dir);
}

#[test]
fn test_two_hit_admission_and_lazy_spill_with_o_direct() {
    let dir = temp_ssd_dir("two_hit");
    let mut cfg = EngineConfig::default();
    cfg.l3_dir = dir.clone();
    cfg.page_size_bytes = 64 * 1024;
    cfg.l2_capacity_bytes = 256 * 1024; // 4 blocks max in L2
    cfg.l3_capacity_bytes = 4 * 1024 * 1024;
    cfg.l3_slab_size_bytes = 4 * 1024 * 1024;
    cfg.two_hit_admission = true;
    cfg.l2_eviction_policy = L2EvictionPolicy::Slru;
    cfg.cleanup_l3_on_drop = true;

    let engine = KvTierEngine::new(cfg).unwrap();
    let scope = TenantScope::new(7, 0);
    let keys = compute_chunk_keys(scope, &(0..640).collect::<Vec<_>>(), 64); // 10 keys

    // keys[0..4] を 1 回だけ書き込み（access_count = 1 のワンショット）
    for i in 0..4 {
        drop(
            engine
                .put_page(scope, keys[i], &fill_pattern(100 + i as u64, 64 * 1024), 64, None, false)
                .unwrap(),
        );
    }
    // keys[4..8] を書き込んで keys[0..4] を L2 から押し出す -> 2-Hit Filter により L3 書込ゼロ！
    for i in 4..8 {
        drop(
            engine
                .put_page(scope, keys[i], &fill_pattern(100 + i as u64, 64 * 1024), 64, None, false)
                .unwrap(),
        );
    }
    let st1 = engine.stats();
    assert_eq!(st1.lazy_spills, 0);
    assert_eq!(st1.l3_bytes_written, 0);
    assert!(st1.two_hit_skipped_spills >= 4);

    // keys[4] と keys[5] を再アクセスして 2-hit 温ブロックにする（SLRU Protected へ昇格）
    let mut b4 = vec![0u8; 64 * 1024];
    let mut b5 = vec![0u8; 64 * 1024];
    let mut outs = [b4.as_mut_slice(), b5.as_mut_slice()];
    let r = engine
        .get_pages_batch(scope, &[keys[4], keys[5]], &mut outs, None)
        .unwrap();
    assert_eq!(r.tiers, vec![TierLevel::L2Ram, TierLevel::L2Ram]);
    drop(r);

    // 1-hit の extra_keys を押し込んでも SLRU Protected にある keys[4], keys[5] は L2 に保護される
    let extra_keys = compute_chunk_keys(scope, &(1000..1512).collect::<Vec<_>>(), 64);
    for (j, k) in extra_keys.iter().enumerate() {
        drop(
            engine
                .put_page(scope, *k, &fill_pattern(500 + j as u64, 64 * 1024), 64, None, false)
                .unwrap(),
        );
    }
    let m_prot = engine.lookup_prefix(scope, &[keys[4], keys[5]], None);
    assert_eq!(m_prot.per_chunk_tier, vec![TierLevel::L2Ram, TierLevel::L2Ram]);

    // 別の温ブロック群を 2-hit 化して Protected 枠（3 blocks）から keys[4], keys[5] を押し出す -> L3 へ Lazy Spill！
    let warm_keys = compute_chunk_keys(scope, &(2000..2384).collect::<Vec<_>>(), 64); // 6 blocks
    for (j, k) in warm_keys.iter().enumerate() {
        let data = fill_pattern(900 + j as u64, 64 * 1024);
        drop(engine.put_page(scope, *k, &data, 64, None, false).unwrap());
        // 2 回目アクセスで Protected 昇格
        drop(engine.put_page(scope, *k, &data, 64, None, false).unwrap());
    }
    let st2 = engine.stats();
    assert!(st2.lazy_spills >= 2, "expected warm blocks to spill to L3: {st2:?}");
    assert!(st2.l3_bytes_written >= 2 * 64 * 1024);

    // L3 へ退避された keys[4], keys[5] を O_DIRECT + io_uring で復元して内容一致を検証
    let mut r4 = vec![0u8; 64 * 1024];
    let mut r5 = vec![0u8; 64 * 1024];
    let mut routs = [r4.as_mut_slice(), r5.as_mut_slice()];
    let r2 = engine
        .get_pages_batch(scope, &[keys[4], keys[5]], &mut routs, None)
        .unwrap();
    assert_eq!(r2.tiers, vec![TierLevel::L3Ssd, TierLevel::L3Ssd]);
    assert_eq!(r4, fill_pattern(104, 64 * 1024));
    assert_eq!(r5, fill_pattern(105, 64 * 1024));

    drop(engine);
    cleanup_dir(&dir);
}

#[test]
fn test_state_blob_16mib_and_sync_fallback() {
    for backend in [IoBackendKind::IoUring, IoBackendKind::SyncPosix] {
        let dir = temp_ssd_dir("state16m");
        let mut cfg = EngineConfig::default();
        cfg.l3_dir = dir.clone();
        cfg.l2_capacity_bytes = 20 * 1024 * 1024;
        cfg.staging_pool_bytes = 32 * 1024 * 1024;
        cfg.l3_capacity_bytes = 64 * 1024 * 1024;
        cfg.l3_slab_size_bytes = 64 * 1024 * 1024;
        cfg.two_hit_admission = false;
        cfg.l3_io_backend = backend;
        cfg.cleanup_l3_on_drop = true;

        let engine = KvTierEngine::new(cfg).unwrap();
        let scope = TenantScope::new(42, 1);
        let keys = compute_chunk_keys(scope, &(0..128).collect::<Vec<_>>(), 64);
        let skey1 = chain_state_hash(scope, &keys[0], 1);
        let skey2 = chain_state_hash(scope, &keys[1], 1);

        // 非 4096 倍数サイズの ~16 MiB StateBlob（Hybrid GDN INT8 状態 16.64 MiB 相当）
        let state_len = 16 * 1024 * 1024 + 12345;
        let payload1 = fill_pattern(777, state_len);
        let payload2 = fill_pattern(888, state_len);

        drop(engine.put_state(scope, skey1, &payload1, None, false).unwrap());
        // skey2 を入れると skey1 が L3 へ退避される
        drop(engine.put_state(scope, skey2, &payload2, None, false).unwrap());

        let mut out = vec![0u8; state_len];
        let res = engine.get_state(scope, skey1, &mut out, None).unwrap();
        assert_eq!(res.tier, TierLevel::L3Ssd);
        assert_eq!(res.len, state_len);
        assert_eq!(out, payload1);

        drop(res);
        drop(engine);
        cleanup_dir(&dir);
    }
}

#[test]
fn test_prefetch_deadline_and_cost_cutoff() {
    let dir = temp_ssd_dir("cutoff");
    let mut cfg = EngineConfig::default();
    cfg.l3_dir = dir.clone();
    cfg.page_size_bytes = 256 * 1024;
    cfg.l2_capacity_bytes = 512 * 1024; // 2 blocks
    cfg.l3_capacity_bytes = 16 * 1024 * 1024;
    cfg.l3_slab_size_bytes = 16 * 1024 * 1024;
    cfg.two_hit_admission = false;
    cfg.assumed_ssd_bandwidth_gbps = 5.0; // 5000 B/us
    cfg.recompute_us_per_token = 100.0;   // 1 token = 100 us
    cfg.enable_prefetch_cost_cutoff = true;
    cfg.cleanup_l3_on_drop = true;

    let engine = KvTierEngine::new(cfg).unwrap();
    let scope = TenantScope::new(9, 0);
    let keys = compute_chunk_keys(scope, &(0..256).collect::<Vec<_>>(), 64);

    // token_count = 1 -> 再計算 100 us < 1 MiB SSD 読込推定 (200 us) -> コスト打ち切り対象
    let big_1m = fill_pattern(1, 1024 * 1024);
    // L2 が 512 KiB なので 1 MiB 用に別設定不要なよう 256 KiB x 1 token を使う:
    // 256 KiB @ 5 GB/s = 52.4 us, なので token_count = 0? いや token_count = 1 with 512 KiB = 104.8 us > 100 us!
    drop(big_1m);

    // 512 KiB で token_count = 1 のブロックを L2 に入れてから別ブロックで L3 へ押し出す
    let p_cost = fill_pattern(1, 512 * 1024);
    let p_push = fill_pattern(2, 512 * 1024);
    drop(engine.put_page(scope, keys[0], &p_cost, 1, None, false).unwrap());
    drop(engine.put_page(scope, keys[1], &p_push, 64, None, false).unwrap());

    // 1) Cost cutoff 発動確認
    let mut out = vec![0u8; 512 * 1024];
    let mut outs = [out.as_mut_slice()];
    let r_cost = engine.get_pages_batch(scope, &[keys[0]], &mut outs, None).unwrap();
    assert!(r_cost.aborted_by_cost);
    assert_eq!(r_cost.tiers[0], TierLevel::None);

    // 2) Deadline 打ち切り確認 (keys[1] を L3 へ押し出してから deadline=1us で取得)
    drop(
        engine
            .put_page(scope, keys[2], &fill_pattern(3, 512 * 1024), 64, None, false)
            .unwrap(),
    );
    let r_dl = engine
        .get_pages_batch(scope, &[keys[1]], &mut outs, Some(1))
        .unwrap();
    assert!(r_dl.aborted_by_deadline);
    assert_eq!(r_dl.tiers[0], TierLevel::None);

    drop(engine);
    cleanup_dir(&dir);
}

#[test]
fn test_bounded_lpm_scheduler_and_starvation_prevention() {
    let dir = temp_ssd_dir("sched");
    let mut cfg = EngineConfig::default();
    cfg.l3_dir = dir.clone();
    cfg.l3_capacity_bytes = 1024 * 1024;
    cfg.l3_slab_size_bytes = 1024 * 1024;
    cfg.scheduler_policy = SchedulerPolicy::BoundedLpm;
    cfg.max_wait_turns = 3;
    cfg.cleanup_l3_on_drop = true;

    let engine = KvTierEngine::new(cfg).unwrap();
    let scope = TenantScope::new(1, 0);

    // 低ヒットのリクエスト ID=1 を先に入れ、高ヒット ID=2, 3, 4 を続けて投入
    engine.enqueue_request(SchedulerRequest {
        request_id: 1,
        scope,
        total_tokens: 1024,
        matched_l1_blocks: 0,
        matched_l2_blocks: 0,
        matched_l3_blocks: 1,
        has_state_hit: false,
        estimated_restore_us: 100,
    });
    for id in 2..=6 {
        engine.enqueue_request(SchedulerRequest {
            request_id: id,
            scope,
            total_tokens: 4096,
            matched_l1_blocks: 8,
            matched_l2_blocks: 8,
            matched_l3_blocks: 0,
            has_state_hit: true,
            estimated_restore_us: 20,
        });
    }

    // 最初の 3 ターンは高ヒットが優先され、ID=1 は待機する
    for _ in 0..3 {
        let d = engine.schedule_batch(1);
        assert_eq!(d.len(), 1);
        assert_ne!(d[0].request_id, 1);
        assert!(!d[0].starved_promoted);
    }

    // 4 ターン目で wait_turns >= 3 に達した ID=1 が飢餓防止昇格される！
    let d4 = engine.schedule_batch(1);
    assert_eq!(d4.len(), 1);
    assert_eq!(d4[0].request_id, 1);
    assert!(d4[0].starved_promoted);
    assert_eq!(d4[0].wait_turns, 3);

    drop(engine);
    cleanup_dir(&dir);
}

#[test]
fn test_multithreaded_concurrent_stress_o_direct() {
    let dir = temp_ssd_dir("stress");
    let mut cfg = EngineConfig::default();
    cfg.l3_dir = dir.clone();
    cfg.page_size_bytes = 64 * 1024;
    cfg.l1_capacity_bytes = 1024 * 1024;
    cfg.l2_capacity_bytes = 2 * 1024 * 1024; // 頻繁に L2->L3 Spill と L3->L2 昇格を発生させる
    cfg.staging_pool_bytes = 16 * 1024 * 1024;
    cfg.l3_capacity_bytes = 64 * 1024 * 1024;
    cfg.l3_slab_size_bytes = 32 * 1024 * 1024;
    cfg.l3_queue_depth = 32;
    cfg.l3_ring_count = 4;
    cfg.two_hit_admission = false;
    cfg.enable_crc32 = true;
    cfg.cleanup_l3_on_drop = true;

    let engine = Arc::new(KvTierEngine::new(cfg).unwrap());
    let num_threads = 8usize;
    let ops_per_thread = 60usize;

    let mut handles = Vec::new();
    for tid in 0..num_threads {
        let eng = Arc::clone(&engine);
        handles.push(thread::spawn(move || {
            let scope = TenantScope::new(100 + tid as u64, 0);
            let tokens: Vec<u32> = (0..(ops_per_thread as u32 * 64)).collect();
            let keys = compute_chunk_keys(scope, &tokens, 64);

            for (i, &key) in keys.iter().enumerate() {
                let seed = (tid as u64) * 10000 + i as u64;
                let data = fill_pattern(seed, 64 * 1024);
                let lease = eng.put_page(scope, key, &data, 64, None, i % 4 == 0).unwrap();
                // リース保持中はすぐ取得可能
                let mut out = vec![0u8; 64 * 1024];
                let mut outs = [out.as_mut_slice()];
                let res = eng.get_pages_batch(scope, &[key], &mut outs, None).unwrap();
                assert_ne!(res.tiers[0], TierLevel::None);
                assert_eq!(out, data);
                drop(res);
                drop(lease);

                // 過去のキーを確率的に再参照（L2/L3 両方を叩く）
                if i >= 4 {
                    let prev_idx = i - 4;
                    let prev_seed = (tid as u64) * 10000 + prev_idx as u64;
                    let expected = fill_pattern(prev_seed, 64 * 1024);
                    let mut out_prev = vec![0u8; 64 * 1024];
                    let mut outs_prev = [out_prev.as_mut_slice()];
                    let res_prev = eng
                        .get_pages_batch(scope, &[keys[prev_idx]], &mut outs_prev, None)
                        .unwrap();
                    if res_prev.tiers[0] != TierLevel::None {
                        assert_eq!(out_prev, expected);
                    }
                }
            }
        }));
    }

    for h in handles {
        h.join().unwrap();
    }

    let stats = engine.stats();
    assert_eq!(stats.crc_failures, 0);
    assert_eq!(stats.active_leases, 0);
    assert!(stats.l3_bytes_written > 0);
    assert!(stats.l3_bytes_read > 0);

    drop(engine);
    cleanup_dir(&dir);
}
