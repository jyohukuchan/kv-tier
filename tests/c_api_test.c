#define _POSIX_C_SOURCE 200809L
#include "kv_tier.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void fill_bytes(uint8_t *buf, size_t len, uint64_t seed) {
    uint64_t x = seed ^ 0x9e3779b97f4a7c15ULL;
    for (size_t i = 0; i < len; i++) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        buf[i] = (uint8_t)(x & 0xff);
    }
}

int main(void) {
    kv_tier_config_t cfg;
    kv_tier_config_default(&cfg);

    char l3_dir_buf[512];
    const char *env_dir = getenv("KV_TIER_TEST_DIR");
    const char *tmp_root = (env_dir && env_dir[0] != '\0') ? env_dir : (getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp");
    snprintf(l3_dir_buf, sizeof(l3_dir_buf), "%s/kv_tier_c_api_test_%d", tmp_root, (int)getpid());
    const char *l3_dir = l3_dir_buf;
    cfg.page_size_bytes = 256 * 1024;
    cfg.l1_capacity_bytes = 4 * 1024 * 1024;
    cfg.l2_capacity_bytes = 20 * 1024 * 1024; /* 20 MiB: 16 MiB StateBlob も格納しつつ 256 KiB ページ群で L3 退避を起こす */
    cfg.staging_pool_bytes = 32 * 1024 * 1024;
    cfg.l3_dir = l3_dir;
    cfg.l3_capacity_bytes = 128ULL * 1024 * 1024;
    cfg.l3_slab_size_bytes = 128ULL * 1024 * 1024;
    cfg.l3_queue_depth = 32;
    cfg.two_hit_admission = false;
    cfg.cleanup_l3_on_drop = true;

    kv_tier_handle_t *engine = NULL;
    int32_t rc = kv_tier_create(&cfg, &engine);
    assert(rc == KV_TIER_OK && engine != NULL);

    kv_tier_scope_t scope = { .tenant_id = 100, .shared_namespace = 1 };

    /* 32 チャンク x 64 トークンの連鎖キー生成 (32 x 256 KiB = 8 MiB) */
    enum { NUM_CHUNKS = 32, CHUNK_TOKS = 64, PAGE_BYTES = 256 * 1024 };
    uint32_t tokens[NUM_CHUNKS * CHUNK_TOKS];
    for (uint32_t i = 0; i < NUM_CHUNKS * CHUNK_TOKS; i++) {
        tokens[i] = i + 1000;
    }

    uint8_t keys[NUM_CHUNKS][32];
    for (size_t c = 0; c < NUM_CHUNKS; c++) {
        const uint8_t *parent = (c == 0) ? NULL : keys[c - 1];
        rc = kv_tier_compute_chunk_key(scope, parent, &tokens[c * CHUNK_TOKS], CHUNK_TOKS, keys[c]);
        assert(rc == KV_TIER_OK);
    }

    uint8_t *page_buf = (uint8_t *)malloc(PAGE_BYTES);
    assert(page_buf != NULL);

    /* ページ格納＆即リース解放（先頭ページが L3 へ退避される） */
    double put_total_us = 0.0;
    for (size_t c = 0; c < NUM_CHUNKS; c++) {
        fill_bytes(page_buf, PAGE_BYTES, 5000 + c);
        kv_tier_lease_t *lease = NULL;
        uint64_t t0 = now_ns();
        rc = kv_tier_put_page(engine, scope, keys[c], page_buf, PAGE_BYTES, CHUNK_TOKS, -1, false, &lease);
        uint64_t t1 = now_ns();
        put_total_us += (double)(t1 - t0) / 1000.0;
        assert(rc == KV_TIER_OK && lease != NULL);
        kv_tier_release_lease(lease);
    }

    /* 16 MiB GDN INT8 StateBlob のテスト */
    const size_t state_bytes = 16 * 1024 * 1024;
    uint8_t *state_in = (uint8_t *)malloc(state_bytes);
    uint8_t *state_out = (uint8_t *)malloc(state_bytes);
    assert(state_in != NULL && state_out != NULL);
    fill_bytes(state_in, state_bytes, 99999);

    uint8_t state_key[32];
    rc = kv_tier_compute_state_key(scope, keys[NUM_CHUNKS - 1], 1, state_key);
    assert(rc == KV_TIER_OK);

    kv_tier_lease_t *state_lease = NULL;
    rc = kv_tier_put_state(engine, scope, state_key, state_in, state_bytes, -1, false, &state_lease);
    assert(rc == KV_TIER_OK && state_lease != NULL);
    kv_tier_release_lease(state_lease);

    /* 8 MiB + 16 MiB = 24 MiB > 20 MiB L2 なので先頭ページが L3 へ退避されている */

    /* lookup_prefix 往復レイテンシ計測（1,000 回） */
    kv_tier_prefix_result_t pref_res;
    uint8_t chunk_tiers[NUM_CHUNKS];
    uint64_t lt0 = now_ns();
    for (int iter = 0; iter < 1000; iter++) {
        rc = kv_tier_lookup_prefix(engine, scope, (const uint8_t *)keys, NUM_CHUNKS, true, 1, chunk_tiers, &pref_res);
        assert(rc == KV_TIER_OK);
    }
    uint64_t lt1 = now_ns();
    double lookup_us = ((double)(lt1 - lt0) / 1000.0) / 1000.0;
    assert(pref_res.matched_chunks == NUM_CHUNKS);
    assert(pref_res.has_state_hit);

    /* get_pages_batch で L2 + L3 横断バッチ取得＆整合性検証 */
    uint8_t *out_ptrs[NUM_CHUNKS];
    size_t out_caps[NUM_CHUNKS];
    size_t out_lens[NUM_CHUNKS];
    uint8_t out_tiers[NUM_CHUNKS];
    kv_tier_lease_t *out_leases[NUM_CHUNKS];
    for (size_t c = 0; c < NUM_CHUNKS; c++) {
        out_ptrs[c] = (uint8_t *)malloc(PAGE_BYTES);
        out_caps[c] = PAGE_BYTES;
        out_leases[c] = NULL;
    }

    rc = kv_tier_get_pages_batch(
        engine, scope, (const uint8_t *)keys, NUM_CHUNKS,
        out_ptrs, out_caps, out_lens, out_tiers, 0, out_leases);
    assert(rc == KV_TIER_OK);

    uint8_t *expected_buf = (uint8_t *)malloc(PAGE_BYTES);
    for (size_t c = 0; c < NUM_CHUNKS; c++) {
        assert(out_lens[c] == PAGE_BYTES);
        assert(out_tiers[c] != KV_TIER_NONE);
        fill_bytes(expected_buf, PAGE_BYTES, 5000 + c);
        assert(memcmp(out_ptrs[c], expected_buf, PAGE_BYTES) == 0);
        kv_tier_release_lease(out_leases[c]);
        free(out_ptrs[c]);
    }
    free(expected_buf);

    /* get_state で 16 MiB 状態復元＆整合性検証 */
    size_t got_state_len = 0;
    uint8_t got_state_tier = 0;
    kv_tier_lease_t *got_state_lease = NULL;
    rc = kv_tier_get_state(engine, scope, state_key, state_out, state_bytes, &got_state_len, &got_state_tier, 0, &got_state_lease);
    assert(rc == KV_TIER_OK);
    assert(got_state_len == state_bytes);
    assert(memcmp(state_in, state_out, state_bytes) == 0);
    kv_tier_release_lease(got_state_lease);

    /* schedule_batch 往復レイテンシ計測（1,000 回） */
    double sched_total_us = 0.0;
    for (int iter = 0; iter < 1000; iter++) {
        kv_tier_sched_req_t req = {
            .request_id = (uint64_t)(iter + 1),
            .scope = scope,
            .total_tokens = 2048,
            .matched_l1_blocks = 4,
            .matched_l2_blocks = 4,
            .matched_l3_blocks = 0,
            .has_state_hit = true,
            .estimated_restore_us = 50
        };
        assert(kv_tier_enqueue_request(engine, &req) == KV_TIER_OK);
        kv_tier_sched_decision_t dec;
        size_t out_n = 0;
        uint64_t st0 = now_ns();
        assert(kv_tier_schedule_batch(engine, 1, &dec, &out_n) == KV_TIER_OK);
        uint64_t st1 = now_ns();
        assert(out_n == 1 && dec.request_id == (uint64_t)(iter + 1));
        sched_total_us += (double)(st1 - st0) / 1000.0;
    }

    /* リース取得/解放 FFI レイテンシ計測 */
    uint64_t lease_t0 = now_ns();
    for (int iter = 0; iter < 1000; iter++) {
        kv_tier_lease_t *l = NULL;
        rc = kv_tier_put_page(engine, scope, keys[0], page_buf, PAGE_BYTES, CHUNK_TOKS, -1, false, &l);
        assert(rc == KV_TIER_OK && l != NULL);
        kv_tier_release_lease(l);
    }
    uint64_t lease_t1 = now_ns();
    double put_hit_lease_us = ((double)(lease_t1 - lease_t0) / 1000.0) / 1000.0;

    /* L1 降格 + L2->L3 ドレイン API 検証 */
    kv_tier_lease_t *l1_lease = NULL;
    rc = kv_tier_put_page(engine, scope, keys[0], page_buf, PAGE_BYTES, CHUNK_TOKS, -1, true, &l1_lease);
    assert(rc == KV_TIER_OK && l1_lease != NULL);
    kv_tier_release_lease(l1_lease);
    rc = kv_tier_demote_from_l1(engine, scope, keys[0]);
    assert(rc == KV_TIER_OK);
    size_t drained = 0;
    rc = kv_tier_drain_l2_to_l3(engine, &drained);
    assert(rc == KV_TIER_OK && drained > 0);

    kv_tier_stats_t stats;
    rc = kv_tier_stats(engine, &stats);
    assert(rc == KV_TIER_OK);
    assert(stats.crc_failures == 0);
    assert(stats.active_leases == 0);

    printf("C ABI integration test PASSED!\n");
    printf("  lookup_prefix (%d chunks + state) FFI avg: %.3f us\n", NUM_CHUNKS, lookup_us);
    printf("  schedule_batch (1 req) FFI avg:           %.3f us\n", sched_total_us / 1000.0);
    printf("  put_page(hit)+release_lease FFI avg:      %.3f us\n", put_hit_lease_us);
    printf("  put_page(miss, 256KiB) avg:               %.3f us\n", put_total_us / NUM_CHUNKS);
    printf("  stats: l2_hits=%lu, l3_hits=%lu, l3_written=%lu, l3_read=%lu, crc_failures=%lu\n",
           stats.l2_hits, stats.l3_hits, stats.l3_bytes_written, stats.l3_bytes_read, stats.crc_failures);

    free(page_buf);
    free(state_in);
    free(state_out);
    kv_tier_destroy(engine);
    return 0;
}
