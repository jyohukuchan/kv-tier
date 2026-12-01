#ifndef KV_TIER_H
#define KV_TIER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct kv_tier_handle kv_tier_handle_t;
typedef struct kv_tier_lease kv_tier_lease_t;

typedef enum kv_tier_status {
    KV_TIER_OK = 0,
    KV_TIER_ERR_INVALID_ARG = -1,
    KV_TIER_ERR_NOT_FOUND = -2,
    KV_TIER_ERR_OOM = -3,
    KV_TIER_ERR_IO = -4,
    KV_TIER_ERR_CRC = -5,
    KV_TIER_ERR_DEADLINE = -6,
    KV_TIER_ERR_COST_ABORTED = -7,
    KV_TIER_ERR_INTERNAL = -8
} kv_tier_status_t;

typedef enum kv_tier_level {
    KV_TIER_NONE = 0,
    KV_TIER_L1_VRAM = 1,
    KV_TIER_L2_RAM = 2,
    KV_TIER_L3_SSD = 3
} kv_tier_level_t;

typedef struct kv_tier_scope {
    uint64_t tenant_id;
    uint64_t shared_namespace;
} kv_tier_scope_t;

typedef struct kv_tier_config {
    size_t page_size_bytes;
    size_t l1_capacity_bytes;
    size_t l2_capacity_bytes;
    size_t staging_pool_bytes;
    uint8_t l2_eviction_policy; /* 0 = SLRU, 1 = CLOCK */
    const char *l3_dir;         /* NULL の場合は既定ディレクトリ */
    uint64_t l3_capacity_bytes;
    uint64_t l3_slab_size_bytes;
    uint32_t l3_queue_depth;
    uint32_t l3_ring_count;
    bool l3_o_direct;
    uint8_t l3_io_backend;      /* 0 = io_uring, 1 = sync pread/pwrite */
    bool two_hit_admission;
    bool enable_crc32;
    uint64_t default_prefetch_deadline_us;
    double assumed_ssd_bandwidth_gbps;
    double recompute_us_per_token;
    bool enable_prefetch_cost_cutoff;
    uint8_t scheduler_policy;   /* 0 = FIFO, 1 = Bounded LPM */
    uint32_t max_wait_turns;
    bool cleanup_l3_on_drop;
} kv_tier_config_t;

typedef struct kv_tier_prefix_result {
    size_t matched_chunks;
    size_t l1_chunks;
    size_t l2_chunks;
    size_t l3_chunks;
    bool has_state_hit;
    uint8_t state_tier;
    uint8_t state_key[32];
} kv_tier_prefix_result_t;

typedef struct kv_tier_sched_req {
    uint64_t request_id;
    kv_tier_scope_t scope;
    uint32_t total_tokens;
    uint32_t matched_l1_blocks;
    uint32_t matched_l2_blocks;
    uint32_t matched_l3_blocks;
    bool has_state_hit;
    uint64_t estimated_restore_us;
} kv_tier_sched_req_t;

typedef struct kv_tier_sched_decision {
    uint64_t request_id;
    uint32_t wait_turns;
    bool starved_promoted;
    uint64_t affinity_score;
} kv_tier_sched_decision_t;

typedef struct kv_tier_stats {
    uint64_t l1_hits;
    uint64_t l2_hits;
    uint64_t l3_hits;
    uint64_t misses;
    uint64_t l1_entries;
    uint64_t l2_entries;
    uint64_t l3_entries;
    uint64_t l1_bytes_used;
    uint64_t l2_bytes_used;
    uint64_t l3_bytes_used;
    uint64_t l3_bytes_written;
    uint64_t l3_bytes_read;
    uint64_t lazy_spills;
    uint64_t two_hit_skipped_spills;
    uint64_t l2_evictions;
    uint64_t l3_evictions;
    uint64_t prefetch_aborted_deadline;
    uint64_t prefetch_aborted_cost;
    uint64_t crc_failures;
    uint64_t active_leases;
} kv_tier_stats_t;

void kv_tier_config_default(kv_tier_config_t *out_cfg);

int32_t kv_tier_create(const kv_tier_config_t *cfg, kv_tier_handle_t **out_handle);
void kv_tier_destroy(kv_tier_handle_t *handle);

int32_t kv_tier_compute_chunk_key(
    kv_tier_scope_t scope,
    const uint8_t *parent_key_or_null,
    const uint32_t *tokens,
    size_t token_len,
    uint8_t out_key[32]);

int32_t kv_tier_compute_state_key(
    kv_tier_scope_t scope,
    const uint8_t prefix_key[32],
    uint64_t state_tag,
    uint8_t out_key[32]);

int32_t kv_tier_lookup_prefix(
    kv_tier_handle_t *handle,
    kv_tier_scope_t scope,
    const uint8_t *chunk_keys_32,
    size_t num_chunks,
    bool check_state,
    uint64_t state_tag,
    uint8_t *out_chunk_tiers_or_null,
    kv_tier_prefix_result_t *out_result);

int32_t kv_tier_put_page(
    kv_tier_handle_t *handle,
    kv_tier_scope_t scope,
    const uint8_t key[32],
    const uint8_t *data,
    size_t data_len,
    uint32_t token_count,
    int32_t pin_slot,
    bool promote_to_l1,
    kv_tier_lease_t **out_lease);

int32_t kv_tier_get_pages_batch(
    kv_tier_handle_t *handle,
    kv_tier_scope_t scope,
    const uint8_t *keys_32,
    size_t count,
    uint8_t **out_ptrs,
    const size_t *out_caps,
    size_t *out_lens,
    uint8_t *out_tiers,
    uint64_t deadline_us,
    kv_tier_lease_t **out_leases);

int32_t kv_tier_put_state(
    kv_tier_handle_t *handle,
    kv_tier_scope_t scope,
    const uint8_t key[32],
    const uint8_t *data,
    size_t data_len,
    int32_t pin_slot,
    bool promote_to_l1,
    kv_tier_lease_t **out_lease);

int32_t kv_tier_get_state(
    kv_tier_handle_t *handle,
    kv_tier_scope_t scope,
    const uint8_t key[32],
    uint8_t *out_buf,
    size_t out_cap,
    size_t *out_len,
    uint8_t *out_tier,
    uint64_t deadline_us,
    kv_tier_lease_t **out_lease);

int32_t kv_tier_pin_block(
    kv_tier_handle_t *handle,
    kv_tier_scope_t scope,
    const uint8_t key[32],
    uint8_t pin_slot);

int32_t kv_tier_unpin_block(
    kv_tier_handle_t *handle,
    kv_tier_scope_t scope,
    const uint8_t key[32],
    uint8_t pin_slot);

int32_t kv_tier_enqueue_request(
    kv_tier_handle_t *handle,
    const kv_tier_sched_req_t *req);

int32_t kv_tier_schedule_batch(
    kv_tier_handle_t *handle,
    size_t max_batch,
    kv_tier_sched_decision_t *out_decisions,
    size_t *out_count);

void kv_tier_release_lease(kv_tier_lease_t *lease);

int32_t kv_tier_demote_from_l1(
    kv_tier_handle_t *handle,
    kv_tier_scope_t scope,
    const uint8_t key[32]);

int32_t kv_tier_drain_l2_to_l3(
    kv_tier_handle_t *handle,
    size_t *out_drained);

int32_t kv_tier_stats(kv_tier_handle_t *handle, kv_tier_stats_t *out_stats);

#ifdef __cplusplus
}
#endif

#endif /* KV_TIER_H */
