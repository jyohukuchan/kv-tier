# kv-tier

Single-node 3-tier (**L1 VRAM slot / L2 Host RAM / L3 NVMe `io_uring` + `O_DIRECT`**) KV cache and hybrid recurrent state manager in Rust, with a zero-RPC C ABI (`libkv_tier.a` + `include/kv_tier.h`).

単一ノード完結・ゼロ RPC を前提とした、軽量・自己完結 Rust 製 3 階層 KV キャッシュ＆Hybrid 状態管理エンジンです。

---

## Architecture & Key Features

- **Unified Data Model (`src/types.rs`)**
  - **`PageBlob`**: Fixed-size KV page chunks (e.g., 256 KiB for 64-token Oct4 or 1 MiB for BF16).
  - **`StateBlob`**: Arbitrary-length hybrid model state checkpoints (e.g., GDN INT8 recurrent state ~16 MiB, SWA+Conv).
  - **`TenantScope (tenant_id, shared_namespace)`**: Strict tenant isolation baked into every block key.
- **Chained SHA-256 Radix Index & Lease Protection (`src/index.rs`)**
  - $O(1)$-per-chunk chained hashing (`tenant_scope + parent_hash + token_chunk`) for longest-prefix matching across L1, L2, and L3.
  - 8 independent pin slots + RAII `LeaseGuard` / `InflightIoGuard` to prevent UAF and premature eviction during DMA / `io_uring` transfers.
- **Cache-Aware Bounded LPM Scheduler (`src/scheduler.rs`)**
  - `BoundedLpm` prioritizes requests by L1 > L2 > L3 > State affinity score while preventing starvation via `max_wait_turns` promotion (`Fifo` mode also available).
- **L2 Host RAM & 2-Hit Admission (`src/ram_tier.rs`)**
  - `4096B`-aligned Host RAM pool + separate `StagingBufferPool` for zero-copy `O_DIRECT` promotion.
  - **SLRU / CLOCK** eviction paired with **2-Hit Admission Filter & Lazy Spill** to skip one-shot traffic from writing to L3 NVMe and reduce SSD wear.
- **L3 NVMe Slab Store (`src/ssd_tier.rs`)**
  - Pre-allocated slab files (`fallocate`) accessed via Linux `io_uring` (`io-uring`) + `O_DIRECT` (with synchronous `pread`/`pwrite` fallback).
  - Optional CRC32 integrity verification, prefetch deadline enforcement, and SSD-vs-recompute cost cutoff.
- **C ABI (`src/ffi.rs`, `include/kv_tier.h`)**
  - Exports `libkv_tier.a` (`staticlib`) so C/C++ inference runtimes can link directly without IPC or RPC overhead.

---

## Build & Test

```bash
# Rust unit & integration tests
cargo test --release

# Build static library (target/release/libkv_tier.a)
cargo build --release

# Compile & run C ABI integration test
gcc -O2 -Wall -Wextra -Iinclude tests/c_api_test.c target/release/libkv_tier.a -lpthread -ldl -lm -o /tmp/kv_tier_c_api_test
/tmp/kv_tier_c_api_test
```

### Configuration via Environment Variables

- `KV_TIER_L3_DIR`: Default L3 slab directory when `kv_tier_config_t::l3_dir` is `NULL` (defaults to `<temp_dir>/kv-tier`).
- `KV_TIER_TEST_DIR`: Base directory used by `tests/engine_tests.rs` and `tests/c_api_test.c`.
- `KV_TIER_BENCH_DIR`: Base directory used by `examples/kv_tier_bench.rs` (ensure it resides on a filesystem supporting `O_DIRECT`, e.g. ext4/xfs on NVMe).

---

## C ABI Quick Start

```c
#include "kv_tier.h"

kv_tier_config_t cfg;
kv_tier_config_default(&cfg);
cfg.page_size_bytes = 256 * 1024;
cfg.l2_capacity_bytes = 1024ULL * 1024 * 1024;
cfg.l3_dir = "/path/to/nvme/cache";
cfg.l3_capacity_bytes = 4ULL * 1024 * 1024 * 1024;
cfg.cleanup_l3_on_drop = true;

kv_tier_handle_t *engine = NULL;
if (kv_tier_create(&cfg, &engine) == KV_TIER_OK) {
    // Compute chained keys, lookup_prefix, put_page / get_pages_batch, put_state / get_state
    kv_tier_destroy(engine);
}
```

Link your C/C++ binary with:
```bash
target/release/libkv_tier.a -lpthread -ldl -lm
```

---

## Benchmark

Run the included benchmark suite (raw 4 GiB `io_uring` + `O_DIRECT` slab I/O, 32K hybrid context restore, and 3,000-user mixed workload simulation):

```bash
KV_TIER_BENCH_DIR=/path/to/nvme/bench cargo run --release --example kv_tier_bench
```

---

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
