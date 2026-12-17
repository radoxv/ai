# Module Specification — `ai.kvcache`

- **Catalog surface:** `ai.cache` (P2; renamed `kvcache` to avoid `vlib/cache` shadowing)
- **Layer:** 1 (`kvcache/`)
- **Error range:** `150300..150399`
- **Runtime imports:** `ai`, `base.errors`, `collections.slots`, `inspect`, `memory`, `memory.pool`, `tensor`

## Responsibilities

Paged KV cache management, prefix reuse keyed by tenant and model/tokenizer/
quantization digests, generational single-release leases, and bounded eviction
accounting.

## Public API

- `EvictionPolicy` (`.unset`, `.lru`, `.fifo`, `.reject_when_full`)
- `PrefixKey` (`validate() !`, `equals`)
- `KvBlockSpec` (`validate() !`, `equals`, `bytes_per_block() !u64`)
- `KvCacheConfig` (`validate() !`)
- `CacheLease` (`is_valid() bool`, `tenant_id() string`, `block_count() int`, `prefix_hit_blocks() int`)
- `KvCacheStats` (`used_blocks`, `free_blocks`, `pinned_blocks`, `used_bytes`, `hits`, `misses`, `evictions`, `live_leases`)
- `KvCache` (`new_kv_cache`, `is_lease_live`, `lease_block_id_at`, `can_acquire_after_releasing`, `acquire`, `append_tokens`, `release`, `evict_tenant`, `stats`, `destroy`)
- Opt-in block-level radix prefix cache (`kvcache/radix.v`):
  - `RadixPrefixScope` (`validate() !`, `equals`)
  - `RadixPrefixCacheConfig` (`validate() !`)
  - `RadixPrefixMatch` (`matched_blocks`, `matched_tokens`)
  - `RadixLease` (`is_valid() bool`, `tenant_id() string`, `block_count() int`, `prefix_hit_blocks() int`, `published_block_count() int`, `total_tokens() u32`, `destroy()`)
  - `RadixPrefixCacheStats` (`used_blocks`, `free_blocks`, `pinned_blocks`, `published_blocks`, `used_bytes`, `index_bytes`, `hits`, `misses`, `matched_blocks_total`, `requested_blocks_total`, `prefill_tokens_saved`, `evictions`, `live_leases`, `active_tenants`)
  - `RadixPrefixCache` (`new_radix_prefix_cache`, `is_valid`, `is_lease_live`, `lease_block_id_at`, `lookup_prefix`, `lookup_prefix_into`, `acquire`, `publish`, `release`, `evict_tenant`, `stats`, `destroy`)

## Invariants & Ownership

- `PrefixKey` includes `tenant_id`, `model_digest`, `tokenizer_digest`, `quantization`, and `prefix_hash`; cross-tenant or cross-model prefix reuse is strictly impossible.
- `RadixPrefixCache` indexes strictly contiguous complete token blocks (`block_tokens` tokens each) in a flat open-addressed edge table seeded per cache instance (`hash_seed`), with backward-shift deletion and exact token-by-token verification (zero hash-only false hits). Note that `edge_slots` is shared across namespaces within one cache instance (data and eviction remain strictly isolated per tenant, while heavy hash probing shares the flat table); concurrent live leases are bounded by `effective_blocks` (matching `KvCache`).
- `RadixPrefixScope` isolates namespaces by `(tenant_id, model_digest, tokenizer_digest, quantization, block_spec)`. Eviction is strictly tenant-local: a tenant can never hit or evict another tenant's prefix blocks, and only unpinned leaf nodes (`pin_count == 0 && child_count == 0`) are evicted in deterministic `.lru` or `.fifo` order (tie-broken by `block_id` ascending).
- Newly acquired suffix blocks remain private and unpublished until `publish(mut lease)` commits complete blocks; incomplete trailing blocks (`< block_tokens`) are never published. All rejected `acquire`, `publish`, `release`, and `evict_tenant` calls fail closed atomically without mutating live stats, pins, or leases.
- `stats().index_bytes` accounts for the flat token pool, block/edge/namespace/tenant tables, per-tenant eviction heaps, lease slot table, live lease `block_ids` buffers, and owned tenant strings (excluding internal `collections.slots.SlotMap` metadata arrays).
- Block byte size and radix token-pool index calculations use checked arithmetic (`memory.checked_mul_u64`).
- Pinned blocks referenced by active `CacheLease` / `RadixLease` handles are never evicted; if no unpinned blocks remain, `acquire` fails closed (`err_cache_full`) without mutating existing leases.
- `CacheLease` and `RadixLease` are bound to their owning cache store ID and generational slot handle (`collections.slots`), and `RadixLease` additionally verifies a monotonic `u64` lease identity immune to `u32` slot-generation rollover; double release or cross-cache release fails closed (`err_stale_lease` / `err_store_mismatch`). Call `RadixLease.destroy()` idempotently if a `RadixPrefixCache` is destroyed while a lease handle is still held.
