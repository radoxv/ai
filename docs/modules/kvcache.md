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
- `KvBlockSpec` (`validate() !`, `bytes_per_block() !u64`)
- `KvCacheConfig` (`validate() !`)
- `CacheLease` (`is_valid() bool`, `tenant_id() string`, `block_count() int`, `prefix_hit_blocks() int`)
- `KvCacheStats` (`used_blocks`, `free_blocks`, `used_bytes`, `hits`, `misses`, `evictions`, `live_leases`)
- `KvCache` (`new_kv_cache`, `is_lease_live`, `lease_block_id_at`, `acquire`, `append_tokens`, `release`, `evict_tenant`, `stats`, `destroy`)

## Invariants & Ownership

- `PrefixKey` includes `tenant_id`, `model_digest`, `tokenizer_digest`, `quantization`, and `prefix_hash`; cross-tenant or cross-model prefix reuse is strictly impossible.
- Block byte size calculations use checked multiplication (`memory.checked_mul_u64`).
- Pinned blocks referenced by active `CacheLease`s are never evicted; if no unpinned blocks remain, `acquire` fails closed (`err_cache_full`) without mutating existing leases.
- `CacheLease` is bound to its owning `KvCache` store ID and generational slot handle (`collections.slots`); double release or cross-cache release fails closed (`err_stale_lease` / `err_store_mismatch`).
