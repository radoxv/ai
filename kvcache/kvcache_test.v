module kvcache

import ai
import base.errors

fn make_prefix_key(tenant string, model_name string, tok_name string, prefix_str string, prefix_tokens u32) PrefixKey {
	return PrefixKey{
		tenant_id:        tenant
		model_digest:     ai.digest_str(model_name)
		tokenizer_digest: ai.digest_str(tok_name)
		quantization:     .fp16
		prefix_hash:      ai.digest_str(prefix_str)
		prefix_tokens:    prefix_tokens
	}
}

fn make_kv_cfg(max_blocks int, eviction EvictionPolicy) KvCacheConfig {
	spec := KvBlockSpec{
		block_tokens: 16
		num_layers:   2
		num_kv_heads: 2
		head_dim:     8
		dtype:        .i16
	}
	bbytes := spec.bytes_per_block() or { u64(128) }
	return KvCacheConfig{
		block_spec:      spec
		max_blocks:      max_blocks
		max_total_bytes: u64(max_blocks) * bbytes
		eviction:        eviction
		max_tenants:     4
	}
}

fn test_zero_config_and_block_overflow() {
	zero_cfg := KvCacheConfig{}
	if _ := zero_cfg.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}

	overflow_spec := KvBlockSpec{
		block_tokens: max_u32
		num_layers:   max_u32
		num_kv_heads: max_u32
		head_dim:     max_u32
		dtype:        .f64
	}
	if _ := overflow_spec.bytes_per_block() {
		assert false
	} else {
		assert errors.code_of(err) == err_overflow
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}
}

fn test_prefix_reuse_and_tenant_model_isolation() {
	mut cache := new_kv_cache(make_kv_cfg(4, .lru)) or {
		errors.destroy_error(err)
		assert false
		return
	}
	defer {
		cache.destroy()
	}

	k_t1 := make_prefix_key('tenant-a', 'model-1', 'tok-1', 'sys-prompt', 16)
	mut l1 := cache.acquire(k_t1, 32) or {
		errors.destroy_error(err)
		assert false
		return
	}
	assert l1.is_valid()
	assert l1.block_count() == 2
	assert l1.prefix_hit_blocks() == 0
	cache.release(mut l1) or {
		errors.destroy_error(err)
		assert false
	}
	assert !l1.is_valid()

	// Same tenant + model + prefix reuses 1 prefix block.
	mut l2 := cache.acquire(k_t1, 32) or {
		errors.destroy_error(err)
		assert false
		return
	}
	assert l2.prefix_hit_blocks() == 1
	cache.release(mut l2) or {
		errors.destroy_error(err)
		assert false
	}

	// Different tenant with identical model/prefix NEVER shares prefix.
	k_t2 := make_prefix_key('tenant-b', 'model-1', 'tok-1', 'sys-prompt', 16)
	mut l3 := cache.acquire(k_t2, 16) or {
		errors.destroy_error(err)
		assert false
		return
	}
	assert l3.prefix_hit_blocks() == 0
	cache.release(mut l3) or {
		errors.destroy_error(err)
		assert false
	}

	// Same tenant but different model_digest NEVER shares prefix.
	k_m2 := make_prefix_key('tenant-a', 'model-2', 'tok-1', 'sys-prompt', 16)
	mut l4 := cache.acquire(k_m2, 16) or {
		errors.destroy_error(err)
		assert false
		return
	}
	assert l4.prefix_hit_blocks() == 0
	cache.release(mut l4) or {
		errors.destroy_error(err)
		assert false
	}
}

fn test_pinned_non_eviction_double_release_and_cross_store_release() {
	mut c1 := new_kv_cache(make_kv_cfg(2, .lru)) or {
		errors.destroy_error(err)
		assert false
		return
	}
	defer {
		c1.destroy()
	}
	mut c2 := new_kv_cache(make_kv_cfg(2, .lru)) or {
		errors.destroy_error(err)
		assert false
		return
	}
	defer {
		c2.destroy()
	}

	k1 := make_prefix_key('t1', 'm1', 'tok1', 'p1', 16)
	mut l1 := c1.acquire(k1, 32) or {
		errors.destroy_error(err)
		assert false
		return
	}

	// Cache is full and all 2 blocks are pinned -> reject with err_cache_full.
	k2 := make_prefix_key('t2', 'm1', 'tok1', 'p2', 16)
	if _ := c1.acquire(k2, 16) {
		assert false
	} else {
		assert errors.code_of(err) == err_cache_full
		assert errors.category_of(err) == .limit_exceeded
		errors.destroy_error(err)
	}
	assert c1.stats().pinned_blocks == 2

	// Cross-cache release fails closed with err_store_mismatch.
	if _ := c2.release(mut l1) {
		assert false
	} else {
		assert errors.code_of(err) == err_store_mismatch
		assert errors.category_of(err) == .conflict
		errors.destroy_error(err)
	}

	c1.release(mut l1) or {
		errors.destroy_error(err)
		assert false
	}
	// Double release fails closed with err_stale_lease.
	if _ := c1.release(mut l1) {
		assert false
	} else {
		assert errors.code_of(err) == err_stale_lease
		assert errors.category_of(err) == .conflict
		errors.destroy_error(err)
	}
}

fn test_lru_eviction_conservation_and_append_tokens() {
	mut c := new_kv_cache(make_kv_cfg(2, .lru)) or {
		errors.destroy_error(err)
		assert false
		return
	}
	defer {
		c.destroy()
	}

	k1 := make_prefix_key('t1', 'm1', 'tok1', 'p1', 16)
	mut l1 := c.acquire(k1, 16) or {
		errors.destroy_error(err)
		assert false
		return
	}
	c.release(mut l1) or {
		errors.destroy_error(err)
		assert false
	}

	k2 := make_prefix_key('t2', 'm1', 'tok1', 'p2', 16)
	mut l2 := c.acquire(k2, 16) or {
		errors.destroy_error(err)
		assert false
		return
	}
	c.release(mut l2) or {
		errors.destroy_error(err)
		assert false
	}

	// Both blocks occupied & unpinned. Acquiring k3 must evict 1 (LRU = k1).
	k3 := make_prefix_key('t3', 'm1', 'tok1', 'p3', 16)
	mut l3 := c.acquire(k3, 16) or {
		errors.destroy_error(err)
		assert false
		return
	}
	st := c.stats()
	assert st.evictions == 1
	assert st.used_blocks + st.free_blocks == 2
	// Append 16 more tokens -> uses the remaining unpinned block.
	extra := c.append_tokens(mut l3, 16) or {
		errors.destroy_error(err)
		assert false
		return
	}
	assert extra == 1
	assert l3.block_count() == 2
	c.release(mut l3) or {
		errors.destroy_error(err)
		assert false
	}
}

fn test_reject_when_full_non_wedging_byte_cap_and_max_tenants() {
	// 1. .reject_when_full acquire/release 5 cycles with max_blocks = 2 succeeds cleanly.
	mut cr := new_kv_cache(make_kv_cfg(2, .reject_when_full)) or {
		errors.destroy_error(err)
		assert false
		return
	}
	defer {
		cr.destroy()
	}
	kr := make_prefix_key('t1', 'm1', 'tok1', 'p1', 16)
	for _ in 0 .. 5 {
		mut lr := cr.acquire(kr, 32) or {
			errors.destroy_error(err)
			assert false
			return
		}
		assert lr.block_count() == 2
		cr.release(mut lr) or {
			errors.destroy_error(err)
			assert false
		}
	}
	assert cr.stats().used_blocks == 0
	assert cr.stats().free_blocks == 2

	// 2. max_total_bytes = 2 * block_bytes with max_blocks = 8 rejects a 3rd block.
	spec := KvBlockSpec{
		block_tokens: 16
		num_layers:   2
		num_kv_heads: 2
		head_dim:     8
		dtype:        .i16
	}
	bbytes := spec.bytes_per_block() or { u64(128) }
	mut cb := new_kv_cache(KvCacheConfig{
		block_spec:      spec
		max_blocks:      8
		max_total_bytes: 2 * bbytes
		eviction:        .lru
		max_tenants:     4
	}) or {
		errors.destroy_error(err)
		assert false
		return
	}
	defer {
		cb.destroy()
	}
	assert cb.stats().free_blocks == 2
	mut lb1 := cb.acquire(make_prefix_key('t1', 'm1', 'tok1', 'p1', 16), 32) or {
		errors.destroy_error(err)
		assert false
		return
	}
	assert cb.stats().used_bytes <= 2 * bbytes
	if _ := cb.acquire(make_prefix_key('t2', 'm1', 'tok1', 'p2', 16), 16) {
		assert false
	} else {
		assert errors.code_of(err) == err_cache_full
		errors.destroy_error(err)
	}
	assert cb.stats().used_bytes <= 2 * bbytes
	cb.release(mut lb1) or {
		errors.destroy_error(err)
		assert false
	}

	// 3. max_tenants = 2 admits 2 distinct tenants and rejects a 3rd.
	mut ct := new_kv_cache(KvCacheConfig{
		block_spec:      spec
		max_blocks:      8
		max_total_bytes: 8 * bbytes
		eviction:        .lru
		max_tenants:     2
	}) or {
		errors.destroy_error(err)
		assert false
		return
	}
	defer {
		ct.destroy()
	}
	mut lt1 := ct.acquire(make_prefix_key('t1', 'm1', 'tok1', 'p1', 16), 16) or {
		errors.destroy_error(err)
		assert false
		return
	}
	mut lt2 := ct.acquire(make_prefix_key('t2', 'm1', 'tok1', 'p2', 16), 16) or {
		errors.destroy_error(err)
		assert false
		return
	}
	if _ := ct.acquire(make_prefix_key('t3', 'm1', 'tok1', 'p3', 16), 16) {
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		assert errors.category_of(err) == .limit_exceeded
		errors.destroy_error(err)
	}
	ct.release(mut lt1) or {
		errors.destroy_error(err)
		assert false
	}
	ct.release(mut lt2) or {
		errors.destroy_error(err)
		assert false
	}
}

fn test_can_acquire_after_releasing_parity_across_policies_pins_tenants_and_prefixes() {
	spec := KvBlockSpec{
		block_tokens: 16
		num_layers:   2
		num_kv_heads: 2
		head_dim:     8
		dtype:        .i16
	}
	bbytes := spec.bytes_per_block() or {
		errors.destroy_error(err)
		assert false
		return
	}

	// 1. Shared prefix block pinned by active lease + victim: releasing victim keeps block pinned.
	//    2-block cache (.lru): lease1 and victim both share 1 prefix block (pin_count=2),
	//    and lease1 holds 1 extra private block (total 2 blocks used).
	//    Releasing victim frees 0 blocks, so an unrelated 1-block request CANNOT fit!
	mut c_shared := new_kv_cache(KvCacheConfig{
		block_spec:      spec
		max_blocks:      2
		max_total_bytes: 2 * bbytes
		eviction:        .lru
		max_tenants:     4
	}) or {
		errors.destroy_error(err)
		assert false
		return
	}
	defer {
		c_shared.destroy()
	}
	shared_pfx := make_prefix_key('t1', 'm1', 'tok1', 'shared-p', 16)
	mut l_keep := c_shared.acquire(shared_pfx, 32) or {
		errors.destroy_error(err)
		assert false
		return
	}
	mut l_victim := c_shared.acquire(shared_pfx, 16) or {
		errors.destroy_error(err)
		assert false
		return
	}
	assert l_victim.prefix_hit_blocks() == 1
	st_before := c_shared.stats()
	other_key := make_prefix_key('t2', 'm1', 'tok1', 'other-p', 0)
	assert !c_shared.can_acquire_after_releasing(l_victim, other_key, 16)
	// Same shared prefix CAN fit (reuses the already-pinned prefix block, extra_needed == 0).
	assert c_shared.can_acquire_after_releasing(l_victim, shared_pfx, 16)
	// Preflight must not mutate stats or lease liveness.
	st_after := c_shared.stats()
	assert st_after == st_before
	assert c_shared.is_lease_live(l_keep)
	assert c_shared.is_lease_live(l_victim)
	// Verify real outcome matches preflight: after releasing l_victim, other_key fails and shared_pfx succeeds.
	c_shared.release(mut l_victim) or {
		errors.destroy_error(err)
		assert false
	}
	if _ := c_shared.acquire(other_key, 16) {
		assert false
	} else {
		assert errors.code_of(err) == err_cache_full
		errors.destroy_error(err)
	}
	mut l_reuse := c_shared.acquire(shared_pfx, 16) or {
		errors.destroy_error(err)
		assert false
		return
	}
	c_shared.release(mut l_reuse) or {
		errors.destroy_error(err)
		assert false
	}
	c_shared.release(mut l_keep) or {
		errors.destroy_error(err)
		assert false
	}

	// 2. Tenant ceiling with retained prefix (.lru) vs freed block (.reject_when_full):
	//    max_tenants = 1, max_blocks = 2.
	//    Under .lru: victim with prefix_tokens=16 leaves a cached prefix block for t1 on release,
	//    so t1 remains an active tenant and t2 MUST be rejected!
	mut c_ten_lru := new_kv_cache(KvCacheConfig{
		block_spec:      spec
		max_blocks:      2
		max_total_bytes: 2 * bbytes
		eviction:        .lru
		max_tenants:     1
	}) or {
		errors.destroy_error(err)
		assert false
		return
	}
	defer {
		c_ten_lru.destroy()
	}
	mut lt_lru := c_ten_lru.acquire(make_prefix_key('t1', 'm1', 'tok1', 'p1', 16), 16) or {
		errors.destroy_error(err)
		assert false
		return
	}
	t2_key := make_prefix_key('t2', 'm1', 'tok1', 'p2', 0)
	assert !c_ten_lru.can_acquire_after_releasing(lt_lru, t2_key, 16)
	c_ten_lru.release(mut lt_lru) or {
		errors.destroy_error(err)
		assert false
	}
	if _ := c_ten_lru.acquire(t2_key, 16) {
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}

	//    Under .reject_when_full: releasing victim frees its prefix block immediately,
	//    so t1 is no longer active and t2 CAN acquire all 2 blocks!
	mut c_ten_rej := new_kv_cache(KvCacheConfig{
		block_spec:      spec
		max_blocks:      2
		max_total_bytes: 2 * bbytes
		eviction:        .reject_when_full
		max_tenants:     1
	}) or {
		errors.destroy_error(err)
		assert false
		return
	}
	defer {
		c_ten_rej.destroy()
	}
	mut lt_rej := c_ten_rej.acquire(make_prefix_key('t1', 'm1', 'tok1', 'p1', 16), 16) or {
		errors.destroy_error(err)
		assert false
		return
	}
	assert c_ten_rej.can_acquire_after_releasing(lt_rej, t2_key, 32)
	c_ten_rej.release(mut lt_rej) or {
		errors.destroy_error(err)
		assert false
	}
	mut lt_t2 := c_ten_rej.acquire(t2_key, 32) or {
		errors.destroy_error(err)
		assert false
		return
	}
	c_ten_rej.release(mut lt_t2) or {
		errors.destroy_error(err)
		assert false
	}
}
