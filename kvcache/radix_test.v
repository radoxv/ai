module kvcache

import ai
import base.errors

fn make_radix_spec(block_tokens u32) KvBlockSpec {
	return KvBlockSpec{
		block_tokens: block_tokens
		num_layers:   2
		num_kv_heads: 2
		head_dim:     8
		dtype:        .i16
	}
}

fn make_radix_scope(tenant string, model string, tok string, quant ai.QuantizationKind, spec KvBlockSpec) RadixPrefixScope {
	return RadixPrefixScope{
		tenant_id:        tenant
		model_digest:     ai.digest_str(model)
		tokenizer_digest: ai.digest_str(tok)
		quantization:     quant
		block_spec:       spec
	}
}

fn make_radix_cfg(block_tokens u32, max_blocks int, per_tenant int, max_tenants int, ev EvictionPolicy) RadixPrefixCacheConfig {
	spec := make_radix_spec(block_tokens)
	bbytes := spec.bytes_per_block() or { u64(128) }
	return RadixPrefixCacheConfig{
		block_spec:            spec
		max_blocks:            max_blocks
		max_blocks_per_tenant: per_tenant
		max_total_bytes:       u64(max_blocks) * bbytes
		eviction:              ev
		max_tenants:           max_tenants
	}
}

fn make_token_blocks(block_tokens int, block_seeds []u32, tail_len int) []u32 {
	total := block_seeds.len * block_tokens + tail_len
	mut out := []u32{len: total, cap: total}
	for bi := 0; bi < block_seeds.len; bi++ {
		seed := block_seeds[bi]
		for j := 0; j < block_tokens; j++ {
			out[bi * block_tokens + j] = seed * u32(1000) + u32(j + 1)
		}
	}
	for j := 0; j < tail_len; j++ {
		out[block_seeds.len * block_tokens + j] = u32(999_000 + j)
	}
	return out
}

fn stats_equal(a RadixPrefixCacheStats, b RadixPrefixCacheStats) bool {
	return a.used_blocks == b.used_blocks && a.free_blocks == b.free_blocks
		&& a.pinned_blocks == b.pinned_blocks && a.published_blocks == b.published_blocks
		&& a.used_bytes == b.used_bytes && a.hits == b.hits && a.misses == b.misses
		&& a.matched_blocks_total == b.matched_blocks_total
		&& a.requested_blocks_total == b.requested_blocks_total
		&& a.prefill_tokens_saved == b.prefill_tokens_saved && a.evictions == b.evictions
		&& a.live_leases == b.live_leases && a.active_tenants == b.active_tenants
}

fn test_radix_config_and_scope_fail_closed() {
	// Zero config fails closed.
	zero_cfg := RadixPrefixCacheConfig{}
	if _ := zero_cfg.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}

	// max_blocks_per_tenant > effective_blocks fails closed.
	bad_quota := make_radix_cfg(16, 4, 5, 2, .lru)
	if _ := bad_quota.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		errors.destroy_error(err)
	}

	// Unset eviction policy fails closed.
	bad_ev := make_radix_cfg(16, 4, 2, 2, .unset)
	if _ := bad_ev.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		errors.destroy_error(err)
	}

	// Block geometry overflow fails closed with err_overflow.
	ov_spec := KvBlockSpec{
		block_tokens: max_u32
		num_layers:   max_u32
		num_kv_heads: max_u32
		head_dim:     max_u32
		dtype:        .f64
	}
	ov_cfg := RadixPrefixCacheConfig{
		block_spec:            ov_spec
		max_blocks:            4
		max_blocks_per_tenant: 2
		max_total_bytes:       max_u64
		eviction:              .lru
		max_tenants:           2
	}
	if _ := ov_cfg.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_overflow
		errors.destroy_error(err)
	}

	// Token pool overflow fails closed with err_overflow.
	huge_blocks_cfg := RadixPrefixCacheConfig{
		block_spec:            make_radix_spec(16)
		max_blocks:            max_radix_blocks + 1
		max_blocks_per_tenant: 16
		max_total_bytes:       max_u64
		eviction:              .lru
		max_tenants:           2
	}
	if _ := huge_blocks_cfg.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_overflow
		errors.destroy_error(err)
	}

	// Invalid scope and block_spec mismatch fail closed.
	mut c := new_radix_prefix_cache(make_radix_cfg(16, 8, 4, 2, .lru)) or {
		errors.destroy_error(err)
		assert false
		return
	}
	defer {
		c.destroy()
		c.destroy()
	}
	assert c.is_valid()

	toks := [u32(1), 2, 3]
	defer {
		unsafe { toks.free() }
	}
	if _ := c.lookup_prefix(RadixPrefixScope{}, toks) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_key
		errors.destroy_error(err)
	}

	wrong_spec := KvBlockSpec{
		block_tokens: 16
		num_layers:   2
		num_kv_heads: 2
		head_dim:     16
		dtype:        .i16
	}
	wrong_scope := make_radix_scope('t1', 'm1', 'tok1', .fp16, wrong_spec)
	if _ := c.acquire(wrong_scope, toks) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_key
		errors.destroy_error(err)
	}

	// Empty tokens fails closed.
	good_scope := make_radix_scope('t1', 'm1', 'tok1', .fp16, make_radix_spec(16))
	if _ := c.acquire(good_scope, []u32{}) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_input
		errors.destroy_error(err)
	}

	// Uninitialized cache fails closed.
	mut uninit := RadixPrefixCache{}
	assert !uninit.is_valid()
	if _ := uninit.acquire(good_scope, toks) {
		assert false
	} else {
		assert errors.code_of(err) == err_uninitialized
		errors.destroy_error(err)
	}
	uninit.destroy()
}

fn test_radix_contiguous_prefix_unpublished_incomplete_and_concurrent_publish() ! {
	spec := make_radix_spec(4)
	mut c := new_radix_prefix_cache(make_radix_cfg(4, 16, 16, 4, .lru))!
	defer {
		c.destroy()
		c.destroy()
	}
	scope := make_radix_scope('tenant-a', 'model-1', 'tok-1', .fp16, spec)

	// 3 complete blocks (seeds 10, 20, 30) + 2 incomplete tail tokens = 14 tokens -> 4 physical blocks.
	seeds_a := [u32(10), 20, 30]
	defer {
		unsafe { seeds_a.free() }
	}
	toks_a := make_token_blocks(4, seeds_a, 2)
	defer {
		unsafe { toks_a.free() }
	}

	// Acquire without publishing: invisible to lookup and concurrent acquire; reclaimed on release.
	mut l_unpub := c.acquire(scope, toks_a)!
	assert l_unpub.is_valid()
	assert c.is_lease_live(l_unpub)
	assert l_unpub.block_count() == 4
	assert l_unpub.prefix_hit_blocks() == 0
	assert l_unpub.published_block_count() == 0
	assert l_unpub.total_tokens() == 14
	m_before := c.lookup_prefix(scope, toks_a)!
	assert m_before.matched_blocks == 0 && m_before.matched_tokens == 0
	c.release(mut l_unpub)!
	assert !l_unpub.is_valid()
	assert c.stats().used_blocks == 0
	assert c.stats().published_blocks == 0
	assert c.stats().active_tenants == 0

	// Acquire + publish: only the 3 complete blocks are published; incomplete 4th block stays private.
	mut l1 := c.acquire(scope, toks_a)!
	pub1 := c.publish(mut l1)!
	assert pub1 == 3
	assert l1.published_block_count() == 3
	// Idempotent second publish returns 0.
	assert c.publish(mut l1)! == 0

	b0 := c.lease_block_id_at(l1, 0)!
	b1 := c.lease_block_id_at(l1, 1)!
	b2 := c.lease_block_id_at(l1, 2)!
	assert c.stats().published_blocks == 3

	// lookup_prefix_into returns exact physical block IDs and fails closed on undersized buffer without mutation.
	mut tiny_buf := [99, 99]
	defer {
		unsafe { tiny_buf.free() }
	}
	if _ := c.lookup_prefix_into(scope, toks_a, mut tiny_buf) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_input
		errors.destroy_error(err)
	}
	assert tiny_buf[0] == 99 && tiny_buf[1] == 99

	mut out_buf := [0, 0, 0, 0]
	defer {
		unsafe { out_buf.free() }
	}
	m_after := c.lookup_prefix_into(scope, toks_a, mut out_buf)!
	assert m_after.matched_blocks == 3 && m_after.matched_tokens == 12
	assert out_buf[0] == b0 && out_buf[1] == b1 && out_buf[2] == b2

	// Strict contiguity: [10, 99, 30] matches ONLY block 0 (never skips mismatch at block 1 to match 30).
	seeds_gap := [u32(10), 99, 30]
	defer {
		unsafe { seeds_gap.free() }
	}
	toks_gap := make_token_blocks(4, seeds_gap, 0)
	defer {
		unsafe { toks_gap.free() }
	}
	m_gap := c.lookup_prefix_into(scope, toks_gap, mut out_buf)!
	assert m_gap.matched_blocks == 1 && m_gap.matched_tokens == 4
	assert out_buf[0] == b0

	// Branching prefix: [10, 20, 40] reuses b0, b1 and publishes 40 under b1.
	seeds_branch := [u32(10), 20, 40]
	defer {
		unsafe { seeds_branch.free() }
	}
	toks_branch := make_token_blocks(4, seeds_branch, 0)
	defer {
		unsafe { toks_branch.free() }
	}
	mut l_br := c.acquire(scope, toks_branch)!
	assert l_br.prefix_hit_blocks() == 2
	assert c.lease_block_id_at(l_br, 0)! == b0
	assert c.lease_block_id_at(l_br, 1)! == b1
	assert c.publish(mut l_br)! == 1
	b_br2 := c.lease_block_id_at(l_br, 2)!
	assert b_br2 != b2
	c.release(mut l_br)!
	c.release(mut l1)!
	// Incomplete 4th block of l1 was reclaimed; 4 published blocks (10, 20, 30, 40) remain cached.
	assert c.stats().used_blocks == 4
	assert c.stats().published_blocks == 4
	assert c.stats().pinned_blocks == 0

	// Concurrent duplicate publish: two leases acquire [10, 20, 50, 60] before either publishes.
	seeds_dup := [u32(10), 20, 50, 60]
	defer {
		unsafe { seeds_dup.free() }
	}
	toks_dup := make_token_blocks(4, seeds_dup, 0)
	defer {
		unsafe { toks_dup.free() }
	}
	mut l_dup1 := c.acquire(scope, toks_dup)!
	mut l_dup2 := c.acquire(scope, toks_dup)!
	assert l_dup1.prefix_hit_blocks() == 2 && l_dup2.prefix_hit_blocks() == 2
	dup2_b2 := c.lease_block_id_at(l_dup2, 2)!
	dup2_b3 := c.lease_block_id_at(l_dup2, 3)!
	assert c.publish(mut l_dup1)! == 2
	assert c.publish(mut l_dup2)! == 0
	// l_dup2 block IDs stay immutable; releasing l_dup2 frees its private duplicates cleanly.
	assert c.lease_block_id_at(l_dup2, 2)! == dup2_b2
	assert c.lease_block_id_at(l_dup2, 3)! == dup2_b3
	c.release(mut l_dup2)!
	c.release(mut l_dup1)!
	assert c.stats().published_blocks == 6
	assert c.stats().used_blocks == 6
	assert c.stats().pinned_blocks == 0
}

fn test_radix_strict_multi_tenant_namespace_and_eviction_isolation() ! {
	spec := make_radix_spec(4)
	// Global capacity = 4 blocks, per-tenant cap = 4, 2 tenants -> Tenant B must NEVER hit or evict Tenant A!
	mut c := new_radix_prefix_cache(make_radix_cfg(4, 4, 4, 2, .lru))!
	defer {
		c.destroy()
	}
	scope_a := make_radix_scope('tenant-a', 'model-1', 'tok-1', .fp16, spec)
	scope_b := make_radix_scope('tenant-b', 'model-1', 'tok-1', .fp16, spec)
	scope_a_m2 := make_radix_scope('tenant-a', 'model-2', 'tok-1', .fp16, spec)
	scope_a_tok2 := make_radix_scope('tenant-a', 'model-1', 'tok-2', .fp16, spec)
	scope_a_bf16 := make_radix_scope('tenant-a', 'model-1', 'tok-1', .bf16, spec)

	seeds4 := [u32(1), 2, 3, 4]
	defer {
		unsafe { seeds4.free() }
	}
	toks4 := make_token_blocks(4, seeds4, 0)
	defer {
		unsafe { toks4.free() }
	}
	mut la := c.acquire(scope_a, toks4)!
	assert c.publish(mut la)! == 4
	c.release(mut la)!
	assert c.stats().used_blocks == 4 && c.stats().pinned_blocks == 0

	// Cross-tenant, cross-model, cross-tokenizer, cross-quantization lookups ALL miss (0 hits).
	assert (c.lookup_prefix(scope_b, toks4)!).matched_blocks == 0
	assert (c.lookup_prefix(scope_a_m2, toks4)!).matched_blocks == 0
	assert (c.lookup_prefix(scope_a_tok2, toks4)!).matched_blocks == 0
	assert (c.lookup_prefix(scope_a_bf16, toks4)!).matched_blocks == 0

	// Tenant B attempts to acquire 1 block while Tenant A holds 4 UNPINNED blocks.
	// Tenant B MUST fail closed with err_cache_full without evicting ANY block of Tenant A!
	seeds1 := [u32(9)]
	defer {
		unsafe { seeds1.free() }
	}
	toks1 := make_token_blocks(4, seeds1, 0)
	defer {
		unsafe { toks1.free() }
	}
	snap := c.stats()
	if _ := c.acquire(scope_b, toks1) {
		assert false
	} else {
		assert errors.code_of(err) == err_cache_full
		assert errors.category_of(err) == .limit_exceeded
		errors.destroy_error(err)
	}
	assert stats_equal(c.stats(), snap)
	assert (c.lookup_prefix(scope_a, toks4)!).matched_blocks == 4

	// Same tenant with a different model CAN evict its OWN unpinned blocks (same tenant quota).
	mut la_m2 := c.acquire(scope_a_m2, toks1)!
	assert la_m2.prefix_hit_blocks() == 0
	assert c.stats().evictions == 1
	// Only the leaf (block 4) of scope_a was evicted; contiguous prefix [1, 2, 3] remains intact!
	assert (c.lookup_prefix(scope_a, toks4)!).matched_blocks == 3
	c.release(mut la_m2)!

	// Explicit evict_tenant('tenant-a') frees Tenant A's remaining 3 unpinned blocks so Tenant B succeeds.
	evicted_a := c.evict_tenant('tenant-a')!
	assert evicted_a == 3
	assert c.stats().used_blocks == 0 && c.stats().active_tenants == 0
	mut lb := c.acquire(scope_b, toks1)!
	assert lb.tenant_id() == 'tenant-b'
	assert c.publish(mut lb)! == 1
	c.release(mut lb)!
}

fn test_radix_lru_vs_fifo_reject_policy_leases_and_atomic_rollback() ! {
	spec := make_radix_spec(4)
	scope := make_radix_scope('t1', 'm1', 'tok1', .fp16, spec)
	sa := [u32(101)]
	sb := [u32(202)]
	sc := [u32(303)]
	defer {
		unsafe {
			sa.free()
			sb.free()
			sc.free()
		}
	}
	ta := make_token_blocks(4, sa, 0)
	tb := make_token_blocks(4, sb, 0)
	tc := make_token_blocks(4, sc, 0)
	defer {
		unsafe {
			ta.free()
			tb.free()
			tc.free()
		}
	}

	// 1. LRU evicts B (older last_access) after A is re-accessed; FIFO evicts A (older inserted_seq).
	evs := [EvictionPolicy.lru, EvictionPolicy.fifo]
	defer {
		unsafe { evs.free() }
	}
	for ev in evs {
		mut c := new_radix_prefix_cache(make_radix_cfg(4, 2, 2, 2, ev))!
		defer {
			c.destroy()
		}
		mut la := c.acquire(scope, ta)!
		c.publish(mut la)!
		c.release(mut la)!

		mut lb := c.acquire(scope, tb)!
		c.publish(mut lb)!
		c.release(mut lb)!

		// Touch A to refresh its LRU timestamp without changing FIFO inserted_seq.
		mut la2 := c.acquire(scope, ta)!
		assert la2.prefix_hit_blocks() == 1
		c.release(mut la2)!

		// Acquire C -> evicts 1 victim.
		mut lc := c.acquire(scope, tc)!
		c.publish(mut lc)!
		c.release(mut lc)!
		if ev == .lru {
			assert (c.lookup_prefix(scope, ta)!).matched_blocks == 1
			assert (c.lookup_prefix(scope, tb)!).matched_blocks == 0
		} else {
			assert (c.lookup_prefix(scope, ta)!).matched_blocks == 0
			assert (c.lookup_prefix(scope, tb)!).matched_blocks == 1
		}
	}

	// 2. .reject_when_full retains published prefixes for reuse, rejects overflow atomically, and frees via evict_tenant.
	mut cr := new_radix_prefix_cache(make_radix_cfg(4, 2, 2, 2, .reject_when_full))!
	defer {
		cr.destroy()
	}
	mut lr1 := cr.acquire(scope, ta)!
	cr.publish(mut lr1)!
	cr.release(mut lr1)!
	mut lr2 := cr.acquire(scope, tb)!
	cr.publish(mut lr2)!
	cr.release(mut lr2)!
	// Reuse of cached A still succeeds with 0 extra blocks.
	mut lr_hit := cr.acquire(scope, ta)!
	assert lr_hit.prefix_hit_blocks() == 1
	cr.release(mut lr_hit)!
	// Uncached C fails atomically with err_cache_full and 0 evictions.
	snap_r := cr.stats()
	if _ := cr.acquire(scope, tc) {
		assert false
	} else {
		assert errors.code_of(err) == err_cache_full
		errors.destroy_error(err)
	}
	assert stats_equal(cr.stats(), snap_r)
	assert cr.stats().evictions == 0
	assert cr.evict_tenant('t1')! == 2
	assert cr.stats().used_blocks == 0

	// 3. Cross-cache and double-release / stale-publish fail closed atomically.
	mut c1 := new_radix_prefix_cache(make_radix_cfg(4, 2, 2, 2, .lru))!
	defer {
		c1.destroy()
	}
	mut c2 := new_radix_prefix_cache(make_radix_cfg(4, 2, 2, 2, .lru))!
	defer {
		c2.destroy()
	}
	mut l1 := c1.acquire(scope, ta)!
	snap1 := c1.stats()
	snap2 := c2.stats()
	if _ := c2.publish(mut l1) {
		assert false
	} else {
		assert errors.code_of(err) == err_store_mismatch
		errors.destroy_error(err)
	}
	if _ := c2.release(mut l1) {
		assert false
	} else {
		assert errors.code_of(err) == err_store_mismatch
		errors.destroy_error(err)
	}
	assert stats_equal(c1.stats(), snap1)
	assert stats_equal(c2.stats(), snap2)
	c1.release(mut l1)!
	if _ := c1.release(mut l1) {
		assert false
	} else {
		assert errors.code_of(err) == err_stale_lease
		errors.destroy_error(err)
	}
	if _ := c1.publish(mut l1) {
		assert false
	} else {
		assert errors.code_of(err) == err_stale_lease
		errors.destroy_error(err)
	}
}

// ============================================================================
// Independent Linear Token-Sequence Reference Oracle (zero radix hash/heap code)
// ============================================================================

struct OracleBlock {
mut:
	occupied     bool
	published    bool
	scope        RadixPrefixScope
	parent_id    int // -1 for root of scope
	tokens       []u32
	pin_count    int
	last_access  u64
	inserted_seq u64
}

struct OracleLease {
mut:
	active         bool
	scope          RadixPrefixScope
	block_ids      []int
	matched_prefix int
	full_blocks    int
	published_done bool
}

struct OracleStore {
mut:
	cfg                    RadixPrefixCacheConfig
	block_bytes            u64
	eff                    int
	tick                   u64
	hits                   u64
	misses                 u64
	matched_blocks_total   u64
	requested_blocks_total u64
	prefill_tokens_saved   u64
	evictions              u64
	blocks                 []OracleBlock
	leases                 []OracleLease
}

fn new_oracle_store(cfg RadixPrefixCacheConfig) !OracleStore {
	cfg.validate()!
	bbytes := cfg.block_spec.bytes_per_block()!
	bc := cfg.max_total_bytes / bbytes
	eff := if bc < u64(cfg.max_blocks) { int(bc) } else { cfg.max_blocks }
	mut blocks := []OracleBlock{len: eff, cap: eff}
	for i := 0; i < eff; i++ {
		blocks[i].parent_id = -1
	}
	return OracleStore{
		cfg:         cfg
		block_bytes: bbytes
		eff:         eff
		blocks:      blocks
		leases:      []OracleLease{len: eff, cap: eff}
	}
}

fn (mut o OracleStore) destroy() {
	for i := 0; i < o.blocks.len; i++ {
		free_str_owned(o.blocks[i].scope.tenant_id)
		if o.blocks[i].tokens.cap > 0 {
			unsafe { o.blocks[i].tokens.free() }
		}
	}
	for i := 0; i < o.leases.len; i++ {
		free_str_owned(o.leases[i].scope.tenant_id)
		if o.leases[i].block_ids.cap > 0 {
			unsafe { o.leases[i].block_ids.free() }
		}
	}
	unsafe {
		o.blocks.free()
		o.leases.free()
	}
}

fn (o &OracleStore) active_tenant_count_and_known(tid string) (int, bool) {
	mut distinct := []string{cap: o.eff}
	defer {
		if distinct.cap > 0 {
			unsafe { distinct.free() }
		}
	}
	mut known := false
	for b in o.blocks {
		if b.occupied {
			if b.scope.tenant_id == tid {
				known = true
			}
			mut found := false
			for d in distinct {
				if d == b.scope.tenant_id {
					found = true
					break
				}
			}
			if !found {
				distinct << clone_str_owned(b.scope.tenant_id)
			}
		}
	}
	return distinct.len, known
}

fn (o &OracleStore) child_count_of(bid int) int {
	mut cnt := 0
	for b in o.blocks {
		if b.occupied && b.published && b.parent_id == bid {
			cnt++
		}
	}
	return cnt
}

fn oracle_scope_equal(a RadixPrefixScope, b RadixPrefixScope) bool {
	if a.tenant_id != b.tenant_id || a.quantization != b.quantization {
		return false
	}
	if a.block_spec.block_tokens != b.block_spec.block_tokens
		|| a.block_spec.num_layers != b.block_spec.num_layers
		|| a.block_spec.num_kv_heads != b.block_spec.num_kv_heads
		|| a.block_spec.head_dim != b.block_spec.head_dim
		|| a.block_spec.dtype != b.block_spec.dtype {
		return false
	}
	am := a.model_digest.bytes()
	bm := b.model_digest.bytes()
	at := a.tokenizer_digest.bytes()
	bt := b.tokenizer_digest.bytes()
	for i := 0; i < 32; i++ {
		if am[i] != bm[i] || at[i] != bt[i] {
			return false
		}
	}
	return true
}

fn oracle_tokens_equal(a []u32, off_a int, b []u32, off_b int, count int) bool {
	for i := 0; i < count; i++ {
		if a[off_a + i] != b[off_b + i] {
			return false
		}
	}
	return true
}

fn (o &OracleStore) lookup_ids_into(scope RadixPrefixScope, toks []u32, mut out []int) int {
	b := int(o.cfg.block_spec.block_tokens)
	full := toks.len / b
	mut matched := 0
	mut parent := -1
	for ord := 0; ord < full; ord++ {
		mut found := -1
		for i := 0; i < o.blocks.len; i++ {
			if o.blocks[i].occupied && o.blocks[i].published && o.blocks[i].parent_id == parent
				&& oracle_scope_equal(o.blocks[i].scope, scope)
				&& o.blocks[i].tokens.len == b
				&& oracle_tokens_equal(o.blocks[i].tokens, 0, toks, ord * b, b) {
				found = i
				break
			}
		}
		if found < 0 {
			break
		}
		out[matched] = found
		matched++
		parent = found
	}
	return matched
}

fn (mut o OracleStore) evict_one_tenant_leaf(tid string) int {
	mut best := -1
	mut best_metric := max_u64
	for i := 0; i < o.blocks.len; i++ {
		if !o.blocks[i].occupied || !o.blocks[i].published || o.blocks[i].pin_count != 0
			|| o.blocks[i].scope.tenant_id != tid || o.child_count_of(i) != 0 {
			continue
		}
		m := if o.cfg.eviction == .fifo {
			o.blocks[i].inserted_seq
		} else {
			o.blocks[i].last_access
		}
		if best < 0 || m < best_metric || (m == best_metric && i < best) {
			best = i
			best_metric = m
		}
	}
	if best >= 0 {
		free_str_owned(o.blocks[best].scope.tenant_id)
		if o.blocks[best].tokens.cap > 0 {
			unsafe { o.blocks[best].tokens.free() }
		}
		o.blocks[best] = OracleBlock{
			parent_id: -1
		}
		o.evictions++
	}
	return best
}

fn (mut o OracleStore) acquire(scope RadixPrefixScope, toks []u32) !int {
	scope.validate()!
	if !scope.block_spec.equals(o.cfg.block_spec) {
		return errors.new_literal(err_invalid_key, .invalid_input, 'spec mismatch')
	}
	if toks.len == 0 {
		return errors.new_literal(err_invalid_input, .invalid_input, 'empty')
	}
	b := int(o.cfg.block_spec.block_tokens)
	needed := (toks.len + b - 1) / b
	full := toks.len / b
	if needed > o.eff || needed > o.cfg.max_blocks_per_tenant {
		return errors.new_literal(err_cache_full, .limit_exceeded, 'too large')
	}
	mut free_lease_idx := -1
	for i := 0; i < o.leases.len; i++ {
		if !o.leases[i].active {
			free_lease_idx = i
			break
		}
	}
	if free_lease_idx < 0 {
		return errors.new_literal(err_cache_full, .limit_exceeded, 'no lease slots')
	}
	at_cnt, known := o.active_tenant_count_and_known(scope.tenant_id)
	if !known && at_cnt >= o.cfg.max_tenants {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'max tenants')
	}

	mut matched := []int{len: full, cap: full}
	mut ok := false
	defer {
		if !ok && matched.cap > 0 {
			unsafe { matched.free() }
		}
	}
	m_len := if full > 0 { o.lookup_ids_into(scope, toks, mut matched) } else { 0 }
	matched.trim(m_len)
	extra := needed - matched.len
	mut t_used := 0
	mut t_unpinned := 0
	mut g_used := 0
	for i := 0; i < o.blocks.len; i++ {
		if o.blocks[i].occupied {
			g_used++
			if o.blocks[i].scope.tenant_id == scope.tenant_id {
				t_used++
				if o.blocks[i].published && o.blocks[i].pin_count == 0 {
					mut in_m := false
					for mid in matched {
						if mid == i {
							in_m = true
							break
						}
					}
					if !in_m {
						t_unpinned++
					}
				}
			}
		}
	}
	nq := t_used + extra - o.cfg.max_blocks_per_tenant
	ng := extra - (o.eff - g_used)
	mut ev_need := if nq > ng { nq } else { ng }
	if ev_need < 0 {
		ev_need = 0
	}
	if ev_need > 0 && (o.cfg.eviction == .reject_when_full || t_unpinned < ev_need) {
		return errors.new_literal(err_cache_full, .limit_exceeded, 'full')
	}

	o.tick++
	if matched.len > 0 {
		o.hits++
	} else {
		o.misses++
	}
	o.matched_blocks_total += u64(matched.len)
	o.requested_blocks_total += u64(needed)
	o.prefill_tokens_saved += u64(matched.len) * u64(b)
	for mid in matched {
		o.blocks[mid].pin_count++
		o.blocks[mid].last_access = o.tick
	}
	for _ in 0 .. ev_need {
		vid := o.evict_one_tenant_leaf(scope.tenant_id)
		assert vid >= 0
	}
	mut bids := []int{cap: needed}
	unsafe { bids.flags.set(.noslices) }
	for mid in matched {
		bids << mid
	}
	for ord := matched.len; ord < needed; ord++ {
		mut bid := -1
		for i := 0; i < o.blocks.len; i++ {
			if !o.blocks[i].occupied {
				bid = i
				break
			}
		}
		assert bid >= 0
		mut bt := []u32{}
		if ord < full {
			bt = []u32{len: b, cap: b}
			for j := 0; j < b; j++ {
				bt[j] = toks[ord * b + j]
			}
		}
		o.blocks[bid] = OracleBlock{
			occupied:     true
			published:    false
			scope:        clone_radix_scope(scope)
			parent_id:    -1
			tokens:       bt
			pin_count:    1
			last_access:  o.tick
			inserted_seq: o.tick
		}
		bids << bid
	}
	if matched.cap > 0 {
		unsafe { matched.free() }
	}
	o.leases[free_lease_idx] = OracleLease{
		active:         true
		scope:          clone_radix_scope(scope)
		block_ids:      bids
		matched_prefix: needed - extra
		full_blocks:    full
		published_done: false
	}
	ok = true
	return free_lease_idx
}

fn (mut o OracleStore) publish(lidx int) int {
	if o.leases[lidx].published_done {
		return 0
	}
	m := o.leases[lidx].matched_prefix
	full := o.leases[lidx].full_blocks
	if m >= full {
		o.leases[lidx].published_done = true
		return 0
	}
	b := int(o.cfg.block_spec.block_tokens)
	scope := o.leases[lidx].scope
	mut parent := if m > 0 { o.leases[lidx].block_ids[m - 1] } else { -1 }
	// Check first collision before advancing tick.
	first_bid := o.leases[lidx].block_ids[m]
	for i := 0; i < o.blocks.len; i++ {
		if o.blocks[i].occupied && o.blocks[i].published && o.blocks[i].parent_id == parent
			&& oracle_scope_equal(o.blocks[i].scope, scope)
			&& oracle_tokens_equal(o.blocks[i].tokens, 0, o.blocks[first_bid].tokens, 0, b) {
			o.leases[lidx].published_done = true
			return 0
		}
	}
	o.tick++
	mut newly := 0
	for ord := m; ord < full; ord++ {
		bid := o.leases[lidx].block_ids[ord]
		mut dup := false
		for i := 0; i < o.blocks.len; i++ {
			if o.blocks[i].occupied && o.blocks[i].published && o.blocks[i].parent_id == parent
				&& oracle_scope_equal(o.blocks[i].scope, scope)
				&& oracle_tokens_equal(o.blocks[i].tokens, 0, o.blocks[bid].tokens, 0, b) {
				dup = true
				break
			}
		}
		if dup {
			break
		}
		o.blocks[bid].published = true
		o.blocks[bid].parent_id = parent
		o.blocks[bid].last_access = o.tick
		o.blocks[bid].inserted_seq = o.tick
		newly++
		parent = bid
	}
	o.leases[lidx].published_done = true
	return newly
}

fn (mut o OracleStore) release(lidx int) {
	bids := o.leases[lidx].block_ids
	for i := bids.len - 1; i >= 0; i-- {
		bid := bids[i]
		o.blocks[bid].pin_count--
		if o.blocks[bid].pin_count == 0 && !o.blocks[bid].published {
			free_str_owned(o.blocks[bid].scope.tenant_id)
			if o.blocks[bid].tokens.cap > 0 {
				unsafe { o.blocks[bid].tokens.free() }
			}
			o.blocks[bid] = OracleBlock{
				parent_id: -1
			}
		}
	}
	free_str_owned(o.leases[lidx].scope.tenant_id)
	if o.leases[lidx].block_ids.cap > 0 {
		unsafe { o.leases[lidx].block_ids.free() }
	}
	o.leases[lidx] = OracleLease{}
}

fn (mut o OracleStore) evict_tenant(tid string) int {
	mut cnt := 0
	for {
		if o.evict_one_tenant_leaf(tid) < 0 {
			break
		}
		cnt++
	}
	return cnt
}

fn (o &OracleStore) stats() RadixPrefixCacheStats {
	mut used := 0
	mut pinned := 0
	mut pub_cnt := 0
	for b in o.blocks {
		if b.occupied {
			used++
			if b.pin_count > 0 {
				pinned++
			}
			if b.published {
				pub_cnt++
			}
		}
	}
	mut live := 0
	for l in o.leases {
		if l.active {
			live++
		}
	}
	at_cnt, _ := o.active_tenant_count_and_known('')
	return RadixPrefixCacheStats{
		used_blocks:            used
		free_blocks:            o.eff - used
		pinned_blocks:          pinned
		published_blocks:       pub_cnt
		used_bytes:             u64(used) * o.block_bytes
		hits:                   o.hits
		misses:                 o.misses
		matched_blocks_total:   o.matched_blocks_total
		requested_blocks_total: o.requested_blocks_total
		prefill_tokens_saved:   o.prefill_tokens_saved
		evictions:              o.evictions
		live_leases:            live
		active_tenants:         at_cnt
	}
}

fn (c &RadixPrefixCache) verify_invariants() {
	st := c.stats()
	assert st.used_blocks + st.free_blocks == c.effective_blocks
	assert st.used_bytes == u64(st.used_blocks) * c.block_bytes
	assert st.pinned_blocks <= st.used_blocks
	assert st.published_blocks <= st.used_blocks
	assert st.index_bytes > 0
	// Verify prefix pin monotonicity & zero orphan published nodes.
	for i := 0; i < c.blocks.len; i++ {
		if c.blocks[i].occupied && c.blocks[i].published {
			pid := c.blocks[i].parent_id
			if pid >= 0 {
				assert c.blocks[pid].occupied && c.blocks[pid].published
				assert c.blocks[pid].tenant_idx == c.blocks[i].tenant_idx
				assert c.blocks[pid].ns_id == c.blocks[i].ns_id
				assert c.blocks[pid].pin_count >= c.blocks[i].pin_count
			} else {
				ns := c.blocks[i].ns_id
				assert ns >= 0 && ns < c.namespaces.len && c.namespaces[ns].active
			}
		}
	}
}

fn try_acquire_radix(mut c RadixPrefixCache, scope RadixPrefixScope, toks []u32) (RadixLease, int) {
	mut code := 0
	lease := c.acquire(scope, toks) or {
		code = errors.code_of(err)
		errors.destroy_error(err)
		RadixLease{}
	}
	return lease, code
}

fn try_acquire_oracle(mut o OracleStore, scope RadixPrefixScope, toks []u32) (int, int) {
	mut code := 0
	lidx := o.acquire(scope, toks) or {
		code = errors.code_of(err)
		errors.destroy_error(err)
		-1
	}
	return lidx, code
}

fn run_radix_oracle_policy(pol EvictionPolicy, spec KvBlockSpec, tenants []string, models []string, toks_names []string, quants []ai.QuantizationKind, seed u64) ! {
	// Intentionally oversubscribe max_blocks_per_tenant * max_tenants > max_blocks
	// to stress both per-tenant quotas AND cross-tenant global pool isolation!
	cfg := make_radix_cfg(4, 24, 10, 4, pol)
	mut c := new_radix_prefix_cache(cfg)!
	defer {
		c.destroy()
	}
	mut o := new_oracle_store(cfg)!
	defer {
		o.destroy()
	}

	mut live_r := []RadixLease{cap: 16}
	mut live_o := []int{cap: 16}
	unsafe {
		live_r.flags.set(.noslices)
		live_o.flags.set(.noslices)
	}
	defer {
		for i := 0; i < live_r.len; i++ {
			c.release(mut live_r[i]) or { errors.destroy_error(err) }
		}
		unsafe {
			live_r.free()
			live_o.free()
		}
	}

	mut out_r := []int{len: 8, cap: 8}
	mut out_o := []int{len: 8, cap: 8}
	defer {
		unsafe {
			out_r.free()
			out_o.free()
		}
	}

	mut lcg := seed
	for _ in 0 .. 500 {
		lcg = lcg * u64(6364136223846793005) + u64(1442695040888963407)
		op := int((lcg >> 32) % u64(10))
		ti := int((lcg >> 40) % u64(tenants.len))
		mi := int((lcg >> 48) % u64(models.len))
		tki := int((lcg >> 50) % u64(toks_names.len))
		qi := int((lcg >> 52) % u64(quants.len))
		scope := make_radix_scope(tenants[ti], models[mi], toks_names[tki], quants[qi],
			spec)

		if op <= 4 && live_r.len < 10 {
			lcg = lcg * u64(6364136223846793005) + u64(1442695040888963407)
			sys_id := u32((lcg >> 32) % u64(3)) + 1
			sys_blocks := int((lcg >> 36) % u64(3)) + 1
			suf_blocks := int((lcg >> 40) % u64(3))
			tail := int((lcg >> 44) % u64(4))
			mut seeds := []u32{len: sys_blocks + suf_blocks, cap: sys_blocks + suf_blocks}
			for k := 0; k < sys_blocks; k++ {
				seeds[k] = sys_id * 10 + u32(k)
			}
			for k := 0; k < suf_blocks; k++ {
				lcg = lcg * u64(6364136223846793005) + u64(1442695040888963407)
				seeds[sys_blocks + k] = u32((lcg >> 32) % u64(12)) + 100
			}
			toks := make_token_blocks(4, seeds, tail)
			unsafe { seeds.free() }

			o_len := o.lookup_ids_into(scope, toks, mut out_o)
			r_match := c.lookup_prefix_into(scope, toks, mut out_r) or {
				unsafe { toks.free() }
				return err
			}
			assert r_match.matched_blocks == o_len
			assert r_match.matched_tokens == u32(o_len * 4)
			for k := 0; k < o_len; k++ {
				assert out_r[k] == out_o[k]
			}

			snap_before := c.stats()
			r_lease, r_err_code := try_acquire_radix(mut c, scope, toks)
			o_lidx, o_err_code := try_acquire_oracle(mut o, scope, toks)
			unsafe { toks.free() }
			assert r_err_code == o_err_code
			if r_err_code != 0 {
				assert stats_equal(c.stats(), snap_before)
			} else {
				assert r_lease.block_count() == o.leases[o_lidx].block_ids.len
				assert r_lease.prefix_hit_blocks() == o.leases[o_lidx].matched_prefix
				for k := 0; k < r_lease.block_count(); k++ {
					assert c.lease_block_id_at(r_lease, k)! == o.leases[o_lidx].block_ids[k]
				}
				live_r << r_lease
				live_o << o_lidx
			}
		} else if op <= 6 && live_r.len > 0 {
			idx := int((lcg >> 16) % u64(live_r.len))
			rp := c.publish(mut live_r[idx])!
			op_cnt := o.publish(live_o[idx])
			assert rp == op_cnt
		} else if op <= 8 && live_r.len > 0 {
			idx := int((lcg >> 16) % u64(live_r.len))
			c.release(mut live_r[idx])!
			o.release(live_o[idx])
			last := live_r.len - 1
			if idx < last {
				live_r[idx] = live_r[last]
				live_o[idx] = live_o[last]
			}
			live_r.trim(last)
			live_o.trim(last)
		} else {
			re := c.evict_tenant(tenants[ti])!
			oe := o.evict_tenant(tenants[ti])
			assert re == oe
		}
		assert stats_equal(c.stats(), o.stats())
		c.verify_invariants()
	}
}

fn test_radix_differential_oracle_multi_tenant_token_sequence_stress() ! {
	spec := make_radix_spec(4)
	tenants := ['t-alpha', 't-beta', 't-gamma', 't-delta', 't-eps']
	models := ['m-7b', 'm-70b']
	toks_names := ['tok-a', 'tok-b']
	quants := [ai.QuantizationKind.fp16, ai.QuantizationKind.int8_symmetric]
	defer {
		unsafe {
			(&array(&tenants)).free()
			(&array(&models)).free()
			(&array(&toks_names)).free()
			quants.free()
		}
	}
	run_radix_oracle_policy(.lru, spec, tenants, models, toks_names, quants, u64(0x9e3779b97f4a7c15))!
	run_radix_oracle_policy(.fifo, spec, tenants, models, toks_names, quants, u64(0xbf58476d1ce4e5b9))!
	run_radix_oracle_policy(.reject_when_full, spec, tenants, models, toks_names, quants,
		u64(0x94d049bb133111eb))!
}

fn test_radix_namespace_table_growth_and_reclaim() ! {
	spec := make_radix_spec(4)
	// Initial namespace table capacity is 64; insert 80 distinct models to force growth + rehash + reclaim.
	mut c := new_radix_prefix_cache(make_radix_cfg(4, 96, 96, 2, .lru))!
	defer {
		c.destroy()
	}
	seeds := [u32(7)]
	defer {
		unsafe { seeds.free() }
	}
	toks := make_token_blocks(4, seeds, 0)
	defer {
		unsafe { toks.free() }
	}
	mut mb := []u8{len: 4, cap: 4}
	defer {
		unsafe { mb.free() }
	}
	tok_d := ai.digest_str('tok-1')
	for i := 0; i < 80; i++ {
		mb[0] = u8(i & 0xff)
		mb[1] = u8((i >> 8) & 0xff)
		mb[2] = u8(0x4d)
		mb[3] = u8(0x31)
		scope := RadixPrefixScope{
			tenant_id:        'tenant-grow'
			model_digest:     ai.digest_bytes(mb)
			tokenizer_digest: tok_d
			quantization:     .fp16
			block_spec:       spec
		}
		mut l := c.acquire(scope, toks)!
		assert c.publish(mut l)! == 1
		c.release(mut l)!
	}
	assert c.stats().published_blocks == 80
	for i := 0; i < 80; i++ {
		mb[0] = u8(i & 0xff)
		mb[1] = u8((i >> 8) & 0xff)
		mb[2] = u8(0x4d)
		mb[3] = u8(0x31)
		scope := RadixPrefixScope{
			tenant_id:        'tenant-grow'
			model_digest:     ai.digest_bytes(mb)
			tokenizer_digest: tok_d
			quantization:     .fp16
			block_spec:       spec
		}
		assert (c.lookup_prefix(scope, toks)!).matched_blocks == 1
	}
	assert c.evict_tenant('tenant-grow')! == 80
	assert c.stats().published_blocks == 0
	assert c.stats().used_blocks == 0
	assert c.stats().active_tenants == 0
}

fn test_radix_destroy_with_live_leases_monotonic_id_and_wraparound() ! {
	spec := make_radix_spec(4)
	scope := make_radix_scope('tenant-live', 'm1', 'tok-1', .fp16, spec)
	toks := [u32(10), 20, 30, 40]
	defer {
		unsafe { toks.free() }
	}

	// 1. Destroying cache with outstanding live leases + lease.destroy() leaks 0 bytes under LSan.
	mut c_drop := new_radix_prefix_cache(make_radix_cfg(4, 4, 4, 2, .lru))!
	mut l_held := c_drop.acquire(scope, toks)!
	assert c_drop.publish(mut l_held)! == 1
	c_drop.destroy()
	// Releasing on destroyed cache fails closed with err_uninitialized; lease.destroy() cleans up idempotently.
	if _ := c_drop.release(mut l_held) {
		assert false
	} else {
		assert errors.code_of(err) == err_uninitialized
		errors.destroy_error(err)
	}
	l_held.destroy()
	l_held.destroy()
	assert !l_held.is_valid()

	// 2. Monotonic lease_id rejects stale handle even when slot handle (index+generation) matches after wrap.
	mut c_gen := new_radix_prefix_cache(make_radix_cfg(4, 4, 4, 2, .lru))!
	defer {
		c_gen.destroy()
	}
	mut l_live := c_gen.acquire(scope, toks)!
	mut forged_wrapped := RadixLease{
		cache_id:         l_live.cache_id
		lease_id:         l_live.lease_id + 100
		slot:             l_live.slot
		tenant:           clone_str_owned('tenant-live')
		allocated_blocks: l_live.allocated_blocks
		initialized:      true
	}
	defer {
		forged_wrapped.destroy()
	}
	assert !c_gen.is_lease_live(forged_wrapped)
	if _ := c_gen.lease_block_id_at(forged_wrapped, 0) {
		assert false
	} else {
		assert errors.code_of(err) == err_stale_lease
		errors.destroy_error(err)
	}
	if _ := c_gen.publish(mut forged_wrapped) {
		assert false
	} else {
		assert errors.code_of(err) == err_stale_lease
		errors.destroy_error(err)
	}
	if _ := c_gen.release(mut forged_wrapped) {
		assert false
	} else {
		assert errors.code_of(err) == err_stale_lease
		errors.destroy_error(err)
	}
	// Real live lease was completely unharmed by forged handle attempts.
	assert c_gen.is_lease_live(l_live)
	c_gen.release(mut l_live)!

	// 3. Lease ID exhaustion fails closed atomically with err_overflow.
	c_gen.next_lease_id = max_u64
	snap_ov := c_gen.stats()
	if _ := c_gen.acquire(scope, toks) {
		assert false
	} else {
		assert errors.code_of(err) == err_overflow
		errors.destroy_error(err)
	}
	assert stats_equal(c_gen.stats(), snap_ov)
	c_gen.next_lease_id = 10

	// 4. Isolated single interior-token differences at every position [0..B) never false-match.
	mut c_tok := new_radix_prefix_cache(make_radix_cfg(4, 16, 16, 2, .lru))!
	defer {
		c_tok.destroy()
	}
	mut l_base := c_tok.acquire(scope, toks)!
	assert c_tok.publish(mut l_base)! == 1
	c_tok.release(mut l_base)!
	mut diff_toks := [u32(10), 20, 30, 40]
	defer {
		unsafe { diff_toks.free() }
	}
	for pos := 0; pos < 4; pos++ {
		diff_toks[pos]++
		assert (c_tok.lookup_prefix(scope, diff_toks)!).matched_blocks == 0
		diff_toks[pos]--
	}
	assert (c_tok.lookup_prefix(scope, diff_toks)!).matched_blocks == 1

	// 5. Partial namespace + edge backward-shift deletion across dense wraparound clusters preserves all survivors.
	mut c_wrap := new_radix_prefix_cache(make_radix_cfg(4, 32, 32, 4, .lru))!
	defer {
		c_wrap.destroy()
	}
	tok_d := ai.digest_str('tok-wrap')
	mut mb := []u8{len: 4, cap: 4}
	mut expected_bids := []int{len: 32, cap: 32}
	mut probe_toks := []u32{len: 4, cap: 4}
	mut out_id := [0]
	defer {
		unsafe {
			mb.free()
			expected_bids.free()
			probe_toks.free()
			out_id.free()
		}
	}
	// Insert 32 distinct (tenant/model) blocks filling edge_slots to 50% max load factor.
	for i := 0; i < 32; i++ {
		tid := if i % 2 == 0 { 't-evict' } else { 't-keep' }
		mb[0] = u8(i)
		mb[1] = u8(i ^ 0x5a)
		mb[2] = u8(0x77)
		mb[3] = u8(0x11)
		sc_i := RadixPrefixScope{
			tenant_id:        tid
			model_digest:     ai.digest_bytes(mb)
			tokenizer_digest: tok_d
			quantization:     .fp16
			block_spec:       spec
		}
		for j := 0; j < 4; j++ {
			probe_toks[j] = u32(i * 17 + j + 1)
		}
		mut li := c_wrap.acquire(sc_i, probe_toks)!
		assert c_wrap.publish(mut li)! == 1
		expected_bids[i] = c_wrap.lease_block_id_at(li, 0)!
		c_wrap.release(mut li)!
	}
	// Delete all 16 even entries (evicting 't-evict') triggering backward-shift in BOTH edge_slots and ns_hash_slots.
	assert c_wrap.evict_tenant('t-evict')! == 16
	assert c_wrap.stats().published_blocks == 16
	// Every single surviving odd entry ('t-keep') must still be reachable with its exact physical block ID;
	// every deleted even entry must miss.
	for i := 0; i < 32; i++ {
		tid := if i % 2 == 0 { 't-evict' } else { 't-keep' }
		mb[0] = u8(i)
		mb[1] = u8(i ^ 0x5a)
		mb[2] = u8(0x77)
		mb[3] = u8(0x11)
		sc_i := RadixPrefixScope{
			tenant_id:        tid
			model_digest:     ai.digest_bytes(mb)
			tokenizer_digest: tok_d
			quantization:     .fp16
			block_spec:       spec
		}
		for j := 0; j < 4; j++ {
			probe_toks[j] = u32(i * 17 + j + 1)
		}
		m := c_wrap.lookup_prefix_into(sc_i, probe_toks, mut out_id)!
		if i % 2 == 0 {
			assert m.matched_blocks == 0
		} else {
			assert m.matched_blocks == 1 && out_id[0] == expected_bids[i]
		}
	}
}
