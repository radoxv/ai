// Block-level radix prefix KV cache with strict multi-tenant namespace and
// eviction isolation, exact contiguous token-sequence matching, explicit
// publish lifecycle, indexed LRU/FIFO leaf eviction, and atomic preflight.
module kvcache

import ai
import base.errors
import collections.slots
import inspect
import memory

const max_radix_blocks = 1 << 22
const max_radix_token_pool_bytes = u64(1 << 30)

// RadixPrefixScope identifies the complete isolation domain for cached KV prefixes:
// tenant, model digest, tokenizer digest, quantization, and physical block geometry.
pub struct RadixPrefixScope {
pub:
	tenant_id        string
	model_digest     inspect.Digest
	tokenizer_digest inspect.Digest
	quantization     ai.QuantizationKind
	block_spec       KvBlockSpec
}

// RadixPrefixCacheConfig configures block geometry, global and per-tenant ceilings,
// byte cap, eviction policy, and maximum active tenants.
pub struct RadixPrefixCacheConfig {
pub:
	block_spec            KvBlockSpec
	max_blocks            int
	max_blocks_per_tenant int
	max_total_bytes       u64
	eviction              EvictionPolicy
	max_tenants           int
}

// RadixPrefixMatch reports the exact contiguous published prefix match length.
pub struct RadixPrefixMatch {
pub:
	matched_blocks int
	matched_tokens u32
}

// RadixLease is a generational single-release handle owning pinned radix KV blocks.
// Release via RadixPrefixCache.release(mut lease); if the cache is destroyed while
// a lease handle is still held, call lease.destroy() to release its owned tenant string.
pub struct RadixLease {
mut:
	cache_id         u64
	lease_id         u64
	slot             slots.Handle
	tenant           string
	allocated_blocks int
	prefix_hits      int
	published_blocks int
	total_tokens     u32
	initialized      bool
}

// RadixPrefixCacheStats reports occupancy, radix index footprint, hit/miss ratios,
// saved prefill tokens, and eviction counters.
pub struct RadixPrefixCacheStats {
pub:
	used_blocks            int
	free_blocks            int
	pinned_blocks          int
	published_blocks       int
	used_bytes             u64
	index_bytes            u64
	hits                   u64
	misses                 u64
	matched_blocks_total   u64
	requested_blocks_total u64
	prefill_tokens_saved   u64
	evictions              u64
	live_leases            int
	active_tenants         int
}

struct RadixEdgeSlot {
mut:
	occupied  bool
	parent_id int
	hash      u64
	child_id  int
}

struct RadixBlockSlot {
mut:
	occupied     bool
	published    bool
	tenant_idx   int
	ns_id        int
	parent_id    int
	child_count  int
	pin_count    int
	last_access  u64
	inserted_seq u64
	heap_pos     int
}

struct RadixNamespaceSlot {
mut:
	active      bool
	scope       RadixPrefixScope
	hash        u64
	child_count int
}

struct RadixNsHashSlot {
mut:
	occupied bool
	hash     u64
	ns_id    int
}

struct RadixTenantSlot {
mut:
	active          bool
	tenant_id       string
	used_blocks     int
	unpinned_blocks int
	live_leases     int
	evict_heap      []int
}

// RadixLeaseRecord contains only scalar/slice fields (no transitive [N]T fixed
// arrays inside generic collections.slots.SlotMap, avoiding vlang/v#33697).
struct RadixLeaseRecord {
mut:
	lease_id       u64
	tenant_idx     int
	block_ids      []int
	matched_prefix int
	full_blocks    int
	total_tokens   u32
}

// RadixPrefixCache indexes contiguous multi-block token prefixes with strict
// multi-tenant namespace and eviction isolation.
pub struct RadixPrefixCache {
mut:
	initialized            bool
	cache_id               u64
	hash_seed              u64
	next_lease_id          u64
	live_lease_bytes       u64
	cfg                    RadixPrefixCacheConfig
	block_bytes            u64
	effective_blocks       int
	used_blocks            int
	pinned_blocks          int
	published_blocks       int
	active_tenants         int
	tick                   u64
	hits                   u64
	misses                 u64
	matched_blocks_total   u64
	requested_blocks_total u64
	prefill_tokens_saved   u64
	evictions              u64
	tokens_buf             []u32
	blocks                 []RadixBlockSlot
	edge_slots             []RadixEdgeSlot
	edge_mask              u64
	free_heap              []int
	tenants                []RadixTenantSlot
	namespaces             []RadixNamespaceSlot
	free_ns_stack          []int
	ns_hash_slots          []RadixNsHashSlot
	ns_hash_mask           u64
	lease_slots            slots.SlotMap[RadixLeaseRecord]
	lease_scopes           []RadixPrefixScope
	lease_published        []bool
}

// equals reports exact structural equality of two KvBlockSpec values.
pub fn (s KvBlockSpec) equals(other KvBlockSpec) bool {
	return s.block_tokens == other.block_tokens && s.num_layers == other.num_layers
		&& s.num_kv_heads == other.num_kv_heads && s.head_dim == other.head_dim
		&& s.dtype == other.dtype
}

// validate verifies RadixPrefixScope domain identity fields and block geometry.
pub fn (s RadixPrefixScope) validate() ! {
	if !ai.is_safe_id(s.tenant_id) || !s.model_digest.is_valid()
		|| !s.tokenizer_digest.is_valid() || s.quantization == .unset {
		return errors.new_literal(err_invalid_key, .invalid_input, 'invalid radix prefix scope')
	}
	s.block_spec.validate() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_key, .invalid_input, 'invalid radix prefix scope block spec')
	}
}

// equals reports exact structural equality across tenant, model, tokenizer, quantization, and block_spec.
pub fn (s RadixPrefixScope) equals(other RadixPrefixScope) bool {
	return s.tenant_id == other.tenant_id && s.quantization == other.quantization
		&& s.model_digest.equal(other.model_digest)
		&& s.tokenizer_digest.equal(other.tokenizer_digest)
		&& s.block_spec.equals(other.block_spec)
}

fn clone_radix_scope(s RadixPrefixScope) RadixPrefixScope {
	return RadixPrefixScope{
		tenant_id:        clone_str_owned(s.tenant_id)
		model_digest:     s.model_digest
		tokenizer_digest: s.tokenizer_digest
		quantization:     s.quantization
		block_spec:       s.block_spec
	}
}

fn radix_mix64(x_in u64) u64 {
	mut x := x_in
	x ^= x >> 30
	x *= u64(0xbf58476d1ce4e5b9)
	x ^= x >> 27
	x *= u64(0x94d049bb133111eb)
	return x ^ (x >> 31)
}

fn radix_hash_digest(d inspect.Digest) u64 {
	b := d.bytes()
	mut h := u64(0x517cc1b727220a95)
	for i := 0; i < 4; i++ {
		off := i * 8
		w := u64(b[off]) | (u64(b[off + 1]) << 8) | (u64(b[off + 2]) << 16) | (u64(b[off + 3]) << 24) | (u64(b[off + 4]) << 32) | (u64(b[off + 5]) << 40) | (u64(b[off + 6]) << 48) | (u64(b[off + 7]) << 56)
		h = radix_mix64(h ^ w)
	}
	return h
}

fn radix_hash_scope(seed u64, s RadixPrefixScope) u64 {
	mut h := radix_mix64(seed ^ u64(0xcbf29ce484222325))
	for i := 0; i < s.tenant_id.len; i++ {
		h = radix_mix64(h ^ u64(s.tenant_id[i]))
	}
	h = radix_mix64(h ^ radix_hash_digest(s.model_digest))
	h = radix_mix64(h ^ radix_hash_digest(s.tokenizer_digest))
	h = radix_mix64(h ^ u64(int(s.quantization)))
	return h
}

fn radix_hash_edge(seed u64, parent_id int, toks []u32, off int, count int) u64 {
	mut h := radix_mix64(seed ^ u64(i64(parent_id)) ^ u64(0x9e3779b97f4a7c15))
	for i := 0; i < count; i++ {
		h = radix_mix64(h ^ u64(toks[off + i]) ^ (u64(i) << 32))
	}
	return h
}

fn radix_tokens_equal(a []u32, off_a int, b []u32, off_b int, count int) bool {
	for i := 0; i < count; i++ {
		if a[off_a + i] != b[off_b + i] {
			return false
		}
	}
	return true
}

fn radix_next_pow2(n int) int {
	mut p := 4
	for p < n {
		p <<= 1
	}
	return p
}

fn (mut c RadixPrefixCache) ensure_evict_heap_cap(tidx int, needed int) {
	if c.tenants[tidx].evict_heap.cap >= needed {
		return
	}
	mut new_cap := if c.tenants[tidx].evict_heap.cap > 0 {
		c.tenants[tidx].evict_heap.cap
	} else {
		16
	}
	for new_cap < needed {
		if new_cap > max_int / 2 {
			new_cap = needed
			break
		}
		new_cap *= 2
	}
	old_len := c.tenants[tidx].evict_heap.len
	mut nb := []int{len: old_len, cap: new_cap}
	unsafe { nb.flags.set(.noslices) }
	for i := 0; i < old_len; i++ {
		nb[i] = c.tenants[tidx].evict_heap[i]
	}
	if c.tenants[tidx].evict_heap.cap > 0 {
		unsafe { c.tenants[tidx].evict_heap.free() }
	}
	c.tenants[tidx].evict_heap = nb
}

// validate verifies RadixPrefixCacheConfig geometry, quotas, byte ceilings, and index bounds.
pub fn (c RadixPrefixCacheConfig) validate() ! {
	bbytes := c.block_spec.bytes_per_block()!
	if c.max_blocks <= 0 || c.max_blocks_per_tenant <= 0 || c.max_tenants <= 0
		|| c.eviction == .unset || c.max_total_bytes < bbytes {
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid radix prefix cache config')
	}
	byte_cap_blocks := c.max_total_bytes / bbytes
	eff_u64 := if byte_cap_blocks < u64(c.max_blocks) {
		byte_cap_blocks
	} else {
		u64(c.max_blocks)
	}
	if eff_u64 == 0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'effective block capacity must be positive')
	}
	if eff_u64 > u64(max_radix_blocks) {
		return errors.new_literal(err_overflow, .invalid_input, 'radix prefix cache block capacity exceeds index limit')
	}
	if u64(c.max_blocks_per_tenant) > eff_u64 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'max_blocks_per_tenant exceeds effective block capacity')
	}
	total_tok_entries := memory.checked_mul_u64(eff_u64, u64(c.block_spec.block_tokens)) or {
		errors.destroy_error(err)
		return errors.new_literal(err_overflow, .invalid_input, 'radix token pool size overflow')
	}
	pool_bytes := memory.checked_mul_u64(total_tok_entries, u64(4)) or {
		errors.destroy_error(err)
		return errors.new_literal(err_overflow, .invalid_input, 'radix token pool bytes overflow')
	}
	if pool_bytes > max_radix_token_pool_bytes || total_tok_entries > u64(max_int) {
		return errors.new_literal(err_overflow, .invalid_input, 'radix token pool exceeds maximum index bytes')
	}
}

// is_valid reports whether RadixLease carries nonzero handle fields (check is_lease_live for liveness).
pub fn (l RadixLease) is_valid() bool {
	return l.initialized && l.lease_id != 0 && l.slot.is_valid()
}

// destroy releases the RadixLease handle's owned tenant string idempotently under -gc none.
// Note: destroying a handle does NOT unpin blocks in a live cache; use RadixPrefixCache.release(mut lease)
// for normal release, and lease.destroy() if the cache was destroyed while the lease was still held.
pub fn (mut l RadixLease) destroy() {
	if !l.initialized {
		return
	}
	l.initialized = false
	free_str_owned(l.tenant)
	l = RadixLease{}
}

// tenant_id returns the tenant owning this lease.
pub fn (l RadixLease) tenant_id() string {
	return l.tenant
}

// block_count returns the total number of physical KV blocks pinned by this lease.
pub fn (l RadixLease) block_count() int {
	return l.allocated_blocks
}

// prefix_hit_blocks returns the number of contiguous blocks reused from the radix tree at acquire time.
pub fn (l RadixLease) prefix_hit_blocks() int {
	return l.prefix_hits
}

// published_block_count returns the number of contiguous blocks in this lease published in the radix tree.
pub fn (l RadixLease) published_block_count() int {
	return l.published_blocks
}

// total_tokens returns the total token length covered by this lease.
pub fn (l RadixLease) total_tokens() u32 {
	return l.total_tokens
}

// new_radix_prefix_cache constructs a bounded multi-tenant isolated RadixPrefixCache.
pub fn new_radix_prefix_cache(cfg RadixPrefixCacheConfig) !RadixPrefixCache {
	cfg.validate()!
	bbytes := cfg.block_spec.bytes_per_block()!
	byte_cap_blocks := cfg.max_total_bytes / bbytes
	eff := if byte_cap_blocks < u64(cfg.max_blocks) {
		int(byte_cap_blocks)
	} else {
		cfg.max_blocks
	}
	mut lslots := slots.new_slot_map[RadixLeaseRecord](slots.SlotMapConfig{
		capacity:       eff
		max_generation: 1_000_000
		wrap_policy:    .wrap_nonzero
		zero_on_remove: false
	}) or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'failed to initialize radix lease slot map')
	}
	cid := lslots.store_id()
	tok_entries := eff * int(cfg.block_spec.block_tokens)
	edge_cap := radix_next_pow2(eff * 2)
	tenant_cap := if cfg.max_tenants < eff { cfg.max_tenants } else { eff }
	init_ns_cap := if eff < 64 { eff } else { 64 }
	ns_hash_cap := radix_next_pow2(init_ns_cap * 2)

	mut blocks := []RadixBlockSlot{len: eff, cap: eff}
	mut free_heap := []int{len: eff, cap: eff}
	unsafe { free_heap.flags.set(.noslices) }
	for i := 0; i < eff; i++ {
		blocks[i].heap_pos = -1
		free_heap[i] = i
	}
	mut free_ns_stack := []int{len: init_ns_cap, cap: init_ns_cap}
	unsafe { free_ns_stack.flags.set(.noslices) }
	for i := 0; i < init_ns_cap; i++ {
		free_ns_stack[i] = init_ns_cap - 1 - i
	}

	return RadixPrefixCache{
		initialized:      true
		cache_id:         cid
		hash_seed:        radix_mix64(cid ^ u64(0x243f6a8885a308d3) ^ u64(eff))
		next_lease_id:    1
		cfg:              cfg
		block_bytes:      bbytes
		effective_blocks: eff
		tokens_buf:       []u32{len: tok_entries, cap: tok_entries}
		blocks:           blocks
		edge_slots:       []RadixEdgeSlot{len: edge_cap, cap: edge_cap}
		edge_mask:        u64(edge_cap - 1)
		free_heap:        free_heap
		tenants:          []RadixTenantSlot{len: tenant_cap, cap: tenant_cap}
		namespaces:       []RadixNamespaceSlot{len: init_ns_cap, cap: init_ns_cap}
		free_ns_stack:    free_ns_stack
		ns_hash_slots:    []RadixNsHashSlot{len: ns_hash_cap, cap: ns_hash_cap}
		ns_hash_mask:     u64(ns_hash_cap - 1)
		lease_slots:      lslots
		lease_scopes:     []RadixPrefixScope{len: eff, cap: eff}
		lease_published:  []bool{len: eff, cap: eff}
	}
}

// is_valid reports whether RadixPrefixCache is initialized.
pub fn (c &RadixPrefixCache) is_valid() bool {
	return c.initialized
}

// is_lease_live verifies that lease belongs to c and is currently active with matching monotonic lease_id.
pub fn (c &RadixPrefixCache) is_lease_live(lease RadixLease) bool {
	if !c.initialized || !lease.initialized || lease.lease_id == 0 || lease.cache_id != c.cache_id {
		return false
	}
	rec := c.lease_slots.get(lease.slot) or { return false }
	return rec.lease_id == lease.lease_id
}

// lease_block_id_at returns the physical block ID at logical index for an active lease.
pub fn (c &RadixPrefixCache) lease_block_id_at(lease RadixLease, index int) !int {
	if !c.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'radix prefix cache is not initialized')
	}
	if !lease.initialized || lease.lease_id == 0 {
		return errors.new_literal(err_stale_lease, .conflict, 'stale lease')
	}
	if lease.cache_id != c.cache_id {
		return errors.new_literal(err_store_mismatch, .conflict, 'lease belongs to different radix prefix cache')
	}
	rec := c.lease_slots.get(lease.slot) or {
		return errors.new_literal(err_stale_lease, .conflict, 'stale lease')
	}
	if rec.lease_id != lease.lease_id {
		return errors.new_literal(err_stale_lease, .conflict, 'stale lease')
	}
	if index < 0 || index >= rec.block_ids.len {
		return errors.new_literal(err_invalid_input, .invalid_input, 'lease block index out of bounds')
	}
	return rec.block_ids[index]
}

fn (mut c RadixPrefixCache) free_heap_pop() int {
	n := c.free_heap.len
	res := c.free_heap[0]
	last := c.free_heap[n - 1]
	c.free_heap.trim(n - 1)
	sz := n - 1
	if sz > 0 {
		c.free_heap[0] = last
		mut cur := 0
		for {
			left := cur * 2 + 1
			if left >= sz {
				break
			}
			mut sm := left
			right := left + 1
			if right < sz && c.free_heap[right] < c.free_heap[left] {
				sm = right
			}
			if c.free_heap[sm] < c.free_heap[cur] {
				tmp := c.free_heap[cur]
				c.free_heap[cur] = c.free_heap[sm]
				c.free_heap[sm] = tmp
				cur = sm
			} else {
				break
			}
		}
	}
	return res
}

fn (mut c RadixPrefixCache) free_heap_push(bid int) {
	mut cur := c.free_heap.len
	c.free_heap << bid
	for cur > 0 {
		parent := (cur - 1) / 2
		if c.free_heap[cur] < c.free_heap[parent] {
			tmp := c.free_heap[cur]
			c.free_heap[cur] = c.free_heap[parent]
			c.free_heap[parent] = tmp
			cur = parent
		} else {
			break
		}
	}
}

@[inline]
fn (c &RadixPrefixCache) evict_victim_less(a int, b int) bool {
	ma := if c.cfg.eviction == .fifo {
		c.blocks[a].inserted_seq
	} else {
		c.blocks[a].last_access
	}
	mb := if c.cfg.eviction == .fifo {
		c.blocks[b].inserted_seq
	} else {
		c.blocks[b].last_access
	}
	return ma < mb || (ma == mb && a < b)
}

fn (mut c RadixPrefixCache) evict_sift_up(tidx int, start int) {
	mut cur := start
	for cur > 0 {
		parent := (cur - 1) / 2
		a := c.tenants[tidx].evict_heap[cur]
		b := c.tenants[tidx].evict_heap[parent]
		if c.evict_victim_less(a, b) {
			c.tenants[tidx].evict_heap[cur] = b
			c.tenants[tidx].evict_heap[parent] = a
			c.blocks[b].heap_pos = cur
			c.blocks[a].heap_pos = parent
			cur = parent
		} else {
			break
		}
	}
}

fn (mut c RadixPrefixCache) evict_sift_down(tidx int, start int) {
	sz := c.tenants[tidx].evict_heap.len
	mut cur := start
	for {
		left := cur * 2 + 1
		if left >= sz {
			break
		}
		mut sm := left
		right := left + 1
		if right < sz
			&& c.evict_victim_less(c.tenants[tidx].evict_heap[right], c.tenants[tidx].evict_heap[left]) {
			sm = right
		}
		a := c.tenants[tidx].evict_heap[sm]
		b := c.tenants[tidx].evict_heap[cur]
		if c.evict_victim_less(a, b) {
			c.tenants[tidx].evict_heap[cur] = a
			c.tenants[tidx].evict_heap[sm] = b
			c.blocks[a].heap_pos = cur
			c.blocks[b].heap_pos = sm
			cur = sm
		} else {
			break
		}
	}
}

fn (mut c RadixPrefixCache) evict_heap_push(tidx int, bid int) {
	c.ensure_evict_heap_cap(tidx, c.tenants[tidx].evict_heap.len + 1)
	pos := c.tenants[tidx].evict_heap.len
	c.tenants[tidx].evict_heap << bid
	c.blocks[bid].heap_pos = pos
	c.evict_sift_up(tidx, pos)
}

fn (mut c RadixPrefixCache) evict_heap_remove(tidx int, bid int) {
	pos := c.blocks[bid].heap_pos
	if pos < 0 {
		return
	}
	n := c.tenants[tidx].evict_heap.len
	last := c.tenants[tidx].evict_heap[n - 1]
	c.tenants[tidx].evict_heap.trim(n - 1)
	c.blocks[bid].heap_pos = -1
	if pos < n - 1 {
		c.tenants[tidx].evict_heap[pos] = last
		c.blocks[last].heap_pos = pos
		c.evict_sift_up(tidx, pos)
		c.evict_sift_down(tidx, c.blocks[last].heap_pos)
	}
}

fn (c &RadixPrefixCache) find_tenant(tenant_id string) int {
	for i := 0; i < c.tenants.len; i++ {
		if c.tenants[i].active && c.tenants[i].tenant_id == tenant_id {
			return i
		}
	}
	return -1
}

fn (c &RadixPrefixCache) find_free_tenant_slot() int {
	for i := 0; i < c.tenants.len; i++ {
		if !c.tenants[i].active {
			return i
		}
	}
	return -1
}

fn (mut c RadixPrefixCache) release_tenant_if_idle(tidx int) {
	if tidx < 0 || tidx >= c.tenants.len || !c.tenants[tidx].active {
		return
	}
	if c.tenants[tidx].used_blocks == 0 && c.tenants[tidx].live_leases == 0 {
		free_str_owned(c.tenants[tidx].tenant_id)
		if c.tenants[tidx].evict_heap.cap > 0 {
			unsafe { c.tenants[tidx].evict_heap.free() }
		}
		c.tenants[tidx] = RadixTenantSlot{}
		c.active_tenants--
	}
}

fn (c &RadixPrefixCache) ns_find(scope RadixPrefixScope) int {
	h := radix_hash_scope(c.hash_seed, scope)
	mut slot := int(h & c.ns_hash_mask)
	for c.ns_hash_slots[slot].occupied {
		if c.ns_hash_slots[slot].hash == h {
			nid := c.ns_hash_slots[slot].ns_id
			if c.namespaces[nid].active && c.namespaces[nid].scope.equals(scope) {
				return nid
			}
		}
		slot = int((u64(slot) + u64(1)) & c.ns_hash_mask)
	}
	return -1
}

fn (mut c RadixPrefixCache) ns_hash_insert(h u64, ns_id int) {
	mut slot := int(h & c.ns_hash_mask)
	for c.ns_hash_slots[slot].occupied {
		slot = int((u64(slot) + u64(1)) & c.ns_hash_mask)
	}
	c.ns_hash_slots[slot] = RadixNsHashSlot{
		occupied: true
		hash:     h
		ns_id:    ns_id
	}
}

fn (mut c RadixPrefixCache) ns_hash_delete(h u64, ns_id int) {
	mut slot := int(h & c.ns_hash_mask)
	for c.ns_hash_slots[slot].occupied {
		if c.ns_hash_slots[slot].ns_id == ns_id {
			mut hole := slot
			mut cur := int((u64(slot) + u64(1)) & c.ns_hash_mask)
			for c.ns_hash_slots[cur].occupied {
				home := int(c.ns_hash_slots[cur].hash & c.ns_hash_mask)
				dh := (u64(hole) - u64(home)) & c.ns_hash_mask
				dc := (u64(cur) - u64(home)) & c.ns_hash_mask
				if dh < dc {
					c.ns_hash_slots[hole] = c.ns_hash_slots[cur]
					hole = cur
				}
				cur = int((u64(cur) + u64(1)) & c.ns_hash_mask)
			}
			c.ns_hash_slots[hole] = RadixNsHashSlot{}
			return
		}
		slot = int((u64(slot) + u64(1)) & c.ns_hash_mask)
	}
}

fn (mut c RadixPrefixCache) ensure_ns_capacity() ! {
	if c.free_ns_stack.len > 0 {
		return
	}
	old_cap := c.namespaces.len
	if old_cap >= c.effective_blocks {
		return errors.new_literal(err_cache_full, .limit_exceeded, 'radix namespace capacity exhausted')
	}
	mut new_cap := old_cap * 2
	if new_cap > c.effective_blocks {
		new_cap = c.effective_blocks
	}
	mut new_ns := []RadixNamespaceSlot{len: new_cap, cap: new_cap}
	for i := 0; i < old_cap; i++ {
		new_ns[i] = c.namespaces[i]
	}
	new_hash_cap := radix_next_pow2(new_cap * 2)
	mut new_hash := []RadixNsHashSlot{len: new_hash_cap, cap: new_hash_cap}
	new_mask := u64(new_hash_cap - 1)
	for i := 0; i < old_cap; i++ {
		if new_ns[i].active {
			mut slot := int(new_ns[i].hash & new_mask)
			for new_hash[slot].occupied {
				slot = int((u64(slot) + u64(1)) & new_mask)
			}
			new_hash[slot] = RadixNsHashSlot{
				occupied: true
				hash:     new_ns[i].hash
				ns_id:    i
			}
		}
	}
	added := new_cap - old_cap
	mut new_free := []int{len: added, cap: new_cap}
	unsafe { new_free.flags.set(.noslices) }
	for i := 0; i < added; i++ {
		new_free[i] = new_cap - 1 - i
	}
	unsafe {
		c.namespaces.free()
		c.ns_hash_slots.free()
		c.free_ns_stack.free()
	}
	c.namespaces = new_ns
	c.ns_hash_slots = new_hash
	c.ns_hash_mask = new_mask
	c.free_ns_stack = new_free
}

fn (mut c RadixPrefixCache) ns_create(scope RadixPrefixScope) int {
	n := c.free_ns_stack.len
	nid := c.free_ns_stack[n - 1]
	c.free_ns_stack.trim(n - 1)
	h := radix_hash_scope(c.hash_seed, scope)
	c.namespaces[nid] = RadixNamespaceSlot{
		active:      true
		scope:       clone_radix_scope(scope)
		hash:        h
		child_count: 0
	}
	c.ns_hash_insert(h, nid)
	return nid
}

fn (mut c RadixPrefixCache) ns_release_if_empty(ns_id int) {
	if ns_id < 0 || ns_id >= c.namespaces.len || !c.namespaces[ns_id].active {
		return
	}
	if c.namespaces[ns_id].child_count == 0 {
		h := c.namespaces[ns_id].hash
		c.ns_hash_delete(h, ns_id)
		free_str_owned(c.namespaces[ns_id].scope.tenant_id)
		c.namespaces[ns_id] = RadixNamespaceSlot{}
		c.free_ns_stack << ns_id
	}
}

fn (c &RadixPrefixCache) edge_find(parent_id int, toks []u32, off int) int {
	b := int(c.cfg.block_spec.block_tokens)
	h := radix_hash_edge(c.hash_seed, parent_id, toks, off, b)
	mut slot := int(h & c.edge_mask)
	for c.edge_slots[slot].occupied {
		if c.edge_slots[slot].hash == h && c.edge_slots[slot].parent_id == parent_id {
			cid := c.edge_slots[slot].child_id
			if radix_tokens_equal(c.tokens_buf, cid * b, toks, off, b) {
				return cid
			}
		}
		slot = int((u64(slot) + u64(1)) & c.edge_mask)
	}
	return -1
}

fn (mut c RadixPrefixCache) edge_insert(parent_id int, child_id int) {
	b := int(c.cfg.block_spec.block_tokens)
	h := radix_hash_edge(c.hash_seed, parent_id, c.tokens_buf, child_id * b, b)
	mut slot := int(h & c.edge_mask)
	for c.edge_slots[slot].occupied {
		slot = int((u64(slot) + u64(1)) & c.edge_mask)
	}
	c.edge_slots[slot] = RadixEdgeSlot{
		occupied:  true
		parent_id: parent_id
		hash:      h
		child_id:  child_id
	}
}

fn (mut c RadixPrefixCache) edge_delete(parent_id int, child_id int) {
	b := int(c.cfg.block_spec.block_tokens)
	h := radix_hash_edge(c.hash_seed, parent_id, c.tokens_buf, child_id * b, b)
	mut slot := int(h & c.edge_mask)
	for c.edge_slots[slot].occupied {
		if c.edge_slots[slot].child_id == child_id && c.edge_slots[slot].parent_id == parent_id {
			mut hole := slot
			mut cur := int((u64(slot) + u64(1)) & c.edge_mask)
			for c.edge_slots[cur].occupied {
				home := int(c.edge_slots[cur].hash & c.edge_mask)
				dh := (u64(hole) - u64(home)) & c.edge_mask
				dc := (u64(cur) - u64(home)) & c.edge_mask
				if dh < dc {
					c.edge_slots[hole] = c.edge_slots[cur]
					hole = cur
				}
				cur = int((u64(cur) + u64(1)) & c.edge_mask)
			}
			c.edge_slots[hole] = RadixEdgeSlot{}
			return
		}
		slot = int((u64(slot) + u64(1)) & c.edge_mask)
	}
}

fn (mut c RadixPrefixCache) evict_one_for_tenant(tidx int) int {
	if c.tenants[tidx].evict_heap.len == 0 {
		return -1
	}
	bid := c.tenants[tidx].evict_heap[0]
	c.evict_heap_remove(tidx, bid)
	pid := c.blocks[bid].parent_id
	ns_id := c.blocks[bid].ns_id
	c.edge_delete(pid, bid)
	if pid >= 0 {
		c.blocks[pid].child_count--
		if c.blocks[pid].child_count == 0 && c.blocks[pid].pin_count == 0 {
			c.evict_heap_push(tidx, pid)
		}
	} else {
		c.namespaces[ns_id].child_count--
		c.ns_release_if_empty(ns_id)
	}
	c.blocks[bid] = RadixBlockSlot{
		heap_pos: -1
	}
	c.used_blocks--
	c.published_blocks--
	c.tenants[tidx].used_blocks--
	c.tenants[tidx].unpinned_blocks--
	c.evictions++
	c.free_heap_push(bid)
	return bid
}

fn (c &RadixPrefixCache) validate_lookup_inputs(scope RadixPrefixScope, tokens []u32) ! {
	if !c.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'radix prefix cache is not initialized')
	}
	scope.validate()!
	if !scope.block_spec.equals(c.cfg.block_spec) {
		return errors.new_literal(err_invalid_key, .invalid_input, 'radix prefix scope block_spec mismatch')
	}
	if tokens.len == 0 {
		return errors.new_literal(err_invalid_input, .invalid_input, 'tokens must not be empty')
	}
	if u64(tokens.len) > u64(max_u32) {
		return errors.new_literal(err_overflow, .invalid_input, 'token count exceeds u32')
	}
}

// lookup_prefix performs a read-only longest contiguous published prefix lookup
// within scope without mutating cache state or LRU timestamps.
pub fn (c &RadixPrefixCache) lookup_prefix(scope RadixPrefixScope, tokens []u32) !RadixPrefixMatch {
	c.validate_lookup_inputs(scope, tokens)!
	ns_id := c.ns_find(scope)
	if ns_id < 0 {
		return RadixPrefixMatch{}
	}
	b := int(c.cfg.block_spec.block_tokens)
	full_blocks := tokens.len / b
	mut parent := -(ns_id + 1)
	mut matched := 0
	for ord := 0; ord < full_blocks; ord++ {
		cid := c.edge_find(parent, tokens, ord * b)
		if cid < 0 {
			break
		}
		matched++
		parent = cid
	}
	return RadixPrefixMatch{
		matched_blocks: matched
		matched_tokens: u32(matched) * c.cfg.block_spec.block_tokens
	}
}

// lookup_prefix_into performs a read-only longest contiguous published prefix lookup
// and writes the matched physical block IDs into out_block_ids (failing closed without
// mutating out_block_ids if out_block_ids.len < matched_blocks).
pub fn (c &RadixPrefixCache) lookup_prefix_into(scope RadixPrefixScope, tokens []u32, mut out_block_ids []int) !RadixPrefixMatch {
	c.validate_lookup_inputs(scope, tokens)!
	ns_id := c.ns_find(scope)
	if ns_id < 0 {
		return RadixPrefixMatch{}
	}
	b := int(c.cfg.block_spec.block_tokens)
	full_blocks := tokens.len / b
	if out_block_ids.len < full_blocks {
		m := c.lookup_prefix(scope, tokens)!
		if m.matched_blocks > out_block_ids.len {
			return errors.new_literal(err_invalid_input, .invalid_input, 'out_block_ids buffer too small for prefix match')
		}
	}
	mut parent := -(ns_id + 1)
	mut matched := 0
	for ord := 0; ord < full_blocks; ord++ {
		cid := c.edge_find(parent, tokens, ord * b)
		if cid < 0 {
			break
		}
		out_block_ids[matched] = cid
		matched++
		parent = cid
	}
	return RadixPrefixMatch{
		matched_blocks: matched
		matched_tokens: u32(matched) * c.cfg.block_spec.block_tokens
	}
}

// acquire matches the longest contiguous published prefix for scope/tokens and pins
// physical blocks for the full prompt. Newly allocated suffix blocks remain private
// and unpublished until publish(mut lease) is called. Eviction is strictly tenant-local:
// a tenant can never hit or evict another tenant's blocks. All failures are atomic.
pub fn (mut c RadixPrefixCache) acquire(scope RadixPrefixScope, tokens []u32) !RadixLease {
	c.validate_lookup_inputs(scope, tokens)!
	btoks := u64(c.cfg.block_spec.block_tokens)
	b := int(btoks)
	needed_u64 := (u64(tokens.len) + btoks - u64(1)) / btoks
	if needed_u64 > u64(c.effective_blocks) || needed_u64 > u64(c.cfg.max_blocks_per_tenant) {
		return errors.new_literal(err_cache_full, .limit_exceeded, 'requested blocks exceed cache or tenant capacity')
	}
	needed_blocks := int(needed_u64)
	full_blocks := tokens.len / b
	if c.lease_slots.free_count() <= 0 {
		return errors.new_literal(err_cache_full, .limit_exceeded, 'no free lease slots available')
	}
	if c.next_lease_id == 0 || c.next_lease_id == max_u64 {
		return errors.new_literal(err_overflow, .limit_exceeded, 'radix lease id sequence exhausted')
	}

	mut tidx := c.find_tenant(scope.tenant_id)
	if tidx < 0 && c.active_tenants >= c.cfg.max_tenants {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'max_tenants exceeded')
	}

	// Read-only prefix match phase.
	mut block_ids := []int{cap: needed_blocks}
	unsafe { block_ids.flags.set(.noslices) }
	mut ok := false
	defer {
		if !ok && block_ids.cap > 0 {
			unsafe { block_ids.free() }
		}
	}
	ns_id := c.ns_find(scope)
	if ns_id >= 0 && full_blocks > 0 {
		mut parent := -(ns_id + 1)
		for ord := 0; ord < full_blocks; ord++ {
			cid := c.edge_find(parent, tokens, ord * b)
			if cid < 0 {
				break
			}
			block_ids << cid
			parent = cid
		}
	}
	matched_len := block_ids.len
	extra_needed := needed_blocks - matched_len

	// Exact atomic preflight for tenant-local eviction & global free capacity.
	tenant_used := if tidx >= 0 { c.tenants[tidx].used_blocks } else { 0 }
	tenant_unpinned := if tidx >= 0 { c.tenants[tidx].unpinned_blocks } else { 0 }
	mut unpinned_in_match := 0
	for i := 0; i < matched_len; i++ {
		if c.blocks[block_ids[i]].pin_count == 0 {
			unpinned_in_match++
		}
	}
	evictable_after_pin := tenant_unpinned - unpinned_in_match
	need_quota := tenant_used + extra_needed - c.cfg.max_blocks_per_tenant
	global_free := c.effective_blocks - c.used_blocks
	need_global := extra_needed - global_free
	mut evictions_needed := if need_quota > need_global { need_quota } else { need_global }
	if evictions_needed < 0 {
		evictions_needed = 0
	}
	if evictions_needed > 0 {
		if c.cfg.eviction == .reject_when_full || evictable_after_pin < evictions_needed {
			return errors.new_literal(err_cache_full, .limit_exceeded, 'radix prefix cache full: insufficient tenant-local unpinned blocks')
		}
	}

	// Pre-allocate lease owned strings/scope before mutating any cache state.
	cloned_scope := clone_radix_scope(scope)
	lease_tenant := clone_str_owned(scope.tenant_id)
	defer {
		if !ok {
			free_str_owned(cloned_scope.tenant_id)
			free_str_owned(lease_tenant)
		}
	}

	// Commit phase (infallible after preflight).
	if tidx < 0 {
		tidx = c.find_free_tenant_slot()
		init_hcap := if c.cfg.max_blocks_per_tenant < 16 {
			c.cfg.max_blocks_per_tenant
		} else {
			16
		}
		mut eheap := []int{cap: init_hcap}
		unsafe { eheap.flags.set(.noslices) }
		c.tenants[tidx] = RadixTenantSlot{
			active:     true
			tenant_id:  clone_str_owned(scope.tenant_id)
			evict_heap: eheap
		}
		c.active_tenants++
	}
	mut target_hcap := tenant_used + extra_needed
	if target_hcap > c.cfg.max_blocks_per_tenant {
		target_hcap = c.cfg.max_blocks_per_tenant
	}
	c.ensure_evict_heap_cap(tidx, target_hcap)

	c.tick++
	if matched_len > 0 {
		c.hits++
	} else {
		c.misses++
	}
	c.matched_blocks_total += u64(matched_len)
	c.requested_blocks_total += u64(needed_blocks)
	c.prefill_tokens_saved += u64(matched_len) * btoks

	// Pin matched prefix blocks BEFORE evicting so matched blocks cannot be chosen as victims.
	for i := 0; i < matched_len; i++ {
		bid := block_ids[i]
		if c.blocks[bid].pin_count == 0 {
			c.tenants[tidx].unpinned_blocks--
			c.pinned_blocks++
			if c.blocks[bid].heap_pos >= 0 {
				c.evict_heap_remove(tidx, bid)
			}
		}
		c.blocks[bid].pin_count++
		c.blocks[bid].last_access = c.tick
	}

	for _ in 0 .. evictions_needed {
		_ = c.evict_one_for_tenant(tidx)
	}

	for ord := matched_len; ord < needed_blocks; ord++ {
		bid := c.free_heap_pop()
		if ord < full_blocks {
			base_dst := bid * b
			base_src := ord * b
			for j := 0; j < b; j++ {
				c.tokens_buf[base_dst + j] = tokens[base_src + j]
			}
		}
		c.blocks[bid] = RadixBlockSlot{
			occupied:     true
			published:    false
			tenant_idx:   tidx
			ns_id:        -1
			parent_id:    -1
			child_count:  0
			pin_count:    1
			last_access:  c.tick
			inserted_seq: c.tick
			heap_pos:     -1
		}
		c.used_blocks++
		c.pinned_blocks++
		c.tenants[tidx].used_blocks++
		block_ids << bid
	}

	lease_id := c.next_lease_id
	c.next_lease_id++
	rec := RadixLeaseRecord{
		lease_id:       lease_id
		tenant_idx:     tidx
		block_ids:      block_ids
		matched_prefix: matched_len
		full_blocks:    full_blocks
		total_tokens:   u32(tokens.len)
	}
	// Preflight guarantees lease_slots.free_count() > 0 with .wrap_nonzero, so insert cannot fail.
	h := c.lease_slots.insert(rec) or {
		errors.destroy_error(err)
		return errors.new_literal(err_cache_full, .limit_exceeded, 'failed to insert radix lease record')
	}
	slot_idx := int(h.index())
	c.lease_scopes[slot_idx] = cloned_scope
	c.lease_published[slot_idx] = false
	c.tenants[tidx].live_leases++
	c.live_lease_bytes += u64(block_ids.cap) * u64(sizeof(int)) + u64(cloned_scope.tenant_id.len)
	ok = true
	return RadixLease{
		cache_id:         c.cache_id
		lease_id:         lease_id
		slot:             h
		tenant:           lease_tenant
		allocated_blocks: needed_blocks
		prefix_hits:      matched_len
		published_blocks: matched_len
		total_tokens:     u32(tokens.len)
		initialized:      true
	}
}

// publish commits the complete suffix blocks of an active lease into the radix tree,
// making them eligible for contiguous same-domain prefix reuse. Incomplete trailing
// blocks (< block_tokens) are never published. Calling publish twice is idempotent.
pub fn (mut c RadixPrefixCache) publish(mut lease RadixLease) !int {
	if !c.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'radix prefix cache is not initialized')
	}
	if !lease.initialized || lease.lease_id == 0 {
		return errors.new_literal(err_stale_lease, .conflict, 'stale lease')
	}
	if lease.cache_id != c.cache_id {
		return errors.new_literal(err_store_mismatch, .conflict, 'lease belongs to different radix prefix cache')
	}
	rec := c.lease_slots.get(lease.slot) or {
		return errors.new_literal(err_stale_lease, .conflict, 'stale lease')
	}
	if rec.lease_id != lease.lease_id {
		return errors.new_literal(err_stale_lease, .conflict, 'stale lease')
	}
	slot_idx := int(lease.slot.index())
	if c.lease_published[slot_idx] {
		return 0
	}
	if rec.matched_prefix >= rec.full_blocks {
		c.lease_published[slot_idx] = true
		return 0
	}

	scope := c.lease_scopes[slot_idx]
	b := int(c.cfg.block_spec.block_tokens)
	mut ns_id := c.ns_find(scope)
	if ns_id < 0 {
		c.ensure_ns_capacity()!
	}

	// Check whether the first candidate block already collides with a concurrent publish
	// before creating any namespace or advancing tick.
	first_bid := rec.block_ids[rec.matched_prefix]
	if ns_id >= 0 {
		first_parent := if rec.matched_prefix > 0 {
			rec.block_ids[rec.matched_prefix - 1]
		} else {
			-(ns_id + 1)
		}
		if c.edge_find(first_parent, c.tokens_buf, first_bid * b) >= 0 {
			c.lease_published[slot_idx] = true
			return 0
		}
	}

	if ns_id < 0 {
		ns_id = c.ns_create(scope)
	}
	c.tick++
	mut parent := if rec.matched_prefix > 0 {
		rec.block_ids[rec.matched_prefix - 1]
	} else {
		-(ns_id + 1)
	}
	mut newly_published := 0
	for ord := rec.matched_prefix; ord < rec.full_blocks; ord++ {
		bid := rec.block_ids[ord]
		if c.edge_find(parent, c.tokens_buf, bid * b) >= 0 {
			break
		}
		if parent >= 0 {
			c.blocks[parent].child_count++
		} else {
			c.namespaces[ns_id].child_count++
		}
		c.blocks[bid].published = true
		c.blocks[bid].ns_id = ns_id
		c.blocks[bid].parent_id = parent
		c.blocks[bid].child_count = 0
		c.blocks[bid].last_access = c.tick
		c.blocks[bid].inserted_seq = c.tick
		c.edge_insert(parent, bid)
		c.published_blocks++
		newly_published++
		parent = bid
	}
	c.lease_published[slot_idx] = true
	lease.published_blocks = rec.matched_prefix + newly_published
	return newly_published
}

// release unpins blocks held by lease once and invalidates the handle.
// Unpublished blocks are reclaimed immediately; published blocks remain cached
// until evicted by the owning tenant or reclaimed via evict_tenant.
pub fn (mut c RadixPrefixCache) release(mut lease RadixLease) ! {
	if !c.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'radix prefix cache is not initialized')
	}
	if !lease.initialized || lease.lease_id == 0 {
		return errors.new_literal(err_stale_lease, .conflict, 'stale or already released lease')
	}
	if lease.cache_id != c.cache_id {
		return errors.new_literal(err_store_mismatch, .conflict, 'lease belongs to different radix prefix cache')
	}
	peek_rec := c.lease_slots.get(lease.slot) or {
		return errors.new_literal(err_stale_lease, .conflict, 'stale lease')
	}
	if peek_rec.lease_id != lease.lease_id {
		return errors.new_literal(err_stale_lease, .conflict, 'stale lease')
	}
	slot_idx := int(lease.slot.index())
	rec := c.lease_slots.remove(lease.slot) or {
		errors.destroy_error(err)
		return errors.new_literal(err_stale_lease, .conflict, 'stale lease')
	}
	tidx := rec.tenant_idx
	c.tenants[tidx].live_leases--
	for i := rec.block_ids.len - 1; i >= 0; i-- {
		bid := rec.block_ids[i]
		if bid >= 0 && bid < c.blocks.len && c.blocks[bid].pin_count > 0 {
			c.blocks[bid].pin_count--
			if c.blocks[bid].pin_count == 0 {
				c.pinned_blocks--
				if !c.blocks[bid].published {
					c.blocks[bid] = RadixBlockSlot{
						heap_pos: -1
					}
					c.used_blocks--
					c.tenants[tidx].used_blocks--
					c.free_heap_push(bid)
				} else {
					c.tenants[tidx].unpinned_blocks++
					if c.blocks[bid].child_count == 0 {
						c.evict_heap_push(tidx, bid)
					}
				}
			}
		}
	}
	rec_bytes := u64(rec.block_ids.cap) * u64(sizeof(int)) +
		u64(c.lease_scopes[slot_idx].tenant_id.len)
	if c.live_lease_bytes >= rec_bytes {
		c.live_lease_bytes -= rec_bytes
	} else {
		c.live_lease_bytes = 0
	}
	free_str_owned(c.lease_scopes[slot_idx].tenant_id)
	c.lease_scopes[slot_idx] = RadixPrefixScope{}
	c.lease_published[slot_idx] = false
	if rec.block_ids.cap > 0 {
		unsafe { rec.block_ids.free() }
	}
	c.release_tenant_if_idle(tidx)
	lease.destroy()
}

// evict_tenant reclaims all unpinned published blocks belonging exclusively to tenant_id,
// leaving pinned blocks and all other tenants' blocks untouched.
pub fn (mut c RadixPrefixCache) evict_tenant(tenant_id string) !int {
	if !c.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'radix prefix cache is not initialized')
	}
	if !ai.is_safe_id(tenant_id) {
		return errors.new_literal(err_invalid_key, .invalid_input, 'invalid tenant_id')
	}
	tidx := c.find_tenant(tenant_id)
	if tidx < 0 {
		return 0
	}
	mut evicted := 0
	for c.tenants[tidx].evict_heap.len > 0 {
		if c.evict_one_for_tenant(tidx) < 0 {
			break
		}
		evicted++
	}
	c.release_tenant_if_idle(tidx)
	return evicted
}

// stats returns live occupancy, radix index byte footprint, hit/miss totals,
// saved prefill tokens, and eviction counters.
pub fn (c &RadixPrefixCache) stats() RadixPrefixCacheStats {
	if !c.initialized {
		return RadixPrefixCacheStats{}
	}
	mut idx_bytes := u64(c.tokens_buf.cap) * u64(sizeof(u32)) +
		u64(c.blocks.cap) * u64(sizeof(RadixBlockSlot)) +
		u64(c.edge_slots.cap) * u64(sizeof(RadixEdgeSlot)) +
		u64(c.free_heap.cap) * u64(sizeof(int)) +
		u64(c.tenants.cap) * u64(sizeof(RadixTenantSlot)) +
		u64(c.namespaces.cap) * u64(sizeof(RadixNamespaceSlot)) +
		u64(c.free_ns_stack.cap) * u64(sizeof(int)) +
		u64(c.ns_hash_slots.cap) * u64(sizeof(RadixNsHashSlot)) +
		u64(c.lease_slots.cap()) * u64(sizeof(RadixLeaseRecord)) +
		u64(c.lease_scopes.cap) * u64(sizeof(RadixPrefixScope)) +
		u64(c.lease_published.cap) * u64(sizeof(bool)) + c.live_lease_bytes
	for i := 0; i < c.tenants.len; i++ {
		if c.tenants[i].active {
			idx_bytes += u64(c.tenants[i].evict_heap.cap) * u64(sizeof(int)) +
				u64(c.tenants[i].tenant_id.len)
		}
	}
	for i := 0; i < c.namespaces.len; i++ {
		if c.namespaces[i].active {
			idx_bytes += u64(c.namespaces[i].scope.tenant_id.len)
		}
	}
	return RadixPrefixCacheStats{
		used_blocks:            c.used_blocks
		free_blocks:            c.effective_blocks - c.used_blocks
		pinned_blocks:          c.pinned_blocks
		published_blocks:       c.published_blocks
		used_bytes:             u64(c.used_blocks) * c.block_bytes
		index_bytes:            idx_bytes
		hits:                   c.hits
		misses:                 c.misses
		matched_blocks_total:   c.matched_blocks_total
		requested_blocks_total: c.requested_blocks_total
		prefill_tokens_saved:   c.prefill_tokens_saved
		evictions:              c.evictions
		live_leases:            c.lease_slots.len()
		active_tenants:         c.active_tenants
	}
}

// destroy releases all RadixPrefixCache tables and buffers idempotently under -gc none.
pub fn (mut c RadixPrefixCache) destroy() {
	if !c.initialized {
		return
	}
	c.initialized = false
	mut it := c.lease_slots.iter()
	for {
		entry := it.next() or { break }
		slot_idx := int(entry.handle.index())
		if slot_idx >= 0 && slot_idx < c.lease_scopes.len {
			free_str_owned(c.lease_scopes[slot_idx].tenant_id)
			c.lease_scopes[slot_idx] = RadixPrefixScope{}
		}
		if entry.value.block_ids.cap > 0 {
			unsafe { entry.value.block_ids.free() }
		}
	}
	c.lease_slots.destroy()
	for i := 0; i < c.tenants.len; i++ {
		if c.tenants[i].active {
			free_str_owned(c.tenants[i].tenant_id)
			if c.tenants[i].evict_heap.cap > 0 {
				unsafe { c.tenants[i].evict_heap.free() }
			}
		}
	}
	for i := 0; i < c.namespaces.len; i++ {
		if c.namespaces[i].active {
			free_str_owned(c.namespaces[i].scope.tenant_id)
		}
	}
	unsafe {
		if c.tokens_buf.cap > 0 {
			c.tokens_buf.free()
		}
		if c.blocks.cap > 0 {
			c.blocks.free()
		}
		if c.edge_slots.cap > 0 {
			c.edge_slots.free()
		}
		if c.free_heap.cap > 0 {
			c.free_heap.free()
		}
		if c.tenants.cap > 0 {
			c.tenants.free()
		}
		if c.namespaces.cap > 0 {
			c.namespaces.free()
		}
		if c.free_ns_stack.cap > 0 {
			c.free_ns_stack.free()
		}
		if c.ns_hash_slots.cap > 0 {
			c.ns_hash_slots.free()
		}
		if c.lease_scopes.cap > 0 {
			c.lease_scopes.free()
		}
		if c.lease_published.cap > 0 {
			c.lease_published.free()
		}
	}
	c = RadixPrefixCache{}
}
