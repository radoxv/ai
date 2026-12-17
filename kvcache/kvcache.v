// Module kvcache implements a tenant- and model-isolated paged KV cache with
// prefix reuse, generational single-release leases, and explicit eviction policy.
// Renamed from catalog surface ai.cache to avoid shadowing vlib/cache.
module kvcache

import ai
import base.errors
import collections.slots
import inspect
import memory
import tensor

// Local stable error codes for module ai.kvcache (150300..150399).
pub const err_invalid_config = 150301
pub const err_uninitialized = 150302
pub const err_invalid_key = 150303
pub const err_cache_full = 150304
pub const err_stale_lease = 150305
pub const err_store_mismatch = 150306
pub const err_overflow = 150307
pub const err_limit_exceeded = 150308
pub const err_invalid_input = 150309
pub const err_not_implemented = 150399

// EvictionPolicy selects how unpinned KV blocks are reclaimed under memory pressure.
// Zero value .unset fails closed.
pub enum EvictionPolicy {
	unset
	lru
	fifo
	reject_when_full
}

// PrefixKey uniquely scopes cached KV prefixes to tenant, model, tokenizer, and quantization.
pub struct PrefixKey {
pub:
	tenant_id        string
	model_digest     inspect.Digest
	tokenizer_digest inspect.Digest
	quantization     ai.QuantizationKind
	prefix_hash      inspect.Digest
	prefix_tokens    u32
}

// KvBlockSpec defines paged KV block geometry and element dtype.
pub struct KvBlockSpec {
pub:
	block_tokens u32
	num_layers   u32
	num_kv_heads u32
	head_dim     u32
	dtype        tensor.DType
}

// KvCacheConfig configures block geometry, block/byte limits, eviction policy, and tenant ceiling.
pub struct KvCacheConfig {
pub:
	block_spec      KvBlockSpec
	max_blocks      int
	max_total_bytes u64
	eviction        EvictionPolicy
	max_tenants     int
}

// CacheLease is a generational single-release handle owning pinned KV page-table entries.
pub struct CacheLease {
mut:
	cache_id         u64
	slot             slots.Handle
	tenant           string
	allocated_blocks int
	prefix_hits      int
	initialized      bool
}

// KvCacheStats reports live occupancy, byte footprint, hit/miss, and eviction counters.
pub struct KvCacheStats {
pub:
	used_blocks   int
	free_blocks   int
	pinned_blocks int
	used_bytes    u64
	hits          u64
	misses        u64
	evictions     u64
	live_leases   int
}

struct KvBlockSlot {
mut:
	occupied       bool
	pin_count      int
	last_access    u64
	inserted_seq   u64
	prefix_key     PrefixKey
	has_prefix     bool
	prefix_ordinal int
}

struct LeaseRecord {
mut:
	active     bool
	tenant_id  string
	block_ids  []int
	total_toks u32
}

// KvCache manages paged KV blocks with strict tenant isolation and prefix reuse.
pub struct KvCache {
mut:
	initialized bool
	cache_id    u64
	cfg         KvCacheConfig
	block_bytes u64
	tick        u64
	blocks      []KvBlockSlot
	lease_slots slots.SlotMap[LeaseRecord]
	hits        u64
	misses      u64
	evictions   u64
}

fn clone_str_owned(s string) string {
	return if s == '' { '' } else { s.clone() }
}

fn free_str_owned(s string) {
	if s != '' {
		unsafe { s.free() }
	}
}

fn clone_prefix_key(k PrefixKey) PrefixKey {
	return PrefixKey{
		tenant_id:        clone_str_owned(k.tenant_id)
		model_digest:     k.model_digest
		tokenizer_digest: k.tokenizer_digest
		quantization:     k.quantization
		prefix_hash:      k.prefix_hash
		prefix_tokens:    k.prefix_tokens
	}
}

fn (c &KvCache) tenant_allowed(tenant_id string) bool {
	mut distinct := []string{cap: c.cfg.max_tenants}
	defer {
		if distinct.cap > 0 {
			unsafe { distinct.free() }
		}
	}
	mut it := c.lease_slots.iter()
	for {
		entry := it.next() or { break }
		tid := entry.value.tenant_id
		if tid == tenant_id {
			return true
		}
		mut found := false
		for d in distinct {
			if d == tid {
				found = true
				break
			}
		}
		if !found {
			if distinct.len >= c.cfg.max_tenants {
				return false
			}
			distinct << clone_str_owned(tid)
		}
	}
	for b in c.blocks {
		if b.occupied && b.has_prefix {
			tid := b.prefix_key.tenant_id
			if tid == tenant_id {
				return true
			}
			mut found := false
			for d in distinct {
				if d == tid {
					found = true
					break
				}
			}
			if !found {
				if distinct.len >= c.cfg.max_tenants {
					return false
				}
				distinct << clone_str_owned(tid)
			}
		}
	}
	return distinct.len < c.cfg.max_tenants
}

fn (c &KvCache) count_free_and_unpinned(excluded []int) (int, int) {
	mut free_cnt := 0
	mut unpinned_cnt := 0
	for i := 0; i < c.blocks.len; i++ {
		if !c.blocks[i].occupied {
			free_cnt++
			continue
		}
		if c.blocks[i].pin_count == 0 {
			mut is_excl := false
			for ex in excluded {
				if ex == i {
					is_excl = true
					break
				}
			}
			if !is_excl {
				unpinned_cnt++
			}
		}
	}
	return free_cnt, unpinned_cnt
}

fn (mut c KvCache) pick_and_evict_one(excluded []int) int {
	for i := 0; i < c.blocks.len; i++ {
		if !c.blocks[i].occupied {
			return i
		}
	}
	mut best_idx := -1
	mut best_metric := max_u64
	for i := 0; i < c.blocks.len; i++ {
		if !c.blocks[i].occupied || c.blocks[i].pin_count != 0 {
			continue
		}
		mut is_excl := false
		for ex in excluded {
			if ex == i {
				is_excl = true
				break
			}
		}
		if is_excl {
			continue
		}
		metric := if c.cfg.eviction == .lru {
			c.blocks[i].last_access
		} else {
			c.blocks[i].inserted_seq
		}
		if best_idx < 0 || metric < best_metric {
			best_idx = i
			best_metric = metric
		}
	}
	if best_idx >= 0 {
		free_str_owned(c.blocks[best_idx].prefix_key.tenant_id)
		c.blocks[best_idx] = KvBlockSlot{}
		c.evictions++
	}
	return best_idx
}

// validate verifies PrefixKey tenant isolation and digest fields.
pub fn (k PrefixKey) validate() ! {
	if !ai.is_safe_id(k.tenant_id) || !k.model_digest.is_valid()
		|| !k.tokenizer_digest.is_valid() || k.quantization == .unset
		|| !k.prefix_hash.is_valid() {
		return errors.new_literal(err_invalid_key, .invalid_input, 'invalid prefix key')
	}
}

// equals reports exact structural equality across tenant, model, tokenizer, quantization, and prefix.
pub fn (k PrefixKey) equals(other PrefixKey) bool {
	return k.tenant_id == other.tenant_id && k.quantization == other.quantization
		&& k.prefix_tokens == other.prefix_tokens && k.model_digest.equal(other.model_digest)
		&& k.tokenizer_digest.equal(other.tokenizer_digest)
		&& k.prefix_hash.equal(other.prefix_hash)
}

// validate verifies positive KvBlockSpec dimensions and valid dtype.
pub fn (s KvBlockSpec) validate() ! {
	if s.block_tokens == 0 || s.num_layers == 0 || s.num_kv_heads == 0 || s.head_dim == 0
		|| !s.dtype.is_valid() {
		return errors.new_literal(err_invalid_config, .invalid_input, 'kv block spec requires positive dimensions and valid dtype')
	}
}

// bytes_per_block computes exact KV bytes (K + V) per block with checked multiplication.
pub fn (s KvBlockSpec) bytes_per_block() !u64 {
	s.validate()!
	elem_bytes := s.dtype.byte_size() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid dtype')
	}
	mut total := memory.checked_mul_u64(u64(2), u64(s.block_tokens)) or {
		errors.destroy_error(err)
		return errors.new_literal(err_overflow, .invalid_input, 'kv block bytes overflow')
	}
	total = memory.checked_mul_u64(total, u64(s.num_layers)) or {
		errors.destroy_error(err)
		return errors.new_literal(err_overflow, .invalid_input, 'kv block bytes overflow')
	}
	total = memory.checked_mul_u64(total, u64(s.num_kv_heads)) or {
		errors.destroy_error(err)
		return errors.new_literal(err_overflow, .invalid_input, 'kv block bytes overflow')
	}
	total = memory.checked_mul_u64(total, u64(s.head_dim)) or {
		errors.destroy_error(err)
		return errors.new_literal(err_overflow, .invalid_input, 'kv block bytes overflow')
	}
	total = memory.checked_mul_u64(total, elem_bytes) or {
		errors.destroy_error(err)
		return errors.new_literal(err_overflow, .invalid_input, 'kv block bytes overflow')
	}
	return total
}

// validate verifies KvCacheConfig policies, block geometry, and byte ceilings.
pub fn (c KvCacheConfig) validate() ! {
	bbytes := c.block_spec.bytes_per_block()!
	if c.max_blocks <= 0 || c.max_total_bytes < bbytes || c.max_tenants <= 0
		|| c.eviction == .unset {
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid kvcache config')
	}
}

// is_valid reports whether CacheLease carries nonzero handle fields (check KvCache.is_lease_live for liveness).
pub fn (l CacheLease) is_valid() bool {
	return l.initialized && l.slot.is_valid()
}

// tenant_id returns the tenant scope owning this lease.
pub fn (l CacheLease) tenant_id() string {
	return l.tenant
}

// block_count returns the number of physical KV blocks pinned by this lease.
pub fn (l CacheLease) block_count() int {
	return l.allocated_blocks
}

// prefix_hit_blocks returns the number of blocks satisfied via tenant-isolated prefix reuse.
pub fn (l CacheLease) prefix_hit_blocks() int {
	return l.prefix_hits
}

// new_kv_cache constructs a bounded paged KvCache.
pub fn new_kv_cache(cfg KvCacheConfig) !KvCache {
	cfg.validate()!
	bbytes := cfg.block_spec.bytes_per_block()!
	byte_cap_blocks := cfg.max_total_bytes / bbytes
	effective_blocks := if byte_cap_blocks < u64(cfg.max_blocks) {
		int(byte_cap_blocks)
	} else {
		cfg.max_blocks
	}
	mut lslots := slots.new_slot_map[LeaseRecord](slots.SlotMapConfig{
		capacity:       effective_blocks
		max_generation: 1_000_000
		wrap_policy:    .wrap_nonzero
		zero_on_remove: false
	}) or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'failed to initialize lease slot map')
	}
	cid := lslots.store_id()
	blocks := []KvBlockSlot{len: effective_blocks, cap: effective_blocks}
	return KvCache{
		initialized: true
		cache_id:    cid
		cfg:         cfg
		block_bytes: bbytes
		blocks:      blocks
		lease_slots: lslots
	}
}

// is_valid reports whether KvCache is initialized.
pub fn (c &KvCache) is_valid() bool {
	return c.initialized
}

// is_lease_live verifies against KvCache's generational slot table that lease belongs to c and is active.
pub fn (c &KvCache) is_lease_live(lease CacheLease) bool {
	return c.initialized && lease.initialized && lease.cache_id == c.cache_id
		&& c.lease_slots.contains(lease.slot)
}

// lease_block_id_at returns the physical block ID at logical index for an active lease.
pub fn (c &KvCache) lease_block_id_at(lease CacheLease, index int) !int {
	if !c.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'kvcache is not initialized')
	}
	if !lease.initialized {
		return errors.new_literal(err_stale_lease, .conflict, 'stale lease')
	}
	if lease.cache_id != c.cache_id {
		return errors.new_literal(err_store_mismatch, .conflict, 'lease belongs to different kvcache')
	}
	rec := c.lease_slots.get(lease.slot) or {
		return errors.new_literal(err_stale_lease, .conflict, 'stale lease')
	}
	if index < 0 || index >= rec.block_ids.len {
		return errors.new_literal(err_invalid_input, .invalid_input, 'lease block index out of bounds')
	}
	return rec.block_ids[index]
}

// can_acquire_after_releasing reports whether acquire(key, total_tokens) can succeed after
// releasing victim without mutating cache state, LRU recency, or statistics.
pub fn (c &KvCache) can_acquire_after_releasing(victim CacheLease, key PrefixKey, total_tokens u32) bool {
	if !c.initialized || total_tokens == 0 || !victim.initialized || victim.cache_id != c.cache_id {
		return false
	}
	key.validate() or {
		errors.destroy_error(err)
		return false
	}
	victim_rec := c.lease_slots.get(victim.slot) or { return false }
	btoks := u64(c.cfg.block_spec.block_tokens)
	needed_u64 := (u64(total_tokens) + btoks - 1) / btoks
	max_by_bytes := c.cfg.max_total_bytes / c.block_bytes
	eff_max := if max_by_bytes < u64(c.cfg.max_blocks) {
		int(max_by_bytes)
	} else {
		c.cfg.max_blocks
	}
	if needed_u64 > u64(eff_max) {
		return false
	}
	needed_blocks := int(needed_u64)

	mut post_pin := []int{len: c.blocks.len, cap: c.blocks.len}
	mut post_occ := []bool{len: c.blocks.len, cap: c.blocks.len}
	unsafe {
		post_pin.flags.set(.noslices)
		post_occ.flags.set(.noslices)
	}
	defer {
		unsafe {
			if post_pin.cap > 0 {
				post_pin.free()
			}
			if post_occ.cap > 0 {
				post_occ.free()
			}
		}
	}
	for i := 0; i < c.blocks.len; i++ {
		post_pin[i] = c.blocks[i].pin_count
		post_occ[i] = c.blocks[i].occupied
	}
	for bid in victim_rec.block_ids {
		if bid >= 0 && bid < c.blocks.len && post_pin[bid] > 0 {
			post_pin[bid]--
			if post_pin[bid] == 0
				&& (!c.blocks[bid].has_prefix || c.cfg.eviction == .reject_when_full) {
				post_occ[bid] = false
			}
		}
	}

	// Verify tenant ceiling on the post-release state.
	mut tenant_ok := false
	mut distinct := []string{cap: c.cfg.max_tenants}
	defer {
		if distinct.cap > 0 {
			unsafe { distinct.free() }
		}
	}
	mut it := c.lease_slots.iter()
	for {
		entry := it.next() or { break }
		if entry.handle == victim.slot {
			continue
		}
		tid := entry.value.tenant_id
		if tid == key.tenant_id {
			tenant_ok = true
			break
		}
		mut found := false
		for d in distinct {
			if d == tid {
				found = true
				break
			}
		}
		if !found {
			if distinct.len >= c.cfg.max_tenants {
				return false
			}
			distinct << clone_str_owned(tid)
		}
	}
	if !tenant_ok {
		for i := 0; i < c.blocks.len; i++ {
			if post_occ[i] && c.blocks[i].has_prefix {
				tid := c.blocks[i].prefix_key.tenant_id
				if tid == key.tenant_id {
					tenant_ok = true
					break
				}
				mut found := false
				for d in distinct {
					if d == tid {
						found = true
						break
					}
				}
				if !found {
					if distinct.len >= c.cfg.max_tenants {
						return false
					}
					distinct << clone_str_owned(tid)
				}
			}
		}
	}
	if !tenant_ok && distinct.len >= c.cfg.max_tenants {
		return false
	}

	prefix_blocks_wanted := int(u64(key.prefix_tokens) / btoks)
	max_prefix_hits := if prefix_blocks_wanted < needed_blocks {
		prefix_blocks_wanted
	} else {
		needed_blocks
	}
	mut matched_ids := []int{cap: needed_blocks}
	unsafe { matched_ids.flags.set(.noslices) }
	defer {
		if matched_ids.cap > 0 {
			unsafe { matched_ids.free() }
		}
	}
	if max_prefix_hits > 0 {
		for ord := 0; ord < max_prefix_hits; ord++ {
			mut found_idx := -1
			for i := 0; i < c.blocks.len; i++ {
				if post_occ[i] && c.blocks[i].has_prefix
					&& c.blocks[i].prefix_ordinal == ord
					&& c.blocks[i].prefix_key.equals(key) {
					mut dup := false
					for m in matched_ids {
						if m == i {
							dup = true
							break
						}
					}
					if !dup {
						found_idx = i
						break
					}
				}
			}
			if found_idx < 0 {
				break
			}
			matched_ids << found_idx
		}
	}
	extra_needed := needed_blocks - matched_ids.len
	mut free_cnt := 0
	mut unpinned_cnt := 0
	for i := 0; i < c.blocks.len; i++ {
		if !post_occ[i] {
			free_cnt++
			continue
		}
		if post_pin[i] == 0 {
			mut is_excl := false
			for ex in matched_ids {
				if ex == i {
					is_excl = true
					break
				}
			}
			if !is_excl {
				unpinned_cnt++
			}
		}
	}
	if free_cnt >= extra_needed {
		return true
	}
	return c.cfg.eviction != .reject_when_full && free_cnt + unpinned_cnt >= extra_needed
}

// acquire pins blocks for total_tokens, reusing matching same-tenant/model prefixes when present.
pub fn (mut c KvCache) acquire(key PrefixKey, total_tokens u32) !CacheLease {
	if !c.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'kvcache is not initialized')
	}
	key.validate()!
	if total_tokens == 0 {
		return errors.new_literal(err_invalid_input, .invalid_input, 'total_tokens must be positive')
	}
	if !c.tenant_allowed(key.tenant_id) {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'max_tenants exceeded')
	}
	btoks := u64(c.cfg.block_spec.block_tokens)
	needed_u64 := (u64(total_tokens) + btoks - 1) / btoks
	max_by_bytes := c.cfg.max_total_bytes / c.block_bytes
	eff_max := if max_by_bytes < u64(c.cfg.max_blocks) {
		int(max_by_bytes)
	} else {
		c.cfg.max_blocks
	}
	if needed_u64 > u64(eff_max) {
		return errors.new_literal(err_cache_full, .limit_exceeded, 'requested blocks exceed cache capacity')
	}
	needed_blocks := int(needed_u64)
	if c.lease_slots.free_count() <= 0 {
		return errors.new_literal(err_cache_full, .limit_exceeded, 'no free lease slots available')
	}

	prefix_blocks_wanted := int(u64(key.prefix_tokens) / btoks)
	max_prefix_hits := if prefix_blocks_wanted < needed_blocks {
		prefix_blocks_wanted
	} else {
		needed_blocks
	}

	mut matched_ids := []int{cap: needed_blocks}
	mut ok := false
	defer {
		if !ok && matched_ids.cap > 0 {
			unsafe { matched_ids.free() }
		}
	}
	if max_prefix_hits > 0 {
		for ord := 0; ord < max_prefix_hits; ord++ {
			mut found_idx := -1
			for i := 0; i < c.blocks.len; i++ {
				if c.blocks[i].occupied && c.blocks[i].has_prefix
					&& c.blocks[i].prefix_ordinal == ord
					&& c.blocks[i].prefix_key.equals(key) {
					mut dup := false
					for m in matched_ids {
						if m == i {
							dup = true
							break
						}
					}
					if !dup {
						found_idx = i
						break
					}
				}
			}
			if found_idx < 0 {
				break
			}
			matched_ids << found_idx
		}
	}

	extra_needed := needed_blocks - matched_ids.len
	free_cnt, unpinned_cnt := c.count_free_and_unpinned(matched_ids)
	if free_cnt < extra_needed {
		if c.cfg.eviction == .reject_when_full || free_cnt + unpinned_cnt < extra_needed {
			return errors.new_literal(err_cache_full, .limit_exceeded, 'kvcache full: insufficient unpinned blocks')
		}
	}

	c.tick++
	if matched_ids.len > 0 {
		c.hits++
	} else {
		c.misses++
	}

	for bid in matched_ids {
		c.blocks[bid].pin_count++
		c.blocks[bid].last_access = c.tick
	}

	for _ in 0 .. extra_needed {
		idx := c.pick_and_evict_one(matched_ids)
		if idx < 0 {
			return errors.new_literal(err_cache_full, .limit_exceeded, 'kvcache eviction failed')
		}
		ord := matched_ids.len
		tag_prefix := ord < max_prefix_hits
		c.blocks[idx] = KvBlockSlot{
			occupied:       true
			pin_count:      1
			last_access:    c.tick
			inserted_seq:   c.tick
			prefix_key:     if tag_prefix { clone_prefix_key(key) } else { PrefixKey{} }
			has_prefix:     tag_prefix
			prefix_ordinal: if tag_prefix { ord } else { 0 }
		}
		matched_ids << idx
	}

	prefix_hit_count := needed_blocks - extra_needed
	rec := LeaseRecord{
		active:     true
		tenant_id:  clone_str_owned(key.tenant_id)
		block_ids:  matched_ids
		total_toks: total_tokens
	}
	h := c.lease_slots.insert(rec) or {
		errors.destroy_error(err)
		free_str_owned(rec.tenant_id)
		return errors.new_literal(err_cache_full, .limit_exceeded, 'failed to insert lease record')
	}
	ok = true
	return CacheLease{
		cache_id:         c.cache_id
		slot:             h
		tenant:           clone_str_owned(key.tenant_id)
		allocated_blocks: needed_blocks
		prefix_hits:      prefix_hit_count
		initialized:      true
	}
}

// append_tokens extends an active lease with additional tokens, allocating extra blocks as needed.
pub fn (mut c KvCache) append_tokens(mut lease CacheLease, extra_tokens u32) !int {
	if !c.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'kvcache is not initialized')
	}
	if !lease.initialized {
		return errors.new_literal(err_stale_lease, .conflict, 'stale lease')
	}
	if lease.cache_id != c.cache_id {
		return errors.new_literal(err_store_mismatch, .conflict, 'lease belongs to different kvcache')
	}
	if extra_tokens == 0 {
		return 0
	}
	rec := c.lease_slots.get(lease.slot) or {
		return errors.new_literal(err_stale_lease, .conflict, 'stale lease')
	}
	new_total := u64(rec.total_toks) + u64(extra_tokens)
	if new_total > u64(max_u32) {
		return errors.new_literal(err_overflow, .invalid_input, 'token count overflow')
	}
	btoks := u64(c.cfg.block_spec.block_tokens)
	new_needed_u64 := (new_total + btoks - 1) / btoks
	max_by_bytes := c.cfg.max_total_bytes / c.block_bytes
	eff_max := if max_by_bytes < u64(c.cfg.max_blocks) {
		int(max_by_bytes)
	} else {
		c.cfg.max_blocks
	}
	if new_needed_u64 > u64(eff_max) {
		return errors.new_literal(err_cache_full, .limit_exceeded, 'requested blocks exceed cache capacity')
	}
	new_needed := int(new_needed_u64)
	extra_blocks := new_needed - rec.block_ids.len
	if extra_blocks <= 0 {
		mut updated_ids := []int{len: rec.block_ids.len, cap: rec.block_ids.len}
		for i := 0; i < rec.block_ids.len; i++ {
			updated_ids[i] = rec.block_ids[i]
		}
		updated_rec := LeaseRecord{
			active:     true
			tenant_id:  clone_str_owned(rec.tenant_id)
			block_ids:  updated_ids
			total_toks: u32(new_total)
		}
		c.lease_slots.replace(lease.slot, updated_rec) or {
			errors.destroy_error(err)
			free_str_owned(updated_rec.tenant_id)
			if updated_ids.cap > 0 {
				unsafe { updated_ids.free() }
			}
			return errors.new_literal(err_stale_lease, .conflict, 'failed to update lease')
		}
		free_str_owned(rec.tenant_id)
		if rec.block_ids.cap > 0 {
			unsafe { rec.block_ids.free() }
		}
		return 0
	}

	free_cnt, unpinned_cnt := c.count_free_and_unpinned([]int{})
	if free_cnt < extra_blocks {
		if c.cfg.eviction == .reject_when_full || free_cnt + unpinned_cnt < extra_blocks {
			return errors.new_literal(err_cache_full, .limit_exceeded, 'kvcache full: insufficient unpinned blocks')
		}
	}

	c.tick++
	mut new_ids := []int{cap: new_needed}
	for bid in rec.block_ids {
		new_ids << bid
	}
	for _ in 0 .. extra_blocks {
		idx := c.pick_and_evict_one([]int{})
		if idx < 0 {
			if new_ids.cap > 0 {
				unsafe { new_ids.free() }
			}
			return errors.new_literal(err_cache_full, .limit_exceeded, 'kvcache eviction failed')
		}
		c.blocks[idx] = KvBlockSlot{
			occupied:     true
			pin_count:    1
			last_access:  c.tick
			inserted_seq: c.tick
		}
		new_ids << idx
	}
	updated_rec := LeaseRecord{
		active:     true
		tenant_id:  clone_str_owned(rec.tenant_id)
		block_ids:  new_ids
		total_toks: u32(new_total)
	}
	c.lease_slots.replace(lease.slot, updated_rec) or {
		errors.destroy_error(err)
		free_str_owned(updated_rec.tenant_id)
		if new_ids.cap > 0 {
			unsafe { new_ids.free() }
		}
		return errors.new_literal(err_stale_lease, .conflict, 'failed to update lease')
	}
	free_str_owned(rec.tenant_id)
	if rec.block_ids.cap > 0 {
		unsafe { rec.block_ids.free() }
	}
	lease.allocated_blocks = new_needed
	return extra_blocks
}

// release unpins blocks held by lease once and invalidates the handle.
// Double release or cross-cache release fails closed.
pub fn (mut c KvCache) release(mut lease CacheLease) ! {
	if !c.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'kvcache is not initialized')
	}
	if !lease.initialized {
		return errors.new_literal(err_stale_lease, .conflict, 'stale or already released lease')
	}
	if lease.cache_id != c.cache_id {
		return errors.new_literal(err_store_mismatch, .conflict, 'lease belongs to different kvcache')
	}
	rec := c.lease_slots.remove(lease.slot) or {
		errors.destroy_error(err)
		return errors.new_literal(err_stale_lease, .conflict, 'stale lease')
	}
	for bid in rec.block_ids {
		if bid >= 0 && bid < c.blocks.len && c.blocks[bid].pin_count > 0 {
			c.blocks[bid].pin_count--
			if c.blocks[bid].pin_count == 0
				&& (!c.blocks[bid].has_prefix || c.cfg.eviction == .reject_when_full) {
				free_str_owned(c.blocks[bid].prefix_key.tenant_id)
				c.blocks[bid] = KvBlockSlot{}
			}
		}
	}
	free_str_owned(rec.tenant_id)
	if rec.block_ids.cap > 0 {
		unsafe { rec.block_ids.free() }
	}
	lease.initialized = false
	free_str_owned(lease.tenant)
	lease = CacheLease{}
}

// evict_tenant reclaims all unpinned cached blocks belonging to tenant_id.
pub fn (mut c KvCache) evict_tenant(tenant_id string) !int {
	if !c.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'kvcache is not initialized')
	}
	if !ai.is_safe_id(tenant_id) {
		return errors.new_literal(err_invalid_key, .invalid_input, 'invalid tenant_id')
	}
	mut evicted := 0
	for i := 0; i < c.blocks.len; i++ {
		if c.blocks[i].occupied && c.blocks[i].pin_count == 0 && c.blocks[i].has_prefix
			&& c.blocks[i].prefix_key.tenant_id == tenant_id {
			free_str_owned(c.blocks[i].prefix_key.tenant_id)
			c.blocks[i] = KvBlockSlot{}
			evicted++
			c.evictions++
		}
	}
	return evicted
}

// stats returns current occupancy, byte usage, hit/miss, and eviction counters.
pub fn (c &KvCache) stats() KvCacheStats {
	if !c.initialized {
		return KvCacheStats{}
	}
	mut used := 0
	mut pinned := 0
	for b in c.blocks {
		if b.occupied {
			used++
			if b.pin_count > 0 {
				pinned++
			}
		}
	}
	return KvCacheStats{
		used_blocks:   used
		free_blocks:   c.blocks.len - used
		pinned_blocks: pinned
		used_bytes:    u64(used) * c.block_bytes
		hits:          c.hits
		misses:        c.misses
		evictions:     c.evictions
		live_leases:   c.lease_slots.len()
	}
}

// destroy releases KvCache internal tables idempotently under -gc none.
pub fn (mut c KvCache) destroy() {
	if !c.initialized {
		return
	}
	c.initialized = false
	mut it := c.lease_slots.iter()
	for {
		entry := it.next() or { break }
		free_str_owned(entry.value.tenant_id)
		if entry.value.block_ids.cap > 0 {
			unsafe { entry.value.block_ids.free() }
		}
	}
	c.lease_slots.destroy()
	for i := 0; i < c.blocks.len; i++ {
		free_str_owned(c.blocks[i].prefix_key.tenant_id)
	}
	if c.blocks.cap > 0 {
		unsafe { c.blocks.free() }
	}
	c.blocks = []KvBlockSlot{}
}
