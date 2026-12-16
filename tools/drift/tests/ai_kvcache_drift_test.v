module main

import ai
import ai.kvcache
import base.errors
import drift_v
import x.json2

fn make_kv_key(tenant string, model_name string, prefix_str string, prefix_tokens u32) kvcache.PrefixKey {
	return kvcache.PrefixKey{
		tenant_id:        tenant
		model_digest:     ai.digest_str(model_name)
		tokenizer_digest: ai.digest_str('tok-1')
		quantization:     .fp16
		prefix_hash:      ai.digest_str(prefix_str)
		prefix_tokens:    prefix_tokens
	}
}

fn make_kv_cfg(max_blocks int) kvcache.KvCacheConfig {
	spec := kvcache.KvBlockSpec{
		block_tokens: 16
		num_layers:   2
		num_kv_heads: 2
		head_dim:     8
		dtype:        .i16
	}
	bbytes := spec.bytes_per_block() or { u64(128) }
	return kvcache.KvCacheConfig{
		block_spec:      spec
		max_blocks:      max_blocks
		max_total_bytes: u64(max_blocks) * bbytes
		eviction:        .lru
		max_tenants:     4
	}
}

fn make_drift_radix_spec() kvcache.KvBlockSpec {
	return kvcache.KvBlockSpec{
		block_tokens: 4
		num_layers:   2
		num_kv_heads: 2
		head_dim:     8
		dtype:        .i16
	}
}

fn make_drift_radix_cfg(max_blocks int, per_tenant int, ev kvcache.EvictionPolicy) kvcache.RadixPrefixCacheConfig {
	spec := make_drift_radix_spec()
	bbytes := spec.bytes_per_block() or { u64(128) }
	return kvcache.RadixPrefixCacheConfig{
		block_spec:            spec
		max_blocks:            max_blocks
		max_blocks_per_tenant: per_tenant
		max_total_bytes:       u64(max_blocks) * bbytes
		eviction:              ev
		max_tenants:           4
	}
}

fn make_drift_radix_scope(tenant string, model string, tok string, q ai.QuantizationKind) kvcache.RadixPrefixScope {
	return kvcache.RadixPrefixScope{
		tenant_id:        tenant
		model_digest:     ai.digest_str(model)
		tokenizer_digest: ai.digest_str(tok)
		quantization:     q
		block_spec:       make_drift_radix_spec()
	}
}

fn make_drift_toks(seeds []u32, tail int) []u32 {
	total := seeds.len * 4 + tail
	mut out := []u32{len: total, cap: total}
	for i := 0; i < seeds.len; i++ {
		for j := 0; j < 4; j++ {
			out[i * 4 + j] = seeds[i] * u32(100) + u32(j + 1)
		}
	}
	for j := 0; j < tail; j++ {
		out[seeds.len * 4 + j] = u32(7000 + j)
	}
	return out
}

fn run_ai_kvcache_case(mut ctx drift_v.DriftContext, case_id string) ! {
	op := ctx.when_str(case_id, 'operation')!
	mut ok := true
	mut err_code := ''
	mut category := ''
	mut status := ''
	mut int_out := i64(0)
	mut int_sec := i64(0)
	mut bool_out := false
	mut bool_sec := false
	mut text_out := ''
	observed_writes := []string{}

	match op {
		'kv_zero_config' {
			zc := kvcache.KvCacheConfig{}
			if _ := zc.validate() {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'kv_prefix_reuse_same_tenant' {
			mut c := kvcache.new_kv_cache(make_kv_cfg(4))!
			defer {
				c.destroy()
			}
			k := make_kv_key('tenant-a', 'model-1', 'sys', 16)
			mut l1 := c.acquire(k, 32)!
			c.release(mut l1)!
			mut l2 := c.acquire(k, 32)!
			int_out = i64(l2.prefix_hit_blocks())
			bool_out = c.is_lease_live(l2)
			c.release(mut l2)!
		}
		'kv_cross_tenant_isolated' {
			mut c := kvcache.new_kv_cache(make_kv_cfg(4))!
			defer {
				c.destroy()
			}
			k1 := make_kv_key('tenant-a', 'model-1', 'sys', 16)
			mut l1 := c.acquire(k1, 16)!
			c.release(mut l1)!
			k2 := make_kv_key('tenant-b', 'model-1', 'sys', 16)
			mut l2 := c.acquire(k2, 16)!
			int_out = i64(l2.prefix_hit_blocks())
			bool_out = l2.tenant_id() == 'tenant-b'
			c.release(mut l2)!
		}
		'kv_cross_model_isolated' {
			mut c := kvcache.new_kv_cache(make_kv_cfg(4))!
			defer {
				c.destroy()
			}
			k1 := make_kv_key('tenant-a', 'model-1', 'sys', 16)
			mut l1 := c.acquire(k1, 16)!
			c.release(mut l1)!
			k2 := make_kv_key('tenant-a', 'model-2', 'sys', 16)
			mut l2 := c.acquire(k2, 16)!
			int_out = i64(l2.prefix_hit_blocks())
			c.release(mut l2)!
		}
		'kv_pinned_full_rejects' {
			mut c := kvcache.new_kv_cache(make_kv_cfg(2))!
			defer {
				c.destroy()
			}
			k1 := make_kv_key('t1', 'm1', 'p1', 16)
			mut l1 := c.acquire(k1, 32)!
			k2 := make_kv_key('t2', 'm1', 'p2', 16)
			if _ := c.acquire(k2, 16) {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			int_out = i64(c.stats().pinned_blocks)
			c.release(mut l1)!
		}
		'kv_double_release' {
			mut c := kvcache.new_kv_cache(make_kv_cfg(2))!
			defer {
				c.destroy()
			}
			k1 := make_kv_key('t1', 'm1', 'p1', 16)
			mut l1 := c.acquire(k1, 16)!
			c.release(mut l1)!
			if _ := c.release(mut l1) {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'kv_cross_store_release' {
			mut c1 := kvcache.new_kv_cache(make_kv_cfg(2))!
			defer {
				c1.destroy()
			}
			mut c2 := kvcache.new_kv_cache(make_kv_cfg(2))!
			defer {
				c2.destroy()
			}
			k1 := make_kv_key('t1', 'm1', 'p1', 16)
			mut l1 := c1.acquire(k1, 16)!
			if _ := c2.release(mut l1) {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			c1.release(mut l1)!
		}
		'kv_block_overflow' {
			spec := kvcache.KvBlockSpec{
				block_tokens: max_u32
				num_layers:   max_u32
				num_kv_heads: max_u32
				head_dim:     max_u32
				dtype:        .f64
			}
			if _ := spec.bytes_per_block() {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'kv_lru_eviction' {
			mut c := kvcache.new_kv_cache(make_kv_cfg(2))!
			defer {
				c.destroy()
			}
			k1 := make_kv_key('t1', 'm1', 'p1', 16)
			mut l1 := c.acquire(k1, 16)!
			c.release(mut l1)!
			k2 := make_kv_key('t2', 'm1', 'p2', 16)
			mut l2 := c.acquire(k2, 16)!
			c.release(mut l2)!
			k3 := make_kv_key('t3', 'm1', 'p3', 16)
			mut l3 := c.acquire(k3, 16)!
			st := c.stats()
			int_out = i64(st.evictions)
			bool_out = st.used_blocks + st.free_blocks == 2
			c.release(mut l3)!
		}
		'kv_radix_zero_config' {
			zc := kvcache.RadixPrefixCacheConfig{}
			if _ := zc.validate() {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			mut rc := kvcache.new_radix_prefix_cache(make_drift_radix_cfg(4, 2, .lru))!
			defer {
				rc.destroy()
			}
			bad_scope := kvcache.RadixPrefixScope{
				tenant_id:        't1'
				model_digest:     ai.digest_str('m1')
				tokenizer_digest: ai.digest_str('tok-1')
				quantization:     .fp16
				block_spec:       kvcache.KvBlockSpec{
					block_tokens: 4
					num_layers:   2
					num_kv_heads: 2
					head_dim:     16
					dtype:        .i16
				}
			}
			toks := [u32(1), 2, 3, 4]
			defer {
				unsafe { toks.free() }
			}
			if _ := rc.acquire(bad_scope, toks) {
				bool_out = false
			} else {
				bool_out = errors.code_of(err) == kvcache.err_invalid_key
				errors.destroy_error(err)
			}
		}
		'kv_radix_contiguous_publish' {
			mut rc := kvcache.new_radix_prefix_cache(make_drift_radix_cfg(12, 12, .lru))!
			defer {
				rc.destroy()
			}
			scope := make_drift_radix_scope('tenant-a', 'm1', 'tok-1', .fp16)
			seeds_a := [u32(1), 2, 3]
			toks_a := make_drift_toks(seeds_a, 2)
			defer {
				unsafe {
					seeds_a.free()
					toks_a.free()
				}
			}
			mut l1 := rc.acquire(scope, toks_a)!
			m_unpub := rc.lookup_prefix(scope, toks_a)!
			bool_out = m_unpub.matched_blocks == 0
			pub_cnt := rc.publish(mut l1)!
			int_out = i64(pub_cnt)
			b0 := rc.lease_block_id_at(l1, 0)!
			b1 := rc.lease_block_id_at(l1, 1)!

			seeds_gap := [u32(1), 9, 3]
			toks_gap := make_drift_toks(seeds_gap, 0)
			defer {
				unsafe {
					seeds_gap.free()
					toks_gap.free()
				}
			}
			m_gap := rc.lookup_prefix(scope, toks_gap)!
			int_sec = i64(m_gap.matched_blocks)

			seeds_br := [u32(1), 2, 4]
			toks_br := make_drift_toks(seeds_br, 0)
			defer {
				unsafe {
					seeds_br.free()
					toks_br.free()
				}
			}
			mut l2 := rc.acquire(scope, toks_br)!
			bool_sec = l2.prefix_hit_blocks() == 2 && rc.lease_block_id_at(l2, 0)! == b0
				&& rc.lease_block_id_at(l2, 1)! == b1
			rc.release(mut l2)!
			rc.release(mut l1)!
		}
		'kv_radix_tenant_isolation' {
			mut rc := kvcache.new_radix_prefix_cache(make_drift_radix_cfg(4, 4, .lru))!
			defer {
				rc.destroy()
			}
			sa := make_drift_radix_scope('tenant-a', 'm1', 'tok-1', .fp16)
			sb := make_drift_radix_scope('tenant-b', 'm1', 'tok-1', .fp16)
			sa_m2 := make_drift_radix_scope('tenant-a', 'm2', 'tok-1', .fp16)
			sa_t2 := make_drift_radix_scope('tenant-a', 'm1', 'tok-2', .fp16)
			sa_q2 := make_drift_radix_scope('tenant-a', 'm1', 'tok-1', .bf16)
			seeds4 := [u32(1), 2, 3, 4]
			toks4 := make_drift_toks(seeds4, 0)
			seeds1 := [u32(9)]
			toks1 := make_drift_toks(seeds1, 0)
			defer {
				unsafe {
					seeds4.free()
					toks4.free()
					seeds1.free()
					toks1.free()
				}
			}
			mut la := rc.acquire(sa, toks4)!
			_ = rc.publish(mut la)!
			rc.release(mut la)!

			int_out = i64((rc.lookup_prefix(sb, toks4)!).matched_blocks)
			bool_out = (rc.lookup_prefix(sa_m2, toks4)!).matched_blocks == 0
				&& (rc.lookup_prefix(sa_t2, toks4)!).matched_blocks == 0
				&& (rc.lookup_prefix(sa_q2, toks4)!).matched_blocks == 0
			if _ := rc.acquire(sb, toks1) {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			int_sec = i64((rc.lookup_prefix(sa, toks4)!).matched_blocks)
			bool_sec = rc.stats().evictions == 0
		}
		'kv_radix_lru_fifo_eviction' {
			scope := make_drift_radix_scope('t1', 'm1', 'tok-1', .fp16)
			sa := [u32(10)]
			sb := [u32(20)]
			sc := [u32(30)]
			ta := make_drift_toks(sa, 0)
			tb := make_drift_toks(sb, 0)
			tc := make_drift_toks(sc, 0)
			defer {
				unsafe {
					sa.free()
					sb.free()
					sc.free()
					ta.free()
					tb.free()
					tc.free()
				}
			}
			mut clru := kvcache.new_radix_prefix_cache(make_drift_radix_cfg(2, 2, .lru))!
			defer {
				clru.destroy()
			}
			mut la1 := clru.acquire(scope, ta)!
			_ = clru.publish(mut la1)!
			clru.release(mut la1)!
			mut lb1 := clru.acquire(scope, tb)!
			_ = clru.publish(mut lb1)!
			clru.release(mut lb1)!
			mut lt1 := clru.acquire(scope, ta)!
			clru.release(mut lt1)!
			mut lc1 := clru.acquire(scope, tc)!
			_ = clru.publish(mut lc1)!
			clru.release(mut lc1)!
			st_lru := clru.stats()
			int_out = i64(st_lru.evictions)
			bool_out = (clru.lookup_prefix(scope, ta)!).matched_blocks == 1
				&& (clru.lookup_prefix(scope, tb)!).matched_blocks == 0
				&& st_lru.used_blocks + st_lru.free_blocks == 2

			mut cfifo := kvcache.new_radix_prefix_cache(make_drift_radix_cfg(2, 2, .fifo))!
			defer {
				cfifo.destroy()
			}
			mut la2 := cfifo.acquire(scope, ta)!
			_ = cfifo.publish(mut la2)!
			cfifo.release(mut la2)!
			mut lb2 := cfifo.acquire(scope, tb)!
			_ = cfifo.publish(mut lb2)!
			cfifo.release(mut lb2)!
			mut lt2 := cfifo.acquire(scope, ta)!
			cfifo.release(mut lt2)!
			mut lc2 := cfifo.acquire(scope, tc)!
			_ = cfifo.publish(mut lc2)!
			cfifo.release(mut lc2)!
			st_fifo := cfifo.stats()
			int_sec = i64(st_fifo.evictions)
			bool_sec = (cfifo.lookup_prefix(scope, ta)!).matched_blocks == 0
				&& (cfifo.lookup_prefix(scope, tb)!).matched_blocks == 1
				&& st_fifo.used_blocks + st_fifo.free_blocks == 2
		}
		'kv_radix_pinned_atomic_reject' {
			mut rc := kvcache.new_radix_prefix_cache(make_drift_radix_cfg(2, 2, .lru))!
			defer {
				rc.destroy()
			}
			scope := make_drift_radix_scope('t1', 'm1', 'tok-1', .fp16)
			s2 := [u32(1), 2]
			t2 := make_drift_toks(s2, 0)
			s1 := [u32(3)]
			t1 := make_drift_toks(s1, 0)
			defer {
				unsafe {
					s2.free()
					t2.free()
					s1.free()
					t1.free()
				}
			}
			mut l1 := rc.acquire(scope, t2)!
			_ = rc.publish(mut l1)!
			snap := rc.stats()
			if _ := rc.acquire(scope, t1) {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			after := rc.stats()
			int_out = i64(after.pinned_blocks)
			bool_out = snap.used_blocks == after.used_blocks && snap.hits == after.hits
				&& snap.misses == after.misses && snap.evictions == after.evictions
				&& snap.live_leases == after.live_leases
			rc.release(mut l1)!
		}
		'kv_radix_lease_safety' {
			mut c1 := kvcache.new_radix_prefix_cache(make_drift_radix_cfg(2, 2, .lru))!
			defer {
				c1.destroy()
			}
			mut c2 := kvcache.new_radix_prefix_cache(make_drift_radix_cfg(2, 2, .lru))!
			defer {
				c2.destroy()
			}
			scope := make_drift_radix_scope('t1', 'm1', 'tok-1', .fp16)
			s1 := [u32(5)]
			t1 := make_drift_toks(s1, 0)
			defer {
				unsafe {
					s1.free()
					t1.free()
				}
			}
			mut l1 := c1.acquire(scope, t1)!
			if _ := c2.release(mut l1) {
				bool_out = false
			} else {
				bool_out = errors.code_of(err) == kvcache.err_store_mismatch
				errors.destroy_error(err)
			}
			c1.release(mut l1)!
			if _ := c1.release(mut l1) {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			if _ := c1.publish(mut l1) {
				bool_sec = false
			} else {
				bool_sec = errors.code_of(err) == kvcache.err_stale_lease
				errors.destroy_error(err)
			}
		}
		else {
			return error('unsupported operation: ${op}')
		}
	}

	mut obs_map := map[string]json2.Any{}
	obs_map['ok'] = json2.Any(ok)
	obs_map['error_code'] = json2.Any(err_code)
	obs_map['category'] = json2.Any(category)
	obs_map['status'] = json2.Any(status)
	obs_map['int_output'] = json2.Any(int_out)
	obs_map['int_secondary'] = json2.Any(int_sec)
	obs_map['bool_output'] = json2.Any(bool_out)
	obs_map['bool_secondary'] = json2.Any(bool_sec)
	obs_map['text_output'] = json2.Any(text_out)
	obs := json2.Any(obs_map).json_str()
	defer {
		unsafe {
			obs.free()
			if err_code != '' {
				err_code.free()
			}
			if status != '' {
				status.free()
			}
			if text_out != '' {
				text_out.free()
			}
		}
	}
	ctx.check_projection(case_id, obs)!
	if !ctx.in_mutation {
		payload_json := json2.decode[json2.Any](obs)!
		ctx.record_observation_with_writes(case_id, payload_json, observed_writes)
	}
}

fn test_ai_kvcache_contract() ! {
	cases := [
		'zero-config-fails-closed',
		'same-tenant-model-prefix-reused',
		'cross-tenant-prefix-never-shared',
		'cross-model-digest-prefix-never-shared',
		'pinned-blocks-not-evicted-when-full',
		'double-release-lease-fails-closed',
		'cross-cache-release-fails-closed',
		'block-geometry-overflow-fails-closed',
		'lru-evicts-unpinned-blocks-preserving-conservation',
		'radix-zero-config-and-spec-mismatch-fail-closed',
		'radix-contiguous-multiblock-prefix-reuses-only-published-complete-blocks',
		'radix-cross-tenant-never-hits-or-evicts-other-tenant',
		'radix-lru-and-fifo-evict-deterministic-tenant-local-leaves',
		'radix-pinned-blocks-never-evicted-and-rejection-is-atomic',
		'radix-double-release-and-cross-cache-release-fail-closed',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'ai-kvcache'
		test:     'tools.drift.tests.ai_kvcache_drift_test#test_ai_kvcache_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_ai_kvcache_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
}
