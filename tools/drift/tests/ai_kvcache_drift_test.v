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
