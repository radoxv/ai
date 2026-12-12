module main

import ai
import ai.kvcache
import ai.serving
import base.context as bctx
import base.errors
import drift_v
import kernels.stats
import x.json2

struct SrvClockBox {
mut:
	now_ns u64
}

fn srv_clock_now(user_data voidptr) u64 {
	ptr := unsafe { &SrvClockBox(user_data) }
	return ptr.now_ns
}

fn srv_make_ctx(mut clk SrvClockBox) bctx.Context {
	src := bctx.new_monotonic_source(srv_clock_now, unsafe { &clk }, 1) or {
		errors.destroy_error(err)
		return bctx.background()
	}
	return bctx.background_with_clock(src) or {
		errors.destroy_error(err)
		return bctx.background()
	}
}

fn srv_make_kv_cfg(max_blocks int) kvcache.KvCacheConfig {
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
		max_tenants:     8
	}
}

fn srv_make_policy(max_q int, max_act int, max_batch u32, fairness serving.FairnessPolicy) serving.AdmissionPolicy {
	return serving.AdmissionPolicy{
		max_queued_requests: max_q
		max_active_requests: max_act
		max_batch_tokens:    max_batch
		max_prompt_tokens:   64
		overload:            .reject_immediately
		fairness:            fairness
		slo:                 serving.SloConfig{
			target_ttft_ms:         20.0
			target_tpot_ms:         5.0
			max_queue_wait_ms:      100
			max_energy_j_per_token: 0.5
		}
	}
}

fn srv_make_req(id u64, tenant string, prompt u32, max_new u32, sub_ns u64, dl_ns u64) serving.ServingRequest {
	pfx := 'pfx-${id}'
	h := ai.digest_str(pfx)
	unsafe { pfx.free() }
	return serving.ServingRequest{
		request_id:      id
		tenant_id:       tenant
		priority:        1
		prompt_tokens:   prompt
		max_new_tokens:  max_new
		prefix_key:      kvcache.PrefixKey{
			tenant_id:        tenant
			model_digest:     ai.digest_str('m1')
			tokenizer_digest: ai.digest_str('tok1')
			quantization:     .fp16
			prefix_hash:      h
			prefix_tokens:    0
		}
		submitted_at_ns: sub_ns
		deadline_ns:     dl_ns
	}
}

fn run_ai_serving_case(mut ctx drift_v.DriftContext, case_id string) ! {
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
		'srv_zero_policy' {
			p := serving.AdmissionPolicy{}
			if _ := p.validate() {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'srv_overload_reject' {
			mut kv := kvcache.new_kv_cache(srv_make_kv_cfg(16))!
			defer {
				kv.destroy()
			}
			qcfg := stats.QuantileConfig{
				k:    32
				seed: 7
			}
			mut sched := serving.new_scheduler(srv_make_policy(1, 1, 32, .fifo), qcfg, mut
				kv)!
			defer {
				sched.destroy()
			}
			mut clk := SrvClockBox{
				now_ns: 1_000_000
			}
			now_ns := clk.now_ns
			bctx_inst := srv_make_ctx(mut clk)
			_ = sched.admit(&bctx_inst, srv_make_req(1, 't1', 8, 8, now_ns, now_ns + 10_000_000))!
			if _ := sched.admit(&bctx_inst, srv_make_req(2, 't1', 8, 8, now_ns, now_ns + 10_000_000)) {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			int_out = i64(kv.stats().live_leases)
		}
		'srv_batch_fairness' {
			mut kv := kvcache.new_kv_cache(srv_make_kv_cfg(16))!
			defer {
				kv.destroy()
			}
			qcfg := stats.QuantileConfig{
				k:    32
				seed: 7
			}
			mut sched := serving.new_scheduler(srv_make_policy(4, 2, 16, .round_robin_tenant),
				qcfg, mut kv)!
			defer {
				sched.destroy()
			}
			mut clk := SrvClockBox{
				now_ns: 1_000_000
			}
			now_ns := clk.now_ns
			bctx_inst := srv_make_ctx(mut clk)
			_ = sched.admit(&bctx_inst, srv_make_req(1, 'tenant-a', 8, 4, now_ns, now_ns + 20_000_000))!
			_ = sched.admit(&bctx_inst, srv_make_req(2, 'tenant-a', 8, 4, now_ns, now_ns + 20_000_000))!
			_ = sched.admit(&bctx_inst, srv_make_req(3, 'tenant-b', 8, 4, now_ns, now_ns + 20_000_000))!
			mut batch := sched.next_batch(now_ns + 1000)!
			defer {
				batch.destroy()
			}
			int_out = i64(batch.len())
			id0 := batch.request_id_at(0)!
			id1 := batch.request_id_at(1)!
			bool_out = batch.tokens_scheduled <= 16 && id0 == 1 && id1 == 3
		}
		'srv_cancel_releases_kv' {
			mut kv := kvcache.new_kv_cache(srv_make_kv_cfg(16))!
			defer {
				kv.destroy()
			}
			qcfg := stats.QuantileConfig{
				k:    32
				seed: 7
			}
			mut sched := serving.new_scheduler(srv_make_policy(2, 1, 16, .fifo), qcfg, mut
				kv)!
			defer {
				sched.destroy()
			}
			mut clk := SrvClockBox{
				now_ns: 1_000_000
			}
			now_ns := clk.now_ns
			bctx_inst := srv_make_ctx(mut clk)
			_ = sched.admit(&bctx_inst, srv_make_req(10, 't1', 8, 4, now_ns, now_ns + 20_000_000))!
			sched.cancel_request(10)!
			int_out = i64(kv.stats().live_leases)
			bool_out = kv.stats().pinned_blocks == 0
		}
		'srv_complete_metrics' {
			mut kv := kvcache.new_kv_cache(srv_make_kv_cfg(16))!
			defer {
				kv.destroy()
			}
			qcfg := stats.QuantileConfig{
				k:    32
				seed: 7
			}
			mut sched := serving.new_scheduler(srv_make_policy(2, 1, 16, .fifo), qcfg, mut
				kv)!
			defer {
				sched.destroy()
			}
			mut clk := SrvClockBox{
				now_ns: 1_000_000
			}
			now_ns := clk.now_ns
			bctx_inst := srv_make_ctx(mut clk)
			_ = sched.admit(&bctx_inst, srv_make_req(10, 't1', 8, 4, now_ns, now_ns + 50_000_000))!
			mut batch := sched.next_batch(now_ns + 1000)!
			batch.destroy()
			sched.record_prefill_done(10, now_ns + 5_000_000, 0.1)!
			sched.record_decode_token(10, now_ns + 7_000_000, 0.1)!
			sched.complete_request(10)!
			rep := sched.metrics()!
			int_out = i64(rep.completed_total)
			bool_out = kv.stats().live_leases == 0 && rep.goodput_ratio == 1.0 && rep.ttft_p50_ms > 0.0
				&& rep.tpot_p50_ms > 0.0
		}
		'srv_expired_deadline' {
			mut kv := kvcache.new_kv_cache(srv_make_kv_cfg(16))!
			defer {
				kv.destroy()
			}
			qcfg := stats.QuantileConfig{
				k:    32
				seed: 7
			}
			mut sched := serving.new_scheduler(srv_make_policy(2, 1, 16, .fifo), qcfg, mut
				kv)!
			defer {
				sched.destroy()
			}
			mut clk := SrvClockBox{
				now_ns: 50_000_000
			}
			bctx_inst := srv_make_ctx(mut clk)
			req := srv_make_req(10, 't1', 8, 4, 1_000_000, 10_000_000)
			if _ := sched.admit(&bctx_inst, req) {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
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
		payload := json2.decode[json2.Any](obs)!
		ctx.record_observation_with_writes(case_id, payload, observed_writes)
	}
}

fn test_ai_serving_contract() ! {
	cases := [
		'zero-policy-fails-closed',
		'queue-overload-reject-immediately-preserves-kv',
		'continuous-batch-respects-token-cap-and-tenant-fairness',
		'cancel-request-releases-kv-lease',
		'complete-request-releases-kv-and-reports-slo-metrics',
		'expired-request-deadline-rejected-on-admit',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'ai-serving'
		test:     'tools.drift.tests.ai_serving_drift_test#test_ai_serving_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_ai_serving_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
}
