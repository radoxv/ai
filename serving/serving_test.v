module serving

import ai
import ai.kvcache
import base.context as bctx
import base.errors
import kernels.stats
import math

struct ClockBox {
mut:
	now_ns u64
}

fn srv_clock_now(user_data voidptr) u64 {
	ptr := unsafe { &ClockBox(user_data) }
	return ptr.now_ns
}

fn make_test_ctx(mut clk ClockBox) bctx.Context {
	src := bctx.new_monotonic_source(srv_clock_now, unsafe { &clk }, 1) or {
		errors.destroy_error(err)
		return bctx.background()
	}
	return bctx.background_with_clock(src) or {
		errors.destroy_error(err)
		return bctx.background()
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
		max_tenants:     8
	}
}

fn make_policy(max_q int, max_act int, max_batch u32, overload OverloadPolicy, fairness FairnessPolicy) AdmissionPolicy {
	return AdmissionPolicy{
		max_queued_requests: max_q
		max_active_requests: max_act
		max_batch_tokens:    max_batch
		max_prompt_tokens:   64
		overload:            overload
		fairness:            fairness
		slo:                 SloConfig{
			target_ttft_ms:         20.0
			target_tpot_ms:         5.0
			max_queue_wait_ms:      100
			max_energy_j_per_token: 0.5
		}
	}
}

fn make_req(id u64, tenant string, prio u8, prompt u32, max_new u32, sub_ns u64, dl_ns u64) ServingRequest {
	pfx := 'pfx-${id}'
	h := ai.digest_str(pfx)
	unsafe { pfx.free() }
	return ServingRequest{
		request_id:      id
		tenant_id:       tenant
		priority:        prio
		prompt_tokens:   prompt
		max_new_tokens:  max_new
		prefix_key:      kvcache.PrefixKey{
			tenant_id:        tenant
			model_digest:     ai.digest_str('model-1')
			tokenizer_digest: ai.digest_str('tok-1')
			quantization:     .fp16
			prefix_hash:      h
			prefix_tokens:    0
		}
		submitted_at_ns: sub_ns
		deadline_ns:     dl_ns
	}
}

fn test_zero_config_and_request_validation() {
	zero_slo := SloConfig{}
	if _ := zero_slo.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}

	nan_slo := SloConfig{
		target_ttft_ms:         math.nan()
		target_tpot_ms:         1.0
		max_queue_wait_ms:      10
		max_energy_j_per_token: 1.0
	}
	if _ := nan_slo.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		errors.destroy_error(err)
	}

	zero_pol := AdmissionPolicy{}
	if _ := zero_pol.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}

	zero_req := ServingRequest{}
	if _ := zero_req.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_request
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}

	bad_dl := make_req(1, 't1', 1, 8, 8, 5000, 4000)
	if _ := bad_dl.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_request
		errors.destroy_error(err)
	}
}

fn test_overload_reject_immediately_and_shed_lowest_priority() {
	mut kv := kvcache.new_kv_cache(make_kv_cfg(16)) or {
		errors.destroy_error(err)
		assert false
		return
	}
	defer {
		kv.destroy()
	}

	qcfg := stats.QuantileConfig{
		k:    32
		seed: 7
	}
	mut sched := new_scheduler(make_policy(1, 1, 32, .reject_immediately, .fifo), qcfg, mut
		kv) or {
		errors.destroy_error(err)
		assert false
		return
	}
	defer {
		sched.destroy()
	}

	mut clk := ClockBox{
		now_ns: 1_000_000
	}
	now_ns := clk.now_ns
	ctx := make_test_ctx(mut clk)

	r1 := make_req(10, 'tenant-a', 1, 8, 8, now_ns, now_ns + 10_000_000)
	id1 := sched.admit(&ctx, r1) or {
		errors.destroy_error(err)
		assert false
		return
	}
	assert id1 == 10
	assert kv.stats().live_leases == 1

	r2 := make_req(11, 'tenant-a', 5, 8, 8, now_ns, now_ns + 10_000_000)
	if _ := sched.admit(&ctx, r2) {
		assert false
	} else {
		assert errors.code_of(err) == err_overloaded
		assert errors.category_of(err) == .limit_exceeded
		errors.destroy_error(err)
	}
	assert kv.stats().live_leases == 1

	// Now test shed_lowest_priority.
	mut sched2 := new_scheduler(make_policy(1, 1, 32, .shed_lowest_priority, .fifo),
		qcfg, mut kv) or {
		errors.destroy_error(err)
		assert false
		return
	}
	defer {
		sched2.destroy()
	}

	r3 := make_req(20, 'tenant-b', 2, 8, 8, now_ns, now_ns + 10_000_000)
	_ = sched2.admit(&ctx, r3) or {
		errors.destroy_error(err)
		assert false
		return
	}
	r_eq := make_req(21, 'tenant-b', 2, 8, 8, now_ns, now_ns + 10_000_000)
	if _ := sched2.admit(&ctx, r_eq) {
		assert false
	} else {
		assert errors.code_of(err) == err_overloaded
		errors.destroy_error(err)
	}
	r_hi := make_req(22, 'tenant-b', 5, 8, 8, now_ns, now_ns + 10_000_000)
	id_hi := sched2.admit(&ctx, r_hi) or {
		errors.destroy_error(err)
		assert false
		return
	}
	assert id_hi == 22
	assert sched2.queued_len() == 1
	assert kv.stats().live_leases == 2
}

fn test_round_robin_tenant_fairness_and_continuous_batch() {
	mut kv := kvcache.new_kv_cache(make_kv_cfg(32)) or {
		errors.destroy_error(err)
		assert false
		return
	}
	defer {
		kv.destroy()
	}

	qcfg := stats.QuantileConfig{
		k:    32
		seed: 11
	}
	mut sched := new_scheduler(make_policy(4, 2, 16, .reject_immediately, .round_robin_tenant),
		qcfg, mut kv) or {
		errors.destroy_error(err)
		assert false
		return
	}
	defer {
		sched.destroy()
	}

	mut clk := ClockBox{
		now_ns: 1_000_000
	}
	now_ns := clk.now_ns
	ctx := make_test_ctx(mut clk)

	_ = sched.admit(&ctx, make_req(1, 'tenant-a', 1, 8, 4, now_ns, now_ns + 50_000_000)) or {
		errors.destroy_error(err)
		assert false
		return
	}
	_ = sched.admit(&ctx, make_req(2, 'tenant-a', 1, 8, 4, now_ns, now_ns + 50_000_000)) or {
		errors.destroy_error(err)
		assert false
		return
	}
	_ = sched.admit(&ctx, make_req(3, 'tenant-b', 1, 8, 4, now_ns, now_ns + 50_000_000)) or {
		errors.destroy_error(err)
		assert false
		return
	}

	mut batch1 := sched.next_batch(now_ns + 1000) or {
		errors.destroy_error(err)
		assert false
		return
	}
	defer {
		batch1.destroy()
	}
	assert batch1.is_valid()
	assert batch1.len() == 2
	assert batch1.kind == .prefill
	assert batch1.tokens_scheduled == 16
	b1_0 := batch1.request_id_at(0) or { 0 }
	b1_1 := batch1.request_id_at(1) or { 0 }
	assert b1_0 == 1
	assert b1_1 == 3

	// Complete prefill on request 1, leave request 3 un-prefilled -> mixed_continuous.
	sched.record_prefill_done(1, now_ns + 5_000_000, 0.2) or {
		errors.destroy_error(err)
		assert false
		return
	}
	mut batch2 := sched.next_batch(now_ns + 6_000_000) or {
		errors.destroy_error(err)
		assert false
		return
	}
	defer {
		batch2.destroy()
	}
	assert batch2.kind == .mixed_continuous
	assert batch2.tokens_scheduled == 9
}

fn test_slo_quantiles_goodput_and_teardown() {
	mut kv := kvcache.new_kv_cache(make_kv_cfg(32)) or {
		errors.destroy_error(err)
		assert false
		return
	}
	defer {
		kv.destroy()
	}

	qcfg := stats.QuantileConfig{
		k:    64
		seed: 13
	}
	mut sched := new_scheduler(make_policy(4, 2, 32, .reject_immediately, .fifo), qcfg, mut
		kv) or {
		errors.destroy_error(err)
		assert false
		return
	}
	defer {
		sched.destroy()
	}

	mut clk := ClockBox{
		now_ns: 1_000_000
	}
	now_ns := clk.now_ns
	ctx := make_test_ctx(mut clk)

	// Request 100 meets TTFT (10ms <= 20ms) and TPOT (2ms <= 5ms).
	_ = sched.admit(&ctx, make_req(100, 't1', 1, 8, 4, now_ns, now_ns + 100_000_000)) or {
		errors.destroy_error(err)
		assert false
		return
	}
	// Request 101 misses TTFT (25ms > 20ms).
	_ = sched.admit(&ctx, make_req(101, 't2', 1, 8, 4, now_ns, now_ns + 100_000_000)) or {
		errors.destroy_error(err)
		assert false
		return
	}

	mut b := sched.next_batch(now_ns + 1_000_000) or {
		errors.destroy_error(err)
		assert false
		return
	}
	b.destroy()

	sched.record_prefill_done(100, now_ns + 10_000_000, 0.1) or {
		errors.destroy_error(err)
		assert false
		return
	}
	sched.record_decode_token(100, now_ns + 12_000_000, 0.1) or {
		errors.destroy_error(err)
		assert false
		return
	}
	sched.record_prefill_done(101, now_ns + 25_000_000, 0.2) or {
		errors.destroy_error(err)
		assert false
		return
	}
	sched.record_decode_token(101, now_ns + 27_000_000, 0.2) or {
		errors.destroy_error(err)
		assert false
		return
	}

	sched.complete_request(100) or {
		errors.destroy_error(err)
		assert false
		return
	}
	sched.complete_request(101) or {
		errors.destroy_error(err)
		assert false
		return
	}

	rep := sched.metrics() or {
		errors.destroy_error(err)
		assert false
		return
	}
	assert rep.completed_total == 2
	assert rep.goodput_ratio == 0.5
	assert rep.ttft_p50_ms >= 10.0
	assert rep.ttft_p99_ms >= rep.ttft_p50_ms
	assert rep.tpot_p50_ms >= 2.0
	assert math.abs(rep.joules_per_token - 0.15) < 1e-9
	assert kv.stats().live_leases == 0
	assert kv.stats().pinned_blocks == 0
}

fn test_decode_cap_and_shedding_frees_kv_space() {
	// 1. Decode cap rejects emitted_tokens >= max_new_tokens.
	mut kv1 := kvcache.new_kv_cache(make_kv_cfg(16)) or {
		errors.destroy_error(err)
		assert false
		return
	}
	defer {
		kv1.destroy()
	}
	qcfg := stats.QuantileConfig{
		k:    32
		seed: 7
	}
	mut sched1 := new_scheduler(make_policy(2, 2, 16, .reject_immediately, .fifo), qcfg, mut
		kv1) or {
		errors.destroy_error(err)
		assert false
		return
	}
	defer {
		sched1.destroy()
	}
	mut clk := ClockBox{
		now_ns: 1_000_000
	}
	now_ns := clk.now_ns
	ctx := make_test_ctx(mut clk)

	_ = sched1.admit(&ctx, make_req(1, 't1', 1, 4, 2, now_ns, now_ns + 50_000_000)) or {
		errors.destroy_error(err)
		assert false
		return
	}
	mut b1 := sched1.next_batch(now_ns + 1000) or {
		errors.destroy_error(err)
		assert false
		return
	}
	b1.destroy()
	sched1.record_prefill_done(1, now_ns + 2_000_000, 0.1) or {
		errors.destroy_error(err)
		assert false
		return
	}
	sched1.record_decode_token(1, now_ns + 3_000_000, 0.1) or {
		errors.destroy_error(err)
		assert false
		return
	}
	if _ := sched1.record_decode_token(1, now_ns + 4_000_000, 0.1) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_state
		assert errors.category_of(err) == .conflict
		errors.destroy_error(err)
	}

	// 2. Shedding frees victim KV lease BEFORE acquiring new lease when both queue and KV are full.
	// block_tokens=4, max_blocks=2 => 8 tokens total KV capacity.
	mut kv2 := kvcache.new_kv_cache(make_kv_cfg(2)) or {
		errors.destroy_error(err)
		assert false
		return
	}
	defer {
		kv2.destroy()
	}
	mut sched2 := new_scheduler(make_policy(1, 1, 16, .shed_lowest_priority, .fifo), qcfg, mut
		kv2) or {
		errors.destroy_error(err)
		assert false
		return
	}
	defer {
		sched2.destroy()
	}
	// Request 10 consumes all 2 KV blocks (8 tokens) and fills queue (max_queued_requests=1).
	_ = sched2.admit(&ctx, make_req(10, 't-low', 1, 4, 4, now_ns, now_ns + 50_000_000)) or {
		errors.destroy_error(err)
		assert false
		return
	}
	// Higher-priority request 11 (prio=5) must shed request 10, freeing its 2 KV blocks first.
	id11 := sched2.admit(&ctx, make_req(11, 't-high', 5, 4, 4, now_ns, now_ns + 50_000_000)) or {
		errors.destroy_error(err)
		assert false
		return
	}
	assert id11 == 11
	assert sched2.queued_len() == 1
	assert kv2.stats().live_leases == 1
}

fn test_teardown_releases_queued_and_active_leases() {
	mut kv := kvcache.new_kv_cache(make_kv_cfg(16)) or {
		errors.destroy_error(err)
		assert false
		return
	}
	defer {
		kv.destroy()
	}

	qcfg := stats.QuantileConfig{
		k:    32
		seed: 19
	}
	mut sched := new_scheduler(make_policy(2, 1, 32, .reject_immediately, .fifo), qcfg, mut
		kv) or {
		errors.destroy_error(err)
		assert false
		return
	}

	mut clk := ClockBox{
		now_ns: 1_000_000
	}
	now_ns := clk.now_ns
	ctx := make_test_ctx(mut clk)

	_ = sched.admit(&ctx, make_req(201, 't1', 1, 8, 8, now_ns, now_ns + 100_000_000)) or {
		errors.destroy_error(err)
		assert false
		return
	}
	_ = sched.admit(&ctx, make_req(202, 't2', 1, 8, 8, now_ns, now_ns + 100_000_000)) or {
		errors.destroy_error(err)
		assert false
		return
	}
	mut b := sched.next_batch(now_ns + 1000) or {
		errors.destroy_error(err)
		assert false
		return
	}
	b.destroy()

	assert sched.active_len() == 1
	assert sched.queued_len() == 1
	assert kv.stats().live_leases == 2
	assert kv.stats().pinned_blocks > 0

	sched.destroy()
	sched.destroy() // idempotent

	assert kv.stats().live_leases == 0
	assert kv.stats().pinned_blocks == 0
}
