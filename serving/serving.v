// Module serving implements bounded request admission, continuous-batching
// prefill/decode scheduling with tenant fairness, KV cache lease lifecycle
// management, and SLO latency/goodput reporting via kernels.stats.QuantileSketch.
module serving

import ai
import ai.kvcache
import base.context as bctx
import base.errors
import kernels.stats
import math

// Local stable error codes for module ai.serving (151500..151599).
pub const err_invalid_config = 151501
pub const err_uninitialized = 151502
pub const err_invalid_request = 151503
pub const err_overloaded = 151504
pub const err_not_found = 151505
pub const err_invalid_state = 151506
pub const err_deadline_exceeded = 151507
pub const err_canceled = 151508
pub const err_invalid_context = 151509
pub const err_nan_or_inf = 151510
pub const err_kv_failed = 151511
pub const err_not_implemented = 151599

// OverloadPolicy chooses admission behavior when the bounded request queue is full.
// Zero value .unset fails closed.
pub enum OverloadPolicy {
	unset
	reject_immediately
	shed_lowest_priority
}

// FairnessPolicy selects request scheduling order across tenants and priorities.
// Zero value .unset fails closed.
pub enum FairnessPolicy {
	unset
	fifo
	round_robin_tenant
	priority_weighted
}

// BatchStepKind classifies a continuous-batching scheduler step.
// Zero value .unset fails closed.
pub enum BatchStepKind {
	unset
	prefill
	decode
	mixed_continuous
}

// SloConfig specifies latency, queue-wait, and energy-per-token service objectives.
pub struct SloConfig {
pub:
	target_ttft_ms         f64
	target_tpot_ms         f64
	max_queue_wait_ms      u64
	max_energy_j_per_token f64
}

// AdmissionPolicy configures queue/active limits, batch token cap, overload, fairness, and SLOs.
pub struct AdmissionPolicy {
pub:
	max_queued_requests int
	max_active_requests int
	max_batch_tokens    u32
	max_prompt_tokens   u32
	overload            OverloadPolicy
	fairness            FairnessPolicy
	slo                 SloConfig
}

// ServingRequest describes one inference/generation request submitted for bounded admission.
pub struct ServingRequest {
pub:
	request_id      u64
	tenant_id       string
	priority        u8
	prompt_tokens   u32
	max_new_tokens  u32
	prefix_key      kvcache.PrefixKey
	submitted_at_ns u64
	deadline_ns     u64
}

// PlannedBatch owns the request IDs and token/transfer budget selected for one scheduler step.
pub struct PlannedBatch {
pub:
	kind                     BatchStepKind
	tokens_scheduled         u32
	estimated_transfer_bytes u64
mut:
	initialized bool
	request_ids []u64
}

// LatencyReport summarizes TTFT/TPOT quantiles, goodput ratio, admission counts, and energy/token.
pub struct LatencyReport {
pub:
	ttft_p50_ms      f64
	ttft_p99_ms      f64
	tpot_p50_ms      f64
	tpot_p99_ms      f64
	goodput_ratio    f64
	admitted_total   u64
	rejected_total   u64
	canceled_total   u64
	completed_total  u64
	joules_per_token f64
}

struct TrackedRequest {
mut:
	req            ServingRequest
	lease          kvcache.CacheLease
	active         bool
	prefill_done   bool
	emitted_tokens u32
	first_token_ns u64
	last_token_ns  u64
	slo_met        bool
}

// ServingScheduler coordinates bounded admission, continuous batching, a single bound KvCache, and SLO sketches.
pub struct ServingScheduler {
mut:
	initialized          bool
	policy               AdmissionPolicy
	kv                   &kvcache.KvCache = unsafe { nil }
	queue                []TrackedRequest
	active               []TrackedRequest
	ttft_sketch          stats.QuantileSketch
	tpot_sketch          stats.QuantileSketch
	admitted_total       u64
	rejected_total       u64
	canceled_total       u64
	completed_total      u64
	goodput_met          u64
	total_tokens         u64
	total_joules         f64
	rr_cursor            int
	last_promoted_tenant string
}

fn clone_str_owned(s string) string {
	return if s == '' { '' } else { s.clone() }
}

fn free_str_owned(s string) {
	if s != '' {
		unsafe { s.free() }
	}
}

fn clone_request(req ServingRequest) ServingRequest {
	return ServingRequest{
		request_id:      req.request_id
		tenant_id:       clone_str_owned(req.tenant_id)
		priority:        req.priority
		prompt_tokens:   req.prompt_tokens
		max_new_tokens:  req.max_new_tokens
		prefix_key:      kvcache.PrefixKey{
			tenant_id:        clone_str_owned(req.prefix_key.tenant_id)
			model_digest:     req.prefix_key.model_digest
			tokenizer_digest: req.prefix_key.tokenizer_digest
			quantization:     req.prefix_key.quantization
			prefix_hash:      req.prefix_key.prefix_hash
			prefix_tokens:    req.prefix_key.prefix_tokens
		}
		submitted_at_ns: req.submitted_at_ns
		deadline_ns:     req.deadline_ns
	}
}

fn free_tracked_request(mut tr TrackedRequest) {
	free_str_owned(tr.req.tenant_id)
	free_str_owned(tr.req.prefix_key.tenant_id)
	tr.req = ServingRequest{}
}

fn (s &ServingScheduler) has_request_id(request_id u64) bool {
	for item in s.queue {
		if item.req.request_id == request_id {
			return true
		}
	}
	for item in s.active {
		if item.req.request_id == request_id {
			return true
		}
	}
	return false
}

fn (mut s ServingScheduler) pick_next_queue_index() int {
	if s.queue.len == 0 {
		return -1
	}
	match s.policy.fairness {
		.fifo {
			return 0
		}
		.priority_weighted {
			mut best_idx := 0
			mut best_prio := s.queue[0].req.priority
			for i := 1; i < s.queue.len; i++ {
				if s.queue[i].req.priority > best_prio {
					best_prio = s.queue[i].req.priority
					best_idx = i
				}
			}
			return best_idx
		}
		.round_robin_tenant {
			start := s.rr_cursor % s.queue.len
			if s.last_promoted_tenant != '' {
				for offset := 0; offset < s.queue.len; offset++ {
					idx := (start + offset) % s.queue.len
					if s.queue[idx].req.tenant_id != s.last_promoted_tenant {
						return idx
					}
				}
			}
			return start
		}
		.unset {
			return 0
		}
	}
}

// validate verifies finite positive SloConfig targets.
pub fn (s SloConfig) validate() ! {
	if !math.is_finite(s.target_ttft_ms) || s.target_ttft_ms <= 0.0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'target_ttft_ms must be finite and positive')
	}
	if !math.is_finite(s.target_tpot_ms) || s.target_tpot_ms <= 0.0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'target_tpot_ms must be finite and positive')
	}
	if !math.is_finite(s.max_energy_j_per_token) || s.max_energy_j_per_token <= 0.0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'max_energy_j_per_token must be finite and positive')
	}
	if s.max_queue_wait_ms == 0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'max_queue_wait_ms must be positive')
	}
}

// validate verifies AdmissionPolicy bounds, overload/fairness enums, and embedded SloConfig.
pub fn (p AdmissionPolicy) validate() ! {
	if p.max_queued_requests <= 0 || p.max_active_requests <= 0 || p.max_batch_tokens == 0
		|| p.max_prompt_tokens == 0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'admission policy bounds must be positive')
	}
	if p.overload == .unset || p.fairness == .unset {
		return errors.new_literal(err_invalid_config, .invalid_input, 'overload and fairness policies must not be unset')
	}
	p.slo.validate()!
}

// validate verifies ServingRequest identifiers, token bounds, prefix key, and deadline ordering.
pub fn (r ServingRequest) validate() ! {
	if r.request_id == 0 || !ai.is_safe_id(r.tenant_id) {
		return errors.new_literal(err_invalid_request, .invalid_input, 'invalid request_id or tenant_id')
	}
	if r.prompt_tokens == 0 || r.max_new_tokens == 0 {
		return errors.new_literal(err_invalid_request, .invalid_input, 'prompt_tokens and max_new_tokens must be positive')
	}
	r.prefix_key.validate() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_request, .invalid_input, 'invalid prefix_key')
	}
	if r.prefix_key.tenant_id != r.tenant_id {
		return errors.new_literal(err_invalid_request, .invalid_input, 'prefix_key tenant_id mismatch')
	}
	if r.deadline_ns <= r.submitted_at_ns {
		return errors.new_literal(err_invalid_request, .invalid_input, 'deadline_ns must exceed submitted_at_ns')
	}
}

// is_valid reports whether PlannedBatch is initialized.
pub fn (b &PlannedBatch) is_valid() bool {
	return b.initialized
}

// len returns the number of requests scheduled in PlannedBatch.
pub fn (b &PlannedBatch) len() int {
	return b.request_ids.len
}

// request_id_at returns the request_id at index, or err_invalid_request.
pub fn (b &PlannedBatch) request_id_at(index int) !u64 {
	if !b.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'planned batch is not initialized')
	}
	if index < 0 || index >= b.request_ids.len {
		return errors.new_literal(err_invalid_request, .invalid_input, 'batch index out of bounds')
	}
	return b.request_ids[index]
}

// destroy releases PlannedBatch storage idempotently under -gc none.
pub fn (mut b PlannedBatch) destroy() {
	if !b.initialized {
		return
	}
	b.initialized = false
	if b.request_ids.cap > 0 {
		unsafe { b.request_ids.free() }
	}
	b.request_ids = []u64{}
}

// new_scheduler creates a bounded ServingScheduler bound to one KvCache (kv must outlive scheduler) and explicit QuantileConfig.
pub fn new_scheduler(policy AdmissionPolicy, quantile_cfg stats.QuantileConfig, mut kv kvcache.KvCache) !ServingScheduler {
	policy.validate()!
	if !kv.is_valid() {
		return errors.new_literal(err_kv_failed, .invalid_input, 'kvcache is not initialized')
	}
	mut ttft := stats.new_quantile_sketch(quantile_cfg) or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid quantile config for ttft')
	}
	mut ok := false
	defer {
		if !ok {
			ttft.destroy()
		}
	}
	mut tpot := stats.new_quantile_sketch(quantile_cfg) or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid quantile config for tpot')
	}
	ok = true
	return ServingScheduler{
		initialized: true
		policy:      policy
		kv:          unsafe { &kv }
		queue:       []TrackedRequest{cap: policy.max_queued_requests}
		active:      []TrackedRequest{cap: policy.max_active_requests}
		ttft_sketch: ttft
		tpot_sketch: tpot
	}
}

// is_valid reports whether ServingScheduler is initialized.
pub fn (s &ServingScheduler) is_valid() bool {
	return s.initialized && s.kv != unsafe { nil }
}

// queued_len returns the number of requests currently waiting in the admission queue.
pub fn (s &ServingScheduler) queued_len() int {
	return s.queue.len
}

// active_len returns the number of currently active prefill/decode requests.
pub fn (s &ServingScheduler) active_len() int {
	return s.active.len
}

// admit validates req, enforces bounded admission policy, acquires a KV lease on the bound KvCache, and queues req.
pub fn (mut s ServingScheduler) admit(ctx &bctx.Context, req ServingRequest) !u64 {
	if !s.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'scheduler is not initialized')
	}
	ai.check_ctx(ctx, err_invalid_context, err_canceled, err_deadline_exceeded)!
	req.validate()!
	if s.has_request_id(req.request_id) {
		return errors.new_literal(err_invalid_request, .invalid_input, 'duplicate request_id')
	}
	if req.prompt_tokens > s.policy.max_prompt_tokens {
		return errors.new_literal(err_invalid_request, .invalid_input, 'prompt_tokens exceeds max_prompt_tokens')
	}
	now_ns := ctx.clock_source().now_ns()
	if req.deadline_ns <= now_ns {
		s.rejected_total++
		return errors.new_literal(err_deadline_exceeded, .timeout, 'request deadline already exceeded')
	}
	total_toks_u64 := u64(req.prompt_tokens) + u64(req.max_new_tokens)
	if total_toks_u64 > u64(max_u32) {
		s.rejected_total++
		return errors.new_literal(err_invalid_request, .invalid_input, 'total token count overflow')
	}
	total_toks := u32(total_toks_u64)

	mut shed_idx := -1
	if s.queue.len >= s.policy.max_queued_requests {
		if s.policy.overload == .reject_immediately {
			s.rejected_total++
			return errors.new_literal(err_overloaded, .limit_exceeded, 'admission queue is full')
		}
		mut min_prio := req.priority
		for i := 0; i < s.queue.len; i++ {
			if s.queue[i].req.priority < min_prio {
				min_prio = s.queue[i].req.priority
				shed_idx = i
			}
		}
		if shed_idx < 0 {
			s.rejected_total++
			return errors.new_literal(err_overloaded, .limit_exceeded, 'admission queue is full with higher or equal priority requests')
		}
	}

	if shed_idx >= 0 {
		if !s.kv.can_acquire_after_releasing(s.queue[shed_idx].lease, req.prefix_key, total_toks) {
			s.rejected_total++
			return errors.new_literal(err_kv_failed, .unavailable, 'kvcache acquire failed')
		}
		s.kv.release(mut s.queue[shed_idx].lease) or { errors.destroy_error(err) }
		free_tracked_request(mut s.queue[shed_idx])
		s.queue.delete(shed_idx)
		s.canceled_total++
	}

	lease := s.kv.acquire(req.prefix_key, total_toks) or {
		s.rejected_total++
		errors.destroy_error(err)
		return errors.new_literal(err_kv_failed, .unavailable, 'kvcache acquire failed')
	}

	s.queue << TrackedRequest{
		req:     clone_request(req)
		lease:   lease
		slo_met: true
	}
	s.admitted_total++
	return req.request_id
}

// next_batch expires overdue requests (releasing their KV leases), promotes under fairness, and plans a continuous batch.
pub fn (mut s ServingScheduler) next_batch(now_ns u64) !PlannedBatch {
	if !s.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'scheduler is not initialized')
	}

	for i := s.queue.len - 1; i >= 0; i-- {
		if now_ns >= s.queue[i].req.deadline_ns {
			s.kv.release(mut s.queue[i].lease) or { errors.destroy_error(err) }
			free_tracked_request(mut s.queue[i])
			s.queue.delete(i)
			s.canceled_total++
		}
	}
	for i := s.active.len - 1; i >= 0; i-- {
		if now_ns >= s.active[i].req.deadline_ns {
			s.kv.release(mut s.active[i].lease) or { errors.destroy_error(err) }
			free_tracked_request(mut s.active[i])
			s.active.delete(i)
			s.canceled_total++
		}
	}

	for s.active.len < s.policy.max_active_requests && s.queue.len > 0 {
		idx := s.pick_next_queue_index()
		if idx < 0 {
			break
		}
		mut item := s.queue[idx]
		s.queue.delete(idx)
		item.active = true
		free_str_owned(s.last_promoted_tenant)
		s.last_promoted_tenant = clone_str_owned(item.req.tenant_id)
		if s.queue.len > 0 {
			s.rr_cursor = idx % s.queue.len
		} else {
			s.rr_cursor = 0
		}
		s.active << item
	}

	mut req_ids := []u64{cap: s.active.len}
	mut ok := false
	defer {
		if !ok && req_ids.cap > 0 {
			unsafe { req_ids.free() }
		}
	}
	mut tokens_scheduled := u32(0)
	mut has_prefill := false
	mut has_decode := false
	mut est_bytes := u64(0)

	for tr in s.active {
		if tokens_scheduled >= s.policy.max_batch_tokens {
			break
		}
		rem := s.policy.max_batch_tokens - tokens_scheduled
		if !tr.prefill_done {
			take := if tr.req.prompt_tokens <= rem { tr.req.prompt_tokens } else { rem }
			if take > 0 {
				req_ids << tr.req.request_id
				tokens_scheduled += take
				has_prefill = true
				est_bytes += u64(tr.lease.block_count()) * 1024
			}
		} else if tr.emitted_tokens < tr.req.max_new_tokens {
			if rem >= 1 {
				req_ids << tr.req.request_id
				tokens_scheduled += 1
				has_decode = true
				est_bytes += u64(tr.lease.block_count()) * 1024
			}
		}
	}

	kind := if has_prefill && has_decode {
		BatchStepKind.mixed_continuous
	} else if has_prefill {
		BatchStepKind.prefill
	} else if has_decode {
		BatchStepKind.decode
	} else {
		BatchStepKind.unset
	}

	ok = true
	return PlannedBatch{
		kind:                     kind
		tokens_scheduled:         tokens_scheduled
		estimated_transfer_bytes: est_bytes
		initialized:              true
		request_ids:              req_ids
	}
}

// record_prefill_done records first-token timestamp and energy for TTFT SLO accounting.
pub fn (mut s ServingScheduler) record_prefill_done(request_id u64, now_ns u64, energy_joules f64) ! {
	if !s.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'scheduler is not initialized')
	}
	if !math.is_finite(energy_joules) || energy_joules < 0.0 {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'energy_joules must be finite and non-negative')
	}
	mut idx := -1
	for i := 0; i < s.active.len; i++ {
		if s.active[i].req.request_id == request_id {
			idx = i
			break
		}
	}
	if idx < 0 {
		return errors.new_literal(err_not_found, .not_found, 'active request not found')
	}
	if s.active[idx].prefill_done {
		return errors.new_literal(err_invalid_state, .conflict, 'prefill already recorded')
	}
	if now_ns < s.active[idx].req.submitted_at_ns {
		return errors.new_literal(err_invalid_request, .invalid_input, 'now_ns precedes submitted_at_ns')
	}
	next_joules := s.total_joules + energy_joules
	if !math.is_finite(next_joules) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'cumulative energy_joules overflow')
	}
	ttft_ms := f64(now_ns - s.active[idx].req.submitted_at_ns) / 1_000_000.0
	s.ttft_sketch.observe(ttft_ms) or {
		errors.destroy_error(err)
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'failed to observe ttft')
	}
	s.active[idx].prefill_done = true
	s.active[idx].first_token_ns = now_ns
	s.active[idx].last_token_ns = now_ns
	s.active[idx].emitted_tokens = 1
	s.active[idx].slo_met = ttft_ms <= s.policy.slo.target_ttft_ms
	s.total_joules = next_joules
	s.total_tokens++
}

// record_decode_token records one decoded token timestamp and energy for TPOT accounting.
pub fn (mut s ServingScheduler) record_decode_token(request_id u64, now_ns u64, energy_joules f64) ! {
	if !s.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'scheduler is not initialized')
	}
	if !math.is_finite(energy_joules) || energy_joules < 0.0 {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'energy_joules must be finite and non-negative')
	}
	mut idx := -1
	for i := 0; i < s.active.len; i++ {
		if s.active[i].req.request_id == request_id {
			idx = i
			break
		}
	}
	if idx < 0 {
		return errors.new_literal(err_not_found, .not_found, 'active request not found')
	}
	if !s.active[idx].prefill_done {
		return errors.new_literal(err_invalid_state, .conflict, 'prefill must complete before decode')
	}
	if s.active[idx].emitted_tokens >= s.active[idx].req.max_new_tokens {
		return errors.new_literal(err_invalid_state, .conflict, 'emitted_tokens reached max_new_tokens')
	}
	if now_ns < s.active[idx].last_token_ns {
		return errors.new_literal(err_invalid_request, .invalid_input, 'now_ns precedes last_token_ns')
	}
	next_joules := s.total_joules + energy_joules
	if !math.is_finite(next_joules) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'cumulative energy_joules overflow')
	}
	tpot_ms := f64(now_ns - s.active[idx].last_token_ns) / 1_000_000.0
	s.tpot_sketch.observe(tpot_ms) or {
		errors.destroy_error(err)
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'failed to observe tpot')
	}
	s.active[idx].last_token_ns = now_ns
	s.active[idx].emitted_tokens++
	if tpot_ms > s.policy.slo.target_tpot_ms {
		s.active[idx].slo_met = false
	}
	s.total_joules = next_joules
	s.total_tokens++
}

// complete_request finalizes request_id and unconditionally releases its KV CacheLease to the bound KvCache.
pub fn (mut s ServingScheduler) complete_request(request_id u64) ! {
	if !s.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'scheduler is not initialized')
	}
	mut idx := -1
	for i := 0; i < s.active.len; i++ {
		if s.active[i].req.request_id == request_id {
			idx = i
			break
		}
	}
	if idx < 0 {
		return errors.new_literal(err_not_found, .not_found, 'active request not found')
	}
	slo_ok := s.active[idx].slo_met
	s.kv.release(mut s.active[idx].lease) or { errors.destroy_error(err) }
	free_tracked_request(mut s.active[idx])
	s.active.delete(idx)
	s.completed_total++
	if slo_ok {
		s.goodput_met++
	}
}

// cancel_request removes request_id from queued or active state and releases its KV CacheLease.
pub fn (mut s ServingScheduler) cancel_request(request_id u64) ! {
	if !s.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'scheduler is not initialized')
	}
	for i := 0; i < s.queue.len; i++ {
		if s.queue[i].req.request_id == request_id {
			s.kv.release(mut s.queue[i].lease) or { errors.destroy_error(err) }
			free_tracked_request(mut s.queue[i])
			s.queue.delete(i)
			s.canceled_total++
			return
		}
	}
	for i := 0; i < s.active.len; i++ {
		if s.active[i].req.request_id == request_id {
			s.kv.release(mut s.active[i].lease) or { errors.destroy_error(err) }
			free_tracked_request(mut s.active[i])
			s.active.delete(i)
			s.canceled_total++
			return
		}
	}
	return errors.new_literal(err_not_found, .not_found, 'request not found')
}

// metrics computes current TTFT/TPOT quantiles, goodput ratio, counters, and energy per token.
pub fn (s &ServingScheduler) metrics() !LatencyReport {
	if !s.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'scheduler is not initialized')
	}
	ttft_p50 := if s.ttft_sketch.count() > 0 {
		s.ttft_sketch.estimate(0.50)!
	} else {
		0.0
	}
	ttft_p99 := if s.ttft_sketch.count() > 0 {
		s.ttft_sketch.estimate(0.99)!
	} else {
		0.0
	}
	tpot_p50 := if s.tpot_sketch.count() > 0 {
		s.tpot_sketch.estimate(0.50)!
	} else {
		0.0
	}
	tpot_p99 := if s.tpot_sketch.count() > 0 {
		s.tpot_sketch.estimate(0.99)!
	} else {
		0.0
	}
	goodput := if s.completed_total > 0 {
		f64(s.goodput_met) / f64(s.completed_total)
	} else {
		0.0
	}
	jpt := if s.total_tokens > 0 {
		s.total_joules / f64(s.total_tokens)
	} else {
		0.0
	}
	return LatencyReport{
		ttft_p50_ms:      ttft_p50
		ttft_p99_ms:      ttft_p99
		tpot_p50_ms:      tpot_p50
		tpot_p99_ms:      tpot_p99
		goodput_ratio:    goodput
		admitted_total:   s.admitted_total
		rejected_total:   s.rejected_total
		canceled_total:   s.canceled_total
		completed_total:  s.completed_total
		joules_per_token: jpt
	}
}

// destroy releases all remaining queued/active KV leases to the bound KvCache and frees internal tables idempotently.
pub fn (mut s ServingScheduler) destroy() {
	if !s.initialized {
		return
	}
	s.initialized = false
	for i := 0; i < s.queue.len; i++ {
		if s.kv != unsafe { nil } && s.kv.is_valid() {
			s.kv.release(mut s.queue[i].lease) or { errors.destroy_error(err) }
		}
		free_tracked_request(mut s.queue[i])
	}
	for i := 0; i < s.active.len; i++ {
		if s.kv != unsafe { nil } && s.kv.is_valid() {
			s.kv.release(mut s.active[i].lease) or { errors.destroy_error(err) }
		}
		free_tracked_request(mut s.active[i])
	}
	s.ttft_sketch.destroy()
	s.tpot_sketch.destroy()
	if s.queue.cap > 0 {
		unsafe { s.queue.free() }
	}
	if s.active.cap > 0 {
		unsafe { s.active.free() }
	}
	free_str_owned(s.last_promoted_tenant)
	s.last_promoted_tenant = ''
	s.queue = []TrackedRequest{}
	s.active = []TrackedRequest{}
	s.kv = unsafe { nil }
}
