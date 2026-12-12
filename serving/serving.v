// Module serving implements bounded request admission, continuous-batching
// prefill/decode scheduling with tenant fairness, KV cache lease lifecycle
// management, and SLO latency/goodput reporting via kernels.stats.QuantileSketch.
module serving

import ai.kvcache
import base.context as bctx
import base.errors
import kernels.stats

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
	initialized     bool
	policy          AdmissionPolicy
	kv              &kvcache.KvCache = unsafe { nil }
	queue           []TrackedRequest
	active          []TrackedRequest
	ttft_sketch     stats.QuantileSketch
	tpot_sketch     stats.QuantileSketch
	admitted_total  u64
	rejected_total  u64
	canceled_total  u64
	completed_total u64
	goodput_met     u64
	total_tokens    u64
	total_joules    f64
	rr_cursor       int
}

// validate verifies finite positive SloConfig targets.
pub fn (s SloConfig) validate() ! {
	_ = s
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// validate verifies AdmissionPolicy bounds, overload/fairness enums, and embedded SloConfig.
pub fn (p AdmissionPolicy) validate() ! {
	_ = p
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// validate verifies ServingRequest identifiers, token bounds, prefix key, and deadline ordering.
pub fn (r ServingRequest) validate() ! {
	_ = r
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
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
	_ = b
	_ = index
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// destroy releases PlannedBatch storage idempotently under -gc none.
pub fn (mut b PlannedBatch) destroy() {
	if !b.initialized {
		return
	}
	b.initialized = false
	b.request_ids = []u64{}
}

// new_scheduler creates a bounded ServingScheduler bound to one KvCache (kv must outlive scheduler) and explicit QuantileConfig.
pub fn new_scheduler(policy AdmissionPolicy, quantile_cfg stats.QuantileConfig, mut kv kvcache.KvCache) !ServingScheduler {
	_ = policy
	_ = quantile_cfg
	_ = kv
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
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
	_ = s
	_ = ctx
	_ = req
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// next_batch expires overdue requests (releasing their KV leases), promotes under fairness, and plans a continuous batch.
pub fn (mut s ServingScheduler) next_batch(now_ns u64) !PlannedBatch {
	_ = s
	_ = now_ns
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// record_prefill_done records first-token timestamp and energy for TTFT SLO accounting.
pub fn (mut s ServingScheduler) record_prefill_done(request_id u64, now_ns u64, energy_joules f64) ! {
	_ = s
	_ = request_id
	_ = now_ns
	_ = energy_joules
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// record_decode_token records one decoded token timestamp and energy for TPOT accounting.
pub fn (mut s ServingScheduler) record_decode_token(request_id u64, now_ns u64, energy_joules f64) ! {
	_ = s
	_ = request_id
	_ = now_ns
	_ = energy_joules
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// complete_request finalizes request_id and unconditionally releases its KV CacheLease to the bound KvCache.
pub fn (mut s ServingScheduler) complete_request(request_id u64) ! {
	_ = s
	_ = request_id
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// cancel_request removes request_id from queued or active state and releases its KV CacheLease.
pub fn (mut s ServingScheduler) cancel_request(request_id u64) ! {
	_ = s
	_ = request_id
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// metrics computes current TTFT/TPOT quantiles, goodput ratio, counters, and energy per token.
pub fn (s &ServingScheduler) metrics() !LatencyReport {
	_ = s
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// destroy releases all remaining queued/active KV leases to the bound KvCache and frees internal tables idempotently.
pub fn (mut s ServingScheduler) destroy() {
	if !s.initialized {
		return
	}
	s.initialized = false
	s.ttft_sketch.destroy()
	s.tpot_sketch.destroy()
	s.queue = []TrackedRequest{}
	s.active = []TrackedRequest{}
	s.kv = unsafe { nil }
}
