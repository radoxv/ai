// Module generate implements pull-based streaming token generation with
// backpressure, cancellation, explicit stop reasons, budget accounting, and
// conditioned deterministic sampling via kernels.random.
module generate

import ai
import ai.tokenizer
import base.context as bctx
import base.errors
import base.resources
import kernels.random

// Local stable error codes for module ai.generate (150800..150899).
pub const err_invalid_config = 150801
pub const err_uninitialized = 150802
pub const err_closed = 150803
pub const err_invalid_input = 150804
pub const err_nan_or_inf = 150805
pub const err_all_masked = 150806
pub const err_budget_exceeded = 150807
pub const err_limit_exceeded = 150808
pub const err_provider_failed = 150809
pub const err_invalid_context = 150810
pub const err_canceled = 150811
pub const err_deadline_exceeded = 150812
pub const err_not_implemented = 150899

// StopReason distinguishes normal end-of-sequence, token/stop limits, and cancellation/errors.
// Zero value .unset fails closed.
pub enum StopReason {
	unset
	running
	eos_token
	max_tokens
	stop_sequence
	canceled
	deadline_exceeded
	budget_exhausted
	provider_error
}

// SamplingStrategy selects how next-token logits are transformed into a TokenId.
// Zero value .unset fails closed.
pub enum SamplingStrategy {
	unset
	greedy
	temperature_top_k
	temperature_top_p
	temperature_top_k_top_p
}

// SamplerConfig configures sampling strategy, temperature, top-k/top-p cutoffs, and PRNG seed.
pub struct SamplerConfig {
pub:
	strategy           SamplingStrategy
	temperature        f64
	top_k              int
	top_p              f64
	seed               u64
	rng_algo           random.Algorithm
	repetition_penalty f64
}

// Sampler selects next tokens from logit vectors using conditioned deterministic PRNG state.
pub struct Sampler {
mut:
	initialized bool
	cfg         SamplerConfig
	rng         random.Rng
}

// GenerationOptions configures token/time ceilings, stop criteria, and sampler parameters.
pub struct GenerationOptions {
pub:
	max_new_tokens    u32
	max_prompt_tokens u32
	max_time_ms       u64
	eos_token_id      tokenizer.TokenId
	has_eos_token     bool
	stop_token_ids    []tokenizer.TokenId
	stop_sequences    []string
	sampler           SamplerConfig
	stream_buffer_cap int
}

// TokenChunk represents one emitted token step from TokenStream.next.
pub struct TokenChunk {
pub:
	token_id tokenizer.TokenId
	text     string
	index    u32
	logprob  f64
	is_final bool
mut:
	owned bool
}

// NextLogitsFn fills dst with next-step logits given cooperative ctx and sequence generated so far.
pub type NextLogitsFn = fn (self voidptr, ctx &bctx.Context, step u32, history []tokenizer.TokenId, mut dst []f64) !int

// TokenGeneratorRef is a provider vtable yielding next-step logit vectors.
pub struct TokenGeneratorRef {
pub:
	self           voidptr      = unsafe { nil }
	next_logits_fn NextLogitsFn = unsafe { nil }
	vocab_size     int
	provider_id    string
}

// LogitTableGenerator is a deterministic pure-V reference generator returning scripted logit rows.
pub struct LogitTableGenerator {
mut:
	initialized bool
	rows        [][]f64
	vocab_size  int
	provider_id string
}

// TokenStream is a pull-based streaming generation cursor with cancellation and stop-reason tracking.
pub struct TokenStream {
mut:
	initialized   bool
	closed        bool
	finished      bool
	reason        StopReason
	opts          GenerationOptions
	sampler       Sampler
	generator     TokenGeneratorRef
	tok           &tokenizer.Tokenizer = unsafe { nil }
	history       []tokenizer.TokenId
	logits_buf    []f64
	emitted_text  []u8
	prompt_tokens u64
	gen_tokens    u64
	step          u32
}

// guarantees_cross_hardware_determinism reports false: reproducibility is conditioned on hardware/provider.
pub fn guarantees_cross_hardware_determinism() bool {
	return false
}

// validate verifies SamplerConfig strategy, finite positive temperature, top_k/top_p bounds, and RNG algo.
pub fn (c SamplerConfig) validate() ! {
	_ = c
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// new_sampler constructs a conditioned deterministic Sampler from SamplerConfig.
pub fn new_sampler(cfg SamplerConfig) !Sampler {
	_ = cfg
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// is_valid reports whether Sampler is initialized.
pub fn (s &Sampler) is_valid() bool {
	return s.initialized
}

// sample_next selects a TokenId from finite logits according to SamplerConfig.
pub fn (mut s Sampler) sample_next(logits []f64) !tokenizer.TokenId {
	_ = s
	_ = logits
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// sample_with_mask selects a TokenId restricted to indices where allowed[i] == true.
pub fn (mut s Sampler) sample_with_mask(logits []f64, allowed []bool) !tokenizer.TokenId {
	_ = s
	_ = logits
	_ = allowed
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// destroy resets Sampler state idempotently under -gc none.
pub fn (mut s Sampler) destroy() {
	s.initialized = false
}

// validate verifies GenerationOptions token/time/buffer ceilings and embedded SamplerConfig.
pub fn (o GenerationOptions) validate() ! {
	_ = o
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// destroy releases owned TokenChunk text idempotently under -gc none.
pub fn (mut c TokenChunk) destroy() {
	if !c.owned {
		return
	}
	c.owned = false
	c = TokenChunk{}
}

// validate checks TokenGeneratorRef function pointer, vocab_size, and provider_id.
pub fn (g TokenGeneratorRef) validate() ! {
	_ = g
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// new_logit_table_generator builds a deterministic pure-V generator from scripted logit rows.
pub fn new_logit_table_generator(rows [][]f64, vocab_size int, provider_id string) !LogitTableGenerator {
	_ = rows
	_ = vocab_size
	_ = provider_id
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// logit_table_generator_ref returns a non-Result borrowed TokenGeneratorRef pointing to g (g must outlive TokenStream).
pub fn logit_table_generator_ref(g &LogitTableGenerator) TokenGeneratorRef {
	return TokenGeneratorRef{
		self:        voidptr(g)
		vocab_size:  g.vocab_size
		provider_id: g.provider_id
	}
}

// destroy releases scripted logit rows idempotently under -gc none.
pub fn (mut g LogitTableGenerator) destroy() {
	if !g.initialized {
		return
	}
	g.initialized = false
	g.rows = [][]f64{}
}

// new_token_stream creates a pull-based TokenStream borrowing tok and generator.
pub fn new_token_stream(prompt_ids []tokenizer.TokenId, tok &tokenizer.Tokenizer, generator TokenGeneratorRef, opts GenerationOptions) !TokenStream {
	_ = prompt_ids
	_ = tok
	_ = generator
	_ = opts
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// is_valid reports whether TokenStream is initialized.
pub fn (s &TokenStream) is_valid() bool {
	return s.initialized
}

// next advances the stream by one token, checking ctx cancellation/deadline and budget.
// Returns (chunk, true) on emitted token or (TokenChunk{}, false) on normal stop.
pub fn (mut s TokenStream) next(ctx &bctx.Context, mut budget resources.Budget) !(TokenChunk, bool) {
	_ = s
	_ = ctx
	_ = budget
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// next_masked advances the stream by one token restricted to indices where allowed[i] == true.
pub fn (mut s TokenStream) next_masked(ctx &bctx.Context, allowed []bool, mut budget resources.Budget) !(TokenChunk, bool) {
	_ = s
	_ = ctx
	_ = allowed
	_ = budget
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// stop_reason returns the current or terminal StopReason of TokenStream.
pub fn (s &TokenStream) stop_reason() StopReason {
	return s.reason
}

// usage returns cumulative prompt and completion TokenUsage for TokenStream.
pub fn (s &TokenStream) usage() !ai.TokenUsage {
	_ = s
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// close terminates TokenStream cleanly so subsequent next() calls return err_closed.
pub fn (mut s TokenStream) close() {
	s.closed = true
}

// destroy releases TokenStream internal buffers idempotently under -gc none.
pub fn (mut s TokenStream) destroy() {
	if !s.initialized {
		return
	}
	s.initialized = false
	s.closed = true
	s.sampler.destroy()
	s.history = []tokenizer.TokenId{}
	s.logits_buf = []f64{}
	s.emitted_text = []u8{}
	s.tok = unsafe { nil }
}
