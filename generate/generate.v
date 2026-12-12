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
import math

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
	held_leases   []resources.Lease
	prompt_tokens u64
	gen_tokens    u64
	step          u32
	start_mono_ns u64
	has_started   bool
}

fn clone_str_owned(s string) string {
	return if s == '' { '' } else { s.clone() }
}

fn free_str_owned(s string) {
	if s != '' {
		unsafe { s.free() }
	}
}

fn bytes_contains_str(hay []u8, needle string) bool {
	if needle == '' || needle.len > hay.len {
		return false
	}
	limit := hay.len - needle.len
	for i := 0; i <= limit; i++ {
		mut matched := true
		for j := 0; j < needle.len; j++ {
			if hay[i + j] != needle[j] {
				matched = false
				break
			}
		}
		if matched {
			return true
		}
	}
	return false
}

fn sort_candidates_desc(mut idxs []int, mut probs []f64) {
	n := idxs.len
	for i := 1; i < n; i++ {
		key_p := probs[i]
		key_id := idxs[i]
		mut j := i - 1
		for j >= 0 && (probs[j] < key_p || (probs[j] == key_p && idxs[j] > key_id)) {
			probs[j + 1] = probs[j]
			idxs[j + 1] = idxs[j]
			j--
		}
		probs[j + 1] = key_p
		idxs[j + 1] = key_id
	}
}

fn (mut s Sampler) sample_impl(logits []f64, allowed []bool, has_mask bool) !tokenizer.TokenId {
	if !s.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'sampler is not initialized')
	}
	if logits.len == 0 {
		return errors.new_literal(err_invalid_input, .invalid_input, 'logits must not be empty')
	}
	if has_mask && allowed.len != logits.len {
		return errors.new_literal(err_invalid_input, .invalid_input, 'allowed mask length mismatch')
	}
	mut allowed_count := 0
	for i := 0; i < logits.len; i++ {
		if !math.is_finite(logits[i]) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite logit')
		}
		if !has_mask || allowed[i] {
			allowed_count++
		}
	}
	if allowed_count == 0 {
		return errors.new_literal(err_all_masked, .invalid_input, 'all tokens are masked')
	}
	if s.cfg.strategy == .greedy {
		mut best_idx := -1
		mut best_val := 0.0
		for i := 0; i < logits.len; i++ {
			if has_mask && !allowed[i] {
				continue
			}
			if best_idx < 0 || logits[i] > best_val {
				best_idx = i
				best_val = logits[i]
			}
		}
		return tokenizer.TokenId(best_idx)
	}
	mut idxs := []int{len: allowed_count, cap: allowed_count}
	mut probs := []f64{len: allowed_count, cap: allowed_count}
	defer {
		unsafe {
			idxs.free()
			probs.free()
		}
	}
	mut k := 0
	mut max_z := 0.0
	for i := 0; i < logits.len; i++ {
		if has_mask && !allowed[i] {
			continue
		}
		z := logits[i] / s.cfg.temperature
		if k == 0 || z > max_z {
			max_z = z
		}
		idxs[k] = i
		probs[k] = z
		k++
	}
	mut sum_p := 0.0
	for i := 0; i < allowed_count; i++ {
		p := math.exp(probs[i] - max_z)
		probs[i] = p
		sum_p += p
	}
	if sum_p <= 0.0 || !math.is_finite(sum_p) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite softmax sum')
	}
	for i := 0; i < allowed_count; i++ {
		probs[i] /= sum_p
	}
	sort_candidates_desc(mut idxs, mut probs)
	mut keep := allowed_count
	if s.cfg.strategy in [.temperature_top_k, .temperature_top_k_top_p] && s.cfg.top_k < keep {
		keep = s.cfg.top_k
	}
	if s.cfg.strategy in [.temperature_top_p, .temperature_top_k_top_p] {
		mut cum := 0.0
		mut nucleus_keep := keep
		for i := 0; i < keep; i++ {
			cum += probs[i]
			if cum >= s.cfg.top_p {
				nucleus_keep = i + 1
				break
			}
		}
		keep = nucleus_keep
	}
	mut kept_sum := 0.0
	for i := 0; i < keep; i++ {
		kept_sum += probs[i]
	}
	u := s.rng.next_f64_unit() or {
		errors.destroy_error(err)
		return errors.new_literal(err_uninitialized, .invalid_input, 'rng sampling failed')
	}
	target := u * kept_sum
	mut cdf := 0.0
	mut chosen := keep - 1
	for i := 0; i < keep; i++ {
		cdf += probs[i]
		if target < cdf {
			chosen = i
			break
		}
	}
	return tokenizer.TokenId(idxs[chosen])
}

fn logit_table_next_logits_fn(self voidptr, ctx &bctx.Context, step u32, history []tokenizer.TokenId, mut dst []f64) !int {
	_ = history
	ai.check_ctx(ctx, err_invalid_context, err_canceled, err_deadline_exceeded)!
	if self == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'nil logit table generator')
	}
	g := unsafe { &LogitTableGenerator(self) }
	if !g.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'logit table generator not initialized')
	}
	if dst.len < g.vocab_size {
		return errors.new_literal(err_invalid_input, .invalid_input, 'destination logits buffer too small')
	}
	row := g.rows[int(step) % g.rows.len]
	for i := 0; i < g.vocab_size; i++ {
		dst[i] = row[i]
	}
	return g.vocab_size
}

fn (mut s TokenStream) append_emitted_bytes(src []u8, n int) {
	if n <= 0 {
		return
	}
	if s.emitted_text.len + n > s.emitted_text.cap {
		mut new_cap := if s.emitted_text.cap > 0 { s.emitted_text.cap * 2 } else { 256 }
		for new_cap < s.emitted_text.len + n {
			new_cap *= 2
		}
		mut nb := []u8{len: s.emitted_text.len + n, cap: new_cap}
		for i := 0; i < s.emitted_text.len; i++ {
			nb[i] = s.emitted_text[i]
		}
		for i := 0; i < n; i++ {
			nb[s.emitted_text.len + i] = src[i]
		}
		if s.emitted_text.cap > 0 {
			unsafe { s.emitted_text.free() }
		}
		s.emitted_text = nb
		return
	}
	for i := 0; i < n; i++ {
		s.emitted_text << src[i]
	}
}

fn (mut s TokenStream) next_impl(ctx &bctx.Context, allowed []bool, has_mask bool, mut budget resources.Budget) !(TokenChunk, bool) {
	if !s.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'token stream is not initialized')
	}
	if s.closed {
		return errors.new_literal(err_closed, .closed, 'token stream is closed')
	}
	if s.finished {
		return TokenChunk{}, false
	}
	ai.check_ctx(ctx, err_invalid_context, err_canceled, err_deadline_exceeded) or {
		code := errors.code_of(err)
		if code == err_canceled {
			s.reason = .canceled
		} else if code == err_deadline_exceeded {
			s.reason = .deadline_exceeded
		} else {
			s.reason = .provider_error
		}
		s.finished = true
		return err
	}
	if s.gen_tokens >= u64(s.opts.max_new_tokens) {
		s.reason = .max_tokens
		s.finished = true
		return TokenChunk{}, false
	}
	now_ns := ctx.clock_source().now_ns()
	if !s.has_started {
		s.start_mono_ns = now_ns
		s.has_started = true
	}
	if now_ns >= s.start_mono_ns
		&& (now_ns - s.start_mono_ns) >= s.opts.max_time_ms * u64(1_000_000) {
		s.reason = .deadline_exceeded
		s.finished = true
		return errors.new_literal(err_deadline_exceeded, .timeout, 'generation max_time_ms exceeded')
	}
	lease, acquired := budget.try_acquire(1) or {
		code := errors.code_of(err)
		errors.destroy_error(err)
		s.reason = .budget_exhausted
		s.finished = true
		if code == resources.err_closed {
			return errors.new_literal(err_closed, .closed, 'budget is closed')
		}
		return errors.new_literal(err_budget_exceeded, .limit_exceeded, 'token budget error')
	}
	if !acquired {
		s.reason = .budget_exhausted
		s.finished = true
		return errors.new_literal(err_budget_exceeded, .limit_exceeded, 'token budget exhausted')
	}
	s.held_leases << lease
	n_logits := s.generator.next_logits_fn(s.generator.self, ctx, s.step, s.history, mut s.logits_buf) or {
		code := errors.code_of(err)
		errors.destroy_error(err)
		if code == err_canceled {
			s.reason = .canceled
			s.finished = true
			return errors.new_literal(err_canceled, .canceled, 'generation canceled in provider')
		}
		if code == err_deadline_exceeded {
			s.reason = .deadline_exceeded
			s.finished = true
			return errors.new_literal(err_deadline_exceeded, .timeout, 'generation deadline exceeded in provider')
		}
		s.reason = .provider_error
		s.finished = true
		return errors.new_literal(err_provider_failed, .unavailable, 'token generator failed')
	}
	if n_logits != s.generator.vocab_size {
		s.reason = .provider_error
		s.finished = true
		return errors.new_literal(err_provider_failed, .invalid_input, 'token generator returned unexpected logit count')
	}
	tok_id := if has_mask {
		s.sampler.sample_with_mask(s.logits_buf, allowed)!
	} else {
		s.sampler.sample_next(s.logits_buf)!
	}
	if s.opts.has_eos_token && tok_id == s.opts.eos_token_id {
		s.reason = .eos_token
		s.finished = true
		return TokenChunk{}, false
	}
	for sid in s.opts.stop_token_ids {
		if tok_id == sid {
			s.reason = .eos_token
			s.finished = true
			return TokenChunk{}, false
		}
	}
	mut max_l := s.logits_buf[0]
	for i := 1; i < s.logits_buf.len; i++ {
		if s.logits_buf[i] > max_l {
			max_l = s.logits_buf[i]
		}
	}
	mut sum_exp := 0.0
	for i := 0; i < s.logits_buf.len; i++ {
		sum_exp += math.exp(s.logits_buf[i] - max_l)
	}
	lp := (s.logits_buf[int(tok_id)] - max_l) - math.log(sum_exp)

	mut tbuf := []u8{len: 256, cap: 256}
	defer {
		if tbuf.cap > 0 {
			unsafe { tbuf.free() }
		}
	}
	tlen := s.tok.token_bytes_into(tok_id, mut tbuf) or {
		code := errors.code_of(err)
		errors.destroy_error(err)
		if code == tokenizer.err_buffer_too_small {
			unsafe { tbuf.free() }
			tbuf = []u8{len: 4096, cap: 4096}
			n_retry := s.tok.token_bytes_into(tok_id, mut tbuf) or {
				errors.destroy_error(err)
				s.reason = .provider_error
				s.finished = true
				return errors.new_literal(err_provider_failed, .invalid_input, 'failed to decode generated token')
			}
			n_retry
		} else {
			s.reason = .provider_error
			s.finished = true
			return errors.new_literal(err_provider_failed, .invalid_input, 'failed to decode generated token')
		}
	}
	s.append_emitted_bytes(tbuf, tlen)
	for seq in s.opts.stop_sequences {
		if bytes_contains_str(s.emitted_text, seq) {
			s.reason = .stop_sequence
			s.finished = true
			return TokenChunk{}, false
		}
	}
	tok_str := if tlen == 0 { '' } else { tbuf[..tlen].bytestr() }
	s.history << tok_id
	s.gen_tokens++
	idx := s.step
	s.step++
	return TokenChunk{
		token_id: tok_id
		text:     tok_str
		index:    idx
		logprob:  lp
		is_final: false
		owned:    true
	}, true
}

// guarantees_cross_hardware_determinism reports false: reproducibility is conditioned on hardware/provider.
pub fn guarantees_cross_hardware_determinism() bool {
	return false
}

// validate verifies SamplerConfig strategy, finite positive temperature, top_k/top_p bounds, and RNG algo.
pub fn (c SamplerConfig) validate() ! {
	if c.strategy == .unset || c.rng_algo == .unset {
		return errors.new_literal(err_invalid_config, .invalid_input, 'sampler strategy and rng_algo must not be unset')
	}
	if !math.is_finite(c.repetition_penalty) || c.repetition_penalty < 1.0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'repetition_penalty must be finite and >= 1.0')
	}
	if c.strategy != .greedy {
		if !math.is_finite(c.temperature) || c.temperature <= 0.0 {
			return errors.new_literal(err_invalid_config, .invalid_input, 'temperature must be finite and positive')
		}
		if c.strategy in [.temperature_top_k, .temperature_top_k_top_p] && c.top_k <= 0 {
			return errors.new_literal(err_invalid_config, .invalid_input, 'top_k must be positive')
		}
		if c.strategy in [.temperature_top_p, .temperature_top_k_top_p]
			&& (!math.is_finite(c.top_p) || c.top_p <= 0.0 || c.top_p > 1.0) {
			return errors.new_literal(err_invalid_config, .invalid_input, 'top_p must be finite in (0.0, 1.0]')
		}
	}
}

// new_sampler constructs a conditioned deterministic Sampler from SamplerConfig.
pub fn new_sampler(cfg SamplerConfig) !Sampler {
	cfg.validate()!
	rng := random.seeded(random.seed_from_u64(cfg.seed), cfg.rng_algo) or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'failed to seed sampler rng')
	}
	return Sampler{
		initialized: true
		cfg:         cfg
		rng:         rng
	}
}

// is_valid reports whether Sampler is initialized.
pub fn (s &Sampler) is_valid() bool {
	return s.initialized
}

// sample_next selects a TokenId from finite logits according to SamplerConfig.
pub fn (mut s Sampler) sample_next(logits []f64) !tokenizer.TokenId {
	return s.sample_impl(logits, []bool{}, false)
}

// sample_with_mask selects a TokenId restricted to indices where allowed[i] == true.
pub fn (mut s Sampler) sample_with_mask(logits []f64, allowed []bool) !tokenizer.TokenId {
	return s.sample_impl(logits, allowed, true)
}

// destroy resets Sampler state idempotently under -gc none.
pub fn (mut s Sampler) destroy() {
	s.initialized = false
	s = Sampler{}
}

// validate verifies GenerationOptions token/time/buffer ceilings and embedded SamplerConfig.
pub fn (o GenerationOptions) validate() ! {
	if o.max_new_tokens == 0 || o.max_prompt_tokens == 0 || o.max_time_ms == 0
		|| o.stream_buffer_cap <= 0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'generation options require positive limits')
	}
	if o.max_time_ms > max_u64 / u64(1_000_000) {
		return errors.new_literal(err_invalid_config, .invalid_input, 'max_time_ms overflows nanoseconds')
	}
	o.sampler.validate()!
}

// destroy releases owned TokenChunk text idempotently under -gc none.
pub fn (mut c TokenChunk) destroy() {
	if !c.owned {
		return
	}
	c.owned = false
	free_str_owned(c.text)
	c = TokenChunk{}
}

// validate checks TokenGeneratorRef function pointer, vocab_size, and provider_id.
pub fn (g TokenGeneratorRef) validate() ! {
	if g.self == unsafe { nil } || g.next_logits_fn == unsafe { nil } || g.vocab_size <= 0
		|| !ai.is_safe_id(g.provider_id) {
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid token generator ref')
	}
}

// new_logit_table_generator builds a deterministic pure-V generator from scripted logit rows.
pub fn new_logit_table_generator(rows [][]f64, vocab_size int, provider_id string) !LogitTableGenerator {
	if rows.len == 0 || vocab_size <= 0 || !ai.is_safe_id(provider_id) {
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid logit table generator config')
	}
	for row in rows {
		if row.len != vocab_size {
			return errors.new_literal(err_invalid_config, .invalid_input, 'logit row length does not match vocab_size')
		}
		for v in row {
			if !math.is_finite(v) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite logit in table')
			}
		}
	}
	mut cloned_rows := [][]f64{len: rows.len, cap: rows.len}
	for i := 0; i < rows.len; i++ {
		mut r := []f64{len: vocab_size, cap: vocab_size}
		for j := 0; j < vocab_size; j++ {
			r[j] = rows[i][j]
		}
		cloned_rows[i] = r
	}
	return LogitTableGenerator{
		initialized: true
		rows:        cloned_rows
		vocab_size:  vocab_size
		provider_id: clone_str_owned(provider_id)
	}
}

// logit_table_generator_ref returns a non-Result borrowed TokenGeneratorRef pointing to g (g must outlive TokenStream).
pub fn logit_table_generator_ref(g &LogitTableGenerator) TokenGeneratorRef {
	return TokenGeneratorRef{
		self:           voidptr(g)
		next_logits_fn: logit_table_next_logits_fn
		vocab_size:     g.vocab_size
		provider_id:    g.provider_id
	}
}

// destroy releases scripted logit rows idempotently under -gc none.
pub fn (mut g LogitTableGenerator) destroy() {
	if !g.initialized {
		return
	}
	g.initialized = false
	for row in g.rows {
		if row.cap > 0 {
			unsafe { row.free() }
		}
	}
	if g.rows.cap > 0 {
		unsafe { g.rows.free() }
	}
	free_str_owned(g.provider_id)
	g = LogitTableGenerator{}
}

// new_token_stream creates a pull-based TokenStream borrowing tok and generator.
pub fn new_token_stream(prompt_ids []tokenizer.TokenId, tok &tokenizer.Tokenizer, generator TokenGeneratorRef, opts GenerationOptions) !TokenStream {
	if tok == unsafe { nil } || !tok.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'tokenizer is not initialized')
	}
	generator.validate()!
	opts.validate()!
	if prompt_ids.len == 0 || u32(prompt_ids.len) > opts.max_prompt_tokens {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'prompt_ids length invalid or exceeds max_prompt_tokens')
	}
	total_hist := u64(prompt_ids.len) + u64(opts.max_new_tokens)
	if total_hist > u64(max_int) {
		return errors.new_literal(err_invalid_config, .invalid_input, 'history capacity overflow')
	}
	mut sampler := new_sampler(opts.sampler)!
	mut stop_ids := []tokenizer.TokenId{len: opts.stop_token_ids.len, cap: opts.stop_token_ids.len}
	for i := 0; i < opts.stop_token_ids.len; i++ {
		stop_ids[i] = opts.stop_token_ids[i]
	}
	mut stop_seqs := []string{len: opts.stop_sequences.len, cap: opts.stop_sequences.len}
	for i := 0; i < opts.stop_sequences.len; i++ {
		stop_seqs[i] = clone_str_owned(opts.stop_sequences[i])
	}
	hist_cap := int(if total_hist > 1024 { u64(1024) } else { total_hist })
	mut history := []tokenizer.TokenId{cap: hist_cap}
	unsafe { history.flags.set(.noslices) }
	for id in prompt_ids {
		history << id
	}
	lease_cap := int(if u64(opts.max_new_tokens) > 1024 {
		u64(1024)
	} else {
		u64(opts.max_new_tokens)
	})
	mut held_leases := []resources.Lease{cap: lease_cap}
	unsafe { held_leases.flags.set(.noslices) }
	logits_buf := []f64{len: generator.vocab_size, cap: generator.vocab_size}
	emitted_text := []u8{cap: opts.stream_buffer_cap}
	cloned_opts := GenerationOptions{
		max_new_tokens:    opts.max_new_tokens
		max_prompt_tokens: opts.max_prompt_tokens
		max_time_ms:       opts.max_time_ms
		eos_token_id:      opts.eos_token_id
		has_eos_token:     opts.has_eos_token
		stop_token_ids:    stop_ids
		stop_sequences:    stop_seqs
		sampler:           opts.sampler
		stream_buffer_cap: opts.stream_buffer_cap
	}
	return TokenStream{
		initialized:   true
		closed:        false
		finished:      false
		reason:        .running
		opts:          cloned_opts
		sampler:       sampler
		generator:     generator
		tok:           unsafe { tok }
		history:       history
		logits_buf:    logits_buf
		emitted_text:  emitted_text
		held_leases:   held_leases
		prompt_tokens: u64(prompt_ids.len)
		gen_tokens:    0
		step:          0
	}
}

// is_valid reports whether TokenStream is initialized.
pub fn (s &TokenStream) is_valid() bool {
	return s.initialized
}

// next advances the stream by one token, checking ctx cancellation/deadline and budget.
// Returns (chunk, true) on emitted token or (TokenChunk{}, false) on normal stop.
pub fn (mut s TokenStream) next(ctx &bctx.Context, mut budget resources.Budget) !(TokenChunk, bool) {
	return s.next_impl(ctx, []bool{}, false, mut budget)
}

// next_masked advances the stream by one token restricted to indices where allowed[i] == true.
pub fn (mut s TokenStream) next_masked(ctx &bctx.Context, allowed []bool, mut budget resources.Budget) !(TokenChunk, bool) {
	return s.next_impl(ctx, allowed, true, mut budget)
}

// stop_reason returns the current or terminal StopReason of TokenStream.
pub fn (s &TokenStream) stop_reason() StopReason {
	return s.reason
}

// usage returns cumulative prompt and completion TokenUsage for TokenStream.
pub fn (s &TokenStream) usage() !ai.TokenUsage {
	if !s.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'token stream is not initialized')
	}
	return ai.new_token_usage(s.prompt_tokens, s.gen_tokens, 0, resources.unavailable_cost())
}

// close terminates TokenStream cleanly so subsequent next() calls return err_closed.
pub fn (mut s TokenStream) close() {
	s.closed = true
	for i := 0; i < s.held_leases.len; i++ {
		s.held_leases[i].release()
	}
	s.held_leases.clear()
}

// destroy releases TokenStream internal buffers idempotently under -gc none.
pub fn (mut s TokenStream) destroy() {
	if !s.initialized {
		return
	}
	s.initialized = false
	s.closed = true
	for i := 0; i < s.held_leases.len; i++ {
		s.held_leases[i].release()
	}
	if s.held_leases.cap > 0 {
		unsafe { s.held_leases.free() }
	}
	s.sampler.destroy()
	if s.opts.stop_token_ids.cap > 0 {
		unsafe { s.opts.stop_token_ids.free() }
	}
	if s.opts.stop_sequences.cap > 0 {
		unsafe { s.opts.stop_sequences.free() }
	}
	if s.history.cap > 0 {
		unsafe { s.history.free() }
	}
	if s.logits_buf.cap > 0 {
		unsafe { s.logits_buf.free() }
	}
	if s.emitted_text.cap > 0 {
		unsafe { s.emitted_text.free() }
	}
	s.tok = unsafe { nil }
	s = TokenStream{}
}
