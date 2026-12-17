module generate

import ai.tokenizer
import base.context as bctx
import base.errors
import base.resources
import kernels.random
import math

fn make_gen_tokenizer() tokenizer.Tokenizer {
	cfg := tokenizer.TokenizerConfig{
		vocab_version:          'v1'
		corpus_id:              'test-corpus'
		offset_unit:            .bytes
		unknown_policy:         .reject
		max_input_bytes:        1024
		max_output_tokens:      64
		allow_special_in_input: true
	}
	vocab := ['hi', 'there', '!', 'END']
	defer {
		unsafe { (&array(&vocab)).free() }
	}
	specials := [
		tokenizer.SpecialTokenSpec{
			id:   4
			text: '<eos>'
			kind: .eos
		},
	]
	defer {
		unsafe { specials.free() }
	}
	return tokenizer.new_tokenizer(cfg, vocab, specials) or { panic('tokenizer init failed') }
}

fn make_gen_budget(hard u64) resources.Budget {
	return resources.new_budget(resources.BudgetOptions{
		limits:            resources.Limits{
			soft: resources.finite_limit(hard)
			hard: resources.finite_limit(hard)
		}
		max_active_leases: 8
	}) or { panic('budget init failed') }
}

fn greedy_sampler_cfg() SamplerConfig {
	return SamplerConfig{
		strategy:           .greedy
		temperature:        1.0
		top_k:              1
		top_p:              1.0
		seed:               42
		rng_algo:           .pcg32_v1
		repetition_penalty: 1.0
	}
}

fn test_zero_configs_fail_closed() {
	assert !guarantees_cross_hardware_determinism()

	zero_sc := SamplerConfig{}
	if _ := zero_sc.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}

	zero_go := GenerationOptions{}
	if _ := zero_go.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}

	zero_ref := TokenGeneratorRef{}
	if _ := zero_ref.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		errors.destroy_error(err)
	}
}

fn test_sampler_greedy_reproducible_masked_and_nan() {
	// Greedy argmax oracle with tie-breaking (smallest index wins)
	mut gs := new_sampler(greedy_sampler_cfg()) or { panic(err) }
	defer {
		gs.destroy()
		gs.destroy()
	}
	assert gs.is_valid()
	l1 := [1.0, 5.0, 5.0, 2.0]
	defer {
		unsafe { l1.free() }
	}
	assert (gs.sample_next(l1) or { panic(err) }) == tokenizer.TokenId(1)

	// Masked sampling restricts to allowed indices
	l2 := [1.0, 5.0, 4.0, 2.0]
	defer {
		unsafe { l2.free() }
	}
	m2 := [true, false, true, false]
	defer {
		unsafe { m2.free() }
	}
	assert (gs.sample_with_mask(l2, m2) or { panic(err) }) == tokenizer.TokenId(2)

	// All-false mask fails with err_all_masked
	l3 := [1.0, 2.0, 3.0]
	defer {
		unsafe { l3.free() }
	}
	m3 := [false, false, false]
	defer {
		unsafe { m3.free() }
	}
	if _ := gs.sample_with_mask(l3, m3) {
		assert false
	} else {
		assert errors.code_of(err) == err_all_masked
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}

	// NaN logit rejected
	ln := [1.0, math.nan(), 3.0]
	defer {
		unsafe { ln.free() }
	}
	if _ := gs.sample_next(ln) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}

	// Same-seed stochastic reproducibility (top-k + top-p)
	st_cfg := SamplerConfig{
		strategy:           .temperature_top_k_top_p
		temperature:        0.8
		top_k:              3
		top_p:              0.95
		seed:               123456
		rng_algo:           .xoshiro256ss_v1
		repetition_penalty: 1.0
	}
	mut s1 := new_sampler(st_cfg) or { panic(err) }
	defer {
		s1.destroy()
	}
	mut s2 := new_sampler(st_cfg) or { panic(err) }
	defer {
		s2.destroy()
	}
	logits := [0.1, 1.2, 2.3, 0.4, 1.9]
	defer {
		unsafe { logits.free() }
	}
	for _ in 0 .. 16 {
		a := s1.sample_next(logits) or { panic(err) }
		b := s2.sample_next(logits) or { panic(err) }
		assert a == b
	}
}

fn test_token_stream_stop_reasons_and_cancellation() ! {
	mut tok_box := []tokenizer.Tokenizer{len: 1, cap: 1}
	tok_box[0] = make_gen_tokenizer()
	tok_ref := unsafe { &tok_box[0] }
	defer {
		tok_box[0].destroy()
		unsafe { tok_box.free() }
	}
	ctx := bctx.background()
	mut budget := make_gen_budget(64)
	defer {
		budget.destroy()
	}
	prompt := [tokenizer.TokenId(0)]
	defer {
		unsafe { prompt.free() }
	}

	// 1. EOS token stop reason (emits 2 tokens then hits token 4 = <eos>)
	r_eos_0 := [0.0, 5.0, 0.0, 0.0, 0.0]
	r_eos_1 := [0.0, 0.0, 5.0, 0.0, 0.0]
	r_eos_2 := [0.0, 0.0, 0.0, 0.0, 5.0]
	rows_eos := [r_eos_0, r_eos_1, r_eos_2]
	defer {
		unsafe {
			r_eos_0.free()
			r_eos_1.free()
			r_eos_2.free()
			rows_eos.free()
		}
	}
	mut gen_eos_box := []LogitTableGenerator{len: 1, cap: 1}
	gen_eos_box[0] = new_logit_table_generator(rows_eos, 5, 'table-eos') or { panic(err) }
	gen_eos_ref := unsafe { &gen_eos_box[0] }
	defer {
		gen_eos_box[0].destroy()
		gen_eos_box[0].destroy()
		unsafe { gen_eos_box.free() }
	}
	opts_eos := GenerationOptions{
		max_new_tokens:    10
		max_prompt_tokens: 16
		max_time_ms:       5000
		eos_token_id:      tokenizer.TokenId(4)
		has_eos_token:     true
		sampler:           greedy_sampler_cfg()
		stream_buffer_cap: 64
	}
	mut st_eos_box := []TokenStream{len: 1, cap: 1}
	st_eos_box[0] = new_token_stream(prompt, tok_ref, logit_table_generator_ref(gen_eos_ref),
		opts_eos)!
	defer {
		st_eos_box[0].destroy()
		st_eos_box[0].destroy()
		unsafe { st_eos_box.free() }
	}
	assert st_eos_box[0].is_valid()
	mut emitted_eos := 0
	for {
		mut ch, has_more := st_eos_box[0].next(&ctx, mut budget) or { panic(err) }
		if !has_more {
			break
		}
		emitted_eos++
		ch.destroy()
		ch.destroy()
	}
	assert emitted_eos == 2
	assert st_eos_box[0].stop_reason() == .eos_token
	u_eos := st_eos_box[0].usage() or { panic(err) }
	assert u_eos.prompt_tokens == 1
	assert u_eos.completion_tokens == 2

	// 2. max_tokens stop reason
	r_max_0 := [5.0, 0.0, 0.0, 0.0, 0.0]
	rows_max := [r_max_0]
	defer {
		unsafe {
			r_max_0.free()
			rows_max.free()
		}
	}
	mut gen_max_box := []LogitTableGenerator{len: 1, cap: 1}
	gen_max_box[0] = new_logit_table_generator(rows_max, 5, 'table-max') or { panic(err) }
	gen_max_ref := unsafe { &gen_max_box[0] }
	defer {
		gen_max_box[0].destroy()
		unsafe { gen_max_box.free() }
	}
	opts_max := GenerationOptions{
		max_new_tokens:    3
		max_prompt_tokens: 16
		max_time_ms:       5000
		sampler:           greedy_sampler_cfg()
		stream_buffer_cap: 64
	}
	mut st_max_box := []TokenStream{len: 1, cap: 1}
	st_max_box[0] = new_token_stream(prompt, tok_ref, logit_table_generator_ref(gen_max_ref),
		opts_max)!
	defer {
		st_max_box[0].destroy()
		unsafe { st_max_box.free() }
	}
	mut emitted_max := 0
	for {
		mut ch, has_more := st_max_box[0].next(&ctx, mut budget) or { panic(err) }
		if !has_more {
			break
		}
		emitted_max++
		ch.destroy()
	}
	assert emitted_max == 3
	assert st_max_box[0].stop_reason() == .max_tokens

	// 3. stop_sequence stop reason
	r_seq_0 := [0.0, 5.0, 0.0, 0.0, 0.0]
	r_seq_1 := [0.0, 0.0, 0.0, 5.0, 0.0]
	rows_seq := [r_seq_0, r_seq_1]
	defer {
		unsafe {
			r_seq_0.free()
			r_seq_1.free()
			rows_seq.free()
		}
	}
	mut gen_seq_box := []LogitTableGenerator{len: 1, cap: 1}
	gen_seq_box[0] = new_logit_table_generator(rows_seq, 5, 'table-seq') or { panic(err) }
	gen_seq_ref := unsafe { &gen_seq_box[0] }
	defer {
		gen_seq_box[0].destroy()
		unsafe { gen_seq_box.free() }
	}
	stop_seqs := ['END']
	defer {
		unsafe { (&array(&stop_seqs)).free() }
	}
	opts_seq := GenerationOptions{
		max_new_tokens:    10
		max_prompt_tokens: 16
		max_time_ms:       5000
		stop_sequences:    stop_seqs
		sampler:           greedy_sampler_cfg()
		stream_buffer_cap: 64
	}
	mut st_seq_box := []TokenStream{len: 1, cap: 1}
	st_seq_box[0] = new_token_stream(prompt, tok_ref, logit_table_generator_ref(gen_seq_ref),
		opts_seq)!
	defer {
		st_seq_box[0].destroy()
		unsafe { st_seq_box.free() }
	}
	mut c1, ok1 := st_seq_box[0].next(&ctx, mut budget) or { panic(err) }
	assert ok1 && c1.text == 'there'
	c1.destroy()
	_, ok2 := st_seq_box[0].next(&ctx, mut budget) or { panic(err) }
	assert !ok2
	assert st_seq_box[0].stop_reason() == .stop_sequence

	// 4. Cancellation stop reason
	mut root_ctx := bctx.background()
	defer {
		root_ctx.destroy()
	}
	mut cctx, mut cancel := bctx.with_cancel_bounded(mut root_ctx, 4, 4) or { panic(err) }
	defer {
		cancel.close()
		cctx.destroy()
	}
	cancel.cancel()
	mut st_can_box := []TokenStream{len: 1, cap: 1}
	st_can_box[0] = new_token_stream(prompt, tok_ref, logit_table_generator_ref(gen_max_ref),
		opts_max)!
	defer {
		st_can_box[0].destroy()
		unsafe { st_can_box.free() }
	}
	if _, _ := st_can_box[0].next(&cctx, mut budget) {
		assert false
	} else {
		assert errors.code_of(err) == err_canceled
		assert errors.category_of(err) == .canceled
		errors.destroy_error(err)
	}
	assert st_can_box[0].stop_reason() == .canceled

	// 5. Budget exhausted stop reason
	mut zero_budget := make_gen_budget(1)
	defer {
		zero_budget.destroy()
	}
	mut hold_lease := zero_budget.acquire(1) or { panic(err) }
	defer {
		hold_lease.release()
	}
	mut st_bud_box := []TokenStream{len: 1, cap: 1}
	st_bud_box[0] = new_token_stream(prompt, tok_ref, logit_table_generator_ref(gen_max_ref),
		opts_max)!
	defer {
		st_bud_box[0].destroy()
		unsafe { st_bud_box.free() }
	}
	if _, _ := st_bud_box[0].next(&ctx, mut zero_budget) {
		assert false
	} else {
		assert errors.code_of(err) == err_budget_exceeded
		assert errors.category_of(err) == .limit_exceeded
		errors.destroy_error(err)
	}
	assert st_bud_box[0].stop_reason() == .budget_exhausted

	// 6. Close fails closed
	st_max_box[0].close()
	if _, _ := st_max_box[0].next(&ctx, mut budget) {
		assert false
	} else {
		assert errors.code_of(err) == err_closed
		assert errors.category_of(err) == .closed
		errors.destroy_error(err)
	}
}

struct ManualClockState {
mut:
	now_ns u64
}

fn manual_clock_now(user_data voidptr) u64 {
	st := unsafe { &ManualClockState(user_data) }
	return st.now_ns
}

fn test_budget_exhaustion_after_n_tokens_and_max_time_ms() ! {
	mut tok_box := []tokenizer.Tokenizer{len: 1, cap: 1}
	tok_box[0] = make_gen_tokenizer()
	tok_ref := unsafe { &tok_box[0] }
	defer {
		tok_box[0].destroy()
		unsafe { tok_box.free() }
	}
	prompt := [tokenizer.TokenId(0)]
	defer {
		unsafe { prompt.free() }
	}
	r0 := [5.0, 0.0, 0.0, 0.0, 0.0]
	rows := [r0]
	defer {
		unsafe {
			r0.free()
			rows.free()
		}
	}
	mut gen_box := []LogitTableGenerator{len: 1, cap: 1}
	gen_box[0] = new_logit_table_generator(rows, 5, 'table-bud-time') or { panic(err) }
	gen_ref := unsafe { &gen_box[0] }
	defer {
		gen_box[0].destroy()
		unsafe { gen_box.free() }
	}

	// 1. Budget = 3 with max_new_tokens = 10 emits 3 tokens then fails with err_budget_exceeded.
	ctx := bctx.background()
	mut bud3 := make_gen_budget(3)
	defer {
		bud3.destroy()
	}
	opts10 := GenerationOptions{
		max_new_tokens:    10
		max_prompt_tokens: 16
		max_time_ms:       5000
		sampler:           greedy_sampler_cfg()
		stream_buffer_cap: 64
	}
	mut st1_box := []TokenStream{len: 1, cap: 1}
	st1_box[0] = new_token_stream(prompt, tok_ref, logit_table_generator_ref(gen_ref),
		opts10)!
	defer {
		st1_box[0].destroy()
		unsafe { st1_box.free() }
	}
	mut emitted := 0
	for _ in 0 .. 3 {
		mut ch, ok := st1_box[0].next(&ctx, mut bud3)!
		assert ok
		emitted++
		ch.destroy()
	}
	assert emitted == 3
	if _, _ := st1_box[0].next(&ctx, mut bud3) {
		assert false
	} else {
		assert errors.code_of(err) == err_budget_exceeded
		assert errors.category_of(err) == .limit_exceeded
		errors.destroy_error(err)
	}
	assert st1_box[0].stop_reason() == .budget_exhausted

	// 2. Manual clock advancing past max_time_ms fails with err_deadline_exceeded.
	mut clk_state := ManualClockState{
		now_ns: 1_000_000_000
	}
	clk_src := bctx.new_monotonic_source(manual_clock_now, voidptr(&clk_state), 1)!
	mut clk_ctx := bctx.background_with_clock(clk_src)!
	defer {
		clk_ctx.destroy()
	}
	mut bud10 := make_gen_budget(16)
	defer {
		bud10.destroy()
	}
	opts_t := GenerationOptions{
		max_new_tokens:    10
		max_prompt_tokens: 16
		max_time_ms:       50
		sampler:           greedy_sampler_cfg()
		stream_buffer_cap: 64
	}
	mut st2_box := []TokenStream{len: 1, cap: 1}
	st2_box[0] = new_token_stream(prompt, tok_ref, logit_table_generator_ref(gen_ref),
		opts_t)!
	defer {
		st2_box[0].destroy()
		unsafe { st2_box.free() }
	}
	mut ch0, ok0 := st2_box[0].next(&clk_ctx, mut bud10)!
	assert ok0
	ch0.destroy()
	clk_state.now_ns += u64(50) * u64(1_000_000)
	if _, _ := st2_box[0].next(&clk_ctx, mut bud10) {
		assert false
	} else {
		assert errors.code_of(err) == err_deadline_exceeded
		assert errors.category_of(err) == .timeout
		errors.destroy_error(err)
	}
	assert st2_box[0].stop_reason() == .deadline_exceeded
}

// Independent O(V^2) insertion-sort reference oracle matching HEAD d916b7a exact semantics.
fn oracle_sample_quadratic(logits []f64, allowed []bool, has_mask bool, cfg SamplerConfig, mut rng random.Rng) !tokenizer.TokenId {
	mut allowed_count := 0
	for i := 0; i < logits.len; i++ {
		if !math.is_finite(logits[i]) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite')
		}
		if !has_mask || allowed[i] {
			allowed_count++
		}
	}
	if allowed_count == 0 {
		return errors.new_literal(err_all_masked, .invalid_input, 'all masked')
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
		z := logits[i] / cfg.temperature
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
	for i := 1; i < allowed_count; i++ {
		kp := probs[i]
		ki := idxs[i]
		mut j := i - 1
		for j >= 0 && (probs[j] < kp || (probs[j] == kp && idxs[j] > ki)) {
			probs[j + 1] = probs[j]
			idxs[j + 1] = idxs[j]
			j--
		}
		probs[j + 1] = kp
		idxs[j + 1] = ki
	}
	mut keep := allowed_count
	if cfg.strategy in [.temperature_top_k, .temperature_top_k_top_p] && cfg.top_k < keep {
		keep = cfg.top_k
	}
	if cfg.strategy in [.temperature_top_p, .temperature_top_k_top_p] {
		mut cum := 0.0
		mut nk := keep
		for i := 0; i < keep; i++ {
			cum += probs[i]
			if cum >= cfg.top_p {
				nk = i + 1
				break
			}
		}
		keep = nk
	}
	mut kept_sum := 0.0
	for i := 0; i < keep; i++ {
		kept_sum += probs[i]
	}
	u := rng.next_f64_unit()!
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

fn test_ad24_ad26_differential_oracle_parity_and_scratch_reuse() ! {
	sizes := [1, 2, 19, 20, 21, 64, 512]
	defer {
		unsafe { sizes.free() }
	}
	strategies := [
		SamplingStrategy.temperature_top_k,
		SamplingStrategy.temperature_top_p,
		SamplingStrategy.temperature_top_k_top_p,
	]
	defer {
		unsafe { strategies.free() }
	}
	ks := [1, 3, 20, 40, 256, 1024]
	defer {
		unsafe { ks.free() }
	}
	mut lcg := u64(0x13579bdf2468ace0)
	for v in sizes {
		mut logits := []f64{len: v, cap: v}
		defer {
			unsafe { logits.free() }
		}
		mut mask := []bool{len: v, cap: v}
		defer {
			unsafe { mask.free() }
		}
		mut any_allowed := false
		for i := 0; i < v; i++ {
			lcg = lcg * u64(6364136223846793005) + u64(1442695040888963407)
			// Inject frequent ties (quantized buckets) to stress tie-breaking (id asc).
			bucket := int((lcg >> 33) % u64(13))
			logits[i] = f64(bucket - 6) * 0.5
			allowed := (lcg & u64(3)) != 0
			mask[i] = allowed
			if allowed {
				any_allowed = true
			}
		}
		if !any_allowed {
			mask[0] = true
		}
		sync_logits := [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
		defer {
			unsafe { sync_logits.free() }
		}
		for strat in strategies {
			for tk in ks {
				cfg := SamplerConfig{
					strategy:           strat
					temperature:        0.75
					top_k:              tk
					top_p:              0.85
					seed:               u64(v * 97 + tk * 13 + int(strat))
					rng_algo:           .xoshiro256ss_v1
					repetition_penalty: 1.0
				}
				mut s := new_sampler(cfg)!
				defer {
					s.destroy()
					s.destroy()
				}
				mut orng := random.seeded(random.seed_from_u64(cfg.seed), cfg.rng_algo)!
				for _ in 0 .. 4 {
					got := s.sample_next(logits)!
					exp := oracle_sample_quadratic(logits, []bool{}, false, cfg, mut orng)!
					assert got == exp
					got_m := s.sample_with_mask(logits, mask)!
					exp_m := oracle_sample_quadratic(logits, mask, true, cfg, mut orng)!
					assert got_m == exp_m
				}
				// Verify RNG state stayed 100% in sync (critical for k == 1) via one extra draw.
				got_sync := s.sample_next(sync_logits)!
				exp_sync := oracle_sample_quadratic(sync_logits, []bool{}, false, cfg, mut orng)!
				assert got_sync == exp_sync
			}
		}
	}

	// Adversarial underflow ties (distinct raw logits that all normalize to 0.0) + ascending/descending/all-equal.
	underflow_logits := [-800.0, -790.0, -780.0, 0.0, -770.0, -760.0, -750.0, 0.0, -900.0]
	defer {
		unsafe { underflow_logits.free() }
	}
	uf_cfg := SamplerConfig{
		strategy:           .temperature_top_k_top_p
		temperature:        1.0
		top_k:              5
		top_p:              1.0
		seed:               999
		rng_algo:           .pcg32_v1
		repetition_penalty: 1.0
	}
	mut s_uf := new_sampler(uf_cfg)!
	defer {
		s_uf.destroy()
	}
	mut orng_uf := random.seeded(random.seed_from_u64(uf_cfg.seed), uf_cfg.rng_algo)!
	for _ in 0 .. 16 {
		assert s_uf.sample_next(underflow_logits)! == oracle_sample_quadratic(underflow_logits,
			[]bool{}, false, uf_cfg, mut orng_uf)!
	}

	// Verify independent Sampler.clone() shares PRNG state without aliasing scratch storage.
	mut s_cloned := s_uf.clone()
	defer {
		s_cloned.destroy()
	}
	assert s_cloned.is_valid()
	for _ in 0 .. 8 {
		assert s_uf.sample_next(underflow_logits)! == s_cloned.sample_next(underflow_logits)!
	}

	// Finite logits that overflow z = logit / temperature to +Inf must fail closed with err_nan_or_inf.
	ov_logits := [1e308, 0.0, -1e308]
	defer {
		unsafe { ov_logits.free() }
	}
	ov_cfg := SamplerConfig{
		strategy:           .temperature_top_k
		temperature:        1e-10
		top_k:              2
		top_p:              1.0
		seed:               11
		rng_algo:           .xoshiro256ss_v1
		repetition_penalty: 1.0
	}
	mut s_ov := new_sampler(ov_cfg)!
	defer {
		s_ov.destroy()
	}
	if _ := s_ov.sample_next(ov_logits) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}

	// Scratch growth & shrink across varying vocabulary sizes with 0 leaks under -gc none LSan.
	mut s_reuse := new_sampler(SamplerConfig{
		strategy:           .temperature_top_p
		temperature:        1.0
		top_k:              0
		top_p:              0.9
		seed:               77
		rng_algo:           .xoshiro256ss_v1
		repetition_penalty: 1.0
	})!
	defer {
		s_reuse.destroy()
		s_reuse.destroy()
	}
	reuse_sizes := [32, 2048, 12, 1024]
	defer {
		unsafe { reuse_sizes.free() }
	}
	for sz in reuse_sizes {
		mut lv := []f64{len: sz, cap: sz}
		defer {
			unsafe { lv.free() }
		}
		for i := 0; i < sz; i++ {
			lv[i] = f64(sz - i) * 0.01
		}
		_ = s_reuse.sample_next(lv)!
	}
}

// Musser's median-of-3 killer permutation (even length n) triggers O(n^2) quicksort
// without introselect/introsort depth fallback.
fn make_median3_killer_logits(n int) []f64 {
	half := n / 2
	mut out := []f64{len: n, cap: n}
	for i := 0; i < half; i++ {
		if i % 2 == 0 {
			out[i] = f64(i + 1) * 0.01
		} else {
			out[i] = f64(half + i) * 0.01
		}
		out[half + i] = f64((i + 1) * 2) * 0.01
	}
	return out
}

fn oracle_topk_prefix(logits []f64, allowed []bool, has_mask bool, temp f64, k int) ([]int, []f64) {
	mut allowed_count := 0
	for i := 0; i < logits.len; i++ {
		if !has_mask || allowed[i] {
			allowed_count++
		}
	}
	mut idxs := []int{len: allowed_count, cap: allowed_count}
	mut probs := []f64{len: allowed_count, cap: allowed_count}
	mut pos := 0
	mut max_z := 0.0
	for i := 0; i < logits.len; i++ {
		if has_mask && !allowed[i] {
			continue
		}
		z := logits[i] / temp
		if pos == 0 || z > max_z {
			max_z = z
		}
		idxs[pos] = i
		probs[pos] = z
		pos++
	}
	mut sum_p := 0.0
	for i := 0; i < allowed_count; i++ {
		p := math.exp(probs[i] - max_z)
		probs[i] = p
		sum_p += p
	}
	for i := 0; i < allowed_count; i++ {
		probs[i] /= sum_p
	}
	// Reference insertion sort on (prob desc, id asc).
	for i := 1; i < allowed_count; i++ {
		kp := probs[i]
		ki := idxs[i]
		mut j := i - 1
		for j >= 0 && (probs[j] < kp || (probs[j] == kp && idxs[j] > ki)) {
			probs[j + 1] = probs[j]
			idxs[j + 1] = idxs[j]
			j--
		}
		probs[j + 1] = kp
		idxs[j + 1] = ki
	}
	keep := if k < allowed_count { k } else { allowed_count }
	mut out_i := []int{len: keep, cap: keep}
	mut out_p := []f64{len: keep, cap: keep}
	for i := 0; i < keep; i++ {
		out_i[i] = idxs[i]
		out_p[i] = probs[i]
	}
	unsafe {
		idxs.free()
		probs.free()
	}
	return out_i, out_p
}

fn test_ad27_introselect_differential_oracle_and_adversarial() ! {
	// Exercise exact crossover boundaries: 511 (heap), 512 (introselect), 768, 1024 (merge when == V).
	ks := [511, 512, 513, 768, 1024]
	defer {
		unsafe { ks.free() }
	}
	strategies := [
		SamplingStrategy.temperature_top_k,
		SamplingStrategy.temperature_top_k_top_p,
	]
	defer {
		unsafe { strategies.free() }
	}
	sync_logits := [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
	defer {
		unsafe { sync_logits.free() }
	}

	// Build 6 adversarial distributions at V = 1024.
	v := 1024
	mut dist_names := ['ties', 'all_equal', 'ascending', 'descending', 'underflow_ties',
		'median3_killer']
	defer {
		unsafe { (&array(&dist_names)).free() }
	}
	mut mask := []bool{len: v, cap: v}
	defer {
		unsafe { mask.free() }
	}
	for i := 0; i < v; i++ {
		// Leave ~700 allowed tokens so k = 512 < allowed_count triggers introselect even masked.
		mask[i] = (i % 3) != 1
	}

	mut lcg := u64(0xdeadbeefcafebabe)
	for dist in dist_names {
		mut logits := if dist == 'median3_killer' {
			make_median3_killer_logits(v)
		} else {
			[]f64{len: v, cap: v}
		}
		defer {
			unsafe { logits.free() }
		}
		if dist != 'median3_killer' {
			for i := 0; i < v; i++ {
				lcg = lcg * u64(6364136223846793005) + u64(1442695040888963407)
				match dist {
					'ties' {
						bucket := int((lcg >> 33) % u64(11))
						logits[i] = f64(bucket - 5) * 0.5
					}
					'all_equal' {
						logits[i] = 1.5
					}
					'ascending' {
						logits[i] = f64(i) * 0.01 - 5.0
					}
					'descending' {
						logits[i] = f64(v - i) * 0.01 - 5.0
					}
					'underflow_ties' {
						logits[i] = if i % 256 == 3 {
							0.0
						} else {
							-750.0 - f64(i % 100)
						}
					}
					else {}
				}
			}
		}

		for strat in strategies {
			for tk in ks {
				cfg := SamplerConfig{
					strategy:           strat
					temperature:        0.8
					top_k:              tk
					top_p:              0.92
					seed:               u64(tk * 31 + int(strat) * 7 + dist.len)
					rng_algo:           .xoshiro256ss_v1
					repetition_penalty: 1.0
				}
				mut s := new_sampler(cfg)!
				defer {
					s.destroy()
					s.destroy()
				}
				mut orng := random.seeded(random.seed_from_u64(cfg.seed), cfg.rng_algo)!
				for iter := 0; iter < 3; iter++ {
					got := s.sample_next(logits)!
					exp := oracle_sample_quadratic(logits, []bool{}, false, cfg, mut orng)!
					assert got == exp
					// Bit-exact verification of the full retained top-k prefix across ALL crossover k & strategies.
					if iter == 0 {
						exp_i, exp_p := oracle_topk_prefix(logits, []bool{}, false, cfg.temperature,
							tk)
						sc := unsafe { &SamplerScratch(voidptr(s.scratch_handle)) }
						for idx := 0; idx < exp_i.len; idx++ {
							assert unsafe { sc.buf_idxs[idx] } == exp_i[idx]
							assert math.f64_bits(unsafe { sc.buf_probs[idx] }) == math.f64_bits(exp_p[idx])
						}
						unsafe {
							exp_i.free()
							exp_p.free()
						}
					}
					got_m := s.sample_with_mask(logits, mask)!
					exp_m := oracle_sample_quadratic(logits, mask, true, cfg, mut orng)!
					assert got_m == exp_m
					if iter == 0 {
						exp_mi, exp_mp := oracle_topk_prefix(logits, mask, true, cfg.temperature,
							tk)
						sc := unsafe { &SamplerScratch(voidptr(s.scratch_handle)) }
						for idx := 0; idx < exp_mi.len; idx++ {
							assert unsafe { sc.buf_idxs[idx] } == exp_mi[idx]
							assert math.f64_bits(unsafe { sc.buf_probs[idx] }) == math.f64_bits(exp_mp[idx])
						}
						unsafe {
							exp_mi.free()
							exp_mp.free()
						}
					}
				}
				assert s.sample_next(sync_logits)! == oracle_sample_quadratic(sync_logits,
					[]bool{}, false, cfg, mut orng)!
			}
		}
	}

	// Edge case: allowed_count = 513, top_k = 512 (k = n - 1, tiny insertion-sort range after 1 cut).
	mut edge_logits := []f64{len: 513, cap: 513}
	defer {
		unsafe { edge_logits.free() }
	}
	for i := 0; i < 513; i++ {
		edge_logits[i] = f64((i * 37) % 513) * 0.01
	}
	edge_cfg := SamplerConfig{
		strategy:           .temperature_top_k
		temperature:        1.0
		top_k:              512
		top_p:              1.0
		seed:               4242
		rng_algo:           .pcg32_v1
		repetition_penalty: 1.0
	}
	mut s_edge := new_sampler(edge_cfg)!
	defer {
		s_edge.destroy()
	}
	mut orng_edge := random.seeded(random.seed_from_u64(edge_cfg.seed), edge_cfg.rng_algo)!
	for iter := 0; iter < 8; iter++ {
		assert s_edge.sample_next(edge_logits)! == oracle_sample_quadratic(edge_logits,
			[]bool{}, false, edge_cfg, mut orng_edge)!
		if iter == 0 {
			exp_ei, exp_ep := oracle_topk_prefix(edge_logits, []bool{}, false, edge_cfg.temperature,
				512)
			sc_e := unsafe { &SamplerScratch(voidptr(s_edge.scratch_handle)) }
			for idx := 0; idx < 512; idx++ {
				assert unsafe { sc_e.buf_idxs[idx] } == exp_ei[idx]
				assert math.f64_bits(unsafe { sc_e.buf_probs[idx] }) == math.f64_bits(exp_ep[idx])
			}
			unsafe {
				exp_ei.free()
				exp_ep.free()
			}
		}
	}

	// Both positive (+Inf) and negative (-Inf) scaled-logit overflows fail closed with err_nan_or_inf
	// across all 3 stochastic paths (heap, introselect, merge) without advancing PRNG state.
	mut pos_ov := []f64{len: 600, cap: 600}
	mut neg_ov := []f64{len: 600, cap: 600}
	mut ov_mask := []bool{len: 600, cap: 600}
	defer {
		unsafe {
			pos_ov.free()
			neg_ov.free()
			ov_mask.free()
		}
	}
	for i := 0; i < 600; i++ {
		ov_mask[i] = true
	}
	pos_ov[0] = 1e308
	neg_ov[0] = -1e308
	ov_cfgs := [
		SamplerConfig{
			strategy:           .temperature_top_k
			temperature:        1e-10
			top_k:              64
			top_p:              1.0
			seed:               19
			rng_algo:           .xoshiro256ss_v1
			repetition_penalty: 1.0
		},
		SamplerConfig{
			strategy:           .temperature_top_k
			temperature:        1e-10
			top_k:              512
			top_p:              1.0
			seed:               19
			rng_algo:           .xoshiro256ss_v1
			repetition_penalty: 1.0
		},
		SamplerConfig{
			strategy:           .temperature_top_p
			temperature:        1e-10
			top_k:              0
			top_p:              0.9
			seed:               19
			rng_algo:           .xoshiro256ss_v1
			repetition_penalty: 1.0
		},
	]
	defer {
		unsafe { ov_cfgs.free() }
	}
	for ocfg in ov_cfgs {
		mut s_ov := new_sampler(ocfg)!
		mut s_ref := new_sampler(ocfg)!
		if _ := s_ov.sample_next(pos_ov) {
			assert false
		} else {
			assert errors.code_of(err) == err_nan_or_inf
			errors.destroy_error(err)
		}
		if _ := s_ov.sample_next(neg_ov) {
			assert false
		} else {
			assert errors.code_of(err) == err_nan_or_inf
			errors.destroy_error(err)
		}
		if _ := s_ov.sample_with_mask(neg_ov, ov_mask) {
			assert false
		} else {
			assert errors.code_of(err) == err_nan_or_inf
			errors.destroy_error(err)
		}
		// Verify rejected calls never advanced PRNG state: next valid draw matches fresh s_ref.
		assert s_ov.sample_next(sync_logits)! == s_ref.sample_next(sync_logits)!
		s_ov.destroy()
		s_ref.destroy()
	}
}

fn test_ad27_heapsort_fallback_subrange() ! {
	// Directly verify worst-case heapsort_range_desc fallback on a non-zero subrange [5..69) with ties,
	// AND verify forced depth_limit == 0 fallback inside both introselect_topk and introsort_range_desc.
	mut sc_hs := SamplerScratch{}
	sc_hs.ensure_primary(75)!
	mut ref_idxs := []int{len: 64, cap: 64}
	mut ref_probs := []f64{len: 64, cap: 64}
	mut sent_probs := []f64{len: 75, cap: 75}
	for i := 0; i < 75; i++ {
		p := f64((i * 17) % 7) * 0.1
		sent_probs[i] = p
		unsafe {
			sc_hs.buf_idxs[i] = i
			sc_hs.buf_probs[i] = p
		}
		if i >= 5 && i < 69 {
			ref_idxs[i - 5] = i
			ref_probs[i - 5] = p
		}
	}
	sc_hs.heapsort_range_desc(5, 69)
	for i := 1; i < 64; i++ {
		kp := ref_probs[i]
		ki := ref_idxs[i]
		mut j := i - 1
		for j >= 0 && (ref_probs[j] < kp || (ref_probs[j] == kp && ref_idxs[j] > ki)) {
			ref_probs[j + 1] = ref_probs[j]
			ref_idxs[j + 1] = ref_idxs[j]
			j--
		}
		ref_probs[j + 1] = kp
		ref_idxs[j + 1] = ki
	}
	// Both ID and probability sentinels outside [5..69) must remain bit-exact untouched.
	for i := 0; i < 5; i++ {
		assert unsafe { sc_hs.buf_idxs[i] } == i
		assert math.f64_bits(unsafe { sc_hs.buf_probs[i] }) == math.f64_bits(sent_probs[i])
	}
	for i := 69; i < 75; i++ {
		assert unsafe { sc_hs.buf_idxs[i] } == i
		assert math.f64_bits(unsafe { sc_hs.buf_probs[i] }) == math.f64_bits(sent_probs[i])
	}
	for i := 0; i < 64; i++ {
		assert unsafe { sc_hs.buf_idxs[5 + i] } == ref_idxs[i]
		assert math.f64_bits(unsafe { sc_hs.buf_probs[5 + i] }) == math.f64_bits(ref_probs[i])
	}

	// Exercise depth_limit == 0 fallback inside introselect_topk_with_limit and introsort_range_desc_with_limit.
	for i := 0; i < 64; i++ {
		p := f64(((i + 5) * 17) % 7) * 0.1
		unsafe {
			sc_hs.buf_idxs[i] = i + 5
			sc_hs.buf_probs[i] = p
		}
	}
	sc_hs.introselect_topk_with_limit(64, 30, 0)
	sc_hs.introsort_range_desc_with_limit(0, 30, 0)
	for i := 0; i < 30; i++ {
		assert unsafe { sc_hs.buf_idxs[i] } == ref_idxs[i]
		assert math.f64_bits(unsafe { sc_hs.buf_probs[i] }) == math.f64_bits(ref_probs[i])
	}

	sc_hs.free_buffers()
	unsafe {
		ref_idxs.free()
		ref_probs.free()
		sent_probs.free()
	}
}

struct FailingNextLogitsGen {
mut:
	mode int // 0 = error, 1 = bad count
}

fn failing_next_logits_fn(self voidptr, ctx &bctx.Context, step u32, history []tokenizer.TokenId, mut dst []f64) !int {
	_ = ctx
	_ = step
	_ = history
	_ = dst
	g := unsafe { &FailingNextLogitsGen(self) }
	if g.mode == 0 {
		return errors.new_literal(err_provider_failed, .unavailable, 'injected provider error')
	}
	return 1 // wrong vocab_size (expected 5)
}

fn test_masked_stream_logprob_finite_and_provider_error_releases_budget() ! {
	mut tok_box := []tokenizer.Tokenizer{len: 1, cap: 1}
	tok_box[0] = make_gen_tokenizer()
	tok_ref := unsafe { &tok_box[0] }
	defer {
		tok_box[0].destroy()
		unsafe { tok_box.free() }
	}
	prompt := [tokenizer.TokenId(0)]
	defer {
		unsafe { prompt.free() }
	}
	ctx := bctx.background()

	// 1. Masked sampling with extreme disallowed logit [1e308, -1e308, ...] MUST yield finite logprob
	//    computed over allowed tokens (not -Inf from masked-out tokens).
	r_ext := [1e308, -1e308, -1e308, -1e308, -1e308]
	rows_ext := [r_ext]
	defer {
		unsafe {
			r_ext.free()
			rows_ext.free()
		}
	}
	mut gen_ext_box := []LogitTableGenerator{len: 1, cap: 1}
	gen_ext_box[0] = new_logit_table_generator(rows_ext, 5, 'table-masked-ext')!
	gen_ext_ref := unsafe { &gen_ext_box[0] }
	defer {
		gen_ext_box[0].destroy()
		unsafe { gen_ext_box.free() }
	}
	opts := GenerationOptions{
		max_new_tokens:    4
		max_prompt_tokens: 16
		max_time_ms:       5000
		sampler:           greedy_sampler_cfg()
		stream_buffer_cap: 64
	}
	mut st_mask_box := []TokenStream{len: 1, cap: 1}
	st_mask_box[0] = new_token_stream(prompt, tok_ref, logit_table_generator_ref(gen_ext_ref),
		opts)!
	defer {
		st_mask_box[0].destroy()
		unsafe { st_mask_box.free() }
	}
	mut bud1 := make_gen_budget(4)
	defer {
		bud1.destroy()
	}
	mask := [false, true, false, false, false]
	defer {
		unsafe { mask.free() }
	}
	mut ch, has_more := st_mask_box[0].next_masked(&ctx, mask, mut bud1)!
	defer {
		ch.destroy()
	}
	assert has_more
	assert ch.token_id == tokenizer.TokenId(1)
	assert math.is_finite(ch.logprob)
	assert math.abs(ch.logprob) < 1e-12

	// 2. Provider failure / wrong logit count MUST release the unconsumed budget lease immediately.
	mut bud_shared := make_gen_budget(1)
	defer {
		bud_shared.destroy()
	}
	mut fg := FailingNextLogitsGen{
		mode: 0
	}
	fg_ref := TokenGeneratorRef{
		self:           voidptr(&fg)
		next_logits_fn: failing_next_logits_fn
		vocab_size:     5
		provider_id:    'fail-gen'
	}
	mut st_fail1 := []TokenStream{len: 1, cap: 1}
	st_fail1[0] = new_token_stream(prompt, tok_ref, fg_ref, opts)!
	defer {
		st_fail1[0].destroy()
		unsafe { st_fail1.free() }
	}
	if _, _ := st_fail1[0].next(&ctx, mut bud_shared) {
		assert false
	} else {
		assert errors.code_of(err) == err_provider_failed
		errors.destroy_error(err)
	}
	// Shared budget of 1 must still be available without closing st_fail1.
	mut probe1 := bud_shared.acquire(1)!
	probe1.release()

	fg.mode = 1
	mut st_fail2 := []TokenStream{len: 1, cap: 1}
	st_fail2[0] = new_token_stream(prompt, tok_ref, fg_ref, opts)!
	defer {
		st_fail2[0].destroy()
		unsafe { st_fail2.free() }
	}
	if _, _ := st_fail2[0].next(&ctx, mut bud_shared) {
		assert false
	} else {
		assert errors.code_of(err) == err_provider_failed
		errors.destroy_error(err)
	}
	mut probe2 := bud_shared.acquire(1)!
	probe2.release()

	// 3. Non-emitting normal stops (EOS, stop_token_ids, stop_sequences) MUST also release
	//    their unconsumed budget lease immediately before close/destroy.
	r_eos := [0.0, 0.0, 0.0, 5.0, 0.0] // token 3 ("END")
	rows_eos := [r_eos]
	defer {
		unsafe {
			r_eos.free()
			rows_eos.free()
		}
	}
	mut gen_eos_box := []LogitTableGenerator{len: 1, cap: 1}
	gen_eos_box[0] = new_logit_table_generator(rows_eos, 5, 'table-eos-bud')!
	gen_eos_ref := unsafe { &gen_eos_box[0] }
	defer {
		gen_eos_box[0].destroy()
		unsafe { gen_eos_box.free() }
	}

	// 3a. eos_token
	opts_eos := GenerationOptions{
		max_new_tokens:    4
		max_prompt_tokens: 16
		max_time_ms:       5000
		eos_token_id:      tokenizer.TokenId(3)
		has_eos_token:     true
		sampler:           greedy_sampler_cfg()
		stream_buffer_cap: 64
	}
	mut st_eos_b := []TokenStream{len: 1, cap: 1}
	st_eos_b[0] = new_token_stream(prompt, tok_ref, logit_table_generator_ref(gen_eos_ref),
		opts_eos)!
	defer {
		st_eos_b[0].destroy()
		unsafe { st_eos_b.free() }
	}
	_, more_eos := st_eos_b[0].next(&ctx, mut bud_shared)!
	assert !more_eos && st_eos_b[0].stop_reason() == .eos_token
	mut probe3 := bud_shared.acquire(1)!
	probe3.release()

	// 3b. stop_token_ids
	stop_ids := [tokenizer.TokenId(3)]
	defer {
		unsafe { stop_ids.free() }
	}
	opts_sid := GenerationOptions{
		max_new_tokens:    4
		max_prompt_tokens: 16
		max_time_ms:       5000
		stop_token_ids:    stop_ids
		sampler:           greedy_sampler_cfg()
		stream_buffer_cap: 64
	}
	mut st_sid_b := []TokenStream{len: 1, cap: 1}
	st_sid_b[0] = new_token_stream(prompt, tok_ref, logit_table_generator_ref(gen_eos_ref),
		opts_sid)!
	defer {
		st_sid_b[0].destroy()
		unsafe { st_sid_b.free() }
	}
	_, more_sid := st_sid_b[0].next(&ctx, mut bud_shared)!
	assert !more_sid && st_sid_b[0].stop_reason() == .eos_token
	mut probe4 := bud_shared.acquire(1)!
	probe4.release()

	// 3c. stop_sequences
	stop_seqs := ['END']
	defer {
		unsafe { (&array(&stop_seqs)).free() }
	}
	opts_sseq := GenerationOptions{
		max_new_tokens:    4
		max_prompt_tokens: 16
		max_time_ms:       5000
		stop_sequences:    stop_seqs
		sampler:           greedy_sampler_cfg()
		stream_buffer_cap: 64
	}
	mut st_sseq_b := []TokenStream{len: 1, cap: 1}
	st_sseq_b[0] = new_token_stream(prompt, tok_ref, logit_table_generator_ref(gen_eos_ref),
		opts_sseq)!
	defer {
		st_sseq_b[0].destroy()
		unsafe { st_sseq_b.free() }
	}
	_, more_sseq := st_sseq_b[0].next(&ctx, mut bud_shared)!
	assert !more_sseq && st_sseq_b[0].stop_reason() == .stop_sequence
	mut probe5 := bud_shared.acquire(1)!
	probe5.release()

	// 4. Emitted buffer growth and GenerationOptions.stream_buffer_cap enforce allocation headroom ceiling.
	bad_opts := GenerationOptions{
		...opts
		stream_buffer_cap: max_int
	}
	if _ := bad_opts.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		errors.destroy_error(err)
	}
	near_half := max_emitted_buffer_bytes / 2 + 1
	n_ok, cap_ok := checked_next_emitted_cap(near_half, near_half, 1)!
	assert n_ok == near_half + 1
	assert cap_ok <= max_emitted_buffer_bytes
	if _, _ := checked_next_emitted_cap(max_emitted_buffer_bytes, max_emitted_buffer_bytes, 1) {
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}
}
