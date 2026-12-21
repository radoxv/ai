module eval

import base.context as bctx
import base.errors
import codec.json
import math

fn exact_match_scorer(self voidptr, ctx &bctx.Context, ex Example, output string) !ScoreOutcome {
	_ = self
	_ = ctx
	if output == ex.expected_text {
		return ScoreOutcome{
			outcome:    .pass_zero
			score:      1.0
			token_cost: 10
		}
	}
	return ScoreOutcome{
		outcome:    .fail_one
		score:      0.0
		token_cost: 10
	}
}

fn test_zero_policy_and_boundary_flags() {
	assert !depends_on_plumbline_runtime()
	assert !single_trial_is_statistical_proof()

	if _ := (RegressionPolicy{}).validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}
}

fn test_split_leakage_detected() ! {
	mut train_ex := [
		Example{
			unit_id:       'u1'
			input_text:    'What is 2+2?'
			expected_text: '4'
			split:         .train
		},
	]
	defer {
		unsafe { train_ex.free() }
	}
	mut train_ds := new_dataset('ds-train', 'v1', .train, train_ex)!
	defer {
		train_ds.destroy()
	}
	mut eval_ex := [
		Example{
			unit_id:       'u2'
			input_text:    'What is 2+2?'
			expected_text: '4'
			split:         .test
		},
	]
	defer {
		unsafe { eval_ex.free() }
	}
	mut eval_ds := new_dataset('ds-eval', 'v1', .test, eval_ex)!
	defer {
		eval_ds.destroy()
	}
	if _ := check_no_split_leakage(&train_ds, &eval_ds) {
		assert false
	} else {
		assert errors.code_of(err) == err_data_leakage
		assert errors.category_of(err) == .conflict
		errors.destroy_error(err)
	}
}

fn single_example_split(split DatasetSplit, id string, input string) !Dataset {
	examples := [Example{
		unit_id:       id
		input_text:    input
		expected_text: 'answer'
		split:         split
	}]
	defer {
		unsafe { examples.free() }
	}
	return new_dataset('ds', 'v1', split, examples)
}

fn test_disjoint_splits_supports_validation_and_holdout() ! {
	mut left := single_example_split(.validation, 'u1', 'question')!
	defer {
		left.destroy()
	}
	mut disjoint := single_example_split(.holdout, 'u2', 'distinct')!
	defer {
		disjoint.destroy()
	}
	check_disjoint_splits(&left, &disjoint)!
	check_disjoint_splits(&disjoint, &left)!
	mut same_unit := single_example_split(.holdout, 'u1', 'distinct')!
	defer {
		same_unit.destroy()
	}
	assert_disjoint_split_error(&left, &same_unit, err_data_leakage, .conflict)
	mut same_content := single_example_split(.holdout, 'u2', 'question')!
	defer {
		same_content.destroy()
	}
	assert_disjoint_split_error(&same_content, &left, err_data_leakage, .conflict)
	assert_disjoint_split_error(&left, &left, err_invalid_input, .invalid_input)
	uninitialized := Dataset{}
	assert_disjoint_split_error(&left, &uninitialized, err_uninitialized, .invalid_input)
}

fn assert_disjoint_split_error(left &Dataset, right &Dataset, code int, category errors.Code) {
	if _ := check_disjoint_splits(left, right) {
		assert false
	} else {
		assert errors.code_of(err) == code
		assert errors.category_of(err) == category
		errors.destroy_error(err)
	}
}

fn test_run_suite_pass_and_regressed() ! {
	ctx := bctx.background()
	mut exs := [
		Example{
			unit_id:       'u1'
			input_text:    'q1'
			expected_text: 'a1'
			split:         .test
		},
		Example{
			unit_id:       'u2'
			input_text:    'q2'
			expected_text: 'a2'
			split:         .test
		},
		Example{
			unit_id:       'u3'
			input_text:    'q3'
			expected_text: 'a3'
			split:         .test
		},
		Example{
			unit_id:       'u4'
			input_text:    'q4'
			expected_text: 'a4'
			split:         .test
		},
	]
	defer {
		unsafe { exs.free() }
	}
	mut ds := new_dataset('ds-test', 'v1', .test, exs)!
	defer {
		ds.destroy()
	}
	scorer := ScorerRef{
		score_fn:   exact_match_scorer
		scorer_id:  'exact-v1'
		version:    '1.0.0'
		metric:     .exact_match
		judge_kind: .deterministic_oracle
	}
	policy := RegressionPolicy{
		min_pass_rate:        0.75
		baseline_pass_rate:   0.80
		max_regression_delta: 0.10
		confidence_z:         1.96
		min_samples:          4
		alpha:                0.05
	}
	mut skeys := ['secret'.clone(), 'token'.clone()]
	defer {
		unsafe { skeys.free() }
	}
	redaction := errors.RedactionPolicy{
		sensitive_keys: skeys
		replacement:    '[REDACTED]'
	}

	mut pass_outs := ['a1'.clone(), 'a2'.clone(), 'a3'.clone(), 'a4'.clone()]
	defer {
		unsafe { pass_outs.free() }
	}
	mut pass_rep := run_suite(&ctx, &ds, pass_outs, scorer, policy, redaction)!
	defer {
		pass_rep.destroy()
	}
	assert pass_rep.verdict == .passed
	assert pass_rep.trace_count() == 4
	assert pass_rep.ci_low > 0.0 && pass_rep.ci_high <= 1.0 && pass_rep.ci_low <= pass_rep.ci_high
	tr0 := pass_rep.trace_at(0)!
	assert tr0.secrets_redacted

	mut reg_outs := ['a1'.clone(), 'wrong'.clone(), 'wrong'.clone(), 'wrong'.clone()]
	defer {
		unsafe { reg_outs.free() }
	}
	mut reg_rep := run_suite(&ctx, &ds, reg_outs, scorer, policy, redaction)!
	defer {
		reg_rep.destroy()
	}
	assert reg_rep.verdict == .regressed

	// Invalid RedactionPolicy (empty replacement) must be rejected by run_suite.
	bad_redaction := errors.RedactionPolicy{}
	if _ := run_suite(&ctx, &ds, pass_outs, scorer, policy, bad_redaction) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		errors.destroy_error(err)
	}
}

fn test_riskweir_policy_and_neutral_jsonl_export() ! {
	bad_pol := RiskweirPolicyMeta{
		family_id:      'fam-1'
		rule_id:        'bernoulli_lr_v1'
		alpha:          0.05
		null_threshold: 0.10
		alternative_q:  0.10
	}
	if _ := bad_pol.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		errors.destroy_error(err)
	}

	limits := json.JsonLimits{
		max_bytes:        8192
		max_depth:        16
		max_tokens:       1024
		max_string_bytes: 2048
		max_members:      128
	}
	gen_cfg := build_generation_config_json(.bf16, 0.0, 256, limits)!
	defer {
		unsafe {
			if gen_cfg.cap > 0 {
				gen_cfg.free()
			}
		}
	}
	sha_hex := 'sha256:' + 'a'.repeat(64)
	git_hex := 'git:' + 'b'.repeat(40)
	defer {
		unsafe {
			sha_hex.free()
			git_hex.free()
		}
	}
	lineage := RiskweirLineage{
		model_id:               'm1'
		model_digest:           sha_hex
		prompt_id:              'p1'
		prompt_digest:          sha_hex
		dataset_id:             'd1'
		dataset_digest:         sha_hex
		split:                  'test'
		runner_id:              'r1'
		runner_version:         '0.1.0'
		scorer_id:              's1'
		scorer_digest:          git_hex
		generation_config_json: gen_cfg
	}
	attest := RiskweirAttestation{
		status:           .attested_iid
		attested_by:      'auditor-1'
		sampling_plan_id: 'plan-1'
	}
	mut trials := [
		RiskweirTrial{
			attempt_id:      'att-1'
			unit_id:         'u-1'
			seed:            int_seed(0)
			outcome:         .pass_zero
			recorded_at_utc: '2026-12-12T20:00:00Z'
		},
		RiskweirTrial{
			attempt_id:      'att-2'
			unit_id:         'u-2'
			seed:            str_seed('seed-abc')
			cluster_id:      'cl-1'
			outcome:         .fail_one
			recorded_at_utc: '2026-12-12T20:00:01.123Z'
		},
		RiskweirTrial{
			attempt_id:          'att-3'
			unit_id:             'u-3'
			seed:                int_seed(42)
			outcome:             .unobservable
			unobservable_reason: 'timeout'
			recorded_at_utc:     '2026-12-12T20:00:02Z'
		},
	]
	defer {
		unsafe { trials.free() }
	}

	raw := export_riskweir_neutral_jsonl(trials, lineage, attest, limits)!
	defer {
		unsafe {
			if raw.cap > 0 {
				raw.free()
			}
		}
	}
	// Parse each line with codec.json.parse and verify all required fields.
	mut line_start := 0
	mut row_count := 0
	for i in 0 .. raw.len {
		if raw[i] == `\n` {
			line := raw[line_start..i]
			line_start = i + 1
			row_count++
			mut doc := json.parse(line, limits, .reject)!
			root := doc.root()!
			assert root.kind() == .object_val
			sa := (root.get('source_adapter') or {
				assert false
				return
			}).as_string()!
			assert sa == 'neutral'
			unsafe { sa.free() }
			lin := root.get('lineage') or {
				assert false
				return
			}
			assert lin.len() == 12
			gcfg := lin.get('generation_config') or {
				assert false
				return
			}
			assert gcfg.kind() == .object_val
			qstr := (gcfg.get('quantization') or {
				assert false
				return
			}).as_string()!
			assert qstr == 'bf16'
			unsafe { qstr.free() }
			doc.destroy()
		}
	}
	assert row_count == 3

	// Short buffer atomic rejection.
	mut short_dst := [u8(0x7a), 0x7b, 0x7c]
	defer {
		unsafe { short_dst.free() }
	}
	if _ := export_riskweir_neutral_jsonl_into(trials, lineage, attest, mut short_dst, limits) {
		assert false
	} else {
		assert errors.code_of(err) == err_buffer_too_small
		errors.destroy_error(err)
	}
	assert short_dst[0] == 0x7a && short_dst[1] == 0x7b && short_dst[2] == 0x7c
}

struct CostSeqState {
	costs []u64
mut:
	idx int
}

fn cost_seq_scorer(self voidptr, ctx &bctx.Context, ex Example, output string) !ScoreOutcome {
	_ = ctx
	_ = ex
	_ = output
	mut st := unsafe { &CostSeqState(self) }
	c := st.costs[st.idx]
	st.idx++
	return ScoreOutcome{
		outcome:    .pass_zero
		score:      1.0
		token_cost: c
	}
}

fn mid_fail_nan_scorer(self voidptr, ctx &bctx.Context, ex Example, output string) !ScoreOutcome {
	_ = self
	_ = ctx
	_ = output
	if ex.unit_id == 'u2' {
		return ScoreOutcome{
			outcome:    .pass_zero
			score:      math.nan()
			token_cost: 1
		}
	}
	return ScoreOutcome{
		outcome:    .pass_zero
		score:      1.0
		token_cost: max_u64
	}
}

fn mid_fail_unset_scorer(self voidptr, ctx &bctx.Context, ex Example, output string) !ScoreOutcome {
	_ = self
	_ = ctx
	_ = output
	if ex.unit_id == 'u2' {
		return ScoreOutcome{
			outcome:    .unset
			score:      1.0
			token_cost: 1
		}
	}
	return ScoreOutcome{
		outcome:    .pass_zero
		score:      1.0
		token_cost: 5
	}
}

fn test_run_suite_mean_cost_no_u64_wrap_and_wilson_extreme_z() ! {
	ctx := bctx.background()
	mut exs2 := [
		Example{
			unit_id:       'u1'
			input_text:    'q1'
			expected_text: 'a1'
			split:         .test
		},
		Example{
			unit_id:       'u2'
			input_text:    'q2'
			expected_text: 'a2'
			split:         .test
		},
	]
	defer {
		unsafe { exs2.free() }
	}
	mut ds2 := new_dataset('ds-cost', 'v1', .test, exs2)!
	defer {
		ds2.destroy()
	}
	mut skeys := ['secret'.clone()]
	defer {
		unsafe { skeys.free() }
	}
	redaction := errors.RedactionPolicy{
		sensitive_keys: skeys
		replacement:    '[REDACTED]'
	}
	mut outs2 := ['a1'.clone(), 'a2'.clone()]
	defer {
		unsafe { outs2.free() }
	}
	base_policy := RegressionPolicy{
		min_pass_rate:        0.5
		baseline_pass_rate:   0.5
		max_regression_delta: 0.2
		confidence_z:         1.96
		min_samples:          2
		alpha:                0.05
	}

	// [max_u64, 1]: exact mean is 2^63, must not wrap total_cost to 0.0.
	mut costs_wrap := [max_u64, u64(1)]
	defer {
		unsafe { costs_wrap.free() }
	}
	mut st1 := CostSeqState{
		costs: costs_wrap
	}
	scorer1 := ScorerRef{
		self:       voidptr(&st1)
		score_fn:   cost_seq_scorer
		scorer_id:  'cost-seq-v1'
		version:    '1.0.0'
		metric:     .exact_match
		judge_kind: .deterministic_oracle
	}
	mut rep1 := run_suite(&ctx, &ds2, outs2, scorer1, base_policy, redaction)!
	defer {
		rep1.destroy()
	}
	assert rep1.mean_cost == f64(u64(1) << 63)
	assert rep1.mean_cost != 0.0

	// [max_u64, max_u64]: exact mean is f64(max_u64) without wrap.
	mut costs_max := [max_u64, max_u64]
	defer {
		unsafe { costs_max.free() }
	}
	mut st2 := CostSeqState{
		costs: costs_max
	}
	scorer2 := ScorerRef{
		self:       voidptr(&st2)
		score_fn:   cost_seq_scorer
		scorer_id:  'cost-seq-v1'
		version:    '1.0.0'
		metric:     .exact_match
		judge_kind: .deterministic_oracle
	}
	mut rep2 := run_suite(&ctx, &ds2, outs2, scorer2, base_policy, redaction)!
	defer {
		rep2.destroy()
	}
	assert rep2.mean_cost == f64(max_u64)

	// Remainder preservation ([1, 2] -> 1.5) and exact single-rounded IEEE-754 tie breaking
	// ([2^53+1, 2^53+2] -> exact mean 9007199254740993.5 rounds to 9007199254740994.0, not ...992.0).
	mut costs_small := [u64(1), u64(2)]
	defer {
		unsafe { costs_small.free() }
	}
	mut st_small := CostSeqState{
		costs: costs_small
	}
	scorer_small := ScorerRef{
		self:       voidptr(&st_small)
		score_fn:   cost_seq_scorer
		scorer_id:  'cost-seq-v1'
		version:    '1.0.0'
		metric:     .exact_match
		judge_kind: .deterministic_oracle
	}
	mut rep_small := run_suite(&ctx, &ds2, outs2, scorer_small, base_policy, redaction)!
	defer {
		rep_small.destroy()
	}
	assert rep_small.mean_cost == 1.5

	mut costs_tie := [u64(9007199254740993), u64(9007199254740994)]
	defer {
		unsafe { costs_tie.free() }
	}
	mut st_tie := CostSeqState{
		costs: costs_tie
	}
	scorer_tie := ScorerRef{
		self:       voidptr(&st_tie)
		score_fn:   cost_seq_scorer
		scorer_id:  'cost-seq-v1'
		version:    '1.0.0'
		metric:     .exact_match
		judge_kind: .deterministic_oracle
	}
	mut rep_tie := run_suite(&ctx, &ds2, outs2, scorer_tie, base_policy, redaction)!
	defer {
		rep_tie.destroy()
	}
	assert rep_tie.mean_cost == 9007199254740994.0

	// Small fractional single-rounded mean: [1, 2, 2] -> exact 5/3 (0x3ffaaaaaaaaaaaab, not ...aa)
	assert math.f64_bits(mean_from_quot_rem(1, 2, 3)) == math.f64_bits(5.0 / 3.0)
	assert math.f64_bits(mean_from_quot_rem(1, 2, 3)) == u64(0x3ffaaaaaaaaaaaab)

	// Extreme confidence_z values (1e200, max_f64, 1e155, 1e-200) must never produce NaN/Inf,
	// and representable subnormal endpoints (1e155, n=2, p=0.5 -> ci_low ~ 5e-311) must be preserved.
	max_f := math.f64_from_bits(u64(0x7fefffffffffffff))
	z_values := [1e200, max_f, 1e155, 1e-200]
	defer {
		unsafe { z_values.free() }
	}
	scorer_exact := ScorerRef{
		score_fn:   exact_match_scorer
		scorer_id:  'exact-v1'
		version:    '1.0.0'
		metric:     .exact_match
		judge_kind: .deterministic_oracle
	}
	mut mixed_outs := ['a1'.clone(), 'wrong'.clone()]
	defer {
		unsafe { mixed_outs.free() }
	}
	for zv in z_values {
		z_pol := RegressionPolicy{
			min_pass_rate:        0.25
			baseline_pass_rate:   0.5
			max_regression_delta: 0.5
			confidence_z:         zv
			min_samples:          2
			alpha:                0.05
		}
		mut z_rep := run_suite(&ctx, &ds2, mixed_outs, scorer_exact, z_pol, redaction)!
		assert math.is_finite(z_rep.ci_low) && math.is_finite(z_rep.ci_high)
		assert !math.is_nan(z_rep.ci_low) && !math.is_nan(z_rep.ci_high)
		assert z_rep.ci_low >= 0.0 && z_rep.ci_high <= 1.0 && z_rep.ci_low <= z_rep.ci_high
		assert z_rep.ci_low <= z_rep.pass_rate && z_rep.pass_rate <= z_rep.ci_high
		if zv >= 1e200 {
			assert z_rep.ci_low == 0.0 && z_rep.ci_high == 1.0
		} else if zv == 1e155 {
			assert z_rep.ci_low > 4e-311 && z_rep.ci_low < 6e-311
		}
		z_rep.destroy()
	}

	// Independent numeric Wilson oracles covering both branches (z < sqrt(n) and z >= sqrt(n)),
	// continuity at z == sqrt(n), boundary p=1 (n=20, z=1.96 -> ci_high == 1.0; n=1, z=1e9 -> ci_low ~ 1e-18),
	// and boundary p=0 (n=1, z=2^-537 -> ci_high == 2^-1074).
	lo_b1, hi_b1 := wilson_ci(15, 5, 1.96)
	assert math.abs(lo_b1 - 0.531294990042) < 1e-11 && math.abs(hi_b1 - 0.888139947211) < 1e-11
	lo_b2, hi_b2 := wilson_ci(1, 1, 1.96)
	assert math.abs(lo_b2 - 0.094528654801) < 1e-11 && math.abs(hi_b2 - 0.905471345199) < 1e-11
	// Continuity at switchover z == sqrt(4) == 2.0
	lo_eq, hi_eq := wilson_ci(3, 1, 2.0)
	lo_lt, hi_lt := wilson_ci(3, 1, math.f64_from_bits(math.f64_bits(2.0) - 1))
	assert math.abs(lo_eq - lo_lt) < 1e-14 && math.abs(hi_eq - hi_lt) < 1e-14
	// Boundary p=1 and p=0 without cancellation
	lo_all20, hi_all20 := wilson_ci(20, 0, 1.96)
	assert hi_all20 == 1.0 && math.abs(lo_all20 - 0.838869874505) < 1e-11
	lo_1e9, hi_1e9 := wilson_ci(1, 0, 1e9)
	assert hi_1e9 == 1.0 && lo_1e9 > 9e-19 && lo_1e9 < 1.1e-18
	lo_sub, hi_sub := wilson_ci(0, 1, math.ldexp(1.0, -537))
	assert lo_sub == 0.0 && hi_sub == math.f64_from_bits(u64(1))

	// Error-path LSan check: mid-suite scorer failure after traces[0] allocated strings.
	nan_scorer := ScorerRef{
		score_fn:   mid_fail_nan_scorer
		scorer_id:  'nan-v1'
		version:    '1.0.0'
		metric:     .exact_match
		judge_kind: .deterministic_oracle
	}
	if _ := run_suite(&ctx, &ds2, outs2, nan_scorer, base_policy, redaction) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}

	unset_scorer := ScorerRef{
		score_fn:   mid_fail_unset_scorer
		scorer_id:  'unset-v1'
		version:    '1.0.0'
		metric:     .exact_match
		judge_kind: .deterministic_oracle
	}
	if _ := run_suite(&ctx, &ds2, outs2, unset_scorer, base_policy, redaction) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_input
		errors.destroy_error(err)
	}
}

fn make_indexed_id(prefix string, idx int) string {
	mut digits := [20]u8{}
	mut dlen := 0
	mut v := idx
	if v == 0 {
		digits[0] = `0`
		dlen = 1
	} else {
		for v > 0 {
			digits[dlen] = u8(`0` + (v % 10))
			v /= 10
			dlen++
		}
	}
	total := prefix.len + dlen
	mut raw := unsafe { malloc_noscan(total + 1) }
	for i := 0; i < prefix.len; i++ {
		unsafe {
			raw[i] = prefix[i]
		}
	}
	for i := 0; i < dlen; i++ {
		unsafe {
			raw[prefix.len + i] = digits[dlen - 1 - i]
		}
	}
	unsafe {
		raw[total] = 0
		return raw.vstring_with_len(total)
	}
}

fn test_linear_indexing_large_batch_dedup_and_leakage() ! {
	n := 2048
	mut train_ex := []Example{cap: n}
	mut eval_ex := []Example{cap: n}
	mut trials := []RiskweirTrial{cap: n}
	unsafe {
		train_ex.flags.set(.noslices)
		eval_ex.flags.set(.noslices)
		trials.flags.set(.noslices)
	}
	defer {
		for ex in train_ex {
			unsafe {
				ex.unit_id.free()
				ex.input_text.free()
			}
		}
		for ex in eval_ex {
			unsafe {
				ex.unit_id.free()
				ex.input_text.free()
			}
		}
		for tr in trials {
			unsafe {
				tr.unit_id.free()
				tr.attempt_id.free()
			}
		}
		unsafe {
			train_ex.free()
			eval_ex.free()
			trials.free()
		}
	}
	for i in 0 .. n {
		// Repeat a content string inside train_ex (i==1 shares i==0 input_text) to verify
		// duplicate train content hashes never break open-addressing insertion or lookup.
		tr_text := if i == 1 {
			'train-input-0'.clone()
		} else {
			make_indexed_id('train-input-', i)
		}
		train_ex << Example{
			unit_id:       make_indexed_id('tr-', i)
			input_text:    tr_text
			expected_text: 'ok'
			split:         .train
		}
		eval_ex << Example{
			unit_id:       make_indexed_id('ev-', i)
			input_text:    make_indexed_id('eval-input-', i)
			expected_text: 'ok'
			split:         .test
		}
		trials << RiskweirTrial{
			attempt_id:      make_indexed_id('att-', i)
			unit_id:         make_indexed_id('u-', i)
			seed:            RiskweirSeed{
				kind:    .int_seed
				int_val: i64(i)
			}
			outcome:         .pass_zero
			recorded_at_utc: '2026-12-13T12:00:00Z'
		}
	}

	mut ds_train := new_dataset('ds-train-large', 'v1', .train, train_ex)!
	defer {
		ds_train.destroy()
	}
	mut ds_eval := new_dataset('ds-eval-large', 'v1', .test, eval_ex)!
	defer {
		ds_eval.destroy()
	}
	check_no_split_leakage(&ds_train, &ds_eval)!

	// Duplicate unit_id at tail of new_dataset fails with err_duplicate_id.
	orig_last_uid := train_ex[n - 1].unit_id
	train_ex[n - 1] = Example{
		...train_ex[n - 1]
		unit_id: train_ex[0].unit_id
	}
	if mut bad_ds := new_dataset('ds-dup', 'v1', .train, train_ex) {
		bad_ds.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_duplicate_id
		assert errors.category_of(err) == .conflict
		errors.destroy_error(err)
	}
	train_ex[n - 1] = Example{
		...train_ex[n - 1]
		unit_id: orig_last_uid
	}

	// Late-index unit_id leakage detected (clone replacement to keep eval_ex uniquely owned).
	orig_eval_uid := eval_ex[n - 1].unit_id
	eval_ex[n - 1] = Example{
		...eval_ex[n - 1]
		unit_id: train_ex[n / 2].unit_id.clone()
	}
	unsafe { orig_eval_uid.free() }
	mut ds_uid_leak := new_dataset('ds-uid-leak', 'v1', .test, eval_ex)!
	if _ := check_no_split_leakage(&ds_train, &ds_uid_leak) {
		ds_uid_leak.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_data_leakage
		assert errors.category_of(err) == .conflict
		errors.destroy_error(err)
	}
	ds_uid_leak.destroy()
	prev_uid := eval_ex[n - 1].unit_id
	eval_ex[n - 1] = Example{
		...eval_ex[n - 1]
		unit_id: 'ev-${n - 1}'
	}
	unsafe { prev_uid.free() }

	// Late-index content leakage detected.
	orig_eval_text := eval_ex[n - 1].input_text
	eval_ex[n - 1] = Example{
		...eval_ex[n - 1]
		input_text: train_ex[n - 2].input_text.clone()
	}
	unsafe { orig_eval_text.free() }
	mut ds_txt_leak := new_dataset('ds-txt-leak', 'v1', .test, eval_ex)!
	if _ := check_no_split_leakage(&ds_train, &ds_txt_leak) {
		ds_txt_leak.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_data_leakage
		assert errors.category_of(err) == .conflict
		errors.destroy_error(err)
	}
	ds_txt_leak.destroy()
	prev_txt := eval_ex[n - 1].input_text
	eval_ex[n - 1] = Example{
		...eval_ex[n - 1]
		input_text: 'eval-input-${n - 1}'
	}
	unsafe { prev_txt.free() }

	// Mixed duplicate + invalid item error-precedence preservation in new_dataset:
	// [A, B{same unit_id, empty input_text}] and [A, X{wrong split}, A] must return err_duplicate_id.
	mut mix1 := [
		Example{
			unit_id:       'u-a'
			input_text:    'q-a'
			expected_text: 'ok'
			split:         .train
		},
		Example{
			unit_id:       'u-a'
			input_text:    ''
			expected_text: 'ok'
			split:         .train
		},
	]
	defer {
		unsafe { mix1.free() }
	}
	if mut mds1 := new_dataset('ds-mix1', 'v1', .train, mix1) {
		mds1.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_duplicate_id
		assert errors.category_of(err) == .conflict
		errors.destroy_error(err)
	}
	mut mix2 := [
		Example{
			unit_id:       'u-a'
			input_text:    'q-a'
			expected_text: 'ok'
			split:         .train
		},
		Example{
			unit_id:       'u-x'
			input_text:    'q-x'
			expected_text: 'ok'
			split:         .test
		},
		Example{
			unit_id:       'u-a'
			input_text:    'q-a2'
			expected_text: 'ok'
			split:         .train
		},
	]
	defer {
		unsafe { mix2.free() }
	}
	if mut mds2 := new_dataset('ds-mix2', 'v1', .train, mix2) {
		mds2.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_duplicate_id
		assert errors.category_of(err) == .conflict
		errors.destroy_error(err)
	}
	mut mix3 := [
		Example{
			unit_id:       'u-a'
			input_text:    'q-a'
			expected_text: 'ok'
			split:         .train
		},
		Example{
			unit_id:       'u-b'
			input_text:    'q-b'
			expected_text: 'ok'
			split:         .train
		},
		Example{
			unit_id:       'u-c'
			input_text:    ''
			expected_text: 'ok'
			split:         .train
		},
		Example{
			unit_id:       'u-b'
			input_text:    'q-b2'
			expected_text: 'ok'
			split:         .train
		},
	]
	defer {
		unsafe { mix3.free() }
	}
	if mut mds3 := new_dataset('ds-mix3', 'v1', .train, mix3) {
		mds3.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_duplicate_id
		assert errors.category_of(err) == .conflict
		errors.destroy_error(err)
	}

	// Riskweir JSONL export succeeds on 2048 trials and catches late duplicate unit_id / attempt_id.
	gen_cfg := '{"temperature":0}'.bytes()
	defer {
		unsafe { gen_cfg.free() }
	}
	d64 := 'sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef'
	lin := RiskweirLineage{
		model_id:               'm1'
		model_digest:           d64
		prompt_id:              'p1'
		prompt_digest:          d64
		dataset_id:             'ds'
		dataset_digest:         d64
		split:                  'test'
		runner_id:              'r1'
		runner_version:         '1.0'
		scorer_id:              's1'
		scorer_digest:          d64
		generation_config_json: gen_cfg
	}
	att := RiskweirAttestation{
		status:           .attested_iid
		attested_by:      'ci'
		sampling_plan_id: 'plan-1'
	}
	lim := json.JsonLimits{
		max_bytes:        4096
		max_depth:        8
		max_members:      32
		max_string_bytes: 1024
		max_tokens:       256
	}
	mut raw := export_riskweir_neutral_jsonl(trials, lin, att, lim)!
	assert raw.len > 0
	unsafe { raw.free() }

	orig_tr_uid := trials[n - 1].unit_id
	trials[n - 1] = RiskweirTrial{
		...trials[n - 1]
		unit_id: trials[0].unit_id.clone()
	}
	unsafe { orig_tr_uid.free() }
	if mut bad_rw := export_riskweir_neutral_jsonl(trials, lin, att, lim) {
		unsafe { bad_rw.free() }
		assert false
	} else {
		assert errors.code_of(err) == err_duplicate_id
		assert errors.category_of(err) == .conflict
		errors.destroy_error(err)
	}
	prev_tr_uid := trials[n - 1].unit_id
	trials[n - 1] = RiskweirTrial{
		...trials[n - 1]
		unit_id: 'u-${n - 1}'
	}
	unsafe { prev_tr_uid.free() }

	orig_tr_att := trials[n - 1].attempt_id
	trials[n - 1] = RiskweirTrial{
		...trials[n - 1]
		attempt_id: trials[n / 2].attempt_id.clone()
	}
	unsafe { orig_tr_att.free() }
	if mut bad_rw2 := export_riskweir_neutral_jsonl(trials, lin, att, lim) {
		unsafe { bad_rw2.free() }
		assert false
	} else {
		assert errors.code_of(err) == err_duplicate_id
		assert errors.category_of(err) == .conflict
		errors.destroy_error(err)
	}
	prev_tr_att := trials[n - 1].attempt_id
	trials[n - 1] = RiskweirTrial{
		...trials[n - 1]
		attempt_id: 'att-${n - 1}'
	}
	unsafe { prev_tr_att.free() }

	// Mixed duplicate + invalid timestamp in Riskweir export preserves err_duplicate_id.
	mut mix_rw := [
		RiskweirTrial{
			attempt_id:      'att-m0'
			unit_id:         'u-m0'
			seed:            RiskweirSeed{
				kind:    .int_seed
				int_val: 1
			}
			outcome:         .pass_zero
			recorded_at_utc: '2026-12-13T12:00:00Z'
		},
		RiskweirTrial{
			attempt_id:      'att-m0'
			unit_id:         'u-m1'
			seed:            RiskweirSeed{
				kind:    .int_seed
				int_val: 2
			}
			outcome:         .pass_zero
			recorded_at_utc: 'not-a-timestamp'
		},
	]
	defer {
		unsafe { mix_rw.free() }
	}
	if mut bad_mix_rw := export_riskweir_neutral_jsonl(mix_rw, lin, att, lim) {
		unsafe { bad_mix_rw.free() }
		assert false
	} else {
		assert errors.code_of(err) == err_duplicate_id
		assert errors.category_of(err) == .conflict
		errors.destroy_error(err)
	}
}

// Independent full O(m*n) untrimmed Wagner-Fischer matrix oracle (no prefix/suffix trimming,
// no axis swapping) using the identical (cost, del, ins, sub) total order.
fn oracle_wf_full_matrix(ref_toks []string, hyp_toks []string) EditCounts {
	m := ref_toks.len
	n := hyp_toks.len
	cols := n + 1
	mut dp := []DpCell{len: (m + 1) * cols, cap: (m + 1) * cols}
	unsafe { dp.flags.set(.noslices) }
	defer {
		unsafe { dp.free() }
	}
	for i := 0; i <= m; i++ {
		dp[i * cols] = DpCell{
			cost: i
			del:  i
		}
	}
	for j := 0; j <= n; j++ {
		dp[j] = DpCell{
			cost: j
			ins:  j
		}
	}
	for i := 1; i <= m; i++ {
		for j := 1; j <= n; j++ {
			d := dp[(i - 1) * cols + (j - 1)]
			diag_c := if ref_toks[i - 1] == hyp_toks[j - 1] {
				d
			} else {
				DpCell{
					cost: d.cost + 1
					sub:  d.sub + 1
					del:  d.del
					ins:  d.ins
				}
			}
			u := dp[(i - 1) * cols + j]
			del_c := DpCell{
				cost: u.cost + 1
				sub:  u.sub
				del:  u.del + 1
				ins:  u.ins
			}
			l := dp[i * cols + (j - 1)]
			ins_c := DpCell{
				cost: l.cost + 1
				sub:  l.sub
				del:  l.del
				ins:  l.ins + 1
			}
			dp[i * cols + j] = best_of_three(diag_c, del_c, ins_c)
		}
	}
	fin := dp[m * cols + n]
	return EditCounts{
		substitutions: fin.sub
		deletions:     fin.del
		insertions:    fin.ins
		edits:         fin.cost
		ref_len:       m
		hyp_len:       n
	}
}

fn test_ad29_wer_cer_wagner_fischer_oracle_empty_ref_graphemes_and_corpus() ! {
	// 1. Fail-closed zero configs.
	if _ := (WerConfig{}).validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		errors.destroy_error(err)
	}
	if _ := (CerConfig{}).validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		errors.destroy_error(err)
	}

	// 2. Randomized differential oracle vs untrimmed O(mn) Wagner-Fischer matrix covering
	//    m > n, m < n, m == n, common prefixes/suffixes, transpositions, and repeated symbols.
	alphabet := ['a', 'b', 'c', 'd']
	defer {
		unsafe { (&array(&alphabet)).free() }
	}
	mut rng := u64(0x9e3779b97f4a7c15)
	for trial := 0; trial < 200; trial++ {
		rng = rng * u64(6364136223846793005) + u64(1442695040888963407)
		m := int((rng >> 33) % u64(14))
		rng = rng * u64(6364136223846793005) + u64(1442695040888963407)
		n := int((rng >> 33) % u64(14))
		mut r_toks := []string{len: m, cap: m}
		defer {
			unsafe { (&array(&r_toks)).free() }
		}
		mut h_toks := []string{len: n, cap: n}
		defer {
			unsafe { (&array(&h_toks)).free() }
		}
		for i := 0; i < m; i++ {
			rng = rng * u64(6364136223846793005) + u64(1442695040888963407)
			r_toks[i] = alphabet[int((rng >> 40) % u64(4))]
		}
		for j := 0; j < n; j++ {
			rng = rng * u64(6364136223846793005) + u64(1442695040888963407)
			h_toks[j] = alphabet[int((rng >> 40) % u64(4))]
		}
		got := sequence_edit_counts(r_toks, h_toks, 64)!
		exp := oracle_wf_full_matrix(r_toks, h_toks)
		assert got == exp
		assert got.edits == got.substitutions + got.deletions + got.insertions
		assert got.ref_len - got.deletions + got.insertions == got.hyp_len
	}

	// Explicit transposition tie-break & asymmetric direction (ref->hyp: deletion vs insertion).
	ab_ref := ['a', 'b']
	ba_hyp := ['b', 'a']
	defer {
		unsafe {
			(&array(&ab_ref)).free()
			(&array(&ba_hyp)).free()
		}
	}
	ab_got := sequence_edit_counts(ab_ref, ba_hyp, 16)!
	assert ab_got == oracle_wf_full_matrix(ab_ref, ba_hyp)
	assert ab_got.edits == 2 && ab_got.substitutions == 2 && ab_got.deletions == 0
		&& ab_got.insertions == 0

	short_ref := ['x']
	long_hyp := ['x', 'y', 'z']
	defer {
		unsafe {
			(&array(&short_ref)).free()
			(&array(&long_hyp)).free()
		}
	}
	ins_got := sequence_edit_counts(short_ref, long_hyp, 16)!
	assert ins_got.insertions == 2 && ins_got.deletions == 0 && ins_got.edits == 2
	del_got := sequence_edit_counts(long_hyp, short_ref, 16)!
	assert del_got.deletions == 2 && del_got.insertions == 0 && del_got.edits == 2

	// 3. Empty reference policies (strictly finite, never +Inf or NaN).
	wer_reject := WerConfig{
		norm_mode:        .none
		word_split:       .ascii_whitespace
		unicode_profile:  .u16_0
		empty_ref_policy: .reject
		max_input_bytes:  4096
		max_tokens:       256
	}
	if _ := compute_wer('', '', wer_reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_input
		errors.destroy_error(err)
	}
	wer_z_rej := WerConfig{
		...wer_reject
		empty_ref_policy: .zero_if_both_empty_else_reject
	}
	r_both_empty := compute_wer('   ', '\t\n', wer_z_rej)!
	assert r_both_empty.rate == 0.0 && !r_both_empty.empty_ref_mismatch
	if _ := compute_wer('', 'spurious', wer_z_rej) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_input
		errors.destroy_error(err)
	}
	wer_z_one := WerConfig{
		...wer_reject
		empty_ref_policy: .zero_if_both_empty_else_one
	}
	r_empty_mis := compute_wer('', 'two words', wer_z_one)!
	assert math.is_finite(r_empty_mis.rate) && r_empty_mis.rate == 1.0
	assert r_empty_mis.empty_ref_mismatch
	assert r_empty_mis.counts.insertions == 2 && r_empty_mis.counts.ref_len == 0

	// 4. Normalization (NFD -> ASCII lower -> NFC canonical equivalence) & Unicode whitespace splitting.
	wer_nfc := WerConfig{
		norm_mode:        .nfc_ascii_lower
		word_split:       .unicode_whitespace
		unicode_profile:  .u18_0
		empty_ref_policy: .zero_if_both_empty_else_one
		max_input_bytes:  4096
		max_tokens:       256
	}
	// 'CAFE\u0301' (decomposed uppercase), 'CAF\u00c9' (precomposed uppercase) and 'caf\u00e9'
	// must all normalize identically, and U+212A (KELVIN SIGN) must match 'k' and 'K'.
	res_nfc := compute_wer('CAFE\u0301\u00a0World', 'caf\u00e9 world', wer_nfc)!
	assert res_nfc.rate == 0.0 && res_nfc.counts.edits == 0 && res_nfc.counts.ref_len == 2
	res_precomp := compute_wer('CAF\u00c9\u00a0\u212a', 'caf\u00e9 k', wer_nfc)!
	assert res_precomp.rate == 0.0 && res_precomp.counts.edits == 0 && res_precomp.counts.ref_len == 2
	// Huge max_input_bytes (near max_int) must never wrap the NFC expansion limit.
	huge_nfc_cfg := WerConfig{
		...wer_nfc
		max_input_bytes: max_int
	}
	res_huge := compute_wer('CAFE\u0301', 'caf\u00e9', huge_nfc_cfg)!
	assert res_huge.rate == 0.0 && res_huge.counts.edits == 0

	// 5. CER: UAX #29 extended grapheme clusters vs codepoints (ZWJ emoji + combining mark).
	cer_graph := CerConfig{
		norm_mode:        .none
		char_unit:        .graphemes
		unicode_profile:  .u16_0
		empty_ref_policy: .zero_if_both_empty_else_one
		max_input_bytes:  4096
		max_units:        512
	}
	cer_cp := CerConfig{
		...cer_graph
		char_unit: .codepoints
	}
	// Family emoji '👨‍👩‍👧‍👦' is 1 grapheme cluster (7 codepoints); replacing it with '😀' is 1 sub in graphemes.
	fam_g := compute_cer('👨‍👩‍👧‍👦!', '😀!', cer_graph)!
	assert fam_g.counts.ref_len == 2 && fam_g.counts.hyp_len == 2 && fam_g.counts.substitutions == 1
	assert math.abs(fam_g.rate - 0.5) < 1e-12
	fam_c := compute_cer('👨‍👩‍👧‍👦!', '😀!', cer_cp)!
	assert fam_c.counts.ref_len == 8 && fam_c.counts.hyp_len == 2 && fam_c.counts.edits == 7
	// Combining mark 'e\u0301' is 1 grapheme cluster under u18_0 as well.
	cer_u18 := CerConfig{
		...cer_graph
		unicode_profile: .u18_0
	}
	comb_g := compute_cer('e\u0301a', 'e\u0301b', cer_u18)!
	assert comb_g.counts.ref_len == 2 && comb_g.counts.substitutions == 1 && comb_g.rate == 0.5

	// 6. Corpus micro-averaging: total_edits / total_ref_units != macro average!
	//    Pair 1: ref len 1, 1 edit (sentence WER = 1.0)
	//    Pair 2: ref len 9, 0 edits (sentence WER = 0.0)
	//    Macro average would be 0.5, micro-averaged corpus WER is 1 / 10 = 0.1!
	refs := ['one', 'a b c d e f g h i']
	hyps := ['two', 'a b c d e f g h i']
	defer {
		unsafe {
			(&array(&refs)).free()
			(&array(&hyps)).free()
		}
	}
	corp := compute_corpus_wer(refs, hyps, wer_z_one)!
	assert corp.pair_count == 2
	assert corp.total_edits == u64(1) && corp.total_ref_units == u64(10)
	assert math.abs(corp.rate - 0.1) < 1e-12

	// Corpus CER with empty-ref utterance in corpus + non-empty utterance: micro-avg uses total_ref_units.
	crefs := ['', 'abcd']
	chyps := ['xy', 'abcd']
	defer {
		unsafe {
			(&array(&crefs)).free()
			(&array(&chyps)).free()
		}
	}
	ccorp := compute_corpus_cer(crefs, chyps, cer_graph)!
	assert ccorp.total_edits == u64(2) && ccorp.insertions == u64(2)
		&& ccorp.total_ref_units == u64(4)
	assert !ccorp.empty_ref_mismatch && math.abs(ccorp.rate - 0.5) < 1e-12

	// CorpusErrorRate accumulator: invalid/impossible/overflowing counts rejected atomically,
	// EmptyRefPolicy.unset fails closed even on non-empty corpora, and destroy() is idempotent.
	mut acc := new_corpus_error_rate()
	assert acc.is_valid()
	if _ := acc.add_counts(EditCounts{
		substitutions: 1
		edits:         2
		ref_len:       1
		hyp_len:       1
	}) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_input
		errors.destroy_error(err)
	}
	// Mathematically impossible substitutions > ref_len - deletions must be rejected.
	if _ := acc.add_counts(EditCounts{
		substitutions: 2
		deletions:     0
		insertions:    0
		edits:         2
		ref_len:       1
		hyp_len:       1
	}) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_input
		errors.destroy_error(err)
	}
	// Overflow-wrap attempt with max_int must fail closed without mutating accumulator.
	if _ := acc.add_counts(EditCounts{
		substitutions: max_int
		deletions:     max_int
		insertions:    2
		edits:         0
		ref_len:       max_int
		hyp_len:       2
	}) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_input
		errors.destroy_error(err)
	}
	assert acc.pair_count() == 0
	// EmptyRefPolicy.unset must fail closed even when total_ref_units > 0.
	acc.add_counts(EditCounts{
		substitutions: 1
		edits:         1
		ref_len:       4
		hyp_len:       4
	})!
	if _ := acc.rate(.unset) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		errors.destroy_error(err)
	}
	if _ := acc.result(.unset) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		errors.destroy_error(err)
	}
	acc.destroy()
	acc.destroy()
	assert !acc.is_valid()

	// Invalid UTF-8 & max_input_bytes / max_tokens limits fail closed cleanly under LSan.
	bad_utf8_raw := [u8(0xff), 0xfe]
	defer {
		unsafe { bad_utf8_raw.free() }
	}
	bad_utf8 := bad_utf8_raw.bytestr()
	defer {
		unsafe { bad_utf8.free() }
	}
	if _ := compute_wer(bad_utf8, 'ok', wer_z_one) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_input
		errors.destroy_error(err)
	}
	small_cfg := WerConfig{
		...wer_z_one
		max_tokens: 2
	}
	if _ := compute_wer('one two three', 'one', small_cfg) {
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}
	assert MetricKind.wer != MetricKind.cer
}
