module eval

import base.context as bctx
import base.errors
import codec.json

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
