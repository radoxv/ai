module main

import ai.eval
import base.context as bctx
import base.errors
import codec.json
import drift_v
import math
import x.json2

fn drift_exact_scorer(self voidptr, ctx &bctx.Context, ex eval.Example, output string) !eval.ScoreOutcome {
	_ = self
	_ = ctx
	if output == ex.expected_text {
		return eval.ScoreOutcome{
			outcome:    .pass_zero
			score:      1.0
			token_cost: 5
		}
	}
	return eval.ScoreOutcome{
		outcome:    .fail_one
		score:      0.0
		token_cost: 5
	}
}

fn verdict_str(v eval.RegressionVerdict) string {
	return match v {
		.passed { 'passed' }
		.regressed { 'regressed' }
		.inconclusive_sample_size { 'inconclusive_sample_size' }
		.unset { 'unset' }
	}
}

fn drift_split_dataset(split eval.DatasetSplit, unit string, question string) !eval.Dataset {
	examples := [eval.Example{
		unit_id:       unit
		input_text:    question
		expected_text: 'answer'
		split:         split
	}]
	defer {
		unsafe { examples.free() }
	}
	return eval.new_dataset('ds', 'v1', split, examples)
}

fn disjoint_splits_code(left &eval.Dataset, right &eval.Dataset) int {
	eval.check_disjoint_splits(left, right) or {
		code := errors.code_of(err)
		errors.destroy_error(err)
		return code
	}
	return 0
}

fn run_ai_eval_case(mut ctx drift_v.DriftContext, case_id string) ! {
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
	mut items_out := []json2.Any{}
	defer {
		unsafe { items_out.free() }
	}

	limits := json.JsonLimits{
		max_bytes:        8192
		max_depth:        16
		max_tokens:       1024
		max_string_bytes: 2048
		max_members:      128
	}
	sha_hex := 'sha256:' + 'a'.repeat(64)
	defer {
		unsafe { sha_hex.free() }
	}

	match op {
		'eval_disjoint_splits' {
			question := ctx.when_str(case_id, 'text_arg')!
			mut valid := drift_split_dataset(.validation, 'unit-a', question)!
			defer {
				valid.destroy()
			}
			mut distinct := drift_split_dataset(.holdout, 'unit-b', 'distinct question')!
			defer {
				distinct.destroy()
			}
			mut same_unit := drift_split_dataset(.holdout, 'unit-a', 'distinct question')!
			defer {
				same_unit.destroy()
			}
			mut same_content := drift_split_dataset(.holdout, 'unit-b', question)!
			defer {
				same_content.destroy()
			}
			uninitialized := eval.Dataset{}
			items_out = [
				json2.Any(disjoint_splits_code(&valid, &distinct)),
				json2.Any(disjoint_splits_code(&distinct, &valid)),
				json2.Any(disjoint_splits_code(&valid, &same_unit)),
				json2.Any(disjoint_splits_code(&same_content, &valid)),
				json2.Any(disjoint_splits_code(&valid, &valid)),
				json2.Any(disjoint_splits_code(&valid, &uninitialized)),
			]
		}
		'eval_zero_policy' {
			if _ := (eval.RegressionPolicy{}).validate() {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'eval_boundary_flags' {
			bool_out = eval.depends_on_plumbline_runtime()
			bool_sec = eval.single_trial_is_statistical_proof()
		}
		'eval_split_leakage' {
			mut train_ds := eval.new_dataset('ds-train', 'v1', .train, [
				eval.Example{
					unit_id:       'u1'
					input_text:    'q1'
					expected_text: 'a1'
					split:         .train
				},
			])!
			defer {
				train_ds.destroy()
			}
			mut eval_ds := eval.new_dataset('ds-eval', 'v1', .test, [
				eval.Example{
					unit_id:       'u2'
					input_text:    'q1'
					expected_text: 'a1'
					split:         .test
				},
			])!
			defer {
				eval_ds.destroy()
			}
			if _ := eval.check_no_split_leakage(&train_ds, &eval_ds) {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'eval_run_suite_pass' {
			bctx_bg := bctx.background()
			mut ds := eval.new_dataset('ds-test', 'v1', .test, [
				eval.Example{
					unit_id:       'u1'
					input_text:    'q1'
					expected_text: 'a1'
					split:         .test
				},
				eval.Example{
					unit_id:       'u2'
					input_text:    'q2'
					expected_text: 'a2'
					split:         .test
				},
				eval.Example{
					unit_id:       'u3'
					input_text:    'q3'
					expected_text: 'a3'
					split:         .test
				},
				eval.Example{
					unit_id:       'u4'
					input_text:    'q4'
					expected_text: 'a4'
					split:         .test
				},
			])!
			defer {
				ds.destroy()
			}
			scorer := eval.ScorerRef{
				score_fn:   drift_exact_scorer
				scorer_id:  'exact-v1'
				version:    '1.0.0'
				metric:     .exact_match
				judge_kind: .deterministic_oracle
			}
			pol := eval.RegressionPolicy{
				min_pass_rate:        0.75
				baseline_pass_rate:   0.80
				max_regression_delta: 0.10
				confidence_z:         1.96
				min_samples:          4
				alpha:                0.05
			}
			mut rep := eval.run_suite(&bctx_bg, &ds, ['a1', 'a2', 'a3', 'a4'], scorer, pol,
				errors.RedactionPolicy{
					sensitive_keys: ['secret', 'token']
					replacement:    '[REDACTED]'
				})!
			defer {
				rep.destroy()
			}
			status = verdict_str(rep.verdict).clone()
			int_out = i64(rep.trace_count())
			bool_out = rep.ci_low > 0.0 && rep.ci_high <= 1.0 && rep.ci_low <= rep.ci_high
			tr0 := rep.trace_at(0)!
			bool_sec = tr0.secrets_redacted
		}
		'eval_run_suite_regressed' {
			bctx_bg := bctx.background()
			mut ds := eval.new_dataset('ds-test', 'v1', .test, [
				eval.Example{
					unit_id:       'u1'
					input_text:    'q1'
					expected_text: 'a1'
					split:         .test
				},
				eval.Example{
					unit_id:       'u2'
					input_text:    'q2'
					expected_text: 'a2'
					split:         .test
				},
				eval.Example{
					unit_id:       'u3'
					input_text:    'q3'
					expected_text: 'a3'
					split:         .test
				},
				eval.Example{
					unit_id:       'u4'
					input_text:    'q4'
					expected_text: 'a4'
					split:         .test
				},
			])!
			defer {
				ds.destroy()
			}
			scorer := eval.ScorerRef{
				score_fn:   drift_exact_scorer
				scorer_id:  'exact-v1'
				version:    '1.0.0'
				metric:     .exact_match
				judge_kind: .deterministic_oracle
			}
			pol := eval.RegressionPolicy{
				min_pass_rate:        0.75
				baseline_pass_rate:   0.80
				max_regression_delta: 0.10
				confidence_z:         1.96
				min_samples:          4
				alpha:                0.05
			}
			mut rep := eval.run_suite(&bctx_bg, &ds, ['a1', 'wrong', 'wrong', 'wrong'], scorer,
				pol, errors.RedactionPolicy{
					sensitive_keys: ['secret', 'token']
					replacement:    '[REDACTED]'
				})!
			defer {
				rep.destroy()
			}
			status = verdict_str(rep.verdict).clone()
			int_out = i64(rep.passed)
		}
		'eval_riskweir_policy_invalid' {
			pol := eval.RiskweirPolicyMeta{
				family_id:      'fam-1'
				rule_id:        'bernoulli_lr_v1'
				alpha:          0.05
				null_threshold: 0.10
				alternative_q:  0.10
			}
			if _ := pol.validate() {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'eval_riskweir_export_valid' {
			gen_cfg := eval.build_generation_config_json(.bf16, 0.0, 256, limits)!
			defer {
				unsafe {
					if gen_cfg.cap > 0 {
						gen_cfg.free()
					}
				}
			}
			lin := eval.RiskweirLineage{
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
				scorer_digest:          sha_hex
				generation_config_json: gen_cfg
			}
			att := eval.RiskweirAttestation{
				status:           .attested_iid
				attested_by:      'auditor-1'
				sampling_plan_id: 'plan-1'
			}
			trials := [
				eval.RiskweirTrial{
					attempt_id:      'att-1'
					unit_id:         'u-1'
					seed:            eval.int_seed(0)
					outcome:         .pass_zero
					recorded_at_utc: '2026-12-12T20:00:00Z'
				},
				eval.RiskweirTrial{
					attempt_id:      'att-2'
					unit_id:         'u-2'
					seed:            eval.str_seed('s2')
					outcome:         .fail_one
					recorded_at_utc: '2026-12-12T20:00:01Z'
				},
				eval.RiskweirTrial{
					attempt_id:          'att-3'
					unit_id:             'u-3'
					seed:                eval.int_seed(42)
					outcome:             .unobservable
					unobservable_reason: 'timeout'
					recorded_at_utc:     '2026-12-12T20:00:02Z'
				},
			]
			raw := eval.export_riskweir_neutral_jsonl(trials, lin, att, limits)!
			defer {
				unsafe {
					if raw.cap > 0 {
						raw.free()
					}
				}
			}
			mut line_start := 0
			mut rows := 0
			mut lin_keys := 0
			mut has_gen_obj := false
			mut all_neutral := true
			for i in 0 .. raw.len {
				if raw[i] == `\n` {
					line := raw[line_start..i]
					line_start = i + 1
					rows++
					mut doc := json.parse(line, limits, .reject)!
					root := doc.root()!
					sa := (root.get('source_adapter') or { return error('missing source_adapter') }).as_string()!
					if sa != 'neutral' {
						all_neutral = false
					}
					lobj := root.get('lineage') or { return error('missing lineage') }
					lin_keys = lobj.len()
					gcfg := lobj.get('generation_config') or {
						return error('missing generation_config')
					}
					if gcfg.kind() == .object_val {
						has_gen_obj = true
					}
					doc.destroy()
				}
			}
			int_out = i64(rows)
			int_sec = i64(lin_keys)
			bool_out = has_gen_obj
			bool_sec = all_neutral
			text_out = 'neutral'.clone()
		}
		'eval_riskweir_export_invalid_digest' {
			gen_cfg := eval.build_generation_config_json(.bf16, 0.0, 256, limits)!
			defer {
				unsafe {
					if gen_cfg.cap > 0 {
						gen_cfg.free()
					}
				}
			}
			lin := eval.RiskweirLineage{
				model_id:               'm1'
				model_digest:           'bad-digest'
				prompt_id:              'p1'
				prompt_digest:          sha_hex
				dataset_id:             'd1'
				dataset_digest:         sha_hex
				split:                  'test'
				runner_id:              'r1'
				runner_version:         '0.1.0'
				scorer_id:              's1'
				scorer_digest:          sha_hex
				generation_config_json: gen_cfg
			}
			att := eval.RiskweirAttestation{
				status:           .attested_iid
				attested_by:      'auditor-1'
				sampling_plan_id: 'plan-1'
			}
			trials := [
				eval.RiskweirTrial{
					attempt_id:      'att-1'
					unit_id:         'u-1'
					seed:            eval.int_seed(0)
					outcome:         .pass_zero
					recorded_at_utc: '2026-12-12T20:00:00Z'
				},
			]
			if _ := eval.export_riskweir_neutral_jsonl(trials, lin, att, limits) {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'eval_riskweir_export_duplicate_unit' {
			gen_cfg := eval.build_generation_config_json(.bf16, 0.0, 256, limits)!
			defer {
				unsafe {
					if gen_cfg.cap > 0 {
						gen_cfg.free()
					}
				}
			}
			lin := eval.RiskweirLineage{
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
				scorer_digest:          sha_hex
				generation_config_json: gen_cfg
			}
			att := eval.RiskweirAttestation{
				status:           .attested_iid
				attested_by:      'auditor-1'
				sampling_plan_id: 'plan-1'
			}
			trials := [
				eval.RiskweirTrial{
					attempt_id:      'att-1'
					unit_id:         'u-1'
					seed:            eval.int_seed(0)
					outcome:         .pass_zero
					recorded_at_utc: '2026-12-12T20:00:00Z'
				},
				eval.RiskweirTrial{
					attempt_id:      'att-2'
					unit_id:         'u-1'
					seed:            eval.int_seed(1)
					outcome:         .fail_one
					recorded_at_utc: '2026-12-12T20:00:01Z'
				},
			]
			if _ := eval.export_riskweir_neutral_jsonl(trials, lin, att, limits) {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'eval_riskweir_export_short_dst' {
			gen_cfg := eval.build_generation_config_json(.bf16, 0.0, 256, limits)!
			defer {
				unsafe {
					if gen_cfg.cap > 0 {
						gen_cfg.free()
					}
				}
			}
			lin := eval.RiskweirLineage{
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
				scorer_digest:          sha_hex
				generation_config_json: gen_cfg
			}
			att := eval.RiskweirAttestation{
				status:           .attested_iid
				attested_by:      'auditor-1'
				sampling_plan_id: 'plan-1'
			}
			trials := [
				eval.RiskweirTrial{
					attempt_id:      'att-1'
					unit_id:         'u-1'
					seed:            eval.int_seed(0)
					outcome:         .pass_zero
					recorded_at_utc: '2026-12-12T20:00:00Z'
				},
			]
			mut dst := [u8(0x5a), 0x5b, 0x5c]
			defer {
				unsafe { dst.free() }
			}
			if _ := eval.export_riskweir_neutral_jsonl_into(trials, lin, att, mut dst, limits) {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			bool_out = dst[0] == 0x5a && dst[1] == 0x5b && dst[2] == 0x5c
		}
		'eval_wer_zero_config' {
			if _ := (eval.WerConfig{}).validate() {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'eval_wer_empty_ref' {
			rej_cfg := eval.WerConfig{
				norm_mode:        .none
				word_split:       .ascii_whitespace
				unicode_profile:  .u16_0
				empty_ref_policy: .reject
				max_input_bytes:  1024
				max_tokens:       64
			}
			mut rejected_empty := false
			if _ := eval.compute_wer('', 'word', rej_cfg) {
				rejected_empty = false
			} else {
				rejected_empty = errors.code_of(err) == eval.err_invalid_input
				errors.destroy_error(err)
			}
			one_cfg := eval.WerConfig{
				...rej_cfg
				empty_ref_policy: .zero_if_both_empty_else_one
			}
			r_mis := eval.compute_wer('', 'two words', one_cfg)!
			r_zero := eval.compute_wer('', '', one_cfg)!
			int_out = i64(math.round(r_mis.rate * 1000.0))
			bool_out = rejected_empty && math.is_finite(r_mis.rate) && r_mis.empty_ref_mismatch
			bool_sec = r_zero.rate == 0.0 && !r_zero.empty_ref_mismatch
		}
		'eval_cer_grapheme_emoji' {
			g_cfg := eval.CerConfig{
				norm_mode:        .none
				char_unit:        .graphemes
				unicode_profile:  .u16_0
				empty_ref_policy: .zero_if_both_empty_else_one
				max_input_bytes:  1024
				max_units:        128
			}
			fam := eval.compute_cer('👨‍👩‍👧‍👦!', '😀!', g_cfg)!
			comb := eval.compute_cer('e\u0301a', 'e\u0301b', g_cfg)!
			int_out = i64(math.round(fam.rate * 1000.0))
			int_sec = i64(fam.counts.ref_len)
			bool_out = fam.counts.substitutions == 1 && comb.counts.ref_len == 2
				&& comb.counts.substitutions == 1
		}
		'eval_wer_corpus_micro' {
			w_cfg := eval.WerConfig{
				norm_mode:        .nfc_ascii_lower
				word_split:       .ascii_whitespace
				unicode_profile:  .u16_0
				empty_ref_policy: .zero_if_both_empty_else_one
				max_input_bytes:  1024
				max_tokens:       128
			}
			refs := ['one', 'a b c d e f g h i']
			defer {
				unsafe { (&array(&refs)).free() }
			}
			hyps := ['two', 'a b c d e f g h i']
			defer {
				unsafe { (&array(&hyps)).free() }
			}
			corp := eval.compute_corpus_wer(refs, hyps, w_cfg)!
			int_out = i64(math.round(corp.rate * 1000.0))
			int_sec = i64(corp.total_ref_units)
			bool_out = corp.total_edits == u64(1) && corp.pair_count == 2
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
	if items_out.len > 0 {
		obs_map['items'] = json2.Any(items_out)
	}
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

fn test_ai_eval_contract() ! {
	cases := [
		'zero-regression-policy-fails-closed',
		'boundary-flags-pure-v-no-plumbline-dep',
		'train-eval-split-leakage-detected',
		'disjoint-validation-holdout-rejects-unit-and-content-leakage',
		'suite-computes-wilson-ci-and-redacted-traces',
		'suite-detects-regression-below-threshold',
		'riskweir-policy-meta-rejects-invalid-q-ge-theta0',
		'riskweir-neutral-jsonl-exports-valid-schema-rows',
		'riskweir-neutral-jsonl-rejects-unpinned-digest',
		'riskweir-neutral-jsonl-rejects-duplicate-unit-id',
		'riskweir-neutral-jsonl-into-short-buffer-preserves-dst',
		'zero-wer-config-fails-closed',
		'empty-ref-policy-returns-finite-rate-or-rejects',
		'cer-grapheme-mode-treats-zwj-emoji-and-combining-as-single-units',
		'corpus-wer-micro-averages-total-edits-over-total-ref-units',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'ai-eval'
		test:     'tools.drift.tests.ai_eval_drift_test#test_ai_eval_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_ai_eval_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
}
