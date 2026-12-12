module main

import ai.generate
import ai.tokenizer
import base.context as bctx
import base.errors
import base.resources
import drift_v
import math
import x.json2

fn stop_reason_str(r generate.StopReason) string {
	return match r {
		.running { 'running' }
		.eos_token { 'eos_token' }
		.max_tokens { 'max_tokens' }
		.stop_sequence { 'stop_sequence' }
		.canceled { 'canceled' }
		.deadline_exceeded { 'deadline_exceeded' }
		.budget_exhausted { 'budget_exhausted' }
		.provider_error { 'provider_error' }
		else { 'unset' }
	}
}

fn make_drift_gen_tokenizer() tokenizer.Tokenizer {
	cfg := tokenizer.TokenizerConfig{
		vocab_version:          'v1'
		corpus_id:              'drift-corpus'
		offset_unit:            .bytes
		unknown_policy:         .reject
		max_input_bytes:        1024
		max_output_tokens:      64
		allow_special_in_input: true
	}
	vocab := ['hi', 'there', '!', 'END']
	specials := [
		tokenizer.SpecialTokenSpec{
			id:   4
			text: '<eos>'
			kind: .eos
		},
	]
	return tokenizer.new_tokenizer(cfg, vocab, specials) or { panic('tokenizer init failed') }
}

fn make_drift_gen_budget(hard u64) resources.Budget {
	return resources.new_budget(resources.BudgetOptions{
		limits:            resources.Limits{
			soft: resources.finite_limit(hard)
			hard: resources.finite_limit(hard)
		}
		max_active_leases: 8
	}) or { panic('budget init failed') }
}

fn drift_greedy_cfg() generate.SamplerConfig {
	return generate.SamplerConfig{
		strategy:           .greedy
		temperature:        1.0
		top_k:              1
		top_p:              1.0
		seed:               42
		rng_algo:           .pcg32_v1
		repetition_penalty: 1.0
	}
}

fn run_ai_generate_case(mut ctx drift_v.DriftContext, case_id string) ! {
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
		'gen_zero_sampler' {
			zero_sc := generate.SamplerConfig{}
			if _ := zero_sc.validate() {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'gen_nan_logit' {
			mut sampler := generate.new_sampler(drift_greedy_cfg())!
			defer {
				sampler.destroy()
			}
			if _ := sampler.sample_next([1.0, math.nan(), 2.0]) {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'gen_mask_all_false' {
			mut sampler := generate.new_sampler(drift_greedy_cfg())!
			defer {
				sampler.destroy()
			}
			picked := sampler.sample_with_mask([1.0, 5.0, 4.0, 2.0], [true, false, true, false])!
			int_out = i64(picked)
			if _ := sampler.sample_with_mask([1.0, 5.0, 4.0, 2.0], [false, false, false, false]) {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'gen_stop_eos' {
			mut tok := make_drift_gen_tokenizer()
			defer {
				tok.destroy()
			}
			rows := [
				[0.0, 5.0, 0.0, 0.0, 0.0],
				[0.0, 0.0, 5.0, 0.0, 0.0],
				[0.0, 0.0, 0.0, 0.0, 5.0],
			]
			mut gen := generate.new_logit_table_generator(rows, 5, 'table-eos')!
			defer {
				gen.destroy()
			}
			opts := generate.GenerationOptions{
				max_new_tokens:    10
				max_prompt_tokens: 16
				max_time_ms:       5000
				eos_token_id:      tokenizer.TokenId(4)
				has_eos_token:     true
				sampler:           drift_greedy_cfg()
				stream_buffer_cap: 64
			}
			mut st := generate.new_token_stream([tokenizer.TokenId(0)], &tok,
				generate.logit_table_generator_ref(&gen), opts)!
			defer {
				st.destroy()
			}
			bctx_bg := bctx.background()
			mut budget := make_drift_gen_budget(64)
			defer {
				budget.destroy()
			}
			mut emitted := i64(0)
			for {
				mut ch, has_more := st.next(&bctx_bg, mut budget)!
				if !has_more {
					break
				}
				emitted++
				ch.destroy()
			}
			int_out = emitted
			bool_out = generate.guarantees_cross_hardware_determinism()
			status = stop_reason_str(st.stop_reason()).clone()
		}
		'gen_stop_max_tokens' {
			mut tok := make_drift_gen_tokenizer()
			defer {
				tok.destroy()
			}
			rows := [
				[5.0, 0.0, 0.0, 0.0, 0.0],
			]
			mut gen := generate.new_logit_table_generator(rows, 5, 'table-max')!
			defer {
				gen.destroy()
			}
			opts := generate.GenerationOptions{
				max_new_tokens:    3
				max_prompt_tokens: 16
				max_time_ms:       5000
				sampler:           drift_greedy_cfg()
				stream_buffer_cap: 64
			}
			mut st := generate.new_token_stream([tokenizer.TokenId(0)], &tok,
				generate.logit_table_generator_ref(&gen), opts)!
			defer {
				st.destroy()
			}
			bctx_bg := bctx.background()
			mut budget := make_drift_gen_budget(64)
			defer {
				budget.destroy()
			}
			mut emitted := i64(0)
			for {
				mut ch, has_more := st.next(&bctx_bg, mut budget)!
				if !has_more {
					break
				}
				emitted++
				ch.destroy()
			}
			int_out = emitted
			status = stop_reason_str(st.stop_reason()).clone()
		}
		'gen_stop_sequence' {
			mut tok := make_drift_gen_tokenizer()
			defer {
				tok.destroy()
			}
			rows := [
				[0.0, 5.0, 0.0, 0.0, 0.0],
				[0.0, 0.0, 0.0, 5.0, 0.0],
			]
			mut gen := generate.new_logit_table_generator(rows, 5, 'table-seq')!
			defer {
				gen.destroy()
			}
			opts := generate.GenerationOptions{
				max_new_tokens:    10
				max_prompt_tokens: 16
				max_time_ms:       5000
				stop_sequences:    ['END']
				sampler:           drift_greedy_cfg()
				stream_buffer_cap: 64
			}
			mut st := generate.new_token_stream([tokenizer.TokenId(0)], &tok,
				generate.logit_table_generator_ref(&gen), opts)!
			defer {
				st.destroy()
			}
			bctx_bg := bctx.background()
			mut budget := make_drift_gen_budget(64)
			defer {
				budget.destroy()
			}
			for {
				mut ch, has_more := st.next(&bctx_bg, mut budget)!
				if !has_more {
					break
				}
				ch.destroy()
			}
			status = stop_reason_str(st.stop_reason()).clone()
		}
		'gen_canceled' {
			mut tok := make_drift_gen_tokenizer()
			defer {
				tok.destroy()
			}
			rows := [
				[5.0, 0.0, 0.0, 0.0, 0.0],
			]
			mut gen := generate.new_logit_table_generator(rows, 5, 'table-cancel')!
			defer {
				gen.destroy()
			}
			opts := generate.GenerationOptions{
				max_new_tokens:    5
				max_prompt_tokens: 16
				max_time_ms:       5000
				sampler:           drift_greedy_cfg()
				stream_buffer_cap: 64
			}
			mut st := generate.new_token_stream([tokenizer.TokenId(0)], &tok,
				generate.logit_table_generator_ref(&gen), opts)!
			defer {
				st.destroy()
			}
			mut bctx_bg := bctx.background()
			defer {
				bctx_bg.destroy()
			}
			mut cctx, mut cancel := bctx.with_cancel_bounded(mut bctx_bg, 4, 4)!
			defer {
				cancel.close()
				cctx.destroy()
			}
			cancel.cancel()
			mut budget := make_drift_gen_budget(64)
			defer {
				budget.destroy()
			}
			if _, _ := st.next(&cctx, mut budget) {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			status = stop_reason_str(st.stop_reason()).clone()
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
		}
	}
	ctx.check_projection(case_id, obs)!
	if !ctx.in_mutation {
		payload := json2.decode[json2.Any](obs)!
		ctx.record_observation_with_writes(case_id, payload, observed_writes)
	}
}

fn test_ai_generate_contract() ! {
	cases := [
		'zero-sampler-config-fails-closed',
		'nan-logit-rejected',
		'masked-sampling-respects-allowed-tokens-and-rejects-empty-mask',
		'stream-stops-at-eos-token-with-distinct-reason',
		'stream-stops-at-max-tokens-with-distinct-reason',
		'stream-stops-at-stop-sequence',
		'canceled-context-terminates-stream-with-canceled-reason',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'ai-generate'
		test:     'tools.drift.tests.ai_generate_drift_test#test_ai_generate_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_ai_generate_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
}
