module main

import ai
import ai.models
import ai.training
import base.context as bctx
import base.errors
import drift_v
import math
import tensor
import x.json2

fn drift_default_opt() training.OptimizerSpec {
	return training.OptimizerSpec{
		kind:          .sgd
		learning_rate: 0.1
		weight_decay:  0.0
		beta1:         0.0
		beta2:         0.0
		eps:           1e-8
		max_grad_norm: 10.0
		precision:     .fp64
	}
}

fn run_ai_training_case(mut ctx drift_v.DriftContext, case_id string) ! {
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
		'train_zero_optimizer' {
			opt := training.OptimizerSpec{}
			if _ := opt.validate() {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'train_split_leakage' {
			t_ids := ['s1', 's2']
			v_ids := ['s3']
			te_ids := ['s2', 's4']
			defer {
				unsafe {
					(&array(&t_ids)).free()
					(&array(&v_ids)).free()
					(&array(&te_ids)).free()
				}
			}
			sp := training.DatasetSplitSpec{
				train_ids:    t_ids
				val_ids:      v_ids
				test_ids:     te_ids
				train_digest: ai.digest_str('tr')
				test_digest:  ai.digest_str('te')
			}
			if _ := sp.validate() {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'train_autodiff_step' {
			mut b_ctx := bctx.background()
			defer {
				b_ctx.destroy()
			}
			x := [2.0, -1.0]
			mut w := [0.5, 0.5]
			defer {
				unsafe {
					(&array(&x)).free()
					(&array(&w)).free()
				}
			}
			opt := drift_default_opt()
			rep1 := training.fit_reference_linear_step(&b_ctx, x, 3.0, mut w, opt, .reject)!
			rep2 := training.fit_reference_linear_step(&b_ctx, x, 3.0, mut w, opt, .reject)!
			bool_out = rep2.loss < rep1.loss
			bool_sec = training.guarantees_cross_hardware_reproducibility()
		}
		'train_nan_atomic' {
			mut b_ctx := bctx.background()
			defer {
				b_ctx.destroy()
			}
			x := [math.nan(), 1.0]
			mut w := [0.5, 0.25]
			defer {
				unsafe {
					(&array(&x)).free()
					(&array(&w)).free()
				}
			}
			opt := drift_default_opt()
			if _ := training.fit_reference_linear_step(&b_ctx, x, 3.0, mut w, opt, .reject) {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			bool_out = w[0] == 0.5 && w[1] == 0.25
		}
		'train_checkpoint_mismatch' {
			base_d := ai.digest_str('base-v1')
			other_d := ai.digest_str('base-v2')
			cfg := training.TrainingConfig{
				job_id:            'j1'
				base_model_digest: base_d
				backend_id:        'cpu'
				seed:              7
				max_steps:         10
				batch_size:        2
				checkpoint_every:  5
				optimizer:         drift_default_opt()
				nan_policy:        .reject
			}
			w := [1.0, 2.0]
			defer {
				unsafe { (&array(&w)).free() }
			}
			ckpt := training.make_checkpoint(cfg, 5, 1, 0.1, w)!
			ckpt.verify_integrity(base_d)!
			bool_out = true
			if _ := ckpt.verify_integrity(other_d) {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'train_adapter_license_mismatch' {
			base_d := ai.digest_str('base-v1')
			a_data := [0.1, 0.2, 0.3, 0.4]
			b_data := [0.5, 0.6, 0.7, 0.8]
			defer {
				unsafe {
					(&array(&a_data)).free()
					(&array(&b_data)).free()
				}
			}
			a_shape := tensor.shape_2d(2, 2)!
			b_shape := tensor.shape_2d(2, 2)!
			a_view := tensor.reshape_view_slice[f64](a_data, a_shape, .row_major)!
			b_view := tensor.reshape_view_slice[f64](b_data, b_shape, .row_major)!
			mut ad := training.new_adapter_weights('lora-1', base_d, .permissive_oss, 2,
				4.0, a_view, b_view)!
			defer {
				ad.destroy()
			}
			in_shape := tensor.shape_2d(1, 2)!
			inputs := [
				models.TensorSpec{
					name:         'in'
					shape:        in_shape
					dtype:        .f64
					order:        .row_major
					quantization: .fp64
				},
			]
			outputs := [
				models.TensorSpec{
					name:         'out'
					shape:        in_shape
					dtype:        .f64
					order:        .row_major
					quantization: .fp64
				},
			]
			defer {
				unsafe {
					(&array(&inputs)).free()
					(&array(&outputs)).free()
				}
			}
			manifest := models.Manifest{
				model_id:            'm1'
				version:             '1.0.0'
				format_version:      1
				artifact_digest:     base_d
				artifact_size_bytes: 1024
				tokenizer_id:        'tok1'
				tokenizer_digest:    ai.digest_str('tok1')
				quantization:        .fp64
				license:             models.ModelLicense{
					spdx_id:                'Proprietary'
					class:                  .proprietary_commercial
					origin_url:             'https://example.com/m1'
					commercial_allowed:     true
					redistribution_allowed: false
				}
				inputs:              inputs
				outputs:             outputs
				max_context_tokens:  2048
			}
			if _ := ad.verify_compatible(&manifest) {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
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

fn test_ai_training_contract() ! {
	cases := [
		'zero-optimizer-spec-fails-closed',
		'split-overlap-between-train-and-test-rejected',
		'reference-autodiff-step-reduces-squared-loss',
		'nan-input-rejected-without-mutating-weights',
		'checkpoint-verifies-integrity-and-rejects-wrong-base',
		'adapter-weights-enforce-base-digest-and-license-match',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'ai-training'
		test:     'tools.drift.tests.ai_training_drift_test#test_ai_training_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_ai_training_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
}
