module main

import ai
import ai.inference
import ai.models
import base.context as bctx
import base.errors
import base.resources
import drift_v
import math
import tensor
import x.json2

fn make_drift_inf_manifest(artifact_bytes []u8, in_shape tensor.Shape, out_shape tensor.Shape) models.Manifest {
	return models.Manifest{
		model_id:            'drift-linear-v1'
		version:             '1.0.0'
		format_version:      1
		artifact_digest:     ai.digest_bytes(artifact_bytes)
		artifact_size_bytes: u64(artifact_bytes.len)
		tokenizer_id:        'tok-v1'
		tokenizer_digest:    ai.digest_str('tok-v1')
		quantization:        .fp64
		license:             models.ModelLicense{
			spdx_id:                'Apache-2.0'
			class:                  .permissive_oss
			origin_url:             'https://example.org/models/drift-linear'
			commercial_allowed:     true
			redistribution_allowed: true
		}
		inputs:              [
			models.TensorSpec{
				name:         'x'
				shape:        in_shape
				dtype:        .f64
				order:        .row_major
				quantization: .fp64
			},
		]
		outputs:             [
			models.TensorSpec{
				name:         'y'
				shape:        out_shape
				dtype:        .f64
				order:        .row_major
				quantization: .fp64
			},
		]
		max_context_tokens:  256
	}
}

fn make_drift_inf_policy() models.ModelPolicy {
	return models.ModelPolicy{
		allowed_licenses:      [.permissive_oss]
		allowed_quantizations: [.fp64]
		commercial_policy:     .require_commercial_allowed
		max_artifact_bytes:    1024 * 1024
		max_manifest_bytes:    64 * 1024
		expected_tokenizer_id: 'tok-v1'
	}
}

fn make_drift_inf_opts() inference.InferenceOptions {
	return inference.InferenceOptions{
		batch_size:       1
		precision:        .fp64_strict
		fp_mode:          .strict
		nan_policy:       .reject
		max_memory_bytes: 1024 * 1024
		timeout_ms:       5000
		device:           tensor.cpu_device()
	}
}

fn make_drift_inf_desc() models.ProviderDescriptor {
	return models.ProviderDescriptor{
		id:           'pure-v-linear'
		version:      '1.0.0'
		backend_name: 'cpu-scalar'
		capabilities: models.ProviderCapability{
			supports_tensor_inference:  true
			deterministic_same_hw_only: true
		}
	}
}

fn make_drift_inf_budget(hard u64) resources.Budget {
	return resources.new_budget(resources.BudgetOptions{
		limits:            resources.Limits{
			soft: resources.finite_limit(hard)
			hard: resources.finite_limit(hard)
		}
		max_active_leases: 8
	}) or { panic('budget init failed') }
}

fn run_ai_inference_case(mut ctx drift_v.DriftContext, case_id string) ! {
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

	artifact := [u8(1), 2, 3, 4]
	art_dig := ai.digest_bytes(artifact)
	in_shp := tensor.shape_1d(2)!
	out_shp := tensor.shape_1d(1)!
	w_shp := tensor.shape_2d(1, 2)!
	mut w_t := tensor.from_slice([2.0, 3.0], w_shp, .row_major)!
	defer {
		w_t.destroy()
	}
	mut b_t := tensor.from_slice([1.0], out_shp, .row_major)!
	defer {
		b_t.destroy()
	}

	match op {
		'inf_zero_options' {
			zero_opts := inference.InferenceOptions{}
			if _ := zero_opts.validate() {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'inf_linear_run' {
			mut prov := inference.new_linear_provider(w_t.as_view()!, b_t.as_view()!, art_dig,
				make_drift_inf_desc())!
			defer {
				prov.destroy()
			}
			mut man := make_drift_inf_manifest(artifact, in_shp, out_shp)
			defer {
				man.destroy()
			}
			mut sess := inference.new_session(man, artifact, make_drift_inf_policy(),
				inference.linear_provider_ref(&prov), make_drift_inf_opts())!
			defer {
				sess.destroy()
			}
			// W = [2, 3], b = [1], x = [1.5, 1.0] => y = 1 + 2*1.5 + 3*1.0 = 7.0 => 7000
			mut x_t := tensor.from_slice([1.5, 1.0], in_shp, .row_major)!
			defer {
				x_t.destroy()
			}
			inp := inference.bind_view('x', x_t.as_view()!)!
			bctx_bg := bctx.background()
			mut budget := make_drift_inf_budget(4096)
			defer {
				budget.destroy()
			}
			mut out := sess.run(&bctx_bg, [inp], mut budget)!
			defer {
				out.destroy()
			}
			ov := out.view()!
			y0 := ov.at_1d(0)!
			int_out = i64(math.round(y0 * 1000.0))
			bool_out = inference.has_builtin_onnx_runtime()
		}
		'inf_shape_mismatch' {
			mut prov := inference.new_linear_provider(w_t.as_view()!, b_t.as_view()!, art_dig,
				make_drift_inf_desc())!
			defer {
				prov.destroy()
			}
			mut man := make_drift_inf_manifest(artifact, in_shp, out_shp)
			defer {
				man.destroy()
			}
			mut sess := inference.new_session(man, artifact, make_drift_inf_policy(),
				inference.linear_provider_ref(&prov), make_drift_inf_opts())!
			defer {
				sess.destroy()
			}
			bad_shp := tensor.shape_1d(3)!
			mut bad_x := tensor.from_slice([1.0, 2.0, 3.0], bad_shp, .row_major)!
			defer {
				bad_x.destroy()
			}
			mut dst_t := tensor.from_slice([99.0], out_shp, .row_major)!
			defer {
				dst_t.destroy()
			}
			inp := inference.bind_view('x', bad_x.as_view()!)!
			bctx_bg := bctx.background()
			mut budget := make_drift_inf_budget(4096)
			defer {
				budget.destroy()
			}
			mut dst_mv := dst_t.as_mut_view()!
			if _ := sess.run_into(&bctx_bg, [inp], mut dst_mv, mut budget) {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			bool_out = (dst_t.at_1d(0)!) == 99.0
		}
		'inf_nan_rejected' {
			mut prov := inference.new_linear_provider(w_t.as_view()!, b_t.as_view()!, art_dig,
				make_drift_inf_desc())!
			defer {
				prov.destroy()
			}
			mut man := make_drift_inf_manifest(artifact, in_shp, out_shp)
			defer {
				man.destroy()
			}
			mut sess := inference.new_session(man, artifact, make_drift_inf_policy(),
				inference.linear_provider_ref(&prov), make_drift_inf_opts())!
			defer {
				sess.destroy()
			}
			mut nan_x := tensor.from_slice([math.nan(), 1.0], in_shp, .row_major)!
			defer {
				nan_x.destroy()
			}
			mut dst_t := tensor.zeros[f64](out_shp, .row_major)!
			defer {
				dst_t.destroy()
			}
			inp := inference.bind_view('x', nan_x.as_view()!)!
			bctx_bg := bctx.background()
			mut budget := make_drift_inf_budget(4096)
			defer {
				budget.destroy()
			}
			mut dst_mv := dst_t.as_mut_view()!
			if _ := sess.run_into(&bctx_bg, [inp], mut dst_mv, mut budget) {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'inf_budget_exceeded' {
			mut prov := inference.new_linear_provider(w_t.as_view()!, b_t.as_view()!, art_dig,
				make_drift_inf_desc())!
			defer {
				prov.destroy()
			}
			mut man := make_drift_inf_manifest(artifact, in_shp, out_shp)
			defer {
				man.destroy()
			}
			mut sess := inference.new_session(man, artifact, make_drift_inf_policy(),
				inference.linear_provider_ref(&prov), make_drift_inf_opts())!
			defer {
				sess.destroy()
			}
			mut x_t := tensor.from_slice([1.0, 2.0], in_shp, .row_major)!
			defer {
				x_t.destroy()
			}
			mut dst_t := tensor.zeros[f64](out_shp, .row_major)!
			defer {
				dst_t.destroy()
			}
			inp := inference.bind_view('x', x_t.as_view()!)!
			bctx_bg := bctx.background()
			mut tiny_budget := make_drift_inf_budget(4)
			defer {
				tiny_budget.destroy()
			}
			mut dst_mv := dst_t.as_mut_view()!
			if _ := sess.run_into(&bctx_bg, [inp], mut dst_mv, mut tiny_budget) {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'inf_provider_digest_mismatch' {
			wrong_dig := ai.digest_str('mismatch')
			mut prov := inference.new_linear_provider(w_t.as_view()!, b_t.as_view()!, wrong_dig,
				make_drift_inf_desc())!
			defer {
				prov.destroy()
			}
			mut man := make_drift_inf_manifest(artifact, in_shp, out_shp)
			defer {
				man.destroy()
			}
			if mut sess := inference.new_session(man, artifact, make_drift_inf_policy(),
				inference.linear_provider_ref(&prov), make_drift_inf_opts())
			{
				sess.destroy()
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'inf_canceled' {
			mut prov := inference.new_linear_provider(w_t.as_view()!, b_t.as_view()!, art_dig,
				make_drift_inf_desc())!
			defer {
				prov.destroy()
			}
			mut man := make_drift_inf_manifest(artifact, in_shp, out_shp)
			defer {
				man.destroy()
			}
			mut sess := inference.new_session(man, artifact, make_drift_inf_policy(),
				inference.linear_provider_ref(&prov), make_drift_inf_opts())!
			defer {
				sess.destroy()
			}
			mut x_t := tensor.from_slice([1.0, 2.0], in_shp, .row_major)!
			defer {
				x_t.destroy()
			}
			mut dst_t := tensor.zeros[f64](out_shp, .row_major)!
			defer {
				dst_t.destroy()
			}
			inp := inference.bind_view('x', x_t.as_view()!)!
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
			mut budget := make_drift_inf_budget(4096)
			defer {
				budget.destroy()
			}
			mut dst_mv := dst_t.as_mut_view()!
			if _ := sess.run_into(&cctx, [inp], mut dst_mv, mut budget) {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'inf_closed' {
			mut prov := inference.new_linear_provider(w_t.as_view()!, b_t.as_view()!, art_dig,
				make_drift_inf_desc())!
			defer {
				prov.destroy()
			}
			mut man := make_drift_inf_manifest(artifact, in_shp, out_shp)
			defer {
				man.destroy()
			}
			mut sess := inference.new_session(man, artifact, make_drift_inf_policy(),
				inference.linear_provider_ref(&prov), make_drift_inf_opts())!
			defer {
				sess.destroy()
			}
			sess.close()!
			mut x_t := tensor.from_slice([1.0, 2.0], in_shp, .row_major)!
			defer {
				x_t.destroy()
			}
			mut dst_t := tensor.zeros[f64](out_shp, .row_major)!
			defer {
				dst_t.destroy()
			}
			inp := inference.bind_view('x', x_t.as_view()!)!
			bctx_bg := bctx.background()
			mut budget := make_drift_inf_budget(4096)
			defer {
				budget.destroy()
			}
			mut dst_mv := dst_t.as_mut_view()!
			if _ := sess.run_into(&bctx_bg, [inp], mut dst_mv, mut budget) {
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
		}
	}
	ctx.check_projection(case_id, obs)!
	if !ctx.in_mutation {
		payload := json2.decode[json2.Any](obs)!
		ctx.record_observation_with_writes(case_id, payload, observed_writes)
	}
}

fn test_ai_inference_contract() ! {
	cases := [
		'zero-options-fail-closed',
		'linear-provider-computes-exact-affine-output',
		'input-shape-mismatch-fails-without-mutating-dst',
		'nan-input-rejected-under-strict-policy',
		'budget-exceeded-rejected',
		'provider-digest-mismatch-rejected',
		'canceled-context-aborts-run',
		'closed-session-fails-closed',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'ai-inference'
		test:     'tools.drift.tests.ai_inference_drift_test#test_ai_inference_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_ai_inference_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
}
