module main

import ai
import ai.embodied
import ai.models
import ai.multimodal
import ai.vla
import app.media
import base.context as bctx
import base.errors
import drift_v
import math
import tensor
import x.json2

struct DriftVlaProvider {
mut:
	last_target []f64
}

fn (mut p DriftVlaProvider) destroy() {
	if p.last_target.cap > 0 {
		unsafe { p.last_target.free() }
	}
	p.last_target = []f64{}
}

fn drift_vla_infer(self voidptr, ctx &bctx.Context, sample_idx int, frame_view tensor.TensorView[f64], world &embodied.WorldContext, instruction ai.UntrustedText) !embodied.ActionProposal {
	_ = ctx
	_ = instruction
	mut p := unsafe { &DriftVlaProvider(self) }
	idx := [0, 0, 0, 0]
	defer {
		unsafe { idx.free() }
	}
	px := frame_view.at(idx)!
	delta := px * 0.01
	if p.last_target.cap > 0 {
		unsafe { p.last_target.free() }
	}
	p.last_target = [world.state_vector[0] + delta, world.state_vector[1]]
	pid := if sample_idx == 0 { 'prop-0' } else { 'prop-1' }
	return embodied.ActionProposal{
		proposal_id:   pid
		model_digest:  ai.digest_str('vla-drift-model')
		action_name:   'move'
		target_vector: p.last_target
		confidence:    0.95
		provenance:    ai.ProvenanceTag{
			origin:     .model_output
			data_class: .internal
			source_id:  'vla-drift-prov'
			tenant_id:  world.tenant_id
		}
	}
}

fn drift_vla_model_ref() !models.ModelRef {
	d := ai.digest_str('vla-drift-artifact')
	td := ai.digest_str('vla-drift-tok')
	in_shape := tensor.shape_2d(1, 3)!
	out_shape := tensor.shape_2d(1, 2)!
	mut inputs := [
		models.TensorSpec{
			name:         'obs'
			shape:        in_shape
			dtype:        .f64
			order:        .row_major
			quantization: .fp32
		},
	]
	mut outputs := [
		models.TensorSpec{
			name:         'act'
			shape:        out_shape
			dtype:        .f64
			order:        .row_major
			quantization: .fp32
		},
	]
	manifest := models.Manifest{
		model_id:            'vla-drift-model'
		version:             '1.0.0'
		format_version:      1
		artifact_digest:     d
		artifact_size_bytes: 128
		tokenizer_id:        'tok-1'
		tokenizer_digest:    td
		quantization:        .fp32
		license:             models.ModelLicense{
			spdx_id:                'MIT'
			class:                  .permissive_oss
			origin_url:             'https://example.invalid/model'
			commercial_allowed:     true
			redistribution_allowed: true
		}
		inputs:              inputs
		outputs:             outputs
		max_context_tokens:  512
	}
	mut allowed_lic := [models.LicenseClass.permissive_oss]
	mut allowed_q := [ai.QuantizationKind.fp32]
	policy := models.ModelPolicy{
		allowed_licenses:      allowed_lic
		allowed_quantizations: allowed_q
		commercial_policy:     .require_commercial_allowed
		max_artifact_bytes:    1024 * 1024
		max_manifest_bytes:    64 * 1024
		expected_tokenizer_id: 'tok-1'
	}
	defer {
		unsafe {
			inputs.free()
			outputs.free()
			allowed_lic.free()
			allowed_q.free()
		}
	}
	return models.verify_manifest_digest(manifest, d, 128, policy)
}

fn drift_vla_frames() !multimodal.InputBatch {
	spec := media.FrameSpec{
		width:           2
		height:          2
		format:          .rgb24
		color_space:     .linear_srgb
		stride_bytes:    6
		time_base:       media.TimeBase{
			num: 1
			den: 1000
		}
		max_frame_bytes: 1024
	}
	b0 := [u8(10), 0, 0, 10, 0, 0, 10, 0, 0, 10, 0, 0]
	b1 := [u8(20), 0, 0, 20, 0, 0, 20, 0, 0, 20, 0, 0]
	defer {
		unsafe {
			b0.free()
			b1.free()
		}
	}
	mut frame_vals := [media.new_frame(spec, 1, 100, b0)!, media.new_frame(spec, 2, 200, b1)!]
	defer {
		for i := 0; i < frame_vals.len; i++ {
			frame_vals[i].destroy()
		}
		unsafe { frame_vals.free() }
	}
	frames := unsafe { [&frame_vals[0], &frame_vals[1]] }
	ts := [i64(100), i64(200)]
	comp := [u64(12), u64(12)]
	defer {
		unsafe {
			frames.free()
			ts.free()
			comp.free()
		}
	}
	transform := multimodal.TransformSpec{
		version:            1
		target_width:       2
		target_height:      2
		resize_mode:        .nearest
		normalize:          multimodal.NormalizeParams{
			mean:  [0.0, 0.0, 0.0]!
			std:   [1.0, 1.0, 1.0]!
			scale: 1.0
		}
		target_sample_rate: 16000
		max_audio_frames:   16000
	}
	limits := multimodal.MediaLimits{
		max_compressed_bytes:  1024 * 1024
		max_decoded_bytes:     4 * 1024 * 1024
		max_expansion_ratio:   100
		max_width:             256
		max_height:            256
		max_batch_items:       4
		max_audio_duration_ms: 5000
	}
	prov := ai.ProvenanceTag{
		origin:     .physical_sensor
		data_class: .internal
		source_id:  'cam-0'
		tenant_id:  't1'
	}
	return multimodal.prepare_image_batch(frames, ts, comp, transform, limits, prov)
}

fn run_ai_vla_case(mut ctx drift_v.DriftContext, case_id string) ! {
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
		'vla_zero_batch' {
			zb := vla.ObservationBatch{}
			if _ := zb.validate() {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'vla_boundary_flags' {
			bool_out = vla.allows_automatic_physical_execution()
			bool_sec = vla.is_offline_evaluation_only()
		}
		'vla_eval_offline', 'vla_gt_mismatch', 'vla_nan_gt', 'vla_canceled' {
			mut mref := drift_vla_model_ref()!
			defer {
				mref.destroy()
			}
			mut bframes := drift_vla_frames()!
			defer {
				bframes.destroy()
			}
			mut instr := ai.new_owned_untrusted_text('pick block', ai.ProvenanceTag{
				origin:     .user_input
				data_class: .internal
				source_id:  'user-1'
				tenant_id:  't1'
			})!
			defer {
				instr.destroy()
			}
			mut st0 := [1.0, 2.0]
			mut st1 := [1.0, 2.0]
			defer {
				unsafe {
					st0.free()
					st1.free()
				}
			}
			wc0 := embodied.WorldContext{
				scene_id:       'scene-0'
				tenant_id:      't1'
				clock_domain:   .monotonic_sensor
				observed_at_ns: 5000
				state_vector:   st0
				provenance:     ai.ProvenanceTag{
					origin:     .physical_sensor
					data_class: .internal
					source_id:  'sensor-0'
					tenant_id:  't1'
				}
			}
			wc1 := embodied.WorldContext{
				scene_id:       'scene-1'
				tenant_id:      't1'
				clock_domain:   .monotonic_sensor
				observed_at_ns: 5000
				state_vector:   st1
				provenance:     ai.ProvenanceTag{
					origin:     .physical_sensor
					data_class: .internal
					source_id:  'sensor-0'
					tenant_id:  't1'
				}
			}
			mut ts := [i64(100), i64(200)]
			mut wcs := [wc0, wc1]
			defer {
				unsafe {
					ts.free()
					wcs.free()
				}
			}
			batch := vla.ObservationBatch{
				batch_id:       'batch-drift'
				model_ref:      mref
				frames:         &bframes
				timestamps_ns:  ts
				instruction:    instr
				world_contexts: wcs
				dataset_digest: ai.digest_str('ds-vla-drift')
			}
			obs_limits := embodied.ObservationLimits{
				max_age_ns:       1000
				max_state_dims:   8
				max_joint_abs:    10.0
				max_velocity_abs: 5.0
			}
			envelope := embodied.SafetyEnvelope{
				max_delta_abs:  0.5
				max_target_abs: 5.0
				min_confidence: 0.8
			}
			mut prov := DriftVlaProvider{}
			defer {
				prov.destroy()
			}
			pref := vla.VlaProviderRef{
				self:        voidptr(&prov)
				infer_fn:    drift_vla_infer
				provider_id: 'drift-vla'
				version:     '0.1.0'
			}
			mut r0 := if op == 'vla_nan_gt' { [math.nan(), 2.4] } else { [1.4, 2.4] }
			mut r1 := [1.2, 2.5]
			mut gt := if op == 'vla_gt_mismatch' { [r0] } else { [r0, r1] }
			defer {
				unsafe {
					r0.free()
					r1.free()
					gt.free()
				}
			}
			mut bg := bctx.background()
			defer {
				bg.destroy()
			}
			mut cctx, mut cancel := bctx.with_cancel_bounded(mut bg, 4, 4)!
			defer {
				cancel.close()
				cctx.destroy()
			}
			if op == 'vla_canceled' {
				cancel.cancel()
			}
			eval_ctx := if op == 'vla_canceled' { &cctx } else { &bg }
			if rep := vla.evaluate_offline(eval_ctx, &batch, gt, 5500, .monotonic_sensor,
				obs_limits, envelope, pref) {
				ok = true
				int_out = i64(rep.samples_evaluated)
				int_sec = i64(math.round(rep.mean_l2_error * 1000.0))
				bool_out = rep.proposals_untrusted
				bool_sec = rep.physical_execution_performed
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

fn test_ai_vla_contract() ! {
	cases := [
		'zero-batch-fails-closed',
		'boundary-flags-offline-only-no-physical-exec',
		'offline-eval-computes-l2-error-and-marks-untrusted',
		'ground-truth-length-mismatch-rejected',
		'nan-ground-truth-rejected',
		'canceled-context-aborts-vla-eval',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'ai-vla'
		test:     'tools.drift.tests.ai_vla_drift_test#test_ai_vla_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_ai_vla_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
}
