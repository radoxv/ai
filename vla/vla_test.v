module vla

import ai
import ai.embodied
import ai.models
import ai.multimodal
import app.media
import base.context as bctx
import base.errors
import math
import tensor

struct TestVlaProvider {
mut:
	calls       int
	last_target []f64
	fail        bool
	bad_dim     bool
}

fn (mut p TestVlaProvider) destroy() {
	if p.last_target.cap > 0 {
		unsafe { p.last_target.free() }
	}
	p.last_target = []f64{}
}

fn vla_test_infer(self voidptr, ctx &bctx.Context, sample_idx int, frame_view tensor.TensorView[f64], world &embodied.WorldContext, instruction ai.UntrustedText) !embodied.ActionProposal {
	_ = ctx
	_ = instruction
	mut p := unsafe { &TestVlaProvider(self) }
	if p.fail {
		return error('simulated provider failure')
	}
	p.calls++
	if p.bad_dim {
		if p.last_target.cap > 0 {
			unsafe { p.last_target.free() }
		}
		p.last_target = [1.0]
		return embodied.ActionProposal{
			proposal_id:   'prop-bad'
			model_digest:  ai.digest_str('vla-model-1')
			action_name:   'move'
			target_vector: p.last_target
			confidence:    0.9
			provenance:    ai.ProvenanceTag{
				origin:     .model_output
				data_class: .internal
				source_id:  'vla-prov'
				tenant_id:  world.tenant_id
			}
		}
	}
	// Consume actual visual frame pixel at [0, 0, 0, 0] so distinct frames yield distinct proposals.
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
		model_digest:  ai.digest_str('vla-model-1')
		action_name:   'move_joints'
		target_vector: p.last_target
		confidence:    0.95
		provenance:    ai.ProvenanceTag{
			origin:     .model_output
			data_class: .internal
			source_id:  'vla-prov'
			tenant_id:  world.tenant_id
		}
	}
}

fn make_test_model_ref() !models.ModelRef {
	d := ai.digest_str('vla-artifact-bytes')
	td := ai.digest_str('vla-tok')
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
		model_id:            'vla-test-model'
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

fn make_test_frames(px0 u8, px1 u8) !multimodal.InputBatch {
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
	b0 := [px0, 0, 0, px0, 0, 0, px0, 0, 0, px0, 0, 0]
	b1 := [px1, 0, 0, px1, 0, 0, px1, 0, 0, px1, 0, 0]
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

fn test_boundary_flags_and_zero_validation() ! {
	assert !allows_automatic_physical_execution()
	assert is_offline_evaluation_only()

	zero_batch := ObservationBatch{}
	if _ := zero_batch.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}

	zero_prov := VlaProviderRef{}
	if _ := zero_prov.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}
}

fn test_offline_eval_visual_frame_sensitivity_and_l2_oracle() ! {
	mut mref := make_test_model_ref()!
	defer {
		mref.destroy()
	}
	mut batch_frames := make_test_frames(10, 20)!
	defer {
		batch_frames.destroy()
	}
	mut instr := ai.new_owned_untrusted_text('pick up block', ai.ProvenanceTag{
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
	// Identical world contexts and instruction; only visual frames differ (10 vs 20).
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
	batch := ObservationBatch{
		batch_id:       'batch-1'
		model_ref:      mref
		frames:         &batch_frames
		timestamps_ns:  ts
		instruction:    instr
		world_contexts: wcs
		dataset_digest: ai.digest_str('ds-vla-1')
	}

	// Sample 0 proposal: [1.1, 2.0]. GT0: [1.4, 2.4] -> diff [0.3, 0.4] -> L2 = 0.5
	// Sample 1 proposal: [1.2, 2.0]. GT1: [1.2, 2.5] -> diff [0.0, 0.5] -> L2 = 0.5
	// Verify distinct proposals were produced from distinct visual frames:
	// if sample 1 had produced [1.1, 2.0], its L2 to GT1 would be sqrt(0.01 + 0.25) != 0.5.
	mut gt0 := [1.4, 2.4]
	mut gt1 := [1.2, 2.5]
	mut gt := [gt0, gt1]
	defer {
		unsafe {
			gt0.free()
			gt1.free()
			gt.free()
		}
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

	mut prov_state := TestVlaProvider{}
	defer {
		prov_state.destroy()
	}
	pref := VlaProviderRef{
		self:        voidptr(&prov_state)
		infer_fn:    vla_test_infer
		provider_id: 'test-vla'
		version:     '0.1.0'
	}

	ctx := bctx.background()
	rep := evaluate_offline(&ctx, &batch, gt, 5500, .monotonic_sensor, obs_limits, envelope,
		pref)!
	assert prov_state.calls == 2
	assert rep.samples_evaluated == 2
	assert rep.accepted_for_review == 2
	assert rep.rejected_count == 0
	assert math.abs(rep.mean_l2_error - 0.5) < 1e-12
	assert math.abs(rep.max_l2_error - 0.5) < 1e-12
	assert rep.proposals_untrusted
	assert !rep.physical_execution_performed

	// Mixed accepted/rejected when envelope max_delta_abs is 0.15 (sample 0 delta=0.10 accepted, sample 1 delta=0.20 rejected).
	tight_env := embodied.SafetyEnvelope{
		max_delta_abs:  0.15
		max_target_abs: 5.0
		min_confidence: 0.8
	}
	rep_tight := evaluate_offline(&ctx, &batch, gt, 5500, .monotonic_sensor, obs_limits,
		tight_env, pref)!
	assert rep_tight.accepted_for_review == 1
	assert rep_tight.rejected_count == 1
}

fn test_negative_cases_gt_mismatch_nan_canceled_provider_fail() ! {
	mut mref := make_test_model_ref()!
	defer {
		mref.destroy()
	}
	mut batch_frames := make_test_frames(10, 20)!
	defer {
		batch_frames.destroy()
	}
	mut instr := ai.new_owned_untrusted_text('move', ai.ProvenanceTag{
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
	wc := embodied.WorldContext{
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
	mut wcs := [wc, wc1]
	defer {
		unsafe {
			ts.free()
			wcs.free()
		}
	}
	batch := ObservationBatch{
		batch_id:       'batch-neg'
		model_ref:      mref
		frames:         &batch_frames
		timestamps_ns:  ts
		instruction:    instr
		world_contexts: wcs
		dataset_digest: ai.digest_str('ds-vla-neg')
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

	mut prov_state := TestVlaProvider{}
	defer {
		prov_state.destroy()
	}
	pref := VlaProviderRef{
		self:        voidptr(&prov_state)
		infer_fn:    vla_test_infer
		provider_id: 'test-vla'
		version:     '0.1.0'
	}

	mut ctx := bctx.background()
	defer {
		ctx.destroy()
	}

	// Ground truth length mismatch -> err_shape_mismatch
	mut short_row := [1.0, 2.0]
	mut short_gt := [short_row]
	defer {
		unsafe {
			short_row.free()
			short_gt.free()
		}
	}
	if _ := evaluate_offline(&ctx, &batch, short_gt, 5500, .monotonic_sensor, obs_limits,
		envelope, pref) {
		assert false
	} else {
		assert errors.code_of(err) == err_shape_mismatch
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}

	// NaN in ground_truth -> err_nan_or_inf
	mut nan_row0 := [math.nan(), 2.0]
	mut nan_row1 := [1.0, 2.0]
	mut nan_gt := [nan_row0, nan_row1]
	defer {
		unsafe {
			nan_row0.free()
			nan_row1.free()
			nan_gt.free()
		}
	}
	if _ := evaluate_offline(&ctx, &batch, nan_gt, 5500, .monotonic_sensor, obs_limits,
		envelope, pref) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}

	// Canceled context -> err_canceled
	mut ok_row0 := [1.1, 2.0]
	mut ok_row1 := [1.2, 2.0]
	mut ok_gt := [ok_row0, ok_row1]
	defer {
		unsafe {
			ok_row0.free()
			ok_row1.free()
			ok_gt.free()
		}
	}
	mut cctx, mut cancel := bctx.with_cancel_bounded(mut ctx, 4, 4)!
	defer {
		cancel.close()
		cctx.destroy()
	}
	cancel.cancel()
	if _ := evaluate_offline(&cctx, &batch, ok_gt, 5500, .monotonic_sensor, obs_limits,
		envelope, pref) {
		assert false
	} else {
		assert errors.code_of(err) == err_canceled
		assert errors.category_of(err) == .canceled
		errors.destroy_error(err)
	}

	// Provider failure -> err_provider_failed
	prov_state.fail = true
	if _ := evaluate_offline(&ctx, &batch, ok_gt, 5500, .monotonic_sensor, obs_limits,
		envelope, pref) {
		assert false
	} else {
		assert errors.code_of(err) == err_provider_failed
		assert errors.category_of(err) == .unavailable
		errors.destroy_error(err)
	}
	prov_state.fail = false

	// Provider bad target_vector dim -> err_shape_mismatch
	prov_state.bad_dim = true
	if _ := evaluate_offline(&ctx, &batch, ok_gt, 5500, .monotonic_sensor, obs_limits,
		envelope, pref) {
		assert false
	} else {
		assert errors.code_of(err) == err_shape_mismatch
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}
	prov_state.bad_dim = false

	// Unset expected_domain MUST fail closed BEFORE invoking provider.infer_fn.
	calls_before := prov_state.calls
	if _ := evaluate_offline(&ctx, &batch, ok_gt, 5500, .unset, obs_limits, envelope, pref) {
		assert false
	} else {
		assert errors.code_of(err) == embodied.err_invalid_config
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}
	assert prov_state.calls == calls_before
}
