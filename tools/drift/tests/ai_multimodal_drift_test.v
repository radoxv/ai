module main

import ai
import ai.multimodal
import app.media
import base.errors
import drift_v
import math
import x.json2

fn make_mm_limits() multimodal.MediaLimits {
	return multimodal.MediaLimits{
		max_compressed_bytes:  1024 * 1024
		max_decoded_bytes:     4 * 1024 * 1024
		max_expansion_ratio:   100
		max_width:             256
		max_height:            256
		max_batch_items:       4
		max_audio_duration_ms: 5000
	}
}

fn make_mm_prov() ai.ProvenanceTag {
	return ai.ProvenanceTag{
		origin:     .physical_sensor
		data_class: .internal
		source_id:  'cam-0'
		tenant_id:  'tenant-1'
	}
}

fn run_ai_multimodal_case(mut ctx drift_v.DriftContext, case_id string) ! {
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
		'mm_zero_transform' {
			t := multimodal.TransformSpec{}
			if _ := t.validate() {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'mm_decompression_bomb' {
			if _ := multimodal.check_decompression_bomb(10, 1001, make_mm_limits()) {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'mm_prepare_image_batch' {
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
			px := [u8(1), 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
			defer {
				unsafe { px.free() }
			}
			mut f1 := media.new_frame(spec, 1, 10, px)!
			defer {
				f1.destroy()
			}
			mut f2 := media.new_frame(spec, 2, 10, px)!
			defer {
				f2.destroy()
			}
			frames := [&f1, &f2]
			defer {
				unsafe { frames.free() }
			}
			ts := [i64(100000), i64(100500)]
			defer {
				unsafe { ts.free() }
			}
			cbytes := [u64(12), u64(12)]
			defer {
				unsafe { cbytes.free() }
			}
			tr := multimodal.TransformSpec{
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
			mut batch := multimodal.prepare_image_batch(frames, ts, cbytes, tr, make_mm_limits(),
				make_mm_prov())!
			defer {
				batch.destroy()
			}
			int_out = batch.batch_size()
			int_sec = batch.timestamp_at(1)!
			bool_out = ai.is_untrusted(batch.provenance.origin)
		}
		'mm_audio_nan_rejected' {
			aspec := media.AudioSpec{
				sample_rate: 16000
				channels:    1
				format:      .pcm_f32
				max_samples: 100000
			}
			samples := [f32(0.1), f32(math.nan())]
			defer {
				unsafe { samples.free() }
			}
			if _ := multimodal.prepare_audio_window(aspec, samples, 0, 64, make_mm_limits(),
				make_mm_prov()) {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'mm_audio_duration_limit' {
			aspec := media.AudioSpec{
				sample_rate: 16000
				channels:    1
				format:      .pcm_f32
				max_samples: 100000
			}
			mut samples := []f32{len: 100000, cap: 100000}
			defer {
				unsafe { samples.free() }
			}
			if _ := multimodal.prepare_audio_window(aspec, samples, 0, 400000, make_mm_limits(),
				make_mm_prov()) {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'mm_audio_valid' {
			aspec := media.AudioSpec{
				sample_rate: 16000
				channels:    1
				format:      .pcm_f32
				max_samples: 100000
			}
			mut samples := []f32{len: 160, cap: 160, init: f32(0.25)}
			defer {
				unsafe { samples.free() }
			}
			mut win := multimodal.prepare_audio_window(aspec, samples, 0, 640, make_mm_limits(),
				make_mm_prov())!
			defer {
				win.destroy()
			}
			int_out = win.sample_count()
			bool_out = ai.is_untrusted(win.provenance.origin)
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

fn test_ai_multimodal_contract() ! {
	cases := [
		'zero-transform-spec-fails-closed',
		'decompression-bomb-expansion-ratio-rejected',
		'image-batch-prepares-nchw-and-preserves-timestamps',
		'nan-audio-sample-rejected',
		'audio-duration-exceeding-limit-rejected',
		'valid-audio-window-preserves-untrusted-provenance',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'ai-multimodal'
		test:     'tools.drift.tests.ai_multimodal_drift_test#test_ai_multimodal_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_ai_multimodal_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
}
