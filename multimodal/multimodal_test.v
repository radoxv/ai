module multimodal

import ai
import app.media
import base.errors
import math

fn make_test_limits() MediaLimits {
	return MediaLimits{
		max_compressed_bytes:  1024 * 1024
		max_decoded_bytes:     4 * 1024 * 1024
		max_expansion_ratio:   100
		max_width:             256
		max_height:            256
		max_batch_items:       4
		max_audio_duration_ms: 5000
	}
}

fn make_test_transform(mode ResizeMode) TransformSpec {
	return TransformSpec{
		version:            1
		target_width:       2
		target_height:      2
		resize_mode:        mode
		normalize:          NormalizeParams{
			mean:  [0.0, 0.0, 0.0]!
			std:   [1.0, 1.0, 1.0]!
			scale: 1.0
		}
		target_sample_rate: 16000
		max_audio_frames:   16000
	}
}

fn make_untrusted_prov() ai.ProvenanceTag {
	return ai.ProvenanceTag{
		origin:     .physical_sensor
		data_class: .internal
		source_id:  'cam-0'
		tenant_id:  'tenant-1'
	}
}

fn test_validation_and_decompression_bomb() ! {
	zero_t := TransformSpec{}
	if _ := zero_t.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}

	nan_norm := NormalizeParams{
		mean:  [math.nan(), 0.0, 0.0]!
		std:   [1.0, 1.0, 1.0]!
		scale: 1.0
	}
	if _ := nan_norm.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}

	limits := make_test_limits()
	check_decompression_bomb(100, 10000, limits)!
	if _ := check_decompression_bomb(10, 1001, limits) {
		assert false
	} else {
		assert errors.code_of(err) == err_decompression_bomb
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}
}

fn test_prepare_image_batch_nchw_and_timestamps() ! {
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
	px1 := [u8(10), 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120]
	defer {
		unsafe { px1.free() }
	}
	px2 := [u8(1), 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
	defer {
		unsafe { px2.free() }
	}
	mut f1 := media.new_frame(spec, 1, 10, px1)!
	defer {
		f1.destroy()
	}
	mut f2 := media.new_frame(spec, 2, 10, px2)!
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

	mut batch := prepare_image_batch(frames, ts, cbytes, make_test_transform(.nearest),
		make_test_limits(), make_untrusted_prov())!
	defer {
		batch.destroy()
		batch.destroy()
	}
	assert batch.is_valid()
	assert batch.batch_size() == 2
	assert batch.timestamp_at(0)! == 100000
	assert batch.timestamp_at(1)! == 100500
	assert ai.is_untrusted(batch.provenance.origin)
	tv := batch.tensor_view()!
	assert tv.shape().dim(0)! == 2
	assert tv.shape().dim(1)! == 3
	assert tv.shape().dim(2)! == 2
	assert tv.shape().dim(3)! == 2
	idx0 := [0, 0, 0, 0]
	idx1 := [0, 1, 0, 0]
	idx2 := [0, 2, 0, 0]
	idx3 := [1, 2, 1, 1]
	defer {
		unsafe {
			idx0.free()
			idx1.free()
			idx2.free()
			idx3.free()
		}
	}
	assert tv.at(idx0)! == 10.0
	assert tv.at(idx1)! == 20.0
	assert tv.at(idx2)! == 30.0
	assert tv.at(idx3)! == 12.0

	// Also test bilinear and letterbox resize modes.
	mut b_bil := prepare_image_batch(frames, ts, cbytes, make_test_transform(.bilinear),
		make_test_limits(), make_untrusted_prov())!
	defer {
		b_bil.destroy()
	}
	assert b_bil.is_valid()

	mut b_let := prepare_image_batch(frames, ts, cbytes, make_test_transform(.letterbox),
		make_test_limits(), make_untrusted_prov())!
	defer {
		b_let.destroy()
	}
	assert b_let.is_valid()
}

fn test_prepare_audio_window_and_rejections() ! {
	spec := media.AudioSpec{
		sample_rate: 16000
		channels:    1
		format:      .pcm_f32
		max_samples: 100000
	}
	limits := make_test_limits()
	prov := make_untrusted_prov()

	// NaN rejected.
	bad_nan := [f32(0.1), f32(math.nan())]
	defer {
		unsafe { bad_nan.free() }
	}
	if _ := prepare_audio_window(spec, bad_nan, 0, 64, limits, prov) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}

	// Duration exceeding limit rejected (100000 samples at 16000 Hz = 6250ms > 5000ms).
	mut long_samples := []f32{len: 100000, cap: 100000}
	defer {
		unsafe { long_samples.free() }
	}
	if _ := prepare_audio_window(spec, long_samples, 0, 400000, limits, prov) {
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		assert errors.category_of(err) == .limit_exceeded
		errors.destroy_error(err)
	}

	// Valid audio window.
	mut ok_samples := []f32{len: 160, cap: 160, init: f32(0.25)}
	defer {
		unsafe { ok_samples.free() }
	}
	mut win := prepare_audio_window(spec, ok_samples, 42000, 640, limits, prov)!
	defer {
		win.destroy()
		win.destroy()
	}
	assert win.is_valid()
	assert win.sample_count() == 160
	assert win.samples_view().len == 160
	assert win.duration_ns == 10_000_000
	assert ai.is_untrusted(win.provenance.origin)
}

fn test_wide_shallow_frame_resize_no_overflow() ! {
	w := 50000
	stride := w * 3
	spec := media.FrameSpec{
		width:           u32(w)
		height:          1
		format:          .rgb24
		color_space:     .linear_srgb
		stride_bytes:    u32(stride)
		time_base:       media.TimeBase{
			num: 1
			den: 1000
		}
		max_frame_bytes: u32(stride)
	}
	mut px := []u8{len: stride, cap: stride}
	defer {
		unsafe { px.free() }
	}
	// Mark sampled positions: x = 0, 12500, 25000, 37500.
	px[0] = 11
	px[1] = 22
	px[2] = 33
	p1 := 12500 * 3
	px[p1] = 41
	px[p1 + 1] = 42
	px[p1 + 2] = 43
	p2 := 25000 * 3
	px[p2] = 71
	px[p2 + 1] = 72
	px[p2 + 2] = 73
	p3 := 37500 * 3
	px[p3] = 101
	px[p3 + 1] = 102
	px[p3 + 2] = 103

	mut f := media.new_frame(spec, 1, 10, px)!
	defer {
		f.destroy()
	}
	frames := [&f]
	defer {
		unsafe { frames.free() }
	}
	ts := [i64(500)]
	defer {
		unsafe { ts.free() }
	}
	cbytes := [u64(stride)]
	defer {
		unsafe { cbytes.free() }
	}
	limits := MediaLimits{
		max_compressed_bytes:  u64(stride)
		max_decoded_bytes:     u64(stride)
		max_expansion_ratio:   10
		max_width:             w
		max_height:            16
		max_batch_items:       2
		max_audio_duration_ms: 5000
	}
	tr := TransformSpec{
		version:            1
		target_width:       4
		target_height:      1
		resize_mode:        .nearest
		normalize:          NormalizeParams{
			mean:  [0.0, 0.0, 0.0]!
			std:   [1.0, 1.0, 1.0]!
			scale: 1.0
		}
		target_sample_rate: 16000
		max_audio_frames:   16000
	}
	mut batch := prepare_image_batch(frames, ts, cbytes, tr, limits, make_untrusted_prov())!
	defer {
		batch.destroy()
	}
	tv := batch.tensor_view()!
	idx0 := [0, 0, 0, 0]
	idx1 := [0, 0, 0, 1]
	idx2 := [0, 0, 0, 2]
	idx3 := [0, 0, 0, 3]
	defer {
		unsafe {
			idx0.free()
			idx1.free()
			idx2.free()
			idx3.free()
		}
	}
	assert tv.at(idx0)! == 11.0
	assert tv.at(idx1)! == 41.0
	assert tv.at(idx2)! == 71.0
	assert tv.at(idx3)! == 101.0

	tr_lb := TransformSpec{
		version:            1
		target_width:       4
		target_height:      1
		resize_mode:        .letterbox
		normalize:          tr.normalize
		target_sample_rate: 16000
		max_audio_frames:   16000
	}
	mut batch_lb := prepare_image_batch(frames, ts, cbytes, tr_lb, limits, make_untrusted_prov())!
	defer {
		batch_lb.destroy()
	}
	tv_lb := batch_lb.tensor_view()!
	assert tv_lb.at(idx0)! == 0.0
	assert tv_lb.at(idx3)! == 0.0
}

fn test_normalize_overflow_and_audio_duration_truncation_fail_closed() ! {
	// 1. Extreme finite std (1e-308) with nonzero pixel produces Inf -> MUST fail closed with err_nan_or_inf.
	mut pix := [u8(255), 0, 0]
	defer {
		unsafe { pix.free() }
	}
	mut f := media.new_frame(media.FrameSpec{
		width:           1
		height:          1
		format:          .rgb24
		color_space:     .linear_srgb
		stride_bytes:    3
		time_base:       media.TimeBase{
			num: 1
			den: 1000
		}
		max_frame_bytes: 3
	}, 0, 100, pix)!
	defer {
		f.destroy()
	}
	frames := [&f]
	defer {
		unsafe { frames.free() }
	}
	ts := [i64(100)]
	defer {
		unsafe { ts.free() }
	}
	cbytes := [u64(3)]
	defer {
		unsafe { cbytes.free() }
	}
	limits := MediaLimits{
		max_compressed_bytes:  1024
		max_decoded_bytes:     4096
		max_expansion_ratio:   10
		max_width:             16
		max_height:            16
		max_batch_items:       4
		max_audio_duration_ms: 1
	}
	tr_ovf := TransformSpec{
		version:            1
		target_width:       1
		target_height:      1
		resize_mode:        .nearest
		normalize:          NormalizeParams{
			mean:  [0.0, 0.0, 0.0]!
			std:   [1e-308, 1.0, 1.0]!
			scale: 1.0
		}
		target_sample_rate: 48000
		max_audio_frames:   48000
	}
	if mut bad_batch := prepare_image_batch(frames, ts, cbytes, tr_ovf, limits, make_untrusted_prov()) {
		bad_batch.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}

	// 2. Audio duration 95 frames @ 48000 Hz = 1.979 ms > max_audio_duration_ms (1 ms)
	//    MUST NOT pass via integer truncation (95 * 1000 / 48000 == 1).
	spec := media.AudioSpec{
		sample_rate: 48000
		channels:    1
		format:      .pcm_f32
		max_samples: 1024
	}
	mut samples := []f32{len: 95, cap: 95, init: f32(0.1)}
	defer {
		unsafe { samples.free() }
	}
	if mut bad_audio := prepare_audio_window(spec, samples, 0, u64(samples.len * 4), limits,
		make_untrusted_prov()) {
		bad_audio.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		assert errors.category_of(err) == .limit_exceeded
		errors.destroy_error(err)
	}

	// Exact boundary: 48 frames @ 48000 Hz = exactly 1.000 ms <= max_audio_duration_ms (1 ms) succeeds.
	mut exact_samples := []f32{len: 48, cap: 48, init: f32(0.1)}
	defer {
		unsafe { exact_samples.free() }
	}
	mut ok_audio := prepare_audio_window(spec, exact_samples, 0, u64(exact_samples.len * 4),
		limits, make_untrusted_prov())!
	defer {
		ok_audio.destroy()
	}
	assert ok_audio.sample_count() == 48
}
