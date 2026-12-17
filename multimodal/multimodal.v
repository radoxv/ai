// Module multimodal implements decompression-bomb-bounded, versioned image and
// audio preprocessing over app.media and tensor while preserving timestamps
// and untrusted provenance metadata.
module multimodal

import ai
import app.media
import base.errors
import math
import memory
import tensor

// Local stable error codes for module ai.multimodal (150500..150599).
pub const err_invalid_config = 150501
pub const err_uninitialized = 150502
pub const err_invalid_input = 150503
pub const err_decompression_bomb = 150504
pub const err_limit_exceeded = 150505
pub const err_unsupported_format = 150506
pub const err_nan_or_inf = 150507
pub const err_out_of_bounds = 150508
pub const err_overflow = 150509
pub const err_not_implemented = 150599

// Modality classifies multimodal input streams. Zero value .unset fails closed.
pub enum Modality {
	unset
	image
	audio
	video
	document_page
}

// ResizeMode selects deterministic image spatial resizing. Zero value .unset fails closed.
pub enum ResizeMode {
	unset
	nearest
	bilinear
	letterbox
}

// NormalizeParams defines per-channel scale, mean, and standard deviation normalization.
pub struct NormalizeParams {
pub:
	mean  [3]f64
	std   [3]f64
	scale f64
}

// TransformSpec defines a versioned multimodal preprocessing pipeline.
pub struct TransformSpec {
pub:
	version            u32
	target_width       int
	target_height      int
	resize_mode        ResizeMode
	normalize          NormalizeParams
	target_sample_rate int
	max_audio_frames   int
}

// MediaLimits defines hard ceilings guarding against oversized media and decompression bombs.
pub struct MediaLimits {
pub:
	max_compressed_bytes  u64
	max_decoded_bytes     u64
	max_expansion_ratio   u32
	max_width             int
	max_height            int
	max_batch_items       int
	max_audio_duration_ms u64
}

// AudioWindow holds a bounded, validated PCM audio slice with timestamp and untrusted provenance.
pub struct AudioWindow {
pub:
	spec        media.AudioSpec
	pts_ns      i64
	duration_ns i64
	provenance  ai.ProvenanceTag
mut:
	initialized bool
	samples     []f32
}

// InputBatch owns a preprocessed NCHW f64 tensor batch together with preserved metadata.
pub struct InputBatch {
pub:
	modality          Modality
	transform_version u32
	provenance        ai.ProvenanceTag
mut:
	initialized   bool
	data          tensor.Tensor[f64]
	timestamps_ns []i64
	src_widths    []int
	src_heights   []int
}

fn clone_str_owned(s string) string {
	return if s == '' { '' } else { s.clone() }
}

fn free_str_owned(s string) {
	if s != '' {
		unsafe { s.free() }
	}
}

fn is_finite_f64(v f64) bool {
	return !math.is_nan(v) && !math.is_inf(v, 0)
}

// validate verifies finite NormalizeParams and strictly positive std and scale.
pub fn (n NormalizeParams) validate() ! {
	if !is_finite_f64(n.scale) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'normalize scale must be finite')
	}
	if n.scale <= 0.0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'normalize scale must be positive')
	}
	for c := 0; c < 3; c++ {
		if !is_finite_f64(n.mean[c]) || !is_finite_f64(n.std[c]) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'normalize mean and std must be finite')
		}
		if n.std[c] <= 0.0 {
			return errors.new_literal(err_invalid_config, .invalid_input, 'normalize std must be positive')
		}
	}
}

// validate verifies TransformSpec version, dimensions, resize mode, and normalization.
pub fn (t TransformSpec) validate() ! {
	if t.version == 0 || t.target_width <= 0 || t.target_height <= 0 || t.resize_mode == .unset
		|| t.target_sample_rate <= 0 || t.max_audio_frames <= 0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid transform spec')
	}
	t.normalize.validate()!
}

// validate verifies positive MediaLimits ceilings.
pub fn (l MediaLimits) validate() ! {
	if l.max_compressed_bytes == 0 || l.max_decoded_bytes == 0 || l.max_expansion_ratio == 0
		|| l.max_width <= 0 || l.max_height <= 0 || l.max_batch_items <= 0
		|| l.max_audio_duration_ms == 0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'media limits must be positive')
	}
}

// check_decompression_bomb rejects compressed/decoded sizes or expansion ratios exceeding limits.
pub fn check_decompression_bomb(compressed_bytes u64, decoded_bytes u64, limits MediaLimits) ! {
	limits.validate()!
	if compressed_bytes == 0 || decoded_bytes == 0 {
		return errors.new_literal(err_invalid_input, .invalid_input, 'compressed and decoded bytes must be positive')
	}
	if compressed_bytes > limits.max_compressed_bytes || decoded_bytes > limits.max_decoded_bytes {
		return errors.new_literal(err_decompression_bomb, .invalid_input, 'media byte size exceeds limits')
	}
	max_allowed := memory.checked_mul_u64(compressed_bytes, u64(limits.max_expansion_ratio)) or {
		errors.destroy_error(err)
		max_u64
	}
	if decoded_bytes > max_allowed {
		return errors.new_literal(err_decompression_bomb, .invalid_input, 'decompression expansion ratio exceeded')
	}
}

// is_valid reports whether AudioWindow is initialized.
pub fn (w &AudioWindow) is_valid() bool {
	return w.initialized
}

// sample_count returns the total number of f32 PCM samples stored in AudioWindow.
pub fn (w &AudioWindow) sample_count() int {
	return w.samples.len
}

// samples_view returns a read-only slice view over AudioWindow samples.
pub fn (w &AudioWindow) samples_view() []f32 {
	return w.samples
}

// destroy releases AudioWindow sample storage idempotently under -gc none.
pub fn (mut w AudioWindow) destroy() {
	if !w.initialized {
		return
	}
	w.initialized = false
	if w.samples.cap > 0 {
		unsafe { w.samples.free() }
	}
	free_str_owned(w.provenance.source_id)
	free_str_owned(w.provenance.tenant_id)
	w.samples = []f32{}
}

// is_valid reports whether InputBatch is initialized.
pub fn (b &InputBatch) is_valid() bool {
	return b.initialized
}

// batch_size returns the number of items in InputBatch.
pub fn (b &InputBatch) batch_size() int {
	return b.timestamps_ns.len
}

// tensor_view returns a borrowed TensorView over the preprocessed NCHW tensor.
pub fn (b &InputBatch) tensor_view() !tensor.TensorView[f64] {
	if !b.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized input batch')
	}
	return b.data.as_view()!
}

// timestamp_at returns the preserved timestamp (ns) for batch item index.
pub fn (b &InputBatch) timestamp_at(index int) !i64 {
	if !b.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized input batch')
	}
	if index < 0 || index >= b.timestamps_ns.len {
		return errors.new_literal(err_out_of_bounds, .invalid_input, 'timestamp index out of bounds')
	}
	return b.timestamps_ns[index]
}

// destroy releases InputBatch tensor and metadata allocations idempotently under -gc none.
pub fn (mut b InputBatch) destroy() {
	if !b.initialized {
		return
	}
	b.initialized = false
	b.data.destroy()
	if b.timestamps_ns.cap > 0 {
		unsafe { b.timestamps_ns.free() }
	}
	if b.src_widths.cap > 0 {
		unsafe { b.src_widths.free() }
	}
	if b.src_heights.cap > 0 {
		unsafe { b.src_heights.free() }
	}
	free_str_owned(b.provenance.source_id)
	free_str_owned(b.provenance.tenant_id)
	b.timestamps_ns = []i64{}
	b.src_widths = []int{}
	b.src_heights = []int{}
}

fn read_channel_pixel(data []u8, stride int, bpp int, x int, y int, c int) f64 {
	return f64(data[y * stride + x * bpp + c])
}

fn sample_pixel(data []u8, src_w int, src_h int, stride int, bpp int, dst_w int, dst_h int, dx int, dy int, c int, mode ResizeMode) f64 {
	match mode {
		.nearest {
			mut sx := int((i64(dx) * i64(src_w)) / i64(dst_w))
			mut sy := int((i64(dy) * i64(src_h)) / i64(dst_h))
			if sx < 0 {
				sx = 0
			} else if sx >= src_w {
				sx = src_w - 1
			}
			if sy < 0 {
				sy = 0
			} else if sy >= src_h {
				sy = src_h - 1
			}
			return read_channel_pixel(data, stride, bpp, sx, sy, c)
		}
		.bilinear {
			fx := (f64(dx) + 0.5) * f64(src_w) / f64(dst_w) - 0.5
			fy := (f64(dy) + 0.5) * f64(src_h) / f64(dst_h) - 0.5
			x0 := int(math.floor(fx))
			y0 := int(math.floor(fy))
			wx := fx - f64(x0)
			wy := fy - f64(y0)
			cx0 := if x0 < 0 {
				0
			} else if x0 >= src_w {
				src_w - 1
			} else {
				x0
			}
			cx1 := if x0 + 1 < 0 {
				0
			} else if x0 + 1 >= src_w {
				src_w - 1
			} else {
				x0 + 1
			}
			cy0 := if y0 < 0 {
				0
			} else if y0 >= src_h {
				src_h - 1
			} else {
				y0
			}
			cy1 := if y0 + 1 < 0 {
				0
			} else if y0 + 1 >= src_h {
				src_h - 1
			} else {
				y0 + 1
			}
			p00 := read_channel_pixel(data, stride, bpp, cx0, cy0, c)
			p10 := read_channel_pixel(data, stride, bpp, cx1, cy0, c)
			p01 := read_channel_pixel(data, stride, bpp, cx0, cy1, c)
			p11 := read_channel_pixel(data, stride, bpp, cx1, cy1, c)
			top := p00 * (1.0 - wx) + p10 * wx
			bot := p01 * (1.0 - wx) + p11 * wx
			return top * (1.0 - wy) + bot * wy
		}
		.letterbox {
			scale_x := f64(dst_w) / f64(src_w)
			scale_y := f64(dst_h) / f64(src_h)
			s := if scale_x < scale_y { scale_x } else { scale_y }
			new_w := int(math.round(f64(src_w) * s))
			new_h := int(math.round(f64(src_h) * s))
			pad_x := (dst_w - new_w) / 2
			pad_y := (dst_h - new_h) / 2
			if dx < pad_x || dx >= pad_x + new_w || dy < pad_y || dy >= pad_y + new_h || new_w <= 0
				|| new_h <= 0 {
				return 0.0
			}
			mut sx := int((i64(dx - pad_x) * i64(src_w)) / i64(new_w))
			mut sy := int((i64(dy - pad_y) * i64(src_h)) / i64(new_h))
			if sx < 0 {
				sx = 0
			} else if sx >= src_w {
				sx = src_w - 1
			}
			if sy < 0 {
				sy = 0
			} else if sy >= src_h {
				sy = src_h - 1
			}
			return read_channel_pixel(data, stride, bpp, sx, sy, c)
		}
		.unset {
			return 0.0
		}
	}
}

// prepare_image_batch validates frames against limits and produces a normalized NCHW InputBatch preserving provenance.
pub fn prepare_image_batch(frames []&media.Frame, timestamps_ns []i64, compressed_bytes []u64, transform TransformSpec, limits MediaLimits, provenance ai.ProvenanceTag) !InputBatch {
	transform.validate()!
	limits.validate()!
	provenance.validate() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_input, .invalid_input, 'invalid provenance tag')
	}
	if !ai.is_untrusted(provenance.origin) {
		return errors.new_literal(err_invalid_input, .invalid_input, 'multimodal input must carry untrusted origin')
	}
	if frames.len == 0 || timestamps_ns.len != frames.len
		|| compressed_bytes.len != frames.len {
		return errors.new_literal(err_invalid_input, .invalid_input, 'invalid batch input lengths')
	}
	if frames.len > limits.max_batch_items {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'batch size exceeds max_batch_items')
	}
	for i := 0; i < frames.len; i++ {
		f := frames[i]
		if f == unsafe { nil } || !f.is_valid() {
			return errors.new_literal(err_invalid_input, .invalid_input, 'invalid frame in batch')
		}
		if int(f.spec.width) > limits.max_width || int(f.spec.height) > limits.max_height {
			return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'frame dimensions exceed limits')
		}
		if f.spec.format != .rgb24 && f.spec.format != .rgba32 {
			return errors.new_literal(err_unsupported_format, .invalid_input, 'unsupported pixel format')
		}
		check_decompression_bomb(compressed_bytes[i], u64(f.byte_len()), limits)!
	}

	shape := tensor.shape_4d(i64(frames.len), 3, i64(transform.target_height), i64(transform.target_width))!
	mut t := tensor.zeros[f64](shape, .row_major)!
	mut ok := false
	defer {
		if !ok {
			t.destroy()
		}
	}
	mut mv := t.as_memory_mut_view()!
	dst_w := transform.target_width
	dst_h := transform.target_height
	plane_stride := dst_h * dst_w
	batch_stride := 3 * plane_stride

	mut ts_copy := []i64{cap: frames.len}
	unsafe { ts_copy.flags.set(.noslices) }
	mut w_copy := []int{cap: frames.len}
	unsafe { w_copy.flags.set(.noslices) }
	mut h_copy := []int{cap: frames.len}
	unsafe { h_copy.flags.set(.noslices) }
	defer {
		if !ok {
			unsafe {
				ts_copy.free()
				w_copy.free()
				h_copy.free()
			}
		}
	}

	for b := 0; b < frames.len; b++ {
		f := frames[b]
		src_w := int(f.spec.width)
		src_h := int(f.spec.height)
		stride := int(f.spec.stride_bytes)
		bpp := if f.spec.format == .rgba32 { 4 } else { 3 }
		data := f.data_view()
		ts_copy << timestamps_ns[b]
		w_copy << src_w
		h_copy << src_h
		for c := 0; c < 3; c++ {
			mean_c := transform.normalize.mean[c]
			std_c := transform.normalize.std[c]
			scale := transform.normalize.scale
			base_idx := b * batch_stride + c * plane_stride
			for dy := 0; dy < dst_h; dy++ {
				row_idx := base_idx + dy * dst_w
				for dx := 0; dx < dst_w; dx++ {
					px := sample_pixel(data, src_w, src_h, stride, bpp, dst_w, dst_h,
						dx, dy, c, transform.resize_mode)
					val := (px * scale - mean_c) / std_c
					if !is_finite_f64(val) {
						return errors.new_literal(err_nan_or_inf, .invalid_input, 'normalized pixel value overflowed to non-finite')
					}
					mv.set(row_idx + dx, val)!
				}
			}
		}
	}

	ok = true
	return InputBatch{
		modality:          .image
		transform_version: transform.version
		provenance:        ai.ProvenanceTag{
			origin:         provenance.origin
			data_class:     provenance.data_class
			source_id:      clone_str_owned(provenance.source_id)
			tenant_id:      clone_str_owned(provenance.tenant_id)
			content_digest: provenance.content_digest
		}
		initialized:       true
		data:              t
		timestamps_ns:     ts_copy
		src_widths:        w_copy
		src_heights:       h_copy
	}
}

// prepare_audio_window validates PCM samples, duration, and compression ratio into an AudioWindow preserving provenance.
pub fn prepare_audio_window(spec media.AudioSpec, samples []f32, pts_ns i64, compressed_bytes u64, limits MediaLimits, provenance ai.ProvenanceTag) !AudioWindow {
	spec.validate() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid audio spec')
	}
	limits.validate()!
	provenance.validate() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_input, .invalid_input, 'invalid provenance tag')
	}
	if !ai.is_untrusted(provenance.origin) {
		return errors.new_literal(err_invalid_input, .invalid_input, 'audio input must carry untrusted origin')
	}
	if samples.len == 0 || samples.len % int(spec.channels) != 0 {
		return errors.new_literal(err_invalid_input, .invalid_input, 'audio sample count must be non-empty and divisible by channels')
	}
	for s in samples {
		if math.is_nan(f64(s)) || math.is_inf(f64(s), 0) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite audio sample')
		}
	}
	frame_count := u64(samples.len / int(spec.channels))
	sr := u64(spec.sample_rate)
	// Exact duration bound without integer truncation: frame_count * 1000 <= max_audio_duration_ms * sr.
	max_frames_quot := memory.checked_mul_u64(limits.max_audio_duration_ms / 1000, sr) or {
		errors.destroy_error(err)
		max_u64
	}
	max_frames_rem := ((limits.max_audio_duration_ms % 1000) * sr) / 1000
	max_frames_allowed := memory.checked_add_u64(max_frames_quot, max_frames_rem) or {
		errors.destroy_error(err)
		max_u64
	}
	if frame_count > max_frames_allowed {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'audio duration exceeds max_audio_duration_ms')
	}
	ns_quot := memory.checked_mul_u64(frame_count / sr, u64(1_000_000_000)) or {
		errors.destroy_error(err)
		return errors.new_literal(err_overflow, .invalid_input, 'audio duration_ns overflow')
	}
	ns_rem := ((frame_count % sr) * u64(1_000_000_000)) / sr
	duration_ns_u64 := memory.checked_add_u64(ns_quot, ns_rem) or {
		errors.destroy_error(err)
		return errors.new_literal(err_overflow, .invalid_input, 'audio duration_ns overflow')
	}
	if duration_ns_u64 > u64(max_i64) {
		return errors.new_literal(err_overflow, .invalid_input, 'audio duration_ns exceeds i64')
	}
	duration_ns := i64(duration_ns_u64)
	check_decompression_bomb(compressed_bytes, u64(samples.len) * 4, limits)!

	mut owned := []f32{len: samples.len, cap: samples.len}
	unsafe { owned.flags.set(.noslices) }
	if samples.len > 0 {
		unsafe { vmemcpy(owned.data, samples.data, samples.len * int(sizeof(f32))) }
	}
	return AudioWindow{
		spec:        spec
		pts_ns:      pts_ns
		duration_ns: duration_ns
		provenance:  ai.ProvenanceTag{
			origin:         provenance.origin
			data_class:     provenance.data_class
			source_id:      clone_str_owned(provenance.source_id)
			tenant_id:      clone_str_owned(provenance.tenant_id)
			content_digest: provenance.content_digest
		}
		initialized: true
		samples:     owned
	}
}
