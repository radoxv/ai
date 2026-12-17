// Module tiny implements MCU/TinyML quantized inference profiles and bounded
// static-memory arenas over embedded.staticmem and tensor.quantized with
// explicit RAM/flash/energy reporting and zero desktop tensor compatibility.
module tiny

import ai
import base.errors
import embedded.staticmem
import inspect
import math
import memory
import tensor.quantized

// Local stable error codes for module ai.tiny (151900..151999).
pub const err_invalid_config = 151901
pub const err_uninitialized = 151902
pub const err_invalid_input = 151903
pub const err_unsupported_op = 151904
pub const err_arena_exhausted = 151905
pub const err_region_permission = 151906
pub const err_shape_mismatch = 151907
pub const err_buffer_too_small = 151908
pub const err_overflow = 151909
pub const err_not_implemented = 151999

// TinyOpKind enumerates MCU-supported quantized kernel operations.
// Zero value .unset fails closed.
pub enum TinyOpKind {
	unset
	dense_i8
	relu_i8
	quantize_f32_to_i8
	dequantize_i8_to_f32
}

// FallbackPolicy declares behavior when a TinyML target cannot run a model locally.
// Zero value .unset fails closed.
pub enum FallbackPolicy {
	unset
	fail_closed
	offload_to_edge
	safe_default_output
}

// ModelProfile declares supported MCU ops, quantization scheme, RAM/flash budgets, and fallback.
pub struct ModelProfile {
pub:
	model_id              string
	version               string
	model_digest          inspect.Digest
	supported_ops         []TinyOpKind
	quant_scheme          quantized.QuantScheme
	required_arena_bytes  u64
	flash_footprint_bytes u64
	max_input_len         int
	max_output_len        int
	energy_uj_per_mac     f64
	fallback              FallbackPolicy
}

// TensorArena is a bounded static-memory bump allocator validated against an embedded.staticmem.MemoryRegion.
pub struct TensorArena {
mut:
	initialized bool
	region      staticmem.MemoryRegion
	alignment   u64
	used_bytes  u64
	peak_bytes  u64
	backing     []u8
}

// TinyReport summarizes peak RAM, arena capacity, flash footprint, energy, and fallback status.
pub struct TinyReport {
pub:
	peak_ram_bytes        u64
	arena_capacity_bytes  u64
	flash_footprint_bytes u64
	estimated_energy_uj   f64
	ops_executed          int
	fallback_triggered    bool
	is_measured           bool
}

// TinyRuntime executes quantized i8 dense/ReLU inference inside a bounded TensorArena.
pub struct TinyRuntime {
mut:
	initialized bool
	profile     ModelProfile
	arena       TensorArena
	weights_i8  []i8
	biases_i32  []i32
	input_len   int
	output_len  int
	shift_bits  u8
	apply_relu  bool
}

const max_static_arena_bytes = u64(64 * 1024 * 1024)

fn clone_str_owned(s string) string {
	return if s == '' { '' } else { s.clone() }
}

fn free_str_owned(s string) {
	if s != '' {
		unsafe { s.free() }
	}
}

fn clone_ops_owned(src []TinyOpKind) []TinyOpKind {
	if src.len == 0 {
		return []TinyOpKind{}
	}
	mut out := []TinyOpKind{len: src.len, cap: src.len}
	for i := 0; i < src.len; i++ {
		out[i] = src[i]
	}
	return out
}

fn clone_i8_owned(src []i8) []i8 {
	if src.len == 0 {
		return []i8{}
	}
	mut out := []i8{len: src.len, cap: src.len}
	for i := 0; i < src.len; i++ {
		out[i] = src[i]
	}
	return out
}

fn clone_i32_owned(src []i32) []i32 {
	if src.len == 0 {
		return []i32{}
	}
	mut out := []i32{len: src.len, cap: src.len}
	for i := 0; i < src.len; i++ {
		out[i] = src[i]
	}
	return out
}

// is_desktop_tensor_compatible reports false: MCU static arenas make no desktop tensor compatibility claim.
pub fn is_desktop_tensor_compatible() bool {
	return false
}

// uses_dynamic_heap_during_eval reports false: evaluate_i8_into operates within the static TensorArena.
pub fn uses_dynamic_heap_during_eval() bool {
	return false
}

// validate checks ModelProfile identity, digest, supported ops, quantization scheme, and ceilings.
pub fn (p ModelProfile) validate() ! {
	if !ai.is_safe_id(p.model_id) || !ai.is_safe_id(p.version) || !p.model_digest.is_valid() {
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid model_id, version, or model_digest')
	}
	if p.supported_ops.len == 0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'supported_ops must not be empty')
	}
	for op in p.supported_ops {
		if op == .unset {
			return errors.new_literal(err_invalid_config, .invalid_input, 'supported_ops must not contain .unset')
		}
	}
	p.quant_scheme.validate() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid quant_scheme')
	}
	if p.required_arena_bytes == 0 || p.flash_footprint_bytes == 0 || p.max_input_len <= 0
		|| p.max_output_len <= 0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'model profile sizes and lengths must be positive')
	}
	if !math.is_finite(p.energy_uj_per_mac) || p.energy_uj_per_mac < 0.0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'energy_uj_per_mac must be finite and non-negative')
	}
	if p.fallback == .unset {
		return errors.new_literal(err_invalid_config, .invalid_input, 'fallback policy must not be unset')
	}
}

// supports_op reports whether op is declared in ModelProfile.supported_ops.
pub fn (p ModelProfile) supports_op(op TinyOpKind) bool {
	for s in p.supported_ops {
		if s == op {
			return true
		}
	}
	return false
}

// new_tensor_arena validates a read/write staticmem.MemoryRegion and allocates a bounded static buffer.
pub fn new_tensor_arena(region staticmem.MemoryRegion, alignment u64) !TensorArena {
	if !region.is_valid() {
		return errors.new_literal(err_invalid_config, .invalid_input, 'memory region is not valid')
	}
	if alignment == 0 || (alignment & (alignment - 1)) != 0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'alignment must be a power of two')
	}
	if alignment < region.alignment() && region.alignment() % alignment != 0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'alignment incompatible with region alignment')
	}
	if !region.allows_read() || !region.allows_write() {
		return errors.new_literal(err_region_permission, .conflict, 'memory region must allow read and write')
	}
	if region.size_bytes() == 0 || region.size_bytes() > max_static_arena_bytes {
		return errors.new_literal(err_overflow, .invalid_input, 'region size exceeds addressable static arena ceiling')
	}
	sz := int(region.size_bytes())
	backing := []u8{len: sz, cap: sz}
	return TensorArena{
		initialized: true
		region:      region
		alignment:   alignment
		backing:     backing
	}
}

// is_valid reports whether TensorArena is initialized.
pub fn (a &TensorArena) is_valid() bool {
	return a.initialized
}

// capacity_bytes returns the actual addressable static byte capacity of TensorArena's backing buffer.
pub fn (a &TensorArena) capacity_bytes() u64 {
	return u64(a.backing.len)
}

// peak_ram_bytes returns the maximum static byte watermark reached in TensorArena.
pub fn (a &TensorArena) peak_ram_bytes() u64 {
	return a.peak_bytes
}

// alloc_bytes reserves n aligned bytes inside TensorArena, failing closed on overflow or exhaustion.
pub fn (mut a TensorArena) alloc_bytes(n u64) !u64 {
	if !a.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'tensor arena is not initialized')
	}
	if n == 0 {
		return errors.new_literal(err_invalid_input, .invalid_input, 'allocation size must be positive')
	}
	rem := a.used_bytes % a.alignment
	pad := if rem == 0 { u64(0) } else { a.alignment - rem }
	start := memory.checked_add_u64(a.used_bytes, pad) or {
		errors.destroy_error(err)
		return errors.new_literal(err_overflow, .invalid_input, 'arena alignment overflow')
	}
	end := memory.checked_add_u64(start, n) or {
		errors.destroy_error(err)
		return errors.new_literal(err_overflow, .invalid_input, 'arena allocation overflow')
	}
	if end > u64(a.backing.len) {
		return errors.new_literal(err_arena_exhausted, .limit_exceeded, 'tensor arena exhausted')
	}
	a.used_bytes = end
	if end > a.peak_bytes {
		a.peak_bytes = end
	}
	return start
}

// reset clears active bump offset while retaining the static buffer and peak watermark.
pub fn (mut a TensorArena) reset() {
	a.used_bytes = 0
}

// destroy releases TensorArena backing memory idempotently under -gc none.
pub fn (mut a TensorArena) destroy() {
	if !a.initialized {
		return
	}
	a.initialized = false
	a.used_bytes = 0
	a.peak_bytes = 0
	if a.backing.cap > 0 {
		unsafe { a.backing.free() }
	}
	a.backing = []u8{}
}

// new_tiny_runtime validates profile, region RAM capacity, ops, and quantized weights into a TinyRuntime.
pub fn new_tiny_runtime(profile ModelProfile, region staticmem.MemoryRegion, weights_i8 []i8, biases_i32 []i32, input_len int, output_len int, shift_bits u8, apply_relu bool) !TinyRuntime {
	profile.validate()!
	if !profile.supports_op(.dense_i8) {
		return errors.new_literal(err_unsupported_op, .unsupported, 'dense_i8 op not supported by profile')
	}
	if apply_relu && !profile.supports_op(.relu_i8) {
		return errors.new_literal(err_unsupported_op, .unsupported, 'relu_i8 op not supported by profile')
	}
	if input_len <= 0 || input_len > profile.max_input_len || output_len <= 0
		|| output_len > profile.max_output_len {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'input_len or output_len out of profile bounds')
	}
	if shift_bits > 31 {
		return errors.new_literal(err_invalid_input, .invalid_input, 'shift_bits must be <= 31')
	}
	expected_w := memory.checked_mul_u64(u64(output_len), u64(input_len)) or {
		errors.destroy_error(err)
		return errors.new_literal(err_overflow, .invalid_input, 'weight matrix size overflow')
	}
	if u64(weights_i8.len) != expected_w || biases_i32.len != output_len {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'weights_i8 or biases_i32 length mismatch')
	}
	if !math.is_finite(f64(expected_w) * profile.energy_uj_per_mac) {
		return errors.new_literal(err_overflow, .invalid_input, 'estimated energy per evaluation overflows f64')
	}

	mut arena := new_tensor_arena(region, region.alignment())!
	mut ok := false
	defer {
		if !ok {
			arena.destroy()
		}
	}
	scratch_bytes := memory.checked_mul_u64(u64(output_len), u64(8)) or {
		errors.destroy_error(err)
		return errors.new_literal(err_overflow, .invalid_input, 'scratch size overflow')
	}
	if profile.required_arena_bytes > arena.capacity_bytes()
		|| scratch_bytes > arena.capacity_bytes() {
		return errors.new_literal(err_arena_exhausted, .limit_exceeded, 'region capacity smaller than required arena bytes')
	}

	cloned_profile := ModelProfile{
		model_id:              clone_str_owned(profile.model_id)
		version:               clone_str_owned(profile.version)
		model_digest:          profile.model_digest
		supported_ops:         clone_ops_owned(profile.supported_ops)
		quant_scheme:          profile.quant_scheme
		required_arena_bytes:  profile.required_arena_bytes
		flash_footprint_bytes: profile.flash_footprint_bytes
		max_input_len:         profile.max_input_len
		max_output_len:        profile.max_output_len
		energy_uj_per_mac:     profile.energy_uj_per_mac
		fallback:              profile.fallback
	}
	ok = true
	return TinyRuntime{
		initialized: true
		profile:     cloned_profile
		arena:       arena
		weights_i8:  clone_i8_owned(weights_i8)
		biases_i32:  clone_i32_owned(biases_i32)
		input_len:   input_len
		output_len:  output_len
		shift_bits:  shift_bits
		apply_relu:  apply_relu
	}
}

// is_valid reports whether TinyRuntime is initialized.
pub fn (r &TinyRuntime) is_valid() bool {
	return r.initialized
}

// evaluate_i8_into executes quantized i8 dense (+ optional ReLU) into dst using widened i64 accumulation.
pub fn (mut r TinyRuntime) evaluate_i8_into(input []i8, mut dst []i8) !TinyReport {
	if !r.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'tiny runtime is not initialized')
	}
	if input.len != r.input_len {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'input length mismatch')
	}
	if dst.len < r.output_len {
		return errors.new_literal(err_buffer_too_small, .invalid_input, 'destination buffer smaller than output_len')
	}
	r.arena.reset()
	scratch_bytes := u64(r.output_len) * 8
	scratch_off := r.arena.alloc_bytes(scratch_bytes)!
	base := int(scratch_off)
	for o := 0; o < r.output_len; o++ {
		mut acc := i64(r.biases_i32[o])
		row_base := o * r.input_len
		for i := 0; i < r.input_len; i++ {
			acc += i64(r.weights_i8[row_base + i]) * i64(input[i])
		}
		mut scaled := acc >> r.shift_bits
		if r.apply_relu && scaled < 0 {
			scaled = 0
		}
		if scaled > 127 {
			scaled = 127
		} else if scaled < -128 {
			scaled = -128
		}
		r.arena.backing[base + o] = u8(i8(scaled))
	}
	for o := 0; o < r.output_len; o++ {
		dst[o] = i8(r.arena.backing[base + o])
	}
	macs := u64(r.input_len) * u64(r.output_len)
	ops := if r.apply_relu { 2 } else { 1 }
	return TinyReport{
		peak_ram_bytes:        r.arena.peak_ram_bytes()
		arena_capacity_bytes:  r.arena.capacity_bytes()
		flash_footprint_bytes: r.profile.flash_footprint_bytes
		estimated_energy_uj:   f64(macs) * r.profile.energy_uj_per_mac
		ops_executed:          ops
		fallback_triggered:    false
		is_measured:           false
	}
}

// destroy releases TinyRuntime arena and weight copies idempotently under -gc none.
pub fn (mut r TinyRuntime) destroy() {
	if !r.initialized {
		return
	}
	r.initialized = false
	r.arena.destroy()
	free_str_owned(r.profile.model_id)
	free_str_owned(r.profile.version)
	if r.profile.supported_ops.cap > 0 {
		unsafe { r.profile.supported_ops.free() }
	}
	if r.weights_i8.cap > 0 {
		unsafe { r.weights_i8.free() }
	}
	if r.biases_i32.cap > 0 {
		unsafe { r.biases_i32.free() }
	}
	r.profile = ModelProfile{}
	r.weights_i8 = []i8{}
	r.biases_i32 = []i32{}
}
