// Module tiny implements MCU/TinyML quantized inference profiles and bounded
// static-memory arenas over embedded.staticmem and tensor.quantized with
// explicit RAM/flash/energy reporting and zero desktop tensor compatibility.
module tiny

import base.errors
import embedded.staticmem
import inspect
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
	_ = p
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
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
	_ = region
	_ = alignment
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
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
	_ = a
	_ = n
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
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
	a.backing = []u8{}
}

// new_tiny_runtime validates profile, region RAM capacity, ops, and quantized weights into a TinyRuntime.
pub fn new_tiny_runtime(profile ModelProfile, region staticmem.MemoryRegion, weights_i8 []i8, biases_i32 []i32, input_len int, output_len int, shift_bits u8, apply_relu bool) !TinyRuntime {
	_ = profile
	_ = region
	_ = weights_i8
	_ = biases_i32
	_ = input_len
	_ = output_len
	_ = shift_bits
	_ = apply_relu
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// is_valid reports whether TinyRuntime is initialized.
pub fn (r &TinyRuntime) is_valid() bool {
	return r.initialized
}

// evaluate_i8_into executes quantized i8 dense (+ optional ReLU) into dst using widened i64 accumulation.
pub fn (mut r TinyRuntime) evaluate_i8_into(input []i8, mut dst []i8) !TinyReport {
	_ = r
	_ = input
	_ = dst
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// destroy releases TinyRuntime arena and weight copies idempotently under -gc none.
pub fn (mut r TinyRuntime) destroy() {
	if !r.initialized {
		return
	}
	r.initialized = false
	r.arena.destroy()
	r.weights_i8 = []i8{}
	r.biases_i32 = []i32{}
}
