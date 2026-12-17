module tiny

import ai
import base.errors
import embedded.staticmem
import tensor.quantized

fn make_valid_profile(ops []TinyOpKind, req_arena u64) ModelProfile {
	return ModelProfile{
		model_id:              'mcu-kws-v1'
		version:               '1.0.0'
		model_digest:          ai.digest_str('mcu-kws-weights')
		supported_ops:         ops
		quant_scheme:          quantized.QuantScheme{
			dtype:       .i8
			granularity: .per_tensor
			symmetry:    .symmetric
			rounding:    .nearest_even
			nan_policy:  .reject
			axis:        0
		}
		required_arena_bytes:  req_arena
		flash_footprint_bytes: 4096
		max_input_len:         16
		max_output_len:        8
		energy_uj_per_mac:     0.05
		fallback:              .fail_closed
	}
}

fn make_rw_region(size u64, align u64) staticmem.MemoryRegion {
	return staticmem.new_memory_region(staticmem.MemoryRegionConfig{
		base_addr:  0x2000_0000
		size_bytes: size
		align:      align
		access:     .read_write
		kind:       .sram
	}) or {
		errors.destroy_error(err)
		return staticmem.MemoryRegion{}
	}
}

fn oracle_dense_i8(weights []i8, biases []i32, input []i8, input_len int, output_len int, shift_bits u8, apply_relu bool) []i8 {
	mut out := []i8{len: output_len, cap: output_len}
	for o := 0; o < output_len; o++ {
		mut acc := i64(biases[o])
		for i := 0; i < input_len; i++ {
			acc += i64(weights[o * input_len + i]) * i64(input[i])
		}
		mut scaled := acc >> shift_bits
		if apply_relu && scaled < 0 {
			scaled = 0
		}
		if scaled > 127 {
			scaled = 127
		} else if scaled < -128 {
			scaled = -128
		}
		out[o] = i8(scaled)
	}
	return out
}

fn test_boundary_flags_and_zero_profile() {
	assert !is_desktop_tensor_compatible()
	assert !uses_dynamic_heap_during_eval()

	zero := ModelProfile{}
	if _ := zero.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}
}

fn test_memory_region_permissions_and_arena_bounds() {
	ro_reg := staticmem.new_memory_region(staticmem.MemoryRegionConfig{
		base_addr:  0x0800_0000
		size_bytes: 256
		align:      16
		access:     .read_only
		kind:       .flash_ro
	}) or {
		errors.destroy_error(err)
		assert false
		return
	}
	if _ := new_tensor_arena(ro_reg, 16) {
		assert false
	} else {
		assert errors.code_of(err) == err_region_permission
		assert errors.category_of(err) == .conflict
		errors.destroy_error(err)
	}

	rw_reg := make_rw_region(64, 16)
	mut arena := new_tensor_arena(rw_reg, 16) or {
		errors.destroy_error(err)
		assert false
		return
	}
	defer {
		arena.destroy()
	}
	assert arena.is_valid()
	assert arena.capacity_bytes() == 64

	off1 := arena.alloc_bytes(10) or {
		errors.destroy_error(err)
		assert false
		return
	}
	assert off1 == 0
	off2 := arena.alloc_bytes(32) or {
		errors.destroy_error(err)
		assert false
		return
	}
	assert off2 == 16
	assert arena.peak_ram_bytes() == 48

	if _ := arena.alloc_bytes(32) {
		assert false
	} else {
		assert errors.code_of(err) == err_arena_exhausted
		assert errors.category_of(err) == .limit_exceeded
		errors.destroy_error(err)
	}

	huge_reg := staticmem.new_memory_region(staticmem.MemoryRegionConfig{
		base_addr:  0x2000_0000
		size_bytes: u64(128 * 1024 * 1024)
		align:      16
		access:     .read_write
		kind:       .sram
	}) or {
		errors.destroy_error(err)
		assert false
		return
	}
	if _ := new_tensor_arena(huge_reg, 16) {
		assert false
	} else {
		assert errors.code_of(err) == err_overflow
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}
}

fn test_runtime_validation_unsupported_op_and_arena_too_small() {
	reg := make_rw_region(128, 16)
	w := [i8(2), 3, -4, 1]
	b := [i32(4), -2]
	ops1 := [TinyOpKind.dense_i8]
	ops2 := [TinyOpKind.dense_i8, TinyOpKind.relu_i8]
	defer {
		unsafe {
			w.free()
			b.free()
			ops1.free()
			ops2.free()
		}
	}

	// Missing .relu_i8 when apply_relu == true.
	prof_no_relu := make_valid_profile(ops1, 64)
	if _ := new_tiny_runtime(prof_no_relu, reg, w, b, 2, 2, 0, true) {
		assert false
	} else {
		assert errors.code_of(err) == err_unsupported_op
		assert errors.category_of(err) == .unsupported
		errors.destroy_error(err)
	}

	// Region smaller than required_arena_bytes.
	prof_big := make_valid_profile(ops2, 512)
	if _ := new_tiny_runtime(prof_big, reg, w, b, 2, 2, 0, true) {
		assert false
	} else {
		assert errors.code_of(err) == err_arena_exhausted
		assert errors.category_of(err) == .limit_exceeded
		errors.destroy_error(err)
	}
}

fn test_quantized_i8_dense_relu_oracle_and_saturation() {
	reg := make_rw_region(256, 16)
	ops := [TinyOpKind.dense_i8, TinyOpKind.relu_i8]
	prof := make_valid_profile(ops, 64)
	// Row 0: [3, 4] * [5, 2] + 2 = 25 -> ReLU = 25
	// Row 1: [-5, -2] * [5, 2] + 0 = -29 -> ReLU = 0
	w := [i8(3), 4, -5, -2]
	b := [i32(2), 0]
	inp := [i8(5), 2]
	defer {
		unsafe {
			ops.free()
			w.free()
			b.free()
			inp.free()
		}
	}

	mut rt := new_tiny_runtime(prof, reg, w, b, 2, 2, 0, true) or {
		errors.destroy_error(err)
		assert false
		return
	}
	defer {
		rt.destroy()
	}

	// Short dst leaves dst untouched.
	mut short_dst := [i8(99)]
	defer {
		unsafe { short_dst.free() }
	}
	if _ := rt.evaluate_i8_into(inp, mut short_dst) {
		assert false
	} else {
		assert errors.code_of(err) == err_buffer_too_small
		errors.destroy_error(err)
	}
	assert short_dst[0] == 99

	mut dst := [i8(0), 0]
	defer {
		unsafe { dst.free() }
	}
	rep := rt.evaluate_i8_into(inp, mut dst) or {
		errors.destroy_error(err)
		assert false
		return
	}
	oracle := oracle_dense_i8(w, b, inp, 2, 2, 0, true)
	defer {
		unsafe { oracle.free() }
	}
	assert dst[0] == oracle[0] && dst[1] == oracle[1]
	assert dst[0] == 25 && dst[1] == 0
	assert rep.peak_ram_bytes > 0 && rep.peak_ram_bytes <= rep.arena_capacity_bytes
	assert rep.ops_executed == 2
	assert !rep.fallback_triggered
	assert !rep.is_measured

	// Saturation without ReLU: 100 * 100 + 0 >> 0 = 10000 -> 127; -100 * 100 -> -128.
	w_sat := [i8(100), -100]
	b_sat := [i32(0), 0]
	inp_sat := [i8(100)]
	defer {
		unsafe {
			w_sat.free()
			b_sat.free()
			inp_sat.free()
		}
	}
	mut rt_sat := new_tiny_runtime(prof, reg, w_sat, b_sat, 1, 2, 0, false) or {
		errors.destroy_error(err)
		assert false
		return
	}
	defer {
		rt_sat.destroy()
	}
	mut dst_sat := [i8(0), 0]
	defer {
		unsafe { dst_sat.free() }
	}
	_ = rt_sat.evaluate_i8_into(inp_sat, mut dst_sat) or {
		errors.destroy_error(err)
		assert false
		return
	}
	assert dst_sat[0] == 127 && dst_sat[1] == -128

	rt.destroy()
	rt.destroy() // idempotent
}

fn test_energy_estimate_overflow_fails_closed() {
	ops := [TinyOpKind.dense_i8]
	defer {
		unsafe { ops.free() }
	}
	base_prof := make_valid_profile(ops, 64)
	prof := ModelProfile{
		...base_prof
		energy_uj_per_mac: 1e308
	}
	reg := make_rw_region(256, 8)
	w := [i8(1), 1, 1, 1]
	b := [i32(0), 0]
	defer {
		unsafe {
			w.free()
			b.free()
		}
	}
	if mut rt := new_tiny_runtime(prof, reg, w, b, 2, 2, 0, false) {
		rt.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_overflow
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}
}
