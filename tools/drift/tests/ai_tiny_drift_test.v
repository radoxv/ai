module main

import ai
import ai.tiny
import base.errors
import drift_v
import embedded.staticmem
import tensor.quantized
import x.json2

fn tiny_make_profile(ops []tiny.TinyOpKind, req_arena u64) tiny.ModelProfile {
	return tiny.ModelProfile{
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

fn tiny_oracle_dense_i8(weights []i8, biases []i32, input []i8, input_len int, output_len int, shift_bits u8, apply_relu bool) []i8 {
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

fn run_ai_tiny_case(mut ctx drift_v.DriftContext, case_id string) ! {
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
		'tiny_zero_profile' {
			p := tiny.ModelProfile{}
			if _ := p.validate() {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'tiny_boundary_flags' {
			bool_out = tiny.is_desktop_tensor_compatible()
			bool_sec = tiny.uses_dynamic_heap_during_eval()
		}
		'tiny_ro_region_rejected' {
			ro_reg := staticmem.new_memory_region(staticmem.MemoryRegionConfig{
				base_addr:  0x0800_0000
				size_bytes: 256
				align:      16
				access:     .read_only
				kind:       .flash_ro
			})!
			if _ := tiny.new_tensor_arena(ro_reg, 16) {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'tiny_arena_too_small' {
			reg := staticmem.new_memory_region(staticmem.MemoryRegionConfig{
				base_addr:  0x2000_0000
				size_bytes: 64
				align:      16
				access:     .read_write
				kind:       .sram
			})!
			prof := tiny_make_profile([tiny.TinyOpKind.dense_i8, tiny.TinyOpKind.relu_i8],
				256)
			w := [i8(1), 2, 3, 4]
			b := [i32(0), 0]
			if _ := tiny.new_tiny_runtime(prof, reg, w, b, 2, 2, 0, true) {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'tiny_unsupported_op' {
			reg := staticmem.new_memory_region(staticmem.MemoryRegionConfig{
				base_addr:  0x2000_0000
				size_bytes: 256
				align:      16
				access:     .read_write
				kind:       .sram
			})!
			prof := tiny_make_profile([tiny.TinyOpKind.dense_i8], 64)
			w := [i8(1), 2, 3, 4]
			b := [i32(0), 0]
			if _ := tiny.new_tiny_runtime(prof, reg, w, b, 2, 2, 0, true) {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'tiny_eval_dense_relu' {
			reg := staticmem.new_memory_region(staticmem.MemoryRegionConfig{
				base_addr:  0x2000_0000
				size_bytes: 256
				align:      16
				access:     .read_write
				kind:       .sram
			})!
			prof := tiny_make_profile([tiny.TinyOpKind.dense_i8, tiny.TinyOpKind.relu_i8],
				64)
			w := [i8(3), 4, -5, -2]
			b := [i32(2), 0]
			inp := [i8(5), 2]
			mut rt := tiny.new_tiny_runtime(prof, reg, w, b, 2, 2, 0, true)!
			defer {
				rt.destroy()
			}
			mut dst := [i8(0), 0]
			rep := rt.evaluate_i8_into(inp, mut dst)!
			oracle := tiny_oracle_dense_i8(w, b, inp, 2, 2, 0, true)
			defer {
				unsafe { oracle.free() }
			}
			int_out = i64(dst[0])
			int_sec = i64(dst[1])
			bool_out = dst[0] == oracle[0] && dst[1] == oracle[1]
			bool_sec = rep.peak_ram_bytes > 0 && rep.peak_ram_bytes <= rep.arena_capacity_bytes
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

fn test_ai_tiny_contract() ! {
	cases := [
		'zero-profile-fails-closed',
		'boundary-flags-no-desktop-compat-no-eval-heap',
		'read-only-memory-region-rejected',
		'arena-smaller-than-required-ram-rejected',
		'unsupported-relu-op-fails-closed',
		'quantized-i8-dense-relu-matches-widened-i64-oracle',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'ai-tiny'
		test:     'tools.drift.tests.ai_tiny_drift_test#test_ai_tiny_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_ai_tiny_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
}
