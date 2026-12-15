// Zero-clone finiteness verification for arbitrary-rank, strided, flipped,
// scalar, empty, and zero-stride broadcast TensorView[f64] inputs/outputs
// with periodic cooperative context checks.
module inference

import ai
import base.context as bctx
import base.errors
import math
import tensor

const finite_scan_ctx_mask = u64(4095)

fn maybe_check_scan_ctx(ctx &bctx.Context) ! {
	if ctx != unsafe { nil } {
		ai.check_ctx(ctx, err_invalid_context, err_canceled, err_deadline_exceeded)!
	}
}

fn effective_axis_dim(shp tensor.Shape, layout tensor.TensorLayout, axis int) !i64 {
	d := shp.dim(axis) or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_input, .invalid_input, 'failed to read tensor dimension')
	}
	st := layout.stride(axis) or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_input, .invalid_input, 'failed to read tensor stride')
	}
	// A zero-stride broadcast axis aliases index 0 across the entire extent.
	if st == 0 && d > 1 {
		return 1
	}
	return d
}

// check_view_finite verifies every reachable element of v is finite without
// performing any O(N) tensor clone. Returns void Result (!) rather than !bool
// to avoid V 0.5.3 narrow-scalar memdup hazards under -gc none.
fn check_view_finite(v tensor.TensorView[f64], ctx &bctx.Context) ! {
	if !v.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized tensor view')
	}
	if !v.device().is_cpu() {
		return errors.new_literal(err_dtype_mismatch, .invalid_input, 'tensor view must reside on cpu')
	}
	maybe_check_scan_ctx(ctx)!
	if v.is_empty() {
		return
	}
	// Handles rank-0 scalars (numel == 1) and all C-contiguous views with 0 heap allocations.
	if v.is_c_contiguous() {
		mv := v.as_memory_view() or {
			errors.destroy_error(err)
			return errors.new_literal(err_invalid_input, .invalid_input, 'failed to inspect contiguous view')
		}
		n := mv.len()
		for i := 0; i < n; i++ {
			if (u64(i) & finite_scan_ctx_mask) == 0 && i > 0 {
				maybe_check_scan_ctx(ctx)!
			}
			val := mv.at(i) or {
				errors.destroy_error(err)
				return errors.new_literal(err_invalid_input, .invalid_input, 'failed to read tensor element')
			}
			if !math.is_finite(val) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite tensor element')
			}
		}
		return
	}
	rank := v.rank()
	shp := v.shape()
	layout := v.layout()
	mut steps := u64(0)
	if rank == 1 {
		d0 := effective_axis_dim(shp, layout, 0)!
		for i := i64(0); i < d0; i++ {
			if steps > 0 && (steps & finite_scan_ctx_mask) == 0 {
				maybe_check_scan_ctx(ctx)!
			}
			val := v.at_1d(i) or {
				errors.destroy_error(err)
				return errors.new_literal(err_invalid_input, .invalid_input, 'failed to read 1d tensor element')
			}
			if !math.is_finite(val) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite tensor element')
			}
			steps++
		}
		return
	}
	if rank == 2 {
		d0 := effective_axis_dim(shp, layout, 0)!
		d1 := effective_axis_dim(shp, layout, 1)!
		for i := i64(0); i < d0; i++ {
			for j := i64(0); j < d1; j++ {
				if steps > 0 && (steps & finite_scan_ctx_mask) == 0 {
					maybe_check_scan_ctx(ctx)!
				}
				val := v.at_2d(i, j) or {
					errors.destroy_error(err)
					return errors.new_literal(err_invalid_input, .invalid_input, 'failed to read 2d tensor element')
				}
				if !math.is_finite(val) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite tensor element')
				}
				steps++
			}
		}
		return
	}
	if rank == 3 {
		d0 := effective_axis_dim(shp, layout, 0)!
		d1 := effective_axis_dim(shp, layout, 1)!
		d2 := effective_axis_dim(shp, layout, 2)!
		for i := i64(0); i < d0; i++ {
			for j := i64(0); j < d1; j++ {
				for k := i64(0); k < d2; k++ {
					if steps > 0 && (steps & finite_scan_ctx_mask) == 0 {
						maybe_check_scan_ctx(ctx)!
					}
					val := v.at_3d(i, j, k) or {
						errors.destroy_error(err)
						return errors.new_literal(err_invalid_input, .invalid_input, 'failed to read 3d tensor element')
					}
					if !math.is_finite(val) {
						return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite tensor element')
					}
					steps++
				}
			}
		}
		return
	}
	// Rank >= 4: O(rank) odometer (<= 16 ints), zero O(N) tensor clone.
	mut coords := []int{len: rank, cap: rank}
	mut eff_dims := []int{len: rank, cap: rank}
	unsafe {
		coords.flags.set(.noslices)
		eff_dims.flags.set(.noslices)
	}
	defer {
		unsafe {
			coords.free()
			eff_dims.free()
		}
	}
	for ax := 0; ax < rank; ax++ {
		ed := effective_axis_dim(shp, layout, ax)!
		if ed <= 0 || ed > i64(max_int) {
			return errors.new_literal(err_invalid_input, .invalid_input, 'tensor axis extent out of indexable range')
		}
		eff_dims[ax] = int(ed)
		coords[ax] = 0
	}
	for {
		if steps > 0 && (steps & finite_scan_ctx_mask) == 0 {
			maybe_check_scan_ctx(ctx)!
		}
		val := v.at(coords) or {
			errors.destroy_error(err)
			return errors.new_literal(err_invalid_input, .invalid_input, 'failed to read strided tensor element')
		}
		if !math.is_finite(val) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite tensor element')
		}
		steps++
		mut carry := true
		for ax := rank - 1; ax >= 0; ax-- {
			coords[ax]++
			if coords[ax] < eff_dims[ax] {
				carry = false
				break
			}
			coords[ax] = 0
		}
		if carry {
			break
		}
	}
}
