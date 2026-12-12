module inference

import ai
import ai.models
import base.context as bctx
import base.errors
import base.resources
import math
import tensor

fn make_inf_manifest_into(artifact_bytes []u8, ins []models.TensorSpec, outs []models.TensorSpec) models.Manifest {
	art_dig := ai.digest_bytes(artifact_bytes)
	tok_dig := ai.digest_str('tok-v1')
	return models.Manifest{
		model_id:            'linear-v1'
		version:             '1.0.0'
		format_version:      1
		artifact_digest:     art_dig
		artifact_size_bytes: u64(artifact_bytes.len)
		tokenizer_id:        'tok-v1'
		tokenizer_digest:    tok_dig
		quantization:        .fp64
		license:             models.ModelLicense{
			spdx_id:                'Apache-2.0'
			class:                  .permissive_oss
			origin_url:             'https://example.org/models/linear-v1'
			commercial_allowed:     true
			redistribution_allowed: true
		}
		inputs:              ins
		outputs:             outs
		max_context_tokens:  512
	}
}

fn free_manifest_slices(mut m models.Manifest) {
	if m.inputs.cap > 0 {
		unsafe { m.inputs.free() }
	}
	if m.outputs.cap > 0 {
		unsafe { m.outputs.free() }
	}
}

fn make_inf_manifest(artifact_bytes []u8, in_shape tensor.Shape, out_shape tensor.Shape) models.Manifest {
	ins := [
		models.TensorSpec{
			name:         'x'
			shape:        in_shape
			dtype:        .f64
			order:        .row_major
			quantization: .fp64
		},
	]
	outs := [
		models.TensorSpec{
			name:         'y'
			shape:        out_shape
			dtype:        .f64
			order:        .row_major
			quantization: .fp64
		},
	]
	return make_inf_manifest_into(artifact_bytes, ins, outs)
}

fn make_inf_policy() models.ModelPolicy {
	return models.ModelPolicy{
		allowed_licenses:      [.permissive_oss]
		allowed_quantizations: [.fp64]
		commercial_policy:     .require_commercial_allowed
		max_artifact_bytes:    1024 * 1024
		max_manifest_bytes:    64 * 1024
		expected_tokenizer_id: 'tok-v1'
	}
}

fn make_inf_options() InferenceOptions {
	return InferenceOptions{
		batch_size:       1
		precision:        .fp64_strict
		fp_mode:          .strict
		nan_policy:       .reject
		max_memory_bytes: 1024 * 1024
		timeout_ms:       5000
		device:           tensor.cpu_device()
	}
}

fn make_inf_descriptor() models.ProviderDescriptor {
	return models.ProviderDescriptor{
		id:           'pure-v-linear'
		version:      '1.0.0'
		backend_name: 'cpu-scalar'
		capabilities: models.ProviderCapability{
			supports_tensor_inference:  true
			deterministic_same_hw_only: true
		}
	}
}

fn make_inf_budget(hard u64) resources.Budget {
	return resources.new_budget(resources.BudgetOptions{
		limits:            resources.Limits{
			soft: resources.finite_limit(hard)
			hard: resources.finite_limit(hard)
		}
		max_active_leases: 8
	}) or { panic('budget init failed') }
}

fn failing_dirty_provider_run(self voidptr, ctx &bctx.Context, inputs []TensorInput, mut dst tensor.TensorMutView[f64], opts InferenceOptions) ! {
	_ = self
	_ = ctx
	_ = inputs
	_ = opts
	dst.set_1d(0, 9999.0)!
	return errors.new_literal(err_provider_failed, .unavailable, 'simulated provider failure after partial write')
}

fn test_zero_options_and_boundary_validation() {
	assert !has_builtin_onnx_runtime()

	zero_opts := InferenceOptions{}
	if _ := zero_opts.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}

	if _ := bind_view('', tensor.TensorView[f64]{}) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_input
		errors.destroy_error(err)
	}

	mut zero_out := TensorOutput{}
	assert !zero_out.is_valid()
	if _ := zero_out.view() {
		assert false
	} else {
		assert errors.code_of(err) == err_uninitialized
		errors.destroy_error(err)
	}
	zero_out.destroy()

	zero_ref := InferenceProviderRef{}
	if _ := zero_ref.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		errors.destroy_error(err)
	}
}

fn test_linear_provider_1d_and_2d_affine_oracle() {
	artifact := [u8(1), 2, 3, 4]
	defer {
		unsafe { artifact.free() }
	}
	art_dig := ai.digest_bytes(artifact)
	desc := make_inf_descriptor()

	// W = [[2.0, -1.0, 0.5], [0.0, 3.0, 4.0]] (2x3), b = [1.0, -2.0]
	w_shp := tensor.shape_2d(2, 3) or { panic(err) }
	b_shp := tensor.shape_1d(2) or { panic(err) }
	w_data := [2.0, -1.0, 0.5, 0.0, 3.0, 4.0]
	defer {
		unsafe { w_data.free() }
	}
	mut w_t := tensor.from_slice(w_data, w_shp, .row_major) or { panic(err) }
	defer {
		w_t.destroy()
	}
	b_data := [1.0, -2.0]
	defer {
		unsafe { b_data.free() }
	}
	mut b_t := tensor.from_slice(b_data, b_shp, .row_major) or { panic(err) }
	defer {
		b_t.destroy()
	}

	mut prov := new_linear_provider(w_t.as_view() or { panic(err) }, b_t.as_view() or { panic(err) },
		art_dig, desc) or { panic(err) }
	defer {
		prov.destroy()
		prov.destroy()
	}
	assert prov.is_valid()

	// 1D run via Session.run
	in_1d := tensor.shape_1d(3) or { panic(err) }
	mut pol := make_inf_policy()
	defer {
		unsafe {
			pol.allowed_licenses.free()
			pol.allowed_quantizations.free()
		}
	}
	mut man := make_inf_manifest(artifact, in_1d, b_shp)
	defer {
		free_manifest_slices(mut man)
	}
	mut sess := new_session(man, artifact, pol, linear_provider_ref(&prov), make_inf_options()) or {
		panic(err)
	}
	defer {
		sess.destroy()
		sess.destroy()
	}
	assert sess.is_valid()

	x_data := [1.5, 2.0, 4.0]
	defer {
		unsafe { x_data.free() }
	}
	mut x_t := tensor.from_slice(x_data, in_1d, .row_major) or { panic(err) }
	defer {
		x_t.destroy()
	}
	inp := bind_view('x', x_t.as_view() or { panic(err) }) or { panic(err) }
	inps := [inp]
	defer {
		unsafe { inps.free() }
	}
	ctx := bctx.background()
	mut budget := make_inf_budget(4096)
	defer {
		budget.destroy()
	}
	mut out := sess.run(&ctx, inps, mut budget) or { panic(err) }
	defer {
		out.destroy()
		out.destroy()
	}
	assert out.is_valid()
	ov := out.view() or { panic(err) }
	// Independent nested-loop oracle
	wv := w_t.as_view() or { panic(err) }
	bv := b_t.as_view() or { panic(err) }
	xv := x_t.as_view() or { panic(err) }
	for i := i64(0); i < 2; i++ {
		mut expected := bv.at_1d(i) or { panic(err) }
		for j := i64(0); j < 3; j++ {
			expected += (wv.at_2d(i, j) or { panic(err) }) * (xv.at_1d(j) or { panic(err) })
		}
		got := ov.at_1d(i) or { panic(err) }
		assert math.abs(got - expected) < 1e-12
	}

	// 2D batched run via Session.run_into
	in_2d := tensor.shape_2d(2, 3) or { panic(err) }
	out_2d := tensor.shape_2d(2, 2) or { panic(err) }
	mut man2 := make_inf_manifest(artifact, in_2d, out_2d)
	defer {
		free_manifest_slices(mut man2)
	}
	mut sess2 := new_session(man2, artifact, pol, linear_provider_ref(&prov), make_inf_options()) or {
		panic(err)
	}
	defer {
		sess2.destroy()
	}
	x2_data := [1.0, 0.0, 2.0, -1.0, 3.0, 1.0]
	defer {
		unsafe { x2_data.free() }
	}
	mut x2_t := tensor.from_slice(x2_data, in_2d, .row_major) or { panic(err) }
	defer {
		x2_t.destroy()
	}
	mut dst2_t := tensor.zeros[f64](out_2d, .row_major) or { panic(err) }
	defer {
		dst2_t.destroy()
	}
	inp2 := bind_view('x', x2_t.as_view() or { panic(err) }) or { panic(err) }
	inps2 := [inp2]
	defer {
		unsafe { inps2.free() }
	}
	mut dst2_mv := dst2_t.as_mut_view() or { panic(err) }
	used := sess2.run_into(&ctx, inps2, mut dst2_mv, mut budget) or { panic(err) }
	assert used == u64(4 * 8)
	x2v := x2_t.as_view() or { panic(err) }
	for b := i64(0); b < 2; b++ {
		for i := i64(0); i < 2; i++ {
			mut expected := bv.at_1d(i) or { panic(err) }
			for j := i64(0); j < 3; j++ {
				expected += (wv.at_2d(i, j) or { panic(err) }) * (x2v.at_2d(b, j) or { panic(err) })
			}
			got := dst2_t.at_2d(b, i) or { panic(err) }
			assert math.abs(got - expected) < 1e-12
		}
	}
}

fn test_session_from_registry_and_digest_mismatch() {
	artifact := [u8(10), 20, 30]
	defer {
		unsafe { artifact.free() }
	}
	in_shp := tensor.shape_1d(2) or { panic(err) }
	out_shp := tensor.shape_1d(2) or { panic(err) }
	mut pol := make_inf_policy()
	defer {
		unsafe {
			pol.allowed_licenses.free()
			pol.allowed_quantizations.free()
		}
	}
	mut man := make_inf_manifest(artifact, in_shp, out_shp)
	defer {
		free_manifest_slices(mut man)
	}
	mut reg := models.new_registry(models.RegistryConfig{ max_models: 4 }) or { panic(err) }
	defer {
		reg.destroy()
	}
	mut mref := reg.admit(man, artifact, pol) or { panic(err) }
	mref.destroy()

	w_shp := tensor.shape_2d(2, 2) or { panic(err) }
	w_data := [1.0, 0.0, 0.0, 1.0]
	defer {
		unsafe { w_data.free() }
	}
	mut w_t := tensor.from_slice(w_data, w_shp, .row_major) or { panic(err) }
	defer {
		w_t.destroy()
	}
	b_data := [0.0, 0.0]
	defer {
		unsafe { b_data.free() }
	}
	mut b_t := tensor.from_slice(b_data, out_shp, .row_major) or { panic(err) }
	defer {
		b_t.destroy()
	}

	wrong_dig := ai.digest_str('wrong-artifact')
	mut bad_prov := new_linear_provider(w_t.as_view() or { panic(err) }, b_t.as_view() or {
		panic(err)
	}, wrong_dig, make_inf_descriptor()) or { panic(err) }
	defer {
		bad_prov.destroy()
	}
	if _ := new_session_from_registry(&reg, 'linear-v1', linear_provider_ref(&bad_prov),
		make_inf_options()) {
		assert false
	} else {
		assert errors.code_of(err) == err_provider_digest_mismatch
		assert errors.category_of(err) == .corrupt
		errors.destroy_error(err)
	}

	good_dig := ai.digest_bytes(artifact)
	mut good_prov := new_linear_provider(w_t.as_view() or { panic(err) }, b_t.as_view() or {
		panic(err)
	}, good_dig, make_inf_descriptor()) or { panic(err) }
	defer {
		good_prov.destroy()
	}
	mut sess := new_session_from_registry(&reg, 'linear-v1', linear_provider_ref(&good_prov),
		make_inf_options()) or { panic(err) }
	defer {
		sess.destroy()
	}
	assert sess.is_valid()
}

fn test_error_atomicity_nan_budget_cancel_and_closed() {
	artifact := [u8(5), 6, 7]
	defer {
		unsafe { artifact.free() }
	}
	art_dig := ai.digest_bytes(artifact)
	in_shp := tensor.shape_1d(2) or { panic(err) }
	out_shp := tensor.shape_1d(2) or { panic(err) }
	mut pol := make_inf_policy()
	defer {
		unsafe {
			pol.allowed_licenses.free()
			pol.allowed_quantizations.free()
		}
	}
	mut man := make_inf_manifest(artifact, in_shp, out_shp)
	defer {
		free_manifest_slices(mut man)
	}
	w_shp := tensor.shape_2d(2, 2) or { panic(err) }
	w_data := [1.0, 0.0, 0.0, 1.0]
	defer {
		unsafe { w_data.free() }
	}
	mut w_t := tensor.from_slice(w_data, w_shp, .row_major) or { panic(err) }
	defer {
		w_t.destroy()
	}
	b_data := [0.0, 0.0]
	defer {
		unsafe { b_data.free() }
	}
	mut b_t := tensor.from_slice(b_data, out_shp, .row_major) or { panic(err) }
	defer {
		b_t.destroy()
	}
	mut prov := new_linear_provider(w_t.as_view() or { panic(err) }, b_t.as_view() or { panic(err) },
		art_dig, make_inf_descriptor()) or { panic(err) }
	defer {
		prov.destroy()
	}

	// 1. Provider failure atomicity: failing_dirty_provider_run mutates its dst, caller dst untouched!
	dirty_ref := InferenceProviderRef{
		self:                   voidptr(&prov)
		run_fn:                 failing_dirty_provider_run
		loaded_artifact_digest: art_dig
		descriptor:             make_inf_descriptor()
	}
	mut dirty_sess := new_session(man, artifact, pol, dirty_ref, make_inf_options()) or { panic(err) }
	defer {
		dirty_sess.destroy()
	}
	x_data := [1.0, 2.0]
	defer {
		unsafe { x_data.free() }
	}
	mut x_t := tensor.from_slice(x_data, in_shp, .row_major) or { panic(err) }
	defer {
		x_t.destroy()
	}
	dst_data := [42.0, 43.0]
	defer {
		unsafe { dst_data.free() }
	}
	mut dst_t := tensor.from_slice(dst_data, out_shp, .row_major) or { panic(err) }
	defer {
		dst_t.destroy()
	}
	inp := bind_view('x', x_t.as_view() or { panic(err) }) or { panic(err) }
	inps := [inp]
	defer {
		unsafe { inps.free() }
	}
	ctx := bctx.background()
	mut budget := make_inf_budget(4096)
	defer {
		budget.destroy()
	}
	mut dst_mv := dst_t.as_mut_view() or { panic(err) }
	if _ := dirty_sess.run_into(&ctx, inps, mut dst_mv, mut budget) {
		assert false
	} else {
		assert errors.code_of(err) == err_provider_failed
		errors.destroy_error(err)
	}
	assert (dst_t.at_1d(0) or { panic(err) }) == 42.0
	assert (dst_t.at_1d(1) or { panic(err) }) == 43.0

	// 2. Normal session checks: shape mismatch, NaN, budget exceeded, canceled, closed
	mut sess := new_session(man, artifact, pol, linear_provider_ref(&prov), make_inf_options()) or {
		panic(err)
	}
	defer {
		sess.destroy()
	}

	bad_shp := tensor.shape_1d(3) or { panic(err) }
	bad_data := [1.0, 2.0, 3.0]
	defer {
		unsafe { bad_data.free() }
	}
	mut bad_x := tensor.from_slice(bad_data, bad_shp, .row_major) or { panic(err) }
	defer {
		bad_x.destroy()
	}
	bad_inp := bind_view('x', bad_x.as_view() or { panic(err) }) or { panic(err) }
	bad_inps := [bad_inp]
	defer {
		unsafe { bad_inps.free() }
	}
	if _ := sess.run_into(&ctx, bad_inps, mut dst_mv, mut budget) {
		assert false
	} else {
		assert errors.code_of(err) == err_shape_mismatch
		errors.destroy_error(err)
	}
	assert (dst_t.at_1d(0) or { panic(err) }) == 42.0

	nan_data := [math.nan(), 1.0]
	defer {
		unsafe { nan_data.free() }
	}
	mut nan_x := tensor.from_slice(nan_data, in_shp, .row_major) or { panic(err) }
	defer {
		nan_x.destroy()
	}
	nan_inp := bind_view('x', nan_x.as_view() or { panic(err) }) or { panic(err) }
	nan_inps := [nan_inp]
	defer {
		unsafe { nan_inps.free() }
	}
	if _ := sess.run_into(&ctx, nan_inps, mut dst_mv, mut budget) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}

	mut tiny_budget := make_inf_budget(8)
	defer {
		tiny_budget.destroy()
	}
	if _ := sess.run_into(&ctx, inps, mut dst_mv, mut tiny_budget) {
		assert false
	} else {
		assert errors.code_of(err) == err_budget_exceeded
		assert errors.category_of(err) == .limit_exceeded
		errors.destroy_error(err)
	}

	mut root_ctx := bctx.background()
	defer {
		root_ctx.destroy()
	}
	mut cctx, mut cancel := bctx.with_cancel_bounded(mut root_ctx, 4, 4) or { panic(err) }
	defer {
		cancel.close()
		cctx.destroy()
	}
	cancel.cancel()
	if _ := sess.run_into(&cctx, inps, mut dst_mv, mut budget) {
		assert false
	} else {
		assert errors.code_of(err) == err_canceled
		assert errors.category_of(err) == .canceled
		errors.destroy_error(err)
	}

	sess.close() or { panic(err) }
	assert !sess.is_valid()
	if _ := sess.run_into(&ctx, inps, mut dst_mv, mut budget) {
		assert false
	} else {
		assert errors.code_of(err) == err_closed
		assert errors.category_of(err) == .closed
		errors.destroy_error(err)
	}
}
