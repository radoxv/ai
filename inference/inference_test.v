module inference

import ai
import ai.models
import base.context as bctx
import base.errors
import base.resources
import math
import sync
import tensor
import time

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

struct InfManualClock {
mut:
	now_ns u64
}

fn inf_manual_clock_now(user_data voidptr) u64 {
	st := unsafe { &InfManualClock(user_data) }
	return st.now_ns
}

struct AdvancingProviderState {
mut:
	clk        &InfManualClock = unsafe { nil }
	advance_ns u64
	calls      int
}

fn advancing_provider_run(self voidptr, ctx &bctx.Context, inputs []TensorInput, mut dst tensor.TensorMutView[f64], opts InferenceOptions) ! {
	_ = ctx
	_ = inputs
	_ = opts
	mut st := unsafe { &AdvancingProviderState(self) }
	st.calls++
	if st.clk != unsafe { nil } {
		st.clk.now_ns += st.advance_ns
	}
	if !dst.is_empty() && dst.rank() == 1 {
		n := dst.shape().dim(0)!
		for i := i64(0); i < n; i++ {
			dst.set_1d(i, f64(i + 1))!
		}
	}
}

fn noop_finite_provider_run(self voidptr, ctx &bctx.Context, inputs []TensorInput, mut dst tensor.TensorMutView[f64], opts InferenceOptions) ! {
	_ = self
	_ = ctx
	_ = inputs
	_ = dst
	_ = opts
}

struct ConcurrentLeaseWorker {
	sess   &Session = unsafe { nil }
	x_view tensor.TensorView[f64]
	iters  int
mut:
	budget    &resources.Budget = unsafe { nil }
	wg        &sync.WaitGroup   = unsafe { nil }
	ok_cnt    int
	bud_cnt   int
	other_err int
}

fn run_concurrent_lease_worker(arg voidptr) {
	mut w := unsafe { &ConcurrentLeaseWorker(arg) }
	defer {
		w.wg.done()
	}
	ctx := bctx.background()
	inp := bind_view('x', w.x_view) or { return }
	inps := [inp]
	defer {
		unsafe { inps.free() }
	}
	for _ in 0 .. w.iters {
		if mut out := w.sess.run_owned(&ctx, inps, mut w.budget) {
			if out.reserved_bytes() == u64(1024 * 8) {
				w.ok_cnt++
			}
			out.destroy()
		} else {
			if errors.code_of(err) == err_budget_exceeded {
				w.bud_cnt++
			} else {
				w.other_err++
			}
			errors.destroy_error(err)
		}
	}
}

fn test_rm02_run_owned_lease_lifetime_and_zero_clone_finite_scan() ! {
	artifact := [u8(7), 8, 9, 10]
	defer {
		unsafe { artifact.free() }
	}
	art_dig := ai.digest_bytes(artifact)
	mut pol := make_inf_policy()
	defer {
		unsafe {
			pol.allowed_licenses.free()
			pol.allowed_quantizations.free()
		}
	}
	in_shp := tensor.shape_1d(1)!
	out_shp := tensor.shape_1d(1024)!
	mut man := make_inf_manifest(artifact, in_shp, out_shp)
	defer {
		free_manifest_slices(mut man)
	}
	mut adv_st := AdvancingProviderState{}
	pref := InferenceProviderRef{
		self:                   voidptr(&adv_st)
		run_fn:                 advancing_provider_run
		loaded_artifact_digest: art_dig
		descriptor:             make_inf_descriptor()
	}
	mut sess := new_session(man, artifact, pol, pref, make_inf_options())!
	defer {
		sess.destroy()
	}
	x_data := [1.0]
	defer {
		unsafe { x_data.free() }
	}
	mut x_t := tensor.from_slice(x_data, in_shp, .row_major)!
	defer {
		x_t.destroy()
	}
	inp := bind_view('x', x_t.as_view()!)!
	inps := [inp]
	defer {
		unsafe { inps.free() }
	}
	ctx := bctx.background()

	// Exact logical quota oracle: 1024 f64 == 8192 B, single-owner lease, zero double-charging.
	mut budget := resources.new_budget(resources.BudgetOptions{
		limits:            resources.Limits{
			soft: resources.finite_limit(8192)
			hard: resources.finite_limit(8192)
		}
		max_active_leases: 4
	})!
	defer {
		budget.destroy()
	}
	mut out1 := sess.run_owned(&ctx, inps, mut budget)!
	assert out1.is_valid()
	assert out1.bytes_used == u64(8192)
	assert out1.reserved_bytes() == u64(8192)
	assert budget.used() == u64(8192)
	assert budget.active_leases() == u64(1)

	// 2nd concurrent output must fail closed with 150708 while out1 lives.
	if mut out_fail := sess.run_owned(&ctx, inps, mut budget) {
		out_fail.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_budget_exceeded
		assert errors.category_of(err) == .limit_exceeded
		errors.destroy_error(err)
	}
	assert budget.used() == u64(8192)

	// Releasing out1 restores exact quota; double destroy() is idempotent.
	out1.destroy()
	assert !out1.is_valid()
	assert out1.reserved_bytes() == u64(0)
	assert budget.used() == u64(0)
	assert budget.active_leases() == u64(0)
	out1.destroy()
	assert budget.used() == u64(0)

	mut out2 := sess.run_owned(&ctx, inps, mut budget)!
	assert out2.reserved_bytes() == u64(8192)
	assert budget.used() == u64(8192)
	out2.destroy()
	assert budget.used() == u64(0)
	assert budget.active_leases() == u64(0)

	// Rollback on provider failure after partial write releases lease atomically.
	dirty_ref := InferenceProviderRef{
		self:                   voidptr(&adv_st)
		run_fn:                 failing_dirty_provider_run
		loaded_artifact_digest: art_dig
		descriptor:             make_inf_descriptor()
	}
	mut dirty_sess := new_session(man, artifact, pol, dirty_ref, make_inf_options())!
	defer {
		dirty_sess.destroy()
	}
	if mut out_err := dirty_sess.run_owned(&ctx, inps, mut budget) {
		out_err.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_provider_failed
		errors.destroy_error(err)
	}
	assert budget.used() == u64(0)
	assert budget.active_leases() == u64(0)

	// Empty output shape (0 bytes): succeeds without calling budget.acquire(0).
	empty_shp := tensor.shape_2d(0, 4)!
	mut man_empty := make_inf_manifest(artifact, in_shp, empty_shp)
	defer {
		free_manifest_slices(mut man_empty)
	}
	mut dummy := 1
	noop_ref := InferenceProviderRef{
		self:                   voidptr(&dummy)
		run_fn:                 noop_finite_provider_run
		loaded_artifact_digest: art_dig
		descriptor:             make_inf_descriptor()
	}
	mut sess_empty := new_session(man_empty, artifact, pol, noop_ref, make_inf_options())!
	defer {
		sess_empty.destroy()
	}
	mut out_empty := sess_empty.run_owned(&ctx, inps, mut budget)!
	assert out_empty.bytes_used == u64(0)
	assert out_empty.reserved_bytes() == u64(0)
	assert budget.used() == u64(0)
	assert budget.active_leases() == u64(0)
	out_empty.destroy()

	// Zero-clone finite_scan edge cases:
	// 1) Rank-0 scalar finite & NaN.
	sc_ok_data := [3.25]
	defer {
		unsafe { sc_ok_data.free() }
	}
	mut sc_ok := tensor.from_slice(sc_ok_data, tensor.scalar_shape(), .row_major)!
	defer {
		sc_ok.destroy()
	}
	check_view_finite(sc_ok.as_view()!, &ctx)!
	sc_nan_data := [math.nan()]
	defer {
		unsafe { sc_nan_data.free() }
	}
	mut sc_nan := tensor.from_slice(sc_nan_data, tensor.scalar_shape(), .row_major)!
	defer {
		sc_nan.destroy()
	}
	if _ := check_view_finite(sc_nan.as_view()!, &ctx) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}

	// 2) Transposed 3D view with trailing NaN -> 150707 with 0 O(N) clone.
	shp3 := tensor.shape_3d(4, 5, 6)!
	mut t3 := tensor.zeros[f64](shp3, .row_major)!
	defer {
		t3.destroy()
	}
	mut t3_mv := t3.as_mut_view()!
	t3_mv.set_3d(3, 4, 5, math.nan())!
	axes3 := [2, 0, 1]
	defer {
		unsafe { axes3.free() }
	}
	t3_trans := t3.transpose(axes3)!
	mut man3 := make_inf_manifest(artifact, t3_trans.shape(), in_shp)
	defer {
		free_manifest_slices(mut man3)
	}
	mut sess3 := new_session(man3, artifact, pol, noop_ref, make_inf_options())!
	defer {
		sess3.destroy()
	}
	inp3 := bind_view('x', t3_trans)!
	inps3 := [inp3]
	defer {
		unsafe { inps3.free() }
	}
	if mut out3 := sess3.run_owned(&ctx, inps3, mut budget) {
		out3.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}

	// 3) Transposed 4D view with trailing +Inf -> 150707.
	shp4 := tensor.shape_4d(2, 3, 4, 5)!
	mut t4 := tensor.zeros[f64](shp4, .row_major)!
	defer {
		t4.destroy()
	}
	axes4 := [3, 1, 2, 0]
	defer {
		unsafe { axes4.free() }
	}
	t4_trans_ok := t4.transpose(axes4)!
	check_view_finite(t4_trans_ok, &ctx)!
	mut t4_mv := t4.as_mut_view()!
	idx4 := [1, 2, 3, 4]
	defer {
		unsafe { idx4.free() }
	}
	t4_mv.set(idx4, math.inf(1))!
	t4_trans_bad := t4.transpose(axes4)!
	if _ := check_view_finite(t4_trans_bad, &ctx) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}

	// 4) Negative-stride flipped view -> detects NaN without cloning.
	flip_data := [1.0, 2.0, math.nan(), 4.0]
	defer {
		unsafe { flip_data.free() }
	}
	mut t_flip := tensor.from_slice(flip_data, tensor.shape_1d(4)!, .row_major)!
	defer {
		t_flip.destroy()
	}
	fv := t_flip.as_view()!.flip_axis(0)!
	if _ := check_view_finite(fv, &ctx) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}

	// 5) Zero-stride broadcast view (1 -> 1000x1000x1000): O(1) scan without O(N) clone!
	bc_ok_data := [2.5]
	defer {
		unsafe { bc_ok_data.free() }
	}
	mut t_bc_ok := tensor.from_slice(bc_ok_data, tensor.shape_1d(1)!, .row_major)!
	defer {
		t_bc_ok.destroy()
	}
	big_bc_shp := tensor.shape_3d(1000, 1000, 1000)!
	bc_ok_v := t_bc_ok.as_view()!.broadcast_to(big_bc_shp)!
	check_view_finite(bc_ok_v, &ctx)!
	bc_nan_data := [math.nan()]
	defer {
		unsafe { bc_nan_data.free() }
	}
	mut t_bc_nan := tensor.from_slice(bc_nan_data, tensor.shape_1d(1)!, .row_major)!
	defer {
		t_bc_nan.destroy()
	}
	bc_nan_v := t_bc_nan.as_view()!.broadcast_to(big_bc_shp)!
	if _ := check_view_finite(bc_nan_v, &ctx) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}

	// 6) Concurrent 2-session lease lifecycle on shared Budget (two distinct Session instances).
	mut conc_sess_a := []Session{len: 1, cap: 1}
	conc_sess_a[0] = new_session(man, artifact, pol, pref, make_inf_options())!
	defer {
		conc_sess_a[0].destroy()
		unsafe { conc_sess_a.free() }
	}
	mut conc_sess_b := []Session{len: 1, cap: 1}
	conc_sess_b[0] = new_session(man, artifact, pol, pref, make_inf_options())!
	defer {
		conc_sess_b[0].destroy()
		unsafe { conc_sess_b.free() }
	}
	mut sb_box := []resources.Budget{len: 1, cap: 1}
	sb_box[0] = resources.new_budget(resources.BudgetOptions{
		limits:            resources.Limits{
			soft: resources.finite_limit(8192)
			hard: resources.finite_limit(8192)
		}
		max_active_leases: 4
	})!
	defer {
		sb_box[0].destroy()
		unsafe { sb_box.free() }
	}
	mut wg_box := []sync.WaitGroup{len: 1, cap: 1}
	wg_box[0].init()
	wg_box[0].add(2)
	defer {
		unsafe { wg_box.free() }
	}
	mut workers := []ConcurrentLeaseWorker{len: 2, cap: 2}
	defer {
		unsafe { workers.free() }
	}
	workers[0] = ConcurrentLeaseWorker{
		sess:   unsafe { &conc_sess_a[0] }
		x_view: x_t.as_view()!
		iters:  25
		budget: unsafe { &sb_box[0] }
		wg:     unsafe { &wg_box[0] }
	}
	workers[1] = ConcurrentLeaseWorker{
		sess:   unsafe { &conc_sess_b[0] }
		x_view: x_t.as_view()!
		iters:  25
		budget: unsafe { &sb_box[0] }
		wg:     unsafe { &wg_box[0] }
	}
	t1 := spawn run_concurrent_lease_worker(voidptr(unsafe { &workers[0] }))
	t2 := spawn run_concurrent_lease_worker(voidptr(unsafe { &workers[1] }))
	wg_box[0].wait()
	t1.wait()
	t2.wait()
	assert workers[0].other_err == 0 && workers[1].other_err == 0
	assert workers[0].ok_cnt + workers[0].bud_cnt == 25
	assert workers[1].ok_cnt + workers[1].bud_cnt == 25
	assert workers[0].ok_cnt + workers[1].ok_cnt > 0
	assert sb_box[0].used() == u64(0)
	assert sb_box[0].active_leases() == u64(0)
}

fn test_rm03_run_timed_deadlines_precision_dtype_and_overflow() ! {
	artifact := [u8(11), 12, 13, 14]
	defer {
		unsafe { artifact.free() }
	}
	art_dig := ai.digest_bytes(artifact)
	mut pol := make_inf_policy()
	defer {
		unsafe {
			pol.allowed_licenses.free()
			pol.allowed_quantizations.free()
		}
	}
	in_shp := tensor.shape_1d(2)!
	out_shp := tensor.shape_1d(2)!
	mut man := make_inf_manifest(artifact, in_shp, out_shp)
	defer {
		free_manifest_slices(mut man)
	}
	x_data := [1.0, 2.0]
	defer {
		unsafe { x_data.free() }
	}
	mut x_t := tensor.from_slice(x_data, in_shp, .row_major)!
	defer {
		x_t.destroy()
	}
	inp := bind_view('x', x_t.as_view()!)!
	inps := [inp]
	defer {
		unsafe { inps.free() }
	}
	mut budget := make_inf_budget(4096)
	defer {
		budget.destroy()
	}
	ctx_opts := bctx.ContextOptions{
		max_callbacks: 4
		max_children:  4
	}

	// 1. Parent deadline 3 ms vs opts.timeout_ms = 10 ms + provider advancing 4 ms returning ok:
	//    must fail with 150712 and leave sentinel dst untouched (and release lease on run_timed).
	mut clk := InfManualClock{
		now_ns: 1_000_000_000
	}
	clk_src := bctx.new_monotonic_source(inf_manual_clock_now, voidptr(&clk), 1)!
	mut root_clk := bctx.background_with_clock(clk_src)!
	defer {
		root_clk.destroy()
	}
	mut parent_3ms, mut parent_cancel := bctx.with_timeout(mut root_clk, 3 * time.millisecond,
		ctx_opts)!
	defer {
		parent_cancel.close()
		parent_3ms.destroy()
	}
	mut adv_st := AdvancingProviderState{
		clk:        &clk
		advance_ns: u64(4) * u64(1_000_000)
	}
	adv_ref := InferenceProviderRef{
		self:                   voidptr(&adv_st)
		run_fn:                 advancing_provider_run
		loaded_artifact_digest: art_dig
		descriptor:             make_inf_descriptor()
	}
	opts_10ms := InferenceOptions{
		batch_size:       1
		precision:        .fp64_strict
		fp_mode:          .strict
		nan_policy:       .reject
		max_memory_bytes: 1024 * 1024
		timeout_ms:       10
		device:           tensor.cpu_device()
	}
	mut sess_timed := new_session(man, artifact, pol, adv_ref, opts_10ms)!
	defer {
		sess_timed.destroy()
	}
	dst_sentinel := [77.0, 88.0]
	defer {
		unsafe { dst_sentinel.free() }
	}
	mut dst_t := tensor.from_slice(dst_sentinel, out_shp, .row_major)!
	defer {
		dst_t.destroy()
	}
	mut dst_mv := dst_t.as_mut_view()!
	if _ := sess_timed.run_into_timed(mut parent_3ms, inps, mut dst_mv, mut budget, ctx_opts) {
		assert false
	} else {
		assert errors.code_of(err) == err_deadline_exceeded
		assert errors.category_of(err) == .timeout
		errors.destroy_error(err)
	}
	assert (dst_t.at_1d(0)!) == 77.0 && (dst_t.at_1d(1)!) == 88.0
	assert budget.used() == u64(0)

	// Fresh parent with 3 ms deadline tested via run_timed (must also roll back lease).
	clk.now_ns = 2_000_000_000
	mut parent_3ms_b, mut parent_cancel_b := bctx.with_timeout(mut root_clk, 3 * time.millisecond,
		ctx_opts)!
	defer {
		parent_cancel_b.close()
		parent_3ms_b.destroy()
	}
	if mut out_to := sess_timed.run_timed(mut parent_3ms_b, inps, mut budget, ctx_opts) {
		out_to.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_deadline_exceeded
		assert errors.category_of(err) == .timeout
		errors.destroy_error(err)
	}
	assert budget.used() == u64(0)
	assert budget.active_leases() == u64(0)

	// 2. timeout_ms overflow rejected by InferenceOptions.validate() -> 150701.
	bad_to_opts := InferenceOptions{
		batch_size:       1
		precision:        .fp64_strict
		fp_mode:          .strict
		nan_policy:       .reject
		max_memory_bytes: 4096
		timeout_ms:       max_timeout_ms + 1
		device:           tensor.cpu_device()
	}
	if _ := bad_to_opts.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		errors.destroy_error(err)
	}

	// 3. Monotonic clock now_ns + timeout u64 overflow -> 150701; zero ContextOptions -> 150701.
	clk.now_ns = max_u64 - u64(1_000_000)
	if mut out_ov := sess_timed.run_timed(mut root_clk, inps, mut budget, ctx_opts) {
		out_ov.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		errors.destroy_error(err)
	}
	clk.now_ns = 3_000_000_000
	if mut out_zopts := sess_timed.run_timed(mut root_clk, inps, mut budget, bctx.ContextOptions{}) {
		out_zopts.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		errors.destroy_error(err)
	}

	// 4. Parent child slot exhaustion -> 150708.
	mut tight_parent, mut tight_cancel := bctx.with_cancel(mut root_clk, bctx.ContextOptions{
		max_callbacks: 1
		max_children:  1
	})!
	defer {
		tight_cancel.close()
		tight_parent.destroy()
	}
	mut held_child, mut held_cancel := bctx.with_cancel(mut tight_parent, ctx_opts)!
	defer {
		held_cancel.close()
		held_child.destroy()
	}
	if mut out_full := sess_timed.run_timed(mut tight_parent, inps, mut budget, ctx_opts) {
		out_full.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_budget_exceeded
		assert errors.category_of(err) == .limit_exceeded
		errors.destroy_error(err)
	}

	// 5. Dtype, precision, and device negotiation -> 150706 with 0 provider iterations!
	adv_st.calls = 0
	adv_st.advance_ns = 0
	f32_ins := [
		models.TensorSpec{
			name:         'x'
			shape:        in_shp
			dtype:        .f32
			order:        .row_major
			quantization: .fp64
		},
	]
	defer {
		unsafe { f32_ins.free() }
	}
	f64_outs := [
		models.TensorSpec{
			name:         'y'
			shape:        out_shp
			dtype:        .f64
			order:        .row_major
			quantization: .fp64
		},
	]
	defer {
		unsafe { f64_outs.free() }
	}
	man_f32 := make_inf_manifest_into(artifact, f32_ins, f64_outs)
	mut sess_f32 := new_session(man_f32, artifact, pol, adv_ref, opts_10ms)!
	defer {
		sess_f32.destroy()
	}
	if mut out_f32 := sess_f32.run_timed(mut root_clk, inps, mut budget, ctx_opts) {
		out_f32.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_dtype_mismatch
		errors.destroy_error(err)
	}
	assert adv_st.calls == 0

	// Output dtype mismatch (.f32) -> 150706 with 0 provider iterations.
	f64_ins := [
		models.TensorSpec{
			name:         'x'
			shape:        in_shp
			dtype:        .f64
			order:        .row_major
			quantization: .fp64
		},
	]
	defer {
		unsafe { f64_ins.free() }
	}
	f32_outs := [
		models.TensorSpec{
			name:         'y'
			shape:        out_shp
			dtype:        .f32
			order:        .row_major
			quantization: .fp64
		},
	]
	defer {
		unsafe { f32_outs.free() }
	}
	man_out_f32 := make_inf_manifest_into(artifact, f64_ins, f32_outs)
	mut sess_out_f32 := new_session(man_out_f32, artifact, pol, adv_ref, opts_10ms)!
	defer {
		sess_out_f32.destroy()
	}
	if mut out_of32 := sess_out_f32.run_timed(mut root_clk, inps, mut budget, ctx_opts) {
		out_of32.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_dtype_mismatch
		errors.destroy_error(err)
	}
	assert adv_st.calls == 0

	// LinearModelProvider with .fp32_standard -> 150706.
	w_shp := tensor.shape_2d(2, 2)!
	w_eye_data := [1.0, 0.0, 0.0, 1.0]
	defer {
		unsafe { w_eye_data.free() }
	}
	mut w_t := tensor.from_slice(w_eye_data, w_shp, .row_major)!
	defer {
		w_t.destroy()
	}
	b_zero_data := [0.0, 0.0]
	defer {
		unsafe { b_zero_data.free() }
	}
	mut b_t := tensor.from_slice(b_zero_data, out_shp, .row_major)!
	defer {
		b_t.destroy()
	}
	mut lin_prov := new_linear_provider(w_t.as_view()!, b_t.as_view()!, art_dig, make_inf_descriptor())!
	defer {
		lin_prov.destroy()
	}
	fp32_opts := InferenceOptions{
		batch_size:       1
		precision:        .fp32_standard
		fp_mode:          .strict
		nan_policy:       .reject
		max_memory_bytes: 1024 * 1024
		timeout_ms:       5000
		device:           tensor.cpu_device()
	}
	mut sess_fp32_prec := new_session(man, artifact, pol, linear_provider_ref(&lin_prov),
		fp32_opts)!
	defer {
		sess_fp32_prec.destroy()
	}
	if mut out_fp32p := sess_fp32_prec.run_timed(mut root_clk, inps, mut budget, ctx_opts) {
		out_fp32p.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_dtype_mismatch
		errors.destroy_error(err)
	}

	// Custom provider with incompatible precision (.fp32_standard / .quantized_i8) rejected BEFORE compute (0 calls).
	adv_st.calls = 0
	mut sess_custom_fp32 := new_session(man, artifact, pol, adv_ref, fp32_opts)!
	defer {
		sess_custom_fp32.destroy()
	}
	if mut out_cfp32 := sess_custom_fp32.run_timed(mut root_clk, inps, mut budget, ctx_opts) {
		out_cfp32.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_dtype_mismatch
		errors.destroy_error(err)
	}
	assert adv_st.calls == 0

	q8_opts := InferenceOptions{
		...fp32_opts
		precision: .quantized_i8
	}
	mut sess_custom_q8 := new_session(man, artifact, pol, adv_ref, q8_opts)!
	defer {
		sess_custom_q8.destroy()
	}
	if mut out_cq8 := sess_custom_q8.run_timed(mut root_clk, inps, mut budget, ctx_opts) {
		out_cq8.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_dtype_mismatch
		errors.destroy_error(err)
	}
	assert adv_st.calls == 0

	// Session timeout shorter than parent deadline (session=2 ms vs parent=20 ms, provider advances 3 ms -> 150712).
	clk.now_ns = 4_000_000_000
	mut parent_20ms, mut cancel_20ms := bctx.with_timeout(mut root_clk, 20 * time.millisecond,
		ctx_opts)!
	defer {
		cancel_20ms.close()
		parent_20ms.destroy()
	}
	adv_st.advance_ns = u64(3) * u64(1_000_000)
	opts_2ms := InferenceOptions{
		...opts_10ms
		timeout_ms: 2
	}
	mut sess_2ms := new_session(man, artifact, pol, adv_ref, opts_2ms)!
	defer {
		sess_2ms.destroy()
	}
	if mut out_2ms := sess_2ms.run_timed(mut parent_20ms, inps, mut budget, ctx_opts) {
		out_2ms.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_deadline_exceeded
		errors.destroy_error(err)
	}
	assert budget.used() == u64(0)
	adv_st.advance_ns = 0
	adv_st.calls = 0

	// Non-CPU device rejected with 150706 and 0 provider calls.
	cuda_dev := tensor.new_device(.cuda, 0)!
	gpu_opts := InferenceOptions{
		batch_size:       1
		precision:        .fp64_strict
		fp_mode:          .strict
		nan_policy:       .reject
		max_memory_bytes: 1024 * 1024
		timeout_ms:       5000
		device:           cuda_dev
	}
	mut sess_gpu := new_session(man, artifact, pol, adv_ref, gpu_opts)!
	defer {
		sess_gpu.destroy()
	}
	if mut out_gpu := sess_gpu.run_timed(mut root_clk, inps, mut budget, ctx_opts) {
		out_gpu.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_dtype_mismatch
		errors.destroy_error(err)
	}
	assert adv_st.calls == 0

	// 6. 1000 timed/canceled calls leave parent child slots and budget.used() completely invariant.
	mut loop_parent, mut loop_cancel := bctx.with_cancel(mut root_clk, bctx.ContextOptions{
		max_callbacks: 2
		max_children:  2
	})!
	defer {
		loop_cancel.close()
		loop_parent.destroy()
	}
	mut sess_ok_timed := new_session(man, artifact, pol, linear_provider_ref(&lin_prov), opts_10ms)!
	defer {
		sess_ok_timed.destroy()
	}
	for _ in 0 .. 1000 {
		mut o := sess_ok_timed.run_timed(mut loop_parent, inps, mut budget, ctx_opts)!
		assert o.reserved_bytes() == u64(16)
		o.destroy()
	}
	assert budget.used() == u64(0)
	assert budget.active_leases() == u64(0)
	loop_cancel.cancel()
	for _ in 0 .. 1000 {
		if mut oc := sess_ok_timed.run_timed(mut loop_parent, inps, mut budget, ctx_opts) {
			oc.destroy()
			assert false
		} else {
			assert errors.code_of(err) == err_canceled
			errors.destroy_error(err)
		}
	}
	assert budget.used() == u64(0)
	assert budget.active_leases() == u64(0)
}
