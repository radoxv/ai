module training

import ai
import ai.models
import base.context as bctx
import base.errors
import linalg.autodiff
import math
import tensor

struct LinearLossCtx {
	x      []f64
	target f64
}

fn eval_linear_loss(w []f64, user_data voidptr) !f64 {
	c := unsafe { &LinearLossCtx(user_data) }
	mut dot := 0.0
	for i := 0; i < w.len; i++ {
		dot += w[i] * c.x[i]
	}
	diff := dot - c.target
	return 0.5 * diff * diff
}

fn default_opt() OptimizerSpec {
	return OptimizerSpec{
		kind:          .sgd
		learning_rate: 0.1
		weight_decay:  0.0
		beta1:         0.0
		beta2:         0.0
		eps:           1e-8
		max_grad_norm: 10.0
		precision:     .fp64
	}
}

fn test_optimizer_and_split_validation() ! {
	assert !guarantees_cross_hardware_reproducibility()

	bad_opt := OptimizerSpec{}
	if _ := bad_opt.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}

	d_train := ai.digest_str('train-split')
	d_test := ai.digest_str('test-split')
	train_ids := ['id1', 'id2']
	val_ids := ['id3']
	test_ids := ['id2', 'id4']
	defer {
		unsafe {
			(&array(&train_ids)).free()
			(&array(&val_ids)).free()
			(&array(&test_ids)).free()
		}
	}
	bad_split := DatasetSplitSpec{
		train_ids:    train_ids
		val_ids:      val_ids
		test_ids:     test_ids
		train_digest: d_train
		test_digest:  d_test
	}
	if _ := bad_split.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_data_leakage
		assert errors.category_of(err) == .conflict
		errors.destroy_error(err)
	}

	ok_test_ids := ['id4', 'id5']
	defer {
		unsafe { (&array(&ok_test_ids)).free() }
	}
	good_split := DatasetSplitSpec{
		train_ids:    train_ids
		val_ids:      val_ids
		test_ids:     ok_test_ids
		train_digest: d_train
		test_digest:  d_test
	}
	good_split.validate()!
}

fn test_autodiff_step_reduces_loss_and_matches_finite_diff() ! {
	mut ctx := bctx.background()
	defer {
		ctx.destroy()
	}
	x := [2.0, -1.0]
	defer {
		unsafe { (&array(&x)).free() }
	}
	target := 3.0
	mut w := [0.5, 0.5]
	defer {
		unsafe { (&array(&w)).free() }
	}
	opt := default_opt()

	// Verify analytic autodiff gradient matches central finite-difference oracle.
	lctx := LinearLossCtx{
		x:      x
		target: target
	}
	mut analytic_g := []f64{len: w.len, cap: w.len}
	defer {
		unsafe { analytic_g.free() }
	}
	for j := 0; j < w.len; j++ {
		mut dot_d := autodiff.dual_const(0.0)
		for i := 0; i < w.len; i++ {
			wi := if i == j { autodiff.dual_var(w[i]) } else { autodiff.dual_const(w[i]) }
			xi := autodiff.dual_const(x[i])
			dot_d = dot_d.add(wi.mul(xi))
		}
		diff_d := dot_d.sub(autodiff.dual_const(target))
		loss_d := diff_d.mul(diff_d).scale(0.5)
		analytic_g[j] = loss_d.deriv
	}
	fd_cfg := autodiff.strict_gradient_check_config(1e-6, 1e-6, 1e-6)!
	fd_rep := autodiff.check_gradient(eval_linear_loss, w, analytic_g, &lctx, fd_cfg)!
	assert fd_rep.passed

	rep1 := fit_reference_linear_step(&ctx, x, target, mut w, opt, .reject)!
	rep2 := fit_reference_linear_step(&ctx, x, target, mut w, opt, .reject)!
	assert rep2.loss < rep1.loss
	assert !rep1.clipped

	// NaN input rejected atomically without mutating weights.
	w_before := [w[0], w[1]]
	defer {
		unsafe { (&array(&w_before)).free() }
	}
	nan_x := [math.nan(), 1.0]
	defer {
		unsafe { (&array(&nan_x)).free() }
	}
	if _ := fit_reference_linear_step(&ctx, nan_x, target, mut w, opt, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}
	assert w[0] == w_before[0] && w[1] == w_before[1]
}

fn test_checkpoint_and_adapter_weights() ! {
	base_d := ai.digest_str('base-model-v1')
	other_d := ai.digest_str('other-model-v2')
	cfg := TrainingConfig{
		job_id:            'job-1'
		base_model_digest: base_d
		backend_id:        'local-cpu'
		seed:              42
		max_steps:         100
		batch_size:        4
		checkpoint_every:  10
		optimizer:         default_opt()
		nan_policy:        .reject
	}
	w := [1.0, 2.0, 3.0]
	defer {
		unsafe { (&array(&w)).free() }
	}
	ckpt := make_checkpoint(cfg, 10, 1, 0.25, w)!
	assert ckpt.is_valid()
	ckpt.verify_integrity(base_d)!

	if _ := ckpt.verify_integrity(other_d) {
		assert false
	} else {
		assert errors.code_of(err) == err_digest_mismatch
		assert errors.category_of(err) == .corrupt
		errors.destroy_error(err)
	}

	a_data := [0.1, 0.2, 0.3, 0.4]
	b_data := [0.5, 0.6, 0.7, 0.8]
	defer {
		unsafe {
			(&array(&a_data)).free()
			(&array(&b_data)).free()
		}
	}
	a_shape := tensor.shape_2d(2, 2)!
	b_shape := tensor.shape_2d(2, 2)!
	a_view := tensor.reshape_view_slice[f64](a_data, a_shape, .row_major)!
	b_view := tensor.reshape_view_slice[f64](b_data, b_shape, .row_major)!

	mut adapter := new_adapter_weights('lora-1', base_d, .permissive_oss, 2, 4.0, a_view,
		b_view)!
	defer {
		adapter.destroy()
		adapter.destroy()
	}
	assert adapter.is_valid()

	in_shape := tensor.shape_2d(1, 2)!
	inputs := [
		models.TensorSpec{
			name:         'input'
			shape:        in_shape
			dtype:        .f64
			order:        .row_major
			quantization: .fp64
		},
	]
	outputs := [
		models.TensorSpec{
			name:         'output'
			shape:        in_shape
			dtype:        .f64
			order:        .row_major
			quantization: .fp64
		},
	]
	defer {
		unsafe {
			(&array(&inputs)).free()
			(&array(&outputs)).free()
		}
	}

	ok_manifest := models.Manifest{
		model_id:            'm1'
		version:             '1.0.0'
		format_version:      1
		artifact_digest:     base_d
		artifact_size_bytes: 1024
		tokenizer_id:        'tok1'
		tokenizer_digest:    ai.digest_str('tok1')
		quantization:        .fp64
		license:             models.ModelLicense{
			spdx_id:                'MIT'
			class:                  .permissive_oss
			origin_url:             'https://example.com/m1'
			commercial_allowed:     true
			redistribution_allowed: true
		}
		inputs:              inputs
		outputs:             outputs
		max_context_tokens:  2048
	}
	adapter.verify_compatible(&ok_manifest)!

	bad_lic_manifest := models.Manifest{
		model_id:            'm1'
		version:             '1.0.0'
		format_version:      1
		artifact_digest:     base_d
		artifact_size_bytes: 1024
		tokenizer_id:        'tok1'
		tokenizer_digest:    ai.digest_str('tok1')
		quantization:        .fp64
		license:             models.ModelLicense{
			spdx_id:                'Proprietary'
			class:                  .proprietary_commercial
			origin_url:             'https://example.com/m1'
			commercial_allowed:     true
			redistribution_allowed: false
		}
		inputs:              inputs
		outputs:             outputs
		max_context_tokens:  2048
	}
	if _ := adapter.verify_compatible(&bad_lic_manifest) {
		assert false
	} else {
		assert errors.code_of(err) == err_license_mismatch
		assert errors.category_of(err) == .conflict
		errors.destroy_error(err)
	}
}

fn test_checkpoint_digest_covers_all_optimizer_fields_and_sgd_only() ! {
	base_d := ai.digest_str('base-model-ckpt')
	opt := OptimizerSpec{
		kind:          .adamw
		learning_rate: 1e-3
		weight_decay:  0.01
		beta1:         0.9
		beta2:         0.999
		eps:           1e-8
		max_grad_norm: 1.0
		precision:     .fp64
	}
	cfg := TrainingConfig{
		job_id:            'job-ckpt'
		base_model_digest: base_d
		backend_id:        'cpu-ref'
		seed:              42
		max_steps:         10
		batch_size:        2
		checkpoint_every:  5
		optimizer:         opt
		nan_policy:        .reject
	}
	weights := [0.5, -0.25]
	defer {
		unsafe { weights.free() }
	}
	ckpt := make_checkpoint(cfg, 1, 0, 0.125, weights)!
	ckpt.verify_integrity(base_d)!

	mut mutated_wd := ckpt
	mutated_wd = TrainingCheckpoint{
		...ckpt
		optimizer: OptimizerSpec{
			...opt
			weight_decay: 0.02
		}
	}
	if _ := mutated_wd.verify_integrity(base_d) {
		assert false
	} else {
		assert errors.code_of(err) == err_digest_mismatch
		errors.destroy_error(err)
	}

	mutated_b1 := TrainingCheckpoint{
		...ckpt
		optimizer: OptimizerSpec{
			...opt
			beta1: 0.85
		}
	}
	if _ := mutated_b1.verify_integrity(base_d) {
		assert false
	} else {
		assert errors.code_of(err) == err_digest_mismatch
		errors.destroy_error(err)
	}

	mutated_b2 := TrainingCheckpoint{
		...ckpt
		optimizer: OptimizerSpec{
			...opt
			beta2: 0.99
		}
	}
	if _ := mutated_b2.verify_integrity(base_d) {
		assert false
	} else {
		assert errors.code_of(err) == err_digest_mismatch
		errors.destroy_error(err)
	}

	mutated_eps := TrainingCheckpoint{
		...ckpt
		optimizer: OptimizerSpec{
			...opt
			eps: 1e-6
		}
	}
	if _ := mutated_eps.verify_integrity(base_d) {
		assert false
	} else {
		assert errors.code_of(err) == err_digest_mismatch
		errors.destroy_error(err)
	}

	mutated_gn := TrainingCheckpoint{
		...ckpt
		optimizer: OptimizerSpec{
			...opt
			max_grad_norm: 2.0
		}
	}
	if _ := mutated_gn.verify_integrity(base_d) {
		assert false
	} else {
		assert errors.code_of(err) == err_digest_mismatch
		errors.destroy_error(err)
	}

	mutated_prec := TrainingCheckpoint{
		...ckpt
		optimizer: OptimizerSpec{
			...opt
			precision: .fp32
		}
	}
	if _ := mutated_prec.verify_integrity(base_d) {
		assert false
	} else {
		assert errors.code_of(err) == err_digest_mismatch
		errors.destroy_error(err)
	}

	// fit_reference_linear_step rejects .adamw with err_invalid_config.
	ctx := bctx.background()
	x := [1.0, 2.0]
	defer {
		unsafe { x.free() }
	}
	mut w_step := [0.1, 0.2]
	defer {
		unsafe { w_step.free() }
	}
	if _ := fit_reference_linear_step(&ctx, x, 1.0, mut w_step, opt, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		errors.destroy_error(err)
	}
}
