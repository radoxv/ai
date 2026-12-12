// Module training implements leak-free dataset split validation, SHA-256
// training checkpoints, base-model-bound LoRA-style AdapterWeights, external
// TrainerProviderRef boundaries, and a pure-V linalg.autodiff reference step.
module training

import ai
import ai.models
import base.context as bctx
import base.errors
import inspect
import kernels
import linalg.autodiff
import math
import security.primitives
import tensor

// Local stable error codes for module ai.training (151300..151399).
pub const err_invalid_config = 151301
pub const err_uninitialized = 151302
pub const err_invalid_input = 151303
pub const err_data_leakage = 151304
pub const err_digest_mismatch = 151305
pub const err_license_mismatch = 151306
pub const err_shape_mismatch = 151307
pub const err_nan_or_inf = 151308
pub const err_invalid_context = 151309
pub const err_canceled = 151310
pub const err_deadline_exceeded = 151311
pub const err_not_implemented = 151399

// OptimizerKind selects the parameter update rule. Zero value .unset fails closed.
pub enum OptimizerKind {
	unset
	sgd
	sgd_momentum
	adamw
}

// PrecisionPolicy selects training parameter/gradient precision. Zero value .unset fails closed.
pub enum PrecisionPolicy {
	unset
	fp64
	fp32
	mixed_bf16
}

// OptimizerSpec defines validated optimizer hyperparameters and precision policy.
pub struct OptimizerSpec {
pub:
	kind          OptimizerKind
	learning_rate f64
	weight_decay  f64
	beta1         f64
	beta2         f64
	eps           f64
	max_grad_norm f64
	precision     PrecisionPolicy
}

// DatasetSplitSpec declares disjoint train/val/test ID lists and split digests.
pub struct DatasetSplitSpec {
pub:
	train_ids    []string
	val_ids      []string
	test_ids     []string
	train_digest inspect.Digest
	test_digest  inspect.Digest
}

// AdapterWeights owns LoRA-style low-rank adapter matrices bound to a base model digest and license.
pub struct AdapterWeights {
pub:
	adapter_id        string
	base_model_digest inspect.Digest
	base_license      models.LicenseClass
	rank              int
	alpha             f64
	weights_digest    inspect.Digest
mut:
	initialized bool
	a_weights   tensor.Tensor[f64]
	b_weights   tensor.Tensor[f64]
}

// TrainingCheckpoint pins step, loss, seed, base model digest, optimizer, and integrity digest.
pub struct TrainingCheckpoint {
pub:
	step              u64
	epoch             u32
	loss              f64
	seed              u64
	base_model_digest inspect.Digest
	optimizer         OptimizerSpec
	weights_digest    inspect.Digest
	checkpoint_digest inspect.Digest
mut:
	initialized bool
}

// TrainingConfig configures a training/fine-tuning job bound to base model, seed, and backend.
pub struct TrainingConfig {
pub:
	job_id            string
	base_model_digest inspect.Digest
	backend_id        string
	seed              u64
	max_steps         u64
	batch_size        int
	checkpoint_every  u64
	optimizer         OptimizerSpec
	nan_policy        kernels.NanPolicy
}

// TrainingStepReport reports scalar loss and gradient L2 norm observed during one step.
pub struct TrainingStepReport {
pub:
	loss      f64
	grad_norm f64
	clipped   bool
}

// TrainerStepFn executes one provider-backed training step.
pub type TrainerStepFn = fn (self voidptr, ctx &bctx.Context, step u64, cfg TrainingConfig) !TrainingStepReport

// TrainerProviderRef adapts an external training backend with explicit identity and capabilities.
pub struct TrainerProviderRef {
pub:
	self       voidptr       = unsafe { nil }
	step_fn    TrainerStepFn = unsafe { nil }
	backend_id string
	version    string
}

// guarantees_cross_hardware_reproducibility reports false: reproducibility is hardware-conditioned.
pub fn guarantees_cross_hardware_reproducibility() bool {
	return false
}

fn append_u32_le(mut buf []u8, v u32) {
	buf << u8(v & 0xff)
	buf << u8((v >> 8) & 0xff)
	buf << u8((v >> 16) & 0xff)
	buf << u8((v >> 24) & 0xff)
}

fn append_u64_le(mut buf []u8, v u64) {
	for i := 0; i < 8; i++ {
		buf << u8((v >> u32(i * 8)) & 0xff)
	}
}

fn append_f64_le(mut buf []u8, v f64) {
	append_u64_le(mut buf, math.f64_bits(v))
}

fn compute_weights_slice_digest(weights []f64) inspect.Digest {
	mut buf := []u8{cap: weights.len * 8}
	defer {
		unsafe { buf.free() }
	}
	for w in weights {
		append_f64_le(mut buf, w)
	}
	return primitives.sha256(buf)
}

fn compute_checkpoint_digest(step u64, epoch u32, loss f64, seed u64, base_digest inspect.Digest, opt OptimizerSpec, weights_digest inspect.Digest) inspect.Digest {
	mut buf := []u8{cap: 192}
	defer {
		unsafe { buf.free() }
	}
	append_u32_le(mut buf, u32(2))
	append_u64_le(mut buf, step)
	append_u32_le(mut buf, epoch)
	append_f64_le(mut buf, loss)
	append_u64_le(mut buf, seed)
	base_bytes := base_digest.bytes()
	for i := 0; i < 32; i++ {
		buf << base_bytes[i]
	}
	append_u32_le(mut buf, u32(opt.kind))
	append_f64_le(mut buf, opt.learning_rate)
	append_f64_le(mut buf, opt.weight_decay)
	append_f64_le(mut buf, opt.beta1)
	append_f64_le(mut buf, opt.beta2)
	append_f64_le(mut buf, opt.eps)
	append_f64_le(mut buf, opt.max_grad_norm)
	append_u32_le(mut buf, u32(opt.precision))
	w_bytes := weights_digest.bytes()
	for i := 0; i < 32; i++ {
		buf << w_bytes[i]
	}
	return primitives.sha256(buf)
}

// validate verifies OptimizerSpec hyperparameters are finite and within valid ranges.
pub fn (o OptimizerSpec) validate() ! {
	if o.kind == .unset || o.precision == .unset {
		return errors.new_literal(err_invalid_config, .invalid_input, 'optimizer kind and precision must not be unset')
	}
	if !math.is_finite(o.learning_rate) || o.learning_rate <= 0.0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'optimizer learning_rate must be finite and positive')
	}
	if !math.is_finite(o.weight_decay) || o.weight_decay < 0.0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'optimizer weight_decay must be finite and non-negative')
	}
	if !math.is_finite(o.eps) || o.eps <= 0.0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'optimizer eps must be finite and positive')
	}
	if !math.is_finite(o.max_grad_norm) || o.max_grad_norm <= 0.0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'optimizer max_grad_norm must be finite and positive')
	}
	if o.kind == .adamw {
		if !math.is_finite(o.beta1) || o.beta1 <= 0.0 || o.beta1 >= 1.0
			|| !math.is_finite(o.beta2) || o.beta2 <= 0.0 || o.beta2 >= 1.0 {
			return errors.new_literal(err_invalid_config, .invalid_input, 'adamw beta1 and beta2 must be in (0, 1)')
		}
	} else if o.kind == .sgd_momentum {
		if !math.is_finite(o.beta1) || o.beta1 < 0.0 || o.beta1 >= 1.0 {
			return errors.new_literal(err_invalid_config, .invalid_input, 'sgd_momentum beta1 must be in [0, 1)')
		}
	}
}

fn check_non_empty_ids(ids []string) ! {
	for id in ids {
		if id == '' {
			return errors.new_literal(err_invalid_config, .invalid_input, 'dataset split IDs must not be empty')
		}
	}
}

fn has_id_overlap(a []string, b []string) bool {
	for x in a {
		for y in b {
			if x == y {
				return true
			}
		}
	}
	return false
}

// validate verifies non-empty splits and fails closed on any train/val/test ID overlap.
pub fn (s DatasetSplitSpec) validate() ! {
	if s.train_ids.len == 0 || s.test_ids.len == 0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'train_ids and test_ids must not be empty')
	}
	if !s.train_digest.is_valid() || !s.test_digest.is_valid() {
		return errors.new_literal(err_invalid_config, .invalid_input, 'train_digest and test_digest must be valid')
	}
	check_non_empty_ids(s.train_ids)!
	check_non_empty_ids(s.val_ids)!
	check_non_empty_ids(s.test_ids)!
	if has_id_overlap(s.train_ids, s.val_ids)
		|| has_id_overlap(s.train_ids, s.test_ids)
		|| has_id_overlap(s.val_ids, s.test_ids) {
		return errors.new_literal(err_data_leakage, .conflict, 'dataset split overlap detected')
	}
}

// new_adapter_weights builds an owned AdapterWeights verifying shapes, finite values, and digests.
pub fn new_adapter_weights(adapter_id string, base_model_digest inspect.Digest, base_license models.LicenseClass, rank int, alpha f64, a_view tensor.TensorView[f64], b_view tensor.TensorView[f64]) !AdapterWeights {
	if !ai.is_safe_id(adapter_id) || !base_model_digest.is_valid()
		|| base_license == .unset || rank <= 0 || !math.is_finite(alpha) || alpha <= 0.0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid adapter weights metadata')
	}
	if !a_view.is_valid() || !b_view.is_valid() || a_view.rank() != 2 || b_view.rank() != 2 {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'adapter matrices must be valid rank-2 tensors')
	}
	a_shape := a_view.shape()
	b_shape := b_view.shape()
	a_rows := a_shape.dim(0) or {
		errors.destroy_error(err)
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'invalid A matrix shape')
	}
	a_cols := a_shape.dim(1) or {
		errors.destroy_error(err)
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'invalid A matrix shape')
	}
	b_rows := b_shape.dim(0) or {
		errors.destroy_error(err)
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'invalid B matrix shape')
	}
	b_cols := b_shape.dim(1) or {
		errors.destroy_error(err)
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'invalid B matrix shape')
	}
	if a_cols != i64(rank) || b_rows != i64(rank) {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'adapter matrix dimensions do not match rank')
	}
	total_elems := a_view.numel() + b_view.numel()
	mut raw := []u8{cap: int(total_elems * 8)}
	defer {
		unsafe { raw.free() }
	}
	for i := i64(0); i < a_rows; i++ {
		for j := i64(0); j < a_cols; j++ {
			v := a_view.at_2d(i, j) or {
				errors.destroy_error(err)
				return errors.new_literal(err_shape_mismatch, .invalid_input, 'failed reading A matrix element')
			}
			if !math.is_finite(v) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite value in adapter A matrix')
			}
			append_f64_le(mut raw, v)
		}
	}
	for i := i64(0); i < b_rows; i++ {
		for j := i64(0); j < b_cols; j++ {
			v := b_view.at_2d(i, j) or {
				errors.destroy_error(err)
				return errors.new_literal(err_shape_mismatch, .invalid_input, 'failed reading B matrix element')
			}
			if !math.is_finite(v) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite value in adapter B matrix')
			}
			append_f64_le(mut raw, v)
		}
	}
	weights_digest := primitives.sha256(raw)
	mut a_owned := a_view.clone(.row_major) or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_input, .invalid_input, 'failed cloning A matrix')
	}
	mut ok := false
	defer {
		if !ok {
			a_owned.destroy()
		}
	}
	b_owned := b_view.clone(.row_major) or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_input, .invalid_input, 'failed cloning B matrix')
	}
	ok = true
	return AdapterWeights{
		adapter_id:        adapter_id.clone()
		base_model_digest: base_model_digest
		base_license:      base_license
		rank:              rank
		alpha:             alpha
		weights_digest:    weights_digest
		initialized:       true
		a_weights:         a_owned
		b_weights:         b_owned
	}
}

// is_valid reports whether AdapterWeights is initialized.
pub fn (a &AdapterWeights) is_valid() bool {
	return a.initialized
}

// verify_compatible fails closed if manifest digest or license class differs from AdapterWeights.
pub fn (a &AdapterWeights) verify_compatible(manifest &models.Manifest) ! {
	if !a.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized adapter weights')
	}
	manifest.validate()!
	if !a.base_model_digest.equal(manifest.artifact_digest) {
		return errors.new_literal(err_digest_mismatch, .corrupt, 'adapter base_model_digest does not match manifest')
	}
	if a.base_license != manifest.license.class {
		return errors.new_literal(err_license_mismatch, .conflict, 'adapter base_license does not match manifest license')
	}
}

// destroy releases AdapterWeights tensors idempotently under -gc none.
pub fn (mut a AdapterWeights) destroy() {
	if !a.initialized {
		return
	}
	a.initialized = false
	if a.adapter_id != '' {
		unsafe { a.adapter_id.free() }
	}
	a.a_weights.destroy()
	a.b_weights.destroy()
	a = AdapterWeights{}
}

// validate checks TrainingConfig job identity, base digest, optimizer, and positive limits.
pub fn (c TrainingConfig) validate() ! {
	if !ai.is_safe_id(c.job_id) || !c.base_model_digest.is_valid()
		|| !ai.is_safe_id(c.backend_id) || c.seed == 0 || c.max_steps == 0
		|| c.batch_size <= 0 || c.checkpoint_every == 0 || c.nan_policy == .unset {
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid training config fields')
	}
	c.optimizer.validate()!
}

// validate checks TrainerProviderRef function pointer and backend metadata.
pub fn (p TrainerProviderRef) validate() ! {
	if p.step_fn == unsafe { nil } || !ai.is_safe_id(p.backend_id) || !ai.is_safe_id(p.version) {
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid trainer provider reference')
	}
}

// is_valid reports whether TrainingCheckpoint is initialized with valid digests.
pub fn (c TrainingCheckpoint) is_valid() bool {
	return c.initialized && c.checkpoint_digest.is_valid() && c.weights_digest.is_valid()
}

// verify_integrity recomputes checkpoint digest and checks expected_base model compatibility.
pub fn (c TrainingCheckpoint) verify_integrity(expected_base inspect.Digest) ! {
	if !c.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized training checkpoint')
	}
	if !expected_base.is_valid() {
		return errors.new_literal(err_invalid_input, .invalid_input, 'expected_base digest must be valid')
	}
	if !c.base_model_digest.equal(expected_base) {
		return errors.new_literal(err_digest_mismatch, .corrupt, 'checkpoint base_model_digest mismatch')
	}
	expected_ckpt := compute_checkpoint_digest(c.step, c.epoch, c.loss, c.seed, c.base_model_digest,
		c.optimizer, c.weights_digest)
	if !expected_ckpt.equal(c.checkpoint_digest) {
		return errors.new_literal(err_digest_mismatch, .corrupt, 'checkpoint integrity digest mismatch')
	}
}

// make_checkpoint computes deterministic weights and checkpoint SHA-256 digests.
pub fn make_checkpoint(cfg TrainingConfig, step u64, epoch u32, loss f64, weights []f64) !TrainingCheckpoint {
	cfg.validate()!
	if weights.len == 0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'checkpoint weights must not be empty')
	}
	if !math.is_finite(loss) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'checkpoint loss must be finite')
	}
	for w in weights {
		if !math.is_finite(w) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'checkpoint weights must be finite')
		}
	}
	weights_digest := compute_weights_slice_digest(weights)
	ckpt_digest := compute_checkpoint_digest(step, epoch, loss, cfg.seed, cfg.base_model_digest,
		cfg.optimizer, weights_digest)
	return TrainingCheckpoint{
		step:              step
		epoch:             epoch
		loss:              loss
		seed:              cfg.seed
		base_model_digest: cfg.base_model_digest
		optimizer:         cfg.optimizer
		weights_digest:    weights_digest
		checkpoint_digest: ckpt_digest
		initialized:       true
	}
}

// fit_reference_linear_step performs one pure-V linalg.autodiff.Dual squared-error gradient step on weights.
pub fn fit_reference_linear_step(ctx &bctx.Context, x []f64, target f64, mut weights []f64, opt OptimizerSpec, nan_policy kernels.NanPolicy) !TrainingStepReport {
	ai.check_ctx(ctx, err_invalid_context, err_canceled, err_deadline_exceeded)!
	opt.validate()!
	if opt.kind != .sgd {
		return errors.new_literal(err_invalid_config, .invalid_input, 'reference linear step supports only sgd optimizer')
	}
	if nan_policy == .unset {
		return errors.new_literal(err_invalid_config, .invalid_input, 'nan_policy must not be unset')
	}
	if x.len == 0 || x.len != weights.len {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'x and weights must be non-empty and equal length')
	}
	if !math.is_finite(target) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'target must be finite')
	}
	for i := 0; i < x.len; i++ {
		if !math.is_finite(x[i]) || !math.is_finite(weights[i]) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'input x and weights must be finite')
		}
	}
	mut grads := []f64{len: weights.len, cap: weights.len}
	defer {
		unsafe { grads.free() }
	}
	mut loss := 0.0
	for j := 0; j < weights.len; j++ {
		mut dot_d := autodiff.dual_const(0.0)
		for i := 0; i < weights.len; i++ {
			w_i := if i == j {
				autodiff.dual_var(weights[i])
			} else {
				autodiff.dual_const(weights[i])
			}
			x_i := autodiff.dual_const(x[i])
			dot_d = dot_d.add(w_i.mul(x_i))
		}
		diff_d := dot_d.sub(autodiff.dual_const(target))
		loss_d := diff_d.mul(diff_d).scale(0.5)
		if !loss_d.is_finite() {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite loss or derivative')
		}
		loss = loss_d.val
		grads[j] = loss_d.deriv
	}
	mut sum_sq := 0.0
	for g in grads {
		sum_sq += g * g
	}
	grad_norm := math.sqrt(sum_sq)
	if !math.is_finite(grad_norm) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite gradient norm')
	}
	mut clipped := false
	if grad_norm > opt.max_grad_norm {
		scale := opt.max_grad_norm / grad_norm
		for j := 0; j < grads.len; j++ {
			grads[j] *= scale
		}
		clipped = true
	}
	mut next_w := []f64{len: weights.len, cap: weights.len}
	defer {
		unsafe { next_w.free() }
	}
	for j := 0; j < weights.len; j++ {
		w_next := weights[j] - opt.learning_rate * (grads[j] + opt.weight_decay * weights[j])
		if !math.is_finite(w_next) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'weight update overflowed to non-finite')
		}
		next_w[j] = w_next
	}
	for j := 0; j < weights.len; j++ {
		weights[j] = next_w[j]
	}
	return TrainingStepReport{
		loss:      loss
		grad_norm: grad_norm
		clipped:   clipped
	}
}
