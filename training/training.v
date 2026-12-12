// Module training implements leak-free dataset split validation, SHA-256
// training checkpoints, base-model-bound LoRA-style AdapterWeights, external
// TrainerProviderRef boundaries, and a pure-V linalg.autodiff reference step.
module training

import ai.models
import base.context as bctx
import base.errors
import inspect
import kernels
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

// validate verifies OptimizerSpec hyperparameters are finite and within valid ranges.
pub fn (o OptimizerSpec) validate() ! {
	_ = o
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// validate verifies non-empty splits and fails closed on any train/val/test ID overlap.
pub fn (s DatasetSplitSpec) validate() ! {
	_ = s
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// new_adapter_weights builds an owned AdapterWeights verifying shapes, finite values, and digests.
pub fn new_adapter_weights(adapter_id string, base_model_digest inspect.Digest, base_license models.LicenseClass, rank int, alpha f64, a_view tensor.TensorView[f64], b_view tensor.TensorView[f64]) !AdapterWeights {
	_ = adapter_id
	_ = base_model_digest
	_ = base_license
	_ = rank
	_ = alpha
	_ = a_view
	_ = b_view
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// is_valid reports whether AdapterWeights is initialized.
pub fn (a &AdapterWeights) is_valid() bool {
	return a.initialized
}

// verify_compatible fails closed if manifest digest or license class differs from AdapterWeights.
pub fn (a &AdapterWeights) verify_compatible(manifest &models.Manifest) ! {
	_ = a
	_ = manifest
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// destroy releases AdapterWeights tensors idempotently under -gc none.
pub fn (mut a AdapterWeights) destroy() {
	if !a.initialized {
		return
	}
	a.initialized = false
	a.a_weights.destroy()
	a.b_weights.destroy()
}

// validate checks TrainingConfig job identity, base digest, optimizer, and positive limits.
pub fn (c TrainingConfig) validate() ! {
	_ = c
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// validate checks TrainerProviderRef function pointer and backend metadata.
pub fn (p TrainerProviderRef) validate() ! {
	_ = p
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// is_valid reports whether TrainingCheckpoint is initialized with valid digests.
pub fn (c TrainingCheckpoint) is_valid() bool {
	return c.initialized && c.checkpoint_digest.is_valid() && c.weights_digest.is_valid()
}

// verify_integrity recomputes checkpoint digest and checks expected_base model compatibility.
pub fn (c TrainingCheckpoint) verify_integrity(expected_base inspect.Digest) ! {
	_ = c
	_ = expected_base
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// make_checkpoint computes deterministic weights and checkpoint SHA-256 digests.
pub fn make_checkpoint(cfg TrainingConfig, step u64, epoch u32, loss f64, weights []f64) !TrainingCheckpoint {
	_ = cfg
	_ = step
	_ = epoch
	_ = loss
	_ = weights
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// fit_reference_linear_step performs one pure-V linalg.autodiff.Dual squared-error gradient step on weights.
pub fn fit_reference_linear_step(ctx &bctx.Context, x []f64, target f64, mut weights []f64, opt OptimizerSpec, nan_policy kernels.NanPolicy) !TrainingStepReport {
	_ = ctx
	_ = x
	_ = target
	_ = weights
	_ = opt
	_ = nan_policy
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}
