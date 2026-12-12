// Module inference implements local tensor-in/tensor-out inference sessions,
// zero-copy borrowed TensorInput bindings, explicit precision/budget options,
// provider adapter vtables, and a pure-V deterministic LinearModelProvider.
module inference

import ai.models
import base.context as bctx
import base.errors
import base.resources
import inspect
import kernels
import tensor

// Local stable error codes for module ai.inference (150700..150799).
pub const err_invalid_config = 150701
pub const err_uninitialized = 150702
pub const err_closed = 150703
pub const err_invalid_input = 150704
pub const err_shape_mismatch = 150705
pub const err_dtype_mismatch = 150706
pub const err_nan_or_inf = 150707
pub const err_budget_exceeded = 150708
pub const err_provider_failed = 150709
pub const err_invalid_context = 150710
pub const err_canceled = 150711
pub const err_deadline_exceeded = 150712
pub const err_provider_digest_mismatch = 150713
pub const err_not_implemented = 150799

// PrecisionMode selects execution precision for tensor inference. Zero value .unset fails closed.
pub enum PrecisionMode {
	unset
	fp64_strict
	fp32_standard
	quantized_i8
}

// InferenceOptions configures batch size, precision, numeric policies, memory ceiling, and device.
pub struct InferenceOptions {
pub:
	batch_size       int
	precision        PrecisionMode
	fp_mode          kernels.FpMode
	nan_policy       kernels.NanPolicy
	max_memory_bytes u64
	timeout_ms       u64
	device           tensor.Device
}

// TensorInput is a zero-copy borrowed binding over a caller-owned TensorView[f64].
// The caller must keep the backing Tensor alive for the duration of Session.run.
pub struct TensorInput {
pub:
	name string
	view tensor.TensorView[f64]
mut:
	initialized bool
}

// TensorOutput owns the output tensor produced by Session.run along with execution metadata.
pub struct TensorOutput {
pub:
	model_ref  models.ModelRef
	bytes_used u64
mut:
	initialized bool
	data        tensor.Tensor[f64]
}

// ProviderRunFn executes tensor inference into a caller-allocated TensorMutView[f64].
pub type ProviderRunFn = fn (self voidptr, ctx &bctx.Context, inputs []TensorInput, mut dst tensor.TensorMutView[f64], opts InferenceOptions) !

// InferenceProviderRef is an adapter vtable bound explicitly to loaded_artifact_digest.
pub struct InferenceProviderRef {
pub:
	self                   voidptr       = unsafe { nil }
	run_fn                 ProviderRunFn = unsafe { nil }
	loaded_artifact_digest inspect.Digest
	descriptor             models.ProviderDescriptor
}

// LinearModelProvider is a deterministic pure-V reference provider computing y = W * x + b.
pub struct LinearModelProvider {
mut:
	initialized     bool
	artifact_digest inspect.Digest
	weights         tensor.Tensor[f64]
	bias            tensor.Tensor[f64]
	descriptor      models.ProviderDescriptor
}

// Session binds a verified ModelRef, InferenceOptions, and InferenceProviderRef for tensor inference.
pub struct Session {
mut:
	initialized bool
	closed      bool
	model_ref   models.ModelRef
	input_specs []models.TensorSpec
	output_spec models.TensorSpec
	opts        InferenceOptions
	provider    InferenceProviderRef
}

// has_builtin_onnx_runtime reports false: external ONNX/llama runtimes cross InferenceProviderRef.
pub fn has_builtin_onnx_runtime() bool {
	return false
}

// validate verifies InferenceOptions precision, numeric policies, positive limits, and device.
pub fn (o InferenceOptions) validate() ! {
	_ = o
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// bind_view creates a zero-copy borrowed TensorInput after checking name and view validity.
pub fn bind_view(name string, view tensor.TensorView[f64]) !TensorInput {
	_ = name
	_ = view
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// is_valid reports whether TensorInput holds a valid borrowed TensorView.
pub fn (t TensorInput) is_valid() bool {
	return t.initialized && t.view.is_valid()
}

// is_valid reports whether TensorOutput holds an initialized output tensor.
pub fn (o &TensorOutput) is_valid() bool {
	return o.initialized
}

// view returns a borrowed read-only TensorView[f64] over TensorOutput's tensor.
pub fn (o &TensorOutput) view() !tensor.TensorView[f64] {
	_ = o
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// destroy releases TensorOutput's owned tensor and ModelRef idempotently under -gc none.
pub fn (mut o TensorOutput) destroy() {
	if !o.initialized {
		return
	}
	o.initialized = false
	o.data.destroy()
	o.model_ref.destroy()
}

// validate checks that InferenceProviderRef has non-nil function pointer and valid descriptor.
pub fn (p InferenceProviderRef) validate() ! {
	_ = p
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// new_linear_provider constructs a deterministic pure-V y = W * x + b provider bound to artifact_digest.
pub fn new_linear_provider(weights tensor.TensorView[f64], bias tensor.TensorView[f64], artifact_digest inspect.Digest, descriptor models.ProviderDescriptor) !LinearModelProvider {
	_ = weights
	_ = bias
	_ = artifact_digest
	_ = descriptor
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// is_valid reports whether LinearModelProvider is initialized.
pub fn (p &LinearModelProvider) is_valid() bool {
	return p.initialized
}

// linear_provider_ref returns a non-Result borrowed InferenceProviderRef pointing to p (p must outlive Session).
pub fn linear_provider_ref(p &LinearModelProvider) InferenceProviderRef {
	return InferenceProviderRef{
		self:                   voidptr(p)
		loaded_artifact_digest: p.artifact_digest
		descriptor:             p.descriptor
	}
}

// destroy releases LinearModelProvider weight and bias tensors idempotently under -gc none.
pub fn (mut p LinearModelProvider) destroy() {
	if !p.initialized {
		return
	}
	p.initialized = false
	p.weights.destroy()
	p.bias.destroy()
}

// new_session verifies manifest/artifact against policy and provider loaded_artifact_digest before opening Session.
pub fn new_session(manifest models.Manifest, artifact_bytes []u8, policy models.ModelPolicy, provider InferenceProviderRef, opts InferenceOptions) !Session {
	_ = manifest
	_ = artifact_bytes
	_ = policy
	_ = provider
	_ = opts
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// new_session_from_registry opens a Session using a model already verified and admitted in reg.
pub fn new_session_from_registry(reg &models.ModelRegistry, model_id string, provider InferenceProviderRef, opts InferenceOptions) !Session {
	_ = reg
	_ = model_id
	_ = provider
	_ = opts
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// is_valid reports whether Session is initialized and open.
pub fn (s &Session) is_valid() bool {
	return s.initialized && !s.closed
}

// run_into validates inputs against manifest specs, enforces budget, and writes output into dst.
pub fn (s &Session) run_into(ctx &bctx.Context, inputs []TensorInput, mut dst tensor.TensorMutView[f64], mut budget resources.Budget) !u64 {
	_ = s
	_ = ctx
	_ = inputs
	_ = dst
	_ = budget
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// run validates inputs, allocates output tensor within budget, and returns an owned TensorOutput.
pub fn (s &Session) run(ctx &bctx.Context, inputs []TensorInput, mut budget resources.Budget) !TensorOutput {
	_ = s
	_ = ctx
	_ = inputs
	_ = budget
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// close marks Session closed so subsequent run calls fail closed.
pub fn (mut s Session) close() ! {
	_ = s
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// destroy releases Session resources idempotently under -gc none.
pub fn (mut s Session) destroy() {
	if !s.initialized {
		return
	}
	s.initialized = false
	s.closed = true
	s.model_ref.destroy()
	s.input_specs = []models.TensorSpec{}
}
