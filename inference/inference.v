// Module inference implements local tensor-in/tensor-out inference sessions,
// zero-copy borrowed TensorInput bindings, explicit precision/budget options,
// provider adapter vtables, and a pure-V deterministic LinearModelProvider.
module inference

import ai
import ai.models
import base.context as bctx
import base.errors
import base.resources
import inspect
import kernels
import math
import memory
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

fn clone_str_owned(s string) string {
	return if s == '' { '' } else { s.clone() }
}

fn free_str_owned(s string) {
	if s != '' {
		unsafe { s.free() }
	}
}

fn clone_descriptor_owned(d models.ProviderDescriptor) models.ProviderDescriptor {
	return models.ProviderDescriptor{
		id:           clone_str_owned(d.id)
		version:      clone_str_owned(d.version)
		backend_name: clone_str_owned(d.backend_name)
		capabilities: d.capabilities
	}
}

fn free_descriptor_owned(d models.ProviderDescriptor) {
	free_str_owned(d.id)
	free_str_owned(d.version)
	free_str_owned(d.backend_name)
}

fn clone_tensor_spec_owned(sp models.TensorSpec) models.TensorSpec {
	return models.TensorSpec{
		name:         clone_str_owned(sp.name)
		shape:        sp.shape
		dtype:        sp.dtype
		order:        sp.order
		quantization: sp.quantization
	}
}

fn view_all_finite(v tensor.TensorView[f64]) !bool {
	if !v.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized tensor view')
	}
	if v.is_empty() {
		return true
	}
	if v.is_c_contiguous() {
		mv := v.as_memory_view() or {
			errors.destroy_error(err)
			return errors.new_literal(err_invalid_input, .invalid_input, 'failed to inspect contiguous view')
		}
		n := mv.len()
		for i := 0; i < n; i++ {
			val := mv.at(i) or {
				errors.destroy_error(err)
				return errors.new_literal(err_invalid_input, .invalid_input, 'failed to read tensor element')
			}
			if !math.is_finite(val) {
				return false
			}
		}
		return true
	}
	rank := v.rank()
	if rank == 1 {
		d0 := v.shape().dim(0)!
		for i := i64(0); i < d0; i++ {
			if !math.is_finite(v.at_1d(i)!) {
				return false
			}
		}
		return true
	}
	if rank == 2 {
		d0 := v.shape().dim(0)!
		d1 := v.shape().dim(1)!
		for i := i64(0); i < d0; i++ {
			for j := i64(0); j < d1; j++ {
				if !math.is_finite(v.at_2d(i, j)!) {
					return false
				}
			}
		}
		return true
	}
	mut o_arr := []tensor.Tensor[f64]{len: 1, cap: 1}
	o_arr[0] = v.clone(.row_major) or {
		unsafe { o_arr.free() }
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_input, .invalid_input, 'failed to clone strided view for finiteness check')
	}
	if ov := o_arr[0].as_view() {
		if res := view_all_finite(ov) {
			o_arr[0].destroy()
			unsafe { o_arr.free() }
			return res
		} else {
			o_arr[0].destroy()
			unsafe { o_arr.free() }
			return err
		}
	} else {
		o_arr[0].destroy()
		unsafe { o_arr.free() }
		return err
	}
}

fn linear_run_fn(self voidptr, ctx &bctx.Context, inputs []TensorInput, mut dst tensor.TensorMutView[f64], opts InferenceOptions) ! {
	if self == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'nil linear provider')
	}
	p := unsafe { &LinearModelProvider(self) }
	if !p.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'linear provider not initialized')
	}
	ai.check_ctx(ctx, err_invalid_context, err_canceled, err_deadline_exceeded)!
	if inputs.len != 1 || !inputs[0].is_valid() {
		return errors.new_literal(err_invalid_input, .invalid_input, 'linear provider requires 1 valid input')
	}
	if !dst.is_valid() {
		return errors.new_literal(err_invalid_input, .invalid_input, 'invalid destination tensor view')
	}
	x := inputs[0].view
	if opts.nan_policy == .reject {
		if !view_all_finite(x)! {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite input element')
		}
	}
	wv := p.weights.as_view()!
	bv := p.bias.as_view()!
	out_dim := wv.shape().dim(0)!
	in_dim := wv.shape().dim(1)!
	if x.rank() == 1 {
		if x.shape().dim(0)! != in_dim || dst.rank() != 1 || dst.shape().dim(0)! != out_dim {
			return errors.new_literal(err_shape_mismatch, .invalid_input, 'linear 1d shape mismatch')
		}
		for i := i64(0); i < out_dim; i++ {
			mut acc := bv.at_1d(i)!
			for j := i64(0); j < in_dim; j++ {
				acc += wv.at_2d(i, j)! * x.at_1d(j)!
			}
			if opts.nan_policy == .reject && !math.is_finite(acc) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite linear output')
			}
			dst.set_1d(i, acc)!
		}
		return
	}
	if x.rank() == 2 {
		batch := x.shape().dim(0)!
		if x.shape().dim(1)! != in_dim || dst.rank() != 2 || dst.shape().dim(0)! != batch
			|| dst.shape().dim(1)! != out_dim {
			return errors.new_literal(err_shape_mismatch, .invalid_input, 'linear 2d shape mismatch')
		}
		for b := i64(0); b < batch; b++ {
			for i := i64(0); i < out_dim; i++ {
				mut acc := bv.at_1d(i)!
				for j := i64(0); j < in_dim; j++ {
					acc += wv.at_2d(i, j)! * x.at_2d(b, j)!
				}
				if opts.nan_policy == .reject && !math.is_finite(acc) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite linear output')
				}
				dst.set_2d(b, i, acc)!
			}
		}
		return
	}
	return errors.new_literal(err_shape_mismatch, .invalid_input, 'linear provider supports rank 1 or 2 inputs')
}

// validate verifies InferenceOptions precision, numeric policies, positive limits, and device.
pub fn (o InferenceOptions) validate() ! {
	if o.batch_size <= 0 || o.precision == .unset || o.fp_mode == .unset
		|| o.nan_policy == .unset || o.max_memory_bytes == 0 || o.timeout_ms == 0
		|| !o.device.is_valid() {
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid inference options')
	}
}

// bind_view creates a zero-copy borrowed TensorInput after checking name and view validity.
pub fn bind_view(name string, view tensor.TensorView[f64]) !TensorInput {
	if !ai.is_safe_id(name) || !view.is_valid() {
		return errors.new_literal(err_invalid_input, .invalid_input, 'invalid tensor input name or view')
	}
	return TensorInput{
		name:        name
		view:        view
		initialized: true
	}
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
	if !o.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'tensor output is not initialized')
	}
	return o.data.as_view()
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
	if p.self == unsafe { nil } || p.run_fn == unsafe { nil }
		|| !p.loaded_artifact_digest.is_valid() {
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid inference provider ref')
	}
	p.descriptor.validate() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid inference provider descriptor')
	}
}

// new_linear_provider constructs a deterministic pure-V y = W * x + b provider bound to artifact_digest.
pub fn new_linear_provider(weights tensor.TensorView[f64], bias tensor.TensorView[f64], artifact_digest inspect.Digest, descriptor models.ProviderDescriptor) !LinearModelProvider {
	if !weights.is_valid() || !bias.is_valid() {
		return errors.new_literal(err_invalid_input, .invalid_input, 'weights and bias views must be valid')
	}
	if weights.rank() != 2 || bias.rank() != 1 {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'weights must be rank 2 and bias must be rank 1')
	}
	out_dim := weights.shape().dim(0)!
	in_dim := weights.shape().dim(1)!
	b_dim := bias.shape().dim(0)!
	if out_dim <= 0 || in_dim <= 0 || out_dim != b_dim {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'weights and bias dimensions mismatch')
	}
	if !artifact_digest.is_valid() {
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid artifact digest')
	}
	descriptor.validate() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid provider descriptor')
	}
	if !view_all_finite(weights)! || !view_all_finite(bias)! {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'weights and bias must be finite')
	}
	mut w_arr := []tensor.Tensor[f64]{len: 1, cap: 1}
	w_arr[0] = weights.clone(.row_major) or {
		unsafe { w_arr.free() }
		return err
	}
	b_owned := bias.clone(.row_major) or {
		w_arr[0].destroy()
		unsafe { w_arr.free() }
		return err
	}
	w_owned := w_arr[0]
	unsafe { w_arr.free() }
	return LinearModelProvider{
		initialized:     true
		artifact_digest: artifact_digest
		weights:         w_owned
		bias:            b_owned
		descriptor:      clone_descriptor_owned(descriptor)
	}
}

// is_valid reports whether LinearModelProvider is initialized.
pub fn (p &LinearModelProvider) is_valid() bool {
	return p.initialized
}

// linear_provider_ref returns a non-Result borrowed InferenceProviderRef pointing to p (p must outlive Session).
pub fn linear_provider_ref(p &LinearModelProvider) InferenceProviderRef {
	return InferenceProviderRef{
		self:                   voidptr(p)
		run_fn:                 linear_run_fn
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
	free_descriptor_owned(p.descriptor)
	p = LinearModelProvider{}
}

fn open_session_from_verified(mref_in models.ModelRef, manifest models.Manifest, provider InferenceProviderRef, opts InferenceOptions) !Session {
	mut mref := mref_in
	mut ok := false
	defer {
		if !ok {
			mref.destroy()
		}
	}
	if !provider.loaded_artifact_digest.equal(mref.artifact_digest) {
		return errors.new_literal(err_provider_digest_mismatch, .corrupt, 'provider artifact digest mismatch')
	}
	if manifest.inputs.len == 0 || manifest.outputs.len != 1 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'manifest must declare at least 1 input and 1 output')
	}
	mut in_specs := []models.TensorSpec{len: manifest.inputs.len, cap: manifest.inputs.len}
	for i := 0; i < manifest.inputs.len; i++ {
		in_specs[i] = clone_tensor_spec_owned(manifest.inputs[i])
	}
	out_spec := clone_tensor_spec_owned(manifest.outputs[0])
	ok = true
	return Session{
		initialized: true
		closed:      false
		model_ref:   mref
		input_specs: in_specs
		output_spec: out_spec
		opts:        opts
		provider:    provider
	}
}

// new_session verifies manifest/artifact against policy and provider loaded_artifact_digest before opening Session.
pub fn new_session(manifest models.Manifest, artifact_bytes []u8, policy models.ModelPolicy, provider InferenceProviderRef, opts InferenceOptions) !Session {
	opts.validate()!
	provider.validate()!
	mref := models.verify_manifest(manifest, artifact_bytes, policy)!
	return open_session_from_verified(mref, manifest, provider, opts)
}

// new_session_from_registry opens a Session using a model already verified and admitted in reg.
pub fn new_session_from_registry(reg &models.ModelRegistry, model_id string, provider InferenceProviderRef, opts InferenceOptions) !Session {
	opts.validate()!
	provider.validate()!
	if !reg.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'model registry is not initialized')
	}
	mut mref := reg.find(model_id) or {
		return errors.new_literal(err_invalid_input, .not_found, 'model_id not found in registry')
	}
	mut manifest := reg.manifest_of(model_id) or {
		mref.destroy()
		return err
	}
	defer {
		manifest.destroy()
	}
	return open_session_from_verified(mref, manifest, provider, opts)
}

// is_valid reports whether Session is initialized and open.
pub fn (s &Session) is_valid() bool {
	return s.initialized && !s.closed
}

fn run_provider_to_scratch(s &Session, ctx &bctx.Context, inputs []TensorInput, mut scratch tensor.Tensor[f64], mut dst tensor.TensorMutView[f64]) ! {
	mut scratch_mv := scratch.as_mut_view() or {
		errors.destroy_error(err)
		return errors.new_literal(err_provider_failed, .unavailable, 'failed to view scratch output')
	}
	s.provider.run_fn(s.provider.self, ctx, inputs, mut scratch_mv, s.opts)!
	if s.opts.nan_policy == .reject {
		sv := scratch.as_view()!
		if !view_all_finite(sv)! {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite provider output')
		}
	}
	scratch.copy_into(mut dst, .forbid_overlap) or {
		errors.destroy_error(err)
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'failed to copy output to dst')
	}
}

fn validate_run_inputs(s &Session, ctx &bctx.Context, inputs []TensorInput) !u64 {
	if !s.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'session is not initialized')
	}
	if s.closed {
		return errors.new_literal(err_closed, .closed, 'session is closed')
	}
	ai.check_ctx(ctx, err_invalid_context, err_canceled, err_deadline_exceeded)!
	if inputs.len != s.input_specs.len {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'input count does not match manifest')
	}
	for i := 0; i < inputs.len; i++ {
		inp := inputs[i]
		spec := s.input_specs[i]
		if !inp.is_valid() || inp.name != spec.name || !inp.view.shape().equals(spec.shape) {
			return errors.new_literal(err_shape_mismatch, .invalid_input, 'input name or shape mismatch')
		}
		if s.opts.nan_policy == .reject {
			if !view_all_finite(inp.view)! {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite input element')
			}
		}
	}
	out_bytes := memory.checked_mul_u64(s.output_spec.shape.numel(), u64(8)) or {
		errors.destroy_error(err)
		return errors.new_literal(err_budget_exceeded, .limit_exceeded, 'output byte size overflow')
	}
	if out_bytes > s.opts.max_memory_bytes {
		return errors.new_literal(err_budget_exceeded, .limit_exceeded, 'output size exceeds max_memory_bytes')
	}
	return out_bytes
}

fn acquire_output_lease_raw(out_bytes u64, mut budget resources.Budget) !resources.Lease {
	return budget.acquire(out_bytes) or {
		code := errors.code_of(err)
		cat := errors.category_of(err)
		errors.destroy_error(err)
		if code == resources.err_closed {
			return errors.new_literal(err_closed, .closed, 'budget is closed')
		}
		if cat == .limit_exceeded {
			return errors.new_literal(err_budget_exceeded, .limit_exceeded, 'budget exceeded')
		}
		return errors.new_literal(err_invalid_input, cat, 'budget acquire failed')
	}
}

fn run_provider_direct(s &Session, ctx &bctx.Context, inputs []TensorInput, mut out_tensor tensor.Tensor[f64]) ! {
	mut out_mv := out_tensor.as_mut_view() or {
		errors.destroy_error(err)
		return errors.new_literal(err_provider_failed, .unavailable, 'failed to view output tensor')
	}
	s.provider.run_fn(s.provider.self, ctx, inputs, mut out_mv, s.opts)!
	if s.opts.nan_policy == .reject {
		ov := out_tensor.as_view()!
		if !view_all_finite(ov)! {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite provider output')
		}
	}
}

// run_into validates inputs against manifest specs, enforces budget, and writes output into dst.
pub fn (s &Session) run_into(ctx &bctx.Context, inputs []TensorInput, mut dst tensor.TensorMutView[f64], mut budget resources.Budget) !u64 {
	out_bytes := validate_run_inputs(s, ctx, inputs)!
	if !dst.is_valid() || !dst.shape().equals(s.output_spec.shape) {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'destination tensor shape mismatch')
	}
	mut has_lease := false
	mut lease := resources.Lease{}
	if out_bytes > 0 {
		lease = acquire_output_lease_raw(out_bytes, mut budget)!
		has_lease = true
	}
	defer {
		if has_lease {
			lease.release()
		}
	}
	mut s_arr := []tensor.Tensor[f64]{len: 1, cap: 1}
	s_arr[0] = tensor.zeros[f64](s.output_spec.shape, s.output_spec.order) or {
		unsafe { s_arr.free() }
		errors.destroy_error(err)
		return errors.new_literal(err_provider_failed, .unavailable, 'failed to allocate scratch output')
	}
	if _ := run_provider_to_scratch(s, ctx, inputs, mut s_arr[0], mut dst) {
		s_arr[0].destroy()
		unsafe { s_arr.free() }
		return out_bytes
	} else {
		s_arr[0].destroy()
		unsafe { s_arr.free() }
		return err
	}
}

// run validates inputs, enforces budget, allocates output tensor once, and returns an owned TensorOutput.
pub fn (s &Session) run(ctx &bctx.Context, inputs []TensorInput, mut budget resources.Budget) !TensorOutput {
	out_bytes := validate_run_inputs(s, ctx, inputs)!
	mut has_lease := false
	mut lease := resources.Lease{}
	if out_bytes > 0 {
		lease = acquire_output_lease_raw(out_bytes, mut budget)!
		has_lease = true
	}
	mut out_tensor := tensor.zeros[f64](s.output_spec.shape, s.output_spec.order) or {
		if has_lease {
			lease.release()
		}
		return err
	}
	if _ := run_provider_direct(s, ctx, inputs, mut out_tensor) {
		if has_lease {
			lease.release()
		}
		return TensorOutput{
			model_ref:   s.model_ref.clone()
			bytes_used:  out_bytes
			initialized: true
			data:        out_tensor
		}
	} else {
		out_tensor.destroy()
		if has_lease {
			lease.release()
		}
		return err
	}
}

// close marks Session closed so subsequent run calls fail closed.
pub fn (mut s Session) close() ! {
	if !s.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'session is not initialized')
	}
	s.closed = true
}

// destroy releases Session resources idempotently under -gc none.
pub fn (mut s Session) destroy() {
	if !s.initialized {
		return
	}
	s.initialized = false
	s.closed = true
	s.model_ref.destroy()
	for sp in s.input_specs {
		free_str_owned(sp.name)
	}
	if s.input_specs.cap > 0 {
		unsafe { s.input_specs.free() }
	}
	free_str_owned(s.output_spec.name)
	s = Session{}
}
