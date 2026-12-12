// Module vla implements an offline Vision-Language-Action (VLA) evaluation
// adapter composing ai.models, ai.multimodal, and ai.embodied with zero
// automatic physical execution authority.
module vla

import ai
import ai.embodied
import ai.models
import ai.multimodal
import base.context as bctx
import base.errors
import inspect
import tensor

// Local stable error codes for module ai.vla (152000..152099).
pub const err_invalid_config = 152001
pub const err_uninitialized = 152002
pub const err_invalid_input = 152003
pub const err_shape_mismatch = 152004
pub const err_nan_or_inf = 152005
pub const err_provider_failed = 152006
pub const err_invalid_context = 152007
pub const err_canceled = 152008
pub const err_deadline_exceeded = 152009
pub const err_not_implemented = 152099

// ObservationBatch groups aligned multimodal frames, timestamps, instruction text, and world contexts.
pub struct ObservationBatch {
pub:
	batch_id       string
	model_ref      models.ModelRef
	frames         &multimodal.InputBatch = unsafe { nil }
	timestamps_ns  []i64
	instruction    ai.UntrustedText
	world_contexts []embodied.WorldContext
	dataset_digest inspect.Digest
}

// VlaInferFn produces an untrusted ActionProposal from visual frame view, world state, and instruction.
pub type VlaInferFn = fn (self voidptr, ctx &bctx.Context, sample_idx int, frame_view tensor.TensorView[f64], world &embodied.WorldContext, instruction ai.UntrustedText) !embodied.ActionProposal

// VlaProviderRef adapts an external Vision-Language-Action model for offline scoring only.
pub struct VlaProviderRef {
pub:
	self        voidptr    = unsafe { nil }
	infer_fn    VlaInferFn = unsafe { nil }
	provider_id string
	version     string
}

// ProposalReport summarizes offline VLA evaluation metrics while declaring untrusted zero-actuation status.
// Carries value-safe model_digest (no leaked owned strings).
pub struct ProposalReport {
pub:
	model_digest                 inspect.Digest
	dataset_digest               inspect.Digest
	samples_evaluated            int
	accepted_for_review          int
	rejected_count               int
	mean_l2_error                f64
	max_l2_error                 f64
	proposals_untrusted          bool
	physical_execution_performed bool
}

// allows_automatic_physical_execution reports false: ai.vla is strictly offline evaluation only.
pub fn allows_automatic_physical_execution() bool {
	return false
}

// is_offline_evaluation_only reports true: ai.vla never issues live physical commands.
pub fn is_offline_evaluation_only() bool {
	return true
}

// validate verifies ObservationBatch model_ref, frame_shape, aligned lengths, instruction, and dataset digest.
pub fn (b ObservationBatch) validate() ! {
	_ = b
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// len returns the number of observation samples in ObservationBatch.
pub fn (b ObservationBatch) len() int {
	return b.world_contexts.len
}

// validate checks VlaProviderRef function pointer and provider identity.
pub fn (p VlaProviderRef) validate() ! {
	_ = p
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// evaluate_offline scores VLA proposals against ground_truth, trusted eval_now_ns/obs_limits, and envelope without physical actuation.
pub fn evaluate_offline(ctx &bctx.Context, batch &ObservationBatch, ground_truth [][]f64, eval_now_ns u64, expected_domain embodied.ClockDomain, obs_limits embodied.ObservationLimits, envelope embodied.SafetyEnvelope, provider VlaProviderRef) !ProposalReport {
	_ = ctx
	_ = batch
	_ = ground_truth
	_ = eval_now_ns
	_ = expected_domain
	_ = obs_limits
	_ = envelope
	_ = provider
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}
