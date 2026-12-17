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
import math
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
	if !ai.is_safe_id(b.batch_id) || !b.model_ref.is_valid()
		|| b.frames == unsafe { nil } || !b.frames.is_valid() || !b.dataset_digest.is_valid() {
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid observation batch configuration')
	}
	b.instruction.validate() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'observation batch instruction must carry valid untrusted provenance')
	}
	if b.world_contexts.len == 0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'observation batch must contain at least one world context')
	}
	if b.timestamps_ns.len != b.world_contexts.len
		|| b.frames.batch_size() != b.world_contexts.len {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'observation batch frame, timestamp, and world_context counts must match')
	}
	for i := 0; i < b.world_contexts.len; i++ {
		b.world_contexts[i].validate() or {
			code := errors.code_of(err)
			errors.destroy_error(err)
			if code == embodied.err_nan_or_inf {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite value in world context')
			}
			return errors.new_literal(err_invalid_input, .invalid_input, 'invalid world context in observation batch')
		}
		ts := b.frames.timestamp_at(i) or {
			errors.destroy_error(err)
			return errors.new_literal(err_invalid_input, .invalid_input, 'missing frame timestamp in observation batch')
		}
		if ts != b.timestamps_ns[i] {
			return errors.new_literal(err_invalid_input, .invalid_input, 'observation batch timestamp mismatch')
		}
	}
}

// len returns the number of observation samples in ObservationBatch.
pub fn (b ObservationBatch) len() int {
	return b.world_contexts.len
}

// validate checks VlaProviderRef function pointer and provider identity.
pub fn (p VlaProviderRef) validate() ! {
	if p.self == unsafe { nil } || p.infer_fn == unsafe { nil }
		|| !ai.is_safe_id(p.provider_id) || !ai.is_safe_id(p.version) {
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid vla provider ref')
	}
}

// evaluate_offline scores VLA proposals against ground_truth, trusted eval_now_ns/obs_limits, and envelope without physical actuation.
pub fn evaluate_offline(ctx &bctx.Context, batch &ObservationBatch, ground_truth [][]f64, eval_now_ns u64, expected_domain embodied.ClockDomain, obs_limits embodied.ObservationLimits, envelope embodied.SafetyEnvelope, provider VlaProviderRef) !ProposalReport {
	ai.check_ctx(ctx, err_invalid_context, err_canceled, err_deadline_exceeded)!
	if batch == unsafe { nil } {
		return errors.new_literal(err_invalid_config, .invalid_input, 'observation batch must not be nil')
	}
	batch.validate()!
	provider.validate()!
	obs_limits.validate()!
	envelope.validate()!
	if expected_domain == .unset {
		return errors.new_literal(embodied.err_invalid_config, .invalid_input, 'expected_domain must not be unset')
	}
	if ground_truth.len != batch.len() {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'ground_truth length must match batch length')
	}
	for i := 0; i < ground_truth.len; i++ {
		gt := ground_truth[i]
		if gt.len == 0 || gt.len != batch.world_contexts[i].state_vector.len {
			return errors.new_literal(err_shape_mismatch, .invalid_input, 'ground_truth sample dimension mismatch')
		}
		for v in gt {
			if !math.is_finite(v) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite value in ground_truth')
			}
		}
	}

	batch_view := batch.frames.tensor_view()!
	mut accepted := 0
	mut rejected := 0
	mut sum_l2 := 0.0
	mut max_l2 := 0.0

	for i := 0; i < batch.len(); i++ {
		ai.check_ctx(ctx, err_invalid_context, err_canceled, err_deadline_exceeded)!
		sample_frame := batch_view.slice_axis(0, i64(i), i64(i + 1), 1)!
		prop := provider.infer_fn(provider.self, ctx, i, sample_frame, &batch.world_contexts[i],
			batch.instruction) or {
			errors.destroy_error(err)
			return errors.new_literal(err_provider_failed, .unavailable, 'vla provider inference failed')
		}
		if prop.target_vector.len != ground_truth[i].len {
			return errors.new_literal(err_shape_mismatch, .invalid_input, 'proposal target_vector length mismatch')
		}
		ev := embodied.evaluate_proposal(&batch.world_contexts[i], &prop, eval_now_ns,
			expected_domain, obs_limits, envelope)!

		mut sq_sum := 0.0
		for j := 0; j < ground_truth[i].len; j++ {
			diff := prop.target_vector[j] - ground_truth[i][j]
			sq_sum += diff * diff
		}
		if !math.is_finite(sq_sum) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite L2 error')
		}
		l2 := math.sqrt(sq_sum)
		if !math.is_finite(l2) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite L2 error')
		}
		sum_l2 += l2
		if l2 > max_l2 {
			max_l2 = l2
		}
		if ev.verdict == .accepted_for_review {
			accepted++
		} else {
			rejected++
		}
	}

	return ProposalReport{
		model_digest:                 batch.model_ref.artifact_digest
		dataset_digest:               batch.dataset_digest
		samples_evaluated:            batch.len()
		accepted_for_review:          accepted
		rejected_count:               rejected
		mean_l2_error:                sum_l2 / f64(batch.len())
		max_l2_error:                 max_l2
		proposals_untrusted:          true
		physical_execution_performed: false
	}
}
