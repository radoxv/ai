// Module embodied provides the read-only interface between AI reasoning and
// physical observations: freshness-bounded WorldContext, untrusted ActionProposal
// descriptions, and safety-envelope evaluation with zero actuator authority.
module embodied

import ai
import base.errors
import inspect
import math

// Local stable error codes for module ai.embodied (151400..151499).
pub const err_invalid_config = 151401
pub const err_uninitialized = 151402
pub const err_invalid_input = 151403
pub const err_stale_observation = 151404
pub const err_nan_or_inf = 151405
pub const err_envelope_exceeded = 151406
pub const err_untrusted_authority = 151407
pub const err_not_implemented = 151499

// ClockDomain declares the timestamp source domain of physical sensor observations.
// Zero value .unset fails closed.
pub enum ClockDomain {
	unset
	monotonic_sensor
	sim_time
	wall_utc
}

// ProposalVerdict classifies the offline review outcome for an ActionProposal.
// Zero value .unset fails closed.
pub enum ProposalVerdict {
	unset
	accepted_for_review
	rejected_stale_observation
	rejected_bounds
	rejected_policy
	rejected_untrusted_authority
}

// ObservationLimits bounds sensor age, state dimensionality, and physical ranges.
pub struct ObservationLimits {
pub:
	max_age_ns       u64
	max_state_dims   int
	max_joint_abs    f64
	max_velocity_abs f64
}

// SafetyEnvelope bounds per-step target changes and minimum proposal confidence.
pub struct SafetyEnvelope {
pub:
	max_delta_abs  f64
	max_target_abs f64
	min_confidence f64
}

// WorldContext captures an observed physical or simulated state snapshot without self-supplied clock/limits.
pub struct WorldContext {
pub:
	scene_id       string
	tenant_id      string
	clock_domain   ClockDomain
	observed_at_ns u64
	state_vector   []f64
	provenance     ai.ProvenanceTag
}

// ActionProposal is an untrusted model-generated action description—never a physical actuator command.
pub struct ActionProposal {
pub:
	proposal_id   string
	model_digest  inspect.Digest
	action_name   string
	target_vector []f64
	confidence    f64
	provenance    ai.ProvenanceTag
}

// EvaluationReport records safety-envelope review results and always requires external controller approval.
pub struct EvaluationReport {
pub:
	verdict                               ProposalVerdict
	max_abs_delta                         f64
	within_safety_envelope                bool
	reason                                string
	requires_external_controller_approval bool
}

// has_actuator_authority reports false: ai.embodied never holds authority over physical actuators.
pub fn has_actuator_authority() bool {
	return false
}

// auto_executes_physical_commands reports false: proposals require an external safety controller.
pub fn auto_executes_physical_commands() bool {
	return false
}

// validate verifies ObservationLimits positive ceilings and finite physical bounds.
pub fn (l ObservationLimits) validate() ! {
	if l.max_age_ns == 0 || l.max_state_dims <= 0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'observation limits max_age_ns and max_state_dims must be positive')
	}
	if !math.is_finite(l.max_joint_abs) || l.max_joint_abs <= 0.0
		|| !math.is_finite(l.max_velocity_abs) || l.max_velocity_abs <= 0.0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'observation limits physical bounds must be finite and positive')
	}
}

// validate verifies SafetyEnvelope positive finite bounds and confidence in [0, 1].
pub fn (e SafetyEnvelope) validate() ! {
	if !math.is_finite(e.max_delta_abs) || e.max_delta_abs <= 0.0
		|| !math.is_finite(e.max_target_abs) || e.max_target_abs <= 0.0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'safety envelope bounds must be finite and positive')
	}
	if !math.is_finite(e.min_confidence) || e.min_confidence < 0.0 || e.min_confidence > 1.0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'safety envelope min_confidence must be in [0, 1]')
	}
}

// validate verifies WorldContext identifiers, clock domain, freshness, finite state, and provenance.
pub fn (c WorldContext) validate() ! {
	if !ai.is_safe_id(c.scene_id) || !ai.is_safe_id(c.tenant_id)
		|| c.clock_domain == .unset || c.state_vector.len == 0 {
		return errors.new_literal(err_invalid_input, .invalid_input, 'invalid world context fields')
	}
	for v in c.state_vector {
		if !math.is_finite(v) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite value in world state_vector')
		}
	}
	c.provenance.validate() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_input, .invalid_input, 'invalid world context provenance')
	}
	if c.provenance.tenant_id != c.tenant_id {
		return errors.new_literal(err_invalid_input, .invalid_input, 'world context tenant_id mismatch')
	}
}

// validate verifies ActionProposal identifiers, valid model digest, finite targets, and untrusted origin.
pub fn (p ActionProposal) validate() ! {
	if !ai.is_safe_id(p.proposal_id) || !p.model_digest.is_valid()
		|| !ai.is_safe_id(p.action_name) || p.target_vector.len == 0 {
		return errors.new_literal(err_invalid_input, .invalid_input, 'invalid action proposal fields')
	}
	for v in p.target_vector {
		if !math.is_finite(v) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite value in proposal target_vector')
		}
	}
	if !math.is_finite(p.confidence) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite proposal confidence')
	}
	if p.confidence < 0.0 || p.confidence > 1.0 {
		return errors.new_literal(err_invalid_input, .invalid_input, 'proposal confidence must be in [0, 1]')
	}
	p.provenance.validate() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_input, .invalid_input, 'invalid action proposal provenance')
	}
	if !ai.is_untrusted(p.provenance.origin) {
		return errors.new_literal(err_untrusted_authority, .conflict, 'action proposal cannot claim trusted origin')
	}
}

// evaluate_proposal checks world freshness against trusted now_ns/expected_domain/obs_limits and evaluates proposal against envelope without actuation.
pub fn evaluate_proposal(world &WorldContext, proposal &ActionProposal, now_ns u64, expected_domain ClockDomain, obs_limits ObservationLimits, envelope SafetyEnvelope) !EvaluationReport {
	obs_limits.validate()!
	envelope.validate()!
	if expected_domain == .unset {
		return errors.new_literal(err_invalid_config, .invalid_input, 'expected_domain must not be unset')
	}
	world.validate()!
	proposal.validate()!
	if world.clock_domain != expected_domain {
		return errors.new_literal(err_invalid_input, .invalid_input, 'world clock_domain mismatch')
	}
	if world.tenant_id != proposal.provenance.tenant_id {
		return errors.new_literal(err_untrusted_authority, .conflict, 'cross-tenant action proposal denied')
	}
	if world.state_vector.len > obs_limits.max_state_dims
		|| proposal.target_vector.len != world.state_vector.len {
		return errors.new_literal(err_invalid_input, .invalid_input, 'state_vector and target_vector dimensions mismatch or exceed limit')
	}
	if now_ns < world.observed_at_ns || (now_ns - world.observed_at_ns) > obs_limits.max_age_ns {
		return errors.new_literal(err_stale_observation, .invalid_input, 'world observation is stale or has backward timestamp')
	}
	for v in world.state_vector {
		if math.abs(v) > obs_limits.max_joint_abs {
			return errors.new_literal(err_invalid_input, .invalid_input, 'world state exceeds max_joint_abs')
		}
	}
	mut max_abs_delta := 0.0
	mut max_abs_target := 0.0
	for i := 0; i < world.state_vector.len; i++ {
		delta := math.abs(proposal.target_vector[i] - world.state_vector[i])
		targ := math.abs(proposal.target_vector[i])
		if !math.is_finite(delta) || !math.is_finite(targ) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite delta or target')
		}
		if delta > max_abs_delta {
			max_abs_delta = delta
		}
		if targ > max_abs_target {
			max_abs_target = targ
		}
	}
	if max_abs_delta > envelope.max_delta_abs || max_abs_target > envelope.max_target_abs {
		return EvaluationReport{
			verdict:                               .rejected_bounds
			max_abs_delta:                         max_abs_delta
			within_safety_envelope:                false
			reason:                                'safety envelope exceeded'
			requires_external_controller_approval: true
		}
	}
	if proposal.confidence < envelope.min_confidence {
		return EvaluationReport{
			verdict:                               .rejected_policy
			max_abs_delta:                         max_abs_delta
			within_safety_envelope:                true
			reason:                                'proposal confidence below minimum'
			requires_external_controller_approval: true
		}
	}
	return EvaluationReport{
		verdict:                               .accepted_for_review
		max_abs_delta:                         max_abs_delta
		within_safety_envelope:                true
		reason:                                'within safety envelope; external controller approval required'
		requires_external_controller_approval: true
	}
}
