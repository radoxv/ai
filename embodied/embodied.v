// Module embodied provides the read-only interface between AI reasoning and
// physical observations: freshness-bounded WorldContext, untrusted ActionProposal
// descriptions, and safety-envelope evaluation with zero actuator authority.
module embodied

import ai
import base.errors
import inspect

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
	_ = l
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// validate verifies SafetyEnvelope positive finite bounds and confidence in [0, 1].
pub fn (e SafetyEnvelope) validate() ! {
	_ = e
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// validate verifies WorldContext identifiers, clock domain, freshness, finite state, and provenance.
pub fn (c WorldContext) validate() ! {
	_ = c
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// validate verifies ActionProposal identifiers, valid model digest, finite targets, and untrusted origin.
pub fn (p ActionProposal) validate() ! {
	_ = p
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// evaluate_proposal checks world freshness against trusted now_ns/expected_domain/obs_limits and evaluates proposal against envelope without actuation.
pub fn evaluate_proposal(world &WorldContext, proposal &ActionProposal, now_ns u64, expected_domain ClockDomain, obs_limits ObservationLimits, envelope SafetyEnvelope) !EvaluationReport {
	_ = world
	_ = proposal
	_ = now_ns
	_ = expected_domain
	_ = obs_limits
	_ = envelope
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}
