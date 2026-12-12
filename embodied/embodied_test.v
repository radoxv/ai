module embodied

import ai
import base.errors

fn default_obs_limits() ObservationLimits {
	return ObservationLimits{
		max_age_ns:       1000
		max_state_dims:   8
		max_joint_abs:    10.0
		max_velocity_abs: 5.0
	}
}

fn default_envelope() SafetyEnvelope {
	return SafetyEnvelope{
		max_delta_abs:  0.5
		max_target_abs: 5.0
		min_confidence: 0.8
	}
}

fn test_boundary_flags_and_zero_limits() ! {
	assert !has_actuator_authority()
	assert !auto_executes_physical_commands()

	bad_limits := ObservationLimits{}
	if _ := bad_limits.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}

	bad_env := SafetyEnvelope{}
	if _ := bad_env.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}
}

fn test_stale_backward_clock_and_untrusted_authority() ! {
	state := [1.0, 2.0]
	target_ok := [1.2, 2.1]
	defer {
		unsafe {
			(&array(&state)).free()
			(&array(&target_ok)).free()
		}
	}
	world := WorldContext{
		scene_id:       'scene-1'
		tenant_id:      't1'
		clock_domain:   .monotonic_sensor
		observed_at_ns: 5000
		state_vector:   state
		provenance:     ai.ProvenanceTag{
			origin:     .physical_sensor
			data_class: .internal
			source_id:  'sensor-1'
			tenant_id:  't1'
		}
	}
	model_d := ai.digest_str('vla-v1')
	prop := ActionProposal{
		proposal_id:   'prop-1'
		model_digest:  model_d
		action_name:   'move_joints'
		target_vector: target_ok
		confidence:    0.95
		provenance:    ai.ProvenanceTag{
			origin:     .model_output
			data_class: .internal
			source_id:  'model-1'
			tenant_id:  't1'
		}
	}

	// Stale observation rejected.
	if _ := evaluate_proposal(&world, &prop, 7000, .monotonic_sensor, default_obs_limits(),
		default_envelope()) {
		assert false
	} else {
		assert errors.code_of(err) == err_stale_observation
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}

	// Backward clock rejected as stale observation.
	if _ := evaluate_proposal(&world, &prop, 4000, .monotonic_sensor, default_obs_limits(),
		default_envelope()) {
		assert false
	} else {
		assert errors.code_of(err) == err_stale_observation
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}

	// Proposal claiming trusted origin rejected.
	trusted_prop := ActionProposal{
		proposal_id:   'prop-trusted'
		model_digest:  model_d
		action_name:   'move_joints'
		target_vector: target_ok
		confidence:    0.95
		provenance:    ai.ProvenanceTag{
			origin:     .system_policy
			data_class: .internal
			source_id:  'sys'
			tenant_id:  't1'
		}
	}
	if _ := evaluate_proposal(&world, &trusted_prop, 5500, .monotonic_sensor, default_obs_limits(),
		default_envelope()) {
		assert false
	} else {
		assert errors.code_of(err) == err_untrusted_authority
		assert errors.category_of(err) == .conflict
		errors.destroy_error(err)
	}

	// Valid in-envelope proposal accepted for external controller review only.
	rep_ok := evaluate_proposal(&world, &prop, 5500, .monotonic_sensor, default_obs_limits(),
		default_envelope())!
	assert rep_ok.verdict == .accepted_for_review
	assert rep_ok.within_safety_envelope
	assert rep_ok.requires_external_controller_approval

	// Out-of-envelope delta rejected in report.
	target_far := [3.0, 2.0]
	defer {
		unsafe { (&array(&target_far)).free() }
	}
	far_prop := ActionProposal{
		proposal_id:   'prop-far'
		model_digest:  model_d
		action_name:   'move_joints'
		target_vector: target_far
		confidence:    0.95
		provenance:    ai.ProvenanceTag{
			origin:     .model_output
			data_class: .internal
			source_id:  'model-1'
			tenant_id:  't1'
		}
	}
	rep_far := evaluate_proposal(&world, &far_prop, 5500, .monotonic_sensor, default_obs_limits(),
		default_envelope())!
	assert rep_far.verdict == .rejected_bounds
	assert !rep_far.within_safety_envelope
	assert rep_far.requires_external_controller_approval
}
