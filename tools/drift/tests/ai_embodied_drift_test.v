module main

import ai
import ai.embodied
import base.errors
import drift_v
import x.json2

fn verdict_str(v embodied.ProposalVerdict) string {
	return match v {
		.accepted_for_review { 'accepted_for_review' }
		.rejected_stale_observation { 'rejected_stale_observation' }
		.rejected_bounds { 'rejected_bounds' }
		.rejected_policy { 'rejected_policy' }
		.rejected_untrusted_authority { 'rejected_untrusted_authority' }
		else { 'unset' }
	}
}

fn drift_obs_limits() embodied.ObservationLimits {
	return embodied.ObservationLimits{
		max_age_ns:       1000
		max_state_dims:   8
		max_joint_abs:    10.0
		max_velocity_abs: 5.0
	}
}

fn drift_envelope() embodied.SafetyEnvelope {
	return embodied.SafetyEnvelope{
		max_delta_abs:  0.5
		max_target_abs: 5.0
		min_confidence: 0.8
	}
}

fn run_ai_embodied_case(mut ctx drift_v.DriftContext, case_id string) ! {
	op := ctx.when_str(case_id, 'operation')!
	mut ok := true
	mut err_code := ''
	mut category := ''
	mut status := ''
	mut int_out := i64(0)
	mut int_sec := i64(0)
	mut bool_out := false
	mut bool_sec := false
	mut text_out := ''
	observed_writes := []string{}

	match op {
		'emb_zero_limits' {
			lim := embodied.ObservationLimits{}
			if _ := lim.validate() {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'emb_boundary_flags' {
			bool_out = embodied.has_actuator_authority()
			bool_sec = embodied.auto_executes_physical_commands()
		}
		'emb_stale_observation', 'emb_trusted_proposal_rejected', 'emb_accept_for_review',
		'emb_out_of_envelope' {
			state := [1.0, 2.0]
			target := if op == 'emb_out_of_envelope' { [3.0, 2.0] } else { [1.2, 2.1] }
			defer {
				unsafe {
					(&array(&state)).free()
					(&array(&target)).free()
				}
			}
			world := embodied.WorldContext{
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
			origin := if op == 'emb_trusted_proposal_rejected' {
				ai.TrustOrigin.system_policy
			} else {
				ai.TrustOrigin.model_output
			}
			prop := embodied.ActionProposal{
				proposal_id:   'p1'
				model_digest:  ai.digest_str('vla-v1')
				action_name:   'move'
				target_vector: target
				confidence:    0.95
				provenance:    ai.ProvenanceTag{
					origin:     origin
					data_class: .internal
					source_id:  'model-1'
					tenant_id:  't1'
				}
			}
			now_ns := if op == 'emb_stale_observation' { u64(7000) } else { u64(5500) }
			if rep := embodied.evaluate_proposal(&world, &prop, now_ns, .monotonic_sensor,
				drift_obs_limits(), drift_envelope()) {
				ok = true
				status = verdict_str(rep.verdict).clone()
				bool_out = rep.within_safety_envelope
				bool_sec = rep.requires_external_controller_approval
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		else {
			return error('unsupported operation: ${op}')
		}
	}

	mut obs_map := map[string]json2.Any{}
	obs_map['ok'] = json2.Any(ok)
	obs_map['error_code'] = json2.Any(err_code)
	obs_map['category'] = json2.Any(category)
	obs_map['status'] = json2.Any(status)
	obs_map['int_output'] = json2.Any(int_out)
	obs_map['int_secondary'] = json2.Any(int_sec)
	obs_map['bool_output'] = json2.Any(bool_out)
	obs_map['bool_secondary'] = json2.Any(bool_sec)
	obs_map['text_output'] = json2.Any(text_out)
	obs := json2.Any(obs_map).json_str()
	defer {
		unsafe {
			obs.free()
			if err_code != '' {
				err_code.free()
			}
			if status != '' {
				status.free()
			}
			if text_out != '' {
				text_out.free()
			}
		}
	}
	ctx.check_projection(case_id, obs)!
	if !ctx.in_mutation {
		payload := json2.decode[json2.Any](obs)!
		ctx.record_observation_with_writes(case_id, payload, observed_writes)
	}
}

fn test_ai_embodied_contract() ! {
	cases := [
		'zero-limits-fail-closed',
		'boundary-flags-no-actuator-authority',
		'stale-sensor-observation-rejected',
		'proposal-claiming-trusted-origin-rejected',
		'in-envelope-proposal-accepted-for-external-review-only',
		'out-of-envelope-delta-rejected-in-report',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'ai-embodied'
		test:     'tools.drift.tests.ai_embodied_drift_test#test_ai_embodied_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_ai_embodied_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
}
