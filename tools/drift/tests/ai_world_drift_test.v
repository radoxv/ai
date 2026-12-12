module main

import ai
import ai.world
import base.context as bctx
import base.errors
import drift_v
import math
import x.json2

struct DriftZeroUncProvider {
	dummy int
}

fn drift_zero_unc_step(self voidptr, ctx &bctx.Context, step int, state []f64, action []f64) !world.PredictedStep {
	_ = self
	_ = ctx
	_ = action
	mut sd := []f64{len: state.len, cap: state.len}
	defer {
		unsafe { sd.free() }
	}
	for i := 0; i < sd.len; i++ {
		sd[i] = 0.0
	}
	return world.new_predicted_step(step, state, sd, 0.0)
}

fn run_ai_world_case(mut ctx drift_v.DriftContext, case_id string) ! {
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
		'world_zero_spec' {
			zs := world.WorldModelSpec{}
			if _ := zs.validate() {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'world_boundary_flags' {
			bool_out = world.predictions_are_observed_facts()
			bool_sec = world.is_offline_simulation_only()
		}
		'world_eval_linear', 'world_zero_uncertainty', 'world_domain_mismatch', 'world_canceled' {
			spec := world.WorldModelSpec{
				model_id:     'lin-wm'
				version:      '1.0.0'
				model_digest: ai.digest_str('lin-wm-drift')
				domain:       'cartpole'
				state_dim:    2
				action_dim:   1
				max_horizon:  5
			}
			wm := world.new_linear_world_model(2, 1, 0.5, 1.0, 0.25, 2.0, 'lin-prov')!
			zp := DriftZeroUncProvider{}
			pref := if op == 'world_zero_uncertainty' {
				world.WorldModelProviderRef{
					self:        voidptr(&zp)
					step_fn:     drift_zero_unc_step
					provider_id: 'zero-unc'
					version:     '0.1.0'
				}
			} else {
				world.linear_world_model_ref(&wm)
			}

			mut init := [2.0, 4.0]
			mut a0 := [1.0]
			mut a1 := [0.5]
			mut a2 := [-0.5]
			mut actions := [a0, a1, a2]
			mut o0 := [2.1, 3.1]
			mut o1 := [1.7, 2.2]
			mut o2 := [0.55, 0.8]
			mut obs := [o0, o1, o2]
			defer {
				unsafe {
					init.free()
					a0.free()
					a1.free()
					a2.free()
					actions.free()
					o0.free()
					o1.free()
					o2.free()
					obs.free()
				}
			}
			scen := world.Scenario{
				scenario_id:         'scen-drift'
				domain:              if op == 'world_domain_mismatch' {
					'quadrotor'
				} else {
					'cartpole'
				}
				source:              .recorded_real
				dataset_digest:      ai.digest_str('ds-cartpole')
				initial_state:       init
				actions:             actions
				observed_trajectory: obs
				provenance:          ai.ProvenanceTag{
					origin:     .physical_sensor
					data_class: .internal
					source_id:  'rig-1'
					tenant_id:  't1'
				}
			}
			mut bg := bctx.background()
			defer {
				bg.destroy()
			}
			mut cctx, mut cancel := bctx.with_cancel_bounded(mut bg, 4, 4)!
			defer {
				cancel.close()
				cctx.destroy()
			}
			if op == 'world_canceled' {
				cancel.cancel()
			}
			eval_ctx := if op == 'world_canceled' { &cctx } else { &bg }
			if mut rep := world.evaluate_scenario(eval_ctx, spec, &scen, pref) {
				defer {
					rep.destroy()
				}
				ok = true
				int_out = i64(rep.horizon_steps)
				int_sec = i64(math.round(rep.calibration_coverage * 1000.0))
				bool_out = rep.predictions_are_facts
				bool_sec = rep.mean_uncertainty > 0.0 && math.abs(rep.mean_rmse - 0.2) < 1e-9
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

fn test_ai_world_contract() ! {
	cases := [
		'zero-spec-fails-closed',
		'boundary-flags-predictions-not-facts',
		'linear-world-model-evaluates-horizon-with-positive-uncertainty',
		'zero-uncertainty-provider-fails-closed',
		'domain-mismatch-between-spec-and-scenario-rejected',
		'canceled-context-aborts-rollout',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'ai-world'
		test:     'tools.drift.tests.ai_world_drift_test#test_ai_world_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_ai_world_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
}
