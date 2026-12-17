module world

import ai
import base.context as bctx
import base.errors
import math

struct ZeroUncProvider {
	dummy int
}

fn zero_unc_step(self voidptr, ctx &bctx.Context, step int, state []f64, action []f64) !PredictedStep {
	_ = self
	_ = ctx
	_ = step
	_ = action
	mut sd := []f64{len: state.len, cap: state.len}
	defer {
		unsafe { sd.free() }
	}
	for i := 0; i < sd.len; i++ {
		sd[i] = 0.0
	}
	return new_predicted_step(step, state, sd, 0.0)
}

fn fact_claiming_step(self voidptr, ctx &bctx.Context, step int, state []f64, action []f64) !PredictedStep {
	_ = self
	_ = ctx
	_ = action
	return PredictedStep{
		step:               step
		mean_state:         clone_f64s(state)
		std_dev:            [0.1, 0.1]
		uncertainty_radius: 0.2
		is_fact:            true
		owned:              true
	}
}

fn test_boundary_flags_and_zero_validation() ! {
	assert !predictions_are_observed_facts()
	assert is_offline_simulation_only()

	zero_spec := WorldModelSpec{}
	if _ := zero_spec.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}

	zero_scen := Scenario{}
	if _ := zero_scen.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_input
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}

	zero_prov := WorldModelProviderRef{}
	if _ := zero_prov.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}
}

fn test_new_predicted_step_uncertainty_guards() ! {
	mut m := [1.0, 2.0]
	mut sd_zero := [0.1, 0.0]
	mut sd_ok := [0.1, 0.2]
	defer {
		unsafe {
			m.free()
			sd_zero.free()
			sd_ok.free()
		}
	}

	if _ := new_predicted_step(0, m, sd_ok, 0.0) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_uncertainty
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}

	if _ := new_predicted_step(0, m, sd_zero, 0.5) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_uncertainty
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}

	mut ps := new_predicted_step(0, m, sd_ok, 0.5)!
	assert !ps.is_fact
	ps.destroy()
	ps.destroy() // idempotent
}

fn test_linear_world_model_rmse_and_calibration_oracle() ! {
	spec := WorldModelSpec{
		model_id:     'lin-wm'
		version:      '1.0.0'
		model_digest: ai.digest_str('lin-wm-v1')
		domain:       'cartpole'
		state_dim:    2
		action_dim:   1
		max_horizon:  5
	}
	wm := new_linear_world_model(2, 1, 0.5, 1.0, 0.25, 2.0, 'lin-prov')!
	pref := linear_world_model_ref(&wm)

	mut init := [2.0, 4.0]
	mut a0 := [1.0]
	mut a1 := [0.5]
	mut a2 := [-0.5]
	mut actions := [a0, a1, a2]
	// Exact rollout:
	// step 0: [2.0, 3.0], radius=0.5
	// step 1: [1.5, 2.0], radius=1.0
	// step 2: [0.25, 0.5], radius=2.0
	// Offsets: [0.1, 0.1] (rmse=0.1, l2=0.1414<=0.5), [0.2, 0.2] (rmse=0.2, l2=0.2828<=1.0), [0.3, 0.3] (rmse=0.3, l2=0.4242<=2.0)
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
	scen := Scenario{
		scenario_id:         'scen-1'
		domain:              'cartpole'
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

	ctx := bctx.background()
	mut rep := evaluate_scenario(&ctx, spec, &scen, pref)!
	defer {
		rep.destroy()
		rep.destroy()
	}
	assert rep.is_valid()
	assert rep.horizon_steps == 3
	assert rep.step_count() == 3
	assert !rep.predictions_are_facts
	assert math.abs(rep.mean_rmse - 0.2) < 1e-12
	assert math.abs(rep.mean_uncertainty - ((0.5 + 1.0 + 2.0) / 3.0)) < 1e-12
	assert math.abs(rep.calibration_coverage - 1.0) < 1e-12

	s1 := rep.step_at(1)!
	assert s1.step == 1
	assert !s1.is_fact
	assert math.abs(s1.mean_state[0] - 1.5) < 1e-12
	assert math.abs(s1.uncertainty_radius - 1.0) < 1e-12

	if _ := rep.step_at(3) {
		assert false
	} else {
		assert errors.code_of(err) == err_out_of_bounds
		errors.destroy_error(err)
	}
}

fn test_negative_zero_uncertainty_fact_domain_mismatch_and_cancel() ! {
	spec := WorldModelSpec{
		model_id:     'lin-wm'
		version:      '1.0.0'
		model_digest: ai.digest_str('lin-wm-v1')
		domain:       'cartpole'
		state_dim:    2
		action_dim:   1
		max_horizon:  5
	}
	mut init := [1.0, 2.0]
	mut a0 := [0.5]
	mut actions := [a0]
	mut o0 := [1.0, 2.0]
	mut obs := [o0]
	defer {
		unsafe {
			init.free()
			a0.free()
			actions.free()
			o0.free()
			obs.free()
		}
	}
	scen := Scenario{
		scenario_id:         'scen-neg'
		domain:              'cartpole'
		source:              .synthetic_sim
		dataset_digest:      ai.digest_str('ds-neg')
		initial_state:       init
		actions:             actions
		observed_trajectory: obs
		provenance:          ai.ProvenanceTag{
			origin:     .synthetic_simulation
			data_class: .internal
			source_id:  'sim-1'
			tenant_id:  't1'
		}
	}
	mut ctx := bctx.background()
	defer {
		ctx.destroy()
	}

	// Zero-uncertainty provider fails closed with err_invalid_uncertainty.
	zp := ZeroUncProvider{}
	zref := WorldModelProviderRef{
		self:        voidptr(&zp)
		step_fn:     zero_unc_step
		provider_id: 'zero-unc'
		version:     '0.1.0'
	}
	if _ := evaluate_scenario(&ctx, spec, &scen, zref) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_uncertainty
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}

	// Fact-claiming provider fails closed with err_invalid_uncertainty.
	fref := WorldModelProviderRef{
		self:        voidptr(&zp)
		step_fn:     fact_claiming_step
		provider_id: 'fact-claim'
		version:     '0.1.0'
	}
	if _ := evaluate_scenario(&ctx, spec, &scen, fref) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_uncertainty
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}

	// Domain mismatch rejected with err_invalid_input.
	wm := new_linear_world_model(2, 1, 0.5, 1.0, 0.25, 2.0, 'lin-prov')!
	pref := linear_world_model_ref(&wm)
	bad_domain_scen := Scenario{
		scenario_id:         'scen-bad-dom'
		domain:              'quadrotor'
		source:              .synthetic_sim
		dataset_digest:      ai.digest_str('ds-neg')
		initial_state:       init
		actions:             actions
		observed_trajectory: obs
		provenance:          ai.ProvenanceTag{
			origin:     .synthetic_simulation
			data_class: .internal
			source_id:  'sim-1'
			tenant_id:  't1'
		}
	}
	if _ := evaluate_scenario(&ctx, spec, &bad_domain_scen, pref) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_input
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}

	// Canceled context aborts rollout with err_canceled.
	mut cctx, mut cancel := bctx.with_cancel_bounded(mut ctx, 4, 4)!
	defer {
		cancel.close()
		cctx.destroy()
	}
	cancel.cancel()
	if _ := evaluate_scenario(&cctx, spec, &scen, pref) {
		assert false
	} else {
		assert errors.code_of(err) == err_canceled
		assert errors.category_of(err) == .canceled
		errors.destroy_error(err)
	}
}

struct HugeUncProvider {}

fn huge_unc_step(self voidptr, ctx &bctx.Context, step int, state []f64, action []f64) !PredictedStep {
	_ = self
	_ = ctx
	_ = state
	_ = action
	mean := [0.0, 0.0]
	sd := [1.0, 1.0]
	defer {
		unsafe {
			mean.free()
			sd.free()
		}
	}
	return new_predicted_step(step, mean, sd, 1e308)
}

fn test_uncertainty_sum_overflow_fails_closed() ! {
	spec := WorldModelSpec{
		model_id:     'wm-ovf'
		version:      '1.0.0'
		model_digest: ai.digest_str('wm-ovf-bytes')
		domain:       'cartpole'
		state_dim:    2
		action_dim:   1
		max_horizon:  4
	}
	init := [0.0, 0.0]
	a0 := [0.0]
	a1 := [0.0]
	actions := [a0, a1]
	o0 := [0.0, 0.0]
	o1 := [0.0, 0.0]
	obs := [o0, o1]
	defer {
		unsafe {
			init.free()
			a0.free()
			a1.free()
			actions.free()
			o0.free()
			o1.free()
			obs.free()
		}
	}
	scen := Scenario{
		scenario_id:         'scen-ovf'
		domain:              'cartpole'
		source:              .synthetic_sim
		dataset_digest:      ai.digest_str('ds-ovf')
		initial_state:       init
		actions:             actions
		observed_trajectory: obs
		provenance:          ai.ProvenanceTag{
			origin:     .synthetic_simulation
			data_class: .internal
			source_id:  'sim-ovf'
			tenant_id:  't1'
		}
	}
	hp := HugeUncProvider{}
	href := WorldModelProviderRef{
		self:        voidptr(&hp)
		step_fn:     huge_unc_step
		provider_id: 'huge-unc'
		version:     '0.1.0'
	}
	mut ctx := bctx.background()
	defer {
		ctx.destroy()
	}
	if mut rep := evaluate_scenario(&ctx, spec, &scen, href) {
		rep.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}
}
