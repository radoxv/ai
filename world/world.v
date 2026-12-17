// Module world implements offline world-model research and simulation
// evaluation producing predictions with mandatory positive uncertainty bounds
// and explicit separation from observed physical facts.
module world

import ai
import base.context as bctx
import base.errors
import inspect
import math

// Local stable error codes for module ai.world (152100..152199).
pub const err_invalid_config = 152101
pub const err_uninitialized = 152102
pub const err_invalid_input = 152103
pub const err_shape_mismatch = 152104
pub const err_nan_or_inf = 152105
pub const err_invalid_uncertainty = 152106
pub const err_provider_failed = 152107
pub const err_out_of_bounds = 152108
pub const err_invalid_context = 152109
pub const err_canceled = 152110
pub const err_deadline_exceeded = 152111
pub const err_not_implemented = 152199

// ScenarioSource distinguishes real recorded trajectories from synthetic simulation runs.
// Zero value .unset fails closed.
pub enum ScenarioSource {
	unset
	recorded_real
	synthetic_sim
}

// WorldModelSpec pins world-model identity, digest, domain, state/action dimensions, and max horizon.
pub struct WorldModelSpec {
pub:
	model_id     string
	version      string
	model_digest inspect.Digest
	domain       string
	state_dim    int
	action_dim   int
	max_horizon  int
}

// Scenario defines an offline trajectory evaluation input with explicit source provenance.
pub struct Scenario {
pub:
	scenario_id         string
	domain              string
	source              ScenarioSource
	dataset_digest      inspect.Digest
	initial_state       []f64
	actions             [][]f64
	observed_trajectory [][]f64
	provenance          ai.ProvenanceTag
}

// PredictedStep owns one predicted mean state and strictly positive uncertainty bounds (never a fact).
pub struct PredictedStep {
pub:
	step               int
	mean_state         []f64
	std_dev            []f64
	uncertainty_radius f64
	is_fact            bool
mut:
	owned bool
}

// PredictedStepView is a borrowed read-only view returned by PredictionReport.step_at (never destroy).
pub struct PredictedStepView {
pub:
	step               int
	mean_state         []f64
	std_dev            []f64
	uncertainty_radius f64
	is_fact            bool
}

// WorldStepFn advances a world model one step, returning a PredictedStep with positive uncertainty.
pub type WorldStepFn = fn (self voidptr, ctx &bctx.Context, step int, state []f64, action []f64) !PredictedStep

// WorldModelProviderRef adapts an offline world-model simulator or neural transition predictor.
pub struct WorldModelProviderRef {
pub:
	self        voidptr     = unsafe { nil }
	step_fn     WorldStepFn = unsafe { nil }
	provider_id string
	version     string
}

// LinearWorldModel is a deterministic pure-V state-space reference world model with uncertainty growth.
pub struct LinearWorldModel {
mut:
	initialized       bool
	state_dim         int
	action_dim        int
	decay             f64
	action_gain       f64
	base_std          f64
	std_growth_factor f64
	provider_id       string
}

// PredictionReport summarizes trajectory RMSE, mean uncertainty, calibration coverage, and predicted steps.
pub struct PredictionReport {
pub:
	model_digest          inspect.Digest
	scenario_id           string
	source                ScenarioSource
	horizon_steps         int
	mean_rmse             f64
	mean_uncertainty      f64
	calibration_coverage  f64
	predictions_are_facts bool
mut:
	initialized bool
	steps       []PredictedStep
}

// predictions_are_observed_facts reports false: world-model rollouts are uncertain predictions, never facts.
pub fn predictions_are_observed_facts() bool {
	return false
}

// is_offline_simulation_only reports true: ai.world operates strictly offline for research/simulation.
pub fn is_offline_simulation_only() bool {
	return true
}

fn clone_str_owned(s string) string {
	return if s == '' { '' } else { s.clone() }
}

fn free_str_owned(s string) {
	if s != '' {
		unsafe { s.free() }
	}
}

fn clone_f64s(src []f64) []f64 {
	if src.len == 0 {
		return []f64{}
	}
	mut out := []f64{len: src.len, cap: src.len}
	for i := 0; i < src.len; i++ {
		out[i] = src[i]
	}
	return out
}

// validate verifies WorldModelSpec identity, valid digest, domain, and positive dimensions/horizon.
pub fn (s WorldModelSpec) validate() ! {
	if !ai.is_safe_id(s.model_id) || !ai.is_safe_id(s.version) || !s.model_digest.is_valid()
		|| !ai.is_safe_id(s.domain) || s.state_dim <= 0 || s.action_dim <= 0
		|| s.max_horizon <= 0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid world model spec')
	}
}

// validate verifies Scenario identifiers, source, digest, aligned shapes, finite values, and provenance.
pub fn (s Scenario) validate() ! {
	if !ai.is_safe_id(s.scenario_id) || !ai.is_safe_id(s.domain) || s.source == .unset
		|| !s.dataset_digest.is_valid() || s.initial_state.len == 0 || s.actions.len == 0 {
		return errors.new_literal(err_invalid_input, .invalid_input, 'invalid scenario fields')
	}
	if s.observed_trajectory.len != s.actions.len {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'observed_trajectory length must match actions length')
	}
	s.provenance.validate() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_input, .invalid_input, 'invalid scenario provenance')
	}
	for v in s.initial_state {
		if !math.is_finite(v) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite value in initial_state')
		}
	}
	if s.actions[0].len == 0 {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'action vector must not be empty')
	}
	action_dim := s.actions[0].len
	state_dim := s.initial_state.len
	for t := 0; t < s.actions.len; t++ {
		if s.actions[t].len != action_dim {
			return errors.new_literal(err_shape_mismatch, .invalid_input, 'inconsistent action vector dimension')
		}
		for a in s.actions[t] {
			if !math.is_finite(a) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite value in actions')
			}
		}
		if s.observed_trajectory[t].len != state_dim {
			return errors.new_literal(err_shape_mismatch, .invalid_input, 'observed_trajectory step dimension mismatch')
		}
		for o in s.observed_trajectory[t] {
			if !math.is_finite(o) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite value in observed_trajectory')
			}
		}
	}
}

// new_predicted_step constructs an owned PredictedStep after validating finite positive uncertainty bounds.
pub fn new_predicted_step(step int, mean_state []f64, std_dev []f64, uncertainty_radius f64) !PredictedStep {
	if step < 0 {
		return errors.new_literal(err_invalid_input, .invalid_input, 'step must be non-negative')
	}
	if mean_state.len == 0 || std_dev.len != mean_state.len {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'mean_state and std_dev must be non-empty and equal length')
	}
	for v in mean_state {
		if !math.is_finite(v) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite value in mean_state')
		}
	}
	if !math.is_finite(uncertainty_radius) || uncertainty_radius <= 0.0 {
		return errors.new_literal(err_invalid_uncertainty, .invalid_input, 'uncertainty_radius must be finite and positive')
	}
	for sd in std_dev {
		if !math.is_finite(sd) || sd <= 0.0 {
			return errors.new_literal(err_invalid_uncertainty, .invalid_input, 'std_dev entries must be finite and positive')
		}
	}
	return PredictedStep{
		step:               step
		mean_state:         clone_f64s(mean_state)
		std_dev:            clone_f64s(std_dev)
		uncertainty_radius: uncertainty_radius
		is_fact:            false
		owned:              true
	}
}

// destroy releases PredictedStep owned vectors idempotently under -gc none.
pub fn (mut p PredictedStep) destroy() {
	if !p.owned {
		return
	}
	p.owned = false
	if p.mean_state.cap > 0 {
		unsafe { p.mean_state.free() }
	}
	if p.std_dev.cap > 0 {
		unsafe { p.std_dev.free() }
	}
	p = PredictedStep{}
}

// validate checks WorldModelProviderRef function pointer and provider identity.
pub fn (p WorldModelProviderRef) validate() ! {
	if p.self == unsafe { nil } || p.step_fn == unsafe { nil }
		|| !ai.is_safe_id(p.provider_id) || !ai.is_safe_id(p.version) {
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid world model provider ref')
	}
}

// new_linear_world_model constructs a deterministic pure-V reference world model with uncertainty growth.
pub fn new_linear_world_model(state_dim int, action_dim int, decay f64, action_gain f64, base_std f64, std_growth_factor f64, provider_id string) !LinearWorldModel {
	if state_dim <= 0 || action_dim <= 0 || !math.is_finite(decay) || !math.is_finite(action_gain)
		|| !math.is_finite(base_std) || base_std <= 0.0 || !math.is_finite(std_growth_factor)
		|| std_growth_factor < 1.0 || !ai.is_safe_id(provider_id) {
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid linear world model parameters')
	}
	return LinearWorldModel{
		initialized:       true
		state_dim:         state_dim
		action_dim:        action_dim
		decay:             decay
		action_gain:       action_gain
		base_std:          base_std
		std_growth_factor: std_growth_factor
		provider_id:       provider_id
	}
}

fn linear_world_step_fn(self voidptr, ctx &bctx.Context, step int, state []f64, action []f64) !PredictedStep {
	ai.check_ctx(ctx, err_invalid_context, err_canceled, err_deadline_exceeded)!
	if self == unsafe { nil } {
		return errors.new_literal(err_invalid_config, .invalid_input, 'linear world model self must not be nil')
	}
	m := unsafe { &LinearWorldModel(self) }
	if !m.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized linear world model')
	}
	if step < 0 {
		return errors.new_literal(err_invalid_input, .invalid_input, 'step must be non-negative')
	}
	if state.len != m.state_dim || action.len != m.action_dim {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'state or action dimension mismatch')
	}
	mut next_mean := []f64{len: m.state_dim, cap: m.state_dim}
	mut std := []f64{len: m.state_dim, cap: m.state_dim}
	defer {
		unsafe {
			next_mean.free()
			std.free()
		}
	}
	s_val := m.base_std * math.pow(m.std_growth_factor, f64(step))
	if !math.is_finite(s_val) || s_val <= 0.0 {
		return errors.new_literal(err_invalid_uncertainty, .invalid_input, 'non-finite or non-positive std_dev')
	}
	for i := 0; i < m.state_dim; i++ {
		val := m.decay * state[i] + m.action_gain * action[i % m.action_dim]
		if !math.is_finite(val) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite linear world step state')
		}
		next_mean[i] = val
		std[i] = s_val
	}
	radius := s_val * 2.0
	return new_predicted_step(step, next_mean, std, radius)
}

// linear_world_model_ref returns a non-Result borrowed WorldModelProviderRef pointing to m (m must outlive evaluation).
pub fn linear_world_model_ref(m &LinearWorldModel) WorldModelProviderRef {
	return WorldModelProviderRef{
		self:        voidptr(m)
		step_fn:     linear_world_step_fn
		provider_id: m.provider_id
		version:     '0.1.0'
	}
}

// is_valid reports whether PredictionReport is initialized.
pub fn (r &PredictionReport) is_valid() bool {
	return r.initialized
}

// step_count returns the number of predicted horizon steps stored in PredictionReport.
pub fn (r &PredictionReport) step_count() int {
	return r.steps.len
}

// step_at returns a borrowed PredictedStepView at index, or err_out_of_bounds.
pub fn (r &PredictionReport) step_at(index int) !PredictedStepView {
	if !r.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized prediction report')
	}
	if index < 0 || index >= r.steps.len {
		return errors.new_literal(err_out_of_bounds, .invalid_input, 'step index out of bounds')
	}
	s := r.steps[index]
	return PredictedStepView{
		step:               s.step
		mean_state:         s.mean_state
		std_dev:            s.std_dev
		uncertainty_radius: s.uncertainty_radius
		is_fact:            false
	}
}

// destroy releases all PredictedSteps in PredictionReport idempotently under -gc none.
pub fn (mut r PredictionReport) destroy() {
	if !r.initialized {
		return
	}
	r.initialized = false
	for i := 0; i < r.steps.len; i++ {
		r.steps[i].destroy()
	}
	if r.steps.cap > 0 {
		unsafe { r.steps.free() }
	}
	free_str_owned(r.scenario_id)
	r = PredictionReport{}
}

// evaluate_scenario runs an offline world-model rollout and verifies positive uncertainty and RMSE.
pub fn evaluate_scenario(ctx &bctx.Context, spec WorldModelSpec, scenario &Scenario, provider WorldModelProviderRef) !PredictionReport {
	ai.check_ctx(ctx, err_invalid_context, err_canceled, err_deadline_exceeded)!
	spec.validate()!
	if scenario == unsafe { nil } {
		return errors.new_literal(err_invalid_input, .invalid_input, 'scenario must not be nil')
	}
	scenario.validate()!
	provider.validate()!
	if scenario.domain != spec.domain {
		return errors.new_literal(err_invalid_input, .invalid_input, 'scenario domain does not match spec domain')
	}
	if scenario.initial_state.len != spec.state_dim || scenario.actions[0].len != spec.action_dim
		|| scenario.actions.len > spec.max_horizon {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'scenario dimensions or horizon exceed spec')
	}

	mut steps := []PredictedStep{cap: scenario.actions.len}
	unsafe { steps.flags.set(.noslices) }
	mut ok := false
	defer {
		if !ok {
			for j := 0; j < steps.len; j++ {
				steps[j].destroy()
			}
			if steps.cap > 0 {
				unsafe { steps.free() }
			}
		}
	}

	mut cur_state := clone_f64s(scenario.initial_state)
	defer {
		if cur_state.cap > 0 {
			unsafe { cur_state.free() }
		}
	}

	mut sum_rmse := 0.0
	mut sum_uncertainty := 0.0
	mut covered := 0

	for t := 0; t < scenario.actions.len; t++ {
		ai.check_ctx(ctx, err_invalid_context, err_canceled, err_deadline_exceeded)!
		mut ps := provider.step_fn(provider.self, ctx, t, cur_state, scenario.actions[t]) or {
			code := errors.code_of(err)
			cat := errors.category_of(err)
			errors.destroy_error(err)
			if code == err_invalid_uncertainty {
				return errors.new_literal(err_invalid_uncertainty, .invalid_input, 'provider returned invalid uncertainty')
			}
			if code == err_canceled || code == err_deadline_exceeded || code == err_invalid_context {
				return errors.new_literal(code, cat, 'context error during rollout')
			}
			return errors.new_literal(err_provider_failed, .unavailable, 'world model provider step failed')
		}
		if ps.is_fact {
			ps.destroy()
			return errors.new_literal(err_invalid_uncertainty, .invalid_input, 'predicted step must not be marked as fact')
		}
		if !math.is_finite(ps.uncertainty_radius) || ps.uncertainty_radius <= 0.0 {
			ps.destroy()
			return errors.new_literal(err_invalid_uncertainty, .invalid_input, 'predicted step uncertainty_radius must be finite and positive')
		}
		if ps.mean_state.len != spec.state_dim || ps.std_dev.len != spec.state_dim {
			ps.destroy()
			return errors.new_literal(err_shape_mismatch, .invalid_input, 'predicted step dimension mismatch')
		}
		for j := 0; j < spec.state_dim; j++ {
			if !math.is_finite(ps.mean_state[j]) {
				ps.destroy()
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite predicted mean_state')
			}
			if !math.is_finite(ps.std_dev[j]) || ps.std_dev[j] <= 0.0 {
				ps.destroy()
				return errors.new_literal(err_invalid_uncertainty, .invalid_input, 'predicted step std_dev must be finite and positive')
			}
		}

		obs := scenario.observed_trajectory[t]
		mut sq_sum := 0.0
		for j := 0; j < spec.state_dim; j++ {
			diff := ps.mean_state[j] - obs[j]
			sq_sum += diff * diff
		}
		if !math.is_finite(sq_sum) {
			ps.destroy()
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite prediction error')
		}
		l2 := math.sqrt(sq_sum)
		rmse := math.sqrt(sq_sum / f64(spec.state_dim))
		if !math.is_finite(l2) || !math.is_finite(rmse) {
			ps.destroy()
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite prediction error')
		}
		if l2 <= ps.uncertainty_radius {
			covered++
		}
		next_sum_rmse := sum_rmse + rmse
		next_sum_unc := sum_uncertainty + ps.uncertainty_radius
		if !math.is_finite(next_sum_rmse) || !math.is_finite(next_sum_unc) {
			ps.destroy()
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'cumulative rollout metric overflowed to non-finite')
		}
		sum_rmse = next_sum_rmse
		sum_uncertainty = next_sum_unc
		for j := 0; j < spec.state_dim; j++ {
			cur_state[j] = ps.mean_state[j]
		}
		steps << ps
	}

	horizon := steps.len
	ok = true
	return PredictionReport{
		model_digest:          spec.model_digest
		scenario_id:           clone_str_owned(scenario.scenario_id)
		source:                scenario.source
		horizon_steps:         horizon
		mean_rmse:             sum_rmse / f64(horizon)
		mean_uncertainty:      sum_uncertainty / f64(horizon)
		calibration_coverage:  f64(covered) / f64(horizon)
		predictions_are_facts: false
		initialized:           true
		steps:                 steps
	}
}
