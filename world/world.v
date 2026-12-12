// Module world implements offline world-model research and simulation
// evaluation producing predictions with mandatory positive uncertainty bounds
// and explicit separation from observed physical facts.
module world

import ai
import base.context as bctx
import base.errors
import inspect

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

// validate verifies WorldModelSpec identity, valid digest, domain, and positive dimensions/horizon.
pub fn (s WorldModelSpec) validate() ! {
	_ = s
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// validate verifies Scenario identifiers, source, digest, aligned shapes, finite values, and provenance.
pub fn (s Scenario) validate() ! {
	_ = s
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// new_predicted_step constructs an owned PredictedStep after validating finite positive uncertainty bounds.
pub fn new_predicted_step(step int, mean_state []f64, std_dev []f64, uncertainty_radius f64) !PredictedStep {
	_ = step
	_ = mean_state
	_ = std_dev
	_ = uncertainty_radius
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// destroy releases PredictedStep owned vectors idempotently under -gc none.
pub fn (mut p PredictedStep) destroy() {
	if !p.owned {
		return
	}
	p.owned = false
	p.mean_state = []f64{}
	p.std_dev = []f64{}
}

// validate checks WorldModelProviderRef function pointer and provider identity.
pub fn (p WorldModelProviderRef) validate() ! {
	_ = p
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// new_linear_world_model constructs a deterministic pure-V reference world model with uncertainty growth.
pub fn new_linear_world_model(state_dim int, action_dim int, decay f64, action_gain f64, base_std f64, std_growth_factor f64, provider_id string) !LinearWorldModel {
	_ = state_dim
	_ = action_dim
	_ = decay
	_ = action_gain
	_ = base_std
	_ = std_growth_factor
	_ = provider_id
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// linear_world_model_ref returns a non-Result borrowed WorldModelProviderRef pointing to m (m must outlive evaluation).
pub fn linear_world_model_ref(m &LinearWorldModel) WorldModelProviderRef {
	return WorldModelProviderRef{
		self:        voidptr(m)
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
	_ = r
	_ = index
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// destroy releases all PredictedSteps in PredictionReport idempotently under -gc none.
pub fn (mut r PredictionReport) destroy() {
	if !r.initialized {
		return
	}
	r.initialized = false
	r.steps = []PredictedStep{}
}

// evaluate_scenario runs an offline world-model rollout and verifies positive uncertainty and RMSE.
pub fn evaluate_scenario(ctx &bctx.Context, spec WorldModelSpec, scenario &Scenario, provider WorldModelProviderRef) !PredictionReport {
	_ = ctx
	_ = spec
	_ = scenario
	_ = provider
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}
