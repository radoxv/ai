// Module edge implements privacy-first routing across local CPU/NPU/GPU
// profiles and optional remote services under explicit quality floors,
// latency/energy/cost budgets, and degraded offline fallback rules.
module edge

import ai
import ai.models
import base.errors
import compute

// Local stable error codes for module ai.edge (151800..151899).
pub const err_invalid_config = 151801
pub const err_uninitialized = 151802
pub const err_invalid_input = 151803
pub const err_duplicate_target = 151804
pub const err_limit_exceeded = 151805
pub const err_no_eligible_target = 151806
pub const err_privacy_denied = 151807
pub const err_quality_floor_unmet = 151808
pub const err_nan_or_inf = 151809
pub const err_not_implemented = 151899

// PrivacyTier defines whether remote services may ever be considered.
// Zero value .unset fails closed.
pub enum PrivacyTier {
	unset
	local_only_strict
	on_prem_private
	remote_allowed
}

// TargetKind classifies an edge execution target by verified locality zone.
// Zero value .unset fails closed.
pub enum TargetKind {
	unset
	local_cpu
	local_npu
	local_gpu
	remote_on_prem
	remote_public_cloud
}

// OptimizeGoal selects the ranking objective among privacy- and quality-eligible targets.
// Zero value .unset fails closed.
pub enum OptimizeGoal {
	unset
	min_latency
	min_energy
	min_cost
	balanced
}

// QualityFloor sets accuracy minimums and explicit opt-in for degraded offline fallback.
pub struct QualityFloor {
pub:
	min_accuracy                    f64
	allow_degraded_offline_fallback bool
	degraded_min_accuracy           f64
}

// DeviceProfile records measured target capabilities, latency, energy, accuracy, and memory.
pub struct DeviceProfile {
pub:
	target_id              string
	kind                   TargetKind
	descriptor             compute.DeviceDescriptor
	measured_latency_ms    f64
	measured_energy_mj     f64
	measured_accuracy      f64
	cost_per_1k_tokens     f64
	available_memory_bytes u64
	is_online              bool
	is_measured            bool
}

// LocalModel associates a verified ModelRef with a local target and memory footprint.
pub struct LocalModel {
pub:
	model_ref             models.ModelRef
	target_id             string
	required_memory_bytes u64
	backend_name          string
}

// RoutePolicy enforces privacy constraints strictly before cost, latency, or energy optimization.
pub struct RoutePolicy {
pub:
	privacy               PrivacyTier
	max_data_class_remote ai.DataClass
	quality               QualityFloor
	goal                  OptimizeGoal
	max_latency_ms        f64
	max_energy_mj         f64
	max_cost_per_1k       f64
	offline_mode          bool
}

// RouteDecision records the selected target, fallback flag, predicted metrics, and rejection counts.
pub struct RouteDecision {
pub:
	selected_target_id    string
	target_kind           TargetKind
	used_offline_fallback bool
	predicted_accuracy    f64
	predicted_latency_ms  f64
	predicted_energy_mj   f64
	predicted_cost        f64
	rejected_for_privacy  int
	rejected_for_quality  int
mut:
	initialized bool
}

// RouterConfig configures maximum device profiles in EdgeRouter.
pub struct RouterConfig {
pub:
	max_devices int
}

// EdgeRouter selects the best eligible target respecting privacy > quality > resource constraints.
pub struct EdgeRouter {
mut:
	initialized  bool
	max_devices  int
	devices      []DeviceProfile
	local_models []LocalModel
}

// validate verifies finite QualityFloor bounds in [0, 1] and degraded <= min accuracy.
pub fn (q QualityFloor) validate() ! {
	_ = q
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// validate verifies DeviceProfile identifiers, kind, descriptor, and finite non-negative metrics.
pub fn (d DeviceProfile) validate() ! {
	_ = d
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// validate verifies LocalModel references a valid ModelRef and positive memory footprint.
pub fn (m LocalModel) validate() ! {
	_ = m
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// validate verifies RoutePolicy privacy tier, data class ceiling, quality floor, goal, and limits.
pub fn (p RoutePolicy) validate() ! {
	_ = p
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// is_valid reports whether RouteDecision represents a valid routing outcome.
pub fn (d RouteDecision) is_valid() bool {
	return d.initialized && d.target_kind != .unset
}

// validate checks positive RouterConfig capacity.
pub fn (c RouterConfig) validate() ! {
	_ = c
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// new_router creates an empty bounded EdgeRouter.
pub fn new_router(cfg RouterConfig) !EdgeRouter {
	_ = cfg
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// is_valid reports whether EdgeRouter is initialized.
pub fn (r &EdgeRouter) is_valid() bool {
	return r.initialized
}

// len returns the number of registered DeviceProfiles.
pub fn (r &EdgeRouter) len() int {
	return r.devices.len
}

// add_device validates profile (rejecting duplicate target_ids) and inserts atomically.
pub fn (mut r EdgeRouter) add_device(profile DeviceProfile) ! {
	_ = r
	_ = profile
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// register_local_model binds a verified LocalModel to a registered local target_id.
pub fn (mut r EdgeRouter) register_local_model(model LocalModel) ! {
	_ = r
	_ = model
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// route selects the optimal target, enforcing privacy and offline constraints strictly before cost.
pub fn (r &EdgeRouter) route(provenance ai.ProvenanceTag, required_memory_bytes u64, policy RoutePolicy) !RouteDecision {
	_ = r
	_ = provenance
	_ = required_memory_bytes
	_ = policy
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// destroy releases EdgeRouter device and model tables idempotently under -gc none.
pub fn (mut r EdgeRouter) destroy() {
	if !r.initialized {
		return
	}
	r.initialized = false
	r.devices = []DeviceProfile{}
	r.local_models = []LocalModel{}
}
