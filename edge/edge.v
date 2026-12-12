// Module edge implements privacy-first routing across local CPU/NPU/GPU
// profiles and optional remote services under explicit quality floors,
// latency/energy/cost budgets, and degraded offline fallback rules.
module edge

import ai
import ai.models
import base.errors
import compute
import math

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

fn clone_str_owned(s string) string {
	return if s == '' { '' } else { s.clone() }
}

fn free_str_owned(s string) {
	if s != '' {
		unsafe { s.free() }
	}
}

fn is_finite_f64(v f64) bool {
	return !math.is_nan(v) && !math.is_inf(v, 0)
}

fn is_network_target(k TargetKind) bool {
	return k == .remote_on_prem || k == .remote_public_cloud
}

fn balanced_score(d DeviceProfile, policy RoutePolicy) f64 {
	lat_norm := d.measured_latency_ms / policy.max_latency_ms
	eng_norm := d.measured_energy_mj / policy.max_energy_mj
	cost_norm := d.cost_per_1k_tokens / (policy.max_cost_per_1k + 1.0)
	return lat_norm + eng_norm + cost_norm
}

fn is_better_target(cand DeviceProfile, best DeviceProfile, policy RoutePolicy) bool {
	match policy.goal {
		.min_latency {
			if cand.measured_latency_ms != best.measured_latency_ms {
				return cand.measured_latency_ms < best.measured_latency_ms
			}
		}
		.min_energy {
			if cand.measured_energy_mj != best.measured_energy_mj {
				return cand.measured_energy_mj < best.measured_energy_mj
			}
		}
		.min_cost {
			if cand.cost_per_1k_tokens != best.cost_per_1k_tokens {
				return cand.cost_per_1k_tokens < best.cost_per_1k_tokens
			}
		}
		.balanced {
			c_score := balanced_score(cand, policy)
			b_score := balanced_score(best, policy)
			if c_score != b_score {
				return c_score < b_score
			}
		}
		.unset {}
	}
	return cand.target_id < best.target_id
}

// validate verifies finite QualityFloor bounds in [0, 1] and degraded <= min accuracy.
pub fn (q QualityFloor) validate() ! {
	if !is_finite_f64(q.min_accuracy) || !is_finite_f64(q.degraded_min_accuracy) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'quality floor must be finite')
	}
	if q.min_accuracy <= 0.0 || q.min_accuracy > 1.0 || q.degraded_min_accuracy < 0.0
		|| q.degraded_min_accuracy > 1.0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'quality floor accuracy must be in (0, 1]')
	}
	if q.allow_degraded_offline_fallback
		&& (q.degraded_min_accuracy <= 0.0 || q.degraded_min_accuracy > q.min_accuracy) {
		return errors.new_literal(err_invalid_config, .invalid_input, 'degraded_min_accuracy must be in (0, min_accuracy]')
	}
}

// validate verifies DeviceProfile identifiers, kind, descriptor, and finite non-negative metrics.
pub fn (d DeviceProfile) validate() ! {
	if !ai.is_safe_id(d.target_id) || d.kind == .unset || !d.descriptor.is_valid()
		|| d.available_memory_bytes == 0 {
		return errors.new_literal(err_invalid_input, .invalid_input, 'invalid device profile identity or memory')
	}
	if !is_finite_f64(d.measured_latency_ms) || !is_finite_f64(d.measured_energy_mj)
		|| !is_finite_f64(d.measured_accuracy) || !is_finite_f64(d.cost_per_1k_tokens) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'device profile metrics must be finite')
	}
	if d.measured_latency_ms <= 0.0 || d.measured_energy_mj < 0.0
		|| d.measured_accuracy < 0.0 || d.measured_accuracy > 1.0 || d.cost_per_1k_tokens < 0.0 {
		return errors.new_literal(err_invalid_input, .invalid_input, 'device profile metrics out of valid range')
	}
}

// validate verifies LocalModel references a valid ModelRef and positive memory footprint.
pub fn (m LocalModel) validate() ! {
	if !m.model_ref.is_valid() || !ai.is_safe_id(m.target_id) || m.required_memory_bytes == 0
		|| !ai.is_safe_id(m.backend_name) {
		return errors.new_literal(err_invalid_input, .invalid_input, 'invalid local model specification')
	}
}

// validate verifies RoutePolicy privacy tier, data class ceiling, quality floor, goal, and limits.
pub fn (p RoutePolicy) validate() ! {
	if p.privacy == .unset || p.max_data_class_remote == .unset || p.goal == .unset {
		return errors.new_literal(err_invalid_config, .invalid_input, 'route policy privacy, data_class, and goal must be set')
	}
	p.quality.validate()!
	if !is_finite_f64(p.max_latency_ms) || !is_finite_f64(p.max_energy_mj)
		|| !is_finite_f64(p.max_cost_per_1k) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'route policy limits must be finite')
	}
	if p.max_latency_ms <= 0.0 || p.max_energy_mj <= 0.0 || p.max_cost_per_1k < 0.0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'route policy limits must be positive/non-negative')
	}
}

// is_valid reports whether RouteDecision represents a valid routing outcome.
pub fn (d RouteDecision) is_valid() bool {
	return d.initialized && d.target_kind != .unset
}

// validate checks positive RouterConfig capacity.
pub fn (c RouterConfig) validate() ! {
	if c.max_devices <= 0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'max_devices must be positive')
	}
}

// new_router creates an empty bounded EdgeRouter.
pub fn new_router(cfg RouterConfig) !EdgeRouter {
	cfg.validate()!
	mut devices := []DeviceProfile{cap: cfg.max_devices}
	unsafe { devices.flags.set(.noslices) }
	mut local_models := []LocalModel{cap: cfg.max_devices}
	unsafe { local_models.flags.set(.noslices) }
	return EdgeRouter{
		initialized:  true
		max_devices:  cfg.max_devices
		devices:      devices
		local_models: local_models
	}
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
	if !r.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized edge router')
	}
	profile.validate()!
	for d in r.devices {
		if d.target_id == profile.target_id {
			return errors.new_literal(err_duplicate_target, .conflict, 'duplicate target_id')
		}
	}
	if r.devices.len >= r.max_devices {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'edge router device capacity exceeded')
	}
	r.devices << DeviceProfile{
		target_id:              clone_str_owned(profile.target_id)
		kind:                   profile.kind
		descriptor:             profile.descriptor
		measured_latency_ms:    profile.measured_latency_ms
		measured_energy_mj:     profile.measured_energy_mj
		measured_accuracy:      profile.measured_accuracy
		cost_per_1k_tokens:     profile.cost_per_1k_tokens
		available_memory_bytes: profile.available_memory_bytes
		is_online:              profile.is_online
		is_measured:            profile.is_measured
	}
}

// register_local_model binds a verified LocalModel to a registered local target_id.
pub fn (mut r EdgeRouter) register_local_model(model LocalModel) ! {
	if !r.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized edge router')
	}
	model.validate()!
	mut found_local := false
	for d in r.devices {
		if d.target_id == model.target_id {
			if is_network_target(d.kind) {
				return errors.new_literal(err_invalid_input, .invalid_input, 'local model cannot bind to network target')
			}
			found_local = true
			break
		}
	}
	if !found_local {
		return errors.new_literal(err_invalid_input, .invalid_input, 'target_id not registered as local device')
	}
	if r.local_models.len >= r.max_devices {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'edge router local model capacity exceeded')
	}
	r.local_models << LocalModel{
		model_ref:             model.model_ref.clone()
		target_id:             clone_str_owned(model.target_id)
		required_memory_bytes: model.required_memory_bytes
		backend_name:          clone_str_owned(model.backend_name)
	}
}

// route selects the optimal target, enforcing privacy and offline constraints strictly before cost.
pub fn (r &EdgeRouter) route(provenance ai.ProvenanceTag, required_memory_bytes u64, policy RoutePolicy) !RouteDecision {
	if !r.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized edge router')
	}
	provenance.validate() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_input, .invalid_input, 'invalid provenance')
	}
	if required_memory_bytes == 0 {
		return errors.new_literal(err_invalid_input, .invalid_input, 'required_memory_bytes must be positive')
	}
	policy.validate()!

	mut privacy_eligible := []int{cap: r.devices.len}
	unsafe { privacy_eligible.flags.set(.noslices) }
	defer {
		if privacy_eligible.cap > 0 {
			unsafe { privacy_eligible.free() }
		}
	}
	mut rejected_for_privacy := 0
	for i := 0; i < r.devices.len; i++ {
		d := r.devices[i]
		is_net := is_network_target(d.kind)
		if policy.offline_mode && is_net {
			rejected_for_privacy++
			continue
		}
		if !d.is_online {
			continue
		}
		if policy.privacy == .local_only_strict && is_net {
			rejected_for_privacy++
			continue
		}
		if policy.privacy == .on_prem_private && d.kind == .remote_public_cloud {
			rejected_for_privacy++
			continue
		}
		if is_net {
			exceeds := ai.data_class_exceeds(provenance.data_class, policy.max_data_class_remote) or {
				errors.destroy_error(err)
				return errors.new_literal(err_invalid_input, .invalid_input, 'invalid data class comparison')
			}
			if exceeds {
				rejected_for_privacy++
				continue
			}
		}
		privacy_eligible << i
	}

	mut rejected_for_quality := 0
	mut best_idx := -1
	for idx in privacy_eligible {
		d := r.devices[idx]
		if d.available_memory_bytes < required_memory_bytes
			|| d.measured_latency_ms > policy.max_latency_ms
			|| d.measured_energy_mj > policy.max_energy_mj
			|| d.cost_per_1k_tokens > policy.max_cost_per_1k {
			continue
		}
		if d.measured_accuracy < policy.quality.min_accuracy {
			rejected_for_quality++
			continue
		}
		if best_idx < 0 || is_better_target(d, r.devices[best_idx], policy) {
			best_idx = idx
		}
	}
	if best_idx >= 0 {
		sel := r.devices[best_idx]
		return RouteDecision{
			selected_target_id:    sel.target_id
			target_kind:           sel.kind
			used_offline_fallback: false
			predicted_accuracy:    sel.measured_accuracy
			predicted_latency_ms:  sel.measured_latency_ms
			predicted_energy_mj:   sel.measured_energy_mj
			predicted_cost:        sel.cost_per_1k_tokens
			rejected_for_privacy:  rejected_for_privacy
			rejected_for_quality:  rejected_for_quality
			initialized:           true
		}
	}

	if policy.offline_mode && policy.quality.allow_degraded_offline_fallback {
		for idx in privacy_eligible {
			d := r.devices[idx]
			if is_network_target(d.kind) {
				continue
			}
			if d.available_memory_bytes < required_memory_bytes
				|| d.measured_latency_ms > policy.max_latency_ms
				|| d.measured_energy_mj > policy.max_energy_mj
				|| d.cost_per_1k_tokens > policy.max_cost_per_1k {
				continue
			}
			if d.measured_accuracy < policy.quality.degraded_min_accuracy {
				continue
			}
			if best_idx < 0 || is_better_target(d, r.devices[best_idx], policy) {
				best_idx = idx
			}
		}
		if best_idx >= 0 {
			sel := r.devices[best_idx]
			return RouteDecision{
				selected_target_id:    sel.target_id
				target_kind:           sel.kind
				used_offline_fallback: true
				predicted_accuracy:    sel.measured_accuracy
				predicted_latency_ms:  sel.measured_latency_ms
				predicted_energy_mj:   sel.measured_energy_mj
				predicted_cost:        sel.cost_per_1k_tokens
				rejected_for_privacy:  rejected_for_privacy
				rejected_for_quality:  rejected_for_quality
				initialized:           true
			}
		}
	}

	if rejected_for_quality > 0 {
		return errors.new_literal(err_quality_floor_unmet, .unavailable, 'no eligible target met quality floor')
	}
	if rejected_for_privacy > 0 {
		return errors.new_literal(err_privacy_denied, .conflict, 'all targets denied by privacy or data class policy')
	}
	return errors.new_literal(err_no_eligible_target, .unavailable, 'no eligible target met resource constraints')
}

// destroy releases EdgeRouter device and model tables idempotently under -gc none.
pub fn (mut r EdgeRouter) destroy() {
	if !r.initialized {
		return
	}
	r.initialized = false
	for d in r.devices {
		free_str_owned(d.target_id)
	}
	if r.devices.cap > 0 {
		unsafe { r.devices.free() }
	}
	for mut m in r.local_models {
		m.model_ref.destroy()
		free_str_owned(m.target_id)
		free_str_owned(m.backend_name)
	}
	if r.local_models.cap > 0 {
		unsafe { r.local_models.free() }
	}
	r.devices = []DeviceProfile{}
	r.local_models = []LocalModel{}
}
