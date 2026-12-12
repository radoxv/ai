module edge

import ai
import ai.models
import base.errors
import compute
import inspect
import math

fn make_local_desc() compute.DeviceDescriptor {
	return compute.host_cpu_descriptor()
}

fn make_device(id string, kind TargetKind, lat f64, eng f64, acc f64, cost f64, mem u64, online bool) DeviceProfile {
	return DeviceProfile{
		target_id:              id
		kind:                   kind
		descriptor:             make_local_desc()
		measured_latency_ms:    lat
		measured_energy_mj:     eng
		measured_accuracy:      acc
		cost_per_1k_tokens:     cost
		available_memory_bytes: mem
		is_online:              online
		is_measured:            true
	}
}

fn test_zero_policy_and_nan_validation() {
	if _ := (RoutePolicy{}).validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}

	if _ := (QualityFloor{
		min_accuracy:                    0.8
		allow_degraded_offline_fallback: true
		degraded_min_accuracy:           0.9
	}).validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		errors.destroy_error(err)
	}

	if _ := (QualityFloor{
		min_accuracy: math.nan()
	}).validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}

	if _ := new_router(RouterConfig{ max_devices: 0 }) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		errors.destroy_error(err)
	}
}

fn test_privacy_dominates_cost_and_data_class() ! {
	mut router := new_router(RouterConfig{ max_devices: 8 })!
	defer {
		router.destroy()
	}
	assert router.is_valid()

	local_npu := make_device('local-npu', .local_npu, 30.0, 20.0, 0.88, 0.50, 4096, true)
	on_prem_gpu := make_device('on-prem-gpu', .remote_on_prem, 15.0, 40.0, 0.94, 0.20, 16384, true)
	cloud_gpu := make_device('cloud-gpu', .remote_public_cloud, 5.0, 10.0, 0.99, 0.01, 65536, true)

	router.add_device(local_npu)!
	// Duplicate rejected atomically
	if _ := router.add_device(local_npu) {
		assert false
	} else {
		assert errors.code_of(err) == err_duplicate_target
		assert errors.category_of(err) == .conflict
		errors.destroy_error(err)
	}
	router.add_device(on_prem_gpu)!
	router.add_device(cloud_gpu)!
	assert router.len() == 3

	// Register a LocalModel
	b := [u8(1), 2, 3]
	d := inspect.sha256_bytes(b)
	unsafe { b.free() }
	mref := models.ModelRef{
		model_id:         'tiny-llm'
		version:          '1.0.0'
		artifact_digest:  d
		tokenizer_digest: d
		quantization:     .int8_symmetric
		license_class:    .permissive_oss
	}
	// Note: test LocalModel.validate rejects invalid ModelRef (initialized == false)
	if _ := (LocalModel{
		model_ref:             mref
		target_id:             'local-npu'
		required_memory_bytes: 1024
		backend_name:          'cpu'
	}).validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_input
		errors.destroy_error(err)
	}

	internal_prov := ai.ProvenanceTag{
		origin:     .user_input
		data_class: .internal
		source_id:  'u1'
		tenant_id:  't1'
	}
	secret_prov := ai.ProvenanceTag{
		origin:     .user_input
		data_class: .secret
		source_id:  'u1'
		tenant_id:  't1'
	}
	public_prov := ai.ProvenanceTag{
		origin:     .user_input
		data_class: .public_data
		source_id:  'u1'
		tenant_id:  't1'
	}

	// 1. local_only_strict blocks cheaper/faster remote targets
	d1 := router.route(internal_prov, 2048, RoutePolicy{
		privacy:               .local_only_strict
		max_data_class_remote: .public_data
		quality:               QualityFloor{ min_accuracy: 0.85 }
		goal:                  .min_cost
		max_latency_ms:        100.0
		max_energy_mj:         100.0
		max_cost_per_1k:       1.0
		offline_mode:          false
	})!
	assert d1.is_valid()
	assert d1.selected_target_id == 'local-npu'
	assert d1.rejected_for_privacy == 2

	// 2. on_prem_private blocks remote_public_cloud, picks on-prem-gpu
	d2 := router.route(internal_prov, 2048, RoutePolicy{
		privacy:               .on_prem_private
		max_data_class_remote: .confidential
		quality:               QualityFloor{ min_accuracy: 0.90 }
		goal:                  .min_cost
		max_latency_ms:        100.0
		max_energy_mj:         100.0
		max_cost_per_1k:       1.0
		offline_mode:          false
	})!
	assert d2.selected_target_id == 'on-prem-gpu'
	assert d2.rejected_for_privacy == 1

	// 3. secret data class blocks remote even under remote_allowed, and local-npu fails quality 0.95 -> quality_floor_unmet or privacy_denied
	if _ := router.route(secret_prov, 2048, RoutePolicy{
		privacy:               .remote_allowed
		max_data_class_remote: .internal
		quality:               QualityFloor{ min_accuracy: 0.90 }
		goal:                  .min_latency
		max_latency_ms:        100.0
		max_energy_mj:         100.0
		max_cost_per_1k:       1.0
		offline_mode:          false
	}) {
		assert false
	} else {
		assert errors.code_of(err) == err_quality_floor_unmet
		errors.destroy_error(err)
	}

	// 4. remote_allowed with public data optimizes latency -> cloud-gpu
	d4 := router.route(public_prov, 2048, RoutePolicy{
		privacy:               .remote_allowed
		max_data_class_remote: .internal
		quality:               QualityFloor{ min_accuracy: 0.85 }
		goal:                  .min_latency
		max_latency_ms:        100.0
		max_energy_mj:         100.0
		max_cost_per_1k:       1.0
		offline_mode:          false
	})!
	assert d4.selected_target_id == 'cloud-gpu'
	assert !d4.used_offline_fallback
}

fn test_offline_degraded_fallback_and_denial() ! {
	mut router := new_router(RouterConfig{ max_devices: 4 })!
	defer {
		router.destroy()
	}
	router.add_device(make_device('local-cpu', .local_cpu, 40.0, 25.0, 0.72, 0.0, 4096, true))!
	router.add_device(make_device('cloud-gpu', .remote_public_cloud, 5.0, 10.0, 0.99, 0.01, 65536, true))!

	prov := ai.ProvenanceTag{
		origin:     .user_input
		data_class: .internal
		source_id:  'u1'
		tenant_id:  't1'
	}

	// Offline without degraded opt-in -> err_quality_floor_unmet
	if _ := router.route(prov, 1024, RoutePolicy{
		privacy:               .remote_allowed
		max_data_class_remote: .internal
		quality:               QualityFloor{
			min_accuracy:                    0.85
			allow_degraded_offline_fallback: false
		}
		goal:                  .min_latency
		max_latency_ms:        100.0
		max_energy_mj:         100.0
		max_cost_per_1k:       1.0
		offline_mode:          true
	}) {
		assert false
	} else {
		assert errors.code_of(err) == err_quality_floor_unmet
		assert errors.category_of(err) == .unavailable
		errors.destroy_error(err)
	}

	// Offline WITH degraded opt-in -> selects local-cpu with used_offline_fallback = true
	d := router.route(prov, 1024, RoutePolicy{
		privacy:               .remote_allowed
		max_data_class_remote: .internal
		quality:               QualityFloor{
			min_accuracy:                    0.85
			allow_degraded_offline_fallback: true
			degraded_min_accuracy:           0.70
		}
		goal:                  .min_latency
		max_latency_ms:        100.0
		max_energy_mj:         100.0
		max_cost_per_1k:       1.0
		offline_mode:          true
	})!
	assert d.selected_target_id == 'local-cpu'
	assert d.used_offline_fallback
}
