module main

import ai
import ai.edge
import base.errors
import compute
import drift_v
import x.json2

fn make_edge_device(id string, kind edge.TargetKind, lat f64, eng f64, acc f64, cost f64, mem u64) edge.DeviceProfile {
	return edge.DeviceProfile{
		target_id:              id
		kind:                   kind
		descriptor:             compute.host_cpu_descriptor()
		measured_latency_ms:    lat
		measured_energy_mj:     eng
		measured_accuracy:      acc
		cost_per_1k_tokens:     cost
		available_memory_bytes: mem
		is_online:              true
		is_measured:            true
	}
}

fn run_ai_edge_case(mut ctx drift_v.DriftContext, case_id string) ! {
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
		'edge_zero_policy' {
			if _ := (edge.RoutePolicy{}).validate() {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'edge_privacy_before_cost' {
			mut router := edge.new_router(edge.RouterConfig{ max_devices: 4 })!
			defer {
				router.destroy()
			}
			router.add_device(make_edge_device('local-npu', .local_npu, 30.0, 20.0, 0.90,
				0.50, 4096))!
			router.add_device(make_edge_device('cloud-gpu', .remote_public_cloud, 5.0,
				10.0, 0.99, 0.01, 65536))!
			prov := ai.ProvenanceTag{
				origin:     .user_input
				data_class: .internal
				source_id:  'u1'
				tenant_id:  't1'
			}
			d := router.route(prov, 2048, edge.RoutePolicy{
				privacy:               .local_only_strict
				max_data_class_remote: .public_data
				quality:               edge.QualityFloor{ min_accuracy: 0.85 }
				goal:                  .min_cost
				max_latency_ms:        100.0
				max_energy_mj:         100.0
				max_cost_per_1k:       1.0
				offline_mode:          false
			})!
			text_out = d.selected_target_id.clone()
			int_out = i64(d.rejected_for_privacy)
		}
		'edge_data_class_blocks_remote' {
			mut router := edge.new_router(edge.RouterConfig{ max_devices: 4 })!
			defer {
				router.destroy()
			}
			router.add_device(make_edge_device('cloud-gpu', .remote_public_cloud, 5.0,
				10.0, 0.99, 0.01, 65536))!
			prov := ai.ProvenanceTag{
				origin:     .user_input
				data_class: .restricted_pii
				source_id:  'u1'
				tenant_id:  't1'
			}
			if _ := router.route(prov, 2048, edge.RoutePolicy{
				privacy:               .remote_allowed
				max_data_class_remote: .internal
				quality:               edge.QualityFloor{ min_accuracy: 0.85 }
				goal:                  .min_latency
				max_latency_ms:        100.0
				max_energy_mj:         100.0
				max_cost_per_1k:       1.0
				offline_mode:          false
			}) {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'edge_on_prem_private' {
			mut router := edge.new_router(edge.RouterConfig{ max_devices: 4 })!
			defer {
				router.destroy()
			}
			router.add_device(make_edge_device('on-prem-gpu', .remote_on_prem, 15.0,
				30.0, 0.94, 0.20, 16384))!
			router.add_device(make_edge_device('cloud-gpu', .remote_public_cloud, 5.0,
				10.0, 0.99, 0.01, 65536))!
			prov := ai.ProvenanceTag{
				origin:     .user_input
				data_class: .internal
				source_id:  'u1'
				tenant_id:  't1'
			}
			d := router.route(prov, 2048, edge.RoutePolicy{
				privacy:               .on_prem_private
				max_data_class_remote: .confidential
				quality:               edge.QualityFloor{ min_accuracy: 0.90 }
				goal:                  .min_cost
				max_latency_ms:        100.0
				max_energy_mj:         100.0
				max_cost_per_1k:       1.0
				offline_mode:          false
			})!
			text_out = d.selected_target_id.clone()
			int_out = i64(d.rejected_for_privacy)
		}
		'edge_offline_degraded_fallback' {
			mut router := edge.new_router(edge.RouterConfig{ max_devices: 4 })!
			defer {
				router.destroy()
			}
			router.add_device(make_edge_device('local-cpu', .local_cpu, 40.0, 25.0, 0.72,
				0.0, 4096))!
			router.add_device(make_edge_device('cloud-gpu', .remote_public_cloud, 5.0,
				10.0, 0.99, 0.01, 65536))!
			prov := ai.ProvenanceTag{
				origin:     .user_input
				data_class: .internal
				source_id:  'u1'
				tenant_id:  't1'
			}
			d := router.route(prov, 1024, edge.RoutePolicy{
				privacy:               .remote_allowed
				max_data_class_remote: .internal
				quality:               edge.QualityFloor{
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
			text_out = d.selected_target_id.clone()
			bool_out = d.used_offline_fallback
		}
		'edge_quality_floor_denied' {
			mut router := edge.new_router(edge.RouterConfig{ max_devices: 4 })!
			defer {
				router.destroy()
			}
			router.add_device(make_edge_device('local-cpu', .local_cpu, 40.0, 25.0, 0.72,
				0.0, 4096))!
			router.add_device(make_edge_device('cloud-gpu', .remote_public_cloud, 5.0,
				10.0, 0.99, 0.01, 65536))!
			prov := ai.ProvenanceTag{
				origin:     .user_input
				data_class: .internal
				source_id:  'u1'
				tenant_id:  't1'
			}
			if _ := router.route(prov, 1024, edge.RoutePolicy{
				privacy:               .remote_allowed
				max_data_class_remote: .internal
				quality:               edge.QualityFloor{
					min_accuracy:                    0.85
					allow_degraded_offline_fallback: false
				}
				goal:                  .min_latency
				max_latency_ms:        100.0
				max_energy_mj:         100.0
				max_cost_per_1k:       1.0
				offline_mode:          true
			}) {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'edge_remote_allowed_public' {
			mut router := edge.new_router(edge.RouterConfig{ max_devices: 4 })!
			defer {
				router.destroy()
			}
			router.add_device(make_edge_device('local-npu', .local_npu, 30.0, 20.0, 0.90,
				0.50, 4096))!
			router.add_device(make_edge_device('cloud-gpu', .remote_public_cloud, 5.0,
				10.0, 0.99, 0.01, 65536))!
			prov := ai.ProvenanceTag{
				origin:     .user_input
				data_class: .public_data
				source_id:  'u1'
				tenant_id:  't1'
			}
			d := router.route(prov, 2048, edge.RoutePolicy{
				privacy:               .remote_allowed
				max_data_class_remote: .internal
				quality:               edge.QualityFloor{ min_accuracy: 0.85 }
				goal:                  .min_latency
				max_latency_ms:        100.0
				max_energy_mj:         100.0
				max_cost_per_1k:       1.0
				offline_mode:          false
			})!
			text_out = d.selected_target_id.clone()
			bool_out = d.used_offline_fallback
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

fn test_ai_edge_contract() ! {
	cases := [
		'zero-policy-fails-closed',
		'strict-local-privacy-blocks-cheaper-remote-target',
		'sensitive-data-class-blocks-remote-even-when-remote-allowed',
		'on-prem-private-blocks-public-cloud-picks-on-prem',
		'offline-degraded-fallback-activates-when-explicitly-enabled',
		'offline-without-degraded-opt-in-fails-quality-floor',
		'remote-allowed-for-public-data-optimizes-latency',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'ai-edge'
		test:     'tools.drift.tests.ai_edge_drift_test#test_ai_edge_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_ai_edge_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
}
