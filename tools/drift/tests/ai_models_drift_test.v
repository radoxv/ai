module main

import ai
import ai.models
import base.errors
import codec.json
import drift_v
import tensor
import x.json2

fn make_bridge_manifest(payload []u8, quant ai.QuantizationKind, lic_class models.LicenseClass, commercial bool, tok_id string) models.Manifest {
	shp := tensor.shape_2d(1, 8) or { tensor.Shape{} }
	return models.Manifest{
		model_id:            'bridge-model-1'
		version:             '1.0.0'
		format_version:      1
		artifact_digest:     ai.digest_bytes(payload)
		artifact_size_bytes: u64(payload.len)
		tokenizer_id:        tok_id
		tokenizer_digest:    ai.digest_str(tok_id)
		quantization:        quant
		license:             models.ModelLicense{
			spdx_id:                'Apache-2.0'
			class:                  lic_class
			origin_url:             'https://example.org/model'
			commercial_allowed:     commercial
			redistribution_allowed: true
		}
		inputs:              [
			models.TensorSpec{
				name:         'input_ids'
				shape:        shp
				dtype:        .i32
				order:        .row_major
				quantization: quant
			},
		]
		outputs:             [
			models.TensorSpec{
				name:         'logits'
				shape:        shp
				dtype:        .f32
				order:        .row_major
				quantization: quant
			},
		]
		max_context_tokens:  2048
	}
}

fn make_bridge_policy(tok_id string) models.ModelPolicy {
	return models.ModelPolicy{
		allowed_licenses:      [.permissive_oss, .copyleft_oss]
		allowed_quantizations: [.fp16, .int8_symmetric]
		commercial_policy:     .require_commercial_allowed
		max_artifact_bytes:    1024 * 1024
		max_manifest_bytes:    64 * 1024
		expected_tokenizer_id: tok_id
	}
}

// An empty input selects the omitted allowlist. Each sub-run starts with a
// fresh registry so its length detects a partial admission on error.
fn observe_spdx_admission(id string, manifest models.Manifest, bytes []u8, policy models.ModelPolicy) !(int, int) {
	mut registry := models.new_registry(models.RegistryConfig{ max_models: 1 })!
	defer {
		registry.destroy()
	}
	ids := if id == '' { []string{} } else { [id] }
	defer {
		unsafe { (&array(&ids)).free() }
	}
	restricted := models.ModelPolicy{
		...policy
		allowed_spdx_ids: ids
	}
	if mut model := registry.admit(manifest, bytes, restricted) {
		model.destroy()
		return 0, registry.len()
	} else {
		code := errors.code_of(err)
		errors.destroy_error(err)
		return code, registry.len()
	}
}

fn run_ai_models_case(mut ctx drift_v.DriftContext, case_id string) ! {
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
	mut items_out := []json2.Any{}
	defer {
		unsafe { items_out.free() }
	}

	payload := [u8(1), 2, 3, 4]
	defer {
		unsafe { payload.free() }
	}
	pol := make_bridge_policy('tok-v1')
	defer {
		unsafe {
			pol.allowed_licenses.free()
			pol.allowed_quantizations.free()
		}
	}

	match op {
		'models_spdx_allowlist' {
			samples := ctx.when_any(case_id, 'samples')!.as_array()
			items_out = []json2.Any{cap: samples.len * 2}
			manifest := make_bridge_manifest(payload, .fp16, .permissive_oss, true, 'tok-v1')
			defer {
				unsafe {
					manifest.inputs.free()
					manifest.outputs.free()
				}
			}
			for sample in samples {
				code, len := observe_spdx_admission(sample.str(), manifest, payload, pol)!
				items_out << json2.Any(code)
				items_out << json2.Any(len)
			}
		}
		'models_spdx_charset' {
			samples := ctx.when_any(case_id, 'samples')!.as_array()
			items_out = []json2.Any{cap: samples.len}
			for sample in samples {
				license := models.ModelLicense{
					spdx_id:    sample.str()
					origin_url: 'https://example.org/model'
					class:      .permissive_oss
				}
				mut code := 0
				license.validate() or {
					code = errors.code_of(err)
					errors.destroy_error(err)
				}
				items_out << json2.Any(code)
			}
		}
		'models_zero_policy' {
			zp := models.ModelPolicy{}
			if _ := zp.validate() {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'models_admit_valid' {
			mut reg := models.new_registry(models.RegistryConfig{ max_models: 4 })!
			defer {
				reg.destroy()
			}
			m := make_bridge_manifest(payload, .fp16, .permissive_oss, true, 'tok-v1')
			defer {
				unsafe {
					m.inputs.free()
					m.outputs.free()
				}
			}
			mut r := reg.admit(m, payload, pol)!
			bool_out = r.is_valid() && reg.contains('bridge-model-1')
			r.destroy()
			int_out = i64(reg.len())
		}
		'models_digest_mismatch' {
			mut reg := models.new_registry(models.RegistryConfig{ max_models: 4 })!
			defer {
				reg.destroy()
			}
			m := make_bridge_manifest(payload, .fp16, .permissive_oss, true, 'tok-v1')
			defer {
				unsafe {
					m.inputs.free()
					m.outputs.free()
				}
			}
			bad_payload := [u8(1), 2, 3, 9]
			defer {
				unsafe { bad_payload.free() }
			}
			if _ := reg.admit(m, bad_payload, pol) {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			int_out = i64(reg.len())
		}
		'models_license_denied' {
			mut reg := models.new_registry(models.RegistryConfig{ max_models: 4 })!
			defer {
				reg.destroy()
			}
			m := make_bridge_manifest(payload, .fp16, .research_only, true, 'tok-v1')
			defer {
				unsafe {
					m.inputs.free()
					m.outputs.free()
				}
			}
			if _ := reg.admit(m, payload, pol) {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			int_out = i64(reg.len())
		}
		'models_quantization_denied' {
			m := make_bridge_manifest(payload, .fp64, .permissive_oss, true, 'tok-v1')
			defer {
				unsafe {
					m.inputs.free()
					m.outputs.free()
				}
			}
			if _ := models.verify_manifest(m, payload, pol) {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'models_tokenizer_mismatch' {
			m := make_bridge_manifest(payload, .fp16, .permissive_oss, true, 'wrong-tok')
			defer {
				unsafe {
					m.inputs.free()
					m.outputs.free()
				}
			}
			if _ := models.verify_manifest(m, payload, pol) {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'models_duplicate_id' {
			mut reg := models.new_registry(models.RegistryConfig{ max_models: 4 })!
			defer {
				reg.destroy()
			}
			m := make_bridge_manifest(payload, .fp16, .permissive_oss, true, 'tok-v1')
			defer {
				unsafe {
					m.inputs.free()
					m.outputs.free()
				}
			}
			mut r1 := reg.admit(m, payload, pol)!
			r1.destroy()
			if _ := reg.admit(m, payload, pol) {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			int_out = i64(reg.len())
		}
		'models_parse_oversized_json' {
			raw := '{"model_id":"m1","version":"1.0.0"}'.bytes()
			defer {
				unsafe { raw.free() }
			}
			limits := json.JsonLimits{
				max_bytes:        8
				max_depth:        8
				max_tokens:       64
				max_string_bytes: 64
				max_members:      16
			}
			if _ := models.parse_manifest_json(raw, limits) {
				ok = true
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
	if items_out.len > 0 {
		obs_map['items'] = json2.Any(items_out)
	}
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
		payload_json := json2.decode[json2.Any](obs)!
		ctx.record_observation_with_writes(case_id, payload_json, observed_writes)
	}
}

fn test_ai_models_contract() ! {
	cases := [
		'zero-policy-fails-closed',
		'valid-manifest-and-digest-admitted',
		'spdx-allowlist-is-optional-exact-and-atomic',
		'spdx-id-rejects-non-printable-ascii',
		'tampered-artifact-digest-rejected-atomically',
		'disallowed-license-rejected-atomically',
		'disallowed-quantization-rejected',
		'tokenizer-id-mismatch-rejected',
		'duplicate-model-id-rejected-atomically',
		'oversized-manifest-json-rejected',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'ai-models'
		test:     'tools.drift.tests.ai_models_drift_test#test_ai_models_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_ai_models_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
}
