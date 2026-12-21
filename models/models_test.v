module models

import ai
import base.errors
import codec.json
import tensor

fn make_test_manifest(artifact_bytes []u8, quant ai.QuantizationKind, lic_class LicenseClass, commercial bool, tok_id string) Manifest {
	art_dig := ai.digest_bytes(artifact_bytes)
	tok_dig := ai.digest_str(tok_id)
	shp := tensor.shape_2d(1, 16) or { tensor.Shape{} }
	return Manifest{
		model_id:            'local-llm-v1'
		version:             '1.0.0'
		format_version:      1
		artifact_digest:     art_dig
		artifact_size_bytes: u64(artifact_bytes.len)
		tokenizer_id:        tok_id
		tokenizer_digest:    tok_dig
		quantization:        quant
		license:             ModelLicense{
			spdx_id:                'Apache-2.0'
			class:                  lic_class
			origin_url:             'https://example.org/models/local-llm'
			commercial_allowed:     commercial
			redistribution_allowed: true
		}
		inputs:              [
			TensorSpec{
				name:         'input_ids'
				shape:        shp
				dtype:        .i32
				order:        .row_major
				quantization: quant
			},
		]
		outputs:             [
			TensorSpec{
				name:         'logits'
				shape:        shp
				dtype:        .f32
				order:        .row_major
				quantization: quant
			},
		]
		max_context_tokens:  2048
		owned:               true
	}
}

fn make_test_policy(tok_id string) ModelPolicy {
	return ModelPolicy{
		allowed_licenses:      [.permissive_oss, .copyleft_oss]
		allowed_quantizations: [.fp16, .int8_symmetric, .int4_block]
		commercial_policy:     .require_commercial_allowed
		max_artifact_bytes:    1024 * 1024
		max_manifest_bytes:    64 * 1024
		expected_tokenizer_id: tok_id
	}
}

fn test_zero_policy_and_manifest_validation_fail_closed() {
	zero_pol := ModelPolicy{}
	if _ := zero_pol.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}

	zero_lic := ModelLicense{}
	if _ := zero_lic.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_manifest
		errors.destroy_error(err)
	}

	zero_spec := TensorSpec{}
	if _ := zero_spec.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_manifest
		errors.destroy_error(err)
	}

	zero_prov := ProviderDescriptor{}
	if _ := zero_prov.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_manifest
		errors.destroy_error(err)
	}

	good_prov := ProviderDescriptor{
		id:           'cpu-ref'
		version:      '0.1.0'
		backend_name: 'cpu'
		capabilities: ProviderCapability{
			supports_tensor_inference:  true
			supports_token_generation:  true
			deterministic_same_hw_only: true
		}
	}
	good_prov.validate() or {
		errors.destroy_error(err)
		assert false
	}
}

fn test_spdx_admission_is_optional_and_matches_exactly() ! {
	payload := [u8(1), 2]
	defer {
		unsafe { payload.free() }
	}
	mut manifest := make_test_manifest(payload, .fp16, .permissive_oss, true, 'bpe-v1')
	defer {
		manifest.destroy()
	}
	policy := make_test_policy('bpe-v1')
	defer {
		unsafe {
			policy.allowed_licenses.free()
			policy.allowed_quantizations.free()
		}
	}
	mut unrestricted := verify_manifest(manifest, payload, policy)!
	unrestricted.destroy()
	for id in ['Apache-2.0', 'MIT', 'apache-2.0', 'MIT\n']! {
		ids := [id]
		defer {
			unsafe { (&array(&ids)).free() }
		}
		restricted := ModelPolicy{
			...policy
			allowed_spdx_ids: ids
		}
		if mut model := verify_manifest(manifest, payload, restricted) {
			model.destroy()
			assert id == 'Apache-2.0'
		} else {
			assert id != 'Apache-2.0'
			assert errors.code_of(err) == (if id == 'MIT\n' {
				err_invalid_config
			} else {
				err_license_denied
			})
			errors.destroy_error(err)
		}
	}
}

fn test_model_license_requires_printable_ascii_spdx_id() ! {
	license := ModelLicense{
		spdx_id:    '(MIT OR Apache-2.0)'
		origin_url: 'https://example.org/model'
		class:      .permissive_oss
	}
	license.validate()!
	for id in ['', 'MIT\n', 'MIT\x00', 'MIT\x7f', 'MÍT']! {
		invalid := ModelLicense{
			...license
			spdx_id: id
		}
		if _ := invalid.validate() {
			assert false
		} else {
			assert errors.code_of(err) == err_invalid_manifest
			errors.destroy_error(err)
		}
	}
}

fn test_verify_manifest_policy_and_digest_enforcement() {
	payload := [u8(0x10), 0x20, 0x30, 0x40, 0x50]
	defer {
		unsafe { payload.free() }
	}
	mut m := make_test_manifest(payload, .int8_symmetric, .permissive_oss, true, 'bpe-v1')
	defer {
		m.destroy()
	}
	m.validate() or {
		errors.destroy_error(err)
		assert false
		return
	}

	pol := make_test_policy('bpe-v1')
	defer {
		unsafe {
			pol.allowed_licenses.free()
			pol.allowed_quantizations.free()
		}
	}

	mut ref_ok := verify_manifest(m, payload, pol) or {
		errors.destroy_error(err)
		assert false
		return
	}
	assert ref_ok.is_valid()
	mut ref_clone := ref_ok.clone()
	assert ref_clone.is_valid()
	assert ref_clone.model_id == 'local-llm-v1'
	ref_clone.destroy()
	ref_clone.destroy()
	ref_ok.destroy()
	ref_ok.destroy()

	// Tampered artifact fails with err_digest_mismatch (.corrupt).
	bad_payload := [u8(0x10), 0x20, 0x30, 0x40, 0x99]
	defer {
		unsafe { bad_payload.free() }
	}
	if _ := verify_manifest(m, bad_payload, pol) {
		assert false
	} else {
		assert errors.code_of(err) == err_digest_mismatch
		assert errors.category_of(err) == .corrupt
		errors.destroy_error(err)
	}

	// Disallowed license class.
	mut m_res := make_test_manifest(payload, .int8_symmetric, .research_only, true, 'bpe-v1')
	defer {
		m_res.destroy()
	}
	if _ := verify_manifest(m_res, payload, pol) {
		assert false
	} else {
		assert errors.code_of(err) == err_license_denied
		assert errors.category_of(err) == .conflict
		errors.destroy_error(err)
	}

	// Commercial not allowed when policy requires commercial_allowed.
	mut m_noncomm := make_test_manifest(payload, .int8_symmetric, .permissive_oss, false,
		'bpe-v1')
	defer {
		m_noncomm.destroy()
	}
	if _ := verify_manifest(m_noncomm, payload, pol) {
		assert false
	} else {
		assert errors.code_of(err) == err_license_denied
		assert errors.category_of(err) == .conflict
		errors.destroy_error(err)
	}

	// Disallowed quantization.
	mut m_fp64 := make_test_manifest(payload, .fp64, .permissive_oss, true, 'bpe-v1')
	defer {
		m_fp64.destroy()
	}
	if _ := verify_manifest(m_fp64, payload, pol) {
		assert false
	} else {
		assert errors.code_of(err) == err_quantization_denied
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}

	// Tokenizer mismatch.
	mut m_tok := make_test_manifest(payload, .int8_symmetric, .permissive_oss, true, 'other-tok')
	defer {
		m_tok.destroy()
	}
	if _ := verify_manifest(m_tok, payload, pol) {
		assert false
	} else {
		assert errors.code_of(err) == err_tokenizer_mismatch
		assert errors.category_of(err) == .conflict
		errors.destroy_error(err)
	}
}

fn test_registry_atomicity_duplicate_limit_and_remove() {
	payload := [u8(1), 2, 3, 4]
	defer {
		unsafe { payload.free() }
	}
	pol := make_test_policy('tok-1')
	defer {
		unsafe {
			pol.allowed_licenses.free()
			pol.allowed_quantizations.free()
		}
	}

	mut reg := new_registry(RegistryConfig{ max_models: 1 }) or {
		errors.destroy_error(err)
		assert false
		return
	}
	defer {
		reg.destroy()
	}
	assert reg.is_valid()
	assert reg.len() == 0

	// Failed admission must not mutate registry.
	mut m_bad := make_test_manifest(payload, .fp64, .permissive_oss, true, 'tok-1')
	defer {
		m_bad.destroy()
	}
	if _ := reg.admit(m_bad, payload, pol) {
		assert false
	} else {
		assert errors.code_of(err) == err_quantization_denied
		errors.destroy_error(err)
	}
	assert reg.len() == 0

	mut m1 := make_test_manifest(payload, .fp16, .permissive_oss, true, 'tok-1')
	defer {
		m1.destroy()
	}
	mut ref1 := reg.admit(m1, payload, pol) or {
		errors.destroy_error(err)
		assert false
		return
	}
	ref1.destroy()
	assert reg.len() == 1
	assert reg.contains('local-llm-v1')

	// Duplicate model_id rejected atomically.
	if _ := reg.admit(m1, payload, pol) {
		assert false
	} else {
		assert errors.code_of(err) == err_duplicate_model
		assert errors.category_of(err) == .conflict
		errors.destroy_error(err)
	}
	assert reg.len() == 1

	mut found := reg.find('local-llm-v1') or {
		assert false
		return
	}
	assert found.is_valid()
	found.destroy()

	mut cloned_m := reg.manifest_of('local-llm-v1') or {
		errors.destroy_error(err)
		assert false
		return
	}
	assert cloned_m.model_id == 'local-llm-v1'
	assert cloned_m.inputs.len == 1
	cloned_m.destroy()

	reg.remove('local-llm-v1') or {
		errors.destroy_error(err)
		assert false
	}
	assert reg.len() == 0
	assert !reg.contains('local-llm-v1')
}

fn test_parse_manifest_json_valid_and_oversized() {
	payload := [u8(0x61), 0x62, 0x63]
	defer {
		unsafe { payload.free() }
	}
	art_hex := ai.digest_bytes(payload).hex() or {
		errors.destroy_error(err)
		assert false
		return
	}
	defer {
		unsafe { art_hex.free() }
	}
	tok_hex := ai.digest_str('tok-json').hex() or {
		errors.destroy_error(err)
		assert false
		return
	}
	defer {
		unsafe { tok_hex.free() }
	}
	json_str := '{"model_id":"m-json","version":"1.2.0","format_version":1,"artifact_digest":"sha256:${art_hex}","artifact_size_bytes":3,"tokenizer_id":"tok-json","tokenizer_digest":"${tok_hex}","quantization":"int4_block","license":{"spdx_id":"MIT","class":"permissive_oss","origin_url":"https://example.org/m","commercial_allowed":true,"redistribution_allowed":true},"max_context_tokens":4096}'
	defer {
		unsafe { json_str.free() }
	}
	raw := json_str.bytes()
	defer {
		unsafe { raw.free() }
	}
	limits := json.JsonLimits{
		max_bytes:        8192
		max_depth:        8
		max_tokens:       256
		max_string_bytes: 512
		max_members:      64
	}
	mut m := parse_manifest_json(raw, limits) or {
		errors.destroy_error(err)
		assert false
		return
	}
	assert m.model_id == 'm-json'
	assert m.quantization == .int4_block
	assert m.license.class == .permissive_oss
	m.destroy()
	m.destroy()

	// Oversized JSON rejected with err_parse_failed (.limit_exceeded).
	small_limits := json.JsonLimits{
		max_bytes:        16
		max_depth:        8
		max_tokens:       256
		max_string_bytes: 512
		max_members:      64
	}
	if _ := parse_manifest_json(raw, small_limits) {
		assert false
	} else {
		assert errors.code_of(err) == err_parse_failed
		assert errors.category_of(err) == .limit_exceeded
		errors.destroy_error(err)
	}
}

fn test_parse_manifest_json_error_path_zero_leak() {
	limits := json.JsonLimits{
		max_bytes:        8192
		max_depth:        8
		max_tokens:       256
		max_string_bytes: 512
		max_members:      64
	}
	// Valid model_id followed by missing version -> must free model_id with 0 leaked bytes.
	raw_missing := '{"model_id":"m-leak-check"}'.bytes()
	defer {
		unsafe { raw_missing.free() }
	}
	if _ := parse_manifest_json(raw_missing, limits) {
		assert false
	} else {
		assert errors.code_of(err) == err_parse_failed
		errors.destroy_error(err)
	}

	// Valid model_id followed by wrong-type version -> must free model_id with 0 leaked bytes.
	raw_bad_type := '{"model_id":"m-leak-check","version":123}'.bytes()
	defer {
		unsafe { raw_bad_type.free() }
	}
	if _ := parse_manifest_json(raw_bad_type, limits) {
		assert false
	} else {
		assert errors.code_of(err) == err_parse_failed
		errors.destroy_error(err)
	}
}
