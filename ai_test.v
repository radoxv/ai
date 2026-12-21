module ai

import base.context as bctx
import base.errors
import base.resources

fn test_boundary_predicates_and_version() {
	assert version == '0.3.1'
	assert !has_ambient_authority()
	assert !has_physical_actuation_authority()
	assert !is_drift_release_gate()
	assert !guarantees_cross_hardware_determinism()
}

fn test_safe_id_rejects_prompt_delimiters_but_keeps_uri_punctuation() {
	assert is_safe_id('https://[2001:db8::1]:8443/models/v1.0-alpha_beta')
	for invalid in ['<|assistant|>', '<s>', '<<SYS>>', '<start_of_turn>', 'a<b', 'a>b', 'a|b',
		'a b', 'a\nb', 'a\x7fb', 'aé', '']! {
		assert !is_safe_id(invalid)
	}
}

fn test_taint_lattice_exhaustive_monotonicity() {
	origins := [TrustOrigin.system_policy, .verified_manifest, .user_input, .retrieved_document,
		.tool_output, .model_output, .physical_sensor, .synthetic_simulation]
	defer {
		unsafe { origins.free() }
	}
	classes := [DataClass.public_data, .internal, .confidential, .restricted_pii, .secret]
	defer {
		unsafe { classes.free() }
	}
	for oa in origins {
		for ob in origins {
			for ca in classes {
				for cb in classes {
					a := ProvenanceTag{
						origin:     oa
						data_class: ca
						source_id:  'src-a'
						tenant_id:  'tenant-1'
					}
					b := ProvenanceTag{
						origin:     ob
						data_class: cb
						source_id:  'src-b'
						tenant_id:  'tenant-1'
					}
					c := combine_provenance(a, b) or {
						errors.destroy_error(err)
						assert false
						return
					}
					if is_untrusted(oa) || is_untrusted(ob) {
						assert is_untrusted(c.origin)
					} else {
						assert !is_untrusted(c.origin)
					}
					expected_rank := if data_class_rank(ca) >= data_class_rank(cb) {
						data_class_rank(ca)
					} else {
						data_class_rank(cb)
					}
					assert data_class_rank(c.data_class) == expected_rank
				}
			}
		}
	}
}

fn test_provenance_validation_and_cross_tenant() {
	bad := ProvenanceTag{}
	if _ := bad.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_input
		errors.destroy_error(err)
	}

	a := ProvenanceTag{
		origin:     .user_input
		data_class: .internal
		source_id:  's1'
		tenant_id:  'tenant-a'
	}
	b := ProvenanceTag{
		origin:     .retrieved_document
		data_class: .confidential
		source_id:  's2'
		tenant_id:  'tenant-b'
	}
	if _ := combine_provenance(a, b) {
		assert false
	} else {
		assert errors.code_of(err) == err_tenant_mismatch
		assert errors.category_of(err) == .conflict
		errors.destroy_error(err)
	}
}

fn test_untrusted_wrappers_and_idempotent_destroy() {
	trusted_tag := ProvenanceTag{
		origin:     .system_policy
		data_class: .internal
		source_id:  'policy'
		tenant_id:  't1'
	}
	if _ := new_owned_untrusted_text('hi', trusted_tag) {
		assert false
	} else {
		assert errors.code_of(err) == err_untrusted_origin
		errors.destroy_error(err)
	}

	untrusted_tag := ProvenanceTag{
		origin:     .model_output
		data_class: .restricted_pii
		source_id:  'llm'
		tenant_id:  't1'
	}
	mut ut := new_owned_untrusted_text('hello', untrusted_tag) or {
		errors.destroy_error(err)
		assert false
		return
	}
	ut.validate() or {
		errors.destroy_error(err)
		assert false
		return
	}
	ut.destroy()
	ut.destroy()

	raw := [u8(1), 2, 3]
	defer {
		unsafe { raw.free() }
	}
	mut ub := new_owned_untrusted_bytes(raw, untrusted_tag) or {
		errors.destroy_error(err)
		assert false
		return
	}
	ub.validate() or {
		errors.destroy_error(err)
		assert false
		return
	}
	assert ub.data.len == 3
	ub.destroy()
	ub.destroy()
}

fn test_format_sha256_prefixed_into_and_atomicity() {
	d := digest_str('abc')
	mut short_dst := [u8(0xaa), 0xbb, 0xcc]
	defer {
		unsafe { short_dst.free() }
	}
	if _ := format_sha256_prefixed_into(d, mut short_dst) {
		assert false
	} else {
		assert errors.code_of(err) == err_buffer_too_small
		errors.destroy_error(err)
	}
	assert short_dst[0] == 0xaa && short_dst[1] == 0xbb && short_dst[2] == 0xcc

	mut dst := []u8{len: 71, cap: 71}
	defer {
		unsafe { dst.free() }
	}
	n := format_sha256_prefixed_into(d, mut dst) or {
		errors.destroy_error(err)
		assert false
		return
	}
	assert n == 71
	got := dst[..n].bytestr()
	defer {
		unsafe { got.free() }
	}
	assert got == 'sha256:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad'
}

fn test_token_usage_checked_arithmetic_and_ctx() {
	u1 := new_token_usage(10, 5, 4, resources.measured_cost(100)) or {
		errors.destroy_error(err)
		assert false
		return
	}
	u2 := new_token_usage(max_u64 - 5, 1, 0, resources.measured_cost(50)) or {
		errors.destroy_error(err)
		assert false
		return
	}
	if _ := u1.checked_add(u2) {
		assert false
	} else {
		assert errors.code_of(err) == err_overflow
		errors.destroy_error(err)
	}

	mut root := bctx.background()
	defer {
		root.destroy()
	}
	mut cctx, mut cancel := bctx.with_cancel_bounded(mut root, 4, 4) or {
		errors.destroy_error(err)
		assert false
		return
	}
	defer {
		cancel.close()
		cctx.destroy()
	}
	check_ctx(&cctx, err_invalid_context, err_canceled, err_deadline_exceeded) or {
		errors.destroy_error(err)
		assert false
		return
	}
	cancel.cancel()
	if _ := check_ctx(&cctx, err_invalid_context, err_canceled, err_deadline_exceeded) {
		assert false
	} else {
		assert errors.code_of(err) == err_canceled
		assert errors.category_of(err) == .canceled
		errors.destroy_error(err)
	}
}
