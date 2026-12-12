module main

import ai
import base.errors
import base.resources
import drift_v
import x.json2

fn data_class_str(c ai.DataClass) string {
	return match c {
		.public_data { 'public_data' }
		.internal { 'internal' }
		.confidential { 'confidential' }
		.restricted_pii { 'restricted_pii' }
		.secret { 'secret' }
		else { 'unset' }
	}
}

fn run_ai_core_case(mut ctx drift_v.DriftContext, case_id string) ! {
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
		'ai_boundary_flags' {
			bool_out = ai.has_ambient_authority() || ai.has_physical_actuation_authority()
				|| ai.is_drift_release_gate() || ai.guarantees_cross_hardware_determinism()
			text_out = ai.version.clone()
		}
		'ai_unset_provenance' {
			p := ai.ProvenanceTag{}
			if _ := p.validate() {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'ai_combine_taint' {
			a := ai.ProvenanceTag{
				origin:     .system_policy
				data_class: .internal
				source_id:  'policy-1'
				tenant_id:  't1'
			}
			b := ai.ProvenanceTag{
				origin:     .retrieved_document
				data_class: .restricted_pii
				source_id:  'doc-9'
				tenant_id:  't1'
			}
			c := ai.combine_provenance(a, b)!
			bool_out = ai.is_untrusted(c.origin)
			status = data_class_str(c.data_class).clone()
		}
		'ai_combine_cross_tenant' {
			a := ai.ProvenanceTag{
				origin:     .user_input
				data_class: .internal
				source_id:  's1'
				tenant_id:  'tenant-a'
			}
			b := ai.ProvenanceTag{
				origin:     .tool_output
				data_class: .internal
				source_id:  's2'
				tenant_id:  'tenant-b'
			}
			if _ := ai.combine_provenance(a, b) {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'ai_untrusted_text_rejects_trusted' {
			p := ai.ProvenanceTag{
				origin:     .system_policy
				data_class: .internal
				source_id:  'sys'
				tenant_id:  't1'
			}
			if _ := ai.new_owned_untrusted_text('payload', p) {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'ai_format_digest_short_dst' {
			d := ai.digest_str('abc')
			mut dst := [u8(0x5a), 0x5b, 0x5c]
			defer {
				unsafe { dst.free() }
			}
			if _ := ai.format_sha256_prefixed_into(d, mut dst) {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			bool_out = dst[0] == 0x5a && dst[1] == 0x5b && dst[2] == 0x5c
		}
		'ai_token_usage_overflow' {
			u1 := ai.new_token_usage(10, 5, 0, resources.measured_cost(1))!
			u2 := ai.new_token_usage(max_u64 - 5, 1, 0, resources.measured_cost(1))!
			if _ := u1.checked_add(u2) {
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

fn test_ai_core_contract() ! {
	cases := [
		'boundary-flags-are-honest',
		'unset-provenance-fails-closed',
		'taint-lattice-untrusted-dominates-trusted',
		'cross-tenant-provenance-combine-rejected',
		'trusted-origin-rejected-for-untrusted-text',
		'sha256-prefix-format-rejects-short-buffer-atomically',
		'token-usage-checked-add-rejects-overflow',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'ai-core'
		test:     'tools.drift.tests.ai_core_drift_test#test_ai_core_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_ai_core_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
}
