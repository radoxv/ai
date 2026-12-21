module main

import ai
import base.errors
import base.resources
import drift_v
import os
import x.json2

fn is_vmod_ws(b u8) bool {
	return b == ` ` || b == `\t` || b == `\r` || b == `\n`
}

fn is_vmod_ident_char(b u8) bool {
	return (b >= `a` && b <= `z`) || (b >= `A` && b <= `Z`) || (b >= `0` && b <= `9`) || b == `_`
		|| b == `.`
}

// vmod_version_matches_text parses the top-level `Module { ... }` `version` field
// (matching native vmod identifier tokenization with dots, ignoring comments and nested
// `{ ... }` blocks such as `catalog: { ... }`, and failing closed on duplicate `version` fields)
// supporting both single- and double-quoted values and flexible whitespace around `:`.
fn vmod_version_matches_text(raw string, expected string) bool {
	if expected == '' {
		return false
	}
	mut depth := 0
	mut bracket_depth := 0
	mut i := 0
	mut version_count := 0
	mut version_matched := false
	n := raw.len
	for i < n {
		b := raw[i]
		// Line comment
		if b == `/` && i + 1 < n && raw[i + 1] == `/` {
			i += 2
			for i < n && raw[i] != `\n` {
				i++
			}
			continue
		}
		// Block comment
		if b == `/` && i + 1 < n && raw[i + 1] == `*` {
			i += 2
			for i + 1 < n && !(raw[i] == `*` && raw[i + 1] == `/`) {
				i++
			}
			i = if i + 1 < n { i + 2 } else { n }
			continue
		}
		// Quoted string outside key matching
		if b == `'` || b == `"` {
			quote := b
			i++
			for i < n && raw[i] != quote {
				if raw[i] == `\\` && i + 1 < n {
					i += 2
					continue
				}
				i++
			}
			if i < n {
				i++
			}
			continue
		}
		if b == `{` {
			depth++
			i++
			continue
		}
		if b == `}` {
			if depth > 0 {
				depth--
			}
			i++
			continue
		}
		if b == `[` {
			bracket_depth++
			i++
			continue
		}
		if b == `]` {
			if bracket_depth > 0 {
				bracket_depth--
			}
			i++
			continue
		}
		if depth == 1 && bracket_depth == 0 && is_vmod_ident_char(b) {
			key_start := i
			for i < n && is_vmod_ident_char(raw[i]) {
				i++
			}
			key_len := i - key_start
			mut j := i
			for j < n && is_vmod_ws(raw[j]) {
				j++
			}
			if j < n && raw[j] == `:` {
				key_name := 'version'
				mut is_ver := key_len == key_name.len
				if is_ver {
					for k := 0; k < key_name.len; k++ {
						if raw[key_start + k] != key_name[k] {
							is_ver = false
							break
						}
					}
				}
				if is_ver {
					version_count++
					j++
					for j < n && is_vmod_ws(raw[j]) {
						j++
					}
					if j < n && (raw[j] == `'` || raw[j] == `"`) {
						quote := raw[j]
						v_start := j + 1
						mut v_end := v_start
						for v_end < n && raw[v_end] != quote {
							if raw[v_end] == `\\` && v_end + 1 < n {
								v_end += 2
								continue
							}
							v_end++
						}
						mut eq := v_end < n && v_end - v_start == expected.len
						if eq {
							for k := 0; k < expected.len; k++ {
								if raw[v_start + k] != expected[k] {
									eq = false
									break
								}
							}
						}
						version_matched = eq
						i = if v_end < n { v_end + 1 } else { n }
						continue
					}
					version_matched = false
				}
			}
			continue
		}
		i++
	}
	return version_count == 1 && version_matched
}

fn vmod_version_matches(mut ctx drift_v.DriftContext, expected string) !bool {
	vmod_path := os.join_path(@VMODROOT, 'v.mod')
	defer {
		unsafe { vmod_path.free() }
	}
	raw := os.read_file(vmod_path)!
	defer {
		unsafe { raw.free() }
	}
	if !ctx.in_mutation {
		mut lf_buf := []u8{cap: raw.len}
		defer {
			unsafe {
				if lf_buf.cap > 0 {
					lf_buf.free()
				}
			}
		}
		for idx := 0; idx < raw.len; idx++ {
			if raw[idx] == `\r` && idx + 1 < raw.len && raw[idx + 1] == `\n` {
				continue
			}
			lf_buf << raw[idx]
		}
		d := ai.digest_bytes(lf_buf)
		mut dig_buf := []u8{len: 71, cap: 71}
		defer {
			unsafe { dig_buf.free() }
		}
		_ = ai.format_sha256_prefixed_into(d, mut dig_buf)!
		ctx.record_input('v.mod', dig_buf.bytestr())
	}
	return vmod_version_matches_text(raw, expected)
}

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
	mut items_out := []json2.Any{}
	defer {
		unsafe { items_out.free() }
	}

	match op {
		'ai_safe_id' {
			samples := ctx.when_any(case_id, 'samples')!.as_array()
			items_out = []json2.Any{cap: samples.len}
			for sample in samples {
				items_out << json2.Any(ai.is_safe_id(sample.str()))
			}
		}
		'ai_boundary_flags' {
			bool_out = ai.has_ambient_authority() || ai.has_physical_actuation_authority()
				|| ai.is_drift_release_gate() || ai.guarantees_cross_hardware_determinism()
			parity_ok := vmod_version_matches(mut ctx, ai.version)!
			text_out = if parity_ok {
				'version_parity_ok'.clone()
			} else {
				'version_parity_mismatch'.clone()
			}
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
	if items_out.len > 0 {
		obs_map['items'] = json2.Any(items_out)
	}
	obs := json2.Any(obs_map).json_str()
	defer {
		unsafe {
			obs.free()
			obs_map.free()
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

fn test_vmod_version_parser_semantics() {
	assert vmod_version_matches_text("Module {\n\tname: 'ai'\n\tversion: '0.1.1'\n}\n", '0.1.1')
	assert vmod_version_matches_text('Module {\n\tname: "ai"\n\tversion: "0.1.1"\n}\n', '0.1.1')
	assert vmod_version_matches_text("Module {\n\tname: 'ai'\n\tversion:'0.1.1'\n}\n", '0.1.1')
	// Nested block version must not shadow top-level module version.
	nested := "Module {\n\tname: 'ai'\n\tcatalog: {\n\t\tversion: '0.1.1'\n\t}\n\tversion: '0.2.0'\n}\n"
	assert !vmod_version_matches_text(nested, '0.1.1')
	assert vmod_version_matches_text(nested, '0.2.0')
	// Dotted identifier must not split into a fake `version` key.
	dotted := "Module {\n\tname: 'ai'\n\tother.version: '0.1.1'\n\tversion: '0.2.0'\n}\n"
	assert !vmod_version_matches_text(dotted, '0.1.1')
	assert vmod_version_matches_text(dotted, '0.2.0')
	// Duplicate top-level version fields fail closed.
	dup := "Module {\n\tname: 'ai'\n\tversion: '0.1.1'\n\tversion: '0.2.0'\n}\n"
	assert !vmod_version_matches_text(dup, '0.1.1')
	assert !vmod_version_matches_text(dup, '0.2.0')
	// Legacy array dependency entries inside [...] must not be mistaken for top-level version.
	arr_dep := "Module {\n\tname: 'ai'\n\tdependencies: [version: '1.2.3']\n\tversion: '0.1.1'\n}\n"
	assert vmod_version_matches_text(arr_dep, '0.1.1')
	arr_only := "Module {\n\tname: 'ai'\n\tdependencies: [version: '0.1.1']\n}\n"
	assert !vmod_version_matches_text(arr_only, '0.1.1')
}

fn test_ai_core_contract() ! {
	cases := [
		'boundary-flags-are-honest',
		'safe-id-rejects-prompt-delimiters-keeps-uri-punctuation',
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
