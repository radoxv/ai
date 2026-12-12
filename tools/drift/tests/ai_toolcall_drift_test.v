module main

import ai
import ai.guard
import ai.toolcall
import base.clock
import base.context as bctx
import base.errors
import base.resources
import codec.json
import codec.schema
import drift_v
import observe
import security
import security.capabilities
import time
import x.json2

struct DriftToolCounter {
mut:
	calls      int
	return_bad bool
}

fn drift_tool_handler(self voidptr, mut ctx bctx.Context, args &json.JsonDocument, mut dst []u8) !int {
	_ = ctx
	_ = args
	mut hc := unsafe { &DriftToolCounter(self) }
	hc.calls++
	payload := if hc.return_bad { '{"bad":1}' } else { '{"sum":42}' }
	for i := 0; i < payload.len; i++ {
		dst[i] = payload[i]
	}
	return payload.len
}

fn drift_json_limits() json.JsonLimits {
	return json.JsonLimits{
		max_bytes:        4096
		max_depth:        8
		max_tokens:       128
		max_string_bytes: 512
		max_members:      16
	}
}

fn make_drift_args_schema() !schema.Schema {
	fields := [
		schema.FieldSpec{
			id:          1
			name:        'x'
			kind:        .i64_t
			requirement: .required
		},
	]
	defer {
		unsafe { (&array(&fields)).free() }
	}
	return schema.new_schema('drift_args', schema.SchemaVersion{ major: 1, minor: 0 }, fields,
		schema.SchemaLimits{
			max_fields:     8
			max_name_bytes: 64
		})
}

fn make_drift_result_schema() !schema.Schema {
	fields := [
		schema.FieldSpec{
			id:          1
			name:        'sum'
			kind:        .i64_t
			requirement: .required
		},
	]
	defer {
		unsafe { (&array(&fields)).free() }
	}
	return schema.new_schema('drift_res', schema.SchemaVersion{ major: 1, minor: 0 }, fields,
		schema.SchemaLimits{
			max_fields:     8
			max_name_bytes: 64
		})
}

fn make_drift_redactor() !observe.Redactor {
	sens_keys := ['token']
	sens_vals := ['token=']
	defer {
		unsafe {
			(&array(&sens_keys)).free()
			(&array(&sens_vals)).free()
		}
	}
	return observe.new_redactor(observe.RedactionConfig{
		policy:                     errors.RedactionPolicy{
			sensitive_keys: sens_keys
			replacement:    '[REDACTED]'
		}
		sensitive_value_substrings: sens_vals
		max_key_bytes:              64
		max_value_bytes:            256
		max_input_bytes:            1024
		value_overflow:             .reject
	})
}

fn make_drift_guard(mc clock.ManualClock, red_ref observe.RedactorRef) !guard.Guard {
	clk_ref := observe.manual_clock_ref(mc)!
	rules := [
		guard.EgressRule{
			host_pattern:      'local-tool'
			allowed_max_class: .internal
			tls_mode:          .allow_plaintext_local
		},
	]
	defer {
		unsafe { (&array(&rules)).free() }
	}
	return guard.new_guard(guard.GuardConfig{
		tenant_id:       'tenant-1'
		max_permits:     16
		max_approvals:   16
		max_receipts:    16
		permit_ttl_ns:   1000
		write_approval:  .required
		egress_approval: .required
		egress_policy:   guard.EgressPolicy{
			default_deny:      true
			rules:             rules
			max_payload_bytes: 1024
		}
		audit_cfg:       security.AuditConfig{
			max_entries:          32
			max_identifier_bytes: 64
			max_detail_bytes:     256
			redactor:             red_ref
			clock:                clk_ref
		}
		token_budget:    resources.finite_limit(100)
		effect_budget:   resources.finite_limit(10)
		clock:           clk_ref
	})
}

fn run_ai_toolcall_case(mut ctx drift_v.DriftContext, case_id string) ! {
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
		'tool_zero_config' {
			cfg := toolcall.ToolRegistryConfig{}
			if _ := toolcall.new_registry(cfg) {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'tool_shell_forbidden' {
			bool_out = toolcall.allows_raw_shell_strings()
			mut reg := toolcall.new_registry(toolcall.ToolRegistryConfig{
				max_tools:   4
				json_limits: drift_json_limits()
			})!
			defer {
				reg.destroy()
			}
			mut args_s := make_drift_args_schema()!
			defer {
				args_s.destroy()
			}
			mut res_s := make_drift_result_schema()!
			defer {
				res_s.destroy()
			}
			mut hc := DriftToolCounter{}
			if _ := reg.register(toolcall.ToolSpec{
				name:             'bash'
				version:          '1.0.0'
				args_schema:      &args_s
				result_schema:    &res_s
				effect_kind:      .tool_invoke
				required_right:   capabilities.right_exec
				max_arg_bytes:    256
				max_result_bytes: 256
				handler:          drift_tool_handler
				self:             &hc
			}) {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'tool_duplicate_rejected' {
			mut reg := toolcall.new_registry(toolcall.ToolRegistryConfig{
				max_tools:   4
				json_limits: drift_json_limits()
			})!
			defer {
				reg.destroy()
			}
			mut args_s := make_drift_args_schema()!
			defer {
				args_s.destroy()
			}
			mut res_s := make_drift_result_schema()!
			defer {
				res_s.destroy()
			}
			mut hc := DriftToolCounter{}
			spec := toolcall.ToolSpec{
				name:             'add_one'
				version:          '1.0.0'
				args_schema:      &args_s
				result_schema:    &res_s
				effect_kind:      .tool_invoke
				required_right:   capabilities.right_exec
				max_arg_bytes:    256
				max_result_bytes: 256
				handler:          drift_tool_handler
				self:             &hc
			}
			reg.register(spec)!
			if _ := reg.register(spec) {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			int_out = i64(reg.len())
		}
		'tool_invalid_args_no_exec', 'tool_capability_denied_no_exec', 'tool_valid_call',
		'tool_invalid_result' {
			mut red := make_drift_redactor()!
			defer {
				red.destroy()
			}
			red_ref := red.ref()!
			mut mc := clock.new_manual_clock(clock.from_v_time(time.unix(1700000000),
				.manual)!, 100)!
			defer {
				mc.destroy()
			}
			clk_ref := observe.manual_clock_ref(mc)!
			mut g := make_drift_guard(mc, red_ref)!
			defer {
				g.destroy()
			}
			mut cap_reg := capabilities.new_registry(capabilities.RegistryConfig{
				max_capabilities:     8
				max_delegation_depth: 2
				clock:                clk_ref
			})!
			defer {
				cap_reg.destroy()
			}
			cap_tok := cap_reg.issue_root(capabilities.CapabilitySpec{
				scope:           '/tools'
				tenant_id:       'tenant-1'
				rights:          capabilities.right_exec
				expires_at_unix: 1800000000
			})!
			mut reg := toolcall.new_registry(toolcall.ToolRegistryConfig{
				max_tools:   4
				json_limits: drift_json_limits()
			})!
			defer {
				reg.destroy()
			}
			mut args_s := make_drift_args_schema()!
			defer {
				args_s.destroy()
			}
			mut res_s := make_drift_result_schema()!
			defer {
				res_s.destroy()
			}
			mut hc := DriftToolCounter{
				return_bad: op == 'tool_invalid_result'
			}
			reg.register(toolcall.ToolSpec{
				name:             'add_one'
				version:          '1.0.0'
				args_schema:      &args_s
				result_schema:    &res_s
				effect_kind:      .tool_invoke
				required_right:   capabilities.right_exec
				max_arg_bytes:    256
				max_result_bytes: 256
				handler:          drift_tool_handler
				self:             &hc
			})!
			mut b_ctx := bctx.background()
			defer {
				b_ctx.destroy()
			}
			principal := security.Principal{
				subject:   'agent-1'
				issuer:    'idp'
				tenant_id: 'tenant-1'
			}
			prov := ai.ProvenanceTag{
				origin:     .user_input
				data_class: .internal
				source_id:  'u1'
				tenant_id:  'tenant-1'
			}
			raw := if op == 'tool_invalid_args_no_exec' {
				'{"wrong":1}'.bytes()
			} else {
				'{"x":41}'.bytes()
			}
			defer {
				unsafe { raw.free() }
			}
			tok := if op == 'tool_capability_denied_no_exec' {
				capabilities.CapabilityToken{}
			} else {
				cap_tok
			}
			if mut rec := reg.call(mut b_ctx, toolcall.ToolRequest{
				call_id:        'c1'
				tool_name:      'add_one'
				principal:      principal
				resource_scope: '/tools/add'
				destination:    'local-tool'
				raw_args:       raw
				provenance:     prov
				estimated_cost: 1
			}, mut g, mut cap_reg, tok, none) {
				defer {
					rec.destroy()
				}
				ok = true
				int_out = i64(hc.calls)
				bool_out = rec.result_bytes.provenance.origin == .tool_output
				bool_sec = ai.is_untrusted(rec.result_bytes.provenance.origin)
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
				int_out = i64(hc.calls)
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

fn test_ai_toolcall_contract() ! {
	cases := [
		'zero-registry-config-fails-closed',
		'raw-shell-tool-registration-forbidden',
		'duplicate-tool-name-rejected-atomically',
		'invalid-json-args-rejected-before-handler-runs',
		'missing-capability-blocks-handler-execution',
		'authorized-typed-call-returns-untrusted-receipt',
		'schema-violating-handler-result-rejected',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'ai-toolcall'
		test:     'tools.drift.tests.ai_toolcall_drift_test#test_ai_toolcall_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_ai_toolcall_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
}
