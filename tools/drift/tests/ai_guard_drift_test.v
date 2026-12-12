module main

import ai
import ai.guard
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

fn make_drift_redactor() !observe.Redactor {
	sens_keys := ['token', 'secret']
	sens_vals := ['token=', 'secret=']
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
			host_pattern:      'api.example.com'
			allowed_max_class: .internal
			tls_mode:          .required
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

fn run_ai_guard_case(mut ctx drift_v.DriftContext, case_id string) ! {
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
		'guard_zero_config' {
			cfg := guard.GuardConfig{}
			if _ := cfg.validate() {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'guard_boundary_flags' {
			bool_out = guard.is_drift_approval()
			bool_sec = guard.enforces_in_model_alignment()
		}
		'guard_missing_capability' {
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
			mut reg := capabilities.new_registry(capabilities.RegistryConfig{
				max_capabilities:     4
				max_delegation_depth: 1
				clock:                clk_ref
			})!
			defer {
				reg.destroy()
			}
			mut b := bctx.background()
			defer {
				b.destroy()
			}
			params := [u8(`{`), `}`]
			defer {
				unsafe { params.free() }
			}
			req := guard.EffectRequest{
				principal:                 security.Principal{
					subject:   'a1'
					issuer:    'idp'
					tenant_id: 'tenant-1'
				}
				action:                    'read_item'
				kind:                      .read_data
				resource_scope:            '/data'
				destination:               'local'
				params_canonical:          params
				input_provenance:          ai.ProvenanceTag{
					origin:     .user_input
					data_class: .internal
					source_id:  'u1'
					tenant_id:  'tenant-1'
				}
				estimated_cost:            1
				required_capability_right: capabilities.right_read
			}
			if _ := g.authorize(&b, req, mut reg, capabilities.CapabilityToken{}, none) {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'guard_approval_non_replay' {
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
			mut reg := capabilities.new_registry(capabilities.RegistryConfig{
				max_capabilities:     4
				max_delegation_depth: 1
				clock:                clk_ref
			})!
			defer {
				reg.destroy()
			}
			cap_tok := reg.issue_root(capabilities.CapabilitySpec{
				scope:           '/data'
				tenant_id:       'tenant-1'
				rights:          capabilities.right_write
				expires_at_unix: 1800000000
			})!
			mut b := bctx.background()
			defer {
				b.destroy()
			}
			params := [u8(`{`), `}`]
			defer {
				unsafe { params.free() }
			}
			principal := security.Principal{
				subject:   'a1'
				issuer:    'idp'
				tenant_id: 'tenant-1'
			}
			req := guard.EffectRequest{
				principal:                 principal
				action:                    'write_item'
				kind:                      .write_data
				resource_scope:            '/data'
				destination:               'local'
				params_canonical:          params
				input_provenance:          ai.ProvenanceTag{
					origin:     .user_input
					data_class: .internal
					source_id:  'u1'
					tenant_id:  'tenant-1'
				}
				estimated_cost:            1
				required_capability_right: capabilities.right_write
			}
			mut issuer := guard.new_approval_issuer(guard.ApprovalIssuerConfig{
				issuer_id:     'op'
				tenant_id:     'tenant-1'
				max_approvals: 4
				clock:         clk_ref
			}, g.guard_id())!
			app_tok := issuer.issue(guard.ApprovalRequest{
				principal:                 principal
				action:                    'write_item'
				kind:                      .write_data
				resource_scope:            '/data'
				destination:               'local'
				data_class:                .internal
				estimated_cost:            1
				required_capability_right: capabilities.right_write
				params_canonical:          params
				ttl_ns:                    500
			})!
			g.register_approval(app_tok)!
			p := g.authorize(&b, req, mut reg, cap_tok, app_tok)!
			bool_out = p.is_valid()
			if _ := g.authorize(&b, req, mut reg, cap_tok, app_tok) {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'guard_approval_expired' {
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
			mut reg := capabilities.new_registry(capabilities.RegistryConfig{
				max_capabilities:     4
				max_delegation_depth: 1
				clock:                clk_ref
			})!
			defer {
				reg.destroy()
			}
			cap_tok := reg.issue_root(capabilities.CapabilitySpec{
				scope:           '/data'
				tenant_id:       'tenant-1'
				rights:          capabilities.right_write
				expires_at_unix: 1800000000
			})!
			mut b := bctx.background()
			defer {
				b.destroy()
			}
			params := [u8(`{`), `}`]
			defer {
				unsafe { params.free() }
			}
			principal := security.Principal{
				subject:   'a1'
				issuer:    'idp'
				tenant_id: 'tenant-1'
			}
			req := guard.EffectRequest{
				principal:                 principal
				action:                    'write_item'
				kind:                      .write_data
				resource_scope:            '/data'
				destination:               'local'
				params_canonical:          params
				input_provenance:          ai.ProvenanceTag{
					origin:     .user_input
					data_class: .internal
					source_id:  'u1'
					tenant_id:  'tenant-1'
				}
				estimated_cost:            1
				required_capability_right: capabilities.right_write
			}
			mut issuer := guard.new_approval_issuer(guard.ApprovalIssuerConfig{
				issuer_id:     'op'
				tenant_id:     'tenant-1'
				max_approvals: 4
				clock:         clk_ref
			}, g.guard_id())!
			app_tok := issuer.issue(guard.ApprovalRequest{
				principal:                 principal
				action:                    'write_item'
				kind:                      .write_data
				resource_scope:            '/data'
				destination:               'local'
				data_class:                .internal
				estimated_cost:            1
				required_capability_right: capabilities.right_write
				params_canonical:          params
				ttl_ns:                    10
			})!
			g.register_approval(app_tok)!
			mc.advance(time.Duration(50))!
			if _ := g.authorize(&b, req, mut reg, cap_tok, app_tok) {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'guard_permit_param_mismatch' {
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
			mut reg := capabilities.new_registry(capabilities.RegistryConfig{
				max_capabilities:     4
				max_delegation_depth: 1
				clock:                clk_ref
			})!
			defer {
				reg.destroy()
			}
			cap_tok := reg.issue_root(capabilities.CapabilitySpec{
				scope:           '/data'
				tenant_id:       'tenant-1'
				rights:          capabilities.right_read
				expires_at_unix: 1800000000
			})!
			mut b := bctx.background()
			defer {
				b.destroy()
			}
			params1 := [u8(`{`), `}`]
			defer {
				unsafe { params1.free() }
			}
			params2 := [u8(`{`), `1`, `}`]
			defer {
				unsafe { params2.free() }
			}
			principal := security.Principal{
				subject:   'a1'
				issuer:    'idp'
				tenant_id: 'tenant-1'
			}
			req1 := guard.EffectRequest{
				principal:                 principal
				action:                    'read_item'
				kind:                      .read_data
				resource_scope:            '/data'
				destination:               'local'
				params_canonical:          params1
				input_provenance:          ai.ProvenanceTag{
					origin:     .user_input
					data_class: .internal
					source_id:  'u1'
					tenant_id:  'tenant-1'
				}
				estimated_cost:            1
				required_capability_right: capabilities.right_read
			}
			req2 := guard.EffectRequest{
				principal:                 principal
				action:                    'read_item'
				kind:                      .read_data
				resource_scope:            '/data'
				destination:               'local'
				params_canonical:          params2
				input_provenance:          req1.input_provenance
				estimated_cost:            1
				required_capability_right: capabilities.right_read
			}
			p := g.authorize(&b, req1, mut reg, cap_tok, none)!
			if _ := g.verify_and_consume_permit(p, req2) {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'guard_permit_revoked' {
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
			mut reg := capabilities.new_registry(capabilities.RegistryConfig{
				max_capabilities:     4
				max_delegation_depth: 1
				clock:                clk_ref
			})!
			defer {
				reg.destroy()
			}
			cap_tok := reg.issue_root(capabilities.CapabilitySpec{
				scope:           '/data'
				tenant_id:       'tenant-1'
				rights:          capabilities.right_read
				expires_at_unix: 1800000000
			})!
			mut b := bctx.background()
			defer {
				b.destroy()
			}
			params := [u8(`{`), `}`]
			defer {
				unsafe { params.free() }
			}
			req := guard.EffectRequest{
				principal:                 security.Principal{
					subject:   'a1'
					issuer:    'idp'
					tenant_id: 'tenant-1'
				}
				action:                    'read_item'
				kind:                      .read_data
				resource_scope:            '/data'
				destination:               'local'
				params_canonical:          params
				input_provenance:          ai.ProvenanceTag{
					origin:     .user_input
					data_class: .internal
					source_id:  'u1'
					tenant_id:  'tenant-1'
				}
				estimated_cost:            1
				required_capability_right: capabilities.right_read
			}
			p := g.authorize(&b, req, mut reg, cap_tok, none)!
			g.revoke_permit(p)!
			if _ := g.verify_and_consume_permit(p, req) {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'guard_egress_denied' {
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
			mut g := make_drift_guard(mc, red_ref)!
			defer {
				g.destroy()
			}
			if _ := g.check_destination('evil.example.com', .public_data, 16, true) {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'guard_budget_exceeded' {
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
			mut g := make_drift_guard(mc, red_ref)!
			defer {
				g.destroy()
			}
			if _ := g.reserve_tokens(101) {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'guard_tool_result_untrusted' {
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
			mut g := make_drift_guard(mc, red_ref)!
			defer {
				g.destroy()
			}
			fields := [
				schema.FieldSpec{
					id:          1
					name:        'ok'
					kind:        .bool_t
					requirement: .required
				},
			]
			defer {
				unsafe { (&array(&fields)).free() }
			}
			mut s := schema.new_schema('ToolOut', schema.SchemaVersion{ major: 1 }, fields,
				schema.SchemaLimits{
					max_fields:     8
					max_name_bytes: 32
				})!
			defer {
				s.destroy()
			}
			jlim := json.JsonLimits{
				max_bytes:        1024
				max_depth:        8
				max_members:      32
				max_string_bytes: 256
				max_tokens:       64
			}
			raw := '{"ok":true}'.bytes()
			defer {
				unsafe { raw.free() }
			}
			mut ub := g.validate_tool_result(raw, &s, jlim, 'tool-a', 'tenant-1', .internal)!
			defer {
				ub.destroy()
			}
			bool_out = ai.is_untrusted(ub.provenance.origin)
			bool_sec = ub.provenance.origin == .tool_output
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
		}
	}
	ctx.check_projection(case_id, obs)!
	if !ctx.in_mutation {
		payload := json2.decode[json2.Any](obs)!
		ctx.record_observation_with_writes(case_id, payload, observed_writes)
	}
}

fn test_ai_guard_contract() ! {
	cases := [
		'zero-config-and-non-default-deny-egress-rejected',
		'boundary-flags-distinct-from-drift',
		'missing-capability-fails-closed-even-with-data',
		'write-effect-requires-valid-approval-and-blocks-replay',
		'expired-approval-rejected',
		'mutated-params-or-foreign-guard-invalidate-permit',
		'revoked-permit-fails-immediately',
		'egress-default-deny-and-data-class-enforced',
		'budget-exceeded-fails-closed',
		'tool-result-remains-untrusted-after-schema-validation',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'ai-guard'
		test:     'tools.drift.tests.ai_guard_drift_test#test_ai_guard_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_ai_guard_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
}
