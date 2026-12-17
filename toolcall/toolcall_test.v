module toolcall

import ai
import ai.guard
import base.clock
import base.context as bctx
import base.errors
import base.resources
import codec.json
import codec.schema
import observe
import security
import security.capabilities
import time

struct HandlerCounter {
mut:
	calls      int
	return_bad bool
	fail_call  bool
}

fn sample_tool_handler(self voidptr, mut ctx bctx.Context, args &json.JsonDocument, mut dst []u8) !int {
	_ = ctx
	_ = args
	mut hc := unsafe { &HandlerCounter(self) }
	hc.calls++
	if hc.fail_call {
		return error('handler failed intentionally')
	}
	payload := if hc.return_bad {
		'{"wrong":true}'
	} else {
		'{"sum":42}'
	}
	if dst.len < payload.len {
		return error('dst too small')
	}
	for i := 0; i < payload.len; i++ {
		dst[i] = payload[i]
	}
	return payload.len
}

fn make_args_schema() !schema.Schema {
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
	return schema.new_schema('add_args', schema.SchemaVersion{ major: 1, minor: 0 }, fields,
		schema.SchemaLimits{
			max_fields:     8
			max_name_bytes: 64
		})
}

fn make_shell_field_schema() !schema.Schema {
	fields := [
		schema.FieldSpec{
			id:          1
			name:        'shell_cmd'
			kind:        .string_t
			requirement: .required
			max_bytes:   256
		},
	]
	defer {
		unsafe { (&array(&fields)).free() }
	}
	return schema.new_schema('bad_shell_args', schema.SchemaVersion{ major: 1, minor: 0 }, fields,
		schema.SchemaLimits{
			max_fields:     8
			max_name_bytes: 64
		})
}

fn make_result_schema() !schema.Schema {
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
	return schema.new_schema('add_result', schema.SchemaVersion{ major: 1, minor: 0 }, fields,
		schema.SchemaLimits{
			max_fields:     8
			max_name_bytes: 64
		})
}

fn make_test_redactor() !observe.Redactor {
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

fn make_test_guard(mc clock.ManualClock, red_ref observe.RedactorRef) !guard.Guard {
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

fn default_json_limits() json.JsonLimits {
	return json.JsonLimits{
		max_bytes:        4096
		max_depth:        8
		max_tokens:       128
		max_string_bytes: 512
		max_members:      16
	}
}

fn test_zero_config_and_shell_forbidden() ! {
	assert !allows_raw_shell_strings()

	bad_cfg := ToolRegistryConfig{}
	if _ := new_registry(bad_cfg) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}

	mut reg := new_registry(ToolRegistryConfig{
		max_tools:   4
		json_limits: default_json_limits()
	})!
	defer {
		reg.destroy()
		reg.destroy()
	}
	assert reg.is_valid()

	mut args_s := make_args_schema()!
	defer {
		args_s.destroy()
	}
	mut res_s := make_result_schema()!
	defer {
		res_s.destroy()
	}
	mut hc := HandlerCounter{}

	shell_names := ['sh', 'BaSh', 'powershell', 'CMD.EXE', 'my_shell_exec_v1', 'system']
	defer {
		unsafe { (&array(&shell_names)).free() }
	}
	for sname in shell_names {
		if _ := reg.register(ToolSpec{
			name:             sname
			version:          '1.0.0'
			args_schema:      &args_s
			result_schema:    &res_s
			effect_kind:      .tool_invoke
			required_right:   capabilities.right_exec
			max_arg_bytes:    256
			max_result_bytes: 256
			handler:          sample_tool_handler
			self:             &hc
		}) {
			assert false
		} else {
			assert errors.code_of(err) == err_shell_forbidden
			assert errors.category_of(err) == .conflict
			errors.destroy_error(err)
		}
	}

	mut bad_field_s := make_shell_field_schema()!
	defer {
		bad_field_s.destroy()
	}
	if _ := reg.register(ToolSpec{
		name:             'safe_name'
		version:          '1.0.0'
		args_schema:      &bad_field_s
		result_schema:    &res_s
		effect_kind:      .tool_invoke
		required_right:   capabilities.right_exec
		max_arg_bytes:    256
		max_result_bytes: 256
		handler:          sample_tool_handler
		self:             &hc
	}) {
		assert false
	} else {
		assert errors.code_of(err) == err_shell_forbidden
		assert errors.category_of(err) == .conflict
		errors.destroy_error(err)
	}
	assert reg.len() == 0
}

fn test_register_call_schema_authority_and_receipt() ! {
	mut red := make_test_redactor()!
	defer {
		red.destroy()
	}
	red_ref := red.ref()!
	mut mc := clock.new_manual_clock(clock.from_v_time(time.unix(1700000000), .manual)!,
		100)!
	defer {
		mc.destroy()
	}
	clk_ref := observe.manual_clock_ref(mc)!

	mut g := make_test_guard(mc, red_ref)!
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

	mut reg := new_registry(ToolRegistryConfig{
		max_tools:   4
		json_limits: default_json_limits()
	})!
	defer {
		reg.destroy()
	}

	mut args_s := make_args_schema()!
	defer {
		args_s.destroy()
	}
	mut res_s := make_result_schema()!
	defer {
		res_s.destroy()
	}
	mut hc := HandlerCounter{}

	spec := ToolSpec{
		name:              'add_one'
		version:           '1.0.0'
		args_schema:       &args_s
		result_schema:     &res_s
		effect_kind:       .tool_invoke
		required_right:    capabilities.right_exec
		requires_approval: false
		max_arg_bytes:     256
		max_result_bytes:  256
		handler:           sample_tool_handler
		self:              &hc
	}
	reg.register(spec)!
	assert reg.len() == 1
	assert reg.contains('add_one')

	// Duplicate registration fails atomically.
	if _ := reg.register(spec) {
		assert false
	} else {
		assert errors.code_of(err) == err_duplicate_tool
		assert errors.category_of(err) == .conflict
		errors.destroy_error(err)
	}
	assert reg.len() == 1

	mut ctx := bctx.background()
	defer {
		ctx.destroy()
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

	// Invalid JSON args rejected BEFORE handler runs.
	bad_args := '{"y":1}'.bytes()
	defer {
		unsafe { bad_args.free() }
	}
	if _ := reg.call(mut ctx, ToolRequest{
		call_id:        'c-bad-args'
		tool_name:      'add_one'
		principal:      principal
		resource_scope: '/tools/add'
		destination:    'local-tool'
		raw_args:       bad_args
		provenance:     prov
		estimated_cost: 1
	}, mut g, mut cap_reg, cap_tok, none) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_args
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}
	assert hc.calls == 0

	// Missing capability blocks handler execution.
	good_args := '{"x":41}'.bytes()
	defer {
		unsafe { good_args.free() }
	}
	if _ := reg.call(mut ctx, ToolRequest{
		call_id:        'c-no-cap'
		tool_name:      'add_one'
		principal:      principal
		resource_scope: '/tools/add'
		destination:    'local-tool'
		raw_args:       good_args
		provenance:     prov
		estimated_cost: 1
	}, mut g, mut cap_reg, capabilities.CapabilityToken{}, none) {
		assert false
	} else {
		assert errors.code_of(err) == err_authorization_failed
		assert errors.category_of(err) == .conflict
		errors.destroy_error(err)
	}
	assert hc.calls == 0

	// Valid call returns untrusted .tool_output receipt.
	mut receipt := reg.call(mut ctx, ToolRequest{
		call_id:        'c-ok'
		tool_name:      'add_one'
		principal:      principal
		resource_scope: '/tools/add'
		destination:    'local-tool'
		raw_args:       good_args
		provenance:     prov
		estimated_cost: 1
	}, mut g, mut cap_reg, cap_tok, none)!
	defer {
		receipt.destroy()
		receipt.destroy()
	}
	assert receipt.is_valid()
	assert receipt.succeeded
	assert receipt.result_bytes.provenance.origin == .tool_output
	assert ai.is_untrusted(receipt.result_bytes.provenance.origin)
	assert receipt.result_view().len > 0
	assert hc.calls == 1

	// Schema-violating handler result rejected.
	hc.return_bad = true
	if _ := reg.call(mut ctx, ToolRequest{
		call_id:        'c-bad-res'
		tool_name:      'add_one'
		principal:      principal
		resource_scope: '/tools/add'
		destination:    'local-tool'
		raw_args:       good_args
		provenance:     prov
		estimated_cost: 1
	}, mut g, mut cap_reg, cap_tok, none) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_result
		assert errors.category_of(err) == .corrupt
		errors.destroy_error(err)
	}
}

fn test_receipt_capacity_exhaustion_fails_before_handler() ! {
	mut red := make_test_redactor()!
	defer {
		red.destroy()
	}
	red_ref := red.ref()!
	mut mc := clock.new_manual_clock(clock.from_v_time(time.unix(1700000000), .manual)!,
		100)!
	defer {
		mc.destroy()
	}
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
	mut g := guard.new_guard(guard.GuardConfig{
		tenant_id:       'tenant-1'
		max_permits:     16
		max_approvals:   16
		max_receipts:    1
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
	})!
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
	mut reg := new_registry(ToolRegistryConfig{
		max_tools:   4
		json_limits: default_json_limits()
	})!
	defer {
		reg.destroy()
	}
	mut args_s := make_args_schema()!
	defer {
		args_s.destroy()
	}
	mut res_s := make_result_schema()!
	defer {
		res_s.destroy()
	}
	mut hc := HandlerCounter{}
	reg.register(ToolSpec{
		name:              'add_one'
		version:           '1.0.0'
		args_schema:       &args_s
		result_schema:     &res_s
		effect_kind:       .tool_invoke
		required_right:    capabilities.right_exec
		requires_approval: false
		max_arg_bytes:     256
		max_result_bytes:  256
		handler:           sample_tool_handler
		self:              &hc
	})!
	mut ctx := bctx.background()
	defer {
		ctx.destroy()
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
	good_args := '{"x":41}'.bytes()
	defer {
		unsafe { good_args.free() }
	}
	mut r1 := reg.call(mut ctx, ToolRequest{
		call_id:        'c-1'
		tool_name:      'add_one'
		principal:      principal
		resource_scope: '/tools/add'
		destination:    'local-tool'
		raw_args:       good_args
		provenance:     prov
		estimated_cost: 1
	}, mut g, mut cap_reg, cap_tok, none)!
	r1.destroy()
	assert hc.calls == 1

	// 2nd call fails closed BEFORE invoking handler.
	if _ := reg.call(mut ctx, ToolRequest{
		call_id:        'c-2'
		tool_name:      'add_one'
		principal:      principal
		resource_scope: '/tools/add'
		destination:    'local-tool'
		raw_args:       good_args
		provenance:     prov
		estimated_cost: 1
	}, mut g, mut cap_reg, cap_tok, none) {
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		assert errors.category_of(err) == .limit_exceeded
		errors.destroy_error(err)
	}
	assert hc.calls == 1

	// Policy metadata accessors return declared values for registered tools and none for unknown/uninitialized.
	assert reg.effect_kind_of('add_one') or { guard.EffectKind.unset } == .tool_invoke
	assert reg.required_right_of('add_one') or { u32(0) } == capabilities.right_exec
	assert reg.effect_kind_of('missing_tool') == none
	assert reg.required_right_of('missing_tool') == none
	uninit_reg := ToolRegistry{}
	assert uninit_reg.effect_kind_of('add_one') == none
	assert uninit_reg.required_right_of('add_one') == none
}
