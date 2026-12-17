module guard

import ai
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

fn make_test_guard(mc clock.ManualClock, red_ref observe.RedactorRef) !Guard {
	clk_ref := observe.manual_clock_ref(mc)!
	rules := [
		EgressRule{
			host_pattern:      'api.example.com'
			allowed_max_class: .internal
			tls_mode:          .required
		},
		EgressRule{
			host_pattern:      '*.trusted.local'
			allowed_max_class: .confidential
			tls_mode:          .allow_plaintext_local
		},
	]
	defer {
		unsafe { (&array(&rules)).free() }
	}
	return new_guard(GuardConfig{
		tenant_id:       'tenant-1'
		max_permits:     16
		max_approvals:   16
		max_receipts:    16
		permit_ttl_ns:   1000
		write_approval:  .required
		egress_approval: .required
		egress_policy:   EgressPolicy{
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

fn test_boundary_flags_and_zero_config() ! {
	assert !is_drift_approval()
	assert !enforces_in_model_alignment()

	bad_cfg := GuardConfig{}
	if _ := bad_cfg.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}

	bad_egress := EgressPolicy{
		default_deny:      false
		max_payload_bytes: 100
	}
	if _ := bad_egress.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}
}

fn test_capability_approval_permit_and_receipt_lifecycle() ! {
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
		g.destroy()
	}
	assert g.is_valid()
	assert g.guard_id() != 0

	mut reg := capabilities.new_registry(capabilities.RegistryConfig{
		max_capabilities:     8
		max_delegation_depth: 2
		clock:                clk_ref
	})!
	defer {
		reg.destroy()
	}

	cap_tok := reg.issue_root(capabilities.CapabilitySpec{
		scope:           '/data'
		tenant_id:       'tenant-1'
		rights:          capabilities.right_read | capabilities.right_write
		expires_at_unix: 1800000000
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
	params := [u8(`{`), `}`]
	defer {
		unsafe { params.free() }
	}

	req := EffectRequest{
		principal:                 principal
		action:                    'write_item'
		kind:                      .write_data
		resource_scope:            '/data/items'
		destination:               'local-store'
		params_canonical:          params
		input_provenance:          ai.ProvenanceTag{
			origin:     .user_input
			data_class: .internal
			source_id:  'u1'
			tenant_id:  'tenant-1'
		}
		estimated_cost:            2
		required_capability_right: capabilities.right_write
	}

	// Missing capability fails closed.
	if _ := g.authorize(&ctx, req, mut reg, capabilities.CapabilityToken{}, none) {
		assert false
	} else {
		assert errors.code_of(err) == err_capability_denied
		assert errors.category_of(err) == .conflict
		errors.destroy_error(err)
	}

	// Write effect without approval fails closed.
	if _ := g.authorize(&ctx, req, mut reg, cap_tok, none) {
		assert false
	} else {
		assert errors.code_of(err) == err_approval_required
		assert errors.category_of(err) == .conflict
		errors.destroy_error(err)
	}

	// Issue approval bound to exact effect digest.
	mut issuer := new_approval_issuer(ApprovalIssuerConfig{
		issuer_id:     'human-op-1'
		tenant_id:     'tenant-1'
		max_approvals: 8
		clock:         clk_ref
	}, g.guard_id())!

	app_tok := issuer.issue(ApprovalRequest{
		principal:                 principal
		action:                    'write_item'
		kind:                      .write_data
		resource_scope:            '/data/items'
		destination:               'local-store'
		data_class:                .internal
		estimated_cost:            2
		required_capability_right: capabilities.right_write
		params_canonical:          params
		ttl_ns:                    500
	})!
	assert app_tok.is_valid()
	g.register_approval(app_tok)!

	permit := g.authorize(&ctx, req, mut reg, cap_tok, app_tok)!
	assert permit.is_valid()
	assert permit.permit_id() > 0

	// Replay of approval token fails closed.
	if _ := g.authorize(&ctx, req, mut reg, cap_tok, app_tok) {
		assert false
	} else {
		assert errors.code_of(err) == err_approval_replayed
		assert errors.category_of(err) == .conflict
		errors.destroy_error(err)
	}

	// Mutated params fail permit verification.
	bad_params := [u8(`{`), `1`, `}`]
	defer {
		unsafe { bad_params.free() }
	}
	mutated_req := EffectRequest{
		principal:                 principal
		action:                    'write_item'
		kind:                      .write_data
		resource_scope:            '/data/items'
		destination:               'local-store'
		params_canonical:          bad_params
		input_provenance:          req.input_provenance
		estimated_cost:            2
		required_capability_right: capabilities.right_write
	}
	if _ := g.verify_and_consume_permit(permit, mutated_req) {
		assert false
	} else {
		assert errors.code_of(err) == err_permit_mismatch
		assert errors.category_of(err) == .conflict
		errors.destroy_error(err)
	}

	// Valid verify & consume succeeds once.
	g.verify_and_consume_permit(permit, req)!

	// Receipt recorded once + audit log verified.
	rec := g.record_receipt(permit, true, 0, 2)!
	assert rec.is_valid()
	if _ := g.record_receipt(permit, true, 0, 2) {
		assert false
	} else {
		assert errors.code_of(err) == err_permit_mismatch
		errors.destroy_error(err)
	}
	g.verify_audit_log()!
}

fn test_approval_expiry_and_permit_revocation() ! {
	mut red := make_test_redactor()!
	defer {
		red.destroy()
	}
	red_ref := red.ref()!
	mut mc := clock.new_manual_clock(clock.from_v_time(time.unix(1700000000), .manual)!,
		1000)!
	defer {
		mc.destroy()
	}
	clk_ref := observe.manual_clock_ref(mc)!
	mut g := make_test_guard(mc, red_ref)!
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
		rights:          capabilities.right_read | capabilities.right_write
		expires_at_unix: 1800000000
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
	params := [u8(`{`), `}`]
	defer {
		unsafe { params.free() }
	}
	req := EffectRequest{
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
	mut issuer := new_approval_issuer(ApprovalIssuerConfig{
		issuer_id:     'op'
		tenant_id:     'tenant-1'
		max_approvals: 4
		clock:         clk_ref
	}, g.guard_id())!
	app_tok := issuer.issue(ApprovalRequest{
		principal:                 principal
		action:                    'write_item'
		kind:                      .write_data
		resource_scope:            '/data'
		destination:               'local'
		data_class:                .internal
		estimated_cost:            1
		required_capability_right: capabilities.right_write
		params_canonical:          params
		ttl_ns:                    50
	})!
	g.register_approval(app_tok)!
	mc.advance(time.Duration(100))!
	if _ := g.authorize(&ctx, req, mut reg, cap_tok, app_tok) {
		assert false
	} else {
		assert errors.code_of(err) == err_approval_expired
		assert errors.category_of(err) == .timeout
		errors.destroy_error(err)
	}

	// Read request (no approval needed) -> issue permit -> revoke -> verify fails closed.
	read_req := EffectRequest{
		principal:                 principal
		action:                    'read_item'
		kind:                      .read_data
		resource_scope:            '/data'
		destination:               'local'
		params_canonical:          params
		input_provenance:          req.input_provenance
		estimated_cost:            1
		required_capability_right: capabilities.right_read
	}
	permit := g.authorize(&ctx, read_req, mut reg, cap_tok, none)!
	g.revoke_permit(permit)!
	if _ := g.verify_and_consume_permit(permit, read_req) {
		assert false
	} else {
		assert errors.code_of(err) == err_permit_revoked
		assert errors.category_of(err) == .closed
		errors.destroy_error(err)
	}
}

fn test_egress_budgets_and_tool_result_validation() ! {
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
	mut g := make_test_guard(mc, red_ref)!
	defer {
		g.destroy()
	}

	// Egress allowlist & data class & TLS checks.
	g.check_destination('api.example.com', .internal, 128, true)!
	g.check_destination('sub.trusted.local', .confidential, 128, false)!

	if _ := g.check_destination('evil.example.com', .public_data, 10, true) {
		assert false
	} else {
		assert errors.code_of(err) == err_egress_denied
		assert errors.category_of(err) == .conflict
		errors.destroy_error(err)
	}
	if _ := g.check_destination('api.example.com', .secret, 10, true) {
		assert false
	} else {
		assert errors.code_of(err) == err_egress_denied
		errors.destroy_error(err)
	}
	if _ := g.check_destination('api.example.com', .public_data, 10, false) {
		assert false
	} else {
		assert errors.code_of(err) == err_egress_denied
		errors.destroy_error(err)
	}

	// Budgets fail closed when exceeded.
	g.reserve_tokens(60)!
	if _ := g.reserve_tokens(41) {
		assert false
	} else {
		assert errors.code_of(err) == err_budget_exceeded
		assert errors.category_of(err) == .limit_exceeded
		errors.destroy_error(err)
	}
	g.reserve_effects(10)!
	if _ := g.reserve_effects(1) {
		assert false
	} else {
		assert errors.code_of(err) == err_budget_exceeded
		errors.destroy_error(err)
	}

	// Tool result schema validation preserves untrusted .tool_output provenance.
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
	mut s := schema.new_schema('ToolOut', schema.SchemaVersion{ major: 1 }, fields, schema.SchemaLimits{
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
	raw_ok := '{"ok":true}'.bytes()
	defer {
		unsafe { raw_ok.free() }
	}
	mut ub := g.validate_tool_result(raw_ok, &s, jlim, 'tool-a', 'tenant-1', .internal)!
	defer {
		ub.destroy()
	}
	assert ub.provenance.origin == .tool_output
	assert ai.is_untrusted(ub.provenance.origin)

	raw_bad := '{"ok":"nope"}'.bytes()
	defer {
		unsafe { raw_bad.free() }
	}
	if _ := g.validate_tool_result(raw_bad, &s, jlim, 'tool-a', 'tenant-1', .internal) {
		assert false
	} else {
		assert errors.code_of(err) == err_result_invalid
		assert errors.category_of(err) == .corrupt
		errors.destroy_error(err)
	}
}

fn test_approval_not_burned_when_permit_table_full() ! {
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
		EgressRule{
			host_pattern:      'api.example.com'
			allowed_max_class: .internal
			tls_mode:          .required
		},
	]
	defer {
		unsafe { (&array(&rules)).free() }
	}
	mut g := new_guard(GuardConfig{
		tenant_id:       'tenant-1'
		max_permits:     1
		max_approvals:   8
		max_receipts:    8
		permit_ttl_ns:   1000
		write_approval:  .required
		egress_approval: .required
		egress_policy:   EgressPolicy{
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
		rights:          capabilities.right_read | capabilities.right_write
		expires_at_unix: 1800000000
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
	params := [u8(`{`), `}`]
	defer {
		unsafe { params.free() }
	}
	// Fill the 1-slot permit table with a read permit.
	read_req := EffectRequest{
		principal:                 principal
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
	_ = g.authorize(&ctx, read_req, mut reg, cap_tok, none)!

	// Issue and register a valid write approval.
	mut issuer := new_approval_issuer(ApprovalIssuerConfig{
		issuer_id:     'op'
		tenant_id:     'tenant-1'
		max_approvals: 4
		clock:         clk_ref
	}, g.guard_id())!
	write_req := EffectRequest{
		principal:                 principal
		action:                    'write_item'
		kind:                      .write_data
		resource_scope:            '/data'
		destination:               'local'
		params_canonical:          params
		input_provenance:          read_req.input_provenance
		estimated_cost:            1
		required_capability_right: capabilities.right_write
	}
	app_tok := issuer.issue(ApprovalRequest{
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

	// Permit table full -> err_limit_exceeded, and calling again still returns err_limit_exceeded (NOT err_approval_replayed).
	for _ in 0 .. 2 {
		if _ := g.authorize(&ctx, write_req, mut reg, cap_tok, app_tok) {
			assert false
		} else {
			assert errors.code_of(err) == err_limit_exceeded
			assert errors.category_of(err) == .limit_exceeded
			errors.destroy_error(err)
		}
	}
}

fn test_wildcard_bypass_and_http_tls_rejection() ! {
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

	// Wildcard bypass attempts must all fail closed.
	bypasses := [
		'evil.com/x.trusted.local',
		'a@evil.com#.trusted.local',
		'badtrusted.local',
		'trusted.local',
		'sub..trusted.local',
		'sub.trusted.local?q=1',
	]
	defer {
		unsafe { (&array(&bypasses)).free() }
	}
	for dest in bypasses {
		if _ := g.check_destination(dest, .internal, 64, true) {
			assert false
		} else {
			assert errors.code_of(err) == err_egress_denied
			errors.destroy_error(err)
		}
	}

	// Plaintext http:// rejected on authorize() when rule has tls_mode: .required.
	mut reg := capabilities.new_registry(capabilities.RegistryConfig{
		max_capabilities:     4
		max_delegation_depth: 1
		clock:                clk_ref
	})!
	defer {
		reg.destroy()
	}
	cap_tok := reg.issue_root(capabilities.CapabilitySpec{
		scope:           '/net'
		tenant_id:       'tenant-1'
		rights:          capabilities.right_network_egress
		expires_at_unix: 1800000000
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
	params := [u8(`{`), `}`]
	defer {
		unsafe { params.free() }
	}
	http_req := EffectRequest{
		principal:                 principal
		action:                    'fetch'
		kind:                      .network_egress
		resource_scope:            '/net/out'
		destination:               'http://api.example.com'
		params_canonical:          params
		input_provenance:          ai.ProvenanceTag{
			origin:     .user_input
			data_class: .internal
			source_id:  'u1'
			tenant_id:  'tenant-1'
		}
		estimated_cost:            1
		required_capability_right: capabilities.right_network_egress
	}
	if _ := g.authorize(&ctx, http_req, mut reg, cap_tok, none) {
		assert false
	} else {
		assert errors.code_of(err) == err_egress_denied
		errors.destroy_error(err)
	}
}

fn test_approval_issuer_enforces_max_approvals() ! {
	mut mc := clock.new_manual_clock(clock.from_v_time(time.unix(1700000000), .manual)!,
		100)!
	defer {
		mc.destroy()
	}
	clk_ref := observe.manual_clock_ref(mc)!

	mut issuer := new_approval_issuer(ApprovalIssuerConfig{
		issuer_id:     'ops-cap'
		tenant_id:     'tenant-1'
		max_approvals: 2
		clock:         clk_ref
	}, 42)!

	principal := security.Principal{
		subject:   'agent-1'
		issuer:    'idp'
		tenant_id: 'tenant-1'
	}
	params := [u8(`{`), `}`]
	defer {
		unsafe { params.free() }
	}
	areq := ApprovalRequest{
		principal:                 principal
		action:                    'write_item'
		kind:                      .write_data
		resource_scope:            '/data/item'
		destination:               'api.example.com'
		data_class:                .internal
		estimated_cost:            1
		required_capability_right: capabilities.right_write
		params_canonical:          params
		ttl_ns:                    500
	}

	t1 := issuer.issue(areq)!
	t2 := issuer.issue(areq)!
	assert t1.is_valid()
	assert t2.is_valid()
	assert t1.approval_id == 1
	assert t2.approval_id == 2

	if _ := issuer.issue(areq) {
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		assert errors.category_of(err) == .limit_exceeded
		errors.destroy_error(err)
	}
}

fn test_matches_effect_is_approval_eligible_and_tampered_digest_rejected() ! {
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
		max_capabilities:     4
		max_delegation_depth: 1
		clock:                clk_ref
	})!
	defer {
		cap_reg.destroy()
	}
	cap_tok := cap_reg.issue_root(capabilities.CapabilitySpec{
		scope:           '/data'
		tenant_id:       'tenant-1'
		rights:          capabilities.right_read | capabilities.right_write
		expires_at_unix: 1800000000
	})!

	mut issuer := new_approval_issuer(ApprovalIssuerConfig{
		issuer_id:     'ops-match'
		tenant_id:     'tenant-1'
		max_approvals: 4
		clock:         clk_ref
	}, g.guard_id())!

	principal := security.Principal{
		subject:   'agent-1'
		issuer:    'idp'
		tenant_id: 'tenant-1'
	}
	params := [u8(`{`), `"`, `a`, `"`, `:`, `1`, `}`]
	params_mut := [u8(`{`), `"`, `a`, `"`, `:`, `2`, `}`]
	defer {
		unsafe {
			params.free()
			params_mut.free()
		}
	}
	prov := ai.ProvenanceTag{
		origin:     .user_input
		data_class: .internal
		source_id:  'u1'
		tenant_id:  'tenant-1'
	}
	eff := EffectRequest{
		principal:                 principal
		action:                    'write_item'
		kind:                      .write_data
		resource_scope:            '/data/item'
		destination:               'api.example.com'
		params_canonical:          params
		input_provenance:          prov
		estimated_cost:            1
		required_capability_right: capabilities.right_write
	}
	areq := ApprovalRequest{
		principal:                 principal
		action:                    'write_item'
		kind:                      .write_data
		resource_scope:            '/data/item'
		destination:               'api.example.com'
		data_class:                .internal
		estimated_cost:            1
		required_capability_right: capabilities.right_write
		params_canonical:          params
		ttl_ns:                    500
	}
	tok := issuer.issue(areq)!

	// Direct matches_effect checks (positive + negative mutations).
	assert tok.matches_effect(eff)
	assert !(ApprovalToken{}).matches_effect(eff)
	assert !tok.matches_effect(EffectRequest{})
	assert !tok.matches_effect(EffectRequest{
		...eff
		params_canonical: params_mut
	})
	assert !tok.matches_effect(EffectRequest{
		...eff
		kind: .tool_invoke
	})
	assert !tok.matches_effect(EffectRequest{
		...eff
		required_capability_right: capabilities.right_read
	})

	// Unregistered token is NOT eligible in g.
	assert !g.is_approval_eligible(tok, eff)
	g.register_approval(tok)!
	assert g.is_approval_eligible(tok, eff)

	// Tampered caller-side digest on a registered approval_id MUST fail closed in authorize.
	mut ctx := bctx.background()
	defer {
		ctx.destroy()
	}
	tampered := ApprovalToken{
		...tok
		effect_digest: ai.digest_str('forged-digest')
	}
	assert !g.is_approval_eligible(tampered, eff)
	if _ := g.authorize(&ctx, eff, mut cap_reg, cap_tok, tampered) {
		assert false
	} else {
		assert errors.code_of(err) == err_approval_invalid
		errors.destroy_error(err)
	}

	// Genuine token authorizes and becomes ineligible once consumed.
	_ = g.authorize(&ctx, eff, mut cap_reg, cap_tok, tok)!
	assert !g.is_approval_eligible(tok, eff)

	// Expired token is ineligible.
	tok2 := issuer.issue(areq)!
	g.register_approval(tok2)!
	assert g.is_approval_eligible(tok2, eff)
	mc.advance(time.Duration(600))!
	assert !g.is_approval_eligible(tok2, eff)
}
