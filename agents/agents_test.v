module agents

import ai
import ai.guard
import ai.runs
import ai.toolcall
import base.context as bctx
import base.errors
import base.resources
import codec
import codec.json
import codec.schema
import inspect
import observe
import os
import security
import security.capabilities
import security.sandbox
import state
import storage.journal
import storage.pages

struct TestPlanner {
mut:
	mode  string
	calls int
}

fn sample_planner_fn(self voidptr, ctx &bctx.Context, step int, prompt ai.UntrustedText, last_tool_result ai.UntrustedBytes) !ModelProposal {
	_ = ctx
	_ = prompt
	mut pl := unsafe { &TestPlanner(self) }
	pl.calls++
	prov := ai.ProvenanceTag{
		origin:     .model_output
		data_class: .internal
		source_id:  'planner-1'
		tenant_id:  'tenant-1'
	}
	usage := ai.new_token_usage(10, 5, 0, resources.unavailable_cost())!
	match pl.mode {
		'tool_then_answer' {
			if step == 0 {
				raw := '{"x":2}'.bytes()
				defer {
					unsafe { raw.free() }
				}
				return new_model_proposal(ModelProposal{
					kind:            .request_tool
					idempotency_key: 'step-0-add'
					tool_name:       'add_one'
					resource_scope:  '/tools/add_one'
					destination:     'local'
					raw_args:        raw
					usage:           usage
					provenance:      prov
				})
			}
			assert last_tool_result.data.len > 0
			return new_model_proposal(ModelProposal{
				kind:            .final_answer
				idempotency_key: 'step-1-answer'
				answer_text:     'done:42'
				usage:           usage
				provenance:      prov
			})
		}
		'sandbox_exec' {
			art := [u8(1), 2, 3, 4]
			inp := [u8(9)]
			defer {
				unsafe {
					art.free()
					inp.free()
				}
			}
			if step == 0 {
				return new_model_proposal(ModelProposal{
					kind:             .request_sandbox_exec
					idempotency_key:  'step-0-sb'
					usage:            usage
					provenance:       prov
					sandbox_manifest: sandbox.PluginManifest{
						name:             'plugin-a'
						abi_version:      1
						artifact_digest:  inspect.sha256_bytes(art)
						required_backend: .os_process_cgroups
					}
					sandbox_artifact: art
					sandbox_input:    inp
				})
			}
			return new_model_proposal(ModelProposal{
				kind:            .final_answer
				idempotency_key: 'step-1-sb-ans'
				answer_text:     'sandbox-ok'
				usage:           usage
				provenance:      prov
			})
		}
		'loop_tools' {
			raw := '{"x":1}'.bytes()
			defer {
				unsafe { raw.free() }
			}
			k := 'loop-${step}'
			defer {
				unsafe { k.free() }
			}
			return new_model_proposal(ModelProposal{
				kind:            .request_tool
				idempotency_key: k
				tool_name:       'add_one'
				resource_scope:  '/tools/add_one'
				destination:     'local'
				raw_args:        raw
				usage:           usage
				provenance:      prov
			})
		}
		else {
			return error('unsupported planner mode')
		}
	}
}

struct ToolCounter {
mut:
	calls int
}

fn add_tool_handler(self voidptr, mut ctx bctx.Context, args &json.JsonDocument, mut dst []u8) !int {
	_ = ctx
	_ = args
	mut tc := unsafe { &ToolCounter(self) }
	tc.calls++
	payload := '{"sum":42}'
	for i := 0; i < payload.len; i++ {
		dst[i] = payload[i]
	}
	return payload.len
}

fn mock_supports_policy(self voidptr, policy sandbox.EffectiveSandboxPolicy) bool {
	_ = self
	_ = policy
	return true
}

fn mock_sb_run(self voidptr, mut ctx bctx.Context, manifest sandbox.PluginManifest, artifact_bytes []u8, policy sandbox.EffectiveSandboxPolicy, input []u8, mut dst []u8) !sandbox.ProviderRunResult {
	_ = self
	_ = ctx
	_ = manifest
	_ = artifact_bytes
	_ = policy
	_ = input
	out := 'sb-out'
	for i := 0; i < out.len; i++ {
		dst[i] = out[i]
	}
	return sandbox.ProviderRunResult{
		outcome:         .exited_ok
		exit_code:       0
		output_len:      out.len
		wall_elapsed_ms: 1
	}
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

fn make_res_schema() !schema.Schema {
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
	return schema.new_schema('add_res', schema.SchemaVersion{ major: 1, minor: 0 }, fields,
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

fn make_sandbox_cfg(mode sandbox.EnforcementMode) sandbox.SandboxConfig {
	return sandbox.SandboxConfig{
		backend:          .os_process_cgroups
		limits:           sandbox.SandboxLimits{
			memory_bytes:     resources.finite_limit(1024 * 1024)
			cpu_ms:           resources.finite_limit(1000)
			fuel:             resources.finite_limit(10000)
			wall_timeout_ms:  1000
			max_output_bytes: 1024
			max_open_fds:     8
		}
		egress:           sandbox.EgressPolicy{
			mode: .deny_all
		}
		tcb_boundary:     'linux-cgroups-v2'
		enforcement_mode: mode
	}
}

fn test_boundary_flags_and_zero_config() {
	assert !allows_direct_model_tool_execution()
	assert !has_ambient_authority()

	if _ := (AgentConfig{}).validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}

	// Proposal rejects trusted origin
	if _ := (ModelProposal{
		kind:            .final_answer
		idempotency_key: 'k1'
		answer_text:     'hi'
		usage:           ai.TokenUsage{ cost: resources.unavailable_cost() }
		provenance:      ai.ProvenanceTag{
			origin:     .system_policy
			data_class: .internal
			source_id:  'sys'
			tenant_id:  't1'
		}
	}).validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_proposal
		errors.destroy_error(err)
	}
}

fn test_enforced_sandbox_rejects_mock() ! {
	mock_prov := sandbox.IsolationProviderRef{
		self:                  unsafe { nil }
		name:                  'mock'
		backend:               .os_process_cgroups
		enforces_os_isolation: false
		supports_policy_fn:    mock_supports_policy
		run_fn:                mock_sb_run
	}
	if _ := new_enforced_sandbox_runner(make_sandbox_cfg(.test_mock_only), mock_prov) {
		assert false
	} else {
		assert errors.code_of(err) == err_sandbox_required
		assert errors.category_of(err) == .conflict
		errors.destroy_error(err)
	}
	if _ := new_enforced_sandbox_runner(make_sandbox_cfg(.os_enforced_required), mock_prov) {
		assert false
	} else {
		assert errors.code_of(err) == err_sandbox_required
		errors.destroy_error(err)
	}

	os_prov := sandbox.IsolationProviderRef{
		self:                  unsafe { nil }
		name:                  'cgroups'
		backend:               .os_process_cgroups
		enforces_os_isolation: true
		supports_policy_fn:    mock_supports_policy
		run_fn:                mock_sb_run
	}
	mut sb := new_enforced_sandbox_runner(make_sandbox_cfg(.os_enforced_required), os_prov)!
	defer {
		sb.destroy()
	}
	assert sb.is_valid()
}

fn test_agent_tool_run_replay_approval_and_sandbox() ! {
	clk := observe.system_clock_ref(.system_utc)!
	mut red := make_test_redactor()!
	defer {
		red.destroy()
	}
	red_ref := red.ref()!

	mut g := guard.new_guard(guard.GuardConfig{
		tenant_id:       'tenant-1'
		max_permits:     16
		max_approvals:   16
		max_receipts:    16
		permit_ttl_ns:   60_000_000_000
		write_approval:  .required
		egress_approval: .required
		egress_policy:   guard.EgressPolicy{
			default_deny:      true
			max_payload_bytes: 4096
		}
		audit_cfg:       security.AuditConfig{
			max_entries:          32
			max_identifier_bytes: 64
			max_detail_bytes:     256
			redactor:             red_ref
			clock:                clk
		}
		token_budget:    resources.finite_limit(1000)
		effect_budget:   resources.finite_limit(16)
		clock:           clk
	})!
	defer {
		g.destroy()
	}

	mut cap_reg := capabilities.new_registry(capabilities.RegistryConfig{
		max_capabilities:     8
		max_delegation_depth: 2
		clock:                clk
	})!
	defer {
		cap_reg.destroy()
	}
	cap_tok := cap_reg.issue_root(capabilities.CapabilitySpec{
		scope:           '/tools'
		tenant_id:       'tenant-1'
		rights:          capabilities.right_read | capabilities.right_write
		expires_at_unix: 2_000_000_000
	})!

	mut a_sc := make_args_schema()!
	defer {
		a_sc.destroy()
	}
	mut r_sc := make_res_schema()!
	defer {
		r_sc.destroy()
	}
	mut tc := ToolCounter{}
	mut reg := toolcall.new_registry(toolcall.ToolRegistryConfig{
		max_tools:   4
		json_limits: json.JsonLimits{
			max_bytes:        4096
			max_depth:        8
			max_tokens:       128
			max_string_bytes: 512
			max_members:      16
		}
	})!
	defer {
		reg.destroy()
	}
	reg.register(toolcall.ToolSpec{
		name:              'add_one'
		version:           '1.0.0'
		args_schema:       &a_sc
		result_schema:     &r_sc
		effect_kind:       .tool_invoke
		required_right:    capabilities.right_read
		requires_approval: true
		max_arg_bytes:     512
		max_result_bytes:  512
		handler:           add_tool_handler
		self:              &tc
	})!

	td := os.temp_dir()
	defer {
		unsafe { td.free() }
	}
	jpath := if td.ends_with('/') {
		'${td}ai_agents_test_${os.getpid()}.jrnl'
	} else {
		'${td}/ai_agents_test_${os.getpid()}.jrnl'
	}
	defer {
		os.rm(jpath) or {
			msg := err.msg()
			unsafe {
				err.free()
				msg.free()
			}
		}
		unsafe { jpath.free() }
	}
	if os.exists(jpath) {
		os.rm(jpath) or {
			msg := err.msg()
			unsafe {
				err.free()
				msg.free()
			}
		}
	}

	run_cfg := runs.RunStoreConfig{
		journal_path:         jpath
		journal_cfg:          journal.JournalConfig{
			durability:       pages.DurabilityMode.buffered_write
			checksum:         codec.ChecksumPolicy.crc32c
			recovery:         journal.RecoveryMode.strict_fail
			max_record_bytes: 4096
			max_total_bytes:  65536
		}
		receipt_cfg:          state.ReceiptLedgerConfig{
			max_entries:       32
			max_id_bytes:      128
			max_payload_bytes: 4096
			capacity_policy:   state.CapacityPolicy.reject_when_full
		}
		max_steps:            32
		max_payload_bytes:    4096
		global_token_budget:  resources.finite_limit(1000)
		global_effect_budget: resources.finite_limit(16)
		clock:                clk
	}

	mut ctx := bctx.background()
	rid := runs.RunId{
		tenant_id: 'tenant-1'
		id:        'run-1'
	}
	mut session := runs.open_run(&ctx, rid, run_cfg)!

	mut pl := TestPlanner{
		mode: 'tool_then_answer'
	}
	mut ag := new_agent(AgentConfig{
		max_steps:      4
		max_tool_calls: 4
		token_budget:   resources.finite_limit(200)
		clock:          clk
	}, PlannerRef{
		self:       &pl
		plan_fn:    sample_planner_fn
		planner_id: 'pl-1'
	})!
	defer {
		ag.destroy()
	}

	mut prompt := ai.new_owned_untrusted_text('add 1', ai.ProvenanceTag{
		origin:     .user_input
		data_class: .internal
		source_id:  'user-1'
		tenant_id:  'tenant-1'
	})!
	defer {
		prompt.destroy()
	}

	principal := security.Principal{
		subject:   'alice'
		issuer:    'idp'
		tenant_id: 'tenant-1'
	}
	mut sb := no_sandbox()

	// 1. Without approval -> pauses with approval_required
	mut pause_out := ag.run(mut ctx, AgentRequest{
		run_id:     rid
		principal:  principal
		prompt:     prompt
		capability: cap_tok
	}, mut g, mut cap_reg, mut reg, mut session, mut sb)!
	assert !pause_out.completed
	assert pause_out.stop_reason == .approval_required
	assert pause_out.has_pending_approval
	assert tc.calls == 0
	pause_out.destroy()

	// 2. Issue operational approval and run -> executes tool once + final answer
	mut issuer := guard.new_approval_issuer(guard.ApprovalIssuerConfig{
		issuer_id:     'ops-1'
		tenant_id:     'tenant-1'
		max_approvals: 8
		clock:         clk
	}, g.guard_id())!
	raw_args := '{"x":2}'.bytes()
	defer {
		unsafe { raw_args.free() }
	}
	ap_tok := issuer.issue(guard.ApprovalRequest{
		principal:                 principal
		action:                    'add_one'
		kind:                      .tool_invoke
		resource_scope:            '/tools/add_one'
		destination:               'local'
		data_class:                .internal
		estimated_cost:            15
		required_capability_right: capabilities.right_read
		params_canonical:          raw_args
		ttl_ns:                    60_000_000_000
	})!
	g.register_approval(ap_tok)!
	ap_list := [ap_tok]
	defer {
		unsafe { (&array(&ap_list)).free() }
	}

	mut out1 := ag.run(mut ctx, AgentRequest{
		run_id:     rid
		principal:  principal
		prompt:     prompt
		capability: cap_tok
		approvals:  ap_list
	}, mut g, mut cap_reg, mut reg, mut session, mut sb)!
	assert out1.completed
	assert out1.stop_reason == .completed
	assert out1.steps_executed == 2
	assert out1.tool_calls_executed == 1
	assert out1.replayed_steps == 0
	assert out1.final_output.text == 'done:42'
	assert tc.calls == 1
	out1.destroy()

	session.close()!
	session.destroy()

	// 3. Reopen session and replay -> 0 handler invocations!
	mut session2 := runs.open_run(&ctx, rid, run_cfg)!
	defer {
		session2.close() or {}
		session2.destroy()
	}
	mut out2 := ag.run(mut ctx, AgentRequest{
		run_id:     rid
		principal:  principal
		prompt:     prompt
		capability: cap_tok
	}, mut g, mut cap_reg, mut reg, mut session2, mut sb)!
	assert out2.completed
	assert out2.replayed_steps == 1
	assert tc.calls == 1
	out2.destroy()

	// 4. Sandbox execution without OS-enforced sandbox fails closed
	pl.mode = 'sandbox_exec'
	if _ := ag.run(mut ctx, AgentRequest{
		run_id:     rid
		principal:  principal
		prompt:     prompt
		capability: cap_tok
	}, mut g, mut cap_reg, mut reg, mut session2, mut sb) {
		assert false
	} else {
		assert errors.code_of(err) == err_sandbox_required
		assert errors.category_of(err) == .conflict
		errors.destroy_error(err)
	}

	// 5. Sandbox execution without right_exec capability fails closed even with valid SandboxRunner
	os_prov := sandbox.IsolationProviderRef{
		self:                  unsafe { nil }
		name:                  'cgroups'
		backend:               .os_process_cgroups
		enforces_os_isolation: true
		supports_policy_fn:    mock_supports_policy
		run_fn:                mock_sb_run
	}
	mut os_sb := new_enforced_sandbox_runner(make_sandbox_cfg(.os_enforced_required), os_prov)!
	defer {
		os_sb.destroy()
	}
	if _ := ag.run(mut ctx, AgentRequest{
		run_id:     rid
		principal:  principal
		prompt:     prompt
		capability: cap_tok
	}, mut g, mut cap_reg, mut reg, mut session2, mut os_sb) {
		assert false
	} else {
		assert errors.code_of(err) == err_sandbox_required
		assert errors.category_of(err) == .conflict
		errors.destroy_error(err)
	}

	// 6. With OS-enforced sandbox + right_exec capability -> succeeds
	exec_cap_tok := cap_reg.issue_root(capabilities.CapabilitySpec{
		scope:           '/'
		tenant_id:       'tenant-1'
		rights:          capabilities.right_read | capabilities.right_write | capabilities.right_exec
		expires_at_unix: 2_000_000_000
	})!
	mut out3 := ag.run(mut ctx, AgentRequest{
		run_id:     rid
		principal:  principal
		prompt:     prompt
		capability: exec_cap_tok
	}, mut g, mut cap_reg, mut reg, mut session2, mut os_sb)!
	assert out3.completed
	assert out3.final_output.text == 'sandbox-ok'
	out3.destroy()

	// 7. RunId mismatch fails closed
	wrong_rid := runs.RunId{
		tenant_id: 'tenant-1'
		id:        'wrong-run'
	}
	if _ := ag.run(mut ctx, AgentRequest{
		run_id:     wrong_rid
		principal:  principal
		prompt:     prompt
		capability: cap_tok
	}, mut g, mut cap_reg, mut reg, mut session2, mut sb) {
		assert false
	} else {
		assert errors.code_of(err) == err_run_id_mismatch
		errors.destroy_error(err)
	}
}

struct ReplayTestPlanner {
mut:
	variant int
}

fn replay_test_planner_fn(self voidptr, ctx &bctx.Context, step int, prompt ai.UntrustedText, last_tool_result ai.UntrustedBytes) !ModelProposal {
	_ = ctx
	_ = prompt
	_ = last_tool_result
	pl := unsafe { &ReplayTestPlanner(self) }
	prov := ai.ProvenanceTag{
		origin:     .model_output
		data_class: .internal
		source_id:  'planner-r'
		tenant_id:  'tenant-1'
	}
	usage := ai.new_token_usage(10, 5, 0, resources.unavailable_cost())!
	if pl.variant == 0 {
		if step == 0 {
			raw := '{"x":2}'.bytes()
			defer {
				unsafe { raw.free() }
			}
			return new_model_proposal(ModelProposal{
				kind:            .request_tool
				idempotency_key: 'step-0-r'
				tool_name:       'add_one'
				resource_scope:  '/tools/add_one'
				destination:     'local'
				raw_args:        raw
				usage:           usage
				provenance:      prov
			})
		}
		return new_model_proposal(ModelProposal{
			kind:            .final_answer
			idempotency_key: 'step-1-final'
			answer_text:     'recorded-answer-v1'
			usage:           usage
			provenance:      prov
		})
	} else if pl.variant == 1 {
		// Mismatched raw_args for step-0-r
		raw := '{"x":999}'.bytes()
		defer {
			unsafe { raw.free() }
		}
		return new_model_proposal(ModelProposal{
			kind:            .request_tool
			idempotency_key: 'step-0-r'
			tool_name:       'add_one'
			resource_scope:  '/tools/add_one'
			destination:     'local'
			raw_args:        raw
			usage:           usage
			provenance:      prov
		})
	} else {
		// Fresh answer_text on replay of step-1-final -> must return recorded payload verbatim!
		return new_model_proposal(ModelProposal{
			kind:            .final_answer
			idempotency_key: 'step-1-final'
			answer_text:     'fresh-mutated-answer-ignored'
			usage:           usage
			provenance:      prov
		})
	}
}

fn test_replay_digest_mismatch_and_final_answer_verbatim() ! {
	clk := observe.system_clock_ref(.system_utc)!
	mut red := make_test_redactor()!
	defer {
		red.destroy()
	}
	red_ref := red.ref()!
	mut g := guard.new_guard(guard.GuardConfig{
		tenant_id:       'tenant-1'
		max_permits:     16
		max_approvals:   16
		max_receipts:    16
		permit_ttl_ns:   60_000_000_000
		write_approval:  .not_required
		egress_approval: .not_required
		egress_policy:   guard.EgressPolicy{
			default_deny:      true
			max_payload_bytes: 4096
		}
		audit_cfg:       security.AuditConfig{
			max_entries:          32
			max_identifier_bytes: 64
			max_detail_bytes:     256
			redactor:             red_ref
			clock:                clk
		}
		token_budget:    resources.finite_limit(1000)
		effect_budget:   resources.finite_limit(16)
		clock:           clk
	})!
	defer {
		g.destroy()
	}
	mut cap_reg := capabilities.new_registry(capabilities.RegistryConfig{
		max_capabilities:     8
		max_delegation_depth: 2
		clock:                clk
	})!
	defer {
		cap_reg.destroy()
	}
	cap_tok := cap_reg.issue_root(capabilities.CapabilitySpec{
		scope:           '/tools'
		tenant_id:       'tenant-1'
		rights:          capabilities.right_read
		expires_at_unix: 2_000_000_000
	})!
	mut a_sc := make_args_schema()!
	defer {
		a_sc.destroy()
	}
	mut r_sc := make_res_schema()!
	defer {
		r_sc.destroy()
	}
	mut tc := ToolCounter{}
	mut reg := toolcall.new_registry(toolcall.ToolRegistryConfig{
		max_tools:   4
		json_limits: json.JsonLimits{
			max_bytes:        4096
			max_depth:        8
			max_tokens:       128
			max_string_bytes: 512
			max_members:      16
		}
	})!
	defer {
		reg.destroy()
	}
	reg.register(toolcall.ToolSpec{
		name:              'add_one'
		version:           '1.0.0'
		args_schema:       &a_sc
		result_schema:     &r_sc
		effect_kind:       .tool_invoke
		required_right:    capabilities.right_read
		requires_approval: false
		max_arg_bytes:     512
		max_result_bytes:  512
		handler:           add_tool_handler
		self:              &tc
	})!

	td := os.temp_dir()
	defer {
		unsafe { td.free() }
	}
	jpath := if td.ends_with('/') {
		'${td}ai_agents_replay_test_${os.getpid()}.jrnl'
	} else {
		'${td}/ai_agents_replay_test_${os.getpid()}.jrnl'
	}
	defer {
		os.rm(jpath) or {
			msg := err.msg()
			unsafe {
				err.free()
				msg.free()
			}
		}
		unsafe { jpath.free() }
	}
	if os.exists(jpath) {
		os.rm(jpath) or {
			msg := err.msg()
			unsafe {
				err.free()
				msg.free()
			}
		}
	}
	run_cfg := runs.RunStoreConfig{
		journal_path:         jpath
		journal_cfg:          journal.JournalConfig{
			durability:       pages.DurabilityMode.buffered_write
			checksum:         codec.ChecksumPolicy.crc32c
			recovery:         journal.RecoveryMode.strict_fail
			max_record_bytes: 4096
			max_total_bytes:  65536
		}
		receipt_cfg:          state.ReceiptLedgerConfig{
			max_entries:       32
			max_id_bytes:      128
			max_payload_bytes: 4096
			capacity_policy:   state.CapacityPolicy.reject_when_full
		}
		max_steps:            32
		max_payload_bytes:    4096
		global_token_budget:  resources.finite_limit(1000)
		global_effect_budget: resources.finite_limit(16)
		clock:                clk
	}

	mut ctx := bctx.background()
	rid := runs.RunId{
		tenant_id: 'tenant-1'
		id:        'run-replay-check'
	}
	mut session := runs.open_run(&ctx, rid, run_cfg)!
	mut pl := ReplayTestPlanner{
		variant: 0
	}
	mut ag := new_agent(AgentConfig{
		max_steps:      4
		max_tool_calls: 4
		token_budget:   resources.finite_limit(200)
		clock:          clk
	}, PlannerRef{
		self:       &pl
		plan_fn:    replay_test_planner_fn
		planner_id: 'pl-r'
	})!
	defer {
		ag.destroy()
	}
	mut prompt := ai.new_owned_untrusted_text('go', ai.ProvenanceTag{
		origin:     .user_input
		data_class: .internal
		source_id:  'u1'
		tenant_id:  'tenant-1'
	})!
	defer {
		prompt.destroy()
	}
	principal := security.Principal{
		subject:   'alice'
		issuer:    'idp'
		tenant_id: 'tenant-1'
	}
	mut sb := no_sandbox()

	mut out1 := ag.run(mut ctx, AgentRequest{
		run_id:     rid
		principal:  principal
		prompt:     prompt
		capability: cap_tok
	}, mut g, mut cap_reg, mut reg, mut session, mut sb)!
	assert out1.completed
	assert out1.final_output.text == 'recorded-answer-v1'
	out1.destroy()
	session.close()!
	session.destroy()

	// Replay with mismatched tool request digest fails closed.
	mut session2 := runs.open_run(&ctx, rid, run_cfg)!
	defer {
		session2.close() or {}
		session2.destroy()
	}
	pl.variant = 1
	if _ := ag.run(mut ctx, AgentRequest{
		run_id:     rid
		principal:  principal
		prompt:     prompt
		capability: cap_tok
	}, mut g, mut cap_reg, mut reg, mut session2, mut sb) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_proposal
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}

	// Replay of .final_answer returns recorded payload verbatim, ignoring fresh answer_text.
	pl.variant = 2
	mut out2 := ag.run(mut ctx, AgentRequest{
		run_id:     rid
		principal:  principal
		prompt:     prompt
		capability: cap_tok
	}, mut g, mut cap_reg, mut reg, mut session2, mut sb)!
	assert out2.completed
	assert out2.final_output.text == 'recorded-answer-v1'
	out2.destroy()
}

struct ConfigurableSandboxProvider {
mut:
	outcome   sandbox.ExitOutcome
	exit_code int
	calls     int
}

fn configurable_sb_run(self voidptr, mut ctx bctx.Context, manifest sandbox.PluginManifest, artifact_bytes []u8, policy sandbox.EffectiveSandboxPolicy, input []u8, mut dst []u8) !sandbox.ProviderRunResult {
	_ = ctx
	_ = manifest
	_ = artifact_bytes
	_ = policy
	_ = input
	mut st := unsafe { &ConfigurableSandboxProvider(self) }
	st.calls++
	out := 'sb-partial-out'
	for i := 0; i < out.len; i++ {
		dst[i] = out[i]
	}
	return sandbox.ProviderRunResult{
		outcome:         st.outcome
		exit_code:       st.exit_code
		output_len:      out.len
		wall_elapsed_ms: 2
	}
}

struct KeyedSandboxPlanner {
mut:
	step_key   string
	answer_key string
}

fn keyed_sandbox_planner_fn(self voidptr, ctx &bctx.Context, step int, prompt ai.UntrustedText, last_tool_result ai.UntrustedBytes) !ModelProposal {
	_ = ctx
	_ = prompt
	_ = last_tool_result
	pl := unsafe { &KeyedSandboxPlanner(self) }
	prov := ai.ProvenanceTag{
		origin:     .model_output
		data_class: .internal
		source_id:  'planner-sb'
		tenant_id:  'tenant-1'
	}
	usage := ai.new_token_usage(10, 5, 0, resources.unavailable_cost())!
	if step == 0 {
		art := [u8(7), 8, 9, 10]
		inp := [u8(1)]
		defer {
			unsafe {
				art.free()
				inp.free()
			}
		}
		return new_model_proposal(ModelProposal{
			kind:             .request_sandbox_exec
			idempotency_key:  pl.step_key
			usage:            usage
			provenance:       prov
			sandbox_manifest: sandbox.PluginManifest{
				name:             'plugin-outcome'
				abi_version:      1
				artifact_digest:  inspect.sha256_bytes(art)
				required_backend: .os_process_cgroups
			}
			sandbox_artifact: art
			sandbox_input:    inp
		})
	}
	return new_model_proposal(ModelProposal{
		kind:            .final_answer
		idempotency_key: pl.answer_key
		answer_text:     'sandbox-completed'
		usage:           usage
		provenance:      prov
	})
}

struct SandboxOutcomeCase {
	key        string
	outcome    sandbox.ExitOutcome
	exit_code  int
	expect_ok  bool
	want_code  int
	want_cat   errors.Code
	want_state runs.StepStatus
}

fn test_sandbox_exit_outcomes_fail_closed() ! {
	// Defense-in-depth unit check for .unset outcome classifier (blocked also at security.sandbox).
	unset_map := classify_sandbox_outcome(.unset)
	assert !unset_map.ok
	assert unset_map.code == err_planner_failed
	assert unset_map.category == .internal

	clk := observe.system_clock_ref(.system_utc)!
	mut red := make_test_redactor()!
	defer {
		red.destroy()
	}
	red_ref := red.ref()!

	mut g := guard.new_guard(guard.GuardConfig{
		tenant_id:       'tenant-1'
		max_permits:     32
		max_approvals:   16
		max_receipts:    32
		permit_ttl_ns:   60_000_000_000
		write_approval:  .not_required
		egress_approval: .not_required
		egress_policy:   guard.EgressPolicy{
			default_deny:      true
			max_payload_bytes: 4096
		}
		audit_cfg:       security.AuditConfig{
			max_entries:          64
			max_identifier_bytes: 64
			max_detail_bytes:     256
			redactor:             red_ref
			clock:                clk
		}
		token_budget:    resources.finite_limit(4000)
		effect_budget:   resources.finite_limit(32)
		clock:           clk
	})!
	defer {
		g.destroy()
	}

	mut cap_reg := capabilities.new_registry(capabilities.RegistryConfig{
		max_capabilities:     8
		max_delegation_depth: 2
		clock:                clk
	})!
	defer {
		cap_reg.destroy()
	}
	exec_cap_tok := cap_reg.issue_root(capabilities.CapabilitySpec{
		scope:           '/'
		tenant_id:       'tenant-1'
		rights:          capabilities.right_read | capabilities.right_write | capabilities.right_exec
		expires_at_unix: 2_000_000_000
	})!

	mut reg := toolcall.new_registry(toolcall.ToolRegistryConfig{
		max_tools:   4
		json_limits: json.JsonLimits{
			max_bytes:        4096
			max_depth:        8
			max_tokens:       128
			max_string_bytes: 512
			max_members:      16
		}
	})!
	defer {
		reg.destroy()
	}

	td := os.temp_dir()
	defer {
		unsafe { td.free() }
	}
	jpath := if td.ends_with('/') {
		'${td}ai_agents_sb_outcomes_${os.getpid()}.jrnl'
	} else {
		'${td}/ai_agents_sb_outcomes_${os.getpid()}.jrnl'
	}
	defer {
		os.rm(jpath) or {
			msg := err.msg()
			unsafe {
				err.free()
				msg.free()
			}
		}
		unsafe { jpath.free() }
	}
	if os.exists(jpath) {
		os.rm(jpath) or {
			msg := err.msg()
			unsafe {
				err.free()
				msg.free()
			}
		}
	}

	run_cfg := runs.RunStoreConfig{
		journal_path:         jpath
		journal_cfg:          journal.JournalConfig{
			durability:       pages.DurabilityMode.buffered_write
			checksum:         codec.ChecksumPolicy.crc32c
			recovery:         journal.RecoveryMode.strict_fail
			max_record_bytes: 4096
			max_total_bytes:  65536
		}
		receipt_cfg:          state.ReceiptLedgerConfig{
			max_entries:       32
			max_id_bytes:      128
			max_payload_bytes: 4096
			capacity_policy:   state.CapacityPolicy.reject_when_full
		}
		max_steps:            32
		max_payload_bytes:    4096
		global_token_budget:  resources.finite_limit(4000)
		global_effect_budget: resources.finite_limit(32)
		clock:                clk
	}

	mut ctx := bctx.background()
	rid := runs.RunId{
		tenant_id: 'tenant-1'
		id:        'run-sb-outcomes'
	}
	mut session := runs.open_run(&ctx, rid, run_cfg)!

	mut pl := KeyedSandboxPlanner{
		step_key:   'sb-ok'
		answer_key: 'sb-ok-ans'
	}
	mut ag := new_agent(AgentConfig{
		max_steps:      4
		max_tool_calls: 4
		token_budget:   resources.finite_limit(200)
		clock:          clk
	}, PlannerRef{
		self:       &pl
		plan_fn:    keyed_sandbox_planner_fn
		planner_id: 'pl-sb'
	})!
	defer {
		ag.destroy()
	}

	mut prompt := ai.new_owned_untrusted_text('run sandbox', ai.ProvenanceTag{
		origin:     .user_input
		data_class: .internal
		source_id:  'u-sb'
		tenant_id:  'tenant-1'
	})!
	defer {
		prompt.destroy()
	}
	principal := security.Principal{
		subject:   'alice'
		issuer:    'idp'
		tenant_id: 'tenant-1'
	}

	mut prov_state := ConfigurableSandboxProvider{}
	os_prov := sandbox.IsolationProviderRef{
		self:                  &prov_state
		name:                  'cgroups'
		backend:               .os_process_cgroups
		enforces_os_isolation: true
		supports_policy_fn:    mock_supports_policy
		run_fn:                configurable_sb_run
	}
	mut os_sb := new_enforced_sandbox_runner(make_sandbox_cfg(.os_enforced_required), os_prov)!
	defer {
		os_sb.destroy()
	}

	cases := [
		SandboxOutcomeCase{
			key:        'sb-exited-ok'
			outcome:    .exited_ok
			exit_code:  0
			expect_ok:  true
			want_code:  0
			want_cat:   .unknown
			want_state: .succeeded
		},
		SandboxOutcomeCase{
			key:        'sb-exited-error'
			outcome:    .exited_error
			exit_code:  1
			expect_ok:  false
			want_code:  err_planner_failed
			want_cat:   .conflict
			want_state: .failed
		},
		SandboxOutcomeCase{
			key:        'sb-killed-timeout'
			outcome:    .killed_timeout
			exit_code:  124
			expect_ok:  false
			want_code:  err_deadline_exceeded
			want_cat:   .timeout
			want_state: .failed
		},
		SandboxOutcomeCase{
			key:        'sb-killed-oom'
			outcome:    .killed_oom
			exit_code:  137
			expect_ok:  false
			want_code:  err_budget_exceeded
			want_cat:   .limit_exceeded
			want_state: .failed
		},
		SandboxOutcomeCase{
			key:        'sb-killed-fuel'
			outcome:    .killed_fuel
			exit_code:  137
			expect_ok:  false
			want_code:  err_budget_exceeded
			want_cat:   .limit_exceeded
			want_state: .failed
		},
		SandboxOutcomeCase{
			key:        'sb-canceled'
			outcome:    .canceled
			exit_code:  130
			expect_ok:  false
			want_code:  err_canceled
			want_cat:   .canceled
			want_state: .failed
		},
		SandboxOutcomeCase{
			key:        'sb-provider-fault'
			outcome:    .provider_fault
			exit_code:  -1
			expect_ok:  false
			want_code:  err_planner_failed
			want_cat:   .unavailable
			want_state: .failed
		},
		SandboxOutcomeCase{
			key:        'sb-unset'
			outcome:    .unset
			exit_code:  0
			expect_ok:  false
			want_code:  err_planner_failed
			want_cat:   .unavailable
			want_state: .failed
		},
	]
	defer {
		unsafe { (&array(&cases)).free() }
	}

	for tc in cases {
		pl.step_key = tc.key
		pl.answer_key = 'sb-ok-final'
		prov_state.outcome = tc.outcome
		prov_state.exit_code = tc.exit_code
		before_cap := g.remaining_receipt_capacity()

		if tc.expect_ok {
			mut out := ag.run(mut ctx, AgentRequest{
				run_id:     rid
				principal:  principal
				prompt:     prompt
				capability: exec_cap_tok
			}, mut g, mut cap_reg, mut reg, mut session, mut os_sb)!
			assert out.completed
			assert out.final_output.text == 'sandbox-completed'
			out.destroy()
		} else {
			if _ := ag.run(mut ctx, AgentRequest{
				run_id:     rid
				principal:  principal
				prompt:     prompt
				capability: exec_cap_tok
			}, mut g, mut cap_reg, mut reg, mut session, mut os_sb) {
				assert false
			} else {
				assert errors.code_of(err) == tc.want_code
				assert errors.category_of(err) == tc.want_cat
				errors.destroy_error(err)
			}
		}

		assert g.remaining_receipt_capacity() == before_cap - 1
		rec := session.lookup_recorded(tc.key) or {
			assert false
			return
		}
		assert rec.status == tc.want_state
		assert rec.error_code == tc.want_code
		if tc.expect_ok {
			assert rec.payload.len == 'sb-partial-out'.len
		} else {
			assert rec.payload.len == 0
		}
	}

	g.verify_audit_log()!
	session.close()!
	session.destroy()

	// Reopen durable journal and verify failed sandbox steps replay fail-closed without re-dispatch.
	mut session2 := runs.open_run(&ctx, rid, run_cfg)!
	defer {
		session2.close() or {}
		session2.destroy()
	}
	calls_before_replay := prov_state.calls
	pl.step_key = 'sb-killed-timeout'
	if _ := ag.run(mut ctx, AgentRequest{
		run_id:     rid
		principal:  principal
		prompt:     prompt
		capability: exec_cap_tok
	}, mut g, mut cap_reg, mut reg, mut session2, mut os_sb) {
		assert false
	} else {
		assert errors.code_of(err) == err_deadline_exceeded
		assert errors.category_of(err) == .timeout
		errors.destroy_error(err)
	}
	assert prov_state.calls == calls_before_replay

	pl.step_key = 'sb-killed-oom'
	if _ := ag.run(mut ctx, AgentRequest{
		run_id:     rid
		principal:  principal
		prompt:     prompt
		capability: exec_cap_tok
	}, mut g, mut cap_reg, mut reg, mut session2, mut os_sb) {
		assert false
	} else {
		assert errors.code_of(err) == err_budget_exceeded
		assert errors.category_of(err) == .limit_exceeded
		errors.destroy_error(err)
	}
	assert prov_state.calls == calls_before_replay
}

struct WriteToolPlanner {
mut:
	step_count int
}

fn write_tool_planner_fn(self voidptr, ctx &bctx.Context, step int, prompt ai.UntrustedText, last_tool_result ai.UntrustedBytes) !ModelProposal {
	_ = ctx
	_ = prompt
	_ = last_tool_result
	mut pl := unsafe { &WriteToolPlanner(self) }
	prov := ai.ProvenanceTag{
		origin:     .model_output
		data_class: .internal
		source_id:  'planner-w'
		tenant_id:  'tenant-1'
	}
	usage := ai.new_token_usage(10, 5, 0, resources.unavailable_cost())!
	if step < pl.step_count {
		raw := '{"x":1}'.bytes()
		defer {
			unsafe { raw.free() }
		}
		key := if step == 0 { 'w-step-0' } else { 'w-step-1' }
		return new_model_proposal(ModelProposal{
			kind:            .request_tool
			idempotency_key: key
			tool_name:       'write_val'
			resource_scope:  '/tools/write_val'
			destination:     'local'
			raw_args:        raw
			usage:           usage
			provenance:      prov
		})
	}
	return new_model_proposal(ModelProposal{
		kind:            .final_answer
		idempotency_key: 'w-final'
		answer_text:     'write-done'
		usage:           usage
		provenance:      prov
	})
}

fn test_replay_failed_tool_step_and_approval_pause_policy_binding() ! {
	clk := observe.system_clock_ref(.system_utc)!
	mut red := make_test_redactor()!
	defer {
		red.destroy()
	}
	red_ref := red.ref()!

	mut g := guard.new_guard(guard.GuardConfig{
		tenant_id:       'tenant-1'
		max_permits:     16
		max_approvals:   16
		max_receipts:    16
		permit_ttl_ns:   60_000_000_000
		write_approval:  .required
		egress_approval: .required
		egress_policy:   guard.EgressPolicy{
			default_deny:      true
			max_payload_bytes: 4096
		}
		audit_cfg:       security.AuditConfig{
			max_entries:          32
			max_identifier_bytes: 64
			max_detail_bytes:     256
			redactor:             red_ref
			clock:                clk
		}
		token_budget:    resources.finite_limit(1000)
		effect_budget:   resources.finite_limit(16)
		clock:           clk
	})!
	defer {
		g.destroy()
	}

	mut cap_reg := capabilities.new_registry(capabilities.RegistryConfig{
		max_capabilities:     8
		max_delegation_depth: 2
		clock:                clk
	})!
	defer {
		cap_reg.destroy()
	}
	// Capability with BOTH read and write rights, plus a read-only capability.
	rw_cap := cap_reg.issue_root(capabilities.CapabilitySpec{
		scope:           '/tools'
		tenant_id:       'tenant-1'
		rights:          capabilities.right_read | capabilities.right_write
		expires_at_unix: 2_000_000_000
	})!
	ro_cap := cap_reg.issue_root(capabilities.CapabilitySpec{
		scope:           '/tools'
		tenant_id:       'tenant-1'
		rights:          capabilities.right_read
		expires_at_unix: 2_000_000_000
	})!

	mut a_sc := make_args_schema()!
	defer {
		a_sc.destroy()
	}
	mut r_sc := make_res_schema()!
	defer {
		r_sc.destroy()
	}
	mut tc := ToolCounter{}
	mut reg := toolcall.new_registry(toolcall.ToolRegistryConfig{
		max_tools:   4
		json_limits: json.JsonLimits{
			max_bytes:        4096
			max_depth:        8
			max_tokens:       128
			max_string_bytes: 512
			max_members:      16
		}
	})!
	defer {
		reg.destroy()
	}
	reg.register(toolcall.ToolSpec{
		name:              'write_val'
		version:           '1.0.0'
		args_schema:       &a_sc
		result_schema:     &r_sc
		effect_kind:       .write_data
		required_right:    capabilities.right_write
		requires_approval: true
		max_arg_bytes:     512
		max_result_bytes:  512
		handler:           add_tool_handler
		self:              &tc
	})!

	td := os.temp_dir()
	defer {
		unsafe { td.free() }
	}
	jpath_fail := if td.ends_with('/') {
		'${td}ai_agents_failed_replay_${os.getpid()}.jrnl'
	} else {
		'${td}/ai_agents_failed_replay_${os.getpid()}.jrnl'
	}
	jpath_ok := if td.ends_with('/') {
		'${td}ai_agents_write_approval_${os.getpid()}.jrnl'
	} else {
		'${td}/ai_agents_write_approval_${os.getpid()}.jrnl'
	}
	defer {
		for p in [jpath_fail, jpath_ok] {
			os.rm(p) or {
				msg := err.msg()
				unsafe {
					err.free()
					msg.free()
				}
			}
		}
		unsafe {
			jpath_fail.free()
			jpath_ok.free()
		}
	}
	if os.exists(jpath_fail) {
		os.rm(jpath_fail) or {
			msg := err.msg()
			unsafe {
				err.free()
				msg.free()
			}
		}
	}
	if os.exists(jpath_ok) {
		os.rm(jpath_ok) or {
			msg := err.msg()
			unsafe {
				err.free()
				msg.free()
			}
		}
	}

	make_cfg := fn [clk] (p string) runs.RunStoreConfig {
		return runs.RunStoreConfig{
			journal_path:         p
			journal_cfg:          journal.JournalConfig{
				durability:       pages.DurabilityMode.buffered_write
				checksum:         codec.ChecksumPolicy.crc32c
				recovery:         journal.RecoveryMode.strict_fail
				max_record_bytes: 4096
				max_total_bytes:  65536
			}
			receipt_cfg:          state.ReceiptLedgerConfig{
				max_entries:       32
				max_id_bytes:      128
				max_payload_bytes: 4096
				capacity_policy:   state.CapacityPolicy.reject_when_full
			}
			max_steps:            32
			max_payload_bytes:    4096
			global_token_budget:  resources.finite_limit(1000)
			global_effect_budget: resources.finite_limit(16)
			clock:                clk
		}
	}

	mut ctx := bctx.background()
	mut prompt := ai.new_owned_untrusted_text('write value', ai.ProvenanceTag{
		origin:     .user_input
		data_class: .internal
		source_id:  'user-w'
		tenant_id:  'tenant-1'
	})!
	defer {
		prompt.destroy()
	}
	principal := security.Principal{
		subject:   'alice'
		issuer:    'idp'
		tenant_id: 'tenant-1'
	}
	mut sb := no_sandbox()

	// 1. Read-only capability MUST fail closed (NOT pause with approval_required) and record .failed.
	rid_fail := runs.RunId{
		tenant_id: 'tenant-1'
		id:        'run-fail-replay'
	}
	cfg_fail := make_cfg(jpath_fail)
	mut sess_fail := runs.open_run(&ctx, rid_fail, cfg_fail)!
	mut pl1 := WriteToolPlanner{
		step_count: 1
	}
	mut ag1 := new_agent(AgentConfig{
		max_steps:      4
		max_tool_calls: 4
		token_budget:   resources.finite_limit(200)
		clock:          clk
	}, PlannerRef{
		self:       &pl1
		plan_fn:    write_tool_planner_fn
		planner_id: 'pl-w1'
	})!
	defer {
		ag1.destroy()
	}

	if mut bad_out := ag1.run(mut ctx, AgentRequest{
		run_id:     rid_fail
		principal:  principal
		prompt:     prompt
		capability: ro_cap
	}, mut g, mut cap_reg, mut reg, mut sess_fail, mut sb) {
		bad_out.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_planner_failed
		errors.destroy_error(err)
	}
	rec_f := sess_fail.lookup_recorded('w-step-0') or {
		assert false
		return
	}
	assert rec_f.status == .failed
	assert tc.calls == 0
	sess_fail.close()!
	sess_fail.destroy()

	// 2. Reopen journal: replaying the recorded .failed tool step MUST fail closed, never succeed!
	mut sess_fail2 := runs.open_run(&ctx, rid_fail, cfg_fail)!
	defer {
		sess_fail2.close() or {}
		sess_fail2.destroy()
	}
	if mut replay_out := ag1.run(mut ctx, AgentRequest{
		run_id:     rid_fail
		principal:  principal
		prompt:     prompt
		capability: rw_cap
	}, mut g, mut cap_reg, mut reg, mut sess_fail2, mut sb) {
		replay_out.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_planner_failed
		errors.destroy_error(err)
	}
	assert tc.calls == 0

	// 3. With rw_cap, approval pause MUST emit pending_approval with exact .write_data & right_write,
	//    and minting directly from pause_out.pending_approval MUST authorize execution!
	rid_ok := runs.RunId{
		tenant_id: 'tenant-1'
		id:        'run-write-ok'
	}
	cfg_ok := make_cfg(jpath_ok)
	mut sess_ok := runs.open_run(&ctx, rid_ok, cfg_ok)!
	defer {
		sess_ok.close() or {}
		sess_ok.destroy()
	}
	mut pl2 := WriteToolPlanner{
		step_count: 2
	}
	mut ag2 := new_agent(AgentConfig{
		max_steps:      4
		max_tool_calls: 4
		token_budget:   resources.finite_limit(200)
		clock:          clk
	}, PlannerRef{
		self:       &pl2
		plan_fn:    write_tool_planner_fn
		planner_id: 'pl-w2'
	})!
	defer {
		ag2.destroy()
	}

	mut pause1 := ag2.run(mut ctx, AgentRequest{
		run_id:     rid_ok
		principal:  principal
		prompt:     prompt
		capability: rw_cap
	}, mut g, mut cap_reg, mut reg, mut sess_ok, mut sb)!
	assert !pause1.completed
	assert pause1.stop_reason == .approval_required
	assert pause1.has_pending_approval
	assert pause1.pending_approval.kind == .write_data
	assert pause1.pending_approval.required_capability_right == capabilities.right_write

	mut issuer := guard.new_approval_issuer(guard.ApprovalIssuerConfig{
		issuer_id:     'ops-w'
		tenant_id:     'tenant-1'
		max_approvals: 4
		clock:         clk
	}, g.guard_id())!
	ap1 := issuer.issue(pause1.pending_approval)!
	g.register_approval(ap1)!
	pause1.destroy()

	// Step 0 runs with ap1, then step 1 pauses for its own approval.
	ap_list1 := [ap1]
	defer {
		unsafe { (&array(&ap_list1)).free() }
	}
	mut pause2 := ag2.run(mut ctx, AgentRequest{
		run_id:     rid_ok
		principal:  principal
		prompt:     prompt
		capability: rw_cap
		approvals:  ap_list1
	}, mut g, mut cap_reg, mut reg, mut sess_ok, mut sb)!
	assert !pause2.completed
	assert pause2.stop_reason == .approval_required
	assert pause2.has_pending_approval
	assert tc.calls == 1
	ap2 := issuer.issue(pause2.pending_approval)!
	g.register_approval(ap2)!
	pause2.destroy()

	// Providing both [ap1, ap2] on resume: step 0 replays from journal, step 1 uses ap2!
	ap_list2 := [ap1, ap2]
	defer {
		unsafe { (&array(&ap_list2)).free() }
	}
	mut final_out := ag2.run(mut ctx, AgentRequest{
		run_id:     rid_ok
		principal:  principal
		prompt:     prompt
		capability: rw_cap
		approvals:  ap_list2
	}, mut g, mut cap_reg, mut reg, mut sess_ok, mut sb)!
	assert final_out.completed
	assert final_out.stop_reason == .completed
	assert final_out.replayed_steps == 1
	assert final_out.tool_calls_executed == 1
	assert tc.calls == 2
	final_out.destroy()
}
