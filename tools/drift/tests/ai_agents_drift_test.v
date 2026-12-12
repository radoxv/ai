module main

import ai
import ai.agents
import ai.guard
import ai.runs
import ai.toolcall
import base.context as bctx
import base.errors
import base.resources
import codec
import codec.json
import codec.schema
import drift_v
import inspect
import observe
import os
import security
import security.capabilities
import security.sandbox
import state
import storage.journal
import storage.pages
import x.json2

struct DriftPlanner {
mut:
	mode string
}

fn drift_planner_fn(self voidptr, ctx &bctx.Context, step int, prompt ai.UntrustedText, last_tool_result ai.UntrustedBytes) !agents.ModelProposal {
	_ = ctx
	_ = prompt
	_ = last_tool_result
	pl := unsafe { &DriftPlanner(self) }
	prov := ai.ProvenanceTag{
		origin:     .model_output
		data_class: .internal
		source_id:  'drift-pl'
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
				return agents.new_model_proposal(agents.ModelProposal{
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
			return agents.new_model_proposal(agents.ModelProposal{
				kind:            .final_answer
				idempotency_key: 'step-1-answer'
				answer_text:     'done:42'
				usage:           usage
				provenance:      prov
			})
		}
		'sandbox_exec' {
			art := [u8(1), 2, 3]
			defer {
				unsafe { art.free() }
			}
			return agents.new_model_proposal(agents.ModelProposal{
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
			})
		}
		'high_budget' {
			big_usage := ai.new_token_usage(500, 100, 0, resources.unavailable_cost())!
			return agents.new_model_proposal(agents.ModelProposal{
				kind:            .final_answer
				idempotency_key: 'step-0-big'
				answer_text:     'too-much'
				usage:           big_usage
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
			return agents.new_model_proposal(agents.ModelProposal{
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
			return error('unknown planner mode')
		}
	}
}

struct DriftToolCounter {
mut:
	calls int
}

fn drift_tool_handler(self voidptr, mut ctx bctx.Context, args &json.JsonDocument, mut dst []u8) !int {
	_ = ctx
	_ = args
	mut tc := unsafe { &DriftToolCounter(self) }
	tc.calls++
	payload := '{"sum":42}'
	for i := 0; i < payload.len; i++ {
		dst[i] = payload[i]
	}
	return payload.len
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
	return schema.new_schema('add_args', schema.SchemaVersion{ major: 1, minor: 0 }, fields,
		schema.SchemaLimits{
			max_fields:     8
			max_name_bytes: 64
		})
}

fn make_drift_res_schema() !schema.Schema {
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

fn stop_reason_str(s agents.AgentStopReason) string {
	return match s {
		.completed { 'completed' }
		.max_steps { 'max_steps' }
		.max_tool_calls { 'max_tool_calls' }
		.approval_required { 'approval_required' }
		.budget_exhausted { 'budget_exhausted' }
		.canceled { 'canceled' }
		.deadline_exceeded { 'deadline_exceeded' }
		.planner_error { 'planner_error' }
		else { 'unset' }
	}
}

struct DriftAgentEnv {
mut:
	clk     observe.ClockRef
	red     observe.Redactor
	g       guard.Guard
	cap_reg capabilities.CapabilityRegistry
	cap_tok capabilities.CapabilityToken
	a_sc    schema.Schema
	r_sc    schema.Schema
	tc      DriftToolCounter
	reg     toolcall.ToolRegistry
	jpath   string
	run_cfg runs.RunStoreConfig
}

fn new_drift_agent_env(tag string, req_approval bool) !&DriftAgentEnv {
	mut env := &DriftAgentEnv{}
	env.clk = observe.system_clock_ref(.system_utc)!
	env.red = make_drift_redactor()!
	red_ref := env.red.ref()!
	env.g = guard.new_guard(guard.GuardConfig{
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
			clock:                env.clk
		}
		token_budget:    resources.finite_limit(1000)
		effect_budget:   resources.finite_limit(16)
		clock:           env.clk
	})!
	env.cap_reg = capabilities.new_registry(capabilities.RegistryConfig{
		max_capabilities:     8
		max_delegation_depth: 2
		clock:                env.clk
	})!
	env.cap_tok = env.cap_reg.issue_root(capabilities.CapabilitySpec{
		scope:           '/tools'
		tenant_id:       'tenant-1'
		rights:          capabilities.right_read | capabilities.right_write
		expires_at_unix: 2_000_000_000
	})!
	env.a_sc = make_drift_args_schema()!
	env.r_sc = make_drift_res_schema()!
	env.reg = toolcall.new_registry(toolcall.ToolRegistryConfig{
		max_tools:   4
		json_limits: json.JsonLimits{
			max_bytes:        4096
			max_depth:        8
			max_tokens:       128
			max_string_bytes: 512
			max_members:      16
		}
	})!
	env.reg.register(toolcall.ToolSpec{
		name:              'add_one'
		version:           '1.0.0'
		args_schema:       &env.a_sc
		result_schema:     &env.r_sc
		effect_kind:       .tool_invoke
		required_right:    capabilities.right_read
		requires_approval: req_approval
		max_arg_bytes:     512
		max_result_bytes:  512
		handler:           drift_tool_handler
		self:              &env.tc
	})!
	td := os.temp_dir()
	env.jpath = if td.ends_with('/') {
		'${td}ai_agents_drift_${tag}_${os.getpid()}.jrnl'
	} else {
		'${td}/ai_agents_drift_${tag}_${os.getpid()}.jrnl'
	}
	unsafe { td.free() }
	os.rm(env.jpath) or {
		msg := err.msg()
		unsafe {
			err.free()
			msg.free()
		}
	}
	env.run_cfg = runs.RunStoreConfig{
		journal_path:         env.jpath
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
		clock:                env.clk
	}
	return env
}

fn (mut env DriftAgentEnv) destroy() {
	env.reg.destroy()
	env.r_sc.destroy()
	env.a_sc.destroy()
	env.cap_reg.destroy()
	env.g.destroy()
	env.red.destroy()
	os.rm(env.jpath) or {
		msg := err.msg()
		unsafe {
			err.free()
			msg.free()
		}
	}
	unsafe {
		env.jpath.free()
		free(env)
	}
}

fn run_ai_agents_case(mut ctx drift_v.DriftContext, case_id string) ! {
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
		'agents_zero_config' {
			if _ := (agents.AgentConfig{}).validate() {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'agents_boundary_flags' {
			bool_out = agents.allows_direct_model_tool_execution()
			bool_sec = agents.has_ambient_authority()
		}
		'agents_guarded_tool_run' {
			mut env := new_drift_agent_env('guarded', false)!
			defer {
				env.destroy()
			}
			mut bctx_val := bctx.background()
			rid := runs.RunId{
				tenant_id: 'tenant-1'
				id:        'r-guarded'
			}
			mut sess := runs.open_run(&bctx_val, rid, env.run_cfg)!
			defer {
				sess.close() or {}
				sess.destroy()
			}
			mut pl := DriftPlanner{
				mode: 'tool_then_answer'
			}
			mut ag := agents.new_agent(agents.AgentConfig{
				max_steps:      4
				max_tool_calls: 4
				token_budget:   resources.finite_limit(200)
				clock:          env.clk
			}, agents.PlannerRef{
				self:       &pl
				plan_fn:    drift_planner_fn
				planner_id: 'pl-1'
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
			mut sb := agents.no_sandbox()
			mut out := ag.run(mut bctx_val, agents.AgentRequest{
				run_id:     rid
				principal:  security.Principal{
					subject:   'alice'
					issuer:    'idp'
					tenant_id: 'tenant-1'
				}
				prompt:     prompt
				capability: env.cap_tok
			}, mut env.g, mut env.cap_reg, mut env.reg, mut sess, mut sb)!
			defer {
				out.destroy()
			}
			int_out = i64(out.steps_executed)
			int_sec = i64(out.tool_calls_executed)
			bool_out = out.completed
		}
		'agents_replay_no_side_effect' {
			mut env := new_drift_agent_env('replay', false)!
			defer {
				env.destroy()
			}
			mut bctx_val := bctx.background()
			rid := runs.RunId{
				tenant_id: 'tenant-1'
				id:        'r-replay'
			}
			mut sess := runs.open_run(&bctx_val, rid, env.run_cfg)!
			mut pl := DriftPlanner{
				mode: 'tool_then_answer'
			}
			mut ag := agents.new_agent(agents.AgentConfig{
				max_steps:      4
				max_tool_calls: 4
				token_budget:   resources.finite_limit(200)
				clock:          env.clk
			}, agents.PlannerRef{
				self:       &pl
				plan_fn:    drift_planner_fn
				planner_id: 'pl-1'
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
			mut sb := agents.no_sandbox()
			req := agents.AgentRequest{
				run_id:     rid
				principal:  security.Principal{
					subject:   'alice'
					issuer:    'idp'
					tenant_id: 'tenant-1'
				}
				prompt:     prompt
				capability: env.cap_tok
			}
			mut out1 := ag.run(mut bctx_val, req, mut env.g, mut env.cap_reg, mut env.reg,
				mut sess, mut sb)!
			out1.destroy()
			sess.close()!
			sess.destroy()

			env.tc.calls = 0
			mut sess2 := runs.open_run(&bctx_val, rid, env.run_cfg)!
			defer {
				sess2.close() or {}
				sess2.destroy()
			}
			mut out2 := ag.run(mut bctx_val, req, mut env.g, mut env.cap_reg, mut env.reg,
				mut sess2, mut sb)!
			defer {
				out2.destroy()
			}
			int_out = i64(env.tc.calls)
			int_sec = i64(out2.replayed_steps)
			bool_out = out2.completed
		}
		'agents_sandbox_required' {
			mut env := new_drift_agent_env('sbox', false)!
			defer {
				env.destroy()
			}
			mut bctx_val := bctx.background()
			rid := runs.RunId{
				tenant_id: 'tenant-1'
				id:        'r-sbox'
			}
			mut sess := runs.open_run(&bctx_val, rid, env.run_cfg)!
			defer {
				sess.close() or {}
				sess.destroy()
			}
			mut pl := DriftPlanner{
				mode: 'sandbox_exec'
			}
			mut ag := agents.new_agent(agents.AgentConfig{
				max_steps:      4
				max_tool_calls: 4
				token_budget:   resources.finite_limit(200)
				clock:          env.clk
			}, agents.PlannerRef{
				self:       &pl
				plan_fn:    drift_planner_fn
				planner_id: 'pl-1'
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
			mut sb := agents.no_sandbox()
			if _ := ag.run(mut bctx_val, agents.AgentRequest{
				run_id:     rid
				principal:  security.Principal{
					subject:   'alice'
					issuer:    'idp'
					tenant_id: 'tenant-1'
				}
				prompt:     prompt
				capability: env.cap_tok
			}, mut env.g, mut env.cap_reg, mut env.reg, mut sess, mut sb) {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'agents_approval_pause' {
			mut env := new_drift_agent_env('approval', true)!
			defer {
				env.destroy()
			}
			mut bctx_val := bctx.background()
			rid := runs.RunId{
				tenant_id: 'tenant-1'
				id:        'r-app'
			}
			mut sess := runs.open_run(&bctx_val, rid, env.run_cfg)!
			defer {
				sess.close() or {}
				sess.destroy()
			}
			mut pl := DriftPlanner{
				mode: 'tool_then_answer'
			}
			mut ag := agents.new_agent(agents.AgentConfig{
				max_steps:      4
				max_tool_calls: 4
				token_budget:   resources.finite_limit(200)
				clock:          env.clk
			}, agents.PlannerRef{
				self:       &pl
				plan_fn:    drift_planner_fn
				planner_id: 'pl-1'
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
			mut sb := agents.no_sandbox()
			mut out := ag.run(mut bctx_val, agents.AgentRequest{
				run_id:     rid
				principal:  security.Principal{
					subject:   'alice'
					issuer:    'idp'
					tenant_id: 'tenant-1'
				}
				prompt:     prompt
				capability: env.cap_tok
			}, mut env.g, mut env.cap_reg, mut env.reg, mut sess, mut sb)!
			defer {
				out.destroy()
			}
			status = stop_reason_str(out.stop_reason).clone()
			bool_out = out.has_pending_approval
		}
		'agents_budget_exceeded' {
			mut env := new_drift_agent_env('budget', false)!
			defer {
				env.destroy()
			}
			mut bctx_val := bctx.background()
			rid := runs.RunId{
				tenant_id: 'tenant-1'
				id:        'r-bud'
			}
			mut sess := runs.open_run(&bctx_val, rid, env.run_cfg)!
			defer {
				sess.close() or {}
				sess.destroy()
			}
			mut pl := DriftPlanner{
				mode: 'high_budget'
			}
			mut ag := agents.new_agent(agents.AgentConfig{
				max_steps:      4
				max_tool_calls: 4
				token_budget:   resources.finite_limit(100)
				clock:          env.clk
			}, agents.PlannerRef{
				self:       &pl
				plan_fn:    drift_planner_fn
				planner_id: 'pl-1'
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
			mut sb := agents.no_sandbox()
			if _ := ag.run(mut bctx_val, agents.AgentRequest{
				run_id:     rid
				principal:  security.Principal{
					subject:   'alice'
					issuer:    'idp'
					tenant_id: 'tenant-1'
				}
				prompt:     prompt
				capability: env.cap_tok
			}, mut env.g, mut env.cap_reg, mut env.reg, mut sess, mut sb) {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'agents_max_steps' {
			mut env := new_drift_agent_env('maxsteps', false)!
			defer {
				env.destroy()
			}
			mut bctx_val := bctx.background()
			rid := runs.RunId{
				tenant_id: 'tenant-1'
				id:        'r-ms'
			}
			mut sess := runs.open_run(&bctx_val, rid, env.run_cfg)!
			defer {
				sess.close() or {}
				sess.destroy()
			}
			mut pl := DriftPlanner{
				mode: 'loop_tools'
			}
			mut ag := agents.new_agent(agents.AgentConfig{
				max_steps:      2
				max_tool_calls: 4
				token_budget:   resources.finite_limit(200)
				clock:          env.clk
			}, agents.PlannerRef{
				self:       &pl
				plan_fn:    drift_planner_fn
				planner_id: 'pl-1'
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
			mut sb := agents.no_sandbox()
			mut out := ag.run(mut bctx_val, agents.AgentRequest{
				run_id:     rid
				principal:  security.Principal{
					subject:   'alice'
					issuer:    'idp'
					tenant_id: 'tenant-1'
				}
				prompt:     prompt
				capability: env.cap_tok
			}, mut env.g, mut env.cap_reg, mut env.reg, mut sess, mut sb)!
			defer {
				out.destroy()
			}
			status = stop_reason_str(out.stop_reason).clone()
			int_out = i64(out.steps_executed)
		}
		'agents_canceled' {
			mut env := new_drift_agent_env('cancel', false)!
			defer {
				env.destroy()
			}
			mut bg := bctx.background()
			mut bctx_val, mut src := bctx.with_cancel(mut &bg, bctx.ContextOptions{
				max_callbacks: 8
				max_children:  8
			})!
			src.cancel()
			defer {
				src.close()
				bctx_val.destroy()
			}
			rid := runs.RunId{
				tenant_id: 'tenant-1'
				id:        'r-can'
			}
			mut sess := runs.open_run(&bg, rid, env.run_cfg)!
			defer {
				sess.close() or {}
				sess.destroy()
			}
			mut pl := DriftPlanner{
				mode: 'tool_then_answer'
			}
			mut ag := agents.new_agent(agents.AgentConfig{
				max_steps:      4
				max_tool_calls: 4
				token_budget:   resources.finite_limit(200)
				clock:          env.clk
			}, agents.PlannerRef{
				self:       &pl
				plan_fn:    drift_planner_fn
				planner_id: 'pl-1'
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
			mut sb := agents.no_sandbox()
			if _ := ag.run(mut bctx_val, agents.AgentRequest{
				run_id:     rid
				principal:  security.Principal{
					subject:   'alice'
					issuer:    'idp'
					tenant_id: 'tenant-1'
				}
				prompt:     prompt
				capability: env.cap_tok
			}, mut env.g, mut env.cap_reg, mut env.reg, mut sess, mut sb) {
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

fn test_ai_agents_contract() ! {
	cases := [
		'zero-config-fails-closed',
		'boundary-flags-no-direct-tool-or-ambient-authority',
		'guarded-tool-call-and-final-answer-succeed',
		'resumed-run-replays-tool-step-without-reexecuting-handler',
		'code-exec-without-sandbox-fails-closed',
		'approval-required-pauses-with-pending-request',
		'token-budget-exhaustion-stops-agent-fail-closed',
		'max-steps-terminates-loop-cleanly',
		'canceled-context-aborts-agent-loop',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'ai-agents'
		test:     'tools.drift.tests.ai_agents_drift_test#test_ai_agents_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_ai_agents_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
}
