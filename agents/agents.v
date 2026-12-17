// Module agents implements bounded controlled agent orchestration composing
// ai.generate, ai.guard, ai.toolcall, ai.runs, observe, and security.sandbox
// without redefining tools, authorization, or durable journaling.
module agents

import ai
import ai.guard
import ai.runs
import ai.toolcall
import base.context as bctx
import base.errors
import base.resources
import inspect
import observe
import security
import security.capabilities
import security.sandbox

// Local stable error codes for module ai.agents (151700..151799).
pub const err_invalid_config = 151701
pub const err_uninitialized = 151702
pub const err_invalid_request = 151703
pub const err_invalid_proposal = 151704
pub const err_budget_exceeded = 151705
pub const err_sandbox_required = 151706
pub const err_planner_failed = 151707
pub const err_invalid_context = 151708
pub const err_canceled = 151709
pub const err_deadline_exceeded = 151710
pub const err_run_id_mismatch = 151711
pub const err_not_implemented = 151799

// AgentStopReason distinguishes terminal and pause outcomes of bounded agent orchestration.
// Zero value .unset fails closed.
pub enum AgentStopReason {
	unset
	completed
	max_steps
	max_tool_calls
	approval_required
	budget_exhausted
	canceled
	deadline_exceeded
	planner_error
}

// StepActionKind classifies the untrusted next-step proposal emitted by a model planner.
// Zero value .unset fails closed.
pub enum StepActionKind {
	unset
	final_answer
	request_tool
	request_sandbox_exec
	stop_budget
}

// ModelProposal represents one untrusted model step proposing text or a tool/sandbox action.
pub struct ModelProposal {
pub:
	kind             StepActionKind
	idempotency_key  string
	tool_name        string
	resource_scope   string
	destination      string
	raw_args         []u8
	answer_text      string
	usage            ai.TokenUsage
	provenance       ai.ProvenanceTag
	sandbox_manifest sandbox.PluginManifest
	sandbox_artifact []u8
	sandbox_input    []u8
mut:
	owned bool
}

// PlanStepFn computes the next untrusted ModelProposal given step index, prompt, and tagged last tool result.
pub type PlanStepFn = fn (self voidptr, ctx &bctx.Context, step int, prompt ai.UntrustedText, last_tool_result ai.UntrustedBytes) !ModelProposal

// PlannerRef binds a model planner vtable producing untrusted ModelProposals.
pub struct PlannerRef {
pub:
	self       voidptr    = unsafe { nil }
	plan_fn    PlanStepFn = unsafe { nil }
	planner_id string
}

// SandboxRunner owns an OS-enforced security.sandbox.Sandbox (rejecting .test_mock_only before dispatch).
pub struct SandboxRunner {
mut:
	initialized bool
	sb          sandbox.Sandbox
}

// AgentConfig configures step/tool/token ceilings and clock.
// OS-enforced sandboxing is unconditionally required for .request_sandbox_exec.
pub struct AgentConfig {
pub:
	max_steps      int
	max_tool_calls int
	token_budget   resources.Limit
	clock          observe.ClockRef
}

// AgentRequest binds a durable RunId, authenticated Principal, untrusted prompt, capability, and approvals.
pub struct AgentRequest {
pub:
	run_id     runs.RunId
	principal  security.Principal
	prompt     ai.UntrustedText
	capability capabilities.CapabilityToken
	approvals  []guard.ApprovalToken
}

// AgentOutcome summarizes bounded agent execution, replay count, optional pending approval, usage, and untrusted output.
pub struct AgentOutcome {
pub:
	run_id               runs.RunId
	completed            bool
	stop_reason          AgentStopReason
	steps_executed       int
	tool_calls_executed  int
	replayed_steps       int
	has_pending_approval bool
	pending_approval     guard.ApprovalRequest
	final_output         ai.UntrustedText
	total_usage          ai.TokenUsage
mut:
	initialized bool
}

// Agent orchestrates bounded model planning, guarded tool execution, sandboxing, and durable replay.
pub struct Agent {
mut:
	initialized bool
	cfg         AgentConfig
	planner     PlannerRef
}

fn clone_str_owned(s string) string {
	return if s == '' { '' } else { s.clone() }
}

fn free_str_owned(s string) {
	if s != '' {
		unsafe { s.free() }
	}
}

fn clone_bytes_owned(src []u8) []u8 {
	if src.len == 0 {
		return []u8{}
	}
	mut out := []u8{len: src.len, cap: src.len}
	for i := 0; i < src.len; i++ {
		out[i] = src[i]
	}
	return out
}

fn free_bytes_owned(b []u8) {
	if b.cap > 0 {
		unsafe { b.free() }
	}
}

fn clone_plugin_manifest(m sandbox.PluginManifest) sandbox.PluginManifest {
	mut hcs := []string{cap: m.requested_hostcalls.len}
	unsafe { hcs.flags.set(.noslices) }
	for hc in m.requested_hostcalls {
		hcs << clone_str_owned(hc)
	}
	mut mounts := []sandbox.MountRule{cap: m.requested_mounts.len}
	unsafe { mounts.flags.set(.noslices) }
	for mr in m.requested_mounts {
		mounts << sandbox.MountRule{
			host_path:  clone_str_owned(mr.host_path)
			guest_path: clone_str_owned(mr.guest_path)
			mode:       mr.mode
		}
	}
	return sandbox.PluginManifest{
		name:                clone_str_owned(m.name)
		abi_version:         m.abi_version
		artifact_digest:     m.artifact_digest
		required_backend:    m.required_backend
		requested_hostcalls: hcs
		requested_mounts:    mounts
		needs_network:       m.needs_network
	}
}

fn free_plugin_manifest(m sandbox.PluginManifest) {
	free_str_owned(m.name)
	if m.requested_hostcalls.cap > 0 {
		unsafe { m.requested_hostcalls.free() }
	}
	for mr in m.requested_mounts {
		free_str_owned(mr.host_path)
		free_str_owned(mr.guest_path)
	}
	if m.requested_mounts.cap > 0 {
		unsafe { m.requested_mounts.free() }
	}
}

fn clone_run_id(r runs.RunId) runs.RunId {
	return runs.RunId{
		tenant_id: clone_str_owned(r.tenant_id)
		id:        clone_str_owned(r.id)
	}
}

fn free_run_id(r runs.RunId) {
	free_str_owned(r.tenant_id)
	free_str_owned(r.id)
}

fn clone_approval_request(p security.Principal, action string, kind guard.EffectKind, resource_scope string, destination string, data_class ai.DataClass, estimated_cost u64, right u32, params []u8) guard.ApprovalRequest {
	return guard.ApprovalRequest{
		principal:                 security.Principal{
			subject:   clone_str_owned(p.subject)
			issuer:    clone_str_owned(p.issuer)
			tenant_id: clone_str_owned(p.tenant_id)
		}
		action:                    clone_str_owned(action)
		kind:                      kind
		resource_scope:            clone_str_owned(resource_scope)
		destination:               clone_str_owned(destination)
		data_class:                data_class
		estimated_cost:            estimated_cost
		required_capability_right: right
		params_canonical:          clone_bytes_owned(params)
		ttl_ns:                    60_000_000_000
	}
}

fn free_approval_request(r guard.ApprovalRequest) {
	free_str_owned(r.principal.subject)
	free_str_owned(r.principal.issuer)
	free_str_owned(r.principal.tenant_id)
	free_str_owned(r.action)
	free_str_owned(r.resource_scope)
	free_str_owned(r.destination)
	free_bytes_owned(r.params_canonical)
}

fn tool_request_digest(tool_name string, raw_args []u8) inspect.Digest {
	mut buf := []u8{cap: tool_name.len + 1 + raw_args.len}
	defer {
		free_bytes_owned(buf)
	}
	for b in tool_name {
		buf << b
	}
	buf << u8(0)
	for b in raw_args {
		buf << b
	}
	return ai.digest_bytes(buf)
}

struct SandboxOutcomeMapping {
	ok       bool
	code     int
	category errors.Code
	msg      string
}

fn classify_sandbox_outcome(outcome sandbox.ExitOutcome) SandboxOutcomeMapping {
	return match outcome {
		.exited_ok {
			SandboxOutcomeMapping{
				ok: true
			}
		}
		.exited_error {
			SandboxOutcomeMapping{
				code:     err_planner_failed
				category: .conflict
				msg:      'sandbox execution exited with error'
			}
		}
		.killed_timeout {
			SandboxOutcomeMapping{
				code:     err_deadline_exceeded
				category: .timeout
				msg:      'sandbox execution timed out'
			}
		}
		.killed_oom {
			SandboxOutcomeMapping{
				code:     err_budget_exceeded
				category: .limit_exceeded
				msg:      'sandbox execution exceeded memory limit'
			}
		}
		.killed_fuel {
			SandboxOutcomeMapping{
				code:     err_budget_exceeded
				category: .limit_exceeded
				msg:      'sandbox execution exhausted fuel limit'
			}
		}
		.canceled {
			SandboxOutcomeMapping{
				code:     err_canceled
				category: .canceled
				msg:      'sandbox execution canceled'
			}
		}
		.provider_fault {
			SandboxOutcomeMapping{
				code:     err_planner_failed
				category: .unavailable
				msg:      'sandbox provider fault'
			}
		}
		.unset {
			SandboxOutcomeMapping{
				code:     err_planner_failed
				category: .internal
				msg:      'sandbox execution returned unset outcome'
			}
		}
	}
}

fn map_sandbox_run_error(code int) SandboxOutcomeMapping {
	return match code {
		sandbox.err_canceled {
			SandboxOutcomeMapping{
				code:     err_canceled
				category: .canceled
				msg:      'sandbox execution canceled'
			}
		}
		sandbox.err_timeout {
			SandboxOutcomeMapping{
				code:     err_deadline_exceeded
				category: .timeout
				msg:      'sandbox execution timed out'
			}
		}
		sandbox.err_limit_exceeded {
			SandboxOutcomeMapping{
				code:     err_budget_exceeded
				category: .limit_exceeded
				msg:      'sandbox execution limit exceeded'
			}
		}
		else {
			SandboxOutcomeMapping{
				code:     err_planner_failed
				category: .unavailable
				msg:      'sandbox execution failed'
			}
		}
	}
}

fn replayed_sandbox_failure_error(code int) IError {
	return match code {
		err_canceled {
			errors.new_literal(err_canceled, .canceled, 'replayed sandbox step was canceled')
		}
		err_deadline_exceeded {
			errors.new_literal(err_deadline_exceeded, .timeout, 'replayed sandbox step timed out')
		}
		err_budget_exceeded {
			errors.new_literal(err_budget_exceeded, .limit_exceeded, 'replayed sandbox step exceeded resource limit')
		}
		err_sandbox_required {
			errors.new_literal(err_sandbox_required, .conflict, 'replayed sandbox step lacked OS isolation')
		}
		else {
			errors.new_literal(err_planner_failed, .conflict, 'replayed sandbox step failed')
		}
	}
}

fn replayed_tool_failure_error(code int) IError {
	return match code {
		toolcall.err_canceled, err_canceled {
			errors.new_literal(err_canceled, .canceled, 'replayed tool step was canceled')
		}
		toolcall.err_deadline_exceeded, err_deadline_exceeded {
			errors.new_literal(err_deadline_exceeded, .timeout, 'replayed tool step timed out')
		}
		else {
			errors.new_literal(err_planner_failed, .conflict, 'replayed tool step failed')
		}
	}
}

// allows_direct_model_tool_execution reports false: every tool call crosses ai.toolcall and ai.guard.
pub fn allows_direct_model_tool_execution() bool {
	return false
}

// has_ambient_authority reports false: callers must pass explicit CapabilityToken and approvals.
pub fn has_ambient_authority() bool {
	return false
}

// new_model_proposal constructs an owned ModelProposal after validating untrusted provenance and fields.
pub fn new_model_proposal(spec ModelProposal) !ModelProposal {
	spec.validate()!
	return ModelProposal{
		kind:             spec.kind
		idempotency_key:  clone_str_owned(spec.idempotency_key)
		tool_name:        clone_str_owned(spec.tool_name)
		resource_scope:   clone_str_owned(spec.resource_scope)
		destination:      clone_str_owned(spec.destination)
		raw_args:         clone_bytes_owned(spec.raw_args)
		answer_text:      clone_str_owned(spec.answer_text)
		usage:            spec.usage
		provenance:       ai.ProvenanceTag{
			origin:         spec.provenance.origin
			data_class:     spec.provenance.data_class
			source_id:      clone_str_owned(spec.provenance.source_id)
			tenant_id:      clone_str_owned(spec.provenance.tenant_id)
			content_digest: spec.provenance.content_digest
		}
		sandbox_manifest: clone_plugin_manifest(spec.sandbox_manifest)
		sandbox_artifact: clone_bytes_owned(spec.sandbox_artifact)
		sandbox_input:    clone_bytes_owned(spec.sandbox_input)
		owned:            true
	}
}

// validate verifies ModelProposal action kind, untrusted provenance, and required fields.
pub fn (p ModelProposal) validate() ! {
	if p.kind == .unset || !ai.is_safe_id(p.idempotency_key) {
		return errors.new_literal(err_invalid_proposal, .invalid_input, 'proposal kind and idempotency_key must be valid')
	}
	p.usage.validate() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_proposal, .invalid_input, 'invalid proposal token usage')
	}
	p.provenance.validate() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_proposal, .invalid_input, 'invalid proposal provenance')
	}
	if !ai.is_untrusted(p.provenance.origin) {
		return errors.new_literal(err_invalid_proposal, .invalid_input, 'model proposal must carry untrusted provenance')
	}
	match p.kind {
		.final_answer {
			if p.answer_text == '' {
				return errors.new_literal(err_invalid_proposal, .invalid_input, 'final_answer proposal requires non-empty answer_text')
			}
		}
		.request_tool {
			if !ai.is_safe_id(p.tool_name) || p.resource_scope == '' || p.destination == ''
				|| p.raw_args.len == 0 {
				return errors.new_literal(err_invalid_proposal, .invalid_input, 'request_tool proposal missing required fields')
			}
		}
		.request_sandbox_exec {
			p.sandbox_manifest.validate() or {
				errors.destroy_error(err)
				return errors.new_literal(err_invalid_proposal, .invalid_input, 'invalid sandbox_manifest in proposal')
			}
			if p.sandbox_artifact.len == 0 {
				return errors.new_literal(err_invalid_proposal, .invalid_input, 'request_sandbox_exec requires non-empty sandbox_artifact')
			}
		}
		.stop_budget {}
		.unset {
			return errors.new_literal(err_invalid_proposal, .invalid_input, 'unset proposal kind')
		}
	}
}

// destroy releases owned ModelProposal allocations idempotently under -gc none.
pub fn (mut p ModelProposal) destroy() {
	if !p.owned {
		return
	}
	p.owned = false
	free_str_owned(p.idempotency_key)
	free_str_owned(p.tool_name)
	free_str_owned(p.resource_scope)
	free_str_owned(p.destination)
	free_bytes_owned(p.raw_args)
	free_str_owned(p.answer_text)
	free_str_owned(p.provenance.source_id)
	free_str_owned(p.provenance.tenant_id)
	free_plugin_manifest(p.sandbox_manifest)
	free_bytes_owned(p.sandbox_artifact)
	free_bytes_owned(p.sandbox_input)
	p = ModelProposal{}
}

// no_sandbox returns an uninitialized SandboxRunner that fails closed if code execution is proposed.
pub fn no_sandbox() SandboxRunner {
	return SandboxRunner{}
}

// new_enforced_sandbox_runner constructs a SandboxRunner strictly enforcing .os_enforced_required (rejects .test_mock_only).
pub fn new_enforced_sandbox_runner(cfg sandbox.SandboxConfig, provider sandbox.IsolationProviderRef) !SandboxRunner {
	if cfg.enforcement_mode != .os_enforced_required || !provider.enforces_os_isolation {
		return errors.new_literal(err_sandbox_required, .conflict, 'OS-enforced sandbox isolation is required')
	}
	sb := sandbox.new_sandbox(cfg, provider) or {
		errors.destroy_error(err)
		return errors.new_literal(err_sandbox_required, .conflict, 'failed to create OS-enforced sandbox')
	}
	return SandboxRunner{
		initialized: true
		sb:          sb
	}
}

// is_valid reports whether SandboxRunner holds an initialized OS-enforced sandbox.
pub fn (r &SandboxRunner) is_valid() bool {
	return r.initialized && r.sb.is_valid()
}

// destroy releases the owned Sandbox idempotently under -gc none.
pub fn (mut r SandboxRunner) destroy() {
	if !r.initialized {
		return
	}
	r.initialized = false
	r.sb.destroy()
}

// validate checks PlannerRef function pointer and identifier.
pub fn (p PlannerRef) validate() ! {
	if p.self == unsafe { nil } || p.plan_fn == unsafe { nil } || !ai.is_safe_id(p.planner_id) {
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid planner ref')
	}
}

// validate checks AgentConfig ceilings, token budget, and clock.
pub fn (c AgentConfig) validate() ! {
	if c.max_steps <= 0 || c.max_tool_calls <= 0 || !c.clock.is_valid() {
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid agent config ceilings or clock')
	}
	c.token_budget.validate() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid agent token budget')
	}
}

// validate checks AgentRequest run_id, principal, untrusted prompt, and capability token.
pub fn (r AgentRequest) validate() ! {
	r.run_id.validate() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_request, .invalid_input, 'invalid agent request run_id')
	}
	r.principal.validate() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_request, .invalid_input, 'invalid agent request principal')
	}
	r.prompt.validate() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_request, .invalid_input, 'invalid agent request prompt')
	}
	if r.prompt.provenance.tenant_id != r.run_id.tenant_id
		|| r.principal.tenant_id != r.run_id.tenant_id {
		return errors.new_literal(err_invalid_request, .invalid_input, 'agent request tenant mismatch')
	}
	if !r.capability.is_valid() {
		return errors.new_literal(err_invalid_request, .invalid_input, 'agent request capability must be valid')
	}
}

// is_valid reports whether AgentOutcome is initialized.
pub fn (o &AgentOutcome) is_valid() bool {
	return o.initialized
}

// destroy releases AgentOutcome owned output idempotently under -gc none.
pub fn (mut o AgentOutcome) destroy() {
	if !o.initialized {
		return
	}
	o.initialized = false
	free_run_id(o.run_id)
	o.final_output.destroy()
	if o.has_pending_approval {
		free_approval_request(o.pending_approval)
	}
	o = AgentOutcome{}
}

// new_agent constructs a bounded Agent orchestrator bound to planner.
pub fn new_agent(cfg AgentConfig, planner PlannerRef) !Agent {
	cfg.validate()!
	planner.validate()!
	return Agent{
		initialized: true
		cfg:         cfg
		planner:     PlannerRef{
			self:       planner.self
			plan_fn:    planner.plan_fn
			planner_id: clone_str_owned(planner.planner_id)
		}
	}
}

// is_valid reports whether Agent is initialized.
pub fn (a &Agent) is_valid() bool {
	return a.initialized
}

// run executes the bounded agent loop, verifying session.run_id() == req.run_id, replaying recorded steps
// without repeating side effects, mediating all tool calls through reg + g + cap_reg, and isolating code via sbox.
pub fn (a &Agent) run(mut ctx bctx.Context, req AgentRequest, mut g guard.Guard, mut cap_reg capabilities.CapabilityRegistry, mut reg toolcall.ToolRegistry, mut session runs.RunSession, mut sbox SandboxRunner) !AgentOutcome {
	if !a.is_valid() || !g.is_valid() || !reg.is_valid() || !session.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized agent, guard, registry, or session')
	}
	req.validate()!
	ai.check_ctx(&ctx, err_invalid_context, err_canceled, err_deadline_exceeded)!
	s_rid := session.run_id()
	if s_rid.tenant_id != req.run_id.tenant_id || s_rid.id != req.run_id.id {
		return errors.new_literal(err_run_id_mismatch, .conflict, 'session run_id does not match request run_id')
	}
	mut token_quota := resources.new_quota(a.cfg.token_budget) or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'failed to initialize token quota')
	}
	mut last_tool_result := ai.new_owned_untrusted_bytes([]u8{}, req.prompt.provenance)!
	out := a.run_loop(mut ctx, req, mut g, mut cap_reg, mut reg, mut session, mut sbox,
		mut token_quota, mut last_tool_result) or {
		last_tool_result.destroy()
		return err
	}
	last_tool_result.destroy()
	return out
}

fn (a &Agent) run_loop(mut ctx bctx.Context, req AgentRequest, mut g guard.Guard, mut cap_reg capabilities.CapabilityRegistry, mut reg toolcall.ToolRegistry, mut session runs.RunSession, mut sbox SandboxRunner, mut token_quota resources.Quota, mut last_tool_result ai.UntrustedBytes) !AgentOutcome {
	mut total_usage := ai.TokenUsage{
		cost: resources.unavailable_cost()
	}
	mut steps_executed := 0
	mut tool_calls_executed := 0
	mut replayed_steps := 0
	mut taint := req.prompt.provenance
	mut used_approvals := []bool{len: req.approvals.len, cap: req.approvals.len}
	unsafe { used_approvals.flags.set(.noslices) }
	defer {
		if used_approvals.cap > 0 {
			unsafe { used_approvals.free() }
		}
	}

	for step := 0; step < a.cfg.max_steps; step++ {
		ai.check_ctx(&ctx, err_invalid_context, err_canceled, err_deadline_exceeded)!
		mut prop := a.planner.plan_fn(a.planner.self, &ctx, step, req.prompt, last_tool_result) or {
			code := errors.code_of(err)
			errors.destroy_error(err)
			if code == bctx.err_canceled || code == err_canceled {
				return errors.new_literal(err_canceled, .canceled, 'planner canceled')
			}
			if code == bctx.err_deadline_exceeded || code == err_deadline_exceeded {
				return errors.new_literal(err_deadline_exceeded, .timeout, 'planner deadline exceeded')
			}
			return errors.new_literal(err_planner_failed, .unavailable, 'planner failed')
		}
		prop.validate() or {
			prop.destroy()
			return err
		}
		if prop.provenance.tenant_id != req.run_id.tenant_id {
			prop.destroy()
			return errors.new_literal(err_invalid_proposal, .conflict, 'proposal provenance tenant mismatch')
		}
		taint = ai.combine_provenance(taint, prop.provenance) or {
			prop.destroy()
			errors.destroy_error(err)
			return errors.new_literal(err_invalid_proposal, .conflict, 'failed to combine proposal provenance')
		}
		if prop.usage.total_tokens > 0 {
			acquired := token_quota.try_acquire(prop.usage.total_tokens) or {
				prop.destroy()
				errors.destroy_error(err)
				return errors.new_literal(err_budget_exceeded, .limit_exceeded, 'token quota acquisition failed')
			}
			if !acquired {
				prop.destroy()
				return errors.new_literal(err_budget_exceeded, .limit_exceeded, 'agent token budget exceeded')
			}
		}
		total_usage = total_usage.checked_add(prop.usage) or {
			prop.destroy()
			errors.destroy_error(err)
			return errors.new_literal(err_budget_exceeded, .limit_exceeded, 'agent token usage overflow')
		}

		match prop.kind {
			.stop_budget {
				prop.destroy()
				return errors.new_literal(err_budget_exceeded, .limit_exceeded, 'planner stopped on budget')
			}
			.final_answer {
				if rec := session.lookup_recorded(prop.idempotency_key) {
					if rec.kind != .final_output || rec.status != .succeeded {
						prop.destroy()
						return errors.new_literal(err_invalid_proposal, .invalid_input, 'replayed final_answer step kind or status mismatch')
					}
					taint = ai.combine_provenance(taint, rec.provenance) or {
						prop.destroy()
						errors.destroy_error(err)
						return errors.new_literal(err_invalid_proposal, .conflict, 'failed to combine replayed final_answer provenance')
					}
					recorded_text := rec.payload.bytestr()
					final_out := ai.new_owned_untrusted_text(recorded_text, taint) or {
						free_str_owned(recorded_text)
						prop.destroy()
						return err
					}
					free_str_owned(recorded_text)
					prop.destroy()
					return AgentOutcome{
						run_id:              clone_run_id(req.run_id)
						completed:           true
						stop_reason:         .completed
						steps_executed:      steps_executed + 1
						tool_calls_executed: tool_calls_executed
						replayed_steps:      replayed_steps
						final_output:        final_out
						total_usage:         total_usage
						initialized:         true
					}
				}
				ans_digest := ai.digest_str(prop.answer_text)
				mut ans_bytes := []u8{len: prop.answer_text.len, cap: prop.answer_text.len}
				for i := 0; i < prop.answer_text.len; i++ {
					ans_bytes[i] = prop.answer_text[i]
				}
				_ = session.record_step(&ctx, runs.StepInput{
					idempotency_key: prop.idempotency_key
					kind:            .final_output
					status:          .succeeded
					request_digest:  ans_digest
					payload:         ans_bytes
					error_code:      0
					provenance:      taint
					tokens_used:     prop.usage.total_tokens
					effects_used:    0
				}) or {
					unsafe { ans_bytes.free() }
					prop.destroy()
					return err
				}
				unsafe { ans_bytes.free() }
				final_out := ai.new_owned_untrusted_text(prop.answer_text, taint) or {
					prop.destroy()
					return err
				}
				prop.destroy()
				return AgentOutcome{
					run_id:              clone_run_id(req.run_id)
					completed:           true
					stop_reason:         .completed
					steps_executed:      steps_executed + 1
					tool_calls_executed: tool_calls_executed
					replayed_steps:      replayed_steps
					final_output:        final_out
					total_usage:         total_usage
					initialized:         true
				}
			}
			.request_tool {
				if tool_calls_executed >= a.cfg.max_tool_calls {
					prop.destroy()
					return AgentOutcome{
						run_id:              clone_run_id(req.run_id)
						completed:           false
						stop_reason:         .max_tool_calls
						steps_executed:      steps_executed
						tool_calls_executed: tool_calls_executed
						replayed_steps:      replayed_steps
						total_usage:         total_usage
						initialized:         true
					}
				}
				req_digest := tool_request_digest(prop.tool_name, prop.raw_args)
				if rec := session.lookup_recorded(prop.idempotency_key) {
					if rec.status == .uncertain {
						prop.destroy()
						return errors.new_literal(err_planner_failed, .conflict, 'cannot replay uncertain tool step')
					}
					if rec.kind != .tool_call || !rec.request_digest.equal(req_digest) {
						prop.destroy()
						return errors.new_literal(err_invalid_proposal, .invalid_input, 'replayed tool step kind or request digest mismatch')
					}
					if rec.status != .succeeded && rec.status != .replayed {
						prop.destroy()
						return replayed_tool_failure_error(rec.error_code)
					}
					taint = ai.combine_provenance(taint, rec.provenance) or {
						prop.destroy()
						errors.destroy_error(err)
						return errors.new_literal(err_invalid_proposal, .conflict, 'failed to combine replayed tool provenance')
					}
					next_res := ai.new_owned_untrusted_bytes(rec.payload, rec.provenance) or {
						prop.destroy()
						return err
					}
					last_tool_result.destroy()
					last_tool_result = next_res
					replayed_steps++
					steps_executed++
					prop.destroy()
					continue
				}
				mut matching_approval := ?guard.ApprovalToken(none)
				mut matching_approval_idx := -1
				spec_kind := reg.effect_kind_of(prop.tool_name)
				spec_right := reg.required_right_of(prop.tool_name)
				if sk := spec_kind {
					if sr := spec_right {
						eff_probe := guard.EffectRequest{
							principal:                 req.principal
							action:                    prop.tool_name
							kind:                      sk
							resource_scope:            prop.resource_scope
							destination:               prop.destination
							params_canonical:          prop.raw_args
							input_provenance:          taint
							estimated_cost:            prop.usage.total_tokens
							required_capability_right: sr
						}
						for ap_idx := 0; ap_idx < req.approvals.len; ap_idx++ {
							if used_approvals[ap_idx] {
								continue
							}
							ap := req.approvals[ap_idx]
							if g.is_approval_eligible(ap, eff_probe) {
								matching_approval = ap
								matching_approval_idx = ap_idx
								break
							}
						}
					}
				}
				if matching_approval == none && reg.requires_approval(prop.tool_name) {
					if sk := spec_kind {
						if sr := spec_right {
							mut has_right := true
							cap_reg.check(req.capability, sr, prop.resource_scope) or {
								errors.destroy_error(err)
								has_right = false
							}
							if has_right {
								pending := clone_approval_request(req.principal, prop.tool_name,
									sk, prop.resource_scope, prop.destination, taint.data_class,
									prop.usage.total_tokens, sr, prop.raw_args)
								prop.destroy()
								return AgentOutcome{
									run_id:               clone_run_id(req.run_id)
									completed:            false
									stop_reason:          .approval_required
									steps_executed:       steps_executed
									tool_calls_executed:  tool_calls_executed
									replayed_steps:       replayed_steps
									has_pending_approval: true
									pending_approval:     pending
									total_usage:          total_usage
									initialized:          true
								}
							}
						}
					}
				}
				if matching_approval_idx >= 0 {
					used_approvals[matching_approval_idx] = true
				}
				_ = session.reserve_step(&ctx, prop.idempotency_key, .tool_call, req_digest,
					taint, prop.usage.total_tokens, 1) or {
					prop.destroy()
					return err
				}
				treq := toolcall.ToolRequest{
					call_id:        prop.idempotency_key
					tool_name:      prop.tool_name
					principal:      req.principal
					resource_scope: prop.resource_scope
					destination:    prop.destination
					raw_args:       prop.raw_args
					provenance:     taint
					estimated_cost: prop.usage.total_tokens
				}
				mut receipt := reg.call(mut ctx, treq, mut g, mut cap_reg, req.capability,
					matching_approval) or {
					code := errors.code_of(err)
					if code == toolcall.err_invalid_args
						|| code == toolcall.err_authorization_failed {
						session.finalize_step(&ctx, prop.idempotency_key, .failed, []u8{},
							code) or { errors.destroy_error(err) }
					}
					errors.destroy_error(err)
					prop.destroy()
					if code == toolcall.err_canceled {
						return errors.new_literal(err_canceled, .canceled, 'tool call canceled')
					}
					if code == toolcall.err_deadline_exceeded {
						return errors.new_literal(err_deadline_exceeded, .timeout, 'tool call deadline exceeded')
					}
					return errors.new_literal(err_planner_failed, .conflict, 'tool call failed')
				}
				session.finalize_step(&ctx, prop.idempotency_key, .succeeded, receipt.result_view(),
					0) or {
					receipt.destroy()
					prop.destroy()
					return err
				}
				taint = ai.combine_provenance(taint, receipt.result_bytes.provenance) or {
					receipt.destroy()
					prop.destroy()
					errors.destroy_error(err)
					return errors.new_literal(err_invalid_proposal, .conflict, 'failed to combine tool result provenance')
				}
				next_res := ai.new_owned_untrusted_bytes(receipt.result_view(), receipt.result_bytes.provenance) or {
					receipt.destroy()
					prop.destroy()
					return err
				}
				receipt.destroy()
				last_tool_result.destroy()
				last_tool_result = next_res
				tool_calls_executed++
				steps_executed++
				prop.destroy()
			}
			.request_sandbox_exec {
				if tool_calls_executed >= a.cfg.max_tool_calls {
					prop.destroy()
					return AgentOutcome{
						run_id:              clone_run_id(req.run_id)
						completed:           false
						stop_reason:         .max_tool_calls
						steps_executed:      steps_executed
						tool_calls_executed: tool_calls_executed
						replayed_steps:      replayed_steps
						total_usage:         total_usage
						initialized:         true
					}
				}
				if !sbox.is_valid() {
					prop.destroy()
					return errors.new_literal(err_sandbox_required, .conflict, 'OS-enforced sandbox required for code execution')
				}
				sb_digest := prop.sandbox_manifest.artifact_digest
				if rec := session.lookup_recorded(prop.idempotency_key) {
					if rec.status == .uncertain {
						prop.destroy()
						return errors.new_literal(err_planner_failed, .conflict, 'cannot replay uncertain sandbox step')
					}
					if rec.kind != .tool_call || !rec.request_digest.equal(sb_digest) {
						prop.destroy()
						return errors.new_literal(err_invalid_proposal, .invalid_input, 'replayed sandbox step kind or digest mismatch')
					}
					if rec.status != .succeeded && rec.status != .replayed {
						prop.destroy()
						return replayed_sandbox_failure_error(rec.error_code)
					}
					taint = ai.combine_provenance(taint, rec.provenance) or {
						prop.destroy()
						errors.destroy_error(err)
						return errors.new_literal(err_invalid_proposal, .conflict, 'failed to combine replayed sandbox provenance')
					}
					next_res := ai.new_owned_untrusted_bytes(rec.payload, rec.provenance) or {
						prop.destroy()
						return err
					}
					last_tool_result.destroy()
					last_tool_result = next_res
					replayed_steps++
					steps_executed++
					prop.destroy()
					continue
				}
				scope := if prop.resource_scope != '' { prop.resource_scope } else { '/sandbox' }
				dest := if prop.destination != '' { prop.destination } else { 'local.sandbox' }
				if g.remaining_receipt_capacity() <= 0 {
					prop.destroy()
					return errors.new_literal(err_sandbox_required, .limit_exceeded, 'guard receipt capacity exhausted')
				}
				eff_req := guard.EffectRequest{
					principal:                 req.principal
					action:                    'sandbox_exec'
					kind:                      .code_exec
					resource_scope:            scope
					destination:               dest
					params_canonical:          prop.sandbox_artifact
					input_provenance:          taint
					estimated_cost:            1
					required_capability_right: capabilities.right_exec
				}
				mut matching_approval := ?guard.ApprovalToken(none)
				mut matching_approval_idx := -1
				for ap_idx := 0; ap_idx < req.approvals.len; ap_idx++ {
					if used_approvals[ap_idx] {
						continue
					}
					ap := req.approvals[ap_idx]
					if g.is_approval_eligible(ap, eff_req) {
						matching_approval = ap
						matching_approval_idx = ap_idx
						break
					}
				}
				if matching_approval_idx >= 0 {
					used_approvals[matching_approval_idx] = true
				}
				permit := g.authorize(&ctx, eff_req, mut cap_reg, req.capability, matching_approval) or {
					errors.destroy_error(err)
					prop.destroy()
					return errors.new_literal(err_sandbox_required, .conflict, 'sandbox execution authorization denied')
				}
				g.verify_and_consume_permit(permit, eff_req) or {
					errors.destroy_error(err)
					prop.destroy()
					return errors.new_literal(err_sandbox_required, .conflict, 'sandbox permit verification failed')
				}
				_ = session.reserve_step(&ctx, prop.idempotency_key, .tool_call, sb_digest,
					taint, prop.usage.total_tokens, 1) or {
					if _ := g.record_receipt(permit, false, err_planner_failed, 1) {
					} else {
						errors.destroy_error(err)
					}
					prop.destroy()
					return err
				}
				mut report := sbox.sb.run(mut ctx, prop.sandbox_manifest, prop.sandbox_artifact,
					prop.sandbox_input) or {
					code := errors.code_of(err)
					errors.destroy_error(err)
					om := map_sandbox_run_error(code)
					if code == sandbox.err_invalid_manifest
						|| code == sandbox.err_provider_incapable
						|| code == sandbox.err_hostcall_denied || code == sandbox.err_mount_denied
						|| code == sandbox.err_egress_denied
						|| code == sandbox.err_provider_unavailable
						|| code == sandbox.err_limit_exceeded {
						session.finalize_step(&ctx, prop.idempotency_key, .failed, []u8{},
							om.code) or { errors.destroy_error(err) }
					}
					if _ := g.record_receipt(permit, false, om.code, 1) {
					} else {
						errors.destroy_error(err)
					}
					prop.destroy()
					return errors.new_literal(om.code, om.category, om.msg)
				}
				if !report.enforced_by_os {
					session.finalize_step(&ctx, prop.idempotency_key, .failed, []u8{},
						err_sandbox_required) or { errors.destroy_error(err) }
					if _ := g.record_receipt(permit, false, err_sandbox_required, 1) {
					} else {
						errors.destroy_error(err)
					}
					report.destroy()
					prop.destroy()
					return errors.new_literal(err_sandbox_required, .conflict, 'sandbox execution was not OS-enforced')
				}
				match report.outcome {
					.exited_ok {}
					.exited_error, .killed_timeout, .killed_oom, .killed_fuel, .canceled,
					.provider_fault, .unset {
						om := classify_sandbox_outcome(report.outcome)
						session.finalize_step(&ctx, prop.idempotency_key, .failed, []u8{},
							om.code) or { errors.destroy_error(err) }
						if _ := g.record_receipt(permit, false, om.code, 1) {
						} else {
							errors.destroy_error(err)
						}
						report.destroy()
						prop.destroy()
						return errors.new_literal(om.code, om.category, om.msg)
					}
				}
				sb_prov := ai.ProvenanceTag{
					origin:         .tool_output
					data_class:     taint.data_class
					source_id:      prop.sandbox_manifest.name
					tenant_id:      req.run_id.tenant_id
					content_digest: ai.digest_bytes(report.output)
				}
				session.finalize_step(&ctx, prop.idempotency_key, .succeeded, report.output,
					0) or {
					report.destroy()
					prop.destroy()
					return err
				}
				_ = g.record_receipt(permit, true, 0, 1) or {
					errors.destroy_error(err)
					report.destroy()
					prop.destroy()
					return errors.new_literal(err_sandbox_required, .unavailable, 'failed to record sandbox receipt')
				}
				taint = ai.combine_provenance(taint, sb_prov) or {
					report.destroy()
					prop.destroy()
					errors.destroy_error(err)
					return errors.new_literal(err_invalid_proposal, .conflict, 'failed to combine sandbox provenance')
				}
				next_res := ai.new_owned_untrusted_bytes(report.output, sb_prov) or {
					report.destroy()
					prop.destroy()
					return err
				}
				report.destroy()
				last_tool_result.destroy()
				last_tool_result = next_res
				tool_calls_executed++
				steps_executed++
				prop.destroy()
			}
			.unset {
				prop.destroy()
				return errors.new_literal(err_invalid_proposal, .invalid_input, 'unset proposal kind')
			}
		}
	}
	return AgentOutcome{
		run_id:              clone_run_id(req.run_id)
		completed:           false
		stop_reason:         .max_steps
		steps_executed:      steps_executed
		tool_calls_executed: tool_calls_executed
		replayed_steps:      replayed_steps
		total_usage:         total_usage
		initialized:         true
	}
}

// destroy resets Agent state idempotently under -gc none.
pub fn (mut a Agent) destroy() {
	if !a.initialized {
		return
	}
	a.initialized = false
	free_str_owned(a.planner.planner_id)
	a = Agent{}
}
