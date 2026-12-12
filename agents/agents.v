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
	_ = spec
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// validate verifies ModelProposal action kind, untrusted provenance, and required fields.
pub fn (p ModelProposal) validate() ! {
	_ = p
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// destroy releases owned ModelProposal allocations idempotently under -gc none.
pub fn (mut p ModelProposal) destroy() {
	if !p.owned {
		return
	}
	p.owned = false
	p = ModelProposal{}
}

// no_sandbox returns an uninitialized SandboxRunner that fails closed if code execution is proposed.
pub fn no_sandbox() SandboxRunner {
	return SandboxRunner{}
}

// new_enforced_sandbox_runner constructs a SandboxRunner strictly enforcing .os_enforced_required (rejects .test_mock_only).
pub fn new_enforced_sandbox_runner(cfg sandbox.SandboxConfig, provider sandbox.IsolationProviderRef) !SandboxRunner {
	_ = cfg
	_ = provider
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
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
	_ = p
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// validate checks AgentConfig ceilings, token budget, and clock.
pub fn (c AgentConfig) validate() ! {
	_ = c
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// validate checks AgentRequest run_id, principal, untrusted prompt, and capability token.
pub fn (r AgentRequest) validate() ! {
	_ = r
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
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
	o.final_output.destroy()
}

// new_agent constructs a bounded Agent orchestrator bound to planner.
pub fn new_agent(cfg AgentConfig, planner PlannerRef) !Agent {
	_ = cfg
	_ = planner
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// is_valid reports whether Agent is initialized.
pub fn (a &Agent) is_valid() bool {
	return a.initialized
}

// run executes the bounded agent loop, verifying session.run_id() == req.run_id, replaying recorded steps
// without repeating side effects, mediating all tool calls through reg + g + cap_reg, and isolating code via sbox.
pub fn (a &Agent) run(mut ctx bctx.Context, req AgentRequest, mut g guard.Guard, mut cap_reg capabilities.CapabilityRegistry, mut reg toolcall.ToolRegistry, mut session runs.RunSession, mut sbox SandboxRunner) !AgentOutcome {
	_ = a
	_ = ctx
	_ = req
	_ = g
	_ = cap_reg
	_ = reg
	_ = session
	_ = sbox
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// destroy resets Agent state idempotently under -gc none.
pub fn (mut a Agent) destroy() {
	a.initialized = false
}
