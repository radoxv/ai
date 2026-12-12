// Module toolcall implements schema-validated, capability- and approval-gated
// typed tool calling without ambient authority or generic shell string execution.
// Renamed from catalog surface ai.tools to avoid colliding with repository tools/.
module toolcall

import ai
import ai.guard
import base.context as bctx
import base.errors
import codec.json
import codec.schema
import security
import security.capabilities

// Local stable error codes for module ai.toolcall (151100..151199).
pub const err_invalid_config = 151101
pub const err_uninitialized = 151102
pub const err_invalid_spec = 151103
pub const err_shell_forbidden = 151104
pub const err_duplicate_tool = 151105
pub const err_not_found = 151106
pub const err_invalid_args = 151107
pub const err_invalid_result = 151108
pub const err_limit_exceeded = 151109
pub const err_handler_failed = 151110
pub const err_authorization_failed = 151111
pub const err_invalid_context = 151112
pub const err_canceled = 151113
pub const err_deadline_exceeded = 151114
pub const err_not_implemented = 151199

// ToolHandlerFn executes a typed tool with schema-validated JSON args and writes JSON result into dst.
pub type ToolHandlerFn = fn (self voidptr, mut ctx bctx.Context, args &json.JsonDocument, mut dst []u8) !int

// ToolSpec defines a typed tool's schemas, required capability right, approval rule, and handler.
pub struct ToolSpec {
pub:
	name              string
	version           string
	args_schema       &schema.Schema = unsafe { nil }
	result_schema     &schema.Schema = unsafe { nil }
	effect_kind       guard.EffectKind
	required_right    u32
	requires_approval bool
	max_arg_bytes     u64
	max_result_bytes  u64
	handler           ToolHandlerFn = unsafe { nil }
	self              voidptr       = unsafe { nil }
}

// ToolRequest carries untrusted JSON arguments, canonical resource scope, destination, and principal.
pub struct ToolRequest {
pub:
	call_id        string
	tool_name      string
	principal      security.Principal
	resource_scope string
	destination    string
	raw_args       []u8
	provenance     ai.ProvenanceTag
	estimated_cost u64
}

// ToolReceipt records the real execution outcome and untrusted output payload of a tool call.
pub struct ToolReceipt {
pub:
	call_id      string
	tool_name    string
	permit_id    u64
	succeeded    bool
	error_code   int
	cost_used    u64
	result_bytes ai.UntrustedBytes
mut:
	initialized bool
}

// ToolRegistryConfig configures maximum registered tools and JSON parser ceilings.
pub struct ToolRegistryConfig {
pub:
	max_tools   int
	json_limits json.JsonLimits
}

// ToolRegistry stores registered ToolSpecs and mediates validated, guarded invocations.
pub struct ToolRegistry {
mut:
	initialized bool
	cfg         ToolRegistryConfig
	specs       []ToolSpec
}

// allows_raw_shell_strings reports false: generic shell execution is strictly forbidden.
pub fn allows_raw_shell_strings() bool {
	return false
}

// validate checks ToolSpec schemas, effect kind, rights, byte limits, and rejects shell tools.
pub fn (s ToolSpec) validate() ! {
	_ = s
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// validate checks ToolRequest identifiers, principal, destination, provenance, and args.
pub fn (r ToolRequest) validate() ! {
	_ = r
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// is_valid reports whether ToolReceipt is initialized.
pub fn (r &ToolReceipt) is_valid() bool {
	return r.initialized
}

// result_view returns a read-only view of the untrusted tool response bytes.
pub fn (r &ToolReceipt) result_view() []u8 {
	return r.result_bytes.data
}

// destroy releases ToolReceipt owned buffers idempotently under -gc none.
pub fn (mut r ToolReceipt) destroy() {
	if !r.initialized {
		return
	}
	r.initialized = false
	r.result_bytes.destroy()
}

// validate checks ToolRegistryConfig bounds and JsonLimits.
pub fn (c ToolRegistryConfig) validate() ! {
	_ = c
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// new_registry constructs an empty bounded ToolRegistry.
pub fn new_registry(cfg ToolRegistryConfig) !ToolRegistry {
	_ = cfg
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// is_valid reports whether ToolRegistry is initialized.
pub fn (r &ToolRegistry) is_valid() bool {
	return r.initialized
}

// len returns the number of registered tools.
pub fn (r &ToolRegistry) len() int {
	return r.specs.len
}

// contains reports whether a tool named name is registered.
pub fn (r &ToolRegistry) contains(name string) bool {
	_ = r
	_ = name
	return false
}

// register validates spec (rejecting shell tools and duplicates) and stores it atomically.
pub fn (mut r ToolRegistry) register(spec ToolSpec) ! {
	_ = r
	_ = spec
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// call validates args against args_schema, authorizes via g + cap_reg + cap_tok + approval, runs handler,
// validates output against result_schema, and returns an untrusted ToolReceipt.
pub fn (r &ToolRegistry) call(mut ctx bctx.Context, req ToolRequest, mut g guard.Guard, mut cap_reg capabilities.CapabilityRegistry, cap_tok capabilities.CapabilityToken, approval ?guard.ApprovalToken) !ToolReceipt {
	_ = r
	_ = ctx
	_ = req
	_ = g
	_ = cap_reg
	_ = cap_tok
	_ = approval
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// destroy releases ToolRegistry tables idempotently under -gc none.
pub fn (mut r ToolRegistry) destroy() {
	if !r.initialized {
		return
	}
	r.initialized = false
	r.specs = []ToolSpec{}
}
