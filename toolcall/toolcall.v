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

@[inline]
fn ascii_lower(b u8) u8 {
	if b >= `A` && b <= `Z` {
		return b + 32
	}
	return b
}

fn ascii_eq_ignore_case(a string, b string) bool {
	if a.len != b.len {
		return false
	}
	for i := 0; i < a.len; i++ {
		if ascii_lower(a[i]) != ascii_lower(b[i]) {
			return false
		}
	}
	return true
}

fn ascii_contains_ignore_case(haystack string, needle string) bool {
	if needle == '' {
		return true
	}
	if haystack.len < needle.len {
		return false
	}
	limit := haystack.len - needle.len
	for i := 0; i <= limit; i++ {
		mut matched := true
		for j := 0; j < needle.len; j++ {
			if ascii_lower(haystack[i + j]) != ascii_lower(needle[j]) {
				matched = false
				break
			}
		}
		if matched {
			return true
		}
	}
	return false
}

fn is_forbidden_shell_name(name string) bool {
	if ascii_eq_ignore_case(name, 'sh')
		|| ascii_eq_ignore_case(name, 'bash')
		|| ascii_eq_ignore_case(name, 'zsh')
		|| ascii_eq_ignore_case(name, 'dash')
		|| ascii_eq_ignore_case(name, 'fish')
		|| ascii_eq_ignore_case(name, 'cmd')
		|| ascii_eq_ignore_case(name, 'cmd.exe')
		|| ascii_eq_ignore_case(name, 'powershell')
		|| ascii_eq_ignore_case(name, 'pwsh')
		|| ascii_eq_ignore_case(name, 'exec_shell')
		|| ascii_eq_ignore_case(name, 'run_shell')
		|| ascii_eq_ignore_case(name, 'shell')
		|| ascii_eq_ignore_case(name, 'system') {
		return true
	}
	return ascii_contains_ignore_case(name, 'shell_exec')
}

fn has_forbidden_shell_field(s &schema.Schema) bool {
	count := s.field_count()
	for i := 0; i < count; i++ {
		fv := s.field_at(i) or {
			errors.destroy_error(err)
			continue
		}
		if ascii_eq_ignore_case(fv.name, 'shell_cmd')
			|| ascii_eq_ignore_case(fv.name, 'raw_shell')
			|| ascii_eq_ignore_case(fv.name, 'shell_command') {
			return true
		}
	}
	return false
}

// validate checks ToolSpec schemas, effect kind, rights, byte limits, and rejects shell tools.
pub fn (s ToolSpec) validate() ! {
	if !ai.is_safe_id(s.name) {
		return errors.new_literal(err_invalid_spec, .invalid_input, 'tool name must be a safe identifier')
	}
	if is_forbidden_shell_name(s.name) {
		return errors.new_literal(err_shell_forbidden, .conflict, 'raw shell execution tools are forbidden')
	}
	if !ai.is_safe_id(s.version) {
		return errors.new_literal(err_invalid_spec, .invalid_input, 'tool version must be a safe identifier')
	}
	if s.args_schema == unsafe { nil } || !s.args_schema.is_valid() {
		return errors.new_literal(err_invalid_spec, .invalid_input, 'tool args_schema must be valid')
	}
	if has_forbidden_shell_field(s.args_schema) {
		return errors.new_literal(err_shell_forbidden, .conflict, 'raw shell argument fields are forbidden')
	}
	if s.result_schema == unsafe { nil } || !s.result_schema.is_valid() {
		return errors.new_literal(err_invalid_spec, .invalid_input, 'tool result_schema must be valid')
	}
	if s.effect_kind == .unset {
		return errors.new_literal(err_invalid_spec, .invalid_input, 'tool effect_kind must not be unset')
	}
	if s.required_right == 0 || (s.required_right & ~capabilities.right_all_valid) != 0 {
		return errors.new_literal(err_invalid_spec, .invalid_input, 'tool required_right must be valid and non-zero')
	}
	if s.max_arg_bytes == 0 || s.max_result_bytes == 0 {
		return errors.new_literal(err_invalid_spec, .invalid_input, 'tool max_arg_bytes and max_result_bytes must be positive')
	}
	if s.handler == unsafe { nil } {
		return errors.new_literal(err_invalid_spec, .invalid_input, 'tool handler must not be nil')
	}
}

// validate checks ToolRequest identifiers, principal, destination, provenance, and args.
pub fn (r ToolRequest) validate() ! {
	if !ai.is_safe_id(r.call_id) || !ai.is_safe_id(r.tool_name) {
		return errors.new_literal(err_invalid_args, .invalid_input, 'tool request call_id and tool_name must be safe identifiers')
	}
	r.principal.validate() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_args, .invalid_input, 'tool request principal invalid')
	}
	if r.resource_scope == '' || r.destination == '' {
		return errors.new_literal(err_invalid_args, .invalid_input, 'tool request resource_scope and destination must not be empty')
	}
	r.provenance.validate() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_args, .invalid_input, 'tool request provenance invalid')
	}
	if r.raw_args.len == 0 {
		return errors.new_literal(err_invalid_args, .invalid_input, 'tool request raw_args must not be empty')
	}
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
	if r.call_id != '' {
		unsafe { r.call_id.free() }
	}
	if r.tool_name != '' {
		unsafe { r.tool_name.free() }
	}
	r.result_bytes.destroy()
	r = ToolReceipt{}
}

// validate checks ToolRegistryConfig bounds and JsonLimits.
pub fn (c ToolRegistryConfig) validate() ! {
	if c.max_tools <= 0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'max_tools must be positive')
	}
	c.json_limits.validate() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid json_limits in tool registry config')
	}
}

// new_registry constructs an empty bounded ToolRegistry.
pub fn new_registry(cfg ToolRegistryConfig) !ToolRegistry {
	cfg.validate()!
	mut specs := []ToolSpec{cap: cfg.max_tools}
	unsafe { specs.flags.set(.noslices) }
	return ToolRegistry{
		initialized: true
		cfg:         cfg
		specs:       specs
	}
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
	if !r.is_valid() {
		return false
	}
	for s in r.specs {
		if s.name == name {
			return true
		}
	}
	return false
}

// requires_approval reports whether a registered tool named name requires operational approval.
pub fn (r &ToolRegistry) requires_approval(name string) bool {
	if !r.is_valid() {
		return false
	}
	for s in r.specs {
		if s.name == name {
			return s.requires_approval
		}
	}
	return false
}

// effect_kind_of returns the declared guard.EffectKind for a registered tool, or none if absent.
pub fn (r &ToolRegistry) effect_kind_of(name string) ?guard.EffectKind {
	if !r.is_valid() {
		return none
	}
	for s in r.specs {
		if s.name == name {
			return s.effect_kind
		}
	}
	return none
}

// required_right_of returns the declared capability right mask for a registered tool, or none if absent.
pub fn (r &ToolRegistry) required_right_of(name string) ?u32 {
	if !r.is_valid() {
		return none
	}
	for s in r.specs {
		if s.name == name {
			return s.required_right
		}
	}
	return none
}

// register validates spec (rejecting shell tools and duplicates) and stores it atomically.
pub fn (mut r ToolRegistry) register(spec ToolSpec) ! {
	if !r.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized tool registry')
	}
	spec.validate()!
	if r.contains(spec.name) {
		return errors.new_literal(err_duplicate_tool, .conflict, 'duplicate tool name')
	}
	if r.specs.len >= r.cfg.max_tools {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'tool registry capacity exceeded')
	}
	r.specs << ToolSpec{
		name:              spec.name.clone()
		version:           spec.version.clone()
		args_schema:       spec.args_schema
		result_schema:     spec.result_schema
		effect_kind:       spec.effect_kind
		required_right:    spec.required_right
		requires_approval: spec.requires_approval
		max_arg_bytes:     spec.max_arg_bytes
		max_result_bytes:  spec.max_result_bytes
		handler:           spec.handler
		self:              spec.self
	}
}

// call validates args against args_schema, authorizes via g + cap_reg + cap_tok + approval, runs handler,
// validates output against result_schema, and returns an untrusted ToolReceipt.
pub fn (r &ToolRegistry) call(mut ctx bctx.Context, req ToolRequest, mut g guard.Guard, mut cap_reg capabilities.CapabilityRegistry, cap_tok capabilities.CapabilityToken, approval ?guard.ApprovalToken) !ToolReceipt {
	if !r.is_valid() || !g.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized tool registry or guard')
	}
	ai.check_ctx(&ctx, err_invalid_context, err_canceled, err_deadline_exceeded)!
	req.validate()!
	mut found_idx := -1
	for i := 0; i < r.specs.len; i++ {
		if r.specs[i].name == req.tool_name {
			found_idx = i
			break
		}
	}
	if found_idx < 0 {
		return errors.new_literal(err_not_found, .not_found, 'tool not found')
	}
	spec := r.specs[found_idx]
	if u64(req.raw_args.len) > spec.max_arg_bytes {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'tool arguments exceed max_arg_bytes')
	}
	mut args_doc := json.parse(req.raw_args, r.cfg.json_limits, .reject) or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_args, .invalid_input, 'tool argument json parse failed')
	}
	defer {
		args_doc.destroy()
	}
	json.validate_against_schema(&args_doc, spec.args_schema, .reject) or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_args, .invalid_input, 'tool arguments failed schema validation')
	}
	if spec.requires_approval && approval == none {
		return errors.new_literal(err_authorization_failed, .conflict, 'tool requires operational approval')
	}
	if g.remaining_receipt_capacity() <= 0 {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'guard receipt capacity exhausted')
	}
	eff_req := guard.EffectRequest{
		principal:                 req.principal
		action:                    spec.name
		kind:                      spec.effect_kind
		resource_scope:            req.resource_scope
		destination:               req.destination
		params_canonical:          req.raw_args
		input_provenance:          req.provenance
		estimated_cost:            req.estimated_cost
		required_capability_right: spec.required_right
	}
	permit := g.authorize(&ctx, eff_req, mut cap_reg, cap_tok, approval) or {
		errors.destroy_error(err)
		return errors.new_literal(err_authorization_failed, .conflict, 'tool authorization denied')
	}
	g.verify_and_consume_permit(permit, eff_req) or {
		errors.destroy_error(err)
		return errors.new_literal(err_authorization_failed, .conflict, 'tool permit verification failed')
	}
	if spec.max_result_bytes > u64(max_int) {
		if _ := g.record_receipt(permit, false, err_limit_exceeded, req.estimated_cost) {
		} else {
			errors.destroy_error(err)
		}
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'max_result_bytes exceeds platform limit')
	}
	mut out_buf := []u8{len: int(spec.max_result_bytes), cap: int(spec.max_result_bytes)}
	defer {
		unsafe { out_buf.free() }
	}
	written := spec.handler(spec.self, mut ctx, &args_doc, mut out_buf) or {
		errors.destroy_error(err)
		if _ := g.record_receipt(permit, false, err_handler_failed, req.estimated_cost) {
		} else {
			errors.destroy_error(err)
		}
		return errors.new_literal(err_handler_failed, .unavailable, 'tool handler failed')
	}
	if written <= 0 || written > out_buf.len {
		if _ := g.record_receipt(permit, false, err_invalid_result, req.estimated_cost) {
		} else {
			errors.destroy_error(err)
		}
		return errors.new_literal(err_invalid_result, .corrupt, 'tool handler returned invalid byte count')
	}
	mut untrusted_res := g.validate_tool_result(out_buf[..written], spec.result_schema, r.cfg.json_limits,
		spec.name, req.principal.tenant_id, req.provenance.data_class) or {
		errors.destroy_error(err)
		if _ := g.record_receipt(permit, false, err_invalid_result, req.estimated_cost) {
		} else {
			errors.destroy_error(err)
		}
		return errors.new_literal(err_invalid_result, .corrupt, 'tool result failed schema validation')
	}
	_ = g.record_receipt(permit, true, 0, req.estimated_cost) or {
		errors.destroy_error(err)
		untrusted_res.destroy()
		return errors.new_literal(err_handler_failed, .unavailable, 'failed to record tool receipt')
	}
	return ToolReceipt{
		call_id:      req.call_id.clone()
		tool_name:    spec.name.clone()
		permit_id:    permit.permit_id()
		succeeded:    true
		error_code:   0
		cost_used:    req.estimated_cost
		result_bytes: untrusted_res
		initialized:  true
	}
}

// destroy releases ToolRegistry tables idempotently under -gc none.
pub fn (mut r ToolRegistry) destroy() {
	if !r.initialized {
		return
	}
	r.initialized = false
	for s in r.specs {
		if s.name != '' {
			unsafe { s.name.free() }
		}
		if s.version != '' {
			unsafe { s.version.free() }
		}
	}
	if r.specs.cap > 0 {
		unsafe { r.specs.free() }
	}
	r.specs = []ToolSpec{}
}
