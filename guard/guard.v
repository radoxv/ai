// Module guard enforces out-of-model data/control separation, default-deny
// egress filtering, parameter-bound human approvals, immediate permit
// revocation, resource budgeting, and redacted hash-chained receipts.
module guard

import ai
import base.context as bctx
import base.errors
import base.resources
import codec.json
import codec.schema
import inspect
import observe
import security
import security.capabilities
import security.primitives
import sync

// Local stable error codes for module ai.guard (150400..150499).
pub const err_invalid_config = 150401
pub const err_uninitialized = 150402
pub const err_invalid_input = 150403
pub const err_capability_denied = 150404
pub const err_approval_required = 150405
pub const err_approval_invalid = 150406
pub const err_approval_replayed = 150407
pub const err_approval_expired = 150408
pub const err_egress_denied = 150409
pub const err_permit_revoked = 150410
pub const err_permit_mismatch = 150411
pub const err_permit_expired = 150412
pub const err_budget_exceeded = 150413
pub const err_limit_exceeded = 150414
pub const err_untrusted_authority = 150415
pub const err_result_invalid = 150416
pub const err_invalid_context = 150417
pub const err_canceled = 150418
pub const err_deadline_exceeded = 150419
pub const err_not_implemented = 150499

// EffectKind classifies the external or state-mutating effect requested by an action.
// Zero value .unset fails closed.
pub enum EffectKind {
	unset
	read_data
	write_data
	network_egress
	tool_invoke
	code_exec
	proposal_only
}

// EffectRequest describes a concrete requested effect with canonical parameters, resource scope, and provenance.
pub struct EffectRequest {
pub:
	principal                 security.Principal
	action                    string
	kind                      EffectKind
	resource_scope            string
	destination               string
	params_canonical          []u8
	input_provenance          ai.ProvenanceTag
	estimated_cost            u64
	required_capability_right u32
}

// TlsMode selects whether outbound egress requires TLS. Zero value .unset fails closed.
pub enum TlsMode {
	unset
	required
	allow_plaintext_local
}

// ApprovalMode selects whether human operational approval is required for an effect class.
// Zero value .unset fails closed.
pub enum ApprovalMode {
	unset
	required
	not_required
}

// EgressRule allows outbound transfer to a specific host up to allowed_max_class.
pub struct EgressRule {
pub:
	host_pattern      string
	allowed_max_class ai.DataClass
	tls_mode          TlsMode
}

// EgressPolicy enforces default-deny outbound destination allowlisting and data classification.
pub struct EgressPolicy {
pub:
	default_deny      bool
	rules             []EgressRule
	max_payload_bytes u64
}

// ApprovalRequest captures the exact authorized effect envelope and TTL for human approval.
pub struct ApprovalRequest {
pub:
	principal                 security.Principal
	action                    string
	kind                      EffectKind
	resource_scope            string
	destination               string
	data_class                ai.DataClass
	estimated_cost            u64
	required_capability_right u32
	params_canonical          []u8
	ttl_ns                    u64
}

// ApprovalIssuerConfig configures a separate authenticated human-approval issuer bound to one tenant and guard ID.
pub struct ApprovalIssuerConfig {
pub:
	issuer_id     string
	tenant_id     string
	max_approvals int
	clock         observe.ClockRef
}

// ApprovalIssuer mints non-replayable operational ApprovalTokens separately from execution callers.
pub struct ApprovalIssuer {
mut:
	initialized   bool
	issuer_id     string
	tenant_id     string
	guard_id      u64
	max_approvals int
	next_id       u64
	clock         observe.ClockRef
}

// ApprovalToken is a single-use, non-replayable operational approval bound to the full canonical effect digest.
// It is NOT a DRIFT behavioural approval or release seal.
pub struct ApprovalToken {
pub:
	approval_id   u64
	guard_id      u64
	issuer_id     string
	subject       string
	tenant_id     string
	action        string
	effect_digest inspect.Digest
	expires_at_ns u64
mut:
	initialized bool
}

// Permit is a revocable authorization token bound to guard_id and the full canonical effect digest.
pub struct Permit {
pub:
	id            u64
	guard_id      u64
	subject       string
	tenant_id     string
	action        string
	effect_digest inspect.Digest
	expires_at_ns u64
mut:
	initialized bool
}

// Receipt records one observed execution outcome per consumed Permit with stable correlation ID.
pub struct Receipt {
pub:
	receipt_id  u64
	permit_id   u64
	guard_id    u64
	action      string
	tenant_id   string
	succeeded   bool
	error_code  int
	cost_used   u64
	recorded_ns u64
mut:
	initialized bool
}

// GuardConfig configures tenant-bound out-of-model guardrail limits, egress policy, audit config, and budgets.
pub struct GuardConfig {
pub:
	tenant_id       string
	max_permits     int
	max_approvals   int
	max_receipts    int
	permit_ttl_ns   u64
	write_approval  ApprovalMode
	egress_approval ApprovalMode
	egress_policy   EgressPolicy
	audit_cfg       security.AuditConfig
	token_budget    resources.Limit
	effect_budget   resources.Limit
	clock           observe.ClockRef
}

struct ApprovalRecord {
mut:
	token    ApprovalToken
	consumed bool
}

struct PermitRecord {
mut:
	permit    Permit
	consumed  bool
	revoked   bool
	receipted bool
}

// Guard enforces tenant-bound runtime authority, data/control separation, egress, approvals, and budgets.
pub struct Guard {
mut:
	initialized  bool
	guard_id     u64
	mtx          &sync.Mutex = unsafe { nil }
	cfg          GuardConfig
	audit_log    security.AuditLog
	token_quota  resources.Quota
	effect_quota resources.Quota
	next_id      u64
	approvals    []ApprovalRecord
	permits      []PermitRecord
	receipts     []Receipt
}

fn clone_str_owned(s string) string {
	return if s == '' { '' } else { s.clone() }
}

fn free_str_owned(s string) {
	if s != '' {
		unsafe { s.free() }
	}
}

fn is_valid_hostname_slice(s string, start int, end int) bool {
	host_len := end - start
	if host_len <= 0 || host_len > 253 {
		return false
	}
	if s[start] == `.` || s[end - 1] == `.` {
		return false
	}
	for i := start; i < end; i++ {
		b := s[i]
		is_valid := (b >= `A` && b <= `Z`) || (b >= `a` && b <= `z`)
			|| (b >= `0` && b <= `9`) || b == `.` || b == `-`
		if !is_valid {
			return false
		}
		if b == `.` && i > start && s[i - 1] == `.` {
			return false
		}
	}
	return true
}

fn extract_host_bounds(s string) (int, int, bool) {
	if s == '' || s.len > 253 {
		return 0, 0, false
	}
	start := if s.starts_with('https://') {
		8
	} else if s.starts_with('http://') {
		7
	} else {
		0
	}
	mut host_end := s.len
	for i := start; i < s.len; i++ {
		if s[i] == `:` {
			host_end = i
			if i + 1 >= s.len {
				return 0, 0, false
			}
			for j := i + 1; j < s.len; j++ {
				if s[j] < `0` || s[j] > `9` {
					return 0, 0, false
				}
			}
			break
		}
	}
	if !is_valid_hostname_slice(s, start, host_end) {
		return 0, 0, false
	}
	return start, host_end, true
}

fn is_safe_destination(s string) bool {
	_, _, ok := extract_host_bounds(s)
	return ok
}

fn is_safe_host_pattern(pattern string) bool {
	if pattern.starts_with('*.') {
		return pattern.len > 2 && pattern.len <= 255
			&& is_valid_hostname_slice(pattern, 2, pattern.len)
	}
	start, host_end, ok := extract_host_bounds(pattern)
	return ok && start == 0 && host_end == pattern.len
}

fn append_u32_le(mut buf []u8, v u32) {
	buf << u8(v & 0xff)
	buf << u8((v >> 8) & 0xff)
	buf << u8((v >> 16) & 0xff)
	buf << u8((v >> 24) & 0xff)
}

fn append_u64_le(mut buf []u8, v u64) {
	buf << u8(v & 0xff)
	buf << u8((v >> 8) & 0xff)
	buf << u8((v >> 16) & 0xff)
	buf << u8((v >> 24) & 0xff)
	buf << u8((v >> 32) & 0xff)
	buf << u8((v >> 40) & 0xff)
	buf << u8((v >> 48) & 0xff)
	buf << u8((v >> 56) & 0xff)
}

fn append_len_prefixed_str(mut buf []u8, s string) {
	append_u32_le(mut buf, u32(s.len))
	for i := 0; i < s.len; i++ {
		buf << s[i]
	}
}

fn append_len_prefixed_bytes(mut buf []u8, b []u8) {
	append_u32_le(mut buf, u32(b.len))
	for i := 0; i < b.len; i++ {
		buf << b[i]
	}
}

fn compute_effect_digest(principal security.Principal, action string, kind EffectKind, resource_scope string, destination string, data_class ai.DataClass, estimated_cost u64, required_right u32, params_canonical []u8) inspect.Digest {
	total := 4 + principal.subject.len + 4 + principal.issuer.len + 4 + principal.tenant_id.len + 4 +
		action.len + 4 + 4 + resource_scope.len + 4 + destination.len + 4 + 8 + 4 + 4 +
		params_canonical.len
	mut buf := []u8{cap: total}
	unsafe { buf.flags.set(.noslices) }
	defer {
		unsafe { buf.free() }
	}
	append_len_prefixed_str(mut buf, principal.subject)
	append_len_prefixed_str(mut buf, principal.issuer)
	append_len_prefixed_str(mut buf, principal.tenant_id)
	append_len_prefixed_str(mut buf, action)
	append_u32_le(mut buf, u32(kind))
	append_len_prefixed_str(mut buf, resource_scope)
	append_len_prefixed_str(mut buf, destination)
	append_u32_le(mut buf, u32(data_class))
	append_u64_le(mut buf, estimated_cost)
	append_u32_le(mut buf, required_right)
	append_len_prefixed_bytes(mut buf, params_canonical)
	return primitives.sha256(buf)
}

fn match_host_pattern(pattern string, destination string) bool {
	h_start, h_end, ok := extract_host_bounds(destination)
	if !ok {
		return false
	}
	host_len := h_end - h_start
	if pattern.starts_with('*.') {
		if pattern.len <= 2 || !is_valid_hostname_slice(pattern, 2, pattern.len) {
			return false
		}
		suffix_len := pattern.len - 2
		if host_len <= suffix_len {
			return false
		}
		if destination[h_end - suffix_len - 1] != `.` {
			return false
		}
		for i := 0; i < suffix_len; i++ {
			if destination[h_end - suffix_len + i] != pattern[2 + i] {
				return false
			}
		}
		return true
	}
	if host_len != pattern.len {
		return false
	}
	for i := 0; i < host_len; i++ {
		if destination[h_start + i] != pattern[i] {
			return false
		}
	}
	return true
}

// is_drift_approval reports false: operational AI approvals are distinct from DRIFT approvals.
pub fn is_drift_approval() bool {
	return false
}

// enforces_in_model_alignment reports false: enforcement lives strictly outside the model.
pub fn enforces_in_model_alignment() bool {
	return false
}

// validate verifies EffectRequest principal, action, kind, destination, provenance, and right.
pub fn (r EffectRequest) validate() ! {
	r.principal.validate() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_input, .invalid_input, 'invalid effect request principal')
	}
	if !ai.is_safe_id(r.action) || r.kind == .unset || !security.is_canonical_path(r.resource_scope)
		|| !is_safe_destination(r.destination) {
		return errors.new_literal(err_invalid_input, .invalid_input, 'invalid effect request fields')
	}
	r.input_provenance.validate() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_input, .invalid_input, 'invalid effect request provenance')
	}
	if r.input_provenance.tenant_id != r.principal.tenant_id {
		return errors.new_literal(err_invalid_input, .invalid_input, 'effect request provenance tenant mismatch')
	}
	if r.required_capability_right == 0
		|| (r.required_capability_right & ~capabilities.right_all_valid) != 0 {
		return errors.new_literal(err_invalid_input, .invalid_input, 'invalid required capability right')
	}
}

// validate verifies EgressRule host pattern and data classification ceiling.
pub fn (r EgressRule) validate() ! {
	if !is_safe_host_pattern(r.host_pattern) || r.allowed_max_class == .unset
		|| r.tls_mode == .unset {
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid egress rule')
	}
}

// validate verifies that EgressPolicy enforces default_deny == true and valid rules.
pub fn (p EgressPolicy) validate() ! {
	if !p.default_deny || p.max_payload_bytes == 0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'egress policy must enforce default_deny and positive max_payload_bytes')
	}
	for rule in p.rules {
		rule.validate()!
	}
}

// validate verifies ApprovalRequest fields and positive TTL.
pub fn (r ApprovalRequest) validate() ! {
	r.principal.validate() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_input, .invalid_input, 'invalid approval request principal')
	}
	if !ai.is_safe_id(r.action) || r.kind == .unset || !security.is_canonical_path(r.resource_scope)
		|| !is_safe_destination(r.destination) || r.data_class == .unset || r.ttl_ns == 0 {
		return errors.new_literal(err_invalid_input, .invalid_input, 'invalid approval request fields')
	}
	if r.required_capability_right == 0
		|| (r.required_capability_right & ~capabilities.right_all_valid) != 0 {
		return errors.new_literal(err_invalid_input, .invalid_input, 'invalid approval request capability right')
	}
}

// validate verifies ApprovalIssuerConfig identifiers, capacity, and clock.
pub fn (c ApprovalIssuerConfig) validate() ! {
	if !ai.is_safe_id(c.issuer_id) || !ai.is_safe_id(c.tenant_id) || c.max_approvals <= 0
		|| !c.clock.is_valid() {
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid approval issuer config')
	}
}

// new_approval_issuer constructs an operational ApprovalIssuer bound to target_guard_id.
pub fn new_approval_issuer(cfg ApprovalIssuerConfig, target_guard_id u64) !ApprovalIssuer {
	cfg.validate()!
	if target_guard_id == 0 {
		return errors.new_literal(err_invalid_input, .invalid_input, 'target_guard_id must be nonzero')
	}
	return ApprovalIssuer{
		initialized:   true
		issuer_id:     cfg.issuer_id
		tenant_id:     cfg.tenant_id
		guard_id:      target_guard_id
		max_approvals: cfg.max_approvals
		next_id:       1
		clock:         cfg.clock
	}
}

// issue mints a single-use ApprovalToken bound to the full canonical effect digest.
// Note: ApprovalToken borrows subject/action string views from req until registered via
// Guard.register_approval (which deep-clones them); callers must register the token before
// destroying an owned ApprovalRequest (such as AgentOutcome.pending_approval).
pub fn (mut i ApprovalIssuer) issue(req ApprovalRequest) !ApprovalToken {
	if !i.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized approval issuer')
	}
	req.validate()!
	if req.principal.tenant_id != i.tenant_id {
		return errors.new_literal(err_approval_invalid, .conflict, 'approval request tenant mismatch')
	}
	if i.next_id - 1 >= u64(i.max_approvals) {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'approval issuer capacity exceeded')
	}
	digest := compute_effect_digest(req.principal, req.action, req.kind, req.resource_scope,
		req.destination, req.data_class, req.estimated_cost, req.required_capability_right,
		req.params_canonical)
	now_ns := i.clock.now_mono_ns() or {
		errors.destroy_error(err)
		return errors.new_literal(err_uninitialized, .unavailable, 'approval issuer clock failed')
	}
	if max_u64 - now_ns < req.ttl_ns {
		return errors.new_literal(err_invalid_input, .invalid_input, 'approval ttl overflow')
	}
	aid := i.next_id
	i.next_id++
	return ApprovalToken{
		approval_id:   aid
		guard_id:      i.guard_id
		issuer_id:     i.issuer_id
		subject:       req.principal.subject
		tenant_id:     i.tenant_id
		action:        req.action
		effect_digest: digest
		expires_at_ns: now_ns + req.ttl_ns
		initialized:   true
	}
}

// is_valid reports whether ApprovalToken is initialized with a valid effect digest.
pub fn (t ApprovalToken) is_valid() bool {
	return t.initialized && t.approval_id > 0 && t.guard_id > 0 && t.effect_digest.is_valid()
}

// matches_effect reports whether ApprovalToken's canonical effect digest matches req.
// Note: this checks digest binding only, not registration, consumption, or expiry; use
// Guard.is_approval_eligible to check full usability against a Guard instance.
pub fn (t ApprovalToken) matches_effect(req EffectRequest) bool {
	if !t.is_valid() {
		return false
	}
	req.validate() or {
		errors.destroy_error(err)
		return false
	}
	digest := compute_effect_digest(req.principal, req.action, req.kind, req.resource_scope,
		req.destination, req.input_provenance.data_class, req.estimated_cost,
		req.required_capability_right, req.params_canonical)
	return t.effect_digest.equal(digest)
}

// is_valid reports whether Permit is initialized with a valid effect digest.
pub fn (p Permit) is_valid() bool {
	return p.initialized && p.id > 0 && p.guard_id > 0 && p.effect_digest.is_valid()
}

// permit_id returns the stable numeric identifier of Permit.
pub fn (p Permit) permit_id() u64 {
	return p.id
}

// is_valid reports whether Receipt is initialized.
pub fn (r Receipt) is_valid() bool {
	return r.initialized && r.receipt_id > 0 && r.guard_id > 0
}

// validate verifies GuardConfig tenant, limits, approval modes, egress policy, audit config, budgets, and clock.
pub fn (c GuardConfig) validate() ! {
	if !ai.is_safe_id(c.tenant_id) || c.max_permits <= 0 || c.max_approvals <= 0
		|| c.max_receipts <= 0 || c.permit_ttl_ns == 0 || c.write_approval == .unset
		|| c.egress_approval == .unset || !c.clock.is_valid() {
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid guard config')
	}
	c.egress_policy.validate()!
	c.audit_cfg.validate() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid guard audit config')
	}
	c.token_budget.validate() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid guard token budget')
	}
	c.effect_budget.validate() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid guard effect budget')
	}
}

// new_guard constructs a tenant-bound, mutex-protected Guard with an initialized security.AuditLog.
pub fn new_guard(cfg GuardConfig) !Guard {
	cfg.validate()!
	mut ok := false
	mut audit_log := security.new_audit_log(cfg.audit_cfg) or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'failed to initialize audit log')
	}
	defer {
		if !ok {
			audit_log.destroy()
		}
	}
	token_quota := resources.new_quota(cfg.token_budget) or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'failed to initialize token quota')
	}
	effect_quota := resources.new_quota(cfg.effect_budget) or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'failed to initialize effect quota')
	}
	mut mtx := &sync.Mutex{}
	mtx.init()
	defer {
		if !ok {
			mtx.destroy()
			unsafe { free(mtx) }
		}
	}
	mono := cfg.clock.now_mono_ns() or {
		errors.destroy_error(err)
		u64(0)
	}
	mut gid := u64(voidptr(mtx)) ^ (mono * u64(0x9e3779b97f4a7c15))
	if gid == 0 {
		gid = 1
	}
	mut rules_copy := []EgressRule{cap: cfg.egress_policy.rules.len}
	unsafe { rules_copy.flags.set(.noslices) }
	for rule in cfg.egress_policy.rules {
		rules_copy << EgressRule{
			host_pattern:      clone_str_owned(rule.host_pattern)
			allowed_max_class: rule.allowed_max_class
			tls_mode:          rule.tls_mode
		}
	}
	mut approvals := []ApprovalRecord{cap: cfg.max_approvals}
	unsafe { approvals.flags.set(.noslices) }
	mut permits := []PermitRecord{cap: cfg.max_permits}
	unsafe { permits.flags.set(.noslices) }
	mut receipts := []Receipt{cap: cfg.max_receipts}
	unsafe { receipts.flags.set(.noslices) }

	cloned_cfg := GuardConfig{
		tenant_id:       clone_str_owned(cfg.tenant_id)
		max_permits:     cfg.max_permits
		max_approvals:   cfg.max_approvals
		max_receipts:    cfg.max_receipts
		permit_ttl_ns:   cfg.permit_ttl_ns
		write_approval:  cfg.write_approval
		egress_approval: cfg.egress_approval
		egress_policy:   EgressPolicy{
			default_deny:      cfg.egress_policy.default_deny
			rules:             rules_copy
			max_payload_bytes: cfg.egress_policy.max_payload_bytes
		}
		audit_cfg:       cfg.audit_cfg
		token_budget:    cfg.token_budget
		effect_budget:   cfg.effect_budget
		clock:           cfg.clock
	}
	ok = true
	return Guard{
		initialized:  true
		guard_id:     gid
		mtx:          mtx
		cfg:          cloned_cfg
		audit_log:    audit_log
		token_quota:  token_quota
		effect_quota: effect_quota
		next_id:      1
		approvals:    approvals
		permits:      permits
		receipts:     receipts
	}
}

// is_valid reports whether Guard is initialized.
pub fn (g &Guard) is_valid() bool {
	return g.initialized && g.mtx != unsafe { nil }
}

// guard_id returns the opaque instance identifier binding ApprovalTokens and Permits to this Guard.
pub fn (g &Guard) guard_id() u64 {
	return g.guard_id
}

// remaining_receipt_capacity returns the number of additional receipts this Guard can record.
pub fn (mut g Guard) remaining_receipt_capacity() int {
	if !g.is_valid() {
		return 0
	}
	g.mtx.lock()
	defer {
		g.mtx.unlock()
	}
	rem := g.cfg.max_receipts - g.receipts.len
	return if rem > 0 { rem } else { 0 }
}

fn (g &Guard) check_destination_locked(destination string, data_class ai.DataClass, payload_bytes u64, uses_tls bool) ! {
	if data_class == .unset || !is_safe_destination(destination) {
		return errors.new_literal(err_egress_denied, .conflict, 'invalid egress destination or data class')
	}
	if payload_bytes > g.cfg.egress_policy.max_payload_bytes {
		return errors.new_literal(err_egress_denied, .conflict, 'egress payload exceeds max_payload_bytes')
	}
	for rule in g.cfg.egress_policy.rules {
		if match_host_pattern(rule.host_pattern, destination) {
			exceeds := ai.data_class_exceeds(data_class, rule.allowed_max_class) or {
				errors.destroy_error(err)
				return errors.new_literal(err_egress_denied, .conflict, 'egress data class check failed')
			}
			if exceeds {
				return errors.new_literal(err_egress_denied, .conflict, 'egress data class exceeds rule ceiling')
			}
			if rule.tls_mode == .required && !uses_tls {
				return errors.new_literal(err_egress_denied, .conflict, 'egress requires TLS')
			}
			return
		}
	}
	return errors.new_literal(err_egress_denied, .conflict, 'egress destination denied by default-deny policy')
}

// check_destination evaluates destination and data_class against default-deny EgressPolicy.
pub fn (g &Guard) check_destination(destination string, data_class ai.DataClass, payload_bytes u64, uses_tls bool) ! {
	if !g.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized guard')
	}
	g.mtx.lock()
	defer {
		g.mtx.unlock()
	}
	g.check_destination_locked(destination, data_class, payload_bytes, uses_tls)!
}

// register_approval registers a freshly issued ApprovalToken from an authorized ApprovalIssuer for single-use consumption.
// Deep-clones token strings into Guard; callers may destroy the originating ApprovalRequest afterward.
pub fn (mut g Guard) register_approval(token ApprovalToken) ! {
	if !g.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized guard')
	}
	if !token.is_valid() || token.guard_id != g.guard_id || token.tenant_id != g.cfg.tenant_id {
		return errors.new_literal(err_approval_invalid, .conflict, 'approval token invalid for this guard or tenant')
	}
	g.mtx.lock()
	defer {
		g.mtx.unlock()
	}
	if g.approvals.len >= g.cfg.max_approvals {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'approval capacity exceeded')
	}
	for rec in g.approvals {
		if rec.token.approval_id == token.approval_id {
			return errors.new_literal(err_approval_invalid, .conflict, 'approval token already registered')
		}
	}
	g.approvals << ApprovalRecord{
		token:    ApprovalToken{
			approval_id:   token.approval_id
			guard_id:      token.guard_id
			issuer_id:     clone_str_owned(token.issuer_id)
			subject:       clone_str_owned(token.subject)
			tenant_id:     clone_str_owned(token.tenant_id)
			action:        clone_str_owned(token.action)
			effect_digest: token.effect_digest
			expires_at_ns: token.expires_at_ns
			initialized:   true
		}
		consumed: false
	}
}

// is_approval_eligible reports whether token is registered in g, unconsumed, unexpired,
// and matches req's principal, action, and canonical effect digest without mutating state.
pub fn (mut g Guard) is_approval_eligible(token ApprovalToken, req EffectRequest) bool {
	if !g.is_valid() || !token.is_valid() || token.guard_id != g.guard_id {
		return false
	}
	req.validate() or {
		errors.destroy_error(err)
		return false
	}
	if req.principal.tenant_id != g.cfg.tenant_id {
		return false
	}
	digest := compute_effect_digest(req.principal, req.action, req.kind, req.resource_scope,
		req.destination, req.input_provenance.data_class, req.estimated_cost,
		req.required_capability_right, req.params_canonical)
	if !token.effect_digest.equal(digest) {
		return false
	}
	g.mtx.lock()
	defer {
		g.mtx.unlock()
	}
	now_ns := g.cfg.clock.now_mono_ns() or {
		errors.destroy_error(err)
		return false
	}
	for idx := 0; idx < g.approvals.len; idx++ {
		rec := g.approvals[idx]
		if rec.token.approval_id == token.approval_id {
			return !rec.consumed && rec.token.tenant_id == g.cfg.tenant_id
				&& now_ns <= rec.token.expires_at_ns
				&& rec.token.effect_digest.equal(digest)
				&& rec.token.subject == req.principal.subject
				&& rec.token.action == req.action
		}
	}
	return false
}

// authorize verifies context, tenant binding, capability token via cap_registry, egress, and registered approval, issuing a Permit.
pub fn (mut g Guard) authorize(ctx &bctx.Context, req EffectRequest, mut cap_registry capabilities.CapabilityRegistry, cap_tok capabilities.CapabilityToken, approval ?ApprovalToken) !Permit {
	if !g.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized guard')
	}
	ai.check_ctx(ctx, err_invalid_context, err_canceled, err_deadline_exceeded)!
	req.validate()!
	if req.principal.tenant_id != g.cfg.tenant_id {
		return errors.new_literal(err_capability_denied, .conflict, 'effect request tenant mismatch')
	}
	g.mtx.lock()
	defer {
		g.mtx.unlock()
	}
	if !cap_tok.is_valid() {
		return errors.new_literal(err_capability_denied, .conflict, 'invalid capability token')
	}
	cap_registry.check(cap_tok, req.required_capability_right, req.resource_scope) or {
		errors.destroy_error(err)
		return errors.new_literal(err_capability_denied, .conflict, 'capability check denied')
	}
	if req.kind == .network_egress {
		uses_tls := !req.destination.starts_with('http://')
		g.check_destination_locked(req.destination, req.input_provenance.data_class,
			u64(req.params_canonical.len), uses_tls)!
	}
	digest := compute_effect_digest(req.principal, req.action, req.kind, req.resource_scope,
		req.destination, req.input_provenance.data_class, req.estimated_cost,
		req.required_capability_right, req.params_canonical)
	now_ns := g.cfg.clock.now_mono_ns() or {
		errors.destroy_error(err)
		return errors.new_literal(err_uninitialized, .unavailable, 'guard clock failed')
	}
	if g.permits.len >= g.cfg.max_permits {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'permit capacity exceeded')
	}
	if max_u64 - now_ns < g.cfg.permit_ttl_ns {
		return errors.new_literal(err_invalid_input, .invalid_input, 'permit ttl overflow')
	}
	expires_at_ns := now_ns + g.cfg.permit_ttl_ns
	needs_approval := (req.kind == .write_data && g.cfg.write_approval == .required)
		|| (req.kind == .network_egress && g.cfg.egress_approval == .required)
		|| approval != none
	if needs_approval {
		if tok := approval {
			if !tok.is_valid() || tok.guard_id != g.guard_id {
				return errors.new_literal(err_approval_invalid, .conflict, 'approval token invalid for guard or tenant')
			}
			mut found_idx := -1
			for idx := 0; idx < g.approvals.len; idx++ {
				if g.approvals[idx].token.approval_id == tok.approval_id {
					found_idx = idx
					break
				}
			}
			if found_idx < 0 || g.approvals[found_idx].token.tenant_id != g.cfg.tenant_id {
				return errors.new_literal(err_approval_invalid, .conflict, 'approval token not registered')
			}
			if g.approvals[found_idx].consumed {
				return errors.new_literal(err_approval_replayed, .conflict, 'approval token already consumed')
			}
			if now_ns > g.approvals[found_idx].token.expires_at_ns {
				return errors.new_literal(err_approval_expired, .timeout, 'approval token expired')
			}
			if !tok.effect_digest.equal(digest)
				|| !g.approvals[found_idx].token.effect_digest.equal(digest)
				|| g.approvals[found_idx].token.subject != req.principal.subject
				|| g.approvals[found_idx].token.action != req.action {
				return errors.new_literal(err_approval_invalid, .conflict, 'approval token does not match effect request')
			}
			g.approvals[found_idx].consumed = true
		} else {
			return errors.new_literal(err_approval_required, .conflict, 'human operational approval required')
		}
	}
	pid := g.next_id
	g.next_id++
	g.permits << PermitRecord{
		permit:    Permit{
			id:            pid
			guard_id:      g.guard_id
			subject:       clone_str_owned(req.principal.subject)
			tenant_id:     clone_str_owned(g.cfg.tenant_id)
			action:        clone_str_owned(req.action)
			effect_digest: digest
			expires_at_ns: expires_at_ns
			initialized:   true
		}
		consumed:  false
		revoked:   false
		receipted: false
	}
	return Permit{
		id:            pid
		guard_id:      g.guard_id
		subject:       req.principal.subject
		tenant_id:     g.cfg.tenant_id
		action:        req.action
		effect_digest: digest
		expires_at_ns: expires_at_ns
		initialized:   true
	}
}

// verify_and_consume_permit atomically checks guard_id, revocation, expiry, and full effect digest binding, consuming permit once.
pub fn (mut g Guard) verify_and_consume_permit(permit Permit, req EffectRequest) ! {
	if !g.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized guard')
	}
	if !permit.is_valid() || permit.guard_id != g.guard_id {
		return errors.new_literal(err_permit_mismatch, .conflict, 'permit does not belong to this guard')
	}
	req.validate()!
	digest := compute_effect_digest(req.principal, req.action, req.kind, req.resource_scope,
		req.destination, req.input_provenance.data_class, req.estimated_cost,
		req.required_capability_right, req.params_canonical)
	g.mtx.lock()
	defer {
		g.mtx.unlock()
	}
	mut found_idx := -1
	for idx := 0; idx < g.permits.len; idx++ {
		if g.permits[idx].permit.id == permit.id {
			found_idx = idx
			break
		}
	}
	if found_idx < 0 {
		return errors.new_literal(err_permit_mismatch, .conflict, 'permit not found')
	}
	if g.permits[found_idx].revoked {
		return errors.new_literal(err_permit_revoked, .closed, 'permit has been revoked')
	}
	if g.permits[found_idx].consumed {
		return errors.new_literal(err_permit_mismatch, .conflict, 'permit already consumed')
	}
	now_ns := g.cfg.clock.now_mono_ns() or {
		errors.destroy_error(err)
		return errors.new_literal(err_uninitialized, .unavailable, 'guard clock failed')
	}
	if now_ns > g.permits[found_idx].permit.expires_at_ns {
		return errors.new_literal(err_permit_expired, .timeout, 'permit expired')
	}
	if !g.permits[found_idx].permit.effect_digest.equal(digest) {
		return errors.new_literal(err_permit_mismatch, .conflict, 'permit effect digest mismatch')
	}
	g.permits[found_idx].consumed = true
}

// revoke_permit immediately revokes permit so subsequent verification fails closed.
pub fn (mut g Guard) revoke_permit(permit Permit) ! {
	if !g.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized guard')
	}
	if !permit.is_valid() || permit.guard_id != g.guard_id {
		return errors.new_literal(err_permit_mismatch, .conflict, 'permit does not belong to this guard')
	}
	g.mtx.lock()
	defer {
		g.mtx.unlock()
	}
	for idx := 0; idx < g.permits.len; idx++ {
		if g.permits[idx].permit.id == permit.id {
			g.permits[idx].revoked = true
			return
		}
	}
	return errors.new_literal(err_permit_mismatch, .conflict, 'permit not found')
}

// reserve_tokens deducts token budget fail-closed if the limit would be exceeded.
pub fn (mut g Guard) reserve_tokens(amount u64) ! {
	if !g.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized guard')
	}
	g.mtx.lock()
	defer {
		g.mtx.unlock()
	}
	acquired := g.token_quota.try_acquire(amount) or {
		errors.destroy_error(err)
		return errors.new_literal(err_budget_exceeded, .limit_exceeded, 'token budget error')
	}
	if !acquired {
		return errors.new_literal(err_budget_exceeded, .limit_exceeded, 'token budget exceeded')
	}
}

// reserve_effects deducts external effect budget fail-closed if the limit would be exceeded.
pub fn (mut g Guard) reserve_effects(amount u64) ! {
	if !g.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized guard')
	}
	g.mtx.lock()
	defer {
		g.mtx.unlock()
	}
	acquired := g.effect_quota.try_acquire(amount) or {
		errors.destroy_error(err)
		return errors.new_literal(err_budget_exceeded, .limit_exceeded, 'effect budget error')
	}
	if !acquired {
		return errors.new_literal(err_budget_exceeded, .limit_exceeded, 'effect budget exceeded')
	}
}

// validate_tool_result validates JSON output against result_schema and tags it untrusted .tool_output.
pub fn (g &Guard) validate_tool_result(raw []u8, result_schema &schema.Schema, limits json.JsonLimits, source_id string, tenant_id string, data_class ai.DataClass) !ai.UntrustedBytes {
	if !g.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized guard')
	}
	if result_schema == unsafe { nil } || !result_schema.is_valid() || data_class == .unset
		|| !ai.is_safe_id(source_id) || !ai.is_safe_id(tenant_id) {
		return errors.new_literal(err_invalid_input, .invalid_input, 'invalid tool result validation parameters')
	}
	mut doc := json.parse(raw, limits, .reject) or {
		errors.destroy_error(err)
		return errors.new_literal(err_result_invalid, .corrupt, 'tool result json parse failed')
	}
	defer {
		doc.destroy()
	}
	json.validate_against_schema(&doc, result_schema, .reject) or {
		errors.destroy_error(err)
		return errors.new_literal(err_result_invalid, .corrupt, 'tool result schema validation failed')
	}
	return ai.new_owned_untrusted_bytes(raw, ai.ProvenanceTag{
		origin:         .tool_output
		data_class:     data_class
		source_id:      source_id
		tenant_id:      tenant_id
		content_digest: ai.digest_bytes(raw)
	})
}

// record_receipt appends at most one immutable redacted receipt for a consumed Permit and logs an audit event.
pub fn (mut g Guard) record_receipt(permit Permit, succeeded bool, error_code int, cost_used u64) !Receipt {
	if !g.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized guard')
	}
	if !permit.is_valid() || permit.guard_id != g.guard_id {
		return errors.new_literal(err_permit_mismatch, .conflict, 'permit does not belong to this guard')
	}
	g.mtx.lock()
	defer {
		g.mtx.unlock()
	}
	mut found_idx := -1
	for idx := 0; idx < g.permits.len; idx++ {
		if g.permits[idx].permit.id == permit.id {
			found_idx = idx
			break
		}
	}
	if found_idx < 0 || !g.permits[found_idx].consumed || g.permits[found_idx].receipted {
		return errors.new_literal(err_permit_mismatch, .conflict, 'permit must be consumed and unreceipted')
	}
	if g.receipts.len >= g.cfg.max_receipts {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'receipt capacity exceeded')
	}
	now_ns := g.cfg.clock.now_mono_ns() or {
		errors.destroy_error(err)
		return errors.new_literal(err_uninitialized, .unavailable, 'guard clock failed')
	}
	_ = g.audit_log.append(security.AuditEventInput{
		severity:      if succeeded { .info } else { .warning }
		category:      'ai.guard.receipt'
		actor_subject: g.permits[found_idx].permit.subject
		tenant_id:     g.permits[found_idx].permit.tenant_id
		action:        g.permits[found_idx].permit.action
		resource:      'permit'
		outcome:       if succeeded { .allow } else { .deny }
		detail:        if succeeded { 'ok' } else { 'failed' }
	})!
	rid := g.next_id
	g.next_id++
	g.permits[found_idx].receipted = true
	g.receipts << Receipt{
		receipt_id:  rid
		permit_id:   permit.id
		guard_id:    g.guard_id
		action:      clone_str_owned(g.permits[found_idx].permit.action)
		tenant_id:   clone_str_owned(g.permits[found_idx].permit.tenant_id)
		succeeded:   succeeded
		error_code:  error_code
		cost_used:   cost_used
		recorded_ns: now_ns
		initialized: true
	}
	return Receipt{
		receipt_id:  rid
		permit_id:   permit.id
		guard_id:    g.guard_id
		action:      g.permits[found_idx].permit.action
		tenant_id:   g.permits[found_idx].permit.tenant_id
		succeeded:   succeeded
		error_code:  error_code
		cost_used:   cost_used
		recorded_ns: now_ns
		initialized: true
	}
}

// verify_audit_log verifies the hash-chain integrity of Guard's internal security.AuditLog.
pub fn (mut g Guard) verify_audit_log() ! {
	if !g.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized guard')
	}
	g.mtx.lock()
	defer {
		g.mtx.unlock()
	}
	g.audit_log.verify_chain()!
}

// destroy releases Guard's owned tables, audit log, and heap mutex idempotently under -gc none.
pub fn (mut g Guard) destroy() {
	if !g.initialized {
		return
	}
	g.initialized = false
	g.audit_log.destroy()
	free_str_owned(g.cfg.tenant_id)
	for r in g.cfg.egress_policy.rules {
		free_str_owned(r.host_pattern)
	}
	if g.cfg.egress_policy.rules.cap > 0 {
		unsafe { g.cfg.egress_policy.rules.free() }
	}
	for a in g.approvals {
		free_str_owned(a.token.issuer_id)
		free_str_owned(a.token.subject)
		free_str_owned(a.token.tenant_id)
		free_str_owned(a.token.action)
	}
	if g.approvals.cap > 0 {
		unsafe { g.approvals.free() }
	}
	for p in g.permits {
		free_str_owned(p.permit.subject)
		free_str_owned(p.permit.tenant_id)
		free_str_owned(p.permit.action)
	}
	if g.permits.cap > 0 {
		unsafe { g.permits.free() }
	}
	for r in g.receipts {
		free_str_owned(r.action)
		free_str_owned(r.tenant_id)
	}
	if g.receipts.cap > 0 {
		unsafe { g.receipts.free() }
	}
	g.approvals = []ApprovalRecord{}
	g.permits = []PermitRecord{}
	g.receipts = []Receipt{}
	if g.mtx != unsafe { nil } {
		g.mtx.destroy()
		unsafe { free(g.mtx) }
		g.mtx = unsafe { nil }
	}
}
