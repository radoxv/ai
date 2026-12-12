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
	initialized bool
	issuer_id   string
	tenant_id   string
	guard_id    u64
	next_id     u64
	clock       observe.ClockRef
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
	_ = r
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// validate verifies EgressRule host pattern and data classification ceiling.
pub fn (r EgressRule) validate() ! {
	_ = r
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// validate verifies that EgressPolicy enforces default_deny == true and valid rules.
pub fn (p EgressPolicy) validate() ! {
	_ = p
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// validate verifies ApprovalRequest fields and positive TTL.
pub fn (r ApprovalRequest) validate() ! {
	_ = r
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// validate verifies ApprovalIssuerConfig identifiers, capacity, and clock.
pub fn (c ApprovalIssuerConfig) validate() ! {
	_ = c
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// new_approval_issuer constructs an operational ApprovalIssuer bound to target_guard_id.
pub fn new_approval_issuer(cfg ApprovalIssuerConfig, target_guard_id u64) !ApprovalIssuer {
	_ = cfg
	_ = target_guard_id
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// issue mints a single-use ApprovalToken bound to the full canonical effect digest.
pub fn (mut i ApprovalIssuer) issue(req ApprovalRequest) !ApprovalToken {
	_ = i
	_ = req
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// is_valid reports whether ApprovalToken is initialized with a valid effect digest.
pub fn (t ApprovalToken) is_valid() bool {
	return t.initialized && t.approval_id > 0 && t.guard_id > 0 && t.effect_digest.is_valid()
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
	_ = c
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// new_guard constructs a tenant-bound, mutex-protected Guard with an initialized security.AuditLog.
pub fn new_guard(cfg GuardConfig) !Guard {
	_ = cfg
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// is_valid reports whether Guard is initialized.
pub fn (g &Guard) is_valid() bool {
	return g.initialized && g.mtx != unsafe { nil }
}

// guard_id returns the opaque instance identifier binding ApprovalTokens and Permits to this Guard.
pub fn (g &Guard) guard_id() u64 {
	return g.guard_id
}

// check_destination evaluates destination and data_class against default-deny EgressPolicy.
pub fn (g &Guard) check_destination(destination string, data_class ai.DataClass, payload_bytes u64, uses_tls bool) ! {
	_ = g
	_ = destination
	_ = data_class
	_ = payload_bytes
	_ = uses_tls
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// register_approval registers a freshly issued ApprovalToken from an authorized ApprovalIssuer for single-use consumption.
pub fn (mut g Guard) register_approval(token ApprovalToken) ! {
	_ = g
	_ = token
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// authorize verifies context, tenant binding, capability token via cap_registry, egress, and registered approval, issuing a Permit.
pub fn (mut g Guard) authorize(ctx &bctx.Context, req EffectRequest, mut cap_registry capabilities.CapabilityRegistry, cap_tok capabilities.CapabilityToken, approval ?ApprovalToken) !Permit {
	_ = g
	_ = ctx
	_ = req
	_ = cap_registry
	_ = cap_tok
	_ = approval
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// verify_and_consume_permit atomically checks guard_id, revocation, expiry, and full effect digest binding, consuming permit once.
pub fn (mut g Guard) verify_and_consume_permit(permit Permit, req EffectRequest) ! {
	_ = g
	_ = permit
	_ = req
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// revoke_permit immediately revokes permit so subsequent verification fails closed.
pub fn (mut g Guard) revoke_permit(permit Permit) ! {
	_ = g
	_ = permit
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// reserve_tokens deducts token budget fail-closed if the limit would be exceeded.
pub fn (mut g Guard) reserve_tokens(amount u64) ! {
	_ = g
	_ = amount
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// reserve_effects deducts external effect budget fail-closed if the limit would be exceeded.
pub fn (mut g Guard) reserve_effects(amount u64) ! {
	_ = g
	_ = amount
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// validate_tool_result validates JSON output against result_schema and tags it untrusted .tool_output.
pub fn (g &Guard) validate_tool_result(raw []u8, result_schema &schema.Schema, limits json.JsonLimits, source_id string, tenant_id string, data_class ai.DataClass) !ai.UntrustedBytes {
	_ = g
	_ = raw
	_ = result_schema
	_ = limits
	_ = source_id
	_ = tenant_id
	_ = data_class
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// record_receipt appends at most one immutable redacted receipt for a consumed Permit and logs an audit event.
pub fn (mut g Guard) record_receipt(permit Permit, succeeded bool, error_code int, cost_used u64) !Receipt {
	_ = g
	_ = permit
	_ = succeeded
	_ = error_code
	_ = cost_used
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// verify_audit_log verifies the hash-chain integrity of Guard's internal security.AuditLog.
pub fn (mut g Guard) verify_audit_log() ! {
	_ = g
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// destroy releases Guard's owned tables, audit log, and heap mutex idempotently under -gc none.
pub fn (mut g Guard) destroy() {
	if !g.initialized {
		return
	}
	g.initialized = false
	g.audit_log.destroy()
	g.approvals = []ApprovalRecord{}
	g.permits = []PermitRecord{}
	g.receipts = []Receipt{}
	if g.mtx != unsafe { nil } {
		g.mtx.destroy()
		unsafe { free(g.mtx) }
		g.mtx = unsafe { nil }
	}
}
