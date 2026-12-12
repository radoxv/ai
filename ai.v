// Module ai defines the shared foundational AI vocabulary, monotonic
// taint/provenance lattice, token-usage accounting, digest helpers, and
// explicit epistemic/authority boundary predicates for radoxv/ai.
module ai

import base.context as bctx
import base.errors
import base.resources
import inspect
import security.primitives

// version is the current library release version matching v.mod.
pub const version = '0.1.0'

// Local stable error codes for root module ai (150000..150099).
pub const err_invalid_config = 150001
pub const err_uninitialized = 150002
pub const err_invalid_input = 150003
pub const err_tenant_mismatch = 150004
pub const err_overflow = 150005
pub const err_buffer_too_small = 150006
pub const err_invalid_context = 150007
pub const err_canceled = 150008
pub const err_deadline_exceeded = 150009
pub const err_untrusted_origin = 150010
pub const err_not_implemented = 150099

// TrustOrigin classifies the provenance origin of a text or byte payload.
// Zero value .unset fails closed.
pub enum TrustOrigin {
	unset
	system_policy
	verified_manifest
	user_input
	retrieved_document
	tool_output
	model_output
	physical_sensor
	synthetic_simulation
}

// DataClass classifies data sensitivity for egress and privacy routing.
// Zero value .unset fails closed.
pub enum DataClass {
	unset
	public_data
	internal
	confidential
	restricted_pii
	secret
}

// QuantizationKind identifies model weight/activation numeric representation.
// Zero value .unset fails closed.
pub enum QuantizationKind {
	unset
	fp64
	fp32
	fp16
	bf16
	int8_symmetric
	int8_affine
	uint8_affine
	int4_block
	custom_provider
}

// ProvenanceTag binds a payload to its trust origin, sensitivity class,
// tenant scope, source identifier, and optional content digest.
pub struct ProvenanceTag {
pub:
	origin         TrustOrigin
	data_class     DataClass
	source_id      string
	tenant_id      string
	content_digest inspect.Digest
}

// UntrustedText carries text explicitly tagged with untrusted provenance.
// Call destroy() when created via new_owned_untrusted_text.
pub struct UntrustedText {
pub:
	text       string
	provenance ProvenanceTag
mut:
	owned bool
}

// UntrustedBytes carries raw bytes explicitly tagged with untrusted provenance.
// Call destroy() when created via new_owned_untrusted_bytes.
pub struct UntrustedBytes {
pub:
	data       []u8
	provenance ProvenanceTag
mut:
	owned bool
}

// TokenUsage tracks prompt, completion, cached-prefix, and total token counts
// together with an explicit resources.Cost measurement status.
pub struct TokenUsage {
pub:
	prompt_tokens        u64
	completion_tokens    u64
	cached_prefix_tokens u64
	total_tokens         u64
	cost                 resources.Cost
}

// has_ambient_authority reports false: radoxv/ai never grants ambient authority.
pub fn has_ambient_authority() bool {
	return false
}

// has_physical_actuation_authority reports false: radoxv/ai never actuates physical devices.
pub fn has_physical_actuation_authority() bool {
	return false
}

// is_drift_release_gate reports false: runtime AI approvals/receipts are not DRIFT gates.
pub fn is_drift_release_gate() bool {
	return false
}

// guarantees_cross_hardware_determinism reports false: stochastic/FP determinism is hardware-conditioned.
pub fn guarantees_cross_hardware_determinism() bool {
	return false
}

// is_untrusted reports true for any origin that cannot grant authority.
pub fn is_untrusted(o TrustOrigin) bool {
	return o != .system_policy && o != .verified_manifest
}

// data_class_rank returns a strictly monotonic rank (1..5), or 0 for .unset.
pub fn data_class_rank(c DataClass) int {
	return match c {
		.unset { 0 }
		.public_data { 1 }
		.internal { 2 }
		.confidential { 3 }
		.restricted_pii { 4 }
		.secret { 5 }
	}
}

// data_class_exceeds reports whether actual sensitivity exceeds max_allowed.
pub fn data_class_exceeds(actual DataClass, max_allowed DataClass) !bool {
	_ = actual
	_ = max_allowed
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// quantization_name returns the canonical lowercase identifier for q.
pub fn quantization_name(q QuantizationKind) string {
	return match q {
		.unset { 'unset' }
		.fp64 { 'fp64' }
		.fp32 { 'fp32' }
		.fp16 { 'fp16' }
		.bf16 { 'bf16' }
		.int8_symmetric { 'int8_symmetric' }
		.int8_affine { 'int8_affine' }
		.uint8_affine { 'uint8_affine' }
		.int4_block { 'int4_block' }
		.custom_provider { 'custom_provider' }
	}
}

// is_safe_id validates a non-empty bounded ASCII identifier without control characters.
pub fn is_safe_id(s string) bool {
	if s == '' || s.len > 128 {
		return false
	}
	for b in s {
		if b < 0x21 || b > 0x7e {
			return false
		}
	}
	return true
}

// digest_bytes computes a FIPS 180-4 SHA-256 digest via security.primitives.sha256.
pub fn digest_bytes(data []u8) inspect.Digest {
	return primitives.sha256(data)
}

// digest_str computes a FIPS 180-4 SHA-256 digest over a UTF-8 string without leaking.
pub fn digest_str(text string) inspect.Digest {
	if text == '' {
		return primitives.sha256([]u8{})
	}
	mut buf := []u8{len: text.len, cap: text.len}
	for i in 0 .. text.len {
		buf[i] = text[i]
	}
	d := primitives.sha256(buf)
	unsafe { buf.free() }
	return d
}

// format_sha256_prefixed_into writes "sha256:<64 lowercase hex>" into dst (min 71 bytes).
pub fn format_sha256_prefixed_into(d inspect.Digest, mut dst []u8) !int {
	_ = d
	_ = dst
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// check_ctx validates ctx initialization and maps cancellation/deadline to caller error codes.
pub fn check_ctx(ctx &bctx.Context, err_invalid int, err_canceled_code int, err_timeout_code int) ! {
	_ = ctx
	_ = err_invalid
	_ = err_canceled_code
	_ = err_timeout_code
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// validate checks that ProvenanceTag fields are explicitly set and well-formed.
pub fn (p ProvenanceTag) validate() ! {
	_ = p
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// combine_provenance merges two same-tenant tags using a monotonic taint lattice.
pub fn combine_provenance(a ProvenanceTag, b ProvenanceTag) !ProvenanceTag {
	_ = a
	_ = b
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// new_owned_untrusted_text creates an owned UntrustedText after validating untrusted provenance.
pub fn new_owned_untrusted_text(text string, provenance ProvenanceTag) !UntrustedText {
	_ = text
	_ = provenance
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// validate checks that UntrustedText carries valid untrusted provenance.
pub fn (u UntrustedText) validate() ! {
	_ = u
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// destroy releases owned UntrustedText storage idempotently under -gc none.
pub fn (mut u UntrustedText) destroy() {
	if !u.owned {
		return
	}
	u.owned = false
	u = UntrustedText{}
}

// new_owned_untrusted_bytes creates an owned UntrustedBytes after validating untrusted provenance.
pub fn new_owned_untrusted_bytes(data []u8, provenance ProvenanceTag) !UntrustedBytes {
	_ = data
	_ = provenance
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// validate checks that UntrustedBytes carries valid untrusted provenance.
pub fn (u UntrustedBytes) validate() ! {
	_ = u
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// destroy releases owned UntrustedBytes storage idempotently under -gc none.
pub fn (mut u UntrustedBytes) destroy() {
	if !u.owned {
		return
	}
	u.owned = false
	u = UntrustedBytes{}
}

// new_token_usage constructs a validated TokenUsage with checked total calculation.
pub fn new_token_usage(prompt_tokens u64, completion_tokens u64, cached_prefix_tokens u64, cost resources.Cost) !TokenUsage {
	_ = prompt_tokens
	_ = completion_tokens
	_ = cached_prefix_tokens
	_ = cost
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// validate verifies TokenUsage arithmetic consistency and cost availability semantics.
pub fn (u TokenUsage) validate() ! {
	_ = u
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// checked_add combines two TokenUsage records without integer overflow.
pub fn (u TokenUsage) checked_add(other TokenUsage) !TokenUsage {
	_ = u
	_ = other
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}
