// Module ai defines the shared foundational AI vocabulary, monotonic
// taint/provenance lattice, token-usage accounting, digest helpers, and
// explicit epistemic/authority boundary predicates for radoxv/ai.
module ai

import base.context as bctx
import base.errors
import base.resources
import inspect
import memory
import security.primitives

// version is the current library release version matching v.mod.
pub const version = '0.3.1'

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

const hex_digits = '0123456789abcdef'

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

// data_class_exceeds reports whether actual sensitivity exceeds max_allowed.
pub fn data_class_exceeds(actual DataClass, max_allowed DataClass) !bool {
	if actual == .unset || max_allowed == .unset {
		return errors.new_literal(err_invalid_input, .invalid_input, 'data class must not be unset')
	}
	return data_class_rank(actual) > data_class_rank(max_allowed)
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

// is_safe_id validates a non-empty bounded printable ASCII identifier without
// whitespace or prompt delimiter characters (<, >, |).
pub fn is_safe_id(s string) bool {
	if s == '' || s.len > 128 {
		return false
	}
	for b in s {
		if b < 0x21 || b > 0x7e || b == `<` || b == `>` || b == `|` {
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
	if !d.is_valid() {
		return errors.new_literal(err_invalid_input, .invalid_input, 'digest must be valid')
	}
	if dst.len < 71 {
		return errors.new_literal(err_buffer_too_small, .invalid_input, 'destination buffer smaller than 71 bytes')
	}
	prefix := 'sha256:'
	for i := 0; i < prefix.len; i++ {
		dst[i] = prefix[i]
	}
	raw := d.bytes()
	for i := 0; i < 32; i++ {
		b := raw[i]
		dst[7 + i * 2] = hex_digits[(b >> 4) & 0x0f]
		dst[7 + i * 2 + 1] = hex_digits[b & 0x0f]
	}
	return 71
}

// check_ctx validates ctx initialization and maps cancellation/deadline to caller error codes.
pub fn check_ctx(ctx &bctx.Context, err_invalid int, err_canceled_code int, err_timeout_code int) ! {
	if !ctx.is_initialized() {
		return errors.new_literal(err_invalid, .invalid_input, 'uninitialized context')
	}
	ctx.check() or {
		code := errors.code_of(err)
		errors.destroy_error(err)
		if code == bctx.err_canceled {
			return errors.new_literal(err_canceled_code, .canceled, 'operation canceled')
		}
		if code == bctx.err_deadline_exceeded {
			return errors.new_literal(err_timeout_code, .timeout, 'operation deadline exceeded')
		}
		return errors.new_literal(err_invalid, .invalid_input, 'invalid context')
	}
}

// validate checks that ProvenanceTag fields are explicitly set and well-formed.
pub fn (p ProvenanceTag) validate() ! {
	if p.origin == .unset || p.data_class == .unset {
		return errors.new_literal(err_invalid_input, .invalid_input, 'provenance origin and data_class must not be unset')
	}
	if !is_safe_id(p.source_id) || !is_safe_id(p.tenant_id) {
		return errors.new_literal(err_invalid_input, .invalid_input, 'provenance source_id and tenant_id must be valid identifiers')
	}
}

// combine_provenance merges two same-tenant tags using a monotonic taint lattice.
pub fn combine_provenance(a ProvenanceTag, b ProvenanceTag) !ProvenanceTag {
	a.validate()!
	b.validate()!
	if a.tenant_id != b.tenant_id {
		return errors.new_literal(err_tenant_mismatch, .conflict, 'cross-tenant provenance combination denied')
	}
	mut combined_origin := a.origin
	a_untrusted := is_untrusted(a.origin)
	b_untrusted := is_untrusted(b.origin)
	if a_untrusted && !b_untrusted {
		combined_origin = a.origin
	} else if !a_untrusted && b_untrusted {
		combined_origin = b.origin
	} else if int(b.origin) > int(a.origin) {
		combined_origin = b.origin
	}
	combined_class := if data_class_rank(b.data_class) > data_class_rank(a.data_class) {
		b.data_class
	} else {
		a.data_class
	}
	combined_digest := if a.content_digest.is_valid() {
		a.content_digest
	} else {
		b.content_digest
	}
	return ProvenanceTag{
		origin:         combined_origin
		data_class:     combined_class
		source_id:      a.source_id
		tenant_id:      a.tenant_id
		content_digest: combined_digest
	}
}

// new_owned_untrusted_text creates an owned UntrustedText after validating untrusted provenance.
pub fn new_owned_untrusted_text(text string, provenance ProvenanceTag) !UntrustedText {
	provenance.validate()!
	if !is_untrusted(provenance.origin) {
		return errors.new_literal(err_untrusted_origin, .invalid_input, 'untrusted text requires an untrusted origin')
	}
	return UntrustedText{
		text:       clone_str_owned(text)
		provenance: ProvenanceTag{
			origin:         provenance.origin
			data_class:     provenance.data_class
			source_id:      clone_str_owned(provenance.source_id)
			tenant_id:      clone_str_owned(provenance.tenant_id)
			content_digest: provenance.content_digest
		}
		owned:      true
	}
}

// validate checks that UntrustedText carries valid untrusted provenance.
pub fn (u UntrustedText) validate() ! {
	u.provenance.validate()!
	if !is_untrusted(u.provenance.origin) {
		return errors.new_literal(err_untrusted_origin, .invalid_input, 'untrusted text requires an untrusted origin')
	}
}

// destroy releases owned UntrustedText storage idempotently under -gc none.
pub fn (mut u UntrustedText) destroy() {
	if !u.owned {
		return
	}
	u.owned = false
	free_str_owned(u.text)
	free_str_owned(u.provenance.source_id)
	free_str_owned(u.provenance.tenant_id)
	u = UntrustedText{}
}

// new_owned_untrusted_bytes creates an owned UntrustedBytes after validating untrusted provenance.
pub fn new_owned_untrusted_bytes(data []u8, provenance ProvenanceTag) !UntrustedBytes {
	provenance.validate()!
	if !is_untrusted(provenance.origin) {
		return errors.new_literal(err_untrusted_origin, .invalid_input, 'untrusted bytes require an untrusted origin')
	}
	return UntrustedBytes{
		data:       clone_bytes_owned(data)
		provenance: ProvenanceTag{
			origin:         provenance.origin
			data_class:     provenance.data_class
			source_id:      clone_str_owned(provenance.source_id)
			tenant_id:      clone_str_owned(provenance.tenant_id)
			content_digest: provenance.content_digest
		}
		owned:      true
	}
}

// validate checks that UntrustedBytes carries valid untrusted provenance.
pub fn (u UntrustedBytes) validate() ! {
	u.provenance.validate()!
	if !is_untrusted(u.provenance.origin) {
		return errors.new_literal(err_untrusted_origin, .invalid_input, 'untrusted bytes require an untrusted origin')
	}
}

// destroy releases owned UntrustedBytes storage idempotently under -gc none.
pub fn (mut u UntrustedBytes) destroy() {
	if !u.owned {
		return
	}
	u.owned = false
	if u.data.cap > 0 {
		unsafe { u.data.free() }
	}
	free_str_owned(u.provenance.source_id)
	free_str_owned(u.provenance.tenant_id)
	u = UntrustedBytes{}
}

// new_token_usage constructs a validated TokenUsage with checked total calculation.
pub fn new_token_usage(prompt_tokens u64, completion_tokens u64, cached_prefix_tokens u64, cost resources.Cost) !TokenUsage {
	if cached_prefix_tokens > prompt_tokens {
		return errors.new_literal(err_invalid_input, .invalid_input, 'cached prefix tokens exceed prompt tokens')
	}
	total := memory.checked_add_u64(prompt_tokens, completion_tokens) or {
		errors.destroy_error(err)
		return errors.new_literal(err_overflow, .invalid_input, 'token usage total overflow')
	}
	return TokenUsage{
		prompt_tokens:        prompt_tokens
		completion_tokens:    completion_tokens
		cached_prefix_tokens: cached_prefix_tokens
		total_tokens:         total
		cost:                 cost
	}
}

// validate verifies TokenUsage arithmetic consistency and cost availability semantics.
pub fn (u TokenUsage) validate() ! {
	if u.cached_prefix_tokens > u.prompt_tokens {
		return errors.new_literal(err_invalid_input, .invalid_input, 'cached prefix tokens exceed prompt tokens')
	}
	total := memory.checked_add_u64(u.prompt_tokens, u.completion_tokens) or {
		errors.destroy_error(err)
		return errors.new_literal(err_overflow, .invalid_input, 'token usage total overflow')
	}
	if total != u.total_tokens {
		return errors.new_literal(err_invalid_input, .invalid_input, 'token usage total does not match prompt plus completion')
	}
}

// checked_add combines two TokenUsage records without integer overflow.
pub fn (u TokenUsage) checked_add(other TokenUsage) !TokenUsage {
	u.validate()!
	other.validate()!
	prompt := memory.checked_add_u64(u.prompt_tokens, other.prompt_tokens) or {
		errors.destroy_error(err)
		return errors.new_literal(err_overflow, .invalid_input, 'prompt token overflow')
	}
	completion := memory.checked_add_u64(u.completion_tokens, other.completion_tokens) or {
		errors.destroy_error(err)
		return errors.new_literal(err_overflow, .invalid_input, 'completion token overflow')
	}
	cached := memory.checked_add_u64(u.cached_prefix_tokens, other.cached_prefix_tokens) or {
		errors.destroy_error(err)
		return errors.new_literal(err_overflow, .invalid_input, 'cached token overflow')
	}
	mut combined_cost := resources.unavailable_cost()
	if u.cost.is_available() && other.cost.is_available() {
		a_amt := u.cost.amount() or { u64(0) }
		b_amt := other.cost.amount() or { u64(0) }
		sum_amt := memory.checked_add_u64(a_amt, b_amt) or {
			errors.destroy_error(err)
			return errors.new_literal(err_overflow, .invalid_input, 'cost amount overflow')
		}
		combined_cost = if u.cost.kind() == .measured && other.cost.kind() == .measured {
			resources.measured_cost(sum_amt)
		} else {
			resources.estimated_cost(sum_amt)
		}
	}
	return new_token_usage(prompt, completion, cached, combined_cost)
}
