// Module structured compiles bounded finite schemas and choice grammars,
// drives incremental constrained decoding masks, and validates structured JSON
// while keeping structural syntax/schema violations distinct from semantic truth.
module structured

import base.errors
import base.validate
import codec.json
import codec.schema
import inspect
import security.primitives

// Local stable error codes for module ai.structured (150600..150699).
pub const err_invalid_config = 150601
pub const err_uninitialized = 150602
pub const err_invalid_input = 150603
pub const err_unsupported_schema = 150604
pub const err_limit_exceeded = 150605
pub const err_grammar_violation = 150606
pub const err_incomplete_output = 150607
pub const err_buffer_too_small = 150608
pub const err_not_implemented = 150699

// GrammarKind selects the compiled finite grammar subset. Zero value .unset fails closed.
pub enum GrammarKind {
	unset
	json_schema_object
	enum_choices
}

// GrammarLimits bounds compiled grammar size and generated output bytes.
pub struct GrammarLimits {
pub:
	max_states       int
	max_output_bytes int
	max_depth        int
	max_fields       int
	max_choices      int
}

// Grammar represents a bounded compiled grammar over a schema or finite choice list.
pub struct Grammar {
pub:
	kind             GrammarKind
	max_output_bytes int
mut:
	initialized   bool
	max_depth     int
	max_states    int
	digest_val    inspect.Digest
	choices       []string
	field_names   []string
	field_kinds   []schema.FieldKind
	required_mask []bool
}

// ConstrainedDecoder tracks incremental output bytes against a compiled Grammar.
pub struct ConstrainedDecoder {
mut:
	initialized bool
	grammar     &Grammar = unsafe { nil }
	buf         []u8
	completed   bool
}

// SemanticValidatorFn inspects a syntactically valid JsonDocument for domain-specific rules.
pub type SemanticValidatorFn = fn (doc &json.JsonDocument, mut report validate.Report, user_data voidptr) !

// ValidationReport separates structural (syntax/schema) violations from semantic violations.
pub struct ValidationReport {
mut:
	initialized           bool
	structural_violations validate.Report
	semantic_violations   validate.Report
	syntactic_ok          bool
	semantic_ok           bool
}

fn clone_str_owned(s string) string {
	return if s == '' { '' } else { s.clone() }
}

fn free_str_owned(s string) {
	if s != '' {
		unsafe { s.free() }
	}
}

fn append_u32_le(mut buf []u8, v u32) {
	buf << u8(v & 0xff)
	buf << u8((v >> 8) & 0xff)
	buf << u8((v >> 16) & 0xff)
	buf << u8((v >> 24) & 0xff)
}

fn append_len_prefixed_str(mut buf []u8, s string) {
	append_u32_le(mut buf, u32(s.len))
	for i := 0; i < s.len; i++ {
		buf << s[i]
	}
}

// syntactic_validity_implies_semantic_truth reports false: schema compliance never proves factual truth.
pub fn syntactic_validity_implies_semantic_truth() bool {
	return false
}

// validate checks positive GrammarLimits bounds.
pub fn (l GrammarLimits) validate() ! {
	if l.max_states <= 0 || l.max_output_bytes <= 0 || l.max_depth <= 0 || l.max_fields <= 0
		|| l.max_choices <= 0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'grammar limits must be positive')
	}
}

// is_valid reports whether Grammar is initialized.
pub fn (g &Grammar) is_valid() bool {
	return g.initialized
}

// digest returns the SHA-256 fingerprint of the compiled Grammar.
pub fn (g &Grammar) digest() inspect.Digest {
	return g.digest_val
}

// destroy releases Grammar tables idempotently under -gc none.
pub fn (mut g Grammar) destroy() {
	if !g.initialized {
		return
	}
	g.initialized = false
	if g.choices.cap > 0 {
		unsafe { g.choices.free() }
	}
	if g.field_names.cap > 0 {
		unsafe { g.field_names.free() }
	}
	if g.field_kinds.cap > 0 {
		unsafe { g.field_kinds.free() }
	}
	if g.required_mask.cap > 0 {
		unsafe { g.required_mask.free() }
	}
	g.choices = []string{}
	g.field_names = []string{}
	g.field_kinds = []schema.FieldKind{}
	g.required_mask = []bool{}
}

// compile_schema compiles a bounded flat object codec.schema.Schema into a Grammar.
pub fn compile_schema(s &schema.Schema, limits GrammarLimits) !Grammar {
	limits.validate()!
	if s == unsafe { nil } || !s.is_valid() {
		return errors.new_literal(err_invalid_input, .invalid_input, 'uninitialized schema')
	}
	fc := s.field_count()
	if fc == 0 {
		return errors.new_literal(err_unsupported_schema, .invalid_input, 'schema must have at least one field')
	}
	if fc > limits.max_fields {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'schema field count exceeds max_fields')
	}
	mut field_names := []string{cap: fc}
	unsafe { field_names.flags.set(.noslices) }
	mut field_kinds := []schema.FieldKind{cap: fc}
	unsafe { field_kinds.flags.set(.noslices) }
	mut required_mask := []bool{cap: fc}
	unsafe { required_mask.flags.set(.noslices) }
	mut ok := false
	defer {
		if !ok {
			unsafe {
				field_names.free()
				field_kinds.free()
				required_mask.free()
			}
		}
	}
	mut total_bytes := 4
	for i := 0; i < fc; i++ {
		f := s.field_at(i)!
		if f.kind == .unset {
			return errors.new_literal(err_unsupported_schema, .invalid_input, 'unsupported unset field kind')
		}
		field_names << clone_str_owned(f.name)
		field_kinds << f.kind
		required_mask << (f.requirement == .required)
		total_bytes += 4 + f.name.len + 4 + 4
	}
	mut buf := []u8{cap: total_bytes}
	unsafe { buf.flags.set(.noslices) }
	defer {
		unsafe { buf.free() }
	}
	append_u32_le(mut buf, u32(fc))
	for i := 0; i < fc; i++ {
		f := s.field_at(i)!
		append_len_prefixed_str(mut buf, f.name)
		append_u32_le(mut buf, u32(f.kind))
		append_u32_le(mut buf, u32(f.requirement))
	}
	digest_val := primitives.sha256(buf)
	ok = true
	return Grammar{
		kind:             .json_schema_object
		max_output_bytes: limits.max_output_bytes
		initialized:      true
		max_depth:        limits.max_depth
		max_states:       limits.max_states
		digest_val:       digest_val
		field_names:      field_names
		field_kinds:      field_kinds
		required_mask:    required_mask
	}
}

// compile_choices compiles a bounded finite list of exact string choices into a Grammar.
pub fn compile_choices(choices []string, limits GrammarLimits) !Grammar {
	limits.validate()!
	if choices.len == 0 {
		return errors.new_literal(err_invalid_input, .invalid_input, 'choices must not be empty')
	}
	if choices.len > limits.max_choices {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'choices count exceeds max_choices')
	}
	mut total_bytes := 4
	for c in choices {
		if c == '' {
			return errors.new_literal(err_invalid_input, .invalid_input, 'choice must not be empty')
		}
		if c.len > limits.max_output_bytes {
			return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'choice exceeds max_output_bytes')
		}
		total_bytes += 4 + c.len
	}
	mut cloned := []string{cap: choices.len}
	unsafe { cloned.flags.set(.noslices) }
	mut buf := []u8{cap: total_bytes}
	unsafe { buf.flags.set(.noslices) }
	defer {
		unsafe { buf.free() }
	}
	append_u32_le(mut buf, u32(choices.len))
	for c in choices {
		cloned << clone_str_owned(c)
		append_len_prefixed_str(mut buf, c)
	}
	digest_val := primitives.sha256(buf)
	return Grammar{
		kind:             .enum_choices
		max_output_bytes: limits.max_output_bytes
		initialized:      true
		digest_val:       digest_val
		choices:          cloned
	}
}

fn is_json_ws(b u8) bool {
	return b == ` ` || b == `\t` || b == `\n` || b == `\r`
}

enum JsonExpect {
	key_or_end
	key
	colon
	value
	arr_val_or_end
	after_val
}

struct JsonScanState {
mut:
	started          bool
	closed           bool
	depth            int
	in_str           bool
	escaped          bool
	unicode_hex_rem  int
	unicode_val      u16
	surrogate_expect int // 0=none, 1=expect '\', 2=expect 'u', 3=expect low surrogate 4 hex
	str_is_key       bool
	in_num           bool
	num_leading_zero bool
	num_need_dig     bool
	num_has_dig      bool
	num_seen_dot     bool
	num_seen_exp     bool
	num_seen_sign    bool
	lit_kind         int
	lit_idx          int
	expect           JsonExpect
	stack            []u8
}

fn (mut st JsonScanState) destroy() {
	if st.stack.cap > 0 {
		unsafe { st.stack.free() }
	}
	st.stack = []u8{}
}

fn scan_json_object_step(b u8, max_depth int, mut st JsonScanState) bool {
	if !st.started {
		if is_json_ws(b) {
			return true
		}
		if b == `{` {
			if max_depth <= 0 {
				return false
			}
			st.started = true
			st.depth = 1
			st.expect = .key_or_end
			st.stack << `{`
			return true
		}
		return false
	}
	if st.closed {
		return is_json_ws(b)
	}
	if st.in_str {
		if st.unicode_hex_rem > 0 {
			mut nib := u16(0)
			if b >= `0` && b <= `9` {
				nib = u16(b - `0`)
			} else if b >= `a` && b <= `f` {
				nib = u16(b - `a` + 10)
			} else if b >= `A` && b <= `F` {
				nib = u16(b - `A` + 10)
			} else {
				return false
			}
			st.unicode_val = (st.unicode_val << 4) | nib
			st.unicode_hex_rem--
			shift := u32(st.unicode_hex_rem * 4)
			min_cu := u32(st.unicode_val) << shift
			max_cu := min_cu | ((u32(1) << shift) - u32(1))
			if st.surrogate_expect == 3 {
				// Reachable interval must intersect low-surrogate range 0xDC00..0xDFFF.
				if max_cu < u32(0xdc00) || min_cu > u32(0xdfff) {
					return false
				}
				if st.unicode_hex_rem == 0 {
					st.surrogate_expect = 0
				}
			} else {
				// Reject immediately once every completion lies in unpaired low-surrogate range.
				if min_cu >= u32(0xdc00) && max_cu <= u32(0xdfff) {
					return false
				}
				if st.unicode_hex_rem == 0 && st.unicode_val >= 0xd800 && st.unicode_val <= 0xdbff {
					st.surrogate_expect = 1
				}
			}
			return true
		}
		if st.surrogate_expect == 1 {
			if b != `\\` {
				return false
			}
			st.surrogate_expect = 2
			return true
		}
		if st.surrogate_expect == 2 {
			if b != `u` {
				return false
			}
			st.surrogate_expect = 3
			st.unicode_hex_rem = 4
			st.unicode_val = 0
			return true
		}
		if st.escaped {
			st.escaped = false
			if b == `u` {
				st.unicode_hex_rem = 4
				st.unicode_val = 0
				return true
			}
			return b == `"` || b == `\\` || b == `/` || b == `b` || b == `f` || b == `n`
				|| b == `r` || b == `t`
		}
		if b == `\\` {
			st.escaped = true
			return true
		}
		if b == `"` {
			st.in_str = false
			st.expect = if st.str_is_key { .colon } else { .after_val }
			return true
		}
		return b >= 0x20
	}
	if st.lit_kind != 0 {
		expected := match st.lit_kind {
			1 { 'rue'[st.lit_idx] }
			2 { 'alse'[st.lit_idx] }
			else { 'ull'[st.lit_idx] }
		}
		if b != expected {
			return false
		}
		st.lit_idx++
		need := if st.lit_kind == 2 { 4 } else { 3 }
		if st.lit_idx >= need {
			st.lit_kind = 0
			st.lit_idx = 0
		}
		return true
	}
	if st.in_num {
		if b >= `0` && b <= `9` {
			if st.num_leading_zero && !st.num_seen_dot && !st.num_seen_exp {
				return false
			}
			if !st.num_has_dig && b == `0` {
				st.num_leading_zero = true
			}
			st.num_need_dig = false
			st.num_has_dig = true
			return true
		}
		if b == `.` {
			if st.num_seen_dot || st.num_seen_exp || !st.num_has_dig {
				return false
			}
			st.num_seen_dot = true
			st.num_need_dig = true
			return true
		}
		if b == `e` || b == `E` {
			if st.num_seen_exp || !st.num_has_dig || st.num_need_dig {
				return false
			}
			st.num_seen_exp = true
			st.num_seen_sign = false
			st.num_need_dig = true
			return true
		}
		if b == `+` || b == `-` {
			if !st.num_seen_exp || st.num_seen_sign || !st.num_need_dig {
				return false
			}
			st.num_seen_sign = true
			return true
		}
		if st.num_need_dig {
			return false
		}
		st.in_num = false
	}
	if is_json_ws(b) {
		return true
	}
	match st.expect {
		.key_or_end {
			if b == `"` {
				st.in_str = true
				st.str_is_key = true
				return true
			}
			if b == `}` && st.stack.len > 0 && st.stack[st.stack.len - 1] == `{` {
				st.stack.pop()
				st.depth--
				if st.depth == 0 {
					st.closed = true
				} else {
					st.expect = .after_val
				}
				return true
			}
			return false
		}
		.key {
			if b == `"` {
				st.in_str = true
				st.str_is_key = true
				return true
			}
			return false
		}
		.colon {
			if b == `:` {
				st.expect = .value
				return true
			}
			return false
		}
		.value, .arr_val_or_end {
			if b == `]` && st.expect == .arr_val_or_end && st.stack.len > 0
				&& st.stack[st.stack.len - 1] == `[` {
				st.stack.pop()
				st.depth--
				st.expect = .after_val
				return true
			}
			if b == `"` {
				st.in_str = true
				st.str_is_key = false
				return true
			}
			if b == `{` {
				if st.depth >= max_depth {
					return false
				}
				st.stack << `{`
				st.depth++
				st.expect = .key_or_end
				return true
			}
			if b == `[` {
				if st.depth >= max_depth {
					return false
				}
				st.stack << `[`
				st.depth++
				st.expect = .arr_val_or_end
				return true
			}
			if b == `-` || (b >= `0` && b <= `9`) {
				st.in_num = true
				st.num_leading_zero = (b == `0`)
				st.num_need_dig = (b == `-`)
				st.num_has_dig = (b != `-`)
				st.num_seen_dot = false
				st.num_seen_exp = false
				st.num_seen_sign = false
				st.expect = .after_val
				return true
			}
			if b == `t` {
				st.lit_kind = 1
				st.lit_idx = 0
				st.expect = .after_val
				return true
			}
			if b == `f` {
				st.lit_kind = 2
				st.lit_idx = 0
				st.expect = .after_val
				return true
			}
			if b == `n` {
				st.lit_kind = 3
				st.lit_idx = 0
				st.expect = .after_val
				return true
			}
			return false
		}
		.after_val {
			if b == `,` && st.stack.len > 0 {
				top := st.stack[st.stack.len - 1]
				st.expect = if top == `{` { JsonExpect.key } else { JsonExpect.value }
				return true
			}
			if b == `}` && st.stack.len > 0 && st.stack[st.stack.len - 1] == `{` {
				st.stack.pop()
				st.depth--
				if st.depth == 0 {
					st.closed = true
				}
				return true
			}
			if b == `]` && st.stack.len > 0 && st.stack[st.stack.len - 1] == `[` {
				st.stack.pop()
				st.depth--
				return true
			}
			return false
		}
	}
}

fn json_view_matches_field_kind(fv json.JsonView, kind schema.FieldKind) bool {
	match kind {
		.bool_t {
			return fv.kind() == .bool_val
		}
		.i8_t {
			v := fv.as_i64() or {
				errors.destroy_error(err)
				return false
			}
			return v >= -128 && v <= 127
		}
		.i16_t {
			v := fv.as_i64() or {
				errors.destroy_error(err)
				return false
			}
			return v >= -32768 && v <= 32767
		}
		.i32_t {
			v := fv.as_i64() or {
				errors.destroy_error(err)
				return false
			}
			return v >= -2147483648 && v <= 2147483647
		}
		.i64_t {
			_ = fv.as_i64() or {
				errors.destroy_error(err)
				return false
			}
			return true
		}
		.u8_t {
			v := fv.as_u64() or {
				errors.destroy_error(err)
				return false
			}
			return v <= 255
		}
		.u16_t {
			v := fv.as_u64() or {
				errors.destroy_error(err)
				return false
			}
			return v <= 65535
		}
		.u32_t {
			v := fv.as_u64() or {
				errors.destroy_error(err)
				return false
			}
			return v <= u64(max_u32)
		}
		.u64_t {
			_ = fv.as_u64() or {
				errors.destroy_error(err)
				return false
			}
			return true
		}
		.f32_t, .f64_t {
			_ = fv.as_f64() or {
				errors.destroy_error(err)
				return false
			}
			return true
		}
		.string_t, .bytes_t {
			return fv.kind() == .string_val
		}
		.unset {
			return false
		}
	}
}

fn validate_closed_json_against_grammar(g &Grammar, buf []u8) bool {
	max_members := if g.max_states > g.field_names.len {
		g.max_states
	} else {
		g.field_names.len
	}
	jlim := json.JsonLimits{
		max_bytes:        g.max_output_bytes
		max_depth:        g.max_depth
		max_members:      max_members
		max_string_bytes: g.max_output_bytes
		max_tokens:       g.max_output_bytes + 16
	}
	mut doc := json.parse(buf, jlim, .reject) or {
		errors.destroy_error(err)
		return false
	}
	defer {
		doc.destroy()
	}
	root := doc.root() or {
		errors.destroy_error(err)
		return false
	}
	if root.kind() != .object_val {
		return false
	}
	mut present_count := 0
	for i := 0; i < g.field_names.len; i++ {
		if fv := root.get(g.field_names[i]) {
			present_count++
			if !json_view_matches_field_kind(fv, g.field_kinds[i]) {
				return false
			}
		} else if g.required_mask[i] {
			return false
		}
	}
	return present_count == root.len()
}

fn check_prefix_and_complete(g &Grammar, prefix []u8, extra string) (bool, bool) {
	total_len := prefix.len + extra.len
	if total_len > g.max_output_bytes {
		return false, false
	}
	match g.kind {
		.enum_choices {
			mut has_prefix := false
			mut is_exact := false
			for c in g.choices {
				if total_len <= c.len {
					mut matches := true
					for i := 0; i < prefix.len; i++ {
						if prefix[i] != c[i] {
							matches = false
							break
						}
					}
					if matches {
						for j := 0; j < extra.len; j++ {
							if extra[j] != c[prefix.len + j] {
								matches = false
								break
							}
						}
					}
					if matches {
						has_prefix = true
						if total_len == c.len {
							is_exact = true
						}
					}
				}
			}
			return has_prefix, is_exact
		}
		.json_schema_object {
			mut stack := []u8{cap: g.max_depth}
			unsafe { stack.flags.set(.noslices) }
			mut st := JsonScanState{
				stack: stack
			}
			defer {
				st.destroy()
			}
			for i := 0; i < prefix.len; i++ {
				if !scan_json_object_step(prefix[i], g.max_depth, mut st) {
					return false, false
				}
			}
			for j := 0; j < extra.len; j++ {
				if !scan_json_object_step(extra[j], g.max_depth, mut st) {
					return false, false
				}
			}
			if st.started && st.closed && st.depth == 0 && !st.in_str && !st.escaped && !st.in_num
				&& st.lit_kind == 0 {
				if extra == '' {
					if !validate_closed_json_against_grammar(g, prefix) {
						return false, false
					}
					return true, true
				}
				mut full := []u8{len: total_len, cap: total_len}
				defer {
					unsafe { full.free() }
				}
				for i := 0; i < prefix.len; i++ {
					full[i] = prefix[i]
				}
				for j := 0; j < extra.len; j++ {
					full[prefix.len + j] = extra[j]
				}
				if !validate_closed_json_against_grammar(g, full) {
					return false, false
				}
				return true, true
			}
			return true, false
		}
		.unset {
			return false, false
		}
	}
}

// new_constrained_decoder initializes an incremental decoder borrowing g (g must outlive decoder).
pub fn new_constrained_decoder(g &Grammar) !ConstrainedDecoder {
	if g == unsafe { nil } || !g.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized grammar')
	}
	mut buf := []u8{cap: g.max_output_bytes}
	unsafe { buf.flags.set(.noslices) }
	return ConstrainedDecoder{
		initialized: true
		grammar:     unsafe { g }
		buf:         buf
		completed:   false
	}
}

// is_valid reports whether ConstrainedDecoder is initialized.
pub fn (d &ConstrainedDecoder) is_valid() bool {
	return d.initialized && d.grammar != unsafe { nil }
}

// allowed_next_mask_into sets dst[i] = true iff appending candidates[i] remains grammar-valid.
pub fn (d &ConstrainedDecoder) allowed_next_mask_into(candidates []string, mut dst []bool) !int {
	if !d.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized constrained decoder')
	}
	if dst.len < candidates.len {
		return errors.new_literal(err_buffer_too_small, .invalid_input, 'destination mask buffer smaller than candidates')
	}
	mut allowed_count := 0
	for i := 0; i < candidates.len; i++ {
		ok, _ := check_prefix_and_complete(d.grammar, d.buf, candidates[i])
		dst[i] = ok
		if ok {
			allowed_count++
		}
	}
	return allowed_count
}

// advance appends chunk if it preserves a valid grammar prefix within max_output_bytes.
pub fn (mut d ConstrainedDecoder) advance(chunk string) ! {
	if !d.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized constrained decoder')
	}
	ok, comp := check_prefix_and_complete(d.grammar, d.buf, chunk)
	if !ok {
		return errors.new_literal(err_grammar_violation, .invalid_input, 'chunk violates compiled grammar')
	}
	for i := 0; i < chunk.len; i++ {
		d.buf << chunk[i]
	}
	d.completed = comp
}

// is_complete reports whether the buffered prefix is a complete accepted grammar member.
pub fn (d &ConstrainedDecoder) is_complete() bool {
	return d.initialized && d.completed
}

// finalize verifies that the buffered output is complete and accepted by Grammar.
pub fn (d &ConstrainedDecoder) finalize() ! {
	if !d.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized constrained decoder')
	}
	if !d.completed {
		return errors.new_literal(err_incomplete_output, .invalid_input, 'constrained output is incomplete')
	}
}

// destroy releases ConstrainedDecoder buffer storage idempotently under -gc none.
pub fn (mut d ConstrainedDecoder) destroy() {
	if !d.initialized {
		return
	}
	d.initialized = false
	if d.buf.cap > 0 {
		unsafe { d.buf.free() }
	}
	d.buf = []u8{}
	d.grammar = unsafe { nil }
}

// is_syntactically_valid reports whether JSON syntax and schema checks passed.
pub fn (r &ValidationReport) is_syntactically_valid() bool {
	return r.initialized && r.syntactic_ok
}

// is_semantically_valid reports whether domain semantic validation passed.
pub fn (r &ValidationReport) is_semantically_valid() bool {
	return r.initialized && r.semantic_ok
}

// is_fully_valid reports true iff both syntactic and semantic checks passed.
pub fn (r &ValidationReport) is_fully_valid() bool {
	return r.initialized && r.syntactic_ok && r.semantic_ok
}

// structural_count returns the number of structural syntax/schema violations.
pub fn (r &ValidationReport) structural_count() int {
	return r.structural_violations.len()
}

// semantic_count returns the number of domain semantic violations.
pub fn (r &ValidationReport) semantic_count() int {
	return r.semantic_violations.len()
}

// destroy releases both violation reports idempotently under -gc none.
pub fn (mut r ValidationReport) destroy() {
	if !r.initialized {
		return
	}
	r.initialized = false
	r.structural_violations.destroy()
	r.semantic_violations.destroy()
}

// validate_structured_json checks JSON syntax and schema, then runs optional semantic validation.
pub fn validate_structured_json(raw []u8, s &schema.Schema, unknown json.UnknownFieldPolicy, limits json.JsonLimits, max_violations int, sem ?SemanticValidatorFn, user_data voidptr) !ValidationReport {
	limits.validate()!
	if s == unsafe { nil } || !s.is_valid() || unknown == .unset || max_violations <= 0 {
		return errors.new_literal(err_invalid_input, .invalid_input, 'invalid structured validation arguments')
	}
	mut struct_rep := validate.new_report(max_violations)!
	mut sem_rep_box := unsafe { &validate.Report(vcalloc(int(sizeof(validate.Report)))) }
	if sem_rep_box == unsafe { nil } {
		struct_rep.destroy()
		return errors.new_literal(err_limit_exceeded, .unavailable, 'failed to allocate semantic report')
	}
	sem_rep_init := validate.new_report(max_violations) or {
		unsafe { free(sem_rep_box) }
		struct_rep.destroy()
		return err
	}
	unsafe {
		*sem_rep_box = sem_rep_init
	}
	mut doc := json.parse(raw, limits, .reject) or {
		struct_rep.add_error('$', err) or { errors.destroy_error(err) }
		errors.destroy_error(err)
		sem_rep := *sem_rep_box
		unsafe { free(sem_rep_box) }
		return ValidationReport{
			initialized:           true
			structural_violations: struct_rep
			semantic_violations:   sem_rep
			syntactic_ok:          false
			semantic_ok:           false
		}
	}
	json.validate_against_schema(&doc, s, unknown) or {
		doc.destroy()
		struct_rep.add_error('$', err) or { errors.destroy_error(err) }
		errors.destroy_error(err)
		sem_rep := *sem_rep_box
		unsafe { free(sem_rep_box) }
		return ValidationReport{
			initialized:           true
			structural_violations: struct_rep
			semantic_violations:   sem_rep
			syntactic_ok:          false
			semantic_ok:           false
		}
	}
	if sem_fn := sem {
		sem_fn(&doc, mut *sem_rep_box, user_data) or {
			doc.destroy()
			struct_rep.destroy()
			sem_rep_box.destroy()
			unsafe { free(sem_rep_box) }
			return err
		}
	}
	doc.destroy()
	sem_rep := *sem_rep_box
	unsafe { free(sem_rep_box) }
	sem_ok := sem_rep.len() == 0
	return ValidationReport{
		initialized:           true
		structural_violations: struct_rep
		semantic_violations:   sem_rep
		syntactic_ok:          true
		semantic_ok:           sem_ok
	}
}
